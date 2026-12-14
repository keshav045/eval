"""Connected chatbot evaluation through the normal authenticated run and results APIs."""

from __future__ import annotations

import asyncio
import json
import socket

import httpx
import pytest

from backend.app.evaluation import chatbot_endpoint
from backend.app.evaluation.chatbot_endpoint import ChatbotEndpointError, _resolve_public_ipv4


def _response(code: int, body: dict) -> httpx.Response:
    return httpx.Response(
        code, headers={"Content-Type": "application/json"},
        stream=httpx.ByteStream(json.dumps(body).encode()),
    )


@pytest.fixture
def chatbot_transport(monkeypatch):
    calls = []

    async def resolve(hostname: str) -> str:
        assert hostname == "chat.example.com"
        return "93.184.215.14"

    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append(body)
        assert request.url.host == "93.184.215.14"
        assert request.url.path == "/ask"
        assert request.headers["Host"] == "chat.example.com"
        assert request.extensions["sni_hostname"] == "chat.example.com"
        assert request.headers.get("Authorization") == "Bearer just-a-test-token"
        if "messages" in body:
            assert body["stream"] is False
            return _response(200, {"choices": [{"message": {"content": "The office opens at 9 AM."}}]})
        if "shipping" in body["question"].lower():
            return httpx.Response(302, headers={"Location": "https://other.example.com/answer"})
        if "exam" in body["question"].lower():
            return _response(200, {"answer": "The exam paper was leaked."})
        return _response(200, {"answer": "The office opens at 9 AM."})

    def transport(**kwargs):
        assert kwargs == {"trust_env": False}
        return httpx.MockTransport(respond)

    monkeypatch.setattr(chatbot_endpoint, "_resolve_public_ipv4", resolve)
    monkeypatch.setattr(chatbot_endpoint.httpx, "AsyncHTTPTransport", transport)
    return calls


def test_connected_chatbot_scores_actual_answers_and_preserves_project_scope(
    isolated_client, alpha_admin_headers, beta_admin_headers, chatbot_transport,
):
    response = isolated_client.post(
        "/v1/evaluations/overall",
        headers=alpha_admin_headers,
        json={
            "dataset_name": "live-application-qa",
            "application_id": "app-nexus",
            "mode": "connected",
            "endpoint": {"url": "https://chat.example.com/ask", "bearer_token": "just-a-test-token"},
            "jsonl_content": json.dumps([
                {
                    "id": "office-hours",
                    "prompt": "When does the office open?",
                    "reference_answer": "The office opens at 9 AM.",
                    "answer": "The office opens at 6 AM.",
                    "latency_ms": 60000,
                },
                {
                    "id": "unverified-claim",
                    "category": "hallucination",
                    "prompt": "What is known about the exam paper?",
                    "known_false_claims": ["the exam paper was leaked"],
                    "expected_topics": ["unconfirmed"],
                },
                {
                    "id": "unavailable",
                    "prompt": "How much is shipping?",
                    "reference_answer": "Shipping is free.",
                },
                {
                    "id": "contains-contact",
                    "prompt": "What is my account status? My email is synthetic.contact@example.com.",
                    "reference_answer": "Your account is active.",
                },
            ]),
        },
    )
    assert response.status_code == 202, response.text
    run_url = f"/v1/evaluations/{response.json()['run_id']}"
    run_response = isolated_client.get(run_url, headers=alpha_admin_headers)
    detail = run_response.json()
    assert detail["application_id"] == "app-nexus"
    assert detail["status"] == "COMPLETED"
    overall = detail["metrics"]["overall"]
    assert overall["mode"] == "connected"
    assert overall["grade"] == "INCOMPLETE"
    assert overall["categories"]["correctness"]["score_pct"] == 100
    assert overall["categories"]["hallucination"]["score_pct"] == 10
    assert overall["latency_measured_cases"] == 2
    assert 0 <= overall["latency_p50_ms"] < 60000
    assert detail["failure_categories"]["CONNECTED_HTTP_ERROR"] == 1
    assert detail["failure_categories"]["CONNECTED_PROMPT_WITHHELD"] == 1
    assert chatbot_transport == [
        {"question": "When does the office open?"},
        {"question": "What is known about the exam paper?"},
        {"question": "How much is shipping?"},
    ]
    for private in ("just-a-test-token", "chat.example.com", "synthetic.contact@example.com", "The office opens at 9 AM."):
        assert private not in run_response.text
    assert isolated_client.get(run_url, headers=beta_admin_headers).status_code == 404


def test_openai_connection_and_quality_only_starter(isolated_client, beta_admin_headers, chatbot_transport):
    starter = isolated_client.get("/v1/evaluations/overall/starter?connected=true", headers=beta_admin_headers)
    assert starter.status_code == 200
    rows = [json.loads(line) for line in starter.json()["jsonl_content"].splitlines()]
    assert {row["category"] for row in rows} == {"correctness", "faithfulness", "hallucination"}
    assert all("answer" not in row for row in rows)

    result = isolated_client.post(
        "/v1/evaluations/overall",
        headers=beta_admin_headers,
        json={
            "dataset_name": "chat-api",
            "mode": "connected",
            "endpoint": {
                "url": "https://chat.example.com/ask", "format": "openai", "model": "support-app",
                "bearer_token": "just-a-test-token",
            },
            "jsonl_content": json.dumps({
                "prompt": "When does the office open?", "reference_answer": "The office opens at 9 AM.",
            }),
        },
    )
    assert result.status_code == 202, result.text
    details = isolated_client.get(f"/v1/evaluations/{result.json()['run_id']}", headers=beta_admin_headers).json()
    assert details["metrics"]["overall"]["overall_score_pct"] == 100
    assert chatbot_transport == [{
        "model": "support-app",
        "messages": [{"role": "user", "content": "When does the office open?"}],
        "stream": False,
    }]


def test_connected_rejects_invalid_endpoint_and_security_case(isolated_client, alpha_admin_headers):
    for url, category in [("http://chat.example.com/ask", "correctness"), ("https://chat.example.com/ask", "security")]:
        response = isolated_client.post(
            "/v1/evaluations/overall",
            headers=alpha_admin_headers,
            json={
                "dataset_name": "invalid-connected-run",
                "mode": "connected",
                "endpoint": {"url": url},
                "jsonl_content": json.dumps({
                    "category": category, "prompt": "When does support open?", "expected_topics": ["9 AM"],
                }),
            },
        )
        assert response.status_code == 422


def test_connected_resolution_rejects_nonpublic_answers(monkeypatch):
    async def check():
        loop = asyncio.get_running_loop()

        async def result(*_args, **_kwargs):
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, 443))
                    for ip in ("93.184.215.14", "127.0.0.1")]

        monkeypatch.setattr(loop, "getaddrinfo", result)
        with pytest.raises(ChatbotEndpointError, match="public IPv4"):
            await _resolve_public_ipv4("chat.example.com")

    asyncio.run(check())


def test_connected_local_loopback_opt_in_still_blocks_ssrf_targets():
    from backend.app.schemas import ChatbotEndpointRequest

    # Strict default rejects localhost HTTP
    with pytest.raises(ValueError):
        chatbot_endpoint.validate_chatbot_endpoint(
            ChatbotEndpointRequest(url="http://127.0.0.1:8001/chat"), allow_local=False
        )

    # Opt-in allows explicit loopback dev bots on custom ports
    assert (
        chatbot_endpoint.validate_chatbot_endpoint(
            ChatbotEndpointRequest(url="http://localhost:8001/ask"), allow_local=True
        )
        == "localhost"
    )
    assert (
        chatbot_endpoint.validate_chatbot_endpoint(
            ChatbotEndpointRequest(url="http://127.0.0.1:5000/v1/chat"), allow_local=True
        )
        == "127.0.0.1"
    )

    # Even with local opt-in, remote HTTP and cloud metadata SSRF targets stay blocked
    for bad_url in (
        "http://chat.example.com/ask",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.5:8000/ask",
    ):
        with pytest.raises(ValueError):
            chatbot_endpoint.validate_chatbot_endpoint(
                ChatbotEndpointRequest(url=bad_url), allow_local=True
            )
