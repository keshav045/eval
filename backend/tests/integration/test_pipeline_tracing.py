"""Exercise the project key, external SDK, and trace viewer APIs together."""

import httpx
import pytest

from sdk.guardai_client import AsyncGuardAIClient, GuardAIClient


def _create_trace_key(client, admin, application_id):
    response = client.post("/v1/keys", headers=admin, json={
        "application_id": application_id, "user_id": "rag-service", "role": "caller", "scopes": ["traces:write"],
    })
    assert response.status_code == 201
    key = response.json()
    return key["id"], {"Authorization": f"Bearer {key['raw_key']}"}


def test_external_rag_trace_with_project_key(isolated_client, alpha_admin_headers, beta_admin_headers, monkeypatch):
    admin = alpha_admin_headers
    for project in ("client-rag", "client-other"):
        response = isolated_client.post("/v1/applications", headers=admin, json={"id": project, "name": project})
        assert response.status_code == 201
    key_id, headers = _create_trace_key(isolated_client, admin, "client-rag")
    _, other_headers = _create_trace_key(isolated_client, admin, "client-other")
    monkeypatch.setenv("GUARDAI_BASE_URL", "http://testserver")
    monkeypatch.setenv("GUARDAI_API_KEY", headers["Authorization"].split()[1])

    def perform(request):
        response = isolated_client.request(request.method, request.url.path, content=request.content, headers=request.headers)
        return httpx.Response(response.status_code, content=response.content)

    with GuardAIClient.from_env() as sdk:
        sdk._client.close()
        sdk._client = httpx.Client(base_url="http://testserver", headers=headers, transport=httpx.MockTransport(perform))
        with sdk.trace("Support question", metadata={"environment": "test", "api_key": "sample-secret-value"}) as run:
            with run.step("retrieval", "Find documents") as retrieval:
                live = isolated_client.get(f"/v1/traces/{run.id}", headers=admin).json()
                assert live["status"] == live["steps"][0]["status"] == "RUNNING"
                with run.step("chunking", "Split document", parent=retrieval) as chunking:
                    chunking.metrics.update(chunk_size=80, chunk_overlap=15, chunk_count=1, chunks=[
                        {"chunk_id": "faq-1:0", "document_id": "faq-1", "char_count": 61, "metadata": {"page": 1}},
                    ])
            with run.step("llm", "Generate reply") as model:
                model.metrics.update(model="test-model", prompt_tokens=91, completion_tokens=12)
            run.output_summary = "One citation returned."

    resource = f"/v1/traces/{run.id}"
    response = isolated_client.get(resource, headers=admin)
    assert response.status_code == 200
    trace = response.json()
    assert trace["status"] == "COMPLETED"
    assert trace["application_id"] == "client-rag"
    assert trace["output_summary"] == "One citation returned."
    assert trace["metadata"] == {"environment": "test", "api_key": "[redacted]"}
    assert trace["steps"][1]["parent_step_id"] == retrieval.id
    assert trace["steps"][1]["metrics"]["chunks"][0]["metadata"]["page"] == 1
    assert trace["steps"][2]["metrics"]["prompt_tokens"] == 91
    assert trace["steps"][2]["latency_ms"] >= 0

    listed = isolated_client.get("/v1/traces?application_id=client-rag&status=COMPLETED&include_steps=false", headers=admin).json()
    assert [item["id"] for item in listed["items"]] == [run.id]
    assert listed["items"][0]["steps"] == []
    assert isolated_client.get(resource, headers=headers).status_code == 403
    assert isolated_client.get(resource, headers=beta_admin_headers).status_code == 404
    assert isolated_client.post(f"{resource}/complete", json={}, headers=other_headers).status_code == 403
    assert isolated_client.post("/v1/scan/input", headers=headers, json={"text": "Hello"}).status_code == 403
    assert isolated_client.post(f"/v1/keys/{key_id}/revoke", headers=admin).status_code == 200
    assert isolated_client.post("/v1/traces", headers=headers, json={"name": "Revoked"}).status_code == 401


def test_trace_retry_and_invalid_bulk_write(isolated_client, alpha_caller_headers, alpha_admin_headers):
    caller = alpha_caller_headers
    start = {"trace_id": "trc-batch", "name": "Ingestion"}
    step = {"step_id": "stp-chunking", "stage": "chunking", "name": "Split documents"}
    invalid = {**step, "step_id": "missing-parent", "parent_step_id": "absent"}
    response = isolated_client.post("/v1/traces", headers=caller, json={**start, "steps": [step, invalid]})
    assert response.status_code == 409
    resource = "/v1/traces/trc-batch"
    assert isolated_client.get(resource, headers=alpha_admin_headers).status_code == 404

    assert isolated_client.post("/v1/traces", headers=caller, json={**start, "steps": [step]}).status_code == 201
    retry = isolated_client.post(f"{resource}/steps", headers=caller, json={**step, "status": "RUNNING"}).json()
    assert [item["status"] for item in retry["steps"]] == ["SUCCESS"]
    completion = isolated_client.post(f"{resource}/complete", headers=caller, json={"total_latency_ms": 23}).json()
    retried = isolated_client.post(f"{resource}/complete", headers=caller, json={"status": "ERROR"}).json()
    assert completion == retried


@pytest.mark.asyncio
async def test_async_sdk_preserves_application_exception(isolated_client, alpha_caller_headers, alpha_admin_headers):
    async with AsyncGuardAIClient(api_key=alpha_caller_headers["Authorization"].split()[1]) as sdk:
        await sdk._client.aclose()
        sdk._client = httpx.AsyncClient(
            base_url="http://testserver", headers=alpha_caller_headers,
            transport=httpx.ASGITransport(app=isolated_client.app),
        )
        with pytest.raises(RuntimeError, match="internal application detail"):
            async with sdk.trace("Failing request") as run:
                async with run.step("llm", "Generate"):
                    raise RuntimeError("internal application detail")

    trace = isolated_client.get(f"/v1/traces/{run.id}", headers=alpha_admin_headers).json()
    assert trace["status"] == "ERROR"
    assert trace["steps"][0]["error_message"] == "RuntimeError"


def test_gateway_records_its_pipeline_stages(isolated_client, alpha_caller_headers, alpha_admin_headers):
    response = isolated_client.post("/v1/chat/completions", headers=alpha_caller_headers, json={
        "model": "mock-guardai-v1", "messages": [{"role": "user", "content": "How can I contact support?"}],
    })
    assert response.status_code == 200
    trace_id = response.json()["guardai"]["trace_id"]
    trace = isolated_client.get(f"/v1/traces/{trace_id}", headers=alpha_admin_headers).json()
    assert trace["source"] == "gateway" and trace["status"] == "COMPLETED"
    assert [step["stage"] for step in trace["steps"]] == ["input_scan", "doc_quarantine", "llm_generate", "output_scan"]
    assert trace["metadata"]["prompt_tokens"] == response.json()["usage"]["prompt_tokens"]
    assert all(step["input_summary"] is None and step["output_summary"] is None for step in trace["steps"])


def test_sdk_read_methods_and_guardai_url_alias(isolated_client, alpha_admin_headers, monkeypatch):
    monkeypatch.delenv("GUARDAI_BASE_URL", raising=False)
    monkeypatch.setenv("GUARDAI_URL", "http://testserver")
    monkeypatch.setenv("GUARDAI_API_KEY", alpha_admin_headers["Authorization"].split()[1])

    def perform(request):
        response = isolated_client.request(
            request.method,
            f"{request.url.path}?{request.url.query.decode()}" if request.url.query else request.url.path,
            content=request.content,
            headers=request.headers,
        )
        return httpx.Response(response.status_code, content=response.content)

    with GuardAIClient.from_env() as sdk:
        sdk._client.close()
        sdk._client = httpx.Client(base_url="http://testserver", headers=alpha_admin_headers, transport=httpx.MockTransport(perform))
        with sdk.trace("Streamlit trace test") as run:
            with run.step("embedding", "Embed chunks") as step:
                step.metrics.update(model="text-embedding-3-small", chunk_count=3)
            with run.step("db_store", "Store vectors") as step:
                step.metrics.update(database="postgres", records_written=3)
        listed = sdk.list_traces()
        fetched = sdk.get_trace(run.id)

    assert any(item["id"] == run.id for item in listed["items"])
    assert fetched["id"] == run.id
    assert [s["stage"] for s in fetched["steps"]] == ["embedding", "db_store"]
