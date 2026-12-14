"""Smoke test a disposable, migrated PostgreSQL database and Redis on loopback.

Run from the repo root or the Render image with the script mounted. No real OTP
delivery. Only --live-groq sends one synthetic prompt to the configured provider.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
from unittest.mock import patch
from urllib.parse import urlsplit
from uuid import uuid4

from fastapi.testclient import TestClient


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live-groq", action="store_true")
    args = parser.parse_args()
    for name in ("DATABASE_URL", "REDIS_URL"):
        if urlsplit(os.environ.get(name, "")).hostname != "127.0.0.1":
            raise SystemExit(f"Provide a dedicated loopback {name} for this test.")
    unique = uuid4().hex[:10]
    emails = [f"render-{unique}-{i}@example.com" for i in range(2)]
    os.environ.update(
        APP_ENV="production", PROMPT_CLASSIFIER_BACKEND="heuristic",
        LLM_PROVIDER="groq" if args.live_groq else "mock",
        ALLOW_PUBLIC_REGISTRATION="false", REGISTRATION_EMAILS=", ".join(emails),
        ALLOW_LOCAL_CONNECTED_ENDPOINTS="false", SMTP_HOST="smtp.invalid",
        SMTP_FROM_EMAIL="test@example.com", CORS_ORIGINS="[]",
        MODEL_ALLOW_REMOTE_DOWNLOAD="false", LOG_RAW_PROMPTS="false",
    )
    from backend.app.render import app, settings

    if args.live_groq and settings.groq_base_url.rstrip("/") != "https://api.groq.com/openai/v1":
        raise SystemExit("The live check only supports the official Groq endpoint.")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    codes = {}

    async def capture_otp(*, to_email, code, **kwargs):
        codes[to_email] = code

    with patch("backend.app.api.auth.send_otp_email", capture_otp), TestClient(app) as api:
        ready = api.get("/ready").raise_for_status().json()
        assert all(ready[key] for key in ("ready", "database", "redis", "pii_detector"))
        index = api.get("/").raise_for_status()
        assets = re.findall(r'["\'](/assets/[^"\']+)["\']', index.text)
        assert len(assets) >= 2 and all(api.get(path).is_success for path in assets)
        assert api.get("/v1/unknown").status_code == 404
        assert api.get("/v1/traces").status_code == 401
        assert api.get("/v1/auth/status").json()["allow_dev_quick_login"] is False
        assert api.post("/v1/auth/otp/request", json={"email": "outside@example.com"}).status_code == 403
        accounts = []
        for index, email in enumerate(emails):
            request = api.post("/v1/auth/otp/request", json={"email": email}).raise_for_status().json()
            session = api.post("/v1/auth/otp/verify", json={
                "email": email, "challenge_id": request["challenge_id"], "code": codes[email],
            }).raise_for_status().json()
            owner = {"Authorization": "Bearer " + session["session_token"]}
            key = api.post("/v1/keys", headers=owner, json={
                "user_id": "app-server", "role": "caller",
                "scopes": ["traces:write", "evaluations:run", "proxy:call"],
            }).raise_for_status().json()
            caller = {"Authorization": "Bearer " + key["raw_key"]}
            external = api.post("/v1/traces", headers=caller, json={
                "name": "External model", "status": "COMPLETED", "metadata": {"model": f"test-{index}"},
                "steps": [
                    {"stage": "chunking", "name": "Split", "metrics": {"chunks": [{"chunk_id": "c1"}]}},
                    {"stage": "llm", "name": "Generate", "metrics": {"total_tokens": 18}},
                ],
            }).raise_for_status().json()
            submitted = api.post("/v1/evaluations/overall", headers=caller, json={
                "mode": "captured", "dataset_name": "hours", "source_model": f"test-{index}",
                "source_trace_id": external["id"],
                "jsonl_content": json.dumps({
                    "prompt": "When does the office open?", "reference_answer": "The office opens at 9 AM.",
                    "answer": "The office opens at 9 AM." if index == 0 else "The office opens at 6 AM.",
                }),
            }).raise_for_status().json()
            run = api.get("/v1/evaluations/" + submitted["run_id"], headers=owner).raise_for_status().json()
            assert run["status"] == "COMPLETED" and run["source_trace_id"] == external["id"]
            overall = run["metrics"]["overall"]
            assert overall["model_evaluated"] == f"test-{index}"
            assert overall["categories"]["correctness"]["passed"] == 1 - index
            trace = api.get("/v1/traces/" + submitted["trace_id"], headers=owner).raise_for_status().json()
            assert trace["status"] == ("COMPLETED" if index == 0 else "WARNING")
            assert trace["metadata"]["evaluation_id"] == run["id"]
            assert trace["steps"][0]["metrics"]["score_pct"] == overall["overall_score_pct"]
            assert api.get("/v1/traces", headers=caller).status_code == 403
            accounts.append((owner, caller, external["id"], trace["id"], run["id"]))

        for owner, _, source, trace_id, run_id in accounts:
            other = accounts[1] if owner == accounts[0][0] else accounts[0]
            assert api.get("/v1/traces/" + source, headers=other[0]).status_code == 404
            assert api.get("/v1/traces/" + trace_id, headers=other[0]).status_code == 404
            assert api.get("/v1/evaluations/" + run_id, headers=other[0]).status_code == 404
            assert api.get("/v1/traces", headers=owner).json()["total"] == 2
        print("Dashboard, readiness, two invited accounts, model scorecards and tenant isolation passed.", flush=True)

        owner, caller, *_ = accounts[0]
        question = "What is 17 plus 25? Reply with only the integer."
        chat = api.post("/v1/chat/completions", headers=caller, json={
            "model": "configured-downstream-model", "temperature": 0, "max_tokens": 512,
            "messages": [{"role": "user", "content": question}], "tools_allowed": False,
        })
        if chat.status_code != 200:
            raise SystemExit(f"Chat failed ({chat.status_code}): {chat.json().get('detail', {}).get('message')}")
        result = chat.json()
        trace_id = result["guardai"]["trace_id"]
        trace = api.get("/v1/traces/" + trace_id, headers=owner).raise_for_status().json()
        assert trace["metadata"]["provider"] == settings.llm_provider
        assert trace["metadata"]["total_tokens"] == result["usage"]["total_tokens"]
        assert trace["status"] == "COMPLETED" and len(trace["steps"]) >= 4
        assert api.get("/v1/traces/" + trace_id, headers=accounts[1][0]).status_code == 404
        print("Gateway trace verified.", settings.llm_provider, trace["metadata"]["model"], result["usage"])
        if args.live_groq:
            assert trace["metadata"]["model"] == result["model"]
            answer = result["choices"][0]["message"]["content"]
            scored = api.post("/v1/evaluations/overall", headers=caller, json={
                "mode": "captured", "dataset_name": "arithmetic", "source_trace_id": trace_id,
                "source_model": result["model"], "jsonl_content": json.dumps({
                    "prompt": question, "answer": answer, "reference_answer": "42",
                }),
            }).raise_for_status().json()
            run = api.get("/v1/evaluations/" + scored["run_id"], headers=owner).raise_for_status().json()
            assert run["source_trace_id"] == trace_id
            score = run["metrics"]["overall"]["overall_score_pct"]
            print("Live Groq exact match:", answer.strip() == "42", "Captured score:", score)
            assert answer.strip() == "42" and score == 100


if __name__ == "__main__":
    main()
