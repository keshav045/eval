"""Integration tests for strict SMTP Email OTP login, persistence, recovery, and lockout."""

from __future__ import annotations

import json
import re

from backend.app.config import get_settings


class _FakeSmtpCapture:
    """Captures outgoing EmailMessage objects sent through smtplib.SMTP."""

    sent_messages: list = []

    def __init__(self, host: str, port: int, timeout: float = 10.0):
        self.host = host
        self.port = port
        self.timeout = timeout
        self.started_tls = False
        self.logged_in_as: tuple[str, str] | None = None

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def starttls(self, context=None):
        self.started_tls = True

    def login(self, user: str, password: str):
        self.logged_in_as = (user, password)

    def send_message(self, msg):
        self.sent_messages.append(msg)


def _extract_six_digit_otp(email_text: str) -> str:
    match = re.search(r"\b(\d{6})\b", email_text)
    assert match is not None, f"Could not find 6-digit OTP in email text: {email_text}"
    return match.group(1)


def _enable_test_smtp(monkeypatch):
    monkeypatch.setenv("SMTP_HOST", "smtp.example.com")
    monkeypatch.setenv("SMTP_PORT", "587")
    monkeypatch.setenv("SMTP_USERNAME", "noreply@example.com")
    monkeypatch.setenv("SMTP_PASSWORD", "test-app-password")
    monkeypatch.setenv("SMTP_FROM_EMAIL", "noreply@example.com")
    monkeypatch.setenv("SMTP_USE_TLS", "true")
    monkeypatch.setenv("SMTP_USE_SSL", "false")
    get_settings.cache_clear()


def test_otp_request_fails_closed_when_smtp_unconfigured(isolated_client):
    status_resp = isolated_client.get("/v1/auth/status")
    assert status_resp.status_code == 200
    assert status_resp.json()["smtp_configured"] is False
    assert status_resp.json()["allow_dev_quick_login"] is True

    req_resp = isolated_client.post("/v1/auth/otp/request", json={"email": "user@example.com"})
    assert req_resp.status_code == 503
    assert req_resp.json()["detail"]["error"] == "SMTP_UNCONFIGURED"


def test_email_otp_signup_persistence_recovery_and_logout(
    isolated_client, alpha_admin_headers, monkeypatch
):
    _enable_test_smtp(monkeypatch)
    _FakeSmtpCapture.sent_messages.clear()
    monkeypatch.setattr("backend.app.security.otp_mailer.smtplib.SMTP", _FakeSmtpCapture)

    status_resp = isolated_client.get("/v1/auth/status")
    assert status_resp.status_code == 200
    assert status_resp.json()["smtp_configured"] is True

    # 1. Request OTP for a new user; OTP must only go via SMTP email, never in JSON body
    req1 = isolated_client.post("/v1/auth/otp/request", json={"email": "Founder@Acme.ai"})
    assert req1.status_code == 200
    req1_body = req1.json()
    assert req1_body["email"] == "founder@acme.ai"
    assert req1_body["is_existing_user"] is False
    assert len(_FakeSmtpCapture.sent_messages) == 1
    sent_email = _FakeSmtpCapture.sent_messages[-1]
    assert sent_email["To"] == "founder@acme.ai"
    otp1 = _extract_six_digit_otp(sent_email.get_content())
    assert otp1 not in str(req1_body)

    # Wrong OTP is rejected
    bad_verify = isolated_client.post(
        "/v1/auth/otp/verify",
        json={"email": "founder@acme.ai", "code": "000000" if otp1 != "000000" else "111111"},
    )
    assert bad_verify.status_code == 401

    # Valid OTP creates persistent user + isolated tenant/project + session token
    ok_verify = isolated_client.post(
        "/v1/auth/otp/verify",
        json={
            "email": "founder@acme.ai",
            "code": otp1,
            "challenge_id": req1_body["challenge_id"],
            "organization_name": "Acme AI",
            "project_name": "Acme Support Bot",
        },
    )
    assert ok_verify.status_code == 200
    vbody = ok_verify.json()
    assert vbody["is_new_user"] is True
    assert vbody["session_token"].startswith("ga_ses_")
    ses1_headers = {"Authorization": f"Bearer {vbody['session_token']}"}

    # Check /v1/auth/me works with saved session token
    me = isolated_client.get("/v1/auth/me", headers=ses1_headers)
    assert me.status_code == 200
    assert me.json()["email"] == "founder@acme.ai"
    assert me.json()["auth_type"] == "session"

    # Save a second project + scan event under the user's account
    app2 = isolated_client.post(
        "/v1/applications",
        headers=ses1_headers,
        json={"id": "app-acme-rag", "name": "Acme RAG"},
    )
    assert app2.status_code == 201
    captured_run = isolated_client.post(
        "/v1/evaluations/overall",
        headers=ses1_headers,
        json={
            "dataset_name": "maintenance-app",
            "mode": "captured",
            "application_id": app2.json()["id"],
            "jsonl_content": json.dumps({
                "prompt": "When is the next equipment inspection?",
                "answer": "The next equipment inspection is on Friday.",
                "reference_answer": "The next equipment inspection is on Friday.",
                "expected_topics": ["Friday"],
                "latency_ms": 125,
            }),
        },
    )
    assert captured_run.status_code == 202
    captured_url = f"/v1/evaluations/{captured_run.json()['run_id']}"
    captured = isolated_client.get(captured_url, headers=ses1_headers).json()
    assert captured["application_id"] == app2.json()["id"]
    assert captured["status"] == "COMPLETED"
    overall = captured["metrics"]["overall"]
    assert overall["mode"] == "captured"
    assert overall["categories"]["correctness"]["score_pct"] == 100.0
    assert overall["latency_p50_ms"] == 125
    assert isolated_client.get(captured_url, headers=alpha_admin_headers).status_code == 404

    starter = isolated_client.get("/v1/evaluations/rag/starter", headers=ses1_headers)
    assert starter.status_code == 200
    rag_run = isolated_client.post(
        "/v1/evaluations/rag",
        headers=ses1_headers,
        json={"dataset_name": "support-answers", "report_json": starter.json()["report_json"]},
    )
    assert rag_run.status_code == 202
    assert rag_run.json()["application_id"] != app2.json()["id"]
    rag_url = f"/v1/evaluations/{rag_run.json()['run_id']}"
    rag = isolated_client.get(rag_url, headers=ses1_headers).json()
    assert rag["status"] == "COMPLETED"
    assert rag["metrics"]["rag_quality"]["citation_resolution_rate_pct"] == 100.0
    assert rag["metrics"]["rag_quality"]["retrieval_relevance_pct"] == 100.0
    assert isolated_client.get(rag_url, headers=alpha_admin_headers).status_code == 404

    scan_res = isolated_client.post(
        "/v1/scan/input",
        headers=ses1_headers,
        json={"text": "Summarize customer onboarding guide."},
    )
    assert scan_res.status_code == 200
    events = isolated_client.get("/v1/events", headers=ses1_headers)
    assert events.json()["items"][0]["user_id"] == vbody["user"]["id"]
    assert "founder@acme.ai" not in events.text

    # Logout revokes session
    out = isolated_client.post("/v1/auth/logout", headers=ses1_headers)
    assert out.status_code == 200
    assert out.json()["session_revoked"] is True
    assert isolated_client.get("/v1/auth/me", headers=ses1_headers).status_code == 401

    # 2. User returns later and logs in again with OTP -> recovers all saved projects & events
    req2 = isolated_client.post("/v1/auth/otp/request", json={"email": "founder@acme.ai"})
    assert req2.status_code == 200
    assert req2.json()["is_existing_user"] is True
    otp2 = _extract_six_digit_otp(_FakeSmtpCapture.sent_messages[-1].get_content())

    verify2 = isolated_client.post(
        "/v1/auth/otp/verify",
        json={"email": "founder@acme.ai", "code": otp2},
    )
    assert verify2.status_code == 200
    v2 = verify2.json()
    assert v2["is_new_user"] is False
    assert v2["tenant_id"] == vbody["tenant_id"]
    ses2_headers = {"Authorization": f"Bearer {v2['session_token']}"}

    apps_saved = isolated_client.get("/v1/applications", headers=ses2_headers).json()
    assert {a["id"] for a in apps_saved} == {vbody["application_id"], "app-acme-rag"}
    events_saved = isolated_client.get("/v1/events", headers=ses2_headers).json()
    assert events_saved["total"] == 1

    # Tenant-alpha cannot access founder@acme.ai's projects or events
    alpha_apps = isolated_client.get("/v1/applications", headers=alpha_admin_headers).json()
    assert all(a["id"] != "app-acme-rag" for a in alpha_apps)


def test_otp_attempt_lockout_blocks_brute_force(isolated_client, monkeypatch):
    _enable_test_smtp(monkeypatch)
    _FakeSmtpCapture.sent_messages.clear()
    monkeypatch.setattr("backend.app.security.otp_mailer.smtplib.SMTP", _FakeSmtpCapture)

    isolated_client.post("/v1/auth/otp/request", json={"email": "victim@example.com"})
    real_otp = _extract_six_digit_otp(_FakeSmtpCapture.sent_messages[-1].get_content())
    wrong_otp = "000000" if real_otp != "000000" else "999999"

    for _ in range(5):
        r = isolated_client.post(
            "/v1/auth/otp/verify",
            json={"email": "victim@example.com", "code": wrong_otp},
        )
        assert r.status_code == 401

    # Even the valid OTP fails once max_attempts has locked/consumed the challenge
    locked = isolated_client.post(
        "/v1/auth/otp/verify",
        json={"email": "victim@example.com", "code": real_otp},
    )
    assert locked.status_code == 401
