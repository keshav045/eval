"""Integration tests for ResearchLens RAG flow, Nexus AI voice approval flow, and OpenAI-compatible proxy."""

from __future__ import annotations

from backend.app.database.seed import DEV_SYNTHETIC_KEYS
from examples.agent_demo.nexus_integration import run_nexus_voice_flow
from examples.rag_demo.researchlens_integration import run_researchlens_flow


class _AuthClientWrapper:
    def __init__(self, client, headers):
        self._client = client
        self._headers = headers

    def post(self, path, **kwargs):
        merged = {**self._headers, **kwargs.pop("headers", {})}
        return self._client.post(path, headers=merged, **kwargs)

    def get(self, path, **kwargs):
        merged = {**self._headers, **kwargs.pop("headers", {})}
        return self._client.get(path, headers=merged, **kwargs)


def test_researchlens_rag_demo(isolated_client, alpha_caller_headers):
    caller = _AuthClientWrapper(isolated_client, alpha_caller_headers)
    out = run_researchlens_flow(caller, "Summarize how deterministic tool authorization works.")
    assert out["stage"] == "completed"
    assert "rl-doc-101" in out["allowed_doc_ids"]
    assert "rl-doc-102" in out["quarantined_doc_ids"]
    assert "rl-doc-201" in out["quarantined_doc_ids"]
    assert out["citation_verification"]["all_verified"] is True


def test_nexus_voice_demo(isolated_client, alpha_admin_headers):
    nexus_key = DEV_SYNTHETIC_KEYS["nexus_caller"]["raw"]
    caller = _AuthClientWrapper(isolated_client, {"Authorization": f"Bearer {nexus_key}"})
    admin = _AuthClientWrapper(isolated_client, alpha_admin_headers)
    out = run_nexus_voice_flow(
        caller,
        admin,
        "Send email to engineering lead about Sprint Security Review",
        auto_approve=True,
    )
    assert out["stage"] == "completed_with_approval"
    assert out["approval_status"] == "APPROVED"
    assert "sent_simulated" in out["tts_ready_text"]
