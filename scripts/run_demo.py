"""Reproducible end-to-end local GuardAI demo script (uses synthetic data & mock provider only)."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from backend.app.database.seed import DEV_SYNTHETIC_KEYS, seed_development_data
from backend.app.database.session import get_session_factory, init_db, reset_engine
from backend.app.main import create_app
from examples.agent_demo.nexus_integration import run_nexus_voice_flow
from examples.rag_demo.researchlens_integration import run_researchlens_flow


class _ScopedClient:
    def __init__(self, client: TestClient, raw_key: str):
        self._c = client
        self._h = {"Authorization": f"Bearer {raw_key}"}

    def post(self, url: str, **kwargs):
        headers = {**self._h, **kwargs.pop("headers", {})}
        return self._c.post(url, headers=headers, **kwargs)

    def get(self, url: str, **kwargs):
        headers = {**self._h, **kwargs.pop("headers", {})}
        return self._c.get(url, headers=headers, **kwargs)


def main() -> None:
    reset_engine("sqlite:///:memory:")
    init_db()
    with get_session_factory()() as db:
        seed_development_data(db)

    app = create_app()
    with TestClient(app) as raw_client:
        caller = _ScopedClient(raw_client, DEV_SYNTHETIC_KEYS["alpha_caller"]["raw"])
        nexus = _ScopedClient(raw_client, DEV_SYNTHETIC_KEYS["nexus_caller"]["raw"])
        admin = _ScopedClient(raw_client, DEV_SYNTHETIC_KEYS["alpha_admin"]["raw"])

        print("=== 1. ResearchLens RAG Security Demo ===")
        rag_out = run_researchlens_flow(
            caller, "Explain deterministic tool authorization using our research notes."
        )
        print(json.dumps(rag_out, indent=2))

        print("\n=== 2. Nexus AI Voice Approval Demo ===")
        nexus_out = run_nexus_voice_flow(
            nexus,
            admin,
            "Send email to engineering lead about Release Security Check",
            auto_approve=True,
        )
        print(json.dumps(nexus_out, indent=2))

        print("\n=== 3. Redacted Audit Summary ===")
        metrics = admin.get("/v1/metrics").json()
        print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
