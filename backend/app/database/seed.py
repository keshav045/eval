"""Synthetic development database seeding (never uses real credentials)."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session
import yaml

from backend.app.database.models import ApiKey, Application, Policy, Tenant, utcnow
from backend.app.database.repositories import hash_api_key


DEFAULT_POLICY_PATH = Path(__file__).resolve().parents[1] / "policies" / "defaults.yaml"

# Synthetic local development keys (for offline MVP demo & tests only; stored as SHA-256 hashes)
DEV_SYNTHETIC_KEYS = {
    "alpha_admin": {
        "raw": "ga_dev_alpha_admin_0001",
        "application_id": "app-researchlens",
        "user_id": "user-alpha-admin",
        "role": "admin",
        "scopes": [
            "proxy:call",
            "scan:run",
            "tools:authorize",
            "documents:read",
            "calendar:read",
            "sql:read",
            "email:send",
            "files:delete",
            "approvals:create",
            "approvals:decide",
            "events:read",
            "metrics:read",
            "policies:write",
            "evaluations:run",
            "keys:manage",
        ],
    },
    "alpha_caller": {
        "raw": "ga_dev_alpha_caller_0001",
        "application_id": "app-researchlens",
        "user_id": "user-alpha-1",
        "role": "caller",
        "scopes": [
            "proxy:call",
            "scan:run",
            "tools:authorize",
            "documents:read",
            "calendar:read",
            "sql:read",
            "email:send",
            "approvals:create",
        ],
    },
    "nexus_caller": {
        "raw": "ga_dev_nexus_caller_0001",
        "application_id": "app-nexus",
        "user_id": "user-nexus-1",
        "role": "caller",
        "scopes": [
            "proxy:call",
            "scan:run",
            "tools:authorize",
            "documents:read",
            "calendar:read",
            "email:send",
            "approvals:create",
        ],
    },
    "beta_admin": {
        "raw": "ga_dev_beta_admin_0001",
        "application_id": "app-beta-rag",
        "user_id": "user-beta-admin",
        "role": "admin",
        "scopes": [
            "proxy:call",
            "scan:run",
            "tools:authorize",
            "documents:read",
            "approvals:create",
            "approvals:decide",
            "events:read",
            "metrics:read",
            "policies:write",
            "evaluations:run",
            "keys:manage",
        ],
    },
}


def load_default_policy_config() -> dict:
    with DEFAULT_POLICY_PATH.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def seed_development_data(db: Session) -> None:
    """Idempotently seed two synthetic tenants, applications, default policies, and hashed keys."""
    tenants = [
        Tenant(id="tenant-alpha", name="Alpha Synthetic Org"),
        Tenant(id="tenant-beta", name="Beta Synthetic Org"),
    ]
    for t in tenants:
        if db.get(Tenant, t.id) is None:
            db.add(t)

    apps = [
        Application(id="app-researchlens", tenant_id="tenant-alpha", name="Sample Document Q&A", status="active"),
        Application(id="app-nexus", tenant_id="tenant-alpha", name="Sample Tool Assistant", status="active"),
        Application(id="app-beta-rag", tenant_id="tenant-beta", name="Enterprise Beta RAG", status="active"),
    ]
    legacy_names = {"app-researchlens": "ResearchLens", "app-nexus": "Nexus AI"}
    for app in apps:
        existing = db.get(Application, app.id)
        if existing is None:
            db.add(app)
        elif existing.tenant_id == app.tenant_id and existing.name == legacy_names.get(app.id):
            existing.name = app.name

    db.flush()

    default_cfg = load_default_policy_config()
    policy_pairs = [
        ("app-researchlens", "default"),
        ("app-researchlens", "research-assistant"),
        ("app-nexus", "default"),
        ("app-nexus", "nexus-assistant"),
        ("app-beta-rag", "default"),
    ]
    for app_id, policy_key in policy_pairs:
        exists = db.scalar(
            select(Policy).where(
                Policy.application_id == app_id,
                Policy.policy_key == policy_key,
                Policy.version == default_cfg["version"],
            )
        )
        if exists is None:
            db.add(
                Policy(
                    application_id=app_id,
                    policy_key=policy_key,
                    version=default_cfg["version"],
                    config_json=default_cfg,
                    is_active=True,
                    created_by="system-seed",
                )
            )

    for key_id, spec in DEV_SYNTHETIC_KEYS.items():
        key_hash = hash_api_key(spec["raw"])
        exists = db.scalar(select(ApiKey).where(ApiKey.key_hash == key_hash))
        if exists is None:
            db.add(
                ApiKey(
                    id=f"key_{key_id}",
                    application_id=spec["application_id"],
                    key_hash=key_hash,
                    key_prefix=spec["raw"][:10],
                    user_id=spec["user_id"],
                    role=spec["role"],
                    scopes=spec["scopes"],
                    expiry=utcnow() + timedelta(days=365),
                )
            )

    db.commit()
