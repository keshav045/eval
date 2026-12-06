"""Admin policy versioning and API key management endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from backend.app.config import Settings, get_settings
from backend.app.database.repositories import (
    ApplicationRepository,
    AuthRepository,
    PolicyRepository,
    ensure_utc,
)
from backend.app.database.session import get_db
from backend.app.policies.engine import PII_ACTIONS
from backend.app.schemas import (
    ApplicationCreateRequest,
    ApplicationResponse,
    IdentityContext,
    PolicyResponse,
    PolicyUpdateRequest,
    WorkspaceRegisterRequest,
    WorkspaceRegisterResponse,
)
from backend.app.security.authentication import (
    get_current_identity,
    rate_limiter,
    require_admin,
)
from backend.app.security.pii_detector import policy_pii_entities


router = APIRouter(tags=["policies-and-keys"])


class KeyCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    application_id: str | None = Field(default=None, max_length=64)
    user_id: str = Field(min_length=1, max_length=64)
    role: str = Field(default="caller", pattern=r"^(caller|reviewer|auditor|admin)$")
    scopes: list[str] = Field(default_factory=lambda: ["proxy:call", "scan:run", "tools:authorize"])
    ttl_days: int = Field(default=90, ge=1, le=365)


class KeySummaryResponse(BaseModel):
    id: str
    application_id: str
    key_prefix: str
    user_id: str
    role: str
    scopes: list[str]
    expiry: Any
    revoked_at: Any
    created_at: Any


class KeyCreateResponse(KeySummaryResponse):
    raw_key: str


def _resolve_target_app_id(
    db: Session, identity: IdentityContext, requested_app_id: str | None
) -> str:
    if not requested_app_id or requested_app_id == identity.application_id:
        return identity.application_id
    if identity.role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={"error": "ADMIN_REQUIRED", "message": "Only tenant admins can target other applications."},
        )
    app_obj = ApplicationRepository(db).get_for_tenant(requested_app_id, identity.tenant_id)
    if app_obj is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": "APPLICATION_NOT_FOUND", "message": "Application not found in tenant."},
        )
    return app_obj.id


@router.post(
    "/v1/workspaces/register",
    response_model=WorkspaceRegisterResponse,
    status_code=status.HTTP_201_CREATED,
)
async def register_workspace(
    request: Request,
    payload: WorkspaceRegisterRequest,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> WorkspaceRegisterResponse:
    if not settings.allow_legacy_workspace_registration:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={"error": "REGISTRATION_DISABLED", "message": "Public workspace registration is disabled."},
        )
    client_host = request.client.host if request.client else "unknown"
    allowed, retry_after = rate_limiter.allow(
        f"register:{client_host}", settings.public_registration_rpm
    )
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            headers={"Retry-After": str(retry_after)},
            detail={"error": "RATE_LIMIT_EXCEEDED", "message": "Registration rate limit exceeded."},
        )
    tenant, app_obj, key_rec, raw_key = ApplicationRepository(db).create_self_serve_workspace(
        organization_name=payload.organization_name.strip(),
        project_name=payload.project_name.strip(),
        owner_user_id=payload.owner_user_id.strip(),
    )
    return WorkspaceRegisterResponse(
        tenant_id=tenant.id,
        application_id=app_obj.id,
        application_name=app_obj.name,
        key_id=key_rec.id,
        key_prefix=key_rec.key_prefix,
        raw_key=raw_key,
        expiry=ensure_utc(key_rec.expiry),
    )


@router.get("/v1/applications", response_model=list[ApplicationResponse])
async def list_applications(
    identity: IdentityContext = Depends(get_current_identity),
    db: Session = Depends(get_db),
) -> list[ApplicationResponse]:
    repo = ApplicationRepository(db)
    if identity.role == "admin":
        apps = repo.list_for_tenant(identity.tenant_id)
    else:
        own = repo.get_for_tenant(identity.application_id, identity.tenant_id)
        apps = [own] if own else []
    return [
        ApplicationResponse(
            id=a.id,
            tenant_id=a.tenant_id,
            name=a.name,
            status=a.status,
            created_at=a.created_at,
        )
        for a in apps
    ]


@router.post("/v1/applications", response_model=ApplicationResponse, status_code=status.HTTP_201_CREATED)
async def create_application(
    payload: ApplicationCreateRequest,
    identity: IdentityContext = Depends(require_admin),
    db: Session = Depends(get_db),
) -> ApplicationResponse:
    from backend.app.database.models import Application

    if db.get(Application, payload.id) is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"error": "APPLICATION_EXISTS", "message": f"Application '{payload.id}' already exists."},
        )
    created = ApplicationRepository(db).create_application(
        tenant_id=identity.tenant_id,
        application_id=payload.id,
        name=payload.name.strip(),
        created_by=identity.user_id,
    )
    return ApplicationResponse(
        id=created.id,
        tenant_id=created.tenant_id,
        name=created.name,
        status=created.status,
        created_at=created.created_at,
    )


@router.get("/v1/policies", response_model=list[PolicyResponse])
async def list_policies(
    policy_key: str | None = Query(default=None),
    application_id: str | None = Query(default=None),
    identity: IdentityContext = Depends(require_admin),
    db: Session = Depends(get_db),
) -> list[PolicyResponse]:
    target_app = _resolve_target_app_id(db, identity, application_id)
    repo = PolicyRepository(db)
    records = repo.list_policies(target_app, policy_key=policy_key)
    return [
        PolicyResponse(
            id=r.id,
            application_id=r.application_id,
            version=r.version,
            config=r.config_json,
            created_at=r.created_at,
        )
        for r in records
    ]


@router.put("/v1/policies/{policy_id}", response_model=PolicyResponse)
async def update_policy(
    policy_id: str,
    payload: PolicyUpdateRequest,
    application_id: str | None = Query(default=None),
    identity: IdentityContext = Depends(require_admin),
    db: Session = Depends(get_db),
) -> PolicyResponse:
    target_app = _resolve_target_app_id(db, identity, application_id)
    pii_policy = payload.config.get("pii", {})
    if not isinstance(pii_policy, dict) or (
        "protected_entities" in pii_policy and policy_pii_entities(payload.config) is None
    ):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={"error": "INVALID_PII_POLICY", "message": "Use a non-empty list of supported PII entity types."},
        )
    if str(pii_policy.get("action", "redact")).lower() not in PII_ACTIONS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={"error": "INVALID_PII_ACTION", "message": "PII action must be allow, redact, or block."},
        )
    repo = PolicyRepository(db)
    existing = repo.list_policies(target_app, policy_key=policy_id)
    if any(p.version == payload.version for p in existing):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "error": "POLICY_VERSION_EXISTS",
                "message": f"Policy '{policy_id}' version '{payload.version}' already exists; versions are immutable.",
            },
        )
    created = repo.create_policy_version(
        application_id=target_app,
        policy_key=policy_id,
        version=payload.version,
        config_json=payload.config,
        created_by=identity.user_id,
    )
    return PolicyResponse(
        id=created.id,
        application_id=created.application_id,
        version=created.version,
        config=created.config_json,
        created_at=created.created_at,
    )


@router.get("/v1/keys", response_model=list[KeySummaryResponse])
async def list_keys(
    identity: IdentityContext = Depends(require_admin),
    db: Session = Depends(get_db),
) -> list[KeySummaryResponse]:
    repo = AuthRepository(db)
    keys = repo.list_keys_for_tenant(identity.tenant_id)
    return [
        KeySummaryResponse(
            id=k.id,
            application_id=k.application_id,
            key_prefix=k.key_prefix,
            user_id=k.user_id,
            role=k.role,
            scopes=list(k.scopes or []),
            expiry=ensure_utc(k.expiry),
            revoked_at=ensure_utc(k.revoked_at),
            created_at=ensure_utc(k.created_at),
        )
        for k in keys
    ]


@router.post("/v1/keys", response_model=KeyCreateResponse, status_code=status.HTTP_201_CREATED)
async def create_key(
    payload: KeyCreateRequest,
    identity: IdentityContext = Depends(require_admin),
    db: Session = Depends(get_db),
) -> KeyCreateResponse:
    target_app = _resolve_target_app_id(db, identity, payload.application_id)
    repo = AuthRepository(db)
    record, raw_key = repo.create_api_key(
        application_id=target_app,
        user_id=payload.user_id,
        role=payload.role,
        scopes=payload.scopes,
        ttl_days=payload.ttl_days,
    )
    return KeyCreateResponse(
        id=record.id,
        application_id=record.application_id,
        key_prefix=record.key_prefix,
        user_id=record.user_id,
        role=record.role,
        scopes=list(record.scopes or []),
        expiry=ensure_utc(record.expiry),
        revoked_at=ensure_utc(record.revoked_at),
        created_at=ensure_utc(record.created_at),
        raw_key=raw_key,
    )


@router.post("/v1/keys/{key_id}/revoke")
async def revoke_key(
    key_id: str,
    identity: IdentityContext = Depends(require_admin),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    repo = AuthRepository(db)
    ok = repo.revoke_api_key(key_id, identity.tenant_id)
    if not ok:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": "KEY_NOT_FOUND", "message": "Key not found in tenant."},
        )
    return {"revoked": True, "key_id": key_id}
