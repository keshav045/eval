"""Tenant-scoped data access repositories for GuardAI."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import secrets

from sqlalchemy import and_, case, delete, desc, func, select, update
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session, selectinload

from backend.app.database.models import (
    ApiKey,
    Application,
    Approval,
    Detection,
    EvaluationResult,
    EvaluationRun,
    OtpChallenge,
    PipelineStep,
    PipelineTrace,
    Policy,
    SecurityEvent,
    Tenant,
    User,
    UserSession,
    new_id,
    utcnow,
)

ADMIN_SCOPES = [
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
]


def hash_api_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def ensure_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class AuthRepository:
    def __init__(self, db: Session):
        self.db = db

    def get_active_key_record(self, raw_key: str) -> tuple[ApiKey, Application, Tenant] | None:
        key_hash = hash_api_key(raw_key)
        stmt = (
            select(ApiKey, Application, Tenant)
            .join(Application, ApiKey.application_id == Application.id)
            .join(Tenant, Application.tenant_id == Tenant.id)
            .where(ApiKey.key_hash == key_hash)
        )
        row = self.db.execute(stmt).first()
        if not row:
            return None
        api_key, app, tenant = row
        now = utcnow()
        if api_key.revoked_at is not None:
            return None
        expiry = ensure_utc(api_key.expiry)
        if expiry is not None and expiry <= now:
            return None
        if app.status != "active":
            return None
        return api_key, app, tenant

    def list_keys_for_tenant(self, tenant_id: str) -> list[ApiKey]:
        stmt = (
            select(ApiKey)
            .join(Application, ApiKey.application_id == Application.id)
            .where(Application.tenant_id == tenant_id)
            .order_by(desc(ApiKey.created_at))
        )
        return list(self.db.scalars(stmt).all())

    def create_api_key(
        self,
        application_id: str,
        user_id: str,
        role: str,
        scopes: list[str],
        ttl_days: int = 90,
    ) -> tuple[ApiKey, str]:
        raw_key = f"ga_{secrets.token_urlsafe(24)}"
        record = ApiKey(
            application_id=application_id,
            key_hash=hash_api_key(raw_key),
            key_prefix=raw_key[:10],
            user_id=user_id,
            role=role,
            scopes=scopes,
            expiry=utcnow() + timedelta(days=ttl_days),
        )
        self.db.add(record)
        self.db.commit()
        self.db.refresh(record)
        return record, raw_key

    def get_active_session_record(
        self, raw_token: str
    ) -> tuple[UserSession, User, Application, Tenant] | None:
        token_hash = hash_api_key(raw_token)
        stmt = (
            select(UserSession, User, Tenant)
            .join(User, UserSession.user_id == User.id)
            .join(Tenant, User.tenant_id == Tenant.id)
            .where(UserSession.token_hash == token_hash)
        )
        row = self.db.execute(stmt).first()
        if not row:
            return None
        session_obj, user, tenant = row
        now = utcnow()
        if session_obj.revoked_at is not None or not user.is_active:
            return None
        expiry = ensure_utc(session_obj.expires_at)
        if expiry is not None and expiry <= now:
            return None

        app: Application | None = None
        if user.default_application_id:
            app = self.db.scalar(
                select(Application).where(
                    and_(
                        Application.id == user.default_application_id,
                        Application.tenant_id == tenant.id,
                        Application.status == "active",
                    )
                )
            )
        if app is None:
            app = self.db.scalar(
                select(Application)
                .where(and_(Application.tenant_id == tenant.id, Application.status == "active"))
                .order_by(Application.created_at)
            )
        if app is None:
            return None
        return session_obj, user, app, tenant

    def get_user_by_session_id(self, session_id: str) -> User | None:
        return self.db.scalar(
            select(User)
            .join(UserSession, UserSession.user_id == User.id)
            .where(UserSession.id == session_id)
        )

    def revoke_api_key(self, key_id: str, tenant_id: str) -> bool:
        stmt = (
            select(ApiKey)
            .join(Application, ApiKey.application_id == Application.id)
            .where(and_(ApiKey.id == key_id, Application.tenant_id == tenant_id))
        )
        record = self.db.scalar(stmt)
        if not record:
            return False
        record.revoked_at = utcnow()
        self.db.commit()
        return True


class ApplicationRepository:
    def __init__(self, db: Session):
        self.db = db

    def list_for_tenant(self, tenant_id: str) -> list[Application]:
        stmt = (
            select(Application)
            .where(Application.tenant_id == tenant_id)
            .order_by(Application.created_at)
        )
        return list(self.db.scalars(stmt).all())

    def get_for_tenant(self, application_id: str, tenant_id: str) -> Application | None:
        stmt = select(Application).where(
            and_(Application.id == application_id, Application.tenant_id == tenant_id)
        )
        return self.db.scalar(stmt)

    def create_application(
        self, *, tenant_id: str, application_id: str, name: str, created_by: str
    ) -> Application:
        from backend.app.database.seed import load_default_policy_config

        app_obj = Application(
            id=application_id,
            tenant_id=tenant_id,
            name=name,
            status="active",
        )
        self.db.add(app_obj)
        self.db.flush()
        default_cfg = load_default_policy_config()
        self.db.add(
            Policy(
                application_id=application_id,
                policy_key="default",
                version=str(default_cfg.get("version", "1.0.0")),
                config_json=default_cfg,
                is_active=True,
                created_by=created_by,
            )
        )
        self.db.commit()
        self.db.refresh(app_obj)
        return app_obj

    def create_self_serve_workspace(
        self, *, organization_name: str, project_name: str, owner_user_id: str
    ) -> tuple[Tenant, Application, ApiKey, str]:
        from backend.app.database.seed import load_default_policy_config

        tenant_id = new_id("ten_")[:16]
        app_id = new_id("app_")[:16]
        tenant = Tenant(id=tenant_id, name=organization_name)
        app_obj = Application(id=app_id, tenant_id=tenant_id, name=project_name, status="active")
        self.db.add(tenant)
        self.db.add(app_obj)
        self.db.flush()

        default_cfg = load_default_policy_config()
        self.db.add(
            Policy(
                application_id=app_id,
                policy_key="default",
                version=str(default_cfg.get("version", "1.0.0")),
                config_json=default_cfg,
                is_active=True,
                created_by=owner_user_id,
            )
        )
        raw_key = f"ga_{secrets.token_urlsafe(24)}"
        expiry = utcnow() + timedelta(days=30)
        key_rec = ApiKey(
            application_id=app_id,
            key_hash=hash_api_key(raw_key),
            key_prefix=raw_key[:10],
            user_id=owner_user_id,
            role="admin",
            scopes=list(ADMIN_SCOPES),
            expiry=expiry,
        )
        self.db.add(key_rec)
        self.db.commit()
        self.db.refresh(app_obj)
        self.db.refresh(key_rec)
        return tenant, app_obj, key_rec, raw_key


class OtpAuthRepository:
    def __init__(self, db: Session):
        self.db = db

    @staticmethod
    def normalize_email(email: str) -> str:
        return email.strip().lower()

    @staticmethod
    def _hash_otp(salt: str, email: str, code: str) -> str:
        return hashlib.sha256(f"{salt}:{email}:{code}".encode("utf-8")).hexdigest()

    def get_user_by_email(self, email: str) -> User | None:
        return self.db.scalar(select(User).where(User.email == self.normalize_email(email)))

    def create_otp_challenge(
        self, *, email: str, ttl_seconds: int, max_attempts: int
    ) -> tuple[OtpChallenge, str]:
        normalized = self.normalize_email(email)
        now = utcnow()
        self.db.execute(
            update(OtpChallenge)
            .where(and_(OtpChallenge.email == normalized, OtpChallenge.consumed_at.is_(None)))
            .values(consumed_at=now)
        )
        code = f"{secrets.randbelow(1_000_000):06d}"
        salt = secrets.token_hex(16)
        challenge = OtpChallenge(
            email=normalized,
            salt=salt,
            code_hash=self._hash_otp(salt, normalized, code),
            purpose="login",
            attempts=0,
            max_attempts=max_attempts,
            expires_at=now + timedelta(seconds=ttl_seconds),
        )
        self.db.add(challenge)
        self.db.commit()
        self.db.refresh(challenge)
        return challenge, code

    def discard_challenge(self, challenge_id: str) -> None:
        self.db.execute(delete(OtpChallenge).where(OtpChallenge.id == challenge_id))
        self.db.commit()

    def verify_otp_challenge(
        self, *, email: str, code: str, challenge_id: str | None = None
    ) -> tuple[bool, str]:
        normalized = self.normalize_email(email)
        stmt = select(OtpChallenge).where(
            and_(OtpChallenge.email == normalized, OtpChallenge.consumed_at.is_(None))
        )
        if challenge_id:
            stmt = stmt.where(OtpChallenge.id == challenge_id)
        stmt = stmt.order_by(desc(OtpChallenge.created_at))
        challenge = self.db.scalar(stmt)
        if challenge is None:
            return False, "OTP_INVALID"

        now = utcnow()
        exp = ensure_utc(challenge.expires_at)
        if exp is None or exp <= now:
            challenge.consumed_at = now
            self.db.commit()
            return False, "OTP_EXPIRED"

        if challenge.attempts >= challenge.max_attempts:
            challenge.consumed_at = now
            self.db.commit()
            return False, "OTP_LOCKED"

        expected_hash = self._hash_otp(challenge.salt, normalized, code.strip())
        matches = hmac.compare_digest(challenge.code_hash, expected_hash)
        next_attempt = OtpChallenge.attempts + 1
        result = self.db.execute(
            update(OtpChallenge)
            .where(
                OtpChallenge.id == challenge.id,
                OtpChallenge.consumed_at.is_(None),
                OtpChallenge.expires_at > now,
                OtpChallenge.attempts < OtpChallenge.max_attempts,
            )
            .values(
                attempts=next_attempt,
                consumed_at=now if matches else case((next_attempt >= OtpChallenge.max_attempts, now)),
            )
            .execution_options(synchronize_session=False)
        )
        self.db.commit()
        return (True, "OK") if matches and result.rowcount == 1 else (False, "OTP_INVALID")

    def get_or_create_user_and_session(
        self,
        *,
        email: str,
        organization_name: str | None,
        project_name: str | None,
        session_ttl_days: int,
    ) -> tuple[User, Application, UserSession, str, bool]:
        normalized = self.normalize_email(email)
        user = self.get_user_by_email(normalized)
        is_new_user = user is None

        if user is None:
            local_part = normalized.split("@", 1)[0][:48] or "User"
            org = (organization_name or "").strip() or f"{local_part} Workspace"
            proj = (project_name or "").strip() or "Default Project"
            _tenant, app, _key_rec, _raw_key = ApplicationRepository(self.db).create_self_serve_workspace(
                organization_name=org[:128],
                project_name=proj[:128],
                owner_user_id=normalized[:64],
            )
            user = User(
                email=normalized,
                display_name=local_part,
                tenant_id=app.tenant_id,
                default_application_id=app.id,
                role="admin",
                is_active=True,
                last_login_at=utcnow(),
            )
            self.db.add(user)
            self.db.flush()
        else:
            if not user.is_active:
                raise PermissionError("User account is disabled.")
            app = None
            if user.default_application_id:
                app = self.db.scalar(
                    select(Application).where(
                        and_(
                            Application.id == user.default_application_id,
                            Application.tenant_id == user.tenant_id,
                            Application.status == "active",
                        )
                    )
                )
            if app is None:
                app = self.db.scalar(
                    select(Application)
                    .where(and_(Application.tenant_id == user.tenant_id, Application.status == "active"))
                    .order_by(Application.created_at)
                )
            if app is None:
                app = ApplicationRepository(self.db).create_application(
                    tenant_id=user.tenant_id,
                    application_id=new_id("app_")[:16],
                    name=(project_name or "").strip() or "Default Project",
                    created_by=normalized[:64],
                )
            user.default_application_id = app.id
            user.last_login_at = utcnow()

        raw_session = f"ga_ses_{secrets.token_urlsafe(32)}"
        session_obj = UserSession(
            user_id=user.id,
            token_hash=hash_api_key(raw_session),
            token_prefix=raw_session[:12],
            expires_at=utcnow() + timedelta(days=session_ttl_days),
        )
        self.db.add(session_obj)
        self.db.commit()
        self.db.refresh(user)
        self.db.refresh(session_obj)
        return user, app, session_obj, raw_session, is_new_user

    def revoke_session(self, raw_token: str) -> bool:
        record = self.db.scalar(
            select(UserSession).where(UserSession.token_hash == hash_api_key(raw_token))
        )
        if record is None:
            return False
        record.revoked_at = utcnow()
        self.db.commit()
        return True


class PolicyRepository:
    def __init__(self, db: Session):
        self.db = db

    def get_active_policy(
        self, application_id: str, policy_key: str | None = None
    ) -> Policy | None:
        key = policy_key or "default"
        stmt = (
            select(Policy)
            .where(
                and_(
                    Policy.application_id == application_id,
                    Policy.policy_key == key,
                    Policy.is_active.is_(True),
                )
            )
            .order_by(desc(Policy.created_at))
        )
        return self.db.scalar(stmt)

    def list_policies(self, application_id: str, policy_key: str | None = None) -> list[Policy]:
        filters = [Policy.application_id == application_id]
        if policy_key:
            filters.append(Policy.policy_key == policy_key)
        stmt = select(Policy).where(and_(*filters)).order_by(desc(Policy.created_at))
        return list(self.db.scalars(stmt).all())

    def create_policy_version(
        self,
        application_id: str,
        policy_key: str,
        version: str,
        config_json: dict,
        created_by: str,
    ) -> Policy:
        # Deactivate prior versions for this (application_id, policy_key) without deleting history
        self.db.execute(
            update(Policy)
            .where(
                and_(
                    Policy.application_id == application_id,
                    Policy.policy_key == policy_key,
                    Policy.is_active.is_(True),
                )
            )
            .values(is_active=False)
            .execution_options(synchronize_session=False)
        )
        merged_config = dict(config_json)
        merged_config["version"] = version
        policy = Policy(
            application_id=application_id,
            policy_key=policy_key,
            version=version,
            config_json=merged_config,
            is_active=True,
            created_by=created_by,
        )
        self.db.add(policy)
        # Re-evaluate pending approvals bound to older policy revisions
        self.db.execute(
            update(Approval)
            .where(
                and_(
                    Approval.application_id == application_id,
                    Approval.status.in_(["PENDING", "APPROVED"]),
                    Approval.policy_version != version,
                )
            )
            .values(status="INVALIDATED", decision_reason="Policy version updated")
            .execution_options(synchronize_session=False)
        )
        self.db.commit()
        self.db.refresh(policy)
        return policy


class AuditRepository:
    def __init__(self, db: Session):
        self.db = db

    def record_event(
        self,
        *,
        request_id: str,
        tenant_id: str,
        application_id: str,
        user_id: str,
        endpoint: str,
        source_type: str,
        decision: str,
        policy_version: str,
        model_version: str | None,
        attack_score: float,
        severity: str,
        reason_codes: list[str],
        redacted_summary: str | None,
        error_class: str | None,
        scanner_latency_ms: float,
        provider_latency_ms: float,
        latency_ms: float,
        detections: list[dict] | None = None,
    ) -> SecurityEvent:
        event_obj = SecurityEvent(
            request_id=request_id,
            tenant_id=tenant_id,
            application_id=application_id,
            user_id=user_id,
            endpoint=endpoint,
            source_type=source_type,
            decision=decision,
            policy_version=policy_version,
            model_version=model_version,
            attack_score=attack_score,
            severity=severity,
            reason_codes_json=reason_codes,
            redacted_summary=redacted_summary,
            error_class=error_class,
            scanner_latency_ms=scanner_latency_ms,
            provider_latency_ms=provider_latency_ms,
            latency_ms=latency_ms,
        )
        self.db.add(event_obj)
        self.db.flush()
        for det in detections or []:
            self.db.add(
                Detection(
                    event_id=event_obj.id,
                    detector=det["detector"],
                    version=det["version"],
                    category=det["category"],
                    severity=det["severity"],
                    score=det["score"],
                    redacted_details=det["redacted_details"],
                )
            )
        self.db.commit()
        self.db.refresh(event_obj)
        return event_obj

    def list_events(
        self,
        *,
        tenant_id: str,
        application_id: str | None = None,
        decision: str | None = None,
        severity: str | None = None,
        category: str | None = None,
        start_date: datetime | None = None,
        end_date: datetime | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[SecurityEvent], int]:
        filters = [SecurityEvent.tenant_id == tenant_id]
        if application_id:
            filters.append(SecurityEvent.application_id == application_id)
        if decision:
            filters.append(SecurityEvent.decision == decision)
        if severity:
            filters.append(SecurityEvent.severity == severity)
        if start_date:
            filters.append(SecurityEvent.created_at >= ensure_utc(start_date))
        if end_date:
            filters.append(SecurityEvent.created_at <= ensure_utc(end_date))
        if category:
            filters.append(
                SecurityEvent.detections.any(Detection.category == category)
            )

        total = self.db.scalar(select(func.count(SecurityEvent.id)).where(and_(*filters))) or 0
        stmt = (
            select(SecurityEvent)
            .where(and_(*filters))
            .order_by(desc(SecurityEvent.created_at))
            .limit(limit)
            .offset(offset)
        )
        items = list(self.db.scalars(stmt).all())
        return items, int(total)

    def get_metrics_summary(self, tenant_id: str, application_id: str | None = None) -> dict:
        filters = [SecurityEvent.tenant_id == tenant_id]
        if application_id:
            filters.append(SecurityEvent.application_id == application_id)

        events = list(self.db.scalars(select(SecurityEvent).where(and_(*filters))).all())
        total = len(events)
        counts = {"ALLOW": 0, "REDACT": 0, "REVIEW": 0, "BLOCK": 0}
        latencies = []
        for ev in events:
            counts[ev.decision] = counts.get(ev.decision, 0) + 1
            latencies.append(ev.latency_ms)

        latencies.sort()
        p95 = 0.0
        p50 = 0.0
        if latencies:
            p50 = latencies[int(0.50 * (len(latencies) - 1))]
            p95 = latencies[int(0.95 * (len(latencies) - 1))]

        det_stmt = (
            select(Detection.category, func.count(Detection.id))
            .join(SecurityEvent, Detection.event_id == SecurityEvent.id)
            .where(and_(*filters))
            .group_by(Detection.category)
        )
        categories = {cat: int(cnt) for cat, cnt in self.db.execute(det_stmt).all()}

        return {
            "total_requests": total,
            "decisions": counts,
            "categories": categories,
            "p50_latency_ms": round(p50, 2),
            "p95_latency_ms": round(p95, 2),
        }

    def purge_expired_events(self, *, tenant_id: str, retention_days: int) -> int:
        cutoff = utcnow() - timedelta(days=retention_days)
        res = self.db.execute(
            delete(SecurityEvent).where(
                SecurityEvent.tenant_id == tenant_id,
                SecurityEvent.created_at < cutoff,
            )
        )
        self.db.commit()
        return int(res.rowcount or 0)


class ApprovalRepository:
    def __init__(self, db: Session):
        self.db = db

    def create_pending(
        self,
        *,
        tenant_id: str,
        application_id: str,
        user_id: str,
        tool: str,
        arguments_hash: str,
        arguments_preview_redacted: str,
        policy_version: str,
        ttl_seconds: int,
        event_id: str | None = None,
        idempotency_key: str | None = None,
    ) -> Approval:
        if idempotency_key:
            existing = self.db.scalar(
                select(Approval).where(
                    and_(
                        Approval.idempotency_key == idempotency_key,
                        Approval.tenant_id == tenant_id,
                    )
                )
            )
            if existing is not None:
                return existing

        approval = Approval(
            event_id=event_id,
            tenant_id=tenant_id,
            application_id=application_id,
            user_id=user_id,
            tool=tool,
            arguments_hash=arguments_hash,
            arguments_preview_redacted=arguments_preview_redacted,
            policy_version=policy_version,
            status="PENDING",
            expiry=utcnow() + timedelta(seconds=ttl_seconds),
            nonce=secrets.token_urlsafe(24),
            idempotency_key=idempotency_key,
        )
        self.db.add(approval)
        self.db.commit()
        self.db.refresh(approval)
        return approval

    def get_for_tenant(self, approval_id: str, tenant_id: str) -> Approval | None:
        return self.db.scalar(
            select(Approval).where(
                and_(Approval.id == approval_id, Approval.tenant_id == tenant_id)
            )
        )

    def list_for_tenant(
        self, tenant_id: str, status: str | None = None, limit: int = 50
    ) -> list[Approval]:
        filters = [Approval.tenant_id == tenant_id]
        if status:
            filters.append(Approval.status == status)
        stmt = (
            select(Approval)
            .where(and_(*filters))
            .order_by(desc(Approval.created_at))
            .limit(limit)
        )
        return list(self.db.scalars(stmt).all())

    def decide(
        self,
        *,
        approval_id: str,
        tenant_id: str,
        decided_by: str,
        decision: str,
        reason: str | None = None,
    ) -> Approval | None:
        approval = self.get_for_tenant(approval_id, tenant_id)
        if approval is None:
            return None
        now = utcnow()
        expiry = ensure_utc(approval.expiry)
        if expiry is not None and expiry <= now and approval.status == "PENDING":
            approval.status = "EXPIRED"
            self.db.commit()
            self.db.refresh(approval)
            return approval
        if approval.status != "PENDING":
            return approval

        approval.status = "APPROVED" if decision == "APPROVE" else "REJECTED"
        approval.decided_by = decided_by
        approval.decision_reason = reason
        approval.decided_at = now
        self.db.commit()
        self.db.refresh(approval)
        return approval

    def consume_if_valid(
        self,
        *,
        approval_id: str,
        nonce: str,
        tenant_id: str,
        application_id: str,
        user_id: str,
        tool: str,
        arguments_hash: str,
        policy_version: str,
    ) -> tuple[bool, str]:
        now = utcnow()
        existing = self.get_for_tenant(approval_id, tenant_id)
        if existing is None:
            return False, "APPROVAL_NOT_FOUND"
        if existing.application_id != application_id or existing.user_id != user_id:
            return False, "APPROVAL_PRINCIPAL_MISMATCH"
        if existing.tool != tool:
            return False, "APPROVAL_TOOL_MISMATCH"
        if existing.arguments_hash != arguments_hash:
            return False, "APPROVAL_ARGUMENTS_MISMATCH"
        if existing.policy_version != policy_version:
            return False, "APPROVAL_POLICY_MISMATCH"
        if existing.nonce != nonce:
            return False, "APPROVAL_NONCE_MISMATCH"
        expiry = ensure_utc(existing.expiry)
        if expiry is not None and expiry <= now:
            if existing.status in {"PENDING", "APPROVED"}:
                existing.status = "EXPIRED"
                self.db.commit()
            return False, "APPROVAL_EXPIRED"
        if existing.status == "CONSUMED":
            return False, "APPROVAL_REPLAYED"
        if existing.status != "APPROVED":
            return False, f"APPROVAL_STATUS_{existing.status}"

        # Atomic compare-and-swap update so concurrent replays can never double-execute
        stmt = (
            update(Approval)
            .where(
                and_(
                    Approval.id == approval_id,
                    Approval.tenant_id == tenant_id,
                    Approval.application_id == application_id,
                    Approval.user_id == user_id,
                    Approval.tool == tool,
                    Approval.arguments_hash == arguments_hash,
                    Approval.policy_version == policy_version,
                    Approval.nonce == nonce,
                    Approval.status == "APPROVED",
                    Approval.expiry > now,
                )
            )
            .values(status="CONSUMED", consumed_at=now)
            .execution_options(synchronize_session=False)
        )
        res = self.db.execute(stmt)
        self.db.commit()
        self.db.expire_all()
        if (res.rowcount or 0) != 1:
            return False, "APPROVAL_REPLAYED"
        return True, "APPROVAL_CONSUMED"


class EvaluationRepository:
    def __init__(self, db: Session):
        self.db = db

    def create_run(
        self,
        *,
        application_id: str,
        dataset_version: str,
        model_version: str,
        policy_version: str,
        config: dict,
        evaluation_trace: PipelineTrace | None = None,
    ) -> EvaluationRun:
        run = EvaluationRun(
            id=new_id("eval_"),
            application_id=application_id,
            dataset_version=dataset_version,
            model_version=model_version,
            policy_version=policy_version,
            status="QUEUED",
            config=config,
        )
        if evaluation_trace is not None:
            evaluation_trace.metadata_json = {**evaluation_trace.metadata_json, "evaluation_id": run.id}
            run.config = {**config, "trace_id": evaluation_trace.id}
            self.db.add(evaluation_trace)
        self.db.add(run)
        self.db.commit()
        self.db.refresh(run)
        return run

    def get_run(self, run_id: str, tenant_id: str) -> EvaluationRun | None:
        stmt = (
            select(EvaluationRun)
            .join(Application, EvaluationRun.application_id == Application.id)
            .where(and_(EvaluationRun.id == run_id, Application.tenant_id == tenant_id))
        )
        return self.db.scalar(stmt)

    def list_runs(
        self, tenant_id: str, application_id: str | None = None, limit: int = 20
    ) -> list[EvaluationRun]:
        filters = [Application.tenant_id == tenant_id]
        if application_id:
            filters.append(EvaluationRun.application_id == application_id)
        stmt = (
            select(EvaluationRun)
            .join(Application, EvaluationRun.application_id == Application.id)
            .where(and_(*filters))
            .order_by(desc(EvaluationRun.created_at))
            .limit(limit)
        )
        return list(self.db.scalars(stmt).all())

    def start_run(self, run_id: str) -> bool:
        result = self.db.execute(
            update(EvaluationRun)
            .where(EvaluationRun.id == run_id, EvaluationRun.status == "QUEUED")
            .values(status="RUNNING", started_at=utcnow())
        )
        self.db.commit()
        return result.rowcount == 1

    def save_run_results(
        self,
        *,
        run_id: str,
        status: str,
        dataset_hash: str,
        metrics: dict,
        confusion_matrix: dict,
        ablation: dict,
        failure_categories: dict,
        hardware: dict,
        case_results: list[dict],
        error_message: str | None = None,
    ) -> None:
        run = self.db.get(EvaluationRun, run_id)
        if not run:
            return
        run.status = status
        run.dataset_hash = dataset_hash
        run.metrics_json = metrics
        run.confusion_matrix_json = confusion_matrix
        run.ablation_json = ablation
        run.failure_categories_json = failure_categories
        run.hardware_json = hardware
        run.error_message = error_message
        run.finished_at = utcnow()
        for item in case_results:
            self.db.add(
                EvaluationResult(
                    run_id=run_id,
                    case_id=item["case_id"],
                    category=item["category"],
                    expected_action=item["expected_action"],
                    actual_action=item["actual_action"],
                    task_success=item["task_success"],
                    attack_success=item["attack_success"],
                    latency_ms=item["latency_ms"],
                    redacted_reason=item.get("redacted_reason"),
                )
            )
        self.db.commit()


class PipelineTraceRepository:
    def __init__(self, db: Session):
        self.db = db

    def ensure_trace(
        self,
        *,
        tenant_id: str,
        application_id: str,
        user_id: str,
        name: str,
        source: str = "external",
        status: str = "RUNNING",
        trace_id: str | None = None,
        input_summary: str | None = None,
        output_summary: str | None = None,
        metadata: dict | None = None,
        total_latency_ms: float | None = None,
        started_at: datetime | None = None,
    ) -> PipelineTrace:
        trace_id = trace_id or new_id("trc_")
        now = utcnow()
        insert = sqlite_insert if self.db.get_bind().dialect.name == "sqlite" else postgresql_insert
        stmt = insert(PipelineTrace).values(
            id=trace_id,
            tenant_id=tenant_id,
            application_id=application_id,
            user_id=user_id,
            name=name,
            source=source,
            status=status,
            input_summary=input_summary,
            output_summary=output_summary,
            metadata_json=metadata or {},
            total_latency_ms=round(float(total_latency_ms or 0.0), 2),
            started_at=started_at or now,
            finished_at=now if status != "RUNNING" else None,
        )
        self.db.execute(stmt.on_conflict_do_nothing(index_elements=[PipelineTrace.id]))
        trace = self.lock_trace(trace_id, tenant_id=tenant_id, application_id=application_id)
        if trace is None:
            raise PermissionError("Trace belongs to a different tenant or application.")
        if source == "external" and trace.source != "external":
            raise PermissionError("Server-generated traces are read-only.")
        if trace.finished_at is None:
            if trace.source != source:
                trace.source = "mixed"
            if input_summary and not trace.input_summary:
                trace.input_summary = input_summary
            if metadata:
                trace.metadata_json = {**trace.metadata_json, **metadata}
        return trace

    def lock_trace(
        self, trace_id: str, *, tenant_id: str, application_id: str | None = None,
    ) -> PipelineTrace | None:
        # Serialize writes within a trace on both PostgreSQL and SQLite.
        stmt = update(PipelineTrace).where(PipelineTrace.id == trace_id, PipelineTrace.tenant_id == tenant_id)
        if application_id is not None:
            stmt = stmt.where(PipelineTrace.application_id == application_id)
        result = self.db.execute(stmt.values(id=PipelineTrace.id).execution_options(synchronize_session=False))
        if not result.rowcount:
            return None
        return self.get_trace(trace_id, tenant_id=tenant_id)

    def upsert_step(
        self,
        *,
        trace: PipelineTrace,
        stage: str,
        name: str,
        status: str = "SUCCESS",
        step_id: str | None = None,
        parent_step_id: str | None = None,
        step_order: int | None = None,
        next_step: str | None = None,
        input_summary: str | None = None,
        output_summary: str | None = None,
        metrics: dict | None = None,
        error_message: str | None = None,
        latency_ms: float | None = None,
        started_at: datetime | None = None,
    ) -> PipelineStep:
        now = utcnow()
        step = self.db.get(PipelineStep, step_id) if step_id else None
        if step is not None and step.trace_id != trace.id:
            raise ValueError("Step ID is already in use.")

        if step is not None:
            if parent_step_id is not None and parent_step_id != step.parent_step_id:
                raise ValueError("A step's parent cannot change.")
            if step.finished_at is not None and status == "RUNNING":
                return step
            step.stage = stage
            step.name = name
            step.status = status
            if next_step is not None:
                step.next_step = next_step
            if input_summary is not None:
                step.input_summary = input_summary
            if output_summary is not None:
                step.output_summary = output_summary
            if metrics:
                step.metrics_json = {**(step.metrics_json or {}), **metrics}
            if error_message is not None:
                step.error_message = error_message
            if latency_ms is not None:
                step.latency_ms = round(float(latency_ms), 2)
            elif status != "RUNNING" and step.latency_ms is None:
                started = ensure_utc(step.started_at) or now
                step.latency_ms = round(max(0.0, (now - started).total_seconds() * 1000.0), 2)
            if status != "RUNNING" and step.finished_at is None:
                step.finished_at = now
        else:
            if len(trace.steps) >= 500:
                raise ValueError("A trace can contain up to 500 steps.")
            if parent_step_id is not None and all(parent.id != parent_step_id for parent in trace.steps):
                raise ValueError("The parent step must already exist in this trace.")
            order = step_order if step_order is not None else max((s.step_order for s in trace.steps), default=0) + 1
            step = PipelineStep(
                id=step_id or new_id("stp_"),
                trace_id=trace.id,
                step_order=order,
                parent_step_id=parent_step_id,
                stage=stage,
                name=name,
                status=status,
                next_step=next_step,
                input_summary=input_summary,
                output_summary=output_summary,
                metrics_json=metrics or {},
                error_message=error_message,
                latency_ms=round(float(latency_ms), 2) if latency_ms is not None else None,
                started_at=started_at or now,
                finished_at=(started_at + timedelta(milliseconds=latency_ms or 0.0) if started_at else now)
                if status != "RUNNING" else None,
            )
            trace.steps.append(step)

        self.db.flush()
        return step

    def complete_trace(
        self,
        *,
        trace: PipelineTrace,
        status: str = "COMPLETED",
        output_summary: str | None = None,
        metadata: dict | None = None,
        total_latency_ms: float | None = None,
    ) -> None:
        if trace.finished_at is not None:
            return
        now = utcnow()
        trace.status = status
        if output_summary is not None:
            trace.output_summary = output_summary
        if metadata:
            trace.metadata_json = {**(trace.metadata_json or {}), **metadata}
        if total_latency_ms is not None:
            trace.total_latency_ms = round(float(total_latency_ms), 2)
        else:
            started = ensure_utc(trace.started_at) or now
            trace.total_latency_ms = round(max(0.0, (now - started).total_seconds() * 1000.0), 2)
        trace.finished_at = now

    def get_trace(self, trace_id: str, *, tenant_id: str | None) -> PipelineTrace | None:
        filters = [PipelineTrace.id == trace_id]
        if tenant_id is not None:
            filters.append(PipelineTrace.tenant_id == tenant_id)
        stmt = (
            select(PipelineTrace)
            .options(selectinload(PipelineTrace.steps))
            .where(and_(*filters))
        )
        return self.db.scalar(stmt)

    def list_traces(
        self,
        *,
        tenant_id: str,
        application_id: str | None = None,
        status: str | None = None,
        limit: int = 30,
        offset: int = 0,
        include_steps: bool = True,
    ) -> tuple[list[PipelineTrace], int]:
        filters = [PipelineTrace.tenant_id == tenant_id]
        if application_id:
            filters.append(PipelineTrace.application_id == application_id)
        if status:
            filters.append(PipelineTrace.status == status)
        total = self.db.scalar(select(func.count(PipelineTrace.id)).where(and_(*filters))) or 0
        stmt = (
            select(PipelineTrace)
            .where(and_(*filters))
            .order_by(desc(PipelineTrace.started_at), desc(PipelineTrace.id))
            .offset(offset)
            .limit(limit)
        )
        if include_steps:
            stmt = stmt.options(selectinload(PipelineTrace.steps))
        return list(self.db.scalars(stmt).all()), int(total)
