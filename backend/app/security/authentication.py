"""Gateway authentication, scope authorization, and rate limiting."""

from __future__ import annotations

from collections import defaultdict, deque
from functools import lru_cache
import threading
import time
from typing import Callable
from uuid import uuid4

from fastapi import Depends, Header, HTTPException, Request, status
from redis import Redis, RedisError
from sqlalchemy.orm import Session

from backend.app.config import Settings, get_settings
from backend.app.database.repositories import ADMIN_SCOPES, AuthRepository
from backend.app.database.session import get_db
from backend.app.schemas import IdentityContext


class SlidingWindowRateLimiter:
    """Thread-safe sliding window rate limiter keyed by authenticated key ID."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._windows: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, key_id: str, limit_per_minute: int) -> tuple[bool, int]:
        now = time.monotonic()
        cutoff = now - 60.0
        with self._lock:
            q = self._windows[key_id]
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= limit_per_minute:
                retry_after = max(1, int(60.0 - (now - q[0])))
                return False, retry_after
            q.append(now)
            return True, 0

    def reset(self) -> None:
        with self._lock:
            self._windows.clear()


rate_limiter = SlidingWindowRateLimiter()

# Use Redis's clock and make the trim, count, and insert atomic across API workers.
_REDIS_RATE_LIMIT = """
local ts = redis.call('TIME')
local now = ts[1] * 1000 + math.floor(ts[2] / 1000)
redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', now - 60000)
if redis.call('ZCARD', KEYS[1]) >= tonumber(ARGV[1]) then
    local first = redis.call('ZRANGE', KEYS[1], 0, 0, 'WITHSCORES')
    return {0, math.max(1, math.ceil((tonumber(first[2]) + 60000 - now) / 1000))}
end
redis.call('ZADD', KEYS[1], now, ARGV[2])
redis.call('PEXPIRE', KEYS[1], 60000)
return {1, 0}
"""


@lru_cache(maxsize=1)
def redis_rate_limit_client(url: str) -> Redis:
    return Redis.from_url(url, socket_connect_timeout=1, socket_timeout=1)


def check_rate_limit(
    settings: Settings, limiter: SlidingWindowRateLimiter, key: str, limit_rpm: int
) -> tuple[bool, int]:
    if not settings.redis_url:
        return limiter.allow(key, limit_rpm)
    try:
        allowed, retry_after = redis_rate_limit_client(settings.redis_url).eval(
            _REDIS_RATE_LIMIT, 1, f"guardai:rate:{key}", limit_rpm, uuid4().hex
        )
    except RedisError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"error": "RATE_LIMIT_UNAVAILABLE", "message": "Rate limiting is unavailable."},
        ) from exc
    return bool(allowed), int(retry_after)


def extract_bearer_or_api_key(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> str:
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
        if token:
            return token
    if x_api_key and x_api_key.strip():
        return x_api_key.strip()
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail={"error": "AUTHENTICATION_REQUIRED", "message": "Missing valid gateway API key."},
    )


def get_current_identity(
    request: Request,
    raw_key: str = Depends(extract_bearer_or_api_key),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> IdentityContext:
    repo = AuthRepository(db)
    if raw_key.startswith("ga_ses_"):
        resolved_session = repo.get_active_session_record(raw_key)
        if resolved_session is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail={
                    "error": "INVALID_CREDENTIALS",
                    "message": "Session invalid, expired, or revoked.",
                },
            )
        session_obj, user, app, tenant = resolved_session
        subject_id = session_obj.id
        identity = IdentityContext(
            tenant_id=tenant.id,
            application_id=app.id,
            user_id=user.email[:64],
            audit_user_id=user.id,
            key_id=session_obj.id,
            role=user.role,
            scopes=list(ADMIN_SCOPES) if user.role == "admin" else ["events:read", "metrics:read"],
        )
    else:
        resolved = repo.get_active_key_record(raw_key)
        if resolved is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail={
                    "error": "INVALID_CREDENTIALS",
                    "message": "API key invalid, expired, or revoked.",
                },
            )
        api_key, app, tenant = resolved
        subject_id = api_key.id
        identity = IdentityContext(
            tenant_id=tenant.id,
            application_id=app.id,
            user_id=api_key.user_id,
            audit_user_id=api_key.id,
            key_id=api_key.id,
            role=api_key.role,
            scopes=list(api_key.scopes or []),
        )

    allowed, retry_after = check_rate_limit(settings, rate_limiter, subject_id, settings.rate_limit_rpm)
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            headers={"Retry-After": str(retry_after)},
            detail={"error": "RATE_LIMIT_EXCEEDED", "message": "Rate limit exceeded."},
        )

    request.state.identity = identity
    return identity


def require_scope(required_scope: str) -> Callable[[IdentityContext], IdentityContext]:
    def _checker(identity: IdentityContext = Depends(get_current_identity)) -> IdentityContext:
        if identity.role == "admin" or required_scope in identity.scopes:
            return identity
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "error": "INSUFFICIENT_SCOPE",
                "message": f"Missing required scope '{required_scope}'.",
            },
        )

    return _checker


def require_any_scope(*required_scopes: str) -> Callable[[IdentityContext], IdentityContext]:
    """Authorize caller keys holding any one of the accepted scopes (or tenant admins)."""

    def _checker(identity: IdentityContext = Depends(get_current_identity)) -> IdentityContext:
        if identity.role == "admin" or any(scope in identity.scopes for scope in required_scopes):
            return identity
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "error": "INSUFFICIENT_SCOPE",
                "message": f"Missing one of required scopes: {', '.join(required_scopes)}.",
            },
        )

    return _checker


def require_admin(identity: IdentityContext = Depends(get_current_identity)) -> IdentityContext:
    if identity.role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={"error": "ADMIN_REQUIRED", "message": "Administrator role is required."},
        )
    return identity
