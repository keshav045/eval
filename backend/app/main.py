"""FastAPI application entry point for GuardAI LLM Security & Evaluation Gateway."""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from redis import RedisError
from sqlalchemy import text
from starlette.concurrency import run_in_threadpool

from backend.app.api import auth, chat, evaluations, events, policies, scanning, tools, traces
from backend.app.config import get_settings
from backend.app.database.seed import seed_development_data
from backend.app.database.session import get_engine, get_session_factory, init_db
from backend.app.security.authentication import redis_rate_limit_client
from backend.app.security.classifier_runtime import get_classifier_runtime
from backend.app.security.pii_detector import PiiDetector


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    init_db()
    if settings.app_env in {"development", "test", "integration"}:
        factory = get_session_factory()
        with factory() as db:
            seed_development_data(db)
    # Warm up configured detectors before accepting traffic so first requests avoid cold-load timeouts.
    def _warmup_detectors() -> None:
        try:
            get_classifier_runtime().readiness()
        except Exception:
            pass
        if settings.enable_pii_scan and settings.app_env != "test":
            try:
                PiiDetector().is_ready()
            except Exception:
                pass

    await run_in_threadpool(_warmup_detectors)
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="GuardAI Security & Evaluation Gateway",
        version=settings.app_version,
        description=(
            "Multi-layer security gateway for LLM, RAG, and tool-enabled AI systems "
            "with reproducible evaluation benchmarks."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-API-Key"],
    )

    @app.exception_handler(RequestValidationError)
    async def _validation_exception_handler(_request: Request, exc: RequestValidationError):
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content={
                "error": "VALIDATION_ERROR",
                "message": "Malformed request payload.",
                "details": [
                    {"loc": err.get("loc"), "msg": err.get("msg"), "type": err.get("type")}
                    for err in exc.errors()
                ],
            },
        )

    app.include_router(auth.router)
    app.include_router(chat.router)
    app.include_router(scanning.router)
    app.include_router(tools.router)
    app.include_router(policies.router)
    app.include_router(events.router)
    app.include_router(traces.router)
    app.include_router(evaluations.router)

    @app.get("/health", tags=["health"])
    async def health() -> dict[str, str]:
        return {"status": "ok", "service": settings.app_name, "version": settings.app_version}

    @app.get("/ready", tags=["health"])
    async def ready() -> JSONResponse:
        db_ok = False
        try:
            with get_engine().connect() as conn:
                conn.execute(text("SELECT 1"))
            db_ok = True
        except Exception:
            db_ok = False

        clf_status = get_classifier_runtime().readiness()
        pii_ok = PiiDetector().is_ready() if settings.enable_pii_scan else True
        redis_ok = None
        if settings.redis_url:
            try:
                redis_ok = bool(redis_rate_limit_client(settings.redis_url).ping())
            except RedisError:
                redis_ok = False
        is_ready = db_ok and bool(clf_status.get("ready")) and pii_ok and redis_ok is not False
        code = status.HTTP_200_OK if is_ready else status.HTTP_503_SERVICE_UNAVAILABLE
        return JSONResponse(
            status_code=code,
            content={
                "ready": is_ready,
                "database": db_ok,
                "classifier": clf_status,
                "pii_detector": pii_ok,
                "redis": redis_ok,
            },
        )

    return app


app = create_app()
