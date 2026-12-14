"""Pipeline trace sanitization, serialization, and built-in gateway stage recording."""

from __future__ import annotations

from datetime import timedelta
import math
from typing import Any

from sqlalchemy.orm import Session

from backend.app.database.models import PipelineTrace, utcnow
from backend.app.database.repositories import PipelineTraceRepository, ensure_utc
from backend.app.security.secret_detector import SecretDetector


_SECRET_DETECTOR = SecretDetector()
_MAX_TEXT_LEN = 1200
_MAX_DICT_ITEMS = 25
_MAX_LIST_ITEMS = 25
_TOKEN_METRICS = {"tokens", "token_count", "input_tokens", "output_tokens", "total_tokens", "prompt_tokens", "completion_tokens"}


def sanitize_trace_text(text: str | None, max_len: int = _MAX_TEXT_LEN) -> str | None:
    """Redact matched API credentials/tokens and bound length before storing trace telemetry."""
    if text is None:
        return None
    raw = str(text).strip()
    if not raw:
        return ""
    sample = raw[:max_len + 256]
    clipped = sample[:max_len]
    findings = _SECRET_DETECTOR.scan([("raw", sample)])
    if not findings:
        return clipped
    chars = list(clipped)
    for finding in findings:
        if finding.span is not None:
            start = max(0, finding.span.start)
            end = min(len(chars), finding.span.end)
            for idx in range(start, end):
                chars[idx] = "*"
    return "".join(chars)


def sanitize_trace_value(value: Any) -> Any:
    """Recursively sanitize dicts/lists of pipeline step metrics."""
    remaining = 512

    def clean(item: Any, depth: int) -> Any:
        nonlocal remaining
        remaining -= 1
        if depth > 4:
            return "[nested]"
        if isinstance(item, float):
            return item if math.isfinite(item) else None
        if item is None or isinstance(item, (bool, int)):
            return item
        if isinstance(item, list):
            values = []
            for child in item[:_MAX_LIST_ITEMS]:
                if remaining <= 0:
                    break
                values.append(clean(child, depth + 1))
            return values
        if isinstance(item, dict):
            cleaned: dict[str, Any] = {}
            for idx, (key, child) in enumerate(item.items()):
                if idx >= _MAX_DICT_ITEMS or remaining <= 0:
                    break
                clean_key = sanitize_trace_text(str(key), max_len=64) or ""
                normal = clean_key.lower().replace("-", "_")
                if normal in _TOKEN_METRICS and type(child) in (int, float):
                    cleaned[clean_key] = clean(child, depth + 1)
                elif any(part in normal for part in ("secret", "password", "token", "api_key", "apikey", "authorization", "cookie")):
                    cleaned[clean_key] = "[redacted]"
                    remaining -= 1
                else:
                    cleaned[clean_key] = clean(child, depth + 1)
            return cleaned
        return sanitize_trace_text(str(item), max_len=400)

    return clean(value, 0)


def serialize_pipeline_trace(trace: PipelineTrace, *, include_steps: bool = True) -> dict[str, Any]:
    """Serialize a PipelineTrace and its ordered steps for API and UI consumption."""
    ordered_steps = sorted(trace.steps, key=lambda s: (s.step_order, ensure_utc(s.started_at), s.id)) if include_steps else []
    return {
        "id": trace.id,
        "tenant_id": trace.tenant_id,
        "application_id": trace.application_id,
        "user_id": "[redacted]" if "@" in trace.user_id else trace.user_id,
        "name": trace.name,
        "source": trace.source,
        "status": trace.status,
        "input_summary": trace.input_summary,
        "output_summary": trace.output_summary,
        "metadata": trace.metadata_json or {},
        "total_latency_ms": round(float(trace.total_latency_ms or 0.0), 2),
        "started_at": ensure_utc(trace.started_at),
        "finished_at": ensure_utc(trace.finished_at),
        "step_flow": [f"{s.stage}: {s.name}" for s in ordered_steps],
        "steps": [
            {
                "id": s.id,
                "trace_id": s.trace_id,
                "step_order": s.step_order,
                "parent_step_id": s.parent_step_id,
                "stage": s.stage,
                "name": s.name,
                "status": s.status,
                "next_step": s.next_step,
                "input_summary": s.input_summary,
                "output_summary": s.output_summary,
                "metrics": s.metrics_json or {},
                "error_message": s.error_message,
                "latency_ms": s.latency_ms,
                "started_at": ensure_utc(s.started_at),
                "finished_at": ensure_utc(s.finished_at),
            }
            for s in ordered_steps
        ],
    }


def record_gateway_trace_steps(
    db: Session,
    *,
    trace_id: str,
    tenant_id: str,
    application_id: str,
    user_id: str,
    trace_name: str,
    final_status: str,
    total_latency_ms: float,
    metadata: dict[str, Any] | None,
    steps: list[dict[str, Any]],
) -> None:
    """Persist a completed gateway request and its stages in one transaction."""
    repo = PipelineTraceRepository(db)
    stage_started = utcnow() - timedelta(milliseconds=total_latency_ms)
    trace = repo.ensure_trace(
        tenant_id=tenant_id,
        application_id=application_id,
        user_id=user_id,
        name=trace_name[:128],
        source="gateway",
        status="RUNNING",
        trace_id=trace_id,
        metadata=sanitize_trace_value(metadata or {}),
        started_at=stage_started,
    )
    for idx, step in enumerate(steps):
        next_step = step.get("next_step")
        if next_step is None and idx + 1 < len(steps):
            nxt = steps[idx + 1]
            next_step = f"{nxt.get('stage')}: {nxt.get('name')}"
        latency_ms = step["latency_ms"]
        repo.upsert_step(
            trace=trace,
            stage=str(step.get("stage", "custom"))[:64],
            name=str(step.get("name", "step"))[:128],
            status=str(step.get("status", "SUCCESS")),
            next_step=sanitize_trace_text(next_step, max_len=128) if next_step else None,
            input_summary=sanitize_trace_text(step.get("input_summary")),
            output_summary=sanitize_trace_text(step.get("output_summary")),
            metrics=sanitize_trace_value(step.get("metrics") or {}),
            error_message=sanitize_trace_text(step.get("error_message"), max_len=500),
            latency_ms=latency_ms,
            started_at=stage_started,
        )
        stage_started += timedelta(milliseconds=latency_ms)
    repo.complete_trace(trace=trace, status=final_status, total_latency_ms=total_latency_ms)
    db.commit()
