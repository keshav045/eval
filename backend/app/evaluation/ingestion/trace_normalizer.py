"""Normalizer for optional LangSmith run/trace JSON exports alongside ResearchLens reports."""

from __future__ import annotations

from datetime import datetime
import json
from typing import Any

from backend.app.evaluation.ingestion.schema_validator import NormalizedTrace, NormalizedTraceSpan


MAX_TRACE_BYTES = 5 * 1024 * 1024


def _infer_stage(name: str, explicit_stage: str | None = None) -> str:
    if explicit_stage:
        return explicit_stage.strip().lower()
    low = (name or "").lower()
    if "retry" in low:
        return "retry"
    if "plan" in low or "decompose" in low:
        return "query_planning"
    if "rerank" in low or "nli" in low or "verify" in low or "verif" in low:
        return "verification"
    if "audit" in low:
        return "audit"
    if "repair" in low or "prune" in low:
        return "repair"
    if "retriev" in low or "search" in low or "scholar" in low or "fetch" in low:
        return "retrieval"
    if "synth" in low or "generat" in low or "write" in low or "llm" in low:
        return "generation"
    return "other"


def _compute_duration_ms(span: dict[str, Any]) -> float | None:
    for key in ("duration_ms", "latency_ms", "elapsed_ms"):
        if isinstance(span.get(key), (int, float)):
            return max(0.0, float(span[key]))
    start_s = span.get("start_time")
    end_s = span.get("end_time")
    if isinstance(start_s, str) and isinstance(end_s, str):
        try:
            dt0 = datetime.fromisoformat(start_s.replace("Z", "+00:00"))
            dt1 = datetime.fromisoformat(end_s.replace("Z", "+00:00"))
            return max(0.0, round((dt1 - dt0).total_seconds() * 1000.0, 2))
        except ValueError:
            return None
    return None


def _flatten_runs(runs: list[dict[str, Any]], parent_id: str | None = None) -> list[dict[str, Any]]:
    flat: list[dict[str, Any]] = []
    for run in runs:
        if not isinstance(run, dict):
            continue
        item = dict(run)
        if parent_id and not item.get("parent_span_id") and not item.get("parent_run_id"):
            item["parent_span_id"] = parent_id
        flat.append(item)
        children = item.get("child_runs") or item.get("children") or []
        if isinstance(children, list) and children:
            rid = str(item.get("span_id") or item.get("id") or "")
            flat.extend(_flatten_runs(children, parent_id=rid or None))
    return flat


def normalize_langsmith_trace(payload: dict[str, Any] | list[Any] | str) -> NormalizedTrace:
    """Normalize flat spans, LangSmith nested run trees, or span lists into NormalizedTrace."""
    if isinstance(payload, str):
        if len(payload.encode("utf-8", errors="ignore")) > MAX_TRACE_BYTES:
            raise ValueError(f"LangSmith trace exceeds maximum size of {MAX_TRACE_BYTES} bytes.")
        cleaned = payload.lstrip("\ufeff").strip()
        if not cleaned:
            raise ValueError("LangSmith trace payload cannot be empty.")
        try:
            raw = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid LangSmith trace JSON ({exc.msg}).") from exc
    else:
        raw = payload

    trace_id = "unknown"
    project_name = ""
    status = "unknown"
    explicit_total_ms: float | None = None
    explicit_tokens: dict[str, int] = {}

    if isinstance(raw, list):
        raw_spans = _flatten_runs(raw)
    elif isinstance(raw, dict):
        trace_id = str(raw.get("trace_id") or raw.get("id") or "unknown").strip()
        project_name = str(raw.get("project_name") or raw.get("session_name") or "").strip()
        status = str(raw.get("status") or ("error" if raw.get("error") else "ok")).strip()
        explicit_total_ms = _compute_duration_ms(raw)
        if isinstance(raw.get("total_duration_ms"), (int, float)):
            explicit_total_ms = max(0.0, float(raw["total_duration_ms"]))
        tok = raw.get("token_usage") or raw.get("usage_metadata") or {}
        if isinstance(tok, dict):
            for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
                if isinstance(tok.get(k), (int, float)):
                    explicit_tokens[k] = int(tok[k])

        if isinstance(raw.get("spans"), list):
            raw_spans = _flatten_runs(raw["spans"])
        elif isinstance(raw.get("runs"), list):
            raw_spans = _flatten_runs(raw["runs"])
        elif isinstance(raw.get("child_runs"), list) or raw.get("name"):
            raw_spans = _flatten_runs([raw])
        else:
            raw_spans = []
    else:
        raise ValueError("LangSmith trace must be a JSON object or span array.")

    spans: list[NormalizedTraceSpan] = []
    prompt_sum = completion_sum = total_sum = 0

    for idx, s in enumerate(raw_spans):
        sid = str(s.get("span_id") or s.get("id") or f"span_{idx}").strip()
        pid = s.get("parent_span_id") or s.get("parent_run_id")
        name = str(s.get("name") or f"span_{idx}").strip()
        stage = _infer_stage(name, s.get("stage"))
        dur = _compute_duration_ms(s)
        err = str(s["error"]).strip() if s.get("error") else None
        sp_status = str(s.get("status") or ("error" if err else "ok")).strip().lower()

        usage = s.get("usage_metadata") or s.get("token_usage") or (s.get("extra") or {}).get("token_usage") or {}
        pt = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0) if isinstance(usage, dict) else 0
        ct = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0) if isinstance(usage, dict) else 0
        tt = int(usage.get("total_tokens") or (pt + ct)) if isinstance(usage, dict) else 0
        prompt_sum += pt
        completion_sum += ct
        total_sum += tt

        meta = dict(s.get("metadata") or {})
        extra_meta = (s.get("extra") or {}).get("metadata")
        if isinstance(extra_meta, dict):
            meta = {**extra_meta, **meta}

        spans.append(
            NormalizedTraceSpan(
                span_id=sid,
                parent_span_id=str(pid).strip() if pid else None,
                name=name,
                stage=stage,
                run_type=str(s.get("run_type") or "chain").strip().lower(),
                duration_ms=dur,
                status=sp_status,
                error=err,
                prompt_tokens=pt,
                completion_tokens=ct,
                total_tokens=tt,
                inputs=dict(s.get("inputs") or {}),
                outputs=dict(s.get("outputs") or {}),
                metadata=meta,
            )
        )

    if explicit_total_ms is None and spans:
        # Sum top-level spans (without parent inside span set) to avoid double-counting nested trees
        span_ids = {sp.span_id for sp in spans}
        roots = [sp.duration_ms for sp in spans if (not sp.parent_span_id or sp.parent_span_id not in span_ids) and sp.duration_ms is not None]
        if roots:
            explicit_total_ms = round(sum(roots), 2)

    token_usage = {
        "prompt_tokens": explicit_tokens.get("prompt_tokens", prompt_sum),
        "completion_tokens": explicit_tokens.get("completion_tokens", completion_sum),
        "total_tokens": explicit_tokens.get("total_tokens", total_sum),
    }

    return NormalizedTrace(
        trace_id=trace_id,
        project_name=project_name,
        status=status,
        total_duration_ms=explicit_total_ms,
        token_usage=token_usage,
        spans=spans,
    )
