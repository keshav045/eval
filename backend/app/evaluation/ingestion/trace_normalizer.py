"""Normalizer for optional LangSmith run/trace JSON exports alongside RAG reports."""

from __future__ import annotations

from datetime import datetime
import json
import math
from typing import Any

from backend.app.evaluation.ingestion.schema_validator import NormalizedTrace, NormalizedTraceSpan


MAX_TRACE_BYTES = 5 * 1024 * 1024


def _object(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("Trace span metadata, usage, inputs, and outputs must be JSON objects.")
    return value


def _tokens(value: Any) -> dict[str, int]:
    usage = _object(value)
    result = {}
    for key, alias in (("prompt_tokens", "input_tokens"), ("completion_tokens", "output_tokens"), ("total_tokens", "total_tokens")):
        count = usage.get(key, usage.get(alias))
        if count is not None:
            if type(count) is not int or count < 0:
                raise ValueError("Trace token counts must be nonnegative integers.")
            result[key] = count
    if result and "total_tokens" not in result:
        result["total_tokens"] = result.get("prompt_tokens", 0) + result.get("completion_tokens", 0)
    return result


def _infer_stage(name: str, explicit_stage: str | None = None) -> str:
    if explicit_stage:
        if not isinstance(explicit_stage, str):
            raise ValueError("Trace span stage must be a string.")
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
        if type(span.get(key)) in {int, float} and math.isfinite(span[key]):
            return max(0.0, float(span[key]))
    start_s = span.get("start_time")
    end_s = span.get("end_time")
    if isinstance(start_s, str) and isinstance(end_s, str):
        try:
            dt0 = datetime.fromisoformat(start_s.replace("Z", "+00:00"))
            dt1 = datetime.fromisoformat(end_s.replace("Z", "+00:00"))
            return max(0.0, round((dt1 - dt0).total_seconds() * 1000.0, 2))
        except (TypeError, ValueError):
            return None
    return None


def _flatten_runs(runs: list[dict[str, Any]], parent_id: str | None = None, depth: int = 0) -> list[dict[str, Any]]:
    if depth > 64:
        raise ValueError("Trace nesting exceeds 64 levels.")
    flat: list[dict[str, Any]] = []
    for run in runs:
        if not isinstance(run, dict):
            raise ValueError("Each trace span must be a JSON object.")
        item = dict(run)
        if parent_id and not item.get("parent_span_id") and not item.get("parent_run_id"):
            item["parent_span_id"] = parent_id
        flat.append(item)
        children = item.get("child_runs") or item.get("children") or []
        if isinstance(children, list) and children:
            rid = str(item.get("span_id") or item.get("id") or "")
            flat.extend(_flatten_runs(children, parent_id=rid or None, depth=depth + 1))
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
        except (ValueError, RecursionError) as exc:
            raise ValueError("Invalid LangSmith trace JSON.") from exc
    else:
        raw = payload
        try:
            if len(json.dumps(raw, allow_nan=False).encode("utf-8")) > MAX_TRACE_BYTES:
                raise ValueError("LangSmith trace exceeds the upload size limit.")
        except (TypeError, RecursionError) as exc:
            raise ValueError("Invalid LangSmith trace JSON.") from exc

    trace_id = "unknown"
    investigation_id = None
    project_name = ""
    status = "unknown"
    explicit_total_ms: float | None = None
    explicit_tokens: dict[str, int] = {}

    if isinstance(raw, list):
        raw_spans = _flatten_runs(raw)
    elif isinstance(raw, dict):
        trace_id = str(raw.get("trace_id") or raw.get("id") or "unknown").strip()
        declared_investigation = raw.get("investigation_id") or _object(raw.get("metadata")).get("investigation_id")
        if isinstance(declared_investigation, str):
            investigation_id = declared_investigation.strip() or None
        project_name = str(raw.get("project_name") or raw.get("session_name") or "").strip()
        status = str(raw.get("status") or ("error" if raw.get("error") else "ok")).strip()
        explicit_total_ms = _compute_duration_ms(raw)
        if type(raw.get("total_duration_ms")) in {int, float} and math.isfinite(raw["total_duration_ms"]):
            explicit_total_ms = max(0.0, float(raw["total_duration_ms"]))
        explicit_tokens = _tokens(raw.get("token_usage") or raw.get("usage_metadata"))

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
    parent_ids: dict[str, str] = {}
    observed_usage: dict[str, dict[str, int]] = {}
    seen_ids = set()

    for idx, s in enumerate(raw_spans):
        sid = str(s.get("span_id") or s.get("id") or f"span_{idx}").strip()
        pid = s.get("parent_span_id") or s.get("parent_run_id")
        if sid in seen_ids:
            raise ValueError("LangSmith trace contains duplicate span IDs.")
        seen_ids.add(sid)
        if pid:
            parent_ids[sid] = str(pid).strip()
        name = str(s.get("name") or f"span_{idx}").strip()
        stage = _infer_stage(name, s.get("stage"))
        dur = _compute_duration_ms(s)
        err = str(s["error"]).strip() if s.get("error") else None
        sp_status = str(s.get("status") or ("error" if err else "ok")).strip().lower()

        extra = _object(s.get("extra"))
        usage = _tokens(s.get("usage_metadata") or s.get("token_usage") or extra.get("token_usage"))
        if usage:
            observed_usage[sid] = usage
        pt, ct, tt = (usage.get(key, 0) for key in ("prompt_tokens", "completion_tokens", "total_tokens"))

        meta = dict(_object(s.get("metadata")))
        extra_meta = extra.get("metadata")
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
                inputs=_object(s.get("inputs")),
                outputs=_object(s.get("outputs")),
                metadata=meta,
            )
        )

    if explicit_total_ms is None and spans:
        # Sum top-level spans (without parent inside span set) to avoid double-counting nested trees
        span_ids = {sp.span_id for sp in spans}
        roots = [sp.duration_ms for sp in spans if (not sp.parent_span_id or sp.parent_span_id not in span_ids) and sp.duration_ms is not None]
        if roots:
            explicit_total_ms = round(sum(roots), 2)

    # Use the highest reported aggregate in each branch, and avoid counting its children again.
    independent = []
    for sid, usage in observed_usage.items():
        ancestors = set()
        parent = parent_ids.get(sid)
        while parent and parent not in ancestors:
            ancestors.add(parent)
            parent = parent_ids.get(parent)
        if parent or sid in ancestors:
            raise ValueError("LangSmith trace contains a cycle in its span hierarchy.")
        if not (ancestors & observed_usage.keys()):
            independent.append(usage)
    token_usage = explicit_tokens or {
        key: sum(usage.get(key, 0) for usage in independent)
        for key in ("prompt_tokens", "completion_tokens", "total_tokens")
    }

    return NormalizedTrace(
        trace_id=trace_id,
        investigation_id=investigation_id,
        project_name=project_name,
        status=status,
        total_duration_ms=explicit_total_ms,
        token_usage=token_usage,
        spans=spans,
    )
