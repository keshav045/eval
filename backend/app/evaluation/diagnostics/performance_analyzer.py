"""Pipeline and evaluator performance, stage bottleneck, token, and cache analyzer (Sections 12 & 16)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from backend.app.evaluation.ingestion.schema_validator import NormalizedResearchReport, NormalizedTrace
from backend.app.evaluation.metrics.security_metrics import percentile


def _classify_stage_name(raw_name: str) -> str:
    low = (raw_name or "").lower()
    if "retry" in low or "rewrite_attempt" in low:
        return "retry"
    if "plan" in low or "decompose" in low:
        return "query_planning"
    if "audit" in low:
        return "audit"
    if "repair" in low or "prune" in low:
        return "repair"
    if "verif" in low or "rerank" in low or "nli" in low:
        return "verification"
    if "retriev" in low or "search" in low or "fetch" in low:
        return "retrieval"
    if "synth" in low or "generat" in low or "write" in low:
        return "generation"
    return "other"


def analyze_pipeline_performance(
    report: NormalizedResearchReport,
    trace: NormalizedTrace | None = None,
    *,
    evaluator_runtime_ms: float | None = None,
    judge_stats: dict[str, Any] | None = None,
    nli_cache_stats: dict[str, int] | None = None,
    retry_overhead_ms: float | None = None,
) -> dict[str, Any]:
    """Summarize traced pipeline latencies/bottlenecks alongside internal evaluator latency & cache hits."""
    stage_durations: dict[str, float] = defaultdict(float)
    error_count = 0

    if trace is not None:
        for sp in trace.spans:
            if sp.duration_ms is not None:
                stage_durations[sp.stage] += sp.duration_ms
            if sp.status == "error" or sp.error:
                error_count += 1
    elif report.stages:
        for st in report.stages:
            if not isinstance(st, dict):
                continue
            dur = st.get("duration_ms")
            if isinstance(dur, (int, float)) and dur >= 0:
                stage_durations[_classify_stage_name(str(st.get("name") or st.get("stage") or ""))] += float(dur)
            if st.get("error"):
                error_count += 1

    raw_elapsed = report.counters.get("total_elapsed_ms")
    if trace is not None:
        total_runtime_ms = trace.total_duration_ms
    elif isinstance(raw_elapsed, (int, float)) and raw_elapsed >= 0:
        total_runtime_ms = float(raw_elapsed)
    elif stage_durations:
        total_runtime_ms = round(sum(stage_durations.values()), 2)
    else:
        total_runtime_ms = None
    retrieval_latency_ms = (
        round(stage_durations.get("retrieval", 0.0) + stage_durations.get("retry", 0.0), 2)
        if ("retrieval" in stage_durations or "retry" in stage_durations)
        else None
    )
    model_latency_ms = (
        round(stage_durations["generation"], 2) if "generation" in stage_durations else None
    )

    judge_lats = list((judge_stats or {}).get("latencies_ms") or [])
    judge_latency_ms = round(sum(judge_lats), 2) if judge_lats else (
        round(stage_durations["verification"], 2) if "verification" in stage_durations else None
    )
    judge_p50_ms = percentile(judge_lats, 50) if judge_lats else None
    judge_p95_ms = percentile(judge_lats, 95) if judge_lats else None

    stage_breakdown = [
        {
            "stage": st,
            "duration_ms": round(dur, 2),
            "share_pct": round((dur / total_runtime_ms) * 100, 1) if total_runtime_ms and total_runtime_ms > 0 else None,
        }
        for st, dur in sorted(stage_durations.items(), key=lambda kv: kv[1], reverse=True)
    ]
    bottlenecks = [s for s in stage_breakdown if (s["share_pct"] or 0.0) >= 20.0]

    nli_hits = (nli_cache_stats or {}).get("cache_hits", 0)
    nli_misses = (nli_cache_stats or {}).get("cache_misses", 0)
    llm_hits = (judge_stats or {}).get("cache_hits", 0)
    llm_misses = (judge_stats or {}).get("cache_misses", 0)
    tot_hits = nli_hits + llm_hits
    tot_lookups = tot_hits + nli_misses + llm_misses
    cache_hit_rate = round(tot_hits / tot_lookups, 4) if tot_lookups > 0 else None

    return {
        "total_runtime_ms": round(total_runtime_ms, 2) if total_runtime_ms is not None else None,
        "evaluator_runtime_ms": round(evaluator_runtime_ms, 2) if evaluator_runtime_ms is not None else None,
        "model_latency_ms": model_latency_ms,
        "retrieval_latency_ms": retrieval_latency_ms,
        "judge_latency_ms": judge_latency_ms,
        "judge_p50_ms": judge_p50_ms,
        "judge_p95_ms": judge_p95_ms,
        "retry_overhead_ms": retry_overhead_ms,
        "token_usage": trace.token_usage if (trace and trace.token_usage.get("total_tokens")) else (
            {
                "prompt_tokens": (judge_stats or {}).get("prompt_tokens", 0),
                "completion_tokens": (judge_stats or {}).get("completion_tokens", 0),
                "total_tokens": (judge_stats or {}).get("total_tokens", 0),
            }
            if (judge_stats or {}).get("total_tokens")
            else None
        ),
        "cache_hit_rate": cache_hit_rate,
        "error_count": error_count + int((judge_stats or {}).get("error_count", 0)),
        "stage_breakdown": stage_breakdown,
        "bottlenecks": bottlenecks,
    }
