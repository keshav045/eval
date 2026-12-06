"""Profile evaluator reliability, throughput, cache hit rates, and before/after ResearchLens audit."""

from __future__ import annotations

import json
from pathlib import Path
import time

from backend.app.evaluation.ingestion import load_and_normalize_report, normalize_langsmith_trace
from backend.app.evaluation.judges.nli_judge import NLIJudge
from backend.app.evaluation.rag_pipeline_eval import evaluate_rag_pipeline
from backend.app.evaluation.scoring.reliability_runner import run_golden_reliability_benchmark


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    report_path = root / "backend" / "tests" / "fixtures" / "researchlens_rag_selfrag_crag_report.json"
    trace_path = root / "backend" / "tests" / "fixtures" / "researchlens_rag_selfrag_crag_trace.json"

    # 1. Run Upgraded Mode B (RAG + Trace) on exact baseline fixture
    rep, r_hash = load_and_normalize_report(report_path.read_text(encoding="utf-8"))
    tr = normalize_langsmith_trace(trace_path.read_text(encoding="utf-8"))
    mode_b_metrics, _, _, _ = evaluate_rag_pipeline(rep, r_hash, trace=tr)

    # 2. Measure Validation Reliability & Throughput on 45 held-out golden cases
    rel_metrics, _, _, _ = run_golden_reliability_benchmark(split="validation")

    # 3. Profile Cold vs Warm NLI Judge Cache on representative claim-evidence pairs
    pairs = [
        (ev.text, cl.text)
        for cl in rep.claims
        for ev in rep.evidence_passages
        if cl.evidence_id == ev.evidence_id
    ] * 25  # 75 pair lookups (3 unique pairs repeated)
    nli = NLIJudge()
    t_cold0 = time.perf_counter()
    for p, h in pairs[:3]:
        nli.score_pair(p, h)
    cold_ms = (time.perf_counter() - t_cold0) * 1000.0

    t_warm0 = time.perf_counter()
    for p, h in pairs[3:]:
        nli.score_pair(p, h)
    warm_ms = (time.perf_counter() - t_warm0) * 1000.0

    summary = {
        "after_researchlens_audit": {
            "overall_rag_score_pct": mode_b_metrics["rag_quality"]["overall_rag_score_pct"],
            "grade": mode_b_metrics["rag_quality"]["grade"],
            "question_preserved_self_rag": "Self-RAG" in mode_b_metrics["report_audit"]["question"],
            "upstream_model_score_pct": mode_b_metrics["rag_quality"]["upstream_model_score_pct"],
            "research_confidence": mode_b_metrics["rag_quality"]["research_confidence"],
            "citation_resolution_rate_pct": mode_b_metrics["rag_quality"]["citation_resolution_rate_pct"],
            "attribution_accuracy_pct": mode_b_metrics["rag_quality"]["attribution_accuracy_pct"],
            "evidence_coverage_pct": mode_b_metrics["rag_quality"]["evidence_coverage_pct"],
            "benchmark_accuracy_pct": mode_b_metrics["rag_quality"]["benchmark_accuracy_pct"],
            "structural_defect_count": mode_b_metrics["rag_quality"]["structural_defect_count"],
            "quality_warning_count": mode_b_metrics["rag_quality"]["quality_warning_count"],
            "trace_total_runtime_ms": mode_b_metrics["system_performance"]["total_runtime_ms"],
            "trace_rate_limit_ratio": mode_b_metrics["trace_diagnostics"]["rate_limit_ratio"],
            "trace_ineffective_retries": mode_b_metrics["trace_diagnostics"]["retries"]["ineffective_retries"],
            "evaluator_runtime_ms": mode_b_metrics["system_performance"]["evaluator_runtime_ms"],
        },
        "golden_validation_reliability": rel_metrics["evaluation_reliability"],
        "nli_cache_benchmark": {
            "cold_3_unique_pairs_ms": round(cold_ms, 3),
            "warm_72_cached_lookups_ms": round(warm_ms, 3),
            "cache_hits": nli.cache_hits,
            "cache_misses": nli.cache_misses,
        },
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
