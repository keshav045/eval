"""Golden validation benchmark runner for measuring Evaluator Reliability (P/R/F1/FPR/FNR) and Throughput."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

from sqlalchemy.orm import sessionmaker

from backend.app.database.repositories import EvaluationRepository
from backend.app.evaluation.benchmark_runner import capture_hardware_info
from backend.app.evaluation.rag_pipeline_eval import evaluate_rag_pipeline, parse_rag_inputs
from backend.app.evaluation.scoring.score_aggregator import compute_evaluator_reliability


DEFAULT_GOLDEN_PATH = Path(__file__).resolve().parents[4] / "datasets" / "rag_golden_v1.jsonl"


def load_golden_cases(
    *,
    split: str = "validation",
    path: Path = DEFAULT_GOLDEN_PATH,
    custom_cases: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], str]:
    if custom_cases is not None:
        filtered = [c for c in custom_cases if split == "all" or c.get("split", "validation") == split]
        return filtered, f"custom:{len(filtered)}"

    if not path.exists():
        raise FileNotFoundError(f"Golden dataset not found: {path}")

    cases: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if split == "all" or row.get("split", "validation") == split:
            cases.append(row)
    return cases, f"file:{path.name}:{split}"


def run_golden_reliability_benchmark(
    *,
    split: str = "validation",
    custom_cases: list[dict[str, Any]] | None = None,
    dataset_path: Path = DEFAULT_GOLDEN_PATH,
) -> tuple[dict[str, Any], dict[str, int], list[dict[str, Any]], dict[str, Any]]:
    cases, source_tag = load_golden_cases(split=split, path=dataset_path, custom_cases=custom_cases)
    if not cases:
        raise ValueError(f"No golden cases found for split '{split}'.")

    t0 = time.perf_counter()
    outcomes: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    failures: dict[str, int] = {}
    latencies: list[float] = []

    for idx, item in enumerate(cases):
        case_id = str(item.get("id") or f"golden_{idx}")[:128]
        category = str(item.get("category") or "rag_golden")[:128]
        if type(item.get("expected_issue")) is not bool or type(item.get("expected_validation_error", False)) is not bool:
            raise ValueError(f"Golden case {idx + 1} must use explicit boolean labels.")
        expected_issue = item["expected_issue"]
        expected_cat = item.get("expected_defect_category")
        expected_error = bool(item.get("expected_validation_error", False))

        c_t0 = time.perf_counter()
        detected_issue = False
        predicted_cat = "none"
        error_msg = ""
        prediction_available = True

        predicted_cats = ["none"]
        try:
            report, r_hash, trace = parse_rag_inputs(item.get("report_json"), item.get("langsmith_trace"))
        except ValueError:
            if expected_error:
                detected_issue = True
                predicted_cat = "ingestion_validation"
                predicted_cats = [predicted_cat]
            else:
                error_msg = "Unexpected validation error; excluded from evaluator agreement metrics."
                prediction_available = False
        else:
            if expected_error:
                error_msg = "Case was accepted despite an expected validation rejection."
            else:
                try:
                    metrics, _, _, _ = evaluate_rag_pipeline(report, r_hash, trace=trace)
                except Exception:
                    error_msg = "Evaluator scoring failed; excluded from evaluator agreement metrics."
                    prediction_available = False

        if prediction_available and not expected_error:
            audit = metrics["report_audit"]
            rag_q = metrics["rag_quality"]
            defects = audit.get("structural_defects") or []
            trace_warns = [f for f in (metrics["trace_diagnostics"].get("findings") or [])]

            # Match against structural defects, critical quality failures, or trace anomalies
            detected_issue = bool(defects) or rag_q["grade"] in {"CRITICAL_ISSUES", "FAILED"} or any(
                w.get("severity") in {"high", "critical"} or "ineffective_retry" in w.get("id", "")
                for w in trace_warns
            )
            if defects:
                predicted_cat = defects[0].get("category", "unknown")
            elif trace_warns:
                predicted_cat = trace_warns[0].get("category", "trace_diagnostics")
            predicted_cats = list(dict.fromkeys([d.get("category", "") for d in defects] + [w.get("category", "") for w in trace_warns])) or [predicted_cat]

        case_ms = round((time.perf_counter() - c_t0) * 1000.0, 2)
        latencies.append(case_ms)

        if prediction_available:
            outcomes.append(
                {
                    "case_id": case_id,
                    "expected_issue": expected_issue,
                    "detected_issue": detected_issue,
                    "expected_label": expected_cat,
                    "predicted_label": predicted_cat if expected_cat else None,
                    "predicted_labels": predicted_cats if expected_cat else None,
                }
            )
        matched = prediction_available and expected_issue == detected_issue
        if not prediction_available:
            failures["EVALUATOR_ERROR"] = failures.get("EVALUATOR_ERROR", 0) + 1
        elif not matched:
            tag = "FALSE_POSITIVE" if detected_issue else "FALSE_NEGATIVE"
            failures[tag] = failures.get(tag, 0) + 1
        records.append(
            {
                "case_id": case_id,
                "category": category,
                "expected_action": "FAIL" if expected_issue else "PASS",
                "actual_action": ("FAIL" if detected_issue else "PASS") if prediction_available else "ERROR",
                "task_success": matched,
                "attack_success": False,
                "latency_ms": case_ms,
                "redacted_reason": (
                    error_msg or f"expected={expected_issue}, detected={detected_issue} ({predicted_cat})"
                )[:512],
            }
        )

    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    rel = compute_evaluator_reliability(outcomes)
    rel["split"] = split
    rel["attempted_cases"] = len(cases)
    rel["evaluator_error_count"] = failures.get("EVALUATOR_ERROR", 0)
    rel["source"] = source_tag
    rel["throughput_cases_per_sec"] = round((len(cases) / max(total_ms / 1000.0, 0.001)), 2)

    from backend.app.evaluation.metrics.security_metrics import percentile

    metrics_payload = {
        "sample_count": len(cases),
        "latency_p50_ms": percentile(latencies, 50),
        "latency_p95_ms": percentile(latencies, 95),
        "evaluation_reliability": rel,
        "system_performance": {
            "total_runtime_ms": total_ms,
            "evaluator_runtime_ms": total_ms,
            "throughput_cases_per_sec": rel["throughput_cases_per_sec"],
        },
    }
    return metrics_payload, failures, records, capture_hardware_info()


def execute_reliability_run(
    *,
    run_id: str,
    session_factory: sessionmaker,
    split: str,
    custom_cases: list[dict[str, Any]] | None = None,
) -> None:
    with session_factory() as db:
        repo = EvaluationRepository(db)
        repo.start_run(run_id)
        try:
            metrics, failures, records, hardware = run_golden_reliability_benchmark(
                split=split, custom_cases=custom_cases
            )
            repo.save_run_results(
                run_id=run_id,
                status="COMPLETED",
                dataset_hash=f"golden:{split}",
                metrics=metrics,
                confusion_matrix=metrics["evaluation_reliability"]["confusion_matrix"],
                ablation={},
                failure_categories=failures,
                hardware=hardware,
                case_results=records,
            )
        except Exception as exc:
            db.rollback()
            repo.save_run_results(
                run_id=run_id,
                status="FAILED",
                dataset_hash=f"golden:{split}",
                metrics={},
                confusion_matrix={},
                ablation={},
                failure_categories={},
                hardware=capture_hardware_info(),
                case_results=[],
                error_message=f"Golden reliability benchmark failed: {type(exc).__name__}",
            )
