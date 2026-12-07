"""Research objective completeness and Method x Dimension coverage matrix evaluation (Section 6)."""

from __future__ import annotations

import re
from typing import Any

from backend.app.evaluation.ingestion.schema_validator import NormalizedResearchReport, NormalizedTableRow
from backend.app.evaluation.judges.rule_based_judge import (
    canonicalize_method_name,
    is_author_string_in_architecture,
    is_placeholder_value,
)
from backend.app.evaluation.metrics.method_attribution import extract_target_methods, resolve_paper_method


DEFAULT_DIMENSION_ALIASES: dict[str, tuple[str, ...]] = {
    "architecture": ("architectureType", "architecture_type", "architecture"),
    "retrieval_strategy": ("retrieval_strategy", "retrieval", "mechanism"),
    "hallucination_mitigation": ("hallucination_mitigation", "hallucination_reduction", "hallucination"),
    "benchmarks": ("benchmarks", "benchmark", "reported_result", "quantitative_benchmarks", "results", "f1Score", "mapScore"),
    "failure_modes": ("failure_modes", "limitations", "limitations_and_failure_modes"),
    "best_use_scenarios": ("best_use_scenarios", "when_to_use", "outperforms"),
}


def infer_required_dimensions(report: NormalizedResearchReport, explicit_dims: list[str] | None = None) -> list[str]:
    if explicit_dims:
        return list(dict.fromkeys(explicit_dims))
    q = report.question.lower()
    inferred: list[str] = []
    if "architecture" in q:
        inferred.append("architecture")
    if "retrieval" in q or "mechanism" in q:
        inferred.append("retrieval_strategy")
    if "hallucination" in q:
        inferred.append("hallucination_mitigation")
    if "benchmark" in q or "quantitative" in q or "performance" in q:
        inferred.append("benchmarks")
    if "limitation" in q or "failure" in q:
        inferred.append("failure_modes")
    if "outperform" in q or "situation" in q or "best" in q or "when" in q:
        inferred.append("best_use_scenarios")
    return inferred or ["retrieval_strategy", "benchmarks", "failure_modes"]


def _extract_cell_for_dimension(row: NormalizedTableRow | None, dim: str) -> Any:
    if row is None:
        return None
    aliases = DEFAULT_DIMENSION_ALIASES.get(dim, (dim,))
    for key in aliases:
        if key in row.cells and row.cells[key] is not None:
            return row.cells[key]
    return None


def _objective_is_missing(report: NormalizedResearchReport, dim: str) -> bool:
    dim_tokens = set(dim.replace("_", " ").split())
    for obj in report.objectives:
        name_toks = set(obj.name.lower().replace("-", " ").split())
        if dim_tokens & name_toks and obj.status in {"MISSING", "FAILED", "NOT_COVERED"}:
            return True
    return False


def evaluate_completeness(
    report: NormalizedResearchReport,
    *,
    required_dimensions: list[str] | None = None,
    attribution_result: dict[str, Any] | None = None,
    benchmark_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Construct the (Required Dimension x Target Method) coverage matrix and evaluate objective completeness.

    Never marks a dimension COMPLETE solely because its name or status appears in objectives metadata.
    """
    dims = infer_required_dimensions(report, required_dimensions)
    methods = extract_target_methods(report)
    findings: list[dict[str, Any]] = []
    paper_map = {p.paper_id: p for p in report.papers}

    bad_bench_locs = {
        b["location"]
        for b in (benchmark_result or {}).get("extracted_benchmarks", [])
        if b.get("verdict") in {"NUMERICAL_METHOD_MISATTRIBUTION", "UNSUPPORTED_NUMERICAL_CLAIM"}
    }

    # Evaluate declared objectives independently of blind status labels
    objective_checks: list[dict[str, Any]] = []
    for idx, obj in enumerate(report.objectives):
        objective_checks.append(
            {
                "name": obj.name,
                "reported_status": obj.status,
                "notes": obj.notes,
                "evidence_ids": obj.evidence_ids,
            }
        )
        if obj.status in {"MISSING", "FAILED", "NOT_COVERED"}:
            findings.append(
                {
                    "id": f"completeness:objectives[{idx}]",
                    "category": "completeness",
                    "defect_kind": "structural_defect",
                    "severity": "high",
                    "json_path": f"objectives[{idx}]",
                    "confidence": 0.96,
                    "message": f"Required objective '{obj.name}' reported {obj.status}: {obj.notes or 'missing coverage.'}",
                }
            )
        elif obj.status in {"PARTIAL", "INCOMPLETE", "DEGRADED"}:
            findings.append(
                {
                    "id": f"completeness:objectives[{idx}]",
                    "category": "completeness",
                    "defect_kind": "structural_defect",
                    "severity": "medium",
                    "json_path": f"objectives[{idx}]",
                    "confidence": 0.95,
                    "message": f"Objective '{obj.name}' is only PARTIAL: {obj.notes or 'incomplete coverage.'}",
                }
            )

    coverage_matrix: dict[str, dict[str, dict[str, Any]]] = {}
    matrix_credits: list[float] = []

    if methods:
        for dim in dims:
            coverage_matrix[dim] = {}
            for method in methods:
                row = next(
                    (
                        r
                        for r in report.comparison_table
                        if (canonicalize_method_name(r.method) or "").casefold() == method.casefold()
                    ),
                    None,
                )
                if row is None:
                    row = next(
                        (
                            r
                            for r in report.comparison_table
                            if not r.method and method.lower() in r.title.lower()
                        ),
                        None,
                    )
                row_path = f"comparisonTable[{row.row_index}]" if row else "comparisonTable"
                raw_val = _extract_cell_for_dimension(row, dim)
                paper = paper_map.get(row.paper_id) if (row and row.paper_id) else None
                source_method = resolve_paper_method(paper)
                method_mismatch = bool(row and source_method and source_method.casefold() != method.casefold())

                related_claims = [
                    c for c in report.claims
                    if (canonicalize_method_name(c.method) or "").casefold() == method.casefold() and c.supported is not False
                ]
                supporting_ids = list(
                    dict.fromkeys(
                        (row.citations if row else [])
                        + [c.evidence_id or c.citation_id for c in related_claims if (c.evidence_id or c.citation_id)]
                    )
                )

                val_str = str(raw_val).strip() if raw_val is not None else ""
                cell_loc = f"comparisonTable[{row.row_index}].benchmarks" if row else ""

                if isinstance(raw_val, str) and "not applicable" in val_str.lower():
                    status = "NOT_APPLICABLE"
                    explanation = "Explicitly marked not applicable to this source."
                    credit = 1.0
                elif row is None or is_placeholder_value(raw_val):
                    status = "MISSING"
                    explanation = (
                        f"Missing {dim} evidence for {method}"
                        + (f" (cell contains '{val_str}')." if val_str else ".")
                    )
                    credit = 0.0
                elif dim == "architecture" and is_author_string_in_architecture(val_str):
                    status = "MISSING"
                    explanation = f"Architecture field holds author names ('{val_str}') instead of architectural description."
                    credit = 0.0
                elif dim == "benchmarks" and cell_loc in bad_bench_locs:
                    status = "MISSING"
                    explanation = f"Benchmark entry for {method} contains a misattributed or unverified number."
                    credit = 0.0
                elif method_mismatch:
                    status = "PARTIALLY_SUPPORTED" if len(val_str) >= 12 else "MISSING"
                    explanation = (
                        f"Text describes {method} using '{source_method}' paper ('{row.paper_id}') "
                        "instead of method-specific evidence."
                    )
                    credit = 0.25 if status == "PARTIALLY_SUPPORTED" else 0.0
                elif dim == "benchmarks" and not re.search(r"\d+(?:\.\d+)?%?", val_str):
                    status = "PARTIALLY_SUPPORTED"
                    explanation = "Benchmark cell lacks quantitative metrics/values."
                    credit = 0.5
                elif not supporting_ids:
                    status = "PARTIALLY_SUPPORTED"
                    explanation = f"Cell populated for {method}, but lacks resolved supporting citation/evidence IDs."
                    credit = 0.65
                else:
                    # Do not let a single missing objective in metadata falsely mark Supported without penalty,
                    # and conversely flag if global objective marks MISSING despite partial table text.
                    status = "SUPPORTED"
                    explanation = f"Supported for {method} with {len(supporting_ids)} linked reference(s)."
                    credit = 1.0

                matrix_credits.append(credit)
                coverage_matrix[dim][method] = {
                    "status": status,
                    "evidence_ids": supporting_ids,
                    "explanation": explanation,
                    "json_path": row_path,
                }
                if status == "MISSING":
                    findings.append(
                        {
                            "id": f"completeness:matrix:{dim}:{method}",
                            "category": "completeness",
                            "defect_kind": "structural_defect",
                            "severity": "high",
                            "json_path": row_path,
                            "confidence": 0.94,
                            "message": f"Coverage matrix [{dim}][{method}] = MISSING: {explanation}",
                        }
                    )
    else:
        # Generic non-comparative fallback across table rows
        for dim in dims:
            if report.comparison_table:
                populated = sum(
                    1
                    for r in report.comparison_table
                    if not is_placeholder_value(_extract_cell_for_dimension(r, dim))
                )
                ratio = populated / len(report.comparison_table)
                matrix_credits.append(ratio)
                if ratio < 0.75:
                    findings.append(
                        {
                            "id": f"completeness:dim.{dim}",
                            "category": "completeness",
                            "defect_kind": "structural_defect",
                            "severity": "high" if ratio < 0.5 else "medium",
                            "json_path": "comparisonTable",
                            "confidence": 0.90,
                            "message": f"Required dimension '{dim}' populated in {populated}/{len(report.comparison_table)} rows.",
                        }
                    )

    if not matrix_credits and not report.objectives:
        return {
            "score": 0.0,
            "supported_cells": 0,
            "total_cells": 0,
            "coverage_matrix": {},
            "objectives": objective_checks,
            "findings": [
                {
                    "id": "completeness:no_content",
                    "category": "completeness",
                    "defect_kind": "structural_defect",
                    "severity": "high",
                    "json_path": "objectives",
                    "confidence": 0.95,
                    "message": "No objectives or coverage matrix cells present.",
                }
            ],
        }

    # Combine verified matrix coverage with genuine non-inflated objective completion
    matrix_score = sum(matrix_credits) / len(matrix_credits) if matrix_credits else 0.0
    if report.objectives:
        obj_credits = [
            1.0 if o.status in {"COMPLETE", "COMPLETED", "MET"} else (0.5 if o.status in {"PARTIAL", "INCOMPLETE"} else 0.0)
            for o in report.objectives
        ]
        obj_score = sum(obj_credits) / len(obj_credits)
        # Never allow optimistic objective labels to inflate empty matrix cells
        final_score = round(min(matrix_score if matrix_credits else obj_score, 0.7 * matrix_score + 0.3 * obj_score) if matrix_credits else obj_score, 4)
    else:
        final_score = round(matrix_score, 4)

    supported_cells = sum(
        1
        for dim_map in coverage_matrix.values()
        for cell in dim_map.values()
        if cell["status"] in {"SUPPORTED", "NOT_APPLICABLE"}
    )
    total_cells = sum(len(dim_map) for dim_map in coverage_matrix.values())

    return {
        "score": final_score,
        "supported_cells": supported_cells,
        "total_cells": total_cells,
        "coverage_matrix": coverage_matrix,
        "objectives": objective_checks,
        "findings": findings,
    }
