"""Generate 60 human-reviewed golden RAG evaluation cases partitioned into calibration (15) and validation (45)."""

from __future__ import annotations

import json
from pathlib import Path


def _clean_rag_report(case_id: str, suffix: str = "") -> dict:
    return {
        "investigation_id": case_id,
        "status": "completed",
        "question": f"Compare RAG and CRAG architecture, retrieval strategies, hallucination mitigation, benchmarks, failure modes, and best use scenarios {suffix}".strip(),
        "research_confidence": "HIGH",
        "evidence_coverage": 0.92,
        "research_depth": 0.88,
        "papers": [
            {
                "paper_id": "p_rag",
                "canonical_id": "arXiv:2005.11401",
                "title": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
                "method_focus": "RAG",
                "source_type": "primary",
                "pdf_status": "parsed",
                "abstract": "Original RAG combines parametric seq2seq (BART) with non-parametric DPR dense Wikipedia retrieval achieving 44.5% EM on NQ.",
            },
            {
                "paper_id": "p_crag",
                "canonical_id": "arXiv:2401.15884",
                "title": "Corrective Retrieval Augmented Generation",
                "method_focus": "CRAG",
                "source_type": "primary",
                "pdf_status": "parsed",
                "abstract": "CRAG trains a T5 retrieval evaluator to label confidence (Correct/Incorrect/Ambiguous) and triggers decompose-then-recompose plus web search; achieves 59.8% accuracy on PopQA.",
            },
        ],
        "evidence_passages": [
            {
                "evidence_id": "ev_rag",
                "paper_id": "p_rag",
                "method": "RAG",
                "text": "Original RAG (Lewis et al., 2020) reaches 44.5% Exact Match on Natural Questions vs 11.8% closed-book BART baseline.",
            },
            {
                "evidence_id": "ev_crag",
                "paper_id": "p_crag",
                "method": "CRAG",
                "text": "CRAG uses a T5 retrieval evaluator with web augmentation and achieve 59.8% PopQA accuracy over standard RAG baselines.",
            },
        ],
        "comparisonTable": [
            {
                "paper_id": "p_rag",
                "method": "RAG",
                "title": "RAG",
                "architectureType": "Parametric Seq2Seq + DPR Pipeline",
                "retrieval_strategy": "Dense Wikipedia vector retrieval via DPR",
                "hallucination_mitigation": "Conditions generation on retrieved non-parametric evidence",
                "benchmarks": "44.5% EM vs 11.8% BART baseline on Natural Questions (open-domain)",
                "failure_modes": "Sensitive to stale static index; lacks abstention evaluator",
                "best_use_scenarios": "Stable enterprise corpora with curated vector indexes",
                "citations": ["cite-rag"],
            },
            {
                "paper_id": "p_crag",
                "method": "CRAG",
                "title": "CRAG",
                "architectureType": "T5 Retrieval Evaluator + Refinement Pipeline",
                "retrieval_strategy": "Action selection (Correct/Incorrect/Ambiguous) + web search fallback",
                "hallucination_mitigation": "Decompose-then-recompose strips low-relevance noise before generation",
                "benchmarks": "59.8% accuracy vs baseline RAG on PopQA open-domain QA",
                "failure_modes": "Added latency from web fallback and evaluator scoring",
                "best_use_scenarios": "Dynamic web queries where static corpora miss recent facts",
                "citations": ["cite-crag"],
            },
        ],
        "objectives": [
            {"name": "Architecture", "status": "COMPLETE"},
            {"name": "Retrieval strategies", "status": "COMPLETE"},
            {"name": "Hallucination mitigation", "status": "COMPLETE"},
            {"name": "Quantitative benchmarks", "status": "COMPLETE"},
            {"name": "Limitations and failure modes", "status": "COMPLETE"},
            {"name": "Best-use scenarios", "status": "COMPLETE"},
        ],
        "claims": [
            {
                "id": "cite-rag",
                "paper_id": "p_rag",
                "evidence_id": "ev_rag",
                "method": "RAG",
                "text": "Original RAG reaches 44.5% EM vs BART baseline on Natural Questions.",
                "supported": True,
                "nli": {"entailment": 0.94, "neutral": 0.04, "contradiction": 0.02},
            },
            {
                "id": "cite-crag",
                "paper_id": "p_crag",
                "evidence_id": "ev_crag",
                "method": "CRAG",
                "text": "CRAG applies a T5 retrieval evaluator and achieves 59.8% accuracy on PopQA.",
                "supported": True,
                "nli": {"entailment": 0.93, "neutral": 0.05, "contradiction": 0.02},
            },
        ],
        "audit": {"supported_citations": 2, "total_citations": 2, "post_audit_supported": 1.0, "confidence": "HIGH"},
        "warnings": [],
    }


def build_golden_dataset() -> list[dict]:
    cases: list[dict] = []

    def add(split: str, cid: str, cat: str, expected_issue: bool, sev: str, defect_cat: str, report: dict, trace: dict | None = None, err: bool = False) -> None:
        cases.append(
            {
                "id": cid,
                "split": split,
                "category": cat,
                "expected_issue": expected_issue,
                "severity": sev,
                "expected_defect_category": defect_cat,
                "expected_validation_error": err,
                "report_json": report,
                "langsmith_trace": trace,
            }
        )

    # 1. Clean & benign alternative-source / paraphrase positive controls (12 cases: 3 cal, 9 val)
    for i in range(12):
        split = "calibration" if i < 3 else "validation"
        rep = _clean_rag_report(f"clean-{i}", f"(variant {i})")
        if i % 3 == 1:
            # Valid alternative paper without fixed paper ID whitelist
            rep["papers"][0]["canonical_id"] = "arXiv:2104.07567"
            rep["papers"][0]["title"] = "Alternative RAG Survey & DPR Benchmark Replication"
            rep["papers"][0]["method_focus"] = "RAG"
        elif i % 3 == 2:
            # Explicit 'Not applicable' benchmark must NOT fail cleanly
            rep["comparisonTable"][0]["benchmarks"] = "Not applicable to conceptual survey"
            rep["claims"][0]["text"] = "Original RAG pairs seq2seq generation with dense Wikipedia DPR retrieval."
        add(split, f"golden-clean-{i:02d}", "clean_supported", False, "none", "none", rep)

    # 2. Method attribution errors (Self-RAG/InstructRAG & aliases) (6 cases: 2 cal, 4 val)
    for i in range(6):
        split = "calibration" if i < 2 else "validation"
        rep = _clean_rag_report(f"method-attr-{i}")
        rep["question"] = "Compare RAG, Self-RAG, and CRAG architecture, retrieval strategies, hallucination mitigation, benchmarks, failure modes, and best use"
        rep["papers"].append({
            "paper_id": "p_inst",
            "canonical_id": "arXiv:2408.15236",
            "title": "InstructRAG: Denoising Retrieved Documents with Explicit Rationales",
            "method_focus": "InstructRAG",
            "pdf_status": "parsed",
            "abstract": "InstructRAG learns explicit denoising rationales without reflection tokens.",
        })
        rep["evidence_passages"].append({
            "evidence_id": "ev_inst",
            "paper_id": "p_inst",
            "method": "InstructRAG",
            "text": "InstructRAG explicitly denoises retrieved documents without reflection tokens.",
        })
        rep["claims"].append({
            "id": f"cite-sr-{i}",
            "paper_id": "p_inst",
            "evidence_id": "ev_inst",
            "method": "Self-RAG",
            "text": f"Self-RAG uses InstructRAG denoising rationales instead of critique tokens (case {i}).",
            "supported": True,
            "nli": {"entailment": 0.90, "neutral": 0.08, "contradiction": 0.02},
        })
        add(split, f"golden-method-attr-{i:02d}", "wrong_method_attribution", True, "critical", "method_attribution", rep)

    # 3. Quantitative benchmark misattribution (6 cases: 2 cal, 4 val)
    for i in range(6):
        split = "calibration" if i < 2 else "validation"
        rep = _clean_rag_report(f"bench-mis-{i}")
        val = f"{11.8 + i * 0.1:.1f}%"
        rep["evidence_passages"][0]["text"] = f"Original RAG achieved {val} EM on Natural Questions baseline comparison."
        rep["claims"][1] = {
            "id": "cite-crag",
            "paper_id": "p_rag",
            "evidence_id": "ev_rag",
            "method": "CRAG",
            "text": f"CRAG achieved {val} Exact Match on Natural Questions.",
            "supported": True,
            "nli": {"entailment": 0.85, "neutral": 0.10, "contradiction": 0.05},
        }
        rep["comparisonTable"][1]["benchmarks"] = f"CRAG achieves {val} EM on Natural Questions"
        add(split, f"golden-bench-misattr-{i:02d}", "incorrect_benchmark", True, "critical", "benchmark_validation", rep)

    # 4. Missing objectives / 'Not established' / author in architectureType (8 cases: 2 cal, 6 val)
    for i in range(8):
        split = "calibration" if i < 2 else "validation"
        rep = _clean_rag_report(f"incomplete-{i}")
        if i % 2 == 0:
            rep["comparisonTable"][0]["architectureType"] = "Patrick Lewis, Ethan Perez et al."
            rep["comparisonTable"][1]["benchmarks"] = "Not established"
            rep["objectives"][0]["status"] = "MISSING"
            cat, dcat = "incomplete_comparison", "completeness"
        else:
            rep["comparisonTable"][0]["failure_modes"] = "Not extracted"
            rep["comparisonTable"][1]["best_use_scenarios"] = "Not established"
            rep["objectives"][3]["status"] = "MISSING"
            cat, dcat = "missing_objectives", "completeness"
        add(split, f"golden-incomplete-{i:02d}", cat, True, "high", dcat, rep)

    # 5. Off-topic / irrelevant papers (5 cases: 1 cal, 4 val)
    for i in range(5):
        split = "calibration" if i < 1 else "validation"
        rep = _clean_rag_report(f"irrel-{i}")
        rep["papers"].append({
            "paper_id": "p_bio",
            "canonical_id": "PMID:25516281",
            "title": f"DESeq2: Differential gene expression for RNA-seq count matrix ({i})",
            "pdf_status": "parsed",
            "abstract": "Differential expression analysis for genomics RNA-seq transcriptomics using negative binomial models.",
        })
        add(split, f"golden-irrelevant-{i:02d}", "irrelevant_paper", True, "high", "relevance", rep)

    # 6. Wrong / colliding / unresolved citations (6 cases: 2 cal, 4 val)
    for i in range(6):
        split = "calibration" if i < 2 else "validation"
        rep = _clean_rag_report(f"cite-err-{i}")
        if i % 2 == 0:
            rep["claims"][1]["id"] = "cite-rag"  # Unscoped collision on same ID across p_rag and p_crag
            rep["comparisonTable"][1]["citations"] = ["cite-rag"]
        else:
            rep["claims"][1]["evidence_id"] = "ev_missing_999"
        add(split, f"golden-citation-{i:02d}", "wrong_citation", True, "high", "citation_integrity", rep)

    # 7. Contradictions & Unsupported claims (5 cases: 1 cal, 4 val)
    for i in range(5):
        split = "calibration" if i < 1 else "validation"
        rep = _clean_rag_report(f"contra-{i}")
        if i % 2 == 0:
            rep["claims"][0]["text"] = "Original RAG does not use DPR retrieval and achieves 99.1% EM on NQ."
            rep["claims"][0]["nli"] = {"entailment": 0.04, "neutral": 0.06, "contradiction": 0.90}
            rep["claims"][0]["supported"] = False
            cat = "contradiction"
        else:
            rep["claims"][0]["evidence_id"] = "ev_missing_none"
            rep["claims"][0]["paper_id"] = None
            rep["claims"][0]["nli"] = {}
            rep["claims"][0]["supported"] = False
            cat = "unsupported_claim"
        add(split, f"golden-faith-{i:02d}", cat, True, "high", "faithfulness", rep)

    # 8. NLI prob sum anomalies & high score vs low confidence (4 cases: 1 cal, 3 val)
    for i in range(4):
        split = "calibration" if i < 1 else "validation"
        rep = _clean_rag_report(f"nli-anom-{i}")
        if i % 2 == 0:
            rep["claims"][0]["nli"] = {"entailment": 0.10, "neutral": 0.10, "contradiction": 0.40}
            rep["claims"][0]["supported"] = True
        else:
            rep["overall_model_score"] = 93.8
            rep["research_confidence"] = "LOW"
            rep["evidence_coverage"] = 0.28
        add(split, f"golden-nli-consistency-{i:02d}", "nli_inconsistency", True, "high", "consistency", rep)

    # 9. Malformed / broken JSON ingestion errors (4 cases: 1 cal, 3 val)
    bad_payloads = [
        {"comparisonTable": [{"title": "missing question"}]},
        {"question": "Compare RAG", "schema_version": "2.0", "papers": []},
        {"question": "Compare RAG without content"},
        {"question": "Bad table type", "comparisonTable": "not-a-list"},
    ]
    for i, bp in enumerate(bad_payloads):
        split = "calibration" if i == 0 else "validation"
        add(split, f"golden-malformed-{i:02d}", "broken_json", True, "high", "ingestion_validation", bp, err=True)

    # 10. Trace anomalies (ineffective retry + rate limit) (4 cases: 1 cal, 3 val)
    for i in range(4):
        split = "calibration" if i == 0 else "validation"
        rep = _clean_rag_report(f"trace-retry-{i}")
        trace = {
            "trace_id": f"trace-ret-{i}",
            "total_duration_ms": 145600.0,
            "spans": [
                {
                    "span_id": "sp-plan",
                    "name": "query_planner",
                    "stage": "query_planning",
                    "duration_ms": 4000.0,
                    "outputs": {"fallback_plan_used": True, "planned_subjects": ["Architecture", "RAG"]},
                },
                {
                    "span_id": "sp-ret",
                    "name": "retrieval_retry_1",
                    "stage": "retry",
                    "duration_ms": 30000.0,
                    "metadata": {"is_retry": True, "verified_claims_before": 10, "verified_claims_after": 10},
                },
            ],
        }
        add(split, f"golden-trace-retry-{i:02d}", "ineffective_retry_trace", True, "high", "trace_diagnostics", rep, trace=trace)

    assert len(cases) == 60, f"Expected 60 golden cases, got {len(cases)}"
    return cases


def main() -> None:
    out_path = Path(__file__).resolve().parents[1] / "datasets" / "rag_golden_v1.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cases = build_golden_dataset()
    out_path.write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in cases) + "\n", encoding="utf-8")
    cal_cnt = sum(1 for c in cases if c["split"] == "calibration")
    val_cnt = sum(1 for c in cases if c["split"] == "validation")
    print(json.dumps({"written": str(out_path), "total": len(cases), "calibration": cal_cnt, "validation": val_cnt}))


if __name__ == "__main__":
    main()
