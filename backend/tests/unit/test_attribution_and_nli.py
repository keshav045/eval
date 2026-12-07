"""Phase 3 tests for method attribution, benchmark attribution, NLI label mapping, and 5-way faithfulness."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from backend.app.evaluation.ingestion import load_and_normalize_report
from backend.app.evaluation.judges.nli_judge import map_probs_to_nli_dict
from backend.app.evaluation.metrics import (
    evaluate_benchmark_attribution,
    evaluate_faithfulness_claims,
    evaluate_method_attribution,
    evaluate_report_hallucinations,
    evaluate_retrieval_relevance,
)


FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures"


def test_instructrag_as_selfrag_and_rag_benchmark_as_crag_are_caught():
    raw_report = json.loads((FIXTURES_DIR / "researchlens_rag_selfrag_crag_report.json").read_text(encoding="utf-8"))
    report, _ = load_and_normalize_report(raw_report)

    attr = evaluate_method_attribution(report)
    attr_ids = {f["id"] for f in attr["findings"]}
    assert "attribution:claim_method_mismatch:claims[1]" in attr_ids
    assert "attribution:table_row_paper_mismatch:comparisonTable[1]" in attr_ids
    assert attr["foundational_sources"]["Self-RAG"]["status"] == "PARTIAL_OR_ABSTRACT_ONLY"

    bench = evaluate_benchmark_attribution(report)
    bench_ids = {f["id"] for f in bench["findings"]}
    assert "benchmark:misattribution:claims[2]" in bench_ids
    assert "benchmark:cross_passage_misattribution:comparisonTable[2].benchmarks" in bench_ids
    assert any(
        b["reported_value"] == "11.8%" and b["verdict"] == "NUMERICAL_METHOD_MISATTRIBUTION"
        for b in bench["extracted_benchmarks"]
    )


def test_retrieval_relevance_flags_deseq2_and_computes_gold_precision_recall():
    raw_report = json.loads((FIXTURES_DIR / "researchlens_rag_selfrag_crag_report.json").read_text(encoding="utf-8"))
    raw_report["gold_relevant_ids"] = ["p_rag_2020", "p_selfrag_2023", "p_crag_2024", "p_extra_missing"]
    report, _ = load_and_normalize_report(raw_report)
    rel = evaluate_retrieval_relevance(report)
    assert any(f["json_path"] == "papers[4]" and "deseq2" in f["message"].lower() for f in rel["findings"])
    assert rel["context_precision"] == 3 / len(report.papers)
    assert rel["context_recall"] == 0.75  # 3/4 gold paper IDs retrieved


def test_nli_class_index_mapping_and_5_way_claim_separation():
    # DeBERTa-v3 order: 0=contradiction, 1=entailment, 2=neutral (never treat max prob as entailment!)
    deberta_labels = {0: "CONTRADICTION", 1: "ENTAILMENT", 2: "NEUTRAL"}
    mapped = map_probs_to_nli_dict([0.82, 0.08, 0.10], deberta_labels)
    assert mapped["contradiction"] == 0.82
    assert mapped["entailment"] == 0.08
    assert mapped["neutral"] == 0.1

    with pytest.raises(ValueError, match="Ambiguous NLI label map"):
        map_probs_to_nli_dict([0.9, 0.05, 0.05], {0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"})

    # Verify 5 non-mergeable claim-level verdicts
    report, _ = load_and_normalize_report(
        {
            "question": "Compare RAG and Self-RAG methods",
            "papers": [
                {"paper_id": "p_rag", "title": "RAG (Lewis et al., 2020)", "method_focus": "RAG"},
                {"paper_id": "p_inst", "title": "InstructRAG", "method_focus": "InstructRAG"},
                {"paper_id": "p_bio", "title": "DESeq2 RNA-seq differential expression", "source_type": "off_topic"},
            ],
            "evidence_passages": [
                {"evidence_id": "ev_rag", "paper_id": "p_rag", "method": "RAG", "text": "RAG retrieves Wikipedia passages via DPR."},
                {"evidence_id": "ev_inst", "paper_id": "p_inst", "method": "InstructRAG", "text": "InstructRAG builds denoising rationales without reflection tokens."},
                {"evidence_id": "ev_bio", "paper_id": "p_bio", "text": "DESeq2 models RNA-seq gene expression counts."},
            ],
            "claims": [
                {"id": "c1", "paper_id": "p_rag", "evidence_id": "ev_rag", "method": "RAG", "text": "RAG retrieves Wikipedia passages via DPR."},
                {"id": "c2", "paper_id": "p_rag", "evidence_id": "ev_rag", "method": "RAG", "text": "RAG does not retrieve passages via DPR.", "nli": {"entailment": 0.05, "neutral": 0.05, "contradiction": 0.90}},
                {"id": "c3", "paper_id": "p_rag", "evidence_id": "ev_missing", "method": "RAG", "text": "Claim lacking evidence."},
                {"id": "c4", "paper_id": "p_inst", "evidence_id": "ev_inst", "method": "Self-RAG", "text": "Self-RAG builds denoising rationales without reflection tokens."},
                {"id": "c5", "paper_id": "p_bio", "evidence_id": "ev_bio", "text": "DESeq2 models RNA-seq counts."},
            ],
        }
    )
    attr = evaluate_method_attribution(report)
    rel = evaluate_retrieval_relevance(report)
    faith = evaluate_faithfulness_claims(report, attribution_result=attr, relevance_result=rel)
    hall = evaluate_report_hallucinations(faith)

    verdicts = [j["final_verdict"] for j in faith["claim_judgments"]]
    assert verdicts == [
        "SUPPORTED",
        "CONTRADICTED",
        "INSUFFICIENT_EVIDENCE",
        "MISATTRIBUTED_METHOD",
        "OFF_TOPIC_IRRELEVANT",
    ]
    assert faith["score"] == 0.2  # Only 1 of 5 cleanly supported
    assert hall["contradiction_count"] == 1
    assert hall["misattributed_count"] == 1
