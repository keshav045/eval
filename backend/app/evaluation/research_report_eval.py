"""Backward-compatible ResearchLens Report Audit wrapper delegating to modular RAG Pipeline Evaluator."""

from __future__ import annotations

from typing import Any

from sqlalchemy.orm import sessionmaker

from backend.app.evaluation.ingestion import load_and_normalize_report
from backend.app.evaluation.ingestion.schema_validator import NormalizedResearchReport
from backend.app.evaluation.rag_pipeline_eval import (
    evaluate_rag_pipeline,
    execute_rag_pipeline_run,
)
from backend.app.evaluation.scoring.metric_definitions import RAG_EVALUATOR_VERSION


REPORT_AUDIT_VERSION = RAG_EVALUATOR_VERSION


STARTER_RESEARCH_REPORT_JSON: dict[str, Any] = {
    "investigation_id": "st-demo-audit-01",
    "status": "partial",
    "question": "How do reasoning language models use GRPO and post-training fine-tuning mechanisms, benchmarks, and failure modes?",
    "manifest": {
        "writer_model": "groq:llama-3.3-70b-versatile",
        "auditor_model": "groq:openai/gpt-oss-20b",
    },
    "papers": [
        {
            "paper_id": "p1",
            "title": "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning",
            "pdf_status": "parsed",
            "abstract": "Applies GRPO reinforcement learning for multi-step LLM reasoning and math benchmarks.",
        },
        {
            "paper_id": "p2",
            "title": "SFT vs RLVR in Post-Training Fine-Tuning",
            "pdf_status": "parsed",
            "abstract": "Compares supervised fine-tuning and verifiable reward RL on chain-of-thought reasoning.",
        },
        {
            "paper_id": "p3",
            "title": "Reasoning Model Failure Modes Under Distribution Shift",
            "pdf_status": "invalid_pdf_header",
            "abstract": "Fallback abstract-only record after invalid PDF header during extraction.",
        },
        {
            "paper_id": "p4",
            "title": "DESeq2: Moderated estimation of fold change and dispersion for RNA-seq count data",
            "pdf_status": "parsed",
            "abstract": "Statistical differential expression framework for genomics RNA-seq count matrices.",
        },
    ],
    "comparisonTable": [
        {
            "paper_id": "p1",
            "title": "DeepSeek-R1",
            "architectureType": "MoE Transformer Decoder",
            "mechanism": "Group Relative Policy Optimization (GRPO) without critic network",
            "benchmarks": "MATH-500 97.3%, AIME, GSM8K",
            "failure_modes": "Reward hacking and language mixing in long traces",
            "citations": ["cite-1"],
        },
        {
            "paper_id": "p2",
            "title": "SFT vs RLVR",
            "architectureType": "DeepSeek-AI et al., 2025",
            "mechanism": "Can finetune 1In practice with verifiable outcome rewards",
            "benchmarks": "GSM8K",
            "failure_modes": "Not extracted",
            "citations": ["cite-1"],
        },
        {
            "paper_id": "p3",
            "title": "Reasoning Failure Modes",
            "architectureType": "Dense Transformer",
            "mechanism": "CoT trace truncation analysis",
            "benchmarks": "Not extracted",
            "failure_modes": "Abstract-only: detailed failure breakdown missing",
            "citations": ["cite-2"],
        },
        {
            "paper_id": "p4",
            "title": "DESeq2 RNA-seq Differential Expression",
            "architectureType": "Negative Binomial GLM",
            "mechanism": "Empirical Bayes shrinkage of dispersion for differential gene expression",
            "benchmarks": "RNA-seq count simulation benchmarks",
            "failure_modes": "Low replicate count sensitivity",
            "citations": ["cite-3"],
        },
    ],
    "objectives": [
        {"name": "mechanism", "status": "COMPLETE", "notes": "GRPO & RLVR mechanisms documented"},
        {"name": "benchmarks", "status": "PARTIAL", "notes": "Missing cross-benchmark normalization on p3"},
        {"name": "failure_modes", "status": "MISSING", "notes": "PDF extraction failed on p3"},
    ],
    "claims": [
        {"id": "cite-1", "paper_id": "p1", "text": "GRPO removes the value critic model.", "supported": True},
        {"id": "cite-1", "paper_id": "p2", "text": "SFT memorizes formats while RL generalizes.", "supported": True},
        {"id": "cite-2", "paper_id": "p3", "text": "Long traces fail when truncated.", "supported": True},
        {"id": "cite-3", "paper_id": "p4", "text": "DESeq2 shrinks dispersion estimates.", "supported": True},
    ],
    "audit": {
        "writer_stage_acceptance": 0.90,
        "post_audit_supported": 1.0,
        "supported_citations": 4,
        "total_citations": 4,
        "research_depth": 0.0,
        "confidence": "high",
    },
    "warnings": [
        "429 Too Many Requests from Semantic Scholar metadata endpoint",
        "Invalid PDF header on p3; fell back to abstract-only",
    ],
}


def parse_research_report(payload: dict[str, Any] | str) -> tuple[NormalizedResearchReport, str]:
    """Validate and normalize ResearchLens JSON using Phase 2 ingestion layer."""
    return load_and_normalize_report(payload)


def score_research_report(
    report: NormalizedResearchReport | dict[str, Any],
    report_hash: str,
    *,
    expected_question: str | None = None,
    required_dimensions: list[str] | None = None,
) -> tuple[dict[str, Any], dict[str, int], list[dict[str, Any]], dict[str, Any]]:
    norm = report if isinstance(report, NormalizedResearchReport) else load_and_normalize_report(report)[0]
    return evaluate_rag_pipeline(
        report=norm,
        report_hash=report_hash,
        expected_question=expected_question,
        required_dimensions=required_dimensions,
    )


def execute_research_report_run(
    *,
    run_id: str,
    session_factory: sessionmaker,
    report: NormalizedResearchReport | dict[str, Any],
    report_hash: str,
    expected_question: str | None = None,
    required_dimensions: list[str] | None = None,
) -> None:
    norm = report if isinstance(report, NormalizedResearchReport) else load_and_normalize_report(report)[0]
    execute_rag_pipeline_run(
        run_id=run_id,
        session_factory=session_factory,
        report=norm,
        report_hash=report_hash,
        expected_question=expected_question,
        required_dimensions=required_dimensions,
    )
