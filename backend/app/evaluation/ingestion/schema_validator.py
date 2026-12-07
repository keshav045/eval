"""Strict Pydantic v2 schemas for normalized RAG reports and LangSmith traces."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class NormalizedPaper(BaseModel):
    model_config = ConfigDict(extra="allow")

    paper_id: str
    canonical_id: str | None = None
    doi: str | None = None
    arxiv_id: str | None = None
    pmid: str | None = None
    title: str = ""
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    source_type: str = "unknown"  # primary | secondary | off_topic | unknown
    method_focus: str | None = None
    pdf_status: str = "unknown"
    relevance_score: float | None = None
    is_relevant_gold: bool | None = None
    abstract: str = ""
    text: str = ""


class NormalizedEvidence(BaseModel):
    model_config = ConfigDict(extra="allow")

    evidence_id: str
    paper_id: str | None = None
    method: str | None = None
    text: str = ""
    section: str | None = None
    relevance_label: bool | None = None


class NormalizedClaim(BaseModel):
    model_config = ConfigDict(extra="allow")

    claim_id: str = ""
    citation_id: str = ""
    paper_id: str | None = None
    evidence_id: str | None = None
    namespace: str | None = None
    method: str | None = None
    section: str | None = None
    text: str = ""
    supported: bool | None = None
    nli: dict[str, float] = Field(default_factory=dict)


class NormalizedObjective(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: str
    status: str = "MISSING"
    notes: str = ""
    evidence_ids: list[str] = Field(default_factory=list)


class NormalizedTableRow(BaseModel):
    model_config = ConfigDict(extra="allow")

    row_index: int
    paper_id: str | None = None
    method: str | None = None
    title: str = ""
    architecture_type: str | None = None
    citation_namespace: str | None = None
    citations: list[str] = Field(default_factory=list)
    cells: dict[str, Any] = Field(default_factory=dict)


class NormalizedAudit(BaseModel):
    model_config = ConfigDict(extra="allow")

    writer_stage_acceptance: float | None = None
    post_audit_supported: float | None = None
    supported_citations: int | None = None
    total_citations: int | None = None
    initial_audit_passed: bool | None = None
    initial_audit_total: int | None = None
    initial_audit_supported: int | None = None
    final_audit_passed: bool | None = None
    statements_removed_in_repair: int = 0
    evidence_coverage: float | None = None
    research_depth: float | None = None
    confidence: str | float | None = None


class NormalizedResearchReport(BaseModel):
    model_config = ConfigDict(extra="allow")

    investigation_id: str = "unknown"
    status: str = "unknown"
    schema_version: str = "1.0"
    question: str
    target_methods: list[str] | None = None
    report_text: str = ""
    overall_model_score: float | None = None
    research_confidence: str | float | None = None
    evidence_coverage: float | None = None
    research_depth: float | None = None
    manifest: dict[str, Any] = Field(default_factory=dict)
    papers: list[NormalizedPaper] = Field(default_factory=list)
    evidence_passages: list[NormalizedEvidence] = Field(default_factory=list)
    objectives: list[NormalizedObjective] = Field(default_factory=list)
    comparison_table: list[NormalizedTableRow] = Field(default_factory=list)
    claims: list[NormalizedClaim] = Field(default_factory=list)
    citation_mappings: dict[str, Any] = Field(default_factory=dict)
    nli_results: list[dict[str, Any]] = Field(default_factory=list)
    counters: dict[str, Any] = Field(default_factory=dict)
    audit: NormalizedAudit = Field(default_factory=NormalizedAudit)
    warnings: list[str] = Field(default_factory=list)
    stages: list[dict[str, Any]] = Field(default_factory=list)
    retry_history: list[dict[str, Any]] = Field(default_factory=list)
    gold_relevant_ids: list[str] = Field(default_factory=list)
    injection_signals: list[dict[str, Any]] = Field(default_factory=list)


class NormalizedTraceSpan(BaseModel):
    model_config = ConfigDict(extra="allow")

    span_id: str
    parent_span_id: str | None = None
    name: str
    stage: str
    run_type: str = "chain"
    duration_ms: float | None = None
    status: str = "ok"
    error: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    inputs: dict[str, Any] = Field(default_factory=dict)
    outputs: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class NormalizedTrace(BaseModel):
    model_config = ConfigDict(extra="allow")

    trace_id: str = "unknown"
    investigation_id: str | None = None
    project_name: str = ""
    status: str = "unknown"
    total_duration_ms: float | None = None
    token_usage: dict[str, int] = Field(default_factory=dict)
    spans: list[NormalizedTraceSpan] = Field(default_factory=list)
