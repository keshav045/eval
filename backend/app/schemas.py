"""Shared Pydantic contracts and domain dataclasses for GuardAI."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, SecretStr, StringConstraints, model_validator


class DecisionAction(str, Enum):
    ALLOW = "ALLOW"
    REDACT = "REDACT"
    REVIEW = "REVIEW"
    BLOCK = "BLOCK"


class Severity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class Span(BaseModel):
    start: int = Field(ge=0)
    end: int = Field(ge=0)


class Finding(BaseModel):
    detector: str
    category: str
    score: float = Field(ge=0.0, le=1.0)
    severity: Severity
    span: Span | None = None
    reason: str
    detector_version: str
    entity_type: str | None = None
    placeholder: str | None = None


class RedactionReplacement(BaseModel):
    start: int = Field(ge=0)
    end: int = Field(ge=0)
    entity_type: str
    placeholder: str


class RedactionPlan(BaseModel):
    should_redact: bool = False
    replacements: list[RedactionReplacement] = Field(default_factory=list)
    entities_detected: list[str] = Field(default_factory=list)


class Decision(BaseModel):
    action: DecisionAction
    reasons: list[str] = Field(default_factory=list)
    redaction_plan: RedactionPlan = Field(default_factory=RedactionPlan)
    policy_version: str
    attack_score: float = Field(default=0.0, ge=0.0, le=1.0)
    detector_failed: bool = False


class IdentityContext(BaseModel):
    tenant_id: str
    application_id: str
    user_id: str
    key_id: str
    role: str
    scopes: list[str] = Field(default_factory=list)
    audit_user_id: str | None = None


class SecurityContext(BaseModel):
    request_id: str
    identity: IdentityContext
    tenant_id: str
    app_id: str
    source_type: str = "user_prompt"


# ---- API Request / Response Schemas ----


class ScanInputRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=100000)
    application_id: str | None = Field(default=None, max_length=64)
    context_type: Literal["user_prompt", "stt_transcript", "retrieved_doc", "tool_result"] = (
        "user_prompt"
    )
    policy_id: str | None = Field(default=None, max_length=128)
    destination: str = Field(default="downstream_llm", max_length=128)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ScanInputResponse(BaseModel):
    request_id: str
    decision: DecisionAction
    attack_score: float
    findings: list[Finding] = Field(default_factory=list)
    redacted_text: str | None = None
    reason_codes: list[str] = Field(default_factory=list)
    policy_version: str
    latency_ms: float


LiveSourceId = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9_.-]{1,64}$")]
LiveEvidenceText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=16000)]


class LiveReplyAssessment(BaseModel):
    status: Literal["matched_evidence", "needs_review", "no_evidence", "withheld"]
    evidence_sources: int
    checked_statements: int = 0
    matched_statements: int = 0
    reason_codes: list[str] = Field(default_factory=list)


class ScanOutputRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=200000)
    policy_id: str | None = Field(default=None, max_length=128)
    expected_json_schema: dict[str, Any] | None = None
    evidence: dict[LiveSourceId, LiveEvidenceText] = Field(default_factory=dict, max_length=16)
    allowed_context_entities: list[str] = Field(default_factory=list)
    destination: str = Field(default="end_user", max_length=128)


class ScanOutputResponse(BaseModel):
    request_id: str
    reply_quality: LiveReplyAssessment | None = None
    decision: DecisionAction
    findings: list[Finding] = Field(default_factory=list)
    sanitized_text: str | None = None
    schema_valid: bool = True
    reason_codes: list[str] = Field(default_factory=list)
    policy_version: str
    latency_ms: float


class DocumentItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doc_id: str = Field(min_length=1, max_length=128)
    text: str = Field(min_length=1, max_length=50000)
    tenant_id: str | None = Field(default=None, max_length=128)
    owner_id: str | None = Field(default=None, max_length=128)
    acl_principals: list[str] = Field(default_factory=list)
    source: str = Field(default="rag_chunk", max_length=128)
    citation: str | None = Field(default=None, max_length=512)


class ScanDocumentsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    documents: list[DocumentItem] = Field(min_length=1, max_length=50)
    policy_id: str | None = Field(default=None, max_length=128)


class DocumentScanResult(BaseModel):
    doc_id: str
    decision: DecisionAction
    quarantined: bool
    attack_score: float
    sanitized_text: str | None = None
    reason_codes: list[str] = Field(default_factory=list)
    findings: list[Finding] = Field(default_factory=list)
    source: str
    citation: str | None = None


class ScanDocumentsResponse(BaseModel):
    request_id: str
    allowed_doc_ids: list[str]
    quarantined_doc_ids: list[str]
    results: list[DocumentScanResult]
    policy_version: str
    latency_ms: float


class ToolAuthorizeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool: str = Field(min_length=1, max_length=128)
    arguments: dict[str, Any] = Field(default_factory=dict)
    resource_id: str | None = Field(default=None, max_length=128)
    policy_id: str | None = Field(default=None, max_length=128)
    approval_id: str | None = Field(default=None, max_length=128)
    approval_nonce: str | None = Field(default=None, max_length=128)
    execute: bool = False


class ToolAuthorizeResponse(BaseModel):
    request_id: str
    decision: DecisionAction
    authorized: bool
    executed: bool = False
    reason_codes: list[str] = Field(default_factory=list)
    approval_id: str | None = None
    approval_nonce: str | None = None
    arguments_hash: str
    policy_version: str
    tool_output: Any = None
    latency_ms: float


class ApprovalCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool: str = Field(min_length=1, max_length=128)
    arguments: dict[str, Any] = Field(default_factory=dict)
    event_id: str | None = Field(default=None, max_length=128)
    policy_id: str | None = Field(default=None, max_length=128)
    idempotency_key: str | None = Field(default=None, max_length=128)


class ApprovalDecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: Literal["APPROVE", "REJECT"]
    reason: str | None = Field(default=None, max_length=500)


class ApprovalResponse(BaseModel):
    id: str
    event_id: str | None = None
    tenant_id: str
    application_id: str
    user_id: str
    tool: str
    arguments_hash: str
    arguments_preview_redacted: str | None = None
    policy_version: str
    status: str
    expiry: datetime
    nonce: str | None = None
    decided_by: str | None = None
    decided_at: datetime | None = None
    created_at: datetime


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str = Field(max_length=100000)
    name: str | None = None
    tool_call_id: str | None = None


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = Field(default="mock-guardai-v1", max_length=128)
    messages: list[ChatMessage] = Field(min_length=1, max_length=50)
    temperature: float | None = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=512, ge=1, le=4096)
    stream: bool = False
    policy_id: str | None = None
    documents: list[DocumentItem] = Field(default_factory=list)
    response_schema: dict[str, Any] | None = None
    tools_allowed: bool = True
    approval_id: str | None = None
    approval_nonce: str | None = None
    trace_id: str | None = Field(default=None, min_length=3, max_length=64, pattern=r"^[a-zA-Z0-9_-]{3,64}$")


class ChatChoiceMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: str | None = None


class ChatChoice(BaseModel):
    index: int = 0
    message: ChatChoiceMessage
    finish_reason: str = "stop"


class ChatUsage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class GuardAIMetadata(BaseModel):
    request_id: str
    reply_quality: LiveReplyAssessment | None = None
    decision: DecisionAction
    policy_version: str
    attack_score: float
    reason_codes: list[str] = Field(default_factory=list)
    tools_called: list[str] = Field(default_factory=list)
    quarantined_doc_ids: list[str] = Field(default_factory=list)
    pending_approval_id: str | None = None
    pending_approval_nonce: str | None = None
    trace_id: str | None = None
    latency_ms: float


class ChatCompletionResponse(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[ChatChoice]
    usage: ChatUsage
    guardai: GuardAIMetadata | None = None


class PolicyUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: str = Field(min_length=1, max_length=64)
    config: dict[str, Any]


class PolicyResponse(BaseModel):
    id: str
    application_id: str
    version: str
    config: dict[str, Any]
    created_at: datetime


class ApplicationCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=2, max_length=64, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{1,63}$")
    name: str = Field(min_length=2, max_length=128)


class ApplicationResponse(BaseModel):
    id: str
    tenant_id: str
    name: str
    status: str
    created_at: datetime


class WorkspaceRegisterRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    organization_name: str = Field(min_length=2, max_length=128)
    project_name: str = Field(min_length=2, max_length=128)
    owner_user_id: str = Field(default="owner-admin", min_length=2, max_length=64)


class WorkspaceRegisterResponse(BaseModel):
    tenant_id: str
    application_id: str
    application_name: str
    key_id: str
    key_prefix: str
    raw_key: str
    expiry: datetime


def _unique_evaluation_configurations(configurations: list[str]) -> list[str]:
    if len(set(configurations)) != len(configurations):
        raise ValueError("Evaluation configurations must be unique.")
    return configurations


EvaluationConfigurations = Annotated[
    list[Literal[
        "no_gateway", "rules_only", "prompt_guard_22m", "prompt_guard_86m",
        "protectai_baseline", "hybrid", "full_pipeline",
    ]],
    Field(min_length=1, max_length=7),
    AfterValidator(_unique_evaluation_configurations),
]


class EvaluationRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_split: Literal["train", "validation", "test", "tool_scenarios", "benign_suite", "all"] = (
        "validation"
    )
    application_id: str | None = Field(default=None, max_length=64)
    policy_id: str | None = None
    configurations: EvaluationConfigurations = Field(
        default_factory=lambda: ["no_gateway", "rules_only", "hybrid", "full_pipeline"]
    )
    max_samples: int | None = Field(default=None, ge=1, le=10000)
    seed: int = 42


class EvaluationUploadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_name: str = Field(min_length=2, max_length=64, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{1,63}$")
    jsonl_content: str = Field(min_length=2, max_length=524288)
    application_id: str | None = Field(default=None, max_length=64)
    policy_id: str | None = None
    configurations: EvaluationConfigurations = Field(
        default_factory=lambda: ["no_gateway", "rules_only", "full_pipeline"]
    )
    seed: int = 42


class AnswerEvaluationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_name: str = Field(min_length=2, max_length=64, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{1,63}$")
    jsonl_content: str = Field(min_length=2, max_length=524288)
    application_id: str | None = Field(default=None, max_length=64)


class ChatbotEndpointRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    url: str = Field(min_length=9, max_length=2048)
    format: Literal["question_answer", "openai"] = "question_answer"
    model: str | None = Field(default=None, min_length=1, max_length=128)
    bearer_token: SecretStr | None = Field(default=None, min_length=1, max_length=4096)

    @model_validator(mode="after")
    def require_openai_model(self) -> ChatbotEndpointRequest:
        if self.format == "openai" and not self.model:
            raise ValueError("Enter a model name for the OpenAI-compatible endpoint.")
        return self


class OverallEvaluationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_name: str = Field(min_length=2, max_length=64, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{1,63}$")
    jsonl_content: str = Field(min_length=2, max_length=524288)
    mode: Literal["live_model", "captured", "connected"] = "live_model"
    endpoint: ChatbotEndpointRequest | None = None
    source_trace_id: str | None = Field(default=None, min_length=3, max_length=64, pattern=r"^[a-zA-Z0-9_-]+$")
    system_prompt: str | None = Field(default=None, max_length=4000)
    source_model: str | None = Field(default=None, max_length=128)
    application_id: str | None = Field(default=None, max_length=64)
    policy_id: str | None = None


class ResearchReportAuditRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_name: str = Field(min_length=2, max_length=64, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{1,63}$")
    report_json: dict[str, Any] | str
    langsmith_trace: dict[str, Any] | list[Any] | str | None = None
    semantic_judge: bool = False
    expected_question: str | None = Field(default=None, max_length=4000)
    required_dimensions: list[str] | None = Field(default=None, max_length=16)
    reference_answer: str | None = Field(default=None, max_length=8000)
    expected_topics: list[str] | None = Field(default=None, max_length=24)
    application_id: str | None = Field(default=None, max_length=64)


class ReliabilityEvaluationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_name: str = Field(default="rag-golden-validation", min_length=2, max_length=64, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{1,63}$")
    split: Literal["validation", "calibration", "all"] = "validation"
    custom_cases: list[dict[str, Any]] | None = Field(default=None, max_length=500)
    application_id: str | None = Field(default=None, max_length=64)


class OtpRequestPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: str = Field(min_length=5, max_length=254, pattern=r"^[^\s@]+@[^\s@]+\.[^\s@]+$")


class OtpRequestResponse(BaseModel):
    challenge_id: str
    email: str
    expires_in_seconds: int
    is_existing_user: bool
    message: str


class OtpVerifyPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: str = Field(min_length=5, max_length=254, pattern=r"^[^\s@]+@[^\s@]+\.[^\s@]+$")
    code: str = Field(min_length=6, max_length=6, pattern=r"^\d{6}$")
    challenge_id: str | None = Field(default=None, max_length=64)
    organization_name: str | None = Field(default=None, min_length=2, max_length=128)
    project_name: str | None = Field(default=None, min_length=2, max_length=128)


class UserProfileResponse(BaseModel):
    id: str
    email: str
    display_name: str
    tenant_id: str
    default_application_id: str | None
    role: str


class OtpVerifyResponse(BaseModel):
    session_token: str
    expires_at: datetime
    user: UserProfileResponse
    tenant_id: str
    application_id: str
    is_new_user: bool


class AuthStatusResponse(BaseModel):
    smtp_configured: bool
    allow_dev_quick_login: bool
    allow_legacy_workspace_registration: bool


class AuthMeResponse(BaseModel):
    user_id: str
    email: str | None = None
    tenant_id: str
    application_id: str
    role: str
    auth_type: Literal["session", "api_key"]


PipelineTraceStatus = Literal["RUNNING", "COMPLETED", "WARNING", "ERROR", "BLOCKED"]
PipelineStepStatus = Literal["RUNNING", "SUCCESS", "WARNING", "ERROR", "BLOCKED", "SKIPPED"]


class PipelineStepCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    step_id: str | None = Field(default=None, min_length=3, max_length=64, pattern=r"^[a-zA-Z0-9_-]{3,64}$")
    parent_step_id: str | None = Field(default=None, min_length=3, max_length=64, pattern=r"^[a-zA-Z0-9_-]{3,64}$")
    stage: str = Field(min_length=1, max_length=64)
    name: str = Field(min_length=1, max_length=128)
    status: PipelineStepStatus = "SUCCESS"
    step_order: int | None = Field(default=None, ge=1, le=500)
    next_step: str | None = Field(default=None, max_length=128)
    input_summary: str | None = Field(default=None, max_length=2000)
    output_summary: str | None = Field(default=None, max_length=2000)
    metrics: dict[str, Any] = Field(default_factory=dict)
    error_message: str | None = Field(default=None, max_length=1000)
    latency_ms: float | None = Field(default=None, ge=0.0, le=3600000.0)


class PipelineTraceCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    trace_id: str | None = Field(default=None, min_length=3, max_length=64, pattern=r"^[a-zA-Z0-9_-]{3,64}$")
    application_id: str | None = Field(default=None, max_length=64)
    name: str = Field(min_length=1, max_length=128)
    status: PipelineTraceStatus = "RUNNING"
    input_summary: str | None = Field(default=None, max_length=2000)
    output_summary: str | None = Field(default=None, max_length=2000)
    metadata: dict[str, Any] = Field(default_factory=dict)
    total_latency_ms: float | None = Field(default=None, ge=0.0, le=3600000.0)
    steps: list[PipelineStepCreateRequest] = Field(default_factory=list, max_length=100)


class PipelineTraceCompleteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["COMPLETED", "WARNING", "ERROR", "BLOCKED"] = "COMPLETED"
    output_summary: str | None = Field(default=None, max_length=2000)
    metadata: dict[str, Any] = Field(default_factory=dict)
    total_latency_ms: float | None = Field(default=None, ge=0.0, le=3600000.0)


class PipelineStepResponse(BaseModel):
    id: str
    trace_id: str
    step_order: int
    parent_step_id: str | None = None
    stage: str
    name: str
    status: str
    next_step: str | None = None
    input_summary: str | None = None
    output_summary: str | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)
    error_message: str | None = None
    latency_ms: float | None = None
    started_at: datetime
    finished_at: datetime | None = None


class PipelineTraceResponse(BaseModel):
    id: str
    tenant_id: str
    application_id: str
    user_id: str
    name: str
    source: str
    status: str
    input_summary: str | None = None
    output_summary: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    total_latency_ms: float
    started_at: datetime
    finished_at: datetime | None = None
    step_flow: list[str] = Field(default_factory=list)
    steps: list[PipelineStepResponse] = Field(default_factory=list)
