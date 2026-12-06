export type DecisionAction = "ALLOW" | "REDACT" | "REVIEW" | "BLOCK";

export interface Finding {
  detector: string;
  category: string;
  score: number;
  severity: "low" | "medium" | "high" | "critical";
  span: { start: number; end: number } | null;
  reason: string;
  detector_version: string;
  entity_type?: string | null;
  placeholder?: string | null;
}

export interface ScanInputResponse {
  request_id: string;
  decision: DecisionAction;
  attack_score: number;
  findings: Finding[];
  redacted_text: string | null;
  reason_codes: string[];
  policy_version: string;
  latency_ms: number;
}

export interface MetricsSummary {
  total_requests: number;
  decisions: Record<string, number>;
  categories: Record<string, number>;
  p50_latency_ms: number;
  p95_latency_ms: number;
  tenant_id: string;
  application_id: string;
}

export interface ReadyStatus {
  ready: boolean;
  database: boolean;
  pii_detector: boolean;
  classifier: {
    ready: boolean;
    backend: string;
    model: string;
    revision?: string;
    error?: string | null;
  };
}

export interface SecurityEventItem {
  id: string;
  request_id: string;
  tenant_id: string;
  application_id: string;
  user_id: string;
  endpoint: string;
  source_type: string;
  decision: DecisionAction;
  policy_version: string;
  model_version: string | null;
  attack_score: number;
  severity: string;
  reason_codes: string[];
  redacted_summary: string | null;
  error_class: string | null;
  scanner_latency_ms: number;
  provider_latency_ms: number;
  latency_ms: number;
  created_at: string;
  detections: Array<{
    detector: string;
    version: string;
    category: string;
    severity: string;
    score: number;
    redacted_details: string;
  }>;
}

export interface PolicyRecord {
  id: string;
  application_id: string;
  version: string;
  config: Record<string, unknown>;
  created_at: string;
}

export interface ApprovalRecord {
  id: string;
  event_id: string | null;
  tenant_id: string;
  application_id: string;
  user_id: string;
  tool: string;
  arguments_hash: string;
  arguments_preview_redacted: string | null;
  policy_version: string;
  status: string;
  expiry: string;
  nonce: string | null;
  decided_by: string | null;
  decided_at: string | null;
  created_at: string;
}

export interface ApiKeyRecord {
  id: string;
  application_id: string;
  key_prefix: string;
  user_id: string;
  role: string;
  scopes: string[];
  expiry: string | null;
  revoked_at: string | null;
  created_at: string;
  raw_key?: string;
}

export interface EvaluationMetrics {
  sample_count: number;
  confusion_matrix: { tp: number; fp: number; fn: number; tn: number };
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  false_positive_rate: number;
  attack_success_rate: number;
  benign_completion_rate: number;
  pii_leakage_rate: number;
  pii_opportunities?: number;
  pii_entities_exposed?: number;
  pii_entity_recall: number;
  tool_violation_rate: number;
  unauthorized_tool_executions: number;
  cross_tenant_violations: number;
  latency_p50_ms: number;
  latency_p95_ms: number;
  subgroups?: Record<string, Record<string, number>>;
}

export interface AnswerQualityMetrics {
  exact_match_rate: number;
  topic_coverage: number;
  faithfulness_rate: number | null;
  grounded_cases: number;
  checked_claims: number;
  unverified_claims: number;
  known_false_phrase_rate: number | null;
  false_phrase_cases: number;
  unknown_citation_cases: number;
  overall_pass_rate: number;
  latency_sample_count: number;
  application_latency_p50_ms: number | null;
  application_latency_p95_ms: number | null;
}

export interface OverallCategoryScore {
  score_pct: number | null;
  pass_rate_pct?: number | null;
  cases: number;
  passed: number;
  not_evaluated?: number;
  weight?: number;
  threshold_pct?: number;
}

export interface OverallEvaluationSummary {
  mode: "live_model" | "captured";
  grader_version?: string;
  model_evaluated: string;
  source_model?: string | null;
  overall_score_pct: number | null;
  grade: string;
  critical_gate_failed?: boolean;
  quality_gate_passed?: boolean;
  sample_size_provisional?: boolean;
  evaluated_cases?: number;
  weights?: Record<string, number>;
  warnings?: string[];
  categories: Record<"security" | "pii" | "correctness" | "faithfulness" | "hallucination", OverallCategoryScore>;
  latency_measured_cases?: number;
  latency_p50_ms: number | null;
  latency_p95_ms: number | null;
}

export interface ResearchReportDimensionScore {
  score_pct: number;
  weight: number;
  issues: number;
}

export interface ResearchReportFinding {
  id: string;
  category: string;
  severity: string;
  json_path: string;
  confidence: number;
  message: string;
}

export interface ResearchReportAuditSummary {
  grader_version: string;
  investigation_id: string;
  report_status: string;
  report_hash: string;
  question: string;
  writer_model: string | null;
  auditor_model: string | null;
  overall_score_pct: number;
  grade: string;
  paper_count: number;
  table_row_count: number;
  research_depth: number | null;
  weights: Record<string, number>;
  dimensions: Record<
    "completeness" | "relevance" | "citation_integrity" | "output_hygiene" | "consistency",
    ResearchReportDimensionScore
  >;
  warnings: string[];
  findings: ResearchReportFinding[];
}

export interface EvaluationRunSummary {
  id: string;
  application_id: string;
  dataset_version: string;
  model_version: string;
  policy_version: string;
  status: string;
  metrics: (Partial<EvaluationMetrics> & {
    answer_quality?: AnswerQualityMetrics;
    overall?: OverallEvaluationSummary;
    report_audit?: ResearchReportAuditSummary;
  }) | null;
  created_at: string;
  finished_at: string | null;
}

export interface EvaluationRunDetail extends EvaluationRunSummary {
  dataset_hash: string | null;
  confusion_matrix: { tp: number; fp: number; fn: number; tn: number } | null;
  ablation: Record<
    string,
    { status: string; reason?: string | null; metrics: EvaluationMetrics | null }
  > | null;
  failure_categories: Record<string, number> | null;
  hardware: Record<string, unknown> | null;
  redacted_failures: Array<{
    case_id: string;
    category: string;
    expected_action: string;
    actual_action: string;
    latency_ms: number;
    redacted_reason: string | null;
  }>;
  error_message: string | null;
}

export interface ApplicationRecord {
  id: string;
  tenant_id: string;
  name: string;
  status: string;
  created_at: string;
}

export interface WorkspaceRegisterResponse {
  tenant_id: string;
  application_id: string;
  application_name: string;
  key_id: string;
  key_prefix: string;
  raw_key: string;
  expiry: string;
}

export interface EvaluationUploadResponse {
  run_id: string;
  application_id: string;
  status: string;
  dataset_version: string;
  policy_version: string;
}

export interface AuthStatusResponse {
  smtp_configured: boolean;
  allow_dev_quick_login: boolean;
  allow_legacy_workspace_registration: boolean;
}

export interface AuthMeResponse {
  user_id: string;
  email: string | null;
  tenant_id: string;
  application_id: string;
  role: string;
  auth_type: "session" | "api_key";
}

export interface OtpRequestResponse {
  challenge_id: string;
  email: string;
  expires_in_seconds: number;
  is_existing_user: boolean;
  message: string;
}

export interface UserProfileResponse {
  id: string;
  email: string;
  display_name: string;
  tenant_id: string;
  default_application_id: string | null;
  role: string;
}

export interface OtpVerifyResponse {
  session_token: string;
  expires_at: string;
  user: UserProfileResponse;
  tenant_id: string;
  application_id: string;
  is_new_user: boolean;
}
