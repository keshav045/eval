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
  tools_called?: string[];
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

export interface OngoingOperation {
  op_id: string;
  tenant_id: string;
  application_id: string;
  operation: string;
  target: string;
  stage: string;
  request_id: string | null;
  tools_called: string[];
  elapsed_ms: number | null;
  started_at: string;
}

export interface PendingApprovalSummary {
  id: string;
  application_id: string;
  tool: string;
  arguments_preview_redacted: string | null;
  user_id: string;
  policy_version: string;
  status: string;
  created_at: string;
  expiry: string;
}

export interface LiveActivityResponse {
  ongoing: OngoingOperation[];
  pending_approvals: PendingApprovalSummary[];
  recent_events: SecurityEventItem[];
  summary: {
    ongoing_count: number;
    pending_approval_count: number;
    recent_events_count: number;
    total_events: number;
    tool_calls_count: number;
    blocked_or_review_count: number;
  };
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

export interface MetricProvenanceEntry {
  metric: string;
  score_pct: number | null;
  status: string;
  definition: string;
  formula: string;
  numerator: number | null;
  denominator: number | null;
  sample_count: number | null;
  threshold_pct: number;
  evaluator_version: string;
  evidence_ids: string[];
}

export interface OverallEvaluationSummary {
  mode: "live_model" | "captured" | "connected";
  mode_scope?: string;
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
  metric_provenance?: Record<string, MetricProvenanceEntry>;
  latency_measured_cases?: number;
  latency_p50_ms: number | null;
  latency_p95_ms: number | null;
}

export interface ResearchReportDimensionScore {
  score_pct: number | null;
  weight: number;
  issues: number;
}

export interface ResearchReportFinding {
  id: string;
  category: string;
  defect_kind?: string;
  severity: string;
  stage?: string | null;
  span_id?: string | null;
  json_path: string;
  confidence: number;
  message: string;
  recommended_fix?: string;
  origin?: string;
}

export interface CoverageCell {
  status: string;
  evidence_ids: string[];
  explanation: string;
  json_path: string;
}

export interface ClaimJudgment {
  claim_id: string;
  claim_text: string;
  evidence_text: string;
  citation_id: string;
  entailment_prob: number | null;
  contradiction_prob: number | null;
  neutral_prob: number | null;
  score_source?: string;
  upstream_nli?: Record<string, number> | null;
  attribution_verdict: string;
  final_verdict: string;
  explanation: string;
}

export interface ExtractedBenchmark {
  location: string;
  method: string | null;
  model: string | null;
  dataset: string | null;
  benchmark: string | null;
  metric: string | null;
  reported_value: string | null;
  baseline: string | null;
  experimental_conditions: string;
  source_paper: string | null;
  supporting_passage: string | null;
  verdict: string;
  explanation: string;
}

export interface RagQualitySummary {
  overall_rag_score_pct: number;
  grade: string;
  upstream_model_score_pct: number | null;
  research_confidence: string;
  weights: Record<string, number>;
  retrieval_relevance_pct: number | null;
  context_precision_pct: number | null;
  context_recall_pct: number | null;
  answer_correctness_pct: number | null;
  completeness_pct: number;
  groundedness_pct: number | null;
  hallucination_resistance_pct: number | null;
  citation_resolution_rate_pct: number | null;
  claim_support_rate_pct: number | null;
  attribution_accuracy_pct: number | null;
  evidence_coverage_pct: number;
  benchmark_accuracy_pct: number | null;
  measured_weight?: number;
  claim_verdict_counts: Record<string, number>;
  coverage_matrix: Record<string, Record<string, CoverageCell>>;
  claim_judgments: ClaimJudgment[];
  extracted_benchmarks: ExtractedBenchmark[];
  structural_defect_count: number;
  quality_warning_count: number;
}

export interface TraceDiagnosticsSummary {
  trace_present: boolean;
  trace_id: string | null;
  rate_limited_requests: number | null;
  total_retrieval_requests: number | null;
  rate_limit_ratio: number | null;
  retries: {
    total_retries: number;
    ineffective_retries: number;
    retry_overhead_ms: number | null;
    statements_removed_in_repair: number;
  };
  findings: ResearchReportFinding[];
}

export interface SystemPerformanceSummary {
  total_runtime_ms: number | null;
  evaluator_runtime_ms: number | null;
  model_latency_ms?: number | null;
  retrieval_latency_ms?: number | null;
  judge_latency_ms?: number | null;
  judge_p50_ms?: number | null;
  judge_p95_ms?: number | null;
  retry_overhead_ms?: number | null;
  token_usage?: { prompt_tokens: number; completion_tokens: number; total_tokens: number } | null;
  cache_hit_rate?: number | null;
  error_count?: number;
  throughput_cases_per_sec?: number | null;
  stage_breakdown?: Array<{ stage: string; duration_ms: number; share_pct: number | null }>;
  bottlenecks?: Array<{ stage: string; duration_ms: number; share_pct: number | null }>;
}

export interface EvaluationReliabilitySummary {
  evaluator_version: string;
  split: string;
  source: string;
  sample_count: number;
  attempted_cases?: number;
  evaluator_error_count?: number;
  confusion_matrix: { tp: number; fp: number; fn: number; tn: number };
  precision: number;
  precision_ci95: [number, number];
  recall: number;
  recall_ci95: [number, number];
  f1: number;
  false_positive_rate: number;
  false_negative_rate: number;
  agreement_with_human: number;
  fine_grained_label_accuracy: number | null;
  throughput_cases_per_sec: number;
  thresholds: { min_f1: number; max_fpr: number; max_fnr: number };
  formula: string;
}

export interface ResearchReportAuditSummary {
  grader_version: string;
  mode?: string;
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
  structural_defects?: ResearchReportFinding[];
  quality_warnings?: ResearchReportFinding[];
  metric_provenance?: Record<string, MetricProvenanceEntry>;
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
    rag_quality?: RagQualitySummary;
    trace_diagnostics?: TraceDiagnosticsSummary;
    system_performance?: SystemPerformanceSummary;
    semantic_review?: { status: string; relevance?: string; reason?: string };
    evaluation_reliability?: EvaluationReliabilitySummary;
  }) | null;
  created_at: string;
  finished_at: string | null;
}

export interface EvaluationRunDetail extends EvaluationRunSummary {
  trace_id?: string | null;
  source_trace_id?: string | null;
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

export type PipelineTraceStatus = "RUNNING" | "COMPLETED" | "WARNING" | "ERROR" | "BLOCKED";

export interface PipelineStep {
  id: string;
  parent_step_id: string | null;
  stage: string;
  name: string;
  status: string;
  latency_ms: number | null;
  started_at: string;
  finished_at: string | null;
  input_summary: string | null;
  output_summary: string | null;
  error_message: string | null;
  metrics: Record<string, unknown>;
}

export interface PipelineTrace {
  id: string;
  application_id: string;
  name: string;
  source: string;
  status: PipelineTraceStatus;
  input_summary: string | null;
  output_summary: string | null;
  metadata: Record<string, unknown>;
  total_latency_ms: number;
  started_at: string;
  finished_at: string | null;
  steps: PipelineStep[];
}
