import type {
  ApiKeyRecord,
  ApplicationRecord,
  ApprovalRecord,
  AuthMeResponse,
  AuthStatusResponse,
  EvaluationRunDetail,
  EvaluationRunSummary,
  EvaluationUploadResponse,
  LiveActivityResponse,
  MetricsSummary,
  OtpRequestResponse,
  OtpVerifyResponse,
  PipelineTrace,
  PipelineTraceStatus,
  PolicyRecord,
  ReadyStatus,
  ScanInputResponse,
  SecurityEventItem,
  WorkspaceRegisterResponse,
} from "../types/guardai";

const API_BASE = (import.meta as unknown as { env?: Record<string, string> }).env?.VITE_API_BASE || "";
export const TRACE_BASE_URL = API_BASE ? new URL(API_BASE, window.location.origin).href.replace(/\/$/, "")
  : window.location.origin;

function extractErrorMessage(status: number, body: string): string {
  try {
    const parsed = JSON.parse(body) as { detail?: { message?: string } | string };
    if (typeof parsed.detail === "string" && parsed.detail) {
      return `HTTP ${status}: ${parsed.detail}`;
    }
    if (parsed.detail && typeof parsed.detail === "object" && parsed.detail.message) {
      return `HTTP ${status}: ${parsed.detail.message}`;
    }
  } catch {
    // Fall back to raw response body
  }
  return `HTTP ${status}: ${body}`;
}

export class GuardAIApi {
  constructor(private apiKey: string) {}

  private async request<T>(path: string, init: RequestInit = {}): Promise<T> {
    const res = await fetch(`${API_BASE}${path}`, {
      ...init,
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${this.apiKey}`,
        ...(init.headers || {}),
      },
    });
    if (!res.ok) {
      const body = await res.text();
      throw new Error(extractErrorMessage(res.status, body));
    }
    return res.json() as Promise<T>;
  }

  private async publicRequest<T>(path: string, init: RequestInit = {}): Promise<T> {
    const res = await fetch(`${API_BASE}${path}`, {
      ...init,
      headers: {
        "Content-Type": "application/json",
        ...(init.headers || {}),
      },
    });
    if (!res.ok) {
      const body = await res.text();
      throw new Error(extractErrorMessage(res.status, body));
    }
    return res.json() as Promise<T>;
  }

  getAuthStatus(): Promise<AuthStatusResponse> {
    return this.publicRequest<AuthStatusResponse>("/v1/auth/status");
  }

  requestOtp(email: string): Promise<OtpRequestResponse> {
    return this.publicRequest<OtpRequestResponse>("/v1/auth/otp/request", {
      method: "POST",
      body: JSON.stringify({ email }),
    });
  }

  verifyOtp(payload: {
    email: string;
    code: string;
    challenge_id?: string;
    organization_name?: string;
    project_name?: string;
  }): Promise<OtpVerifyResponse> {
    return this.publicRequest<OtpVerifyResponse>("/v1/auth/otp/verify", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  }

  getMe(): Promise<AuthMeResponse> {
    return this.request<AuthMeResponse>("/v1/auth/me");
  }

  logout(): Promise<{ logged_out: boolean; session_revoked: boolean }> {
    return this.request("/v1/auth/logout", { method: "POST" });
  }

  getReady(): Promise<ReadyStatus> {
    return fetch(`${API_BASE}/ready`).then((r) => r.json() as Promise<ReadyStatus>);
  }

  getMetrics(applicationId?: string): Promise<MetricsSummary> {
    const query = applicationId ? `?application_id=${encodeURIComponent(applicationId)}` : "";
    return this.request<MetricsSummary>(`/v1/metrics${query}`);
  }

  listTraces(params: { applicationId: string; status: PipelineTraceStatus | ""; limit: number; offset: number },
    signal?: AbortSignal): Promise<{ items: PipelineTrace[]; total: number }> {
    const query = new URLSearchParams({
      include_steps: "false", limit: String(params.limit), offset: String(params.offset),
    });
    if (params.applicationId) query.set("application_id", params.applicationId);
    if (params.status) query.set("status", params.status);
    return this.request(`/v1/traces?${query}`, { signal });
  }

  getTrace(id: string, signal?: AbortSignal): Promise<PipelineTrace> {
    return this.request(`/v1/traces/${encodeURIComponent(id)}`, { signal });
  }

  scanInput(
    text: string,
    contextType: "user_prompt" | "stt_transcript" | "retrieved_doc" | "tool_result" = "user_prompt",
    applicationId?: string,
    signal?: AbortSignal,
  ): Promise<ScanInputResponse> {
    return this.request<ScanInputResponse>("/v1/scan/input", {
      method: "POST",
      body: JSON.stringify({ text, context_type: contextType, application_id: applicationId || undefined }),
      signal,
    });
  }

  listEvents(params: {
    applicationId?: string;
    startDate?: string;
    endDate?: string;
    decision?: string;
    severity?: string;
    category?: string;
    limit?: number;
  }, signal?: AbortSignal): Promise<{ total: number; items: SecurityEventItem[] }> {
    const qs = new URLSearchParams();
    if (params.applicationId) qs.set("application_id", params.applicationId);
    if (params.startDate) qs.set("start_date", params.startDate);
    if (params.endDate) qs.set("end_date", params.endDate);
    if (params.decision) qs.set("decision", params.decision);
    if (params.severity) qs.set("severity", params.severity);
    if (params.category) qs.set("category", params.category);
    qs.set("limit", String(params.limit ?? 50));
    return this.request(`/v1/events?${qs.toString()}`, { signal });
  }

  getLiveActivity(applicationId?: string, limit = 30, signal?: AbortSignal): Promise<LiveActivityResponse> {
    const qs = new URLSearchParams();
    if (applicationId) qs.set("application_id", applicationId);
    qs.set("limit", String(limit));
    return this.request<LiveActivityResponse>(`/v1/events/live?${qs.toString()}`, { signal });
  }

  listPolicies(applicationId?: string): Promise<PolicyRecord[]> {
    const query = applicationId
      ? `?policy_key=default&application_id=${encodeURIComponent(applicationId)}`
      : "?policy_key=default";
    return this.request<PolicyRecord[]>(`/v1/policies${query}`);
  }

  getRetention(): Promise<{ retention_days: number }> {
    return this.request("/v1/events/retention");
  }

  updatePolicy(
    policyId: string,
    version: string,
    config: Record<string, unknown>,
    applicationId?: string
  ): Promise<PolicyRecord> {
    const query = applicationId ? `?application_id=${encodeURIComponent(applicationId)}` : "";
    return this.request<PolicyRecord>(`/v1/policies/${policyId}${query}`, {
      method: "PUT",
      body: JSON.stringify({ version, config }),
    });
  }

  listApprovals(): Promise<ApprovalRecord[]> {
    return this.request<ApprovalRecord[]>("/v1/approvals");
  }

  decideApproval(id: string, decision: "APPROVE" | "REJECT", reason: string): Promise<ApprovalRecord> {
    return this.request<ApprovalRecord>(`/v1/approvals/${id}/decision`, {
      method: "POST",
      body: JSON.stringify({ decision, reason }),
    });
  }

  listKeys(): Promise<ApiKeyRecord[]> {
    return this.request<ApiKeyRecord[]>("/v1/keys");
  }

  createKey(
    userId: string,
    role: string,
    scopes: string[],
    ttlDays: number,
    applicationId?: string
  ): Promise<ApiKeyRecord> {
    return this.request<ApiKeyRecord>("/v1/keys", {
      method: "POST",
      body: JSON.stringify({
        user_id: userId,
        role,
        scopes,
        ttl_days: ttlDays,
        application_id: applicationId || undefined,
      }),
    });
  }

  revokeKey(keyId: string): Promise<{ revoked: boolean }> {
    return this.request<{ revoked: boolean }>(`/v1/keys/${keyId}/revoke`, { method: "POST" });
  }

  listEvaluations(applicationId?: string, signal?: AbortSignal): Promise<EvaluationRunSummary[]> {
    const query = applicationId ? `?application_id=${encodeURIComponent(applicationId)}` : "";
    return this.request<EvaluationRunSummary[]>(`/v1/evaluations${query}`, { signal });
  }

  runEvaluation(
    datasetSplit: string,
    configurations: string[],
    maxSamples: number,
    applicationId?: string
  ): Promise<{ run_id: string; status: string }> {
    return this.request("/v1/evaluations/run", {
      method: "POST",
      body: JSON.stringify({
        dataset_split: datasetSplit,
        configurations,
        max_samples: maxSamples,
        application_id: applicationId || undefined,
      }),
    });
  }

  uploadEvaluation(
    datasetName: string,
    jsonlContent: string,
    configurations: string[],
    applicationId?: string
  ): Promise<EvaluationUploadResponse> {
    return this.request<EvaluationUploadResponse>("/v1/evaluations/upload", {
      method: "POST",
      body: JSON.stringify({
        dataset_name: datasetName,
        jsonl_content: jsonlContent,
        configurations,
        application_id: applicationId || undefined,
      }),
    });
  }

  evaluateAnswers(datasetName: string, jsonlContent: string, applicationId?: string): Promise<EvaluationUploadResponse> {
    return this.request("/v1/evaluations/answers", {
      method: "POST",
      body: JSON.stringify({
        dataset_name: datasetName,
        jsonl_content: jsonlContent,
        application_id: applicationId || undefined,
      }),
    });
  }

  getOverallStarter(connected = false): Promise<{ jsonl_content: string }> {
    return this.request<{ jsonl_content: string }>(
      connected ? "/v1/evaluations/overall/starter?connected=true" : "/v1/evaluations/overall/starter",
    );
  }

  evaluateOverall(
    datasetName: string,
    jsonlContent: string,
    mode: "live_model" | "captured",
    systemPrompt?: string,
    applicationId?: string,
    sourceModel?: string
  ): Promise<EvaluationUploadResponse> {
    return this.request<EvaluationUploadResponse>("/v1/evaluations/overall", {
      method: "POST",
      body: JSON.stringify({
        dataset_name: datasetName,
        jsonl_content: jsonlContent,
        mode,
        system_prompt: systemPrompt?.trim() || undefined,
        source_model: sourceModel?.trim() || undefined,
        application_id: applicationId || undefined,
      }),
    });
  }

  evaluateConnectedChatbot(
    datasetName: string,
    questions: string,
    endpoint: { url: string; format: "question_answer" | "openai"; model?: string; bearer_token?: string },
    applicationId?: string,
  ): Promise<EvaluationUploadResponse> {
    return this.request<EvaluationUploadResponse>("/v1/evaluations/overall", {
      method: "POST",
      body: JSON.stringify({
        dataset_name: datasetName,
        jsonl_content: questions,
        mode: "connected",
        endpoint,
        application_id: applicationId || undefined,
      }),
    });
  }

  getReportAuditStarter(): Promise<{ report_json: Record<string, unknown> }> {
    return this.request<{ report_json: Record<string, unknown> }>("/v1/evaluations/report-audit/starter");
  }

  auditResearchReport(
    datasetName: string,
    reportJson: Record<string, unknown> | string,
    expectedQuestion?: string,
    applicationId?: string,
    langsmithTrace?: Record<string, unknown> | unknown[] | string,
    semanticJudge = false,
  ): Promise<EvaluationUploadResponse> {
    return this.request<EvaluationUploadResponse>("/v1/evaluations/report-audit", {
      method: "POST",
      body: JSON.stringify({
        dataset_name: datasetName,
        report_json: reportJson,
        langsmith_trace: typeof langsmithTrace === "string" ? (langsmithTrace.trim() || undefined) : langsmithTrace,
        expected_question: expectedQuestion?.trim() || undefined,
        semantic_judge: semanticJudge,
        application_id: applicationId || undefined,
      }),
    });
  }

  evaluateReliability(
    split: "validation" | "calibration" | "all" = "validation",
    datasetName = "rag-golden-validation",
    applicationId?: string
  ): Promise<EvaluationUploadResponse> {
    return this.request<EvaluationUploadResponse>("/v1/evaluations/reliability", {
      method: "POST",
      body: JSON.stringify({
        dataset_name: datasetName,
        split,
        application_id: applicationId || undefined,
      }),
    });
  }

  listApplications(): Promise<ApplicationRecord[]> {
    return this.request<ApplicationRecord[]>("/v1/applications");
  }

  createApplication(id: string, name: string): Promise<ApplicationRecord> {
    return this.request<ApplicationRecord>("/v1/applications", {
      method: "POST",
      body: JSON.stringify({ id, name }),
    });
  }

  async registerWorkspace(
    organizationName: string,
    projectName: string,
    ownerUserId = "owner-admin"
  ): Promise<WorkspaceRegisterResponse> {
    const res = await fetch(`${API_BASE}/v1/workspaces/register`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        organization_name: organizationName,
        project_name: projectName,
        owner_user_id: ownerUserId,
      }),
    });
    if (!res.ok) {
      const body = await res.text();
      throw new Error(`HTTP ${res.status}: ${body}`);
    }
    return res.json() as Promise<WorkspaceRegisterResponse>;
  }

  getEvaluation(runId: string): Promise<EvaluationRunDetail> {
    return this.request<EvaluationRunDetail>(`/v1/evaluations/${runId}`);
  }
}
