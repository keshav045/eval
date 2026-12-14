import { useCallback, useEffect, useRef, useState } from "react";
import { DecisionBadge } from "../components/DecisionBadge";
import { GuardAIApi } from "../services/api";
import type { LiveActivityResponse, SecurityEventItem } from "../types/guardai";

const REPLY_CHECK_LABELS: Record<string, string> = {
  LIVE_REPLY_MATCHED_EVIDENCE: "Matched supplied sources",
  LIVE_REPLY_EVIDENCE_UNVERIFIED: "Source support unverified",
  LIVE_REPLY_UNKNOWN_CITATION: "Unknown citation",
  LIVE_REPLY_NO_EVIDENCE: "No source evidence supplied",
  LIVE_REPLY_EMPTY: "Empty reply",
  LIVE_REPLY_WITHHELD: "Reply withheld",
  LIVE_REPLY_PII_DETECTED: "PII detected in reply",
  LIVE_REPLY_SECRET_DETECTED: "Secret detected in reply",
};

type EventFilters = Parameters<GuardAIApi["listEvents"]>[0];

export function EventsPage({ api, selectedAppId }: { api: GuardAIApi; selectedAppId: string }) {
  const [events, setEvents] = useState<SecurityEventItem[]>([]);
  const [total, setTotal] = useState(0);
  const [applicationId, setApplicationId] = useState(selectedAppId);
  const [startDate, setStartDate] = useState("");
  const [endDate, setEndDate] = useState("");
  const [decision, setDecision] = useState("");
  const [severity, setSeverity] = useState("");
  const [category, setCategory] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [liveUpdates, setLiveUpdates] = useState(true);
  const [liveActivity, setLiveActivity] = useState<LiveActivityResponse | null>(null);
  const activeRequest = useRef<AbortController | null>(null);
  const appliedFilters = useRef<EventFilters>({});

  const load = useCallback(async (background = false) => {
    if (background && activeRequest.current) return;
    activeRequest.current?.abort();
    const controller = new AbortController();
    activeRequest.current = controller;
    if (!background) {
      setError(null);
      setEvents([]);
      setTotal(0);
    }
    try {
      const [data, live] = await Promise.all([
        api.listEvents(appliedFilters.current, controller.signal),
        api.getLiveActivity(appliedFilters.current.applicationId, 30, controller.signal),
      ]);
      if (controller.signal.aborted) return;
      setError(null);
      setEvents(data.items);
      setTotal(data.total);
      setLiveActivity(live);
    } catch (e) {
      if (!controller.signal.aborted) setError((e as Error).message);
    } finally {
      if (activeRequest.current === controller) activeRequest.current = null;
    }
  }, [api]);

  const handleApprovalDecision = async (approvalId: string, choice: "APPROVE" | "REJECT") => {
    try {
      await api.decideApproval(approvalId, choice, "Decided from Live Activity Monitor");
      void load(true);
    } catch (e) {
      setError((e as Error).message);
    }
  };

  useEffect(() => {
    setApplicationId(selectedAppId);
    appliedFilters.current = { ...appliedFilters.current, applicationId: selectedAppId || undefined };
    void load();
    return () => activeRequest.current?.abort();
  }, [load, selectedAppId]);

  useEffect(() => {
    if (!liveUpdates) return;
    const timer = window.setInterval(() => {
      if (!document.hidden) void load(true);
    }, 2500);
    return () => window.clearInterval(timer);
  }, [liveUpdates, load]);

  return (
    <div>
      <h2 style={{ marginTop: 0 }}>Tenant-Scoped Audit Events ({total})</h2>
      <form className="row" style={{ marginBottom: 14 }} onSubmit={(event) => {
        event.preventDefault();
        appliedFilters.current = {
          decision: decision || undefined,
          severity: severity || undefined,
          category: category.trim() || undefined,
          applicationId: applicationId.trim() || undefined,
          startDate: startDate ? new Date(`${startDate}T00:00:00`).toISOString() : undefined,
          endDate: endDate ? new Date(`${endDate}T23:59:59.999`).toISOString() : undefined,
        };
        void load();
      }}>
        <label>
          From <input type="date" value={startDate} max={endDate || undefined} onChange={(e) => setStartDate(e.target.value)} />
        </label>
        <label>
          Through <input type="date" value={endDate} min={startDate || undefined} onChange={(e) => setEndDate(e.target.value)} />
        </label>
        <input aria-label="Application ID" placeholder="Application ID" value={applicationId} onChange={(e) => setApplicationId(e.target.value)} />
        <select aria-label="Decision" value={decision} onChange={(e) => setDecision(e.target.value)}>
          <option value="">All Decisions</option>
          <option value="ALLOW">ALLOW</option>
          <option value="REDACT">REDACT</option>
          <option value="REVIEW">REVIEW</option>
          <option value="BLOCK">BLOCK</option>
        </select>
        <select aria-label="Severity" value={severity} onChange={(e) => setSeverity(e.target.value)}>
          <option value="">All Severities</option>
          <option value="low">low</option>
          <option value="medium">medium</option>
          <option value="high">high</option>
          <option value="critical">critical</option>
        </select>
        <input
          aria-label="Category"
          placeholder="Category (e.g. pii, secret)"
          value={category}
          onChange={(e) => setCategory(e.target.value)}
        />
        <button className="primary" type="submit">Filter</button>
        <label>
          <input type="checkbox" checked={liveUpdates} onChange={(event) => setLiveUpdates(event.target.checked)} />
          Live updates
        </label>
      </form>
      {liveActivity && (
        <>
          <div className="card-grid" style={{ marginBottom: 14 }}>
            <div className="card">
              <h3>Ongoing Operations</h3>
              <div className="metric-value">{liveActivity.summary.ongoing_count}</div>
            </div>
            <div className="card">
              <h3>Pending Tool Approvals</h3>
              <div className="metric-value" style={{ color: liveActivity.summary.pending_approval_count > 0 ? "var(--review)" : undefined }}>
                {liveActivity.summary.pending_approval_count}
              </div>
            </div>
            <div className="card">
              <h3>Recent Tool Calls</h3>
              <div className="metric-value">{liveActivity.summary.tool_calls_count}</div>
            </div>
            <div className="card">
              <h3>Blocked / Review</h3>
              <div className="metric-value" style={{ color: "var(--block)" }}>
                {liveActivity.summary.blocked_or_review_count}
              </div>
            </div>
          </div>
          {liveActivity.ongoing.length > 0 && (
            <div className="card" style={{ marginBottom: 14 }}>
              <h3>Ongoing Activity (In-Flight Chats, Tools &amp; Evaluations)</h3>
              <table>
                <thead>
                  <tr>
                    <th>Operation</th>
                    <th>Project</th>
                    <th>Target</th>
                    <th>Stage</th>
                    <th>Tools Called</th>
                    <th>Elapsed</th>
                  </tr>
                </thead>
                <tbody>
                  {liveActivity.ongoing.map((op) => (
                    <tr key={op.op_id}>
                      <td className="mono">{op.operation}</td>
                      <td className="mono">{op.application_id}</td>
                      <td className="mono">{op.target}</td>
                      <td className="mono">{op.stage}</td>
                      <td className="mono">{op.tools_called.length > 0 ? op.tools_called.join(", ") : "—"}</td>
                      <td className="mono">{op.elapsed_ms != null ? `${op.elapsed_ms} ms` : "queued"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          {liveActivity.pending_approvals.length > 0 && (
            <div className="card" style={{ marginBottom: 14, borderColor: "var(--review)" }}>
              <h3>Pending Tool Approvals</h3>
              <table>
                <thead>
                  <tr>
                    <th>Tool</th>
                    <th>Project</th>
                    <th>Arguments Preview</th>
                    <th>Status</th>
                    <th>Action</th>
                  </tr>
                </thead>
                <tbody>
                  {liveActivity.pending_approvals.map((apr) => (
                    <tr key={apr.id}>
                      <td className="mono">{apr.tool}</td>
                      <td className="mono">{apr.application_id}</td>
                      <td className="mono">{apr.arguments_preview_redacted ?? "—"}</td>
                      <td className="mono">{apr.status}</td>
                      <td className="row">
                        <button type="button" className="primary" onClick={() => void handleApprovalDecision(apr.id, "APPROVE")}>
                          Approve
                        </button>
                        <button type="button" className="danger" onClick={() => void handleApprovalDecision(apr.id, "REJECT")}>
                          Reject
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </>
      )}
      {error && <div className="error-box">{error}</div>}
      <div className="card">
        <table>
          <thead>
            <tr>
              <th>Time</th>
              <th>Application</th>
              <th>Endpoint</th>
              <th>Tools Called</th>
              <th>Decision</th>
              <th>Attack Score</th>
              <th>Reply Check</th>
              <th>Summary (Redacted)</th>
              <th>Latency</th>
            </tr>
          </thead>
          <tbody>
            {events.map((ev) => (
              <tr key={ev.id}>
                <td className="mono">{new Date(ev.created_at).toLocaleString()}</td>
                <td className="mono">{ev.application_id}</td>
                <td className="mono">{ev.endpoint}</td>
                <td className="mono">
                  {ev.tools_called && ev.tools_called.length > 0 ? ev.tools_called.join(", ") : "—"}
                </td>
                <td><DecisionBadge decision={ev.decision} /></td>
                <td>{ev.attack_score}</td>
                <td>
                  {ev.reason_codes.map((code) => REPLY_CHECK_LABELS[code]).filter(Boolean).join(" · ") || "—"}
                </td>
                <td className="mono">{ev.redacted_summary}</td>
                <td>{ev.latency_ms} ms</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
