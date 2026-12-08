import { useCallback, useEffect, useRef, useState } from "react";
import { DecisionBadge } from "../components/DecisionBadge";
import { GuardAIApi } from "../services/api";
import type { SecurityEventItem } from "../types/guardai";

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
      const data = await api.listEvents(appliedFilters.current, controller.signal);
      if (controller.signal.aborted) return;
      setError(null);
      setEvents(data.items);
      setTotal(data.total);
    } catch (e) {
      if (!controller.signal.aborted) setError((e as Error).message);
    } finally {
      if (activeRequest.current === controller) activeRequest.current = null;
    }
  }, [api]);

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
    }, 5000);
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
      {error && <div className="error-box">{error}</div>}
      <div className="card">
        <table>
          <thead>
            <tr>
              <th>Time</th>
              <th>Application</th>
              <th>Endpoint</th>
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
                <td><DecisionBadge decision={ev.decision} /></td>
                <td>{ev.attack_score}</td>
                <td>
                  {ev.reason_codes.map((code) => REPLY_CHECK_LABELS[code]).filter(Boolean).join(" ? ") || "?"}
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
