import { useEffect, useRef, useState } from "react";
import { DecisionBadge } from "../components/DecisionBadge";
import { GuardAIApi } from "../services/api";
import type { SecurityEventItem } from "../types/guardai";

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
  const activeRequest = useRef<AbortController | null>(null);

  const load = async (appOverride?: string) => {
    activeRequest.current?.abort();
    const controller = new AbortController();
    activeRequest.current = controller;
    setError(null);
    setEvents([]);
    setTotal(0);
    const activeApp = appOverride !== undefined ? appOverride : applicationId;
    try {
      const data = await api.listEvents({
        decision: decision || undefined,
        severity: severity || undefined,
        category: category || undefined,
        applicationId: activeApp.trim() || undefined,
        startDate: startDate ? new Date(`${startDate}T00:00:00`).toISOString() : undefined,
        endDate: endDate ? new Date(`${endDate}T23:59:59.999`).toISOString() : undefined,
      }, controller.signal);
      if (controller.signal.aborted) return;
      setEvents(data.items);
      setTotal(data.total);
    } catch (e) {
      if (!controller.signal.aborted) setError((e as Error).message);
    }
  };

  useEffect(() => {
    setApplicationId(selectedAppId);
    void load(selectedAppId);
    return () => activeRequest.current?.abort();
  }, [api, selectedAppId]);

  return (
    <div>
      <h2 style={{ marginTop: 0 }}>Tenant-Scoped Audit Events ({total})</h2>
      <form className="row" style={{ marginBottom: 14 }} onSubmit={(event) => {
        event.preventDefault();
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
              <th>Score</th>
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
