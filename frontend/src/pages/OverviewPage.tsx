import { useEffect, useState } from "react";
import { GuardAIApi } from "../services/api";
import type { MetricsSummary, ReadyStatus } from "../types/guardai";

export function OverviewPage({ api, selectedAppId }: { api: GuardAIApi; selectedAppId: string }) {
  const [metrics, setMetrics] = useState<MetricsSummary | null>(null);
  const [ready, setReady] = useState<ReadyStatus | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = async () => {
    setError(null);
    try {
      const [m, r] = await Promise.all([api.getMetrics(selectedAppId || undefined), api.getReady()]);
      setMetrics(m);
      setReady(r);
    } catch (e) {
      setError((e as Error).message);
    }
  };

  useEffect(() => {
    void load();
  }, [api, selectedAppId]);

  return (
    <div>
      <div className="row" style={{ justifyContent: "space-between", marginBottom: 14 }}>
        <h2 style={{ margin: 0 }}>Security Overview</h2>
        <button className="secondary" onClick={() => void load()}>Refresh</button>
      </div>
      {error && <div className="error-box">{error}</div>}
      <div className="card-grid">
        <div className="card">
          <h3>Total Requests</h3>
          <div className="metric-value">{metrics?.total_requests ?? "—"}</div>
        </div>
        <div className="card">
          <h3>Blocked</h3>
          <div className="metric-value" style={{ color: "var(--block)" }}>
            {metrics?.decisions?.BLOCK ?? 0}
          </div>
        </div>
        <div className="card">
          <h3>Redacted</h3>
          <div className="metric-value" style={{ color: "var(--redact)" }}>
            {metrics?.decisions?.REDACT ?? 0}
          </div>
        </div>
        <div className="card">
          <h3>Review / Pending</h3>
          <div className="metric-value" style={{ color: "var(--review)" }}>
            {metrics?.decisions?.REVIEW ?? 0}
          </div>
        </div>
        <div className="card">
          <h3>P95 Gateway Overhead</h3>
          <div className="metric-value">{metrics ? `${metrics.p95_latency_ms} ms` : "—"}</div>
        </div>
        <div className="card">
          <h3>Service Readiness</h3>
          <div className="metric-value" style={{ fontSize: 18 }}>
            {ready ? (ready.ready ? "READY" : "DEGRADED") : "—"}
          </div>
          <div className="mono" style={{ color: "var(--muted)", marginTop: 6 }}>
            {ready?.classifier?.model} ({ready?.classifier?.backend})
          </div>
        </div>
      </div>

      <div className="card">
        <h3>Detections by Category</h3>
        {metrics && Object.keys(metrics.categories).length > 0 ? (
          <table>
            <thead>
              <tr>
                <th>Category</th>
                <th>Count</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(metrics.categories).map(([cat, count]) => (
                <tr key={cat}>
                  <td className="mono">{cat}</td>
                  <td>{count}</td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : (
          <p style={{ color: "var(--muted)", margin: 0 }}>
            No flagged detections recorded yet for this tenant. Run a scan in Playground to inspect live events.
          </p>
        )}
      </div>
    </div>
  );
}
