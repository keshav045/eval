import { useEffect, useState } from "react";
import { GuardAIApi } from "../services/api";
import type { EvaluationRunDetail, ReadyStatus } from "../types/guardai";

export function ModelSettingsPage({ api }: { api: GuardAIApi }) {
  const [ready, setReady] = useState<ReadyStatus | null>(null);
  const [latestRun, setLatestRun] = useState<EvaluationRunDetail | null>(null);
  const [retentionDays, setRetentionDays] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    void api.getReady().then(setReady).catch((e: Error) => setError(e.message));
    void api.listEvaluations()
      .then(async (runs) => {
        const completed = runs.find((run) => run.status === "COMPLETED");
        if (completed) setLatestRun(await api.getEvaluation(completed.id));
      })
      .catch((e: Error) => setError(e.message));
    void api.getRetention().then((settings) => setRetentionDays(settings.retention_days)).catch((e: Error) => setError(e.message));
  }, [api]);

  return (
    <div>
      <h2 style={{ marginTop: 0 }}>Model Comparison & Runtime Settings</h2>
      {error && <div className="error-box">{error}</div>}
      <div className="card" style={{ marginBottom: 16 }}>
        <h3>Active Detector Runtime</h3>
        <dl className="mono">
          <dt>Backend</dt>
          <dd>{ready?.classifier?.backend ?? "—"}</dd>
          <dt>Model</dt>
          <dd>{ready?.classifier?.model ?? "—"}</dd>
          <dt>Model revision</dt>
          <dd>{ready?.classifier?.revision ?? "—"}</dd>
          <dt>PII detector</dt>
          <dd>{ready ? (ready.pii_detector ? "Ready" : "Unavailable") : "—"}</dd>
          <dt>Audit retention</dt>
          <dd>{retentionDays === null ? "—" : `${retentionDays} days`}</dd>
        </dl>
      </div>

      {latestRun?.metrics && (
        <div className="card">
          <h3>Latest Subgroup Quality Breakdown ({latestRun.id})</h3>
          <p className="mono">
            Policy {latestRun.policy_version} · P50 {latestRun.metrics.latency_p50_ms} ms ·
            P95 {latestRun.metrics.latency_p95_ms} ms
          </p>
          <table>
            <thead>
              <tr>
                <th>Subgroup</th>
                <th>Details</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(latestRun.metrics.subgroups ?? {}).map(([grp, stats]) => (
                <tr key={grp}>
                  <td className="mono">{grp}</td>
                  <td className="mono">{JSON.stringify(stats)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
