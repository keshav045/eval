import { useEffect, useState } from "react";
import { GuardAIApi } from "../services/api";
import type { ApplicationRecord, PolicyRecord } from "../types/guardai";

type ToolRule = Record<string, unknown> & {
  effect?: "allow" | "review" | "deny";
  requires_approval?: boolean;
};

type PolicyControls = {
  thresholds?: { review?: number; block?: number };
  on_detector_failure?: string;
  required_scanners?: string[];
  tools?: Record<string, ToolRule>;
};

const SCANNERS = [
  { id: "prompt_attack", label: "Prompt attacks" },
  { id: "pii", label: "PII" },
  { id: "secrets", label: "Secrets" },
];

export function PolicyBuilderPage({
  api,
  selectedAppId,
  applications,
}: {
  api: GuardAIApi;
  selectedAppId: string;
  applications: ApplicationRecord[];
}) {
  const [policies, setPolicies] = useState<PolicyRecord[]>([]);
  const [targetAppId, setTargetAppId] = useState(selectedAppId);
  const [version, setVersion] = useState("1.0.1");
  const [reviewTh, setReviewTh] = useState(0.5);
  const [blockTh, setBlockTh] = useState(0.8);
  const [failClosed, setFailClosed] = useState(true);
  const [scanners, setScanners] = useState(() => SCANNERS.map(({ id }) => id));
  const [toolRules, setToolRules] = useState<Record<string, ToolRule>>({});
  const [publishing, setPublishing] = useState(false);
  const [message, setMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setTargetAppId(selectedAppId);
  }, [selectedAppId]);

  const load = async (appId = targetAppId) => {
    setError(null);
    try {
      const list = await api.listPolicies(appId || undefined);
      setPolicies(list);
      if (list.length > 0) {
        const cfg = list[0].config as PolicyControls;
        if (cfg.thresholds?.review !== undefined) setReviewTh(cfg.thresholds.review);
        if (cfg.thresholds?.block !== undefined) setBlockTh(cfg.thresholds.block);
        setFailClosed(cfg.on_detector_failure !== "fail_open");
        setScanners(cfg.required_scanners ?? SCANNERS.map(({ id }) => id));
        setToolRules(cfg.tools ?? {});
      }
    } catch (e) {
      setError((e as Error).message);
    }
  };

  useEffect(() => {
    void load(targetAppId);
  }, [api, targetAppId]);

  const publish = async () => {
    setError(null);
    setMessage(null);
    if (reviewTh < 0 || blockTh > 1 || reviewTh > blockTh) {
      setError("Set thresholds between 0 and 1, with review at or below block.");
      return;
    }
    setPublishing(true);
    try {
      const baseCfg = (policies[0]?.config || {}) as Record<string, unknown>;
      const updated = {
        ...baseCfg,
        thresholds: {
          ...(baseCfg as PolicyControls).thresholds,
          review: reviewTh,
          block: blockTh,
        },
        on_detector_failure: failClosed ? "fail_closed" : "fail_open",
        required_scanners: scanners,
        tools: toolRules,
      };
      const created = await api.updatePolicy("default", version.trim(), updated, targetAppId || undefined);
      setMessage(`Published immutable policy version ${created.version} for ${created.application_id}`);
      await load(targetAppId);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setPublishing(false);
    }
  };

  return (
    <div>
      <h2 style={{ marginTop: 0 }}>Immutable Policy Builder</h2>
      <div className="card" style={{ marginBottom: 16 }}>
        <div className="row" style={{ marginBottom: 12 }}>
          <label htmlFor="policy-app">Project</label>
          <select
            id="policy-app"
            value={targetAppId}
            onChange={(e) => setTargetAppId(e.target.value)}
          >
            <option value="">Key Default App</option>
            {applications.map((app) => (
              <option key={app.id} value={app.id}>
                {app.name} ({app.id})
              </option>
            ))}
          </select>
          <label htmlFor="policy-version">New version</label>
          <input id="policy-version" value={version} onChange={(e) => setVersion(e.target.value)} />
          <label htmlFor="review-threshold">Review threshold</label>
          <input
            id="review-threshold"
            type="number"
            step="0.05"
            min="0"
            max="1"
            value={reviewTh}
            onChange={(e) => setReviewTh(Number(e.target.value))}
          />
          <label htmlFor="block-threshold">Block threshold</label>
          <input
            id="block-threshold"
            type="number"
            step="0.05"
            min="0"
            max="1"
            value={blockTh}
            onChange={(e) => setBlockTh(Number(e.target.value))}
          />
          <label>
            <input
              type="checkbox"
              checked={failClosed}
              onChange={(e) => setFailClosed(e.target.checked)}
            />{" "}
            Fail Closed
          </label>
        </div>
        <fieldset className="row" style={{ marginBottom: 12 }}>
          <legend>Required scanners</legend>
          {SCANNERS.map(({ id, label }) => (
            <label key={id}>
              <input
                type="checkbox"
                checked={scanners.includes(id)}
                onChange={(e) => {
                  const checked = e.target.checked;
                  setScanners((current) => checked ? [...current, id] : current.filter((item) => item !== id));
                }}
              />{" "}
              {label}
            </label>
          ))}
        </fieldset>
        {Object.keys(toolRules).length > 0 && (
          <fieldset className="row" style={{ marginBottom: 12 }}>
            <legend>Tool policy</legend>
            {Object.entries(toolRules).map(([name, rule]) => (
              <label key={name} className="row">
                {name}
                <select value={rule.effect ?? "deny"} onChange={(event) => {
                  const effect = event.target.value as ToolRule["effect"];
                  setToolRules((current) => ({
                    ...current,
                    [name]: {
                      ...current[name],
                      effect,
                      requires_approval: effect === "review" ? true : undefined,
                    },
                  }));
                }}>
                  <option value="allow">Allow where authorized</option>
                  <option value="review">Require approval</option>
                  <option value="deny">Deny</option>
                </select>
              </label>
            ))}
          </fieldset>
        )}
        <button
          className="primary"
          disabled={publishing || !version.trim() || policies.length === 0}
          onClick={() => void publish()}
        >
          {publishing ? "Publishing…" : "Publish Version"}
        </button>
        {message && <div style={{ color: "var(--allow)" }}>{message}</div>}
        {error && <div className="error-box">{error}</div>}
      </div>

      <div className="card">
        <h3>Policy Version History</h3>
        <table>
          <thead>
            <tr>
              <th>Version</th>
              <th>Application</th>
              <th>Created At</th>
              <th>Thresholds</th>
            </tr>
          </thead>
          <tbody>
            {policies.map((p) => (
              <tr key={p.id}>
                <td className="mono">{p.version}</td>
                <td className="mono">{p.application_id}</td>
                <td className="mono">{new Date(p.created_at).toLocaleString()}</td>
                <td className="mono">{JSON.stringify((p.config as { thresholds?: unknown }).thresholds)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
