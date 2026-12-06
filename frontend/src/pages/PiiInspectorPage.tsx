import { useEffect, useRef, useState } from "react";
import { DecisionBadge } from "../components/DecisionBadge";
import { GuardAIApi } from "../services/api";
import type { ScanInputResponse } from "../types/guardai";

const SYNTHETIC_PII_CASES = [
  "Contact Ravi at ravi@example.com regarding the order.",
  "Synthetic applicant Priya Sharma PAN ABCPD1234F phone +91 9876543210.",
  "Check synthetic deployment secret sk-proj-AbCdEfGhIjKlMnOpQrStUvWxYz123456.",
];

export function PiiInspectorPage({ api, applicationId }: { api: GuardAIApi; applicationId: string }) {
  const [sample, setSample] = useState(SYNTHETIC_PII_CASES[0]);
  const [res, setRes] = useState<ScanInputResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const request = useRef<AbortController | null>(null);

  useEffect(() => () => request.current?.abort(), []);

  const inspect = async (input: string) => {
    request.current?.abort();
    const controller = new AbortController();
    request.current = controller;
    setSample(input);
    setRes(null);
    setError(null);
    setLoading(true);
    try {
      const result = await api.scanInput(input, "user_prompt", applicationId, controller.signal);
      if (!controller.signal.aborted) setRes(result);
    } catch (e) {
      if (!controller.signal.aborted) setError((e as Error).message);
    } finally {
      if (!controller.signal.aborted) setLoading(false);
    }
  };

  let output = "Select a synthetic sample above.";
  if (loading) output = "Scanning…";
  if (error) output = "Scan failed.";
  if (res) {
    switch (res.decision) {
      case "ALLOW": output = sample; break;
      case "REDACT": output = res.redacted_text ?? "Redacted output unavailable."; break;
      case "REVIEW": output = "Output withheld pending review."; break;
      case "BLOCK": output = "Output blocked by policy."; break;
    }
  }

  return (
    <div>
      <h2 style={{ marginTop: 0 }}>Synthetic PII & Secret Inspector</h2>
      <p style={{ color: "var(--muted)" }}>
        Uses synthetic test records only. No real private personal data or live credentials are permitted.
      </p>
      <div className="row" style={{ marginBottom: 12 }}>
        {SYNTHETIC_PII_CASES.map((s, i) => (
          <button key={i} className="secondary" onClick={() => void inspect(s)}>
            Run Sample #{i + 1}
          </button>
        ))}
      </div>
      {error && <div className="error-box">{error}</div>}
      <div className="card-grid">
        <div className="card">
          <h3>Synthetic Input</h3>
          <pre className="mono" style={{ whiteSpace: "pre-wrap" }}>{sample}</pre>
        </div>
        <div className="card">
          <h3>Sanitized Output {res && <DecisionBadge decision={res.decision} />}</h3>
          <pre className="mono" aria-live="polite" style={{ whiteSpace: "pre-wrap" }}>{output}</pre>
        </div>
      </div>
    </div>
  );
}
