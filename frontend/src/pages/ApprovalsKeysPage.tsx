import { useEffect, useState } from "react";
import { GuardAIApi, TRACE_BASE_URL } from "../services/api";
import type { ApiKeyRecord, ApplicationRecord, ApprovalRecord } from "../types/guardai";

export function ApprovalsKeysPage({
  api,
  selectedAppId,
  applications,
  onApplicationsChanged,
}: {
  api: GuardAIApi;
  selectedAppId: string;
  applications: ApplicationRecord[];
  onApplicationsChanged: () => void;
}) {
  const [approvals, setApprovals] = useState<ApprovalRecord[]>([]);
  const [keys, setKeys] = useState<ApiKeyRecord[]>([]);
  const [targetAppId, setTargetAppId] = useState(selectedAppId);
  const [newAppId, setNewAppId] = useState("");
  const [newAppName, setNewAppName] = useState("");
  const [creatingApp, setCreatingApp] = useState(false);
  const [newUser, setNewUser] = useState("app-server");
  const [keyPurpose, setKeyPurpose] = useState("tracing");
  const [issuingKey, setIssuingKey] = useState(false);
  const [ttlDays, setTtlDays] = useState(90);
  const [newRawKey, setNewRawKey] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setTargetAppId(selectedAppId);
  }, [selectedAppId]);

  const load = async () => {
    setError(null);
    try {
      const [a, k] = await Promise.all([api.listApprovals(), api.listKeys()]);
      setApprovals(a);
      setKeys(k);
    } catch (e) {
      setError((e as Error).message);
    }
  };

  useEffect(() => {
    void load();
  }, [api]);

  const decide = async (id: string, decision: "APPROVE" | "REJECT") => {
    try {
      await api.decideApproval(id, decision, "Reviewed via GuardAI Console");
      await load();
    } catch (e) {
      setError((e as Error).message);
    }
  };

  const createApp = async () => {
    setError(null);
    setCreatingApp(true);
    try {
      const created = await api.createApplication(newAppId.trim(), newAppName.trim());
      setNewAppId("");
      setNewAppName("");
      setTargetAppId(created.id);
      onApplicationsChanged();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setCreatingApp(false);
    }
  };

  const issueKey = async () => {
    setError(null);
    setIssuingKey(true);
    setNewRawKey(null);
    try {
      const scopes = keyPurpose === "tracing" ? ["traces:write"]
        : ["proxy:call", "scan:run", "tools:authorize", "documents:read", "evaluations:run", "traces:write"];
      const created = await api.createKey(
        newUser.trim(),
        "caller",
        scopes,
        ttlDays,
        targetAppId || undefined
      );
      setNewRawKey(created.raw_key || null);
      await load();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setIssuingKey(false);
    }
  };

  const revoke = async (keyId: string) => {
    try {
      await api.revokeKey(keyId);
      await load();
    } catch (e) {
      setError((e as Error).message);
    }
  };

  return (
    <div>
      <h2 style={{ marginTop: 0 }}>Approvals & Keys</h2>
      {error && <div className="error-box">{error}</div>}

      <div className="card" style={{ marginBottom: 16 }}>
        <h3>Pending & Historical Tool Approvals</h3>
        <table>
          <thead>
            <tr>
              <th>ID</th>
              <th>Tool</th>
              <th>Preview</th>
              <th>Status</th>
              <th>Policy</th>
              <th>Expires</th>
              <th>Actions</th>
            </tr>
          </thead>
          <tbody>
            {approvals.map((a) => (
              <tr key={a.id}>
                <td className="mono">{a.id}</td>
                <td className="mono">{a.tool}</td>
                <td className="mono">{a.arguments_preview_redacted}</td>
                <td>{a.status}</td>
                <td className="mono">{a.policy_version}</td>
                <td>{new Date(a.expiry).toLocaleString()}</td>
                <td className="row">
                  {a.status === "PENDING" ? (
                    <>
                      <button className="primary" onClick={() => void decide(a.id, "APPROVE")}>
                        Approve
                      </button>
                      <button className="danger" onClick={() => void decide(a.id, "REJECT")}>
                        Reject
                      </button>
                    </>
                  ) : (
                    <span className="mono" style={{ color: "var(--muted)" }}>finalized</span>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="card" style={{ marginBottom: 16 }}>
        <h3>Registered Projects ({applications.length})</h3>
        <form
          className="row"
          style={{ marginBottom: 12 }}
          onSubmit={(event) => {
            event.preventDefault();
            void createApp();
          }}
        >
          <label>
            Project ID{" "}
            <input
              required
              minLength={2}
              maxLength={64}
              placeholder="app-support-bot"
              value={newAppId}
              onChange={(e) => setNewAppId(e.target.value)}
            />
          </label>
          <label>
            Project Name{" "}
            <input
              required
              minLength={2}
              maxLength={128}
              placeholder="Customer Support Bot"
              value={newAppName}
              onChange={(e) => setNewAppName(e.target.value)}
            />
          </label>
          <button
            className="primary"
            disabled={creatingApp || newAppId.trim().length < 2 || newAppName.trim().length < 2}
            type="submit"
          >
            {creatingApp ? "Creating…" : "Create Project"}
          </button>
        </form>
        <div className="row">
          {applications.map((app) => (
            <span key={app.id} className="mono" style={{ padding: "4px 8px", border: "1px solid var(--border)", borderRadius: 6 }}>
              {app.name} ({app.id})
            </span>
          ))}
        </div>
      </div>

      <div className="card">
        <h3>Project API Keys</h3>
        <form className="row" style={{ marginBottom: 12 }} onSubmit={(event) => {
          event.preventDefault();
          void issueKey();
        }}>
          <label>
            Project{" "}
            <select value={targetAppId} onChange={(e) => setTargetAppId(e.target.value)}>
              <option value="">Key Default App</option>
              {applications.map((app) => (
                <option key={app.id} value={app.id}>
                  {app.name} ({app.id})
                </option>
              ))}
            </select>
          </label>
          <label>
            Purpose{" "}
            <select value={keyPurpose} onChange={(e) => setKeyPurpose(e.target.value)}>
              <option value="tracing">Trace ingestion</option>
              <option value="gateway">Gateway and tracing</option>
            </select>
          </label>
          <label>User ID <input required maxLength={64} value={newUser} onChange={(e) => setNewUser(e.target.value)} /></label>
          <label>Expires in days <input type="number" required min={1} max={365} value={ttlDays} onChange={(e) => setTtlDays(Number(e.target.value))} /></label>
          <button className="primary" disabled={issuingKey || !newUser.trim()} type="submit">Issue Project Key</button>
        </form>
        {newRawKey && (
          <div className="trace-connection">
            <p>Copy these values into your application server’s environment. The key is shown once.</p>
            <pre className="trace-data">{`GUARDAI_BASE_URL=${TRACE_BASE_URL}\nGUARDAI_API_KEY=${newRawKey}`}</pre>
          </div>
        )}
        <table>
          <thead>
            <tr>
              <th>Prefix</th>
              <th>Project</th>
              <th>User</th>
              <th>Role</th>
              <th>Scopes</th>
              <th>Status</th>
              <th>Expires</th>
              <th>Action</th>
            </tr>
          </thead>
          <tbody>
            {keys.map((k) => (
              <tr key={k.id}>
                <td className="mono">{k.key_prefix}...</td>
                <td className="mono">{k.application_id}</td>
                <td className="mono">{k.user_id}</td>
                <td>{k.role}</td>
                <td className="mono">{k.scopes.join(", ")}</td>
                <td>{k.revoked_at ? "REVOKED" : k.expiry && new Date(k.expiry).getTime() <= Date.now() ? "EXPIRED" : "ACTIVE"}</td>
                <td>{k.expiry ? new Date(k.expiry).toLocaleString() : "—"}</td>
                <td>
                  {!k.revoked_at && (
                    <button className="danger" onClick={() => void revoke(k.id)}>
                      Revoke
                    </button>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
