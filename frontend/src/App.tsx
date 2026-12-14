import { Fragment, useCallback, useEffect, useMemo, useState } from "react";
import { ApprovalsKeysPage } from "./pages/ApprovalsKeysPage";
import { EvaluationsPage } from "./pages/EvaluationsPage";
import { EventsPage } from "./pages/EventsPage";
import { LoginPage } from "./pages/LoginPage";
import { ModelSettingsPage } from "./pages/ModelSettingsPage";
import { OverviewPage } from "./pages/OverviewPage";
import { PiiInspectorPage } from "./pages/PiiInspectorPage";
import { PlaygroundPage } from "./pages/PlaygroundPage";
import { PolicyBuilderPage } from "./pages/PolicyBuilderPage";
import { TracesPage } from "./pages/TracesPage";
import { GuardAIApi } from "./services/api";
import type { ApplicationRecord, AuthMeResponse, WorkspaceRegisterResponse } from "./types/guardai";

const STORAGE_TOKEN_KEY = "guardai_auth_token";
const STORAGE_APP_KEY = "guardai_selected_app_id";

type TabId =
  | "overview"
  | "playground"
  | "events"
  | "traces"
  | "evaluations"
  | "policies"
  | "pii"
  | "approvals"
  | "models";

const NAV_ITEMS: Array<{ id: TabId; label: string }> = [
  { id: "overview", label: "Overview" },
  { id: "playground", label: "Playground" },
  { id: "traces", label: "Traces" },
  { id: "events", label: "Audit Events" },
  { id: "evaluations", label: "Evaluations" },
  { id: "policies", label: "Policy Builder" },
  { id: "pii", label: "PII Inspector" },
  { id: "approvals", label: "Approvals & Keys" },
  { id: "models", label: "Models & Settings" },
];

export default function App() {
  const [tab, setTab] = useState<TabId>("traces");
  const [traceToOpen, setTraceToOpen] = useState<string | null>(null);
  const [apiKey, setApiKey] = useState<string>(() => window.localStorage.getItem(STORAGE_TOKEN_KEY) || "");
  const [authMe, setAuthMe] = useState<AuthMeResponse | null>(null);
  const [authChecking, setAuthChecking] = useState<boolean>(() => Boolean(window.localStorage.getItem(STORAGE_TOKEN_KEY)));
  const [authError, setAuthError] = useState("");
  const [allowLegacyRegistration, setAllowLegacyRegistration] = useState(false);
  const api = useMemo(() => new GuardAIApi(apiKey), [apiKey]);
  const [applications, setApplications] = useState<ApplicationRecord[]>([]);
  const [selectedAppId, setSelectedAppId] = useState<string>(
    () => window.localStorage.getItem(STORAGE_APP_KEY) || ""
  );
  const [showRegister, setShowRegister] = useState(false);
  const [orgName, setOrgName] = useState("");
  const [projectName, setProjectName] = useState("");
  const [regBusy, setRegBusy] = useState(false);
  const [regError, setRegError] = useState("");
  const [createdWorkspace, setCreatedWorkspace] = useState<WorkspaceRegisterResponse | null>(null);

  const persistSelectedApp = useCallback((appId: string) => {
    setTraceToOpen(null);
    setSelectedAppId(appId);
    if (appId) {
      window.localStorage.setItem(STORAGE_APP_KEY, appId);
    } else {
      window.localStorage.removeItem(STORAGE_APP_KEY);
    }
  }, []);

  const handleAuthenticated = useCallback(
    (token: string, defaultAppId?: string) => {
      window.localStorage.setItem(STORAGE_TOKEN_KEY, token);
      setAuthError("");
      setAuthChecking(true);
      setApiKey(token);
      setTab("traces");
      if (defaultAppId) {
        persistSelectedApp(defaultAppId);
      }
    },
    [persistSelectedApp]
  );

  const handleSignOut = useCallback(async () => {
    if (apiKey) {
      try {
        await api.logout();
      } catch {
        // Ignore logout errors on expired sessions
      }
    }
    window.localStorage.removeItem(STORAGE_TOKEN_KEY);
    window.localStorage.removeItem(STORAGE_APP_KEY);
    setApiKey("");
    setTraceToOpen(null);
    setAuthMe(null);
    setApplications([]);
    setSelectedAppId("");
    setCreatedWorkspace(null);
  }, [api, apiKey]);

  const refreshApplications = useCallback(async () => {
    if (!apiKey) {
      setApplications([]);
      return;
    }
    try {
      const apps = await api.listApplications();
      setApplications(apps);
      setSelectedAppId((prev) => {
        const valid = prev && apps.some((a) => a.id === prev) ? prev : "";
        if (!valid) window.localStorage.removeItem(STORAGE_APP_KEY);
        return valid;
      });
    } catch {
      setApplications([]);
    }
  }, [api, apiKey]);

  useEffect(() => {
    let active = true;
    if (!apiKey) {
      setAuthMe(null);
      setAuthChecking(false);
      return;
    }
    setAuthChecking(true);
    void api.getAuthStatus().then((status) => {
      if (active) setAllowLegacyRegistration(status.allow_legacy_workspace_registration);
    }).catch(() => {
      if (active) setAllowLegacyRegistration(false);
    });
    void api
      .getMe()
      .then((me) => {
        if (!active) return;
        setAuthMe(me);
        setAuthError("");
        void refreshApplications();
      })
      .catch((e: Error) => {
        if (!active) return;
        window.localStorage.removeItem(STORAGE_TOKEN_KEY);
        setApiKey("");
        setAuthMe(null);
        setAuthError(e.message || "Session expired. Please sign in again.");
      })
      .finally(() => {
        if (active) setAuthChecking(false);
      });
    return () => {
      active = false;
    };
  }, [api, apiKey, refreshApplications]);

  async function handleRegisterWorkspace() {
    if (orgName.trim().length < 2 || projectName.trim().length < 2) {
      setRegError("Enter both an organization name and project name (at least 2 chars).");
      return;
    }
    setRegBusy(true);
    setRegError("");
    try {
      const res = await api.registerWorkspace(orgName.trim(), projectName.trim());
      setCreatedWorkspace(res);
      handleAuthenticated(res.raw_key, res.application_id);
      setOrgName("");
      setProjectName("");
      setShowRegister(false);
    } catch (e) {
      setRegError(e instanceof Error ? e.message : "Failed to create workspace");
    } finally {
      setRegBusy(false);
    }
  }

  if (authChecking) {
    return (
      <div style={{ minHeight: "100vh", display: "grid", placeItems: "center", background: "var(--bg)" }}>
        <div className="card">Verifying saved GuardAI session…</div>
      </div>
    );
  }

  if (!apiKey || !authMe) {
    return <LoginPage onAuthenticated={handleAuthenticated} initialError={authError} />;
  }

  return (
    <div className="layout">
      <aside className="sidebar">
        <div className="brand">
          <h1>GuardAI</h1>
          <p>LLM Observability, Security & Evaluation</p>
        </div>
        <nav className="nav-list">
          {NAV_ITEMS.map((item) => (
            <button
              key={item.id}
              className={`nav-btn ${tab === item.id ? "active" : ""}`}
              onClick={() => { setTraceToOpen(null); setTab(item.id); }}
            >
              {item.label}
            </button>
          ))}
        </nav>
      </aside>
      <main className="main-pane">
        <header className="topbar">
          <div className="row" style={{ flex: 1 }}>
            <span className="mono" style={{ color: "var(--muted)" }}>
              Project
            </span>
            <select
              aria-label="Active Project"
              value={selectedAppId}
              onChange={(e) => persistSelectedApp(e.target.value)}
            >
              <option value="">All Tenant Projects ({applications.length})</option>
              {applications.map((app) => (
                <option key={app.id} value={app.id}>
                  {app.name} ({app.id})
                </option>
              ))}
            </select>
            {allowLegacyRegistration && <button
              type="button"
              className="secondary"
              onClick={() => {
                setShowRegister((v) => !v);
                setRegError("");
              }}
            >
              {showRegister ? "Close" : "+ Public Workspace"}
            </button>}
          </div>
          <div className="row">
            <span className="mono" style={{ color: "var(--muted)", fontSize: 12 }}>
              {authMe.email ?? authMe.user_id} ({authMe.tenant_id})
            </span>
            <button type="button" className="secondary" onClick={() => void handleSignOut()}>
              Sign Out
            </button>
          </div>
        </header>
        {allowLegacyRegistration && showRegister && (
          <div className="card" style={{ marginBottom: 16 }}>
            <h3 style={{ marginTop: 0 }}>Create Isolated Workspace (Self-Serve Onboarding)</h3>
            <div className="row">
              <input
                placeholder="Organization / Team Name"
                value={orgName}
                onChange={(e) => setOrgName(e.target.value)}
              />
              <input
                placeholder="Initial Project Name (e.g. Support Bot)"
                value={projectName}
                onChange={(e) => setProjectName(e.target.value)}
              />
              <button
                type="button"
                className="primary"
                disabled={regBusy}
                onClick={() => void handleRegisterWorkspace()}
              >
                {regBusy ? "Provisioning…" : "Create Isolated Workspace"}
              </button>
            </div>
            {regError && <div className="error-box" style={{ marginTop: 8 }}>{regError}</div>}
          </div>
        )}
        {createdWorkspace && (
          <div className="card" style={{ marginBottom: 16, borderColor: "#22c55e" }}>
            <div className="row" style={{ justifyContent: "space-between" }}>
              <div>
                <strong>Workspace Provisioned:</strong>{" "}
                <span className="mono">{createdWorkspace.tenant_id}</span> / Project{" "}
                <span className="mono">{createdWorkspace.application_id}</span>
                <div className="mono" style={{ marginTop: 6 }}>
                  Admin API Key (save now, shown once): <strong>{createdWorkspace.raw_key}</strong>
                </div>
              </div>
              <button className="secondary" onClick={() => setCreatedWorkspace(null)}>
                Dismiss
              </button>
            </div>
          </div>
        )}
        <Fragment key={apiKey}>
          {tab === "overview" && <OverviewPage api={api} selectedAppId={selectedAppId} />}
          {tab === "playground" && <PlaygroundPage key={selectedAppId} api={api} applicationId={selectedAppId} />}
          {tab === "events" && <EventsPage api={api} selectedAppId={selectedAppId} />}
          {tab === "traces" && (
            <TracesPage key={selectedAppId} api={api} applicationId={selectedAppId}
              initialTraceId={traceToOpen} onConnect={() => setTab("approvals")} />
          )}
          {tab === "evaluations" && (
            <EvaluationsPage key={selectedAppId} api={api} selectedAppId={selectedAppId} applications={applications}
              onOpenTrace={(appId, traceId) => {
                persistSelectedApp(appId);
                setTraceToOpen(traceId);
                setTab("traces");
              }} />
          )}
          {tab === "policies" && (
            <PolicyBuilderPage api={api} selectedAppId={selectedAppId} applications={applications} />
          )}
          {tab === "pii" && <PiiInspectorPage key={selectedAppId} api={api} applicationId={selectedAppId} />}
          {tab === "approvals" && (
            <ApprovalsKeysPage
              api={api}
              selectedAppId={selectedAppId}
              applications={applications}
              onApplicationsChanged={() => void refreshApplications()}
            />
          )}
          {tab === "models" && <ModelSettingsPage api={api} />}
        </Fragment>
      </main>
    </div>
  );
}
