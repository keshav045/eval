import { useEffect, useState } from "react";
import { GuardAIApi } from "../services/api";
import type { AuthStatusResponse, OtpRequestResponse } from "../types/guardai";

const publicApi = new GuardAIApi("");

export function LoginPage({
  onAuthenticated,
  initialError,
}: {
  onAuthenticated: (token: string, defaultAppId?: string) => void;
  initialError?: string;
}) {
  const [authStatus, setAuthStatus] = useState<AuthStatusResponse | null>(null);
  const [email, setEmail] = useState("");
  const [challenge, setChallenge] = useState<OtpRequestResponse | null>(null);
  const [otpCode, setOtpCode] = useState("");
  const [orgName, setOrgName] = useState("");
  const [projectName, setProjectName] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(initialError || "");
  const [info, setInfo] = useState("");
  const [manualKey, setManualKey] = useState("");

  useEffect(() => {
    void publicApi
      .getAuthStatus()
      .then(setAuthStatus)
      .catch(() => {
        setAuthStatus(null);
      });
  }, []);

  async function handleRequestOtp() {
    setBusy(true);
    setError("");
    setInfo("");
    try {
      const res = await publicApi.requestOtp(email.trim());
      setChallenge(res);
      setOtpCode("");
      setInfo(res.message);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to send OTP email");
    } finally {
      setBusy(false);
    }
  }

  async function handleVerifyOtp() {
    setBusy(true);
    setError("");
    try {
      const res = await publicApi.verifyOtp({
        email: (challenge?.email || email).trim(),
        code: otpCode.trim(),
        challenge_id: challenge?.challenge_id,
        organization_name: !challenge?.is_existing_user && orgName.trim().length >= 2 ? orgName.trim() : undefined,
        project_name: !challenge?.is_existing_user && projectName.trim().length >= 2 ? projectName.trim() : undefined,
      });
      onAuthenticated(res.session_token, res.application_id);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Invalid or expired OTP code");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div
      style={{
        minHeight: "100vh",
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        padding: 24,
        background: "var(--bg)",
      }}
    >
      <div className="card" style={{ width: "100%", maxWidth: 460, padding: 24 }}>
        <div className="brand" style={{ marginBottom: 16 }}>
          <h1>GuardAI</h1>
          <p>Sign in with Email OTP to save your projects, policies, keys, evaluations & audit trails</p>
        </div>

        {authStatus && !authStatus.smtp_configured && (
          <div className="error-box" style={{ marginBottom: 14 }}>
            SMTP email delivery is not configured yet in <code>GuardAI/.env</code>. Set{" "}
            <code>SMTP_HOST</code>, <code>SMTP_PORT</code>, <code>SMTP_USERNAME</code>,{" "}
            <code>SMTP_PASSWORD</code>, and <code>SMTP_FROM_EMAIL</code>, then restart the backend.
          </div>
        )}

        {error && (
          <div className="error-box" style={{ marginBottom: 14 }}>
            {error}
          </div>
        )}

        {info && (
          <div
            className="card"
            style={{
              marginBottom: 14,
              padding: 10,
              borderColor: "var(--allow)",
              background: "rgba(16, 185, 129, 0.08)",
            }}
          >
            {info}
          </div>
        )}

        {!challenge ? (
          <form
            onSubmit={(e) => {
              e.preventDefault();
              void handleRequestOtp();
            }}
          >
            <div style={{ marginBottom: 12 }}>
              <label style={{ display: "block", marginBottom: 6 }}>Email Address</label>
              <input
                type="email"
                required
                placeholder="you@company.com"
                style={{ width: "100%" }}
                value={email}
                onChange={(e) => setEmail(e.target.value)}
              />
            </div>
            <button
              type="submit"
              className="primary"
              style={{ width: "100%" }}
              disabled={busy || !email.trim()}
            >
              {busy ? "Sending OTP…" : "Send 6-Digit Verification Code"}
            </button>
          </form>
        ) : (
          <form
            onSubmit={(e) => {
              e.preventDefault();
              void handleVerifyOtp();
            }}
          >
            <div style={{ marginBottom: 10, color: "var(--muted)", fontSize: 13 }}>
              Signed in email: <strong style={{ color: "var(--text)" }}>{challenge.email}</strong> (
              {challenge.is_existing_user ? "Restoring saved workspace" : "Creating new workspace"})
            </div>

            {!challenge.is_existing_user && (
              <>
                <div style={{ marginBottom: 10 }}>
                  <label style={{ display: "block", marginBottom: 4 }}>
                    Organization / Workspace Name (optional)
                  </label>
                  <input
                    style={{ width: "100%" }}
                    placeholder="My AI Team"
                    minLength={2}
                    maxLength={128}
                    value={orgName}
                    onChange={(e) => setOrgName(e.target.value)}
                  />
                </div>
                <div style={{ marginBottom: 10 }}>
                  <label style={{ display: "block", marginBottom: 4 }}>
                    First Project Name (optional)
                  </label>
                  <input
                    style={{ width: "100%" }}
                    placeholder="Customer Support Bot"
                    minLength={2}
                    maxLength={128}
                    value={projectName}
                    onChange={(e) => setProjectName(e.target.value)}
                  />
                </div>
              </>
            )}

            <div style={{ marginBottom: 12 }}>
              <label style={{ display: "block", marginBottom: 6 }}>6-Digit OTP Code</label>
              <input
                type="text"
                inputMode="numeric"
                pattern="\d{6}"
                maxLength={6}
                required
                placeholder="123456"
                style={{ width: "100%", letterSpacing: 4, fontFamily: "monospace", fontSize: 18 }}
                value={otpCode}
                onChange={(e) => setOtpCode(e.target.value.replace(/\D/g, "").slice(0, 6))}
              />
            </div>

            <div className="row" style={{ marginBottom: 8 }}>
              <button
                type="submit"
                className="primary"
                style={{ flex: 1 }}
                disabled={busy || otpCode.length !== 6}
              >
                {busy ? "Verifying…" : "Verify & Sign In"}
              </button>
              <button
                type="button"
                className="secondary"
                disabled={busy}
                onClick={() => void handleRequestOtp()}
              >
                Resend
              </button>
              <button
                type="button"
                className="secondary"
                disabled={busy}
                onClick={() => {
                  setChallenge(null);
                  setOtpCode("");
                  setInfo("");
                  setError("");
                }}
              >
                Back
              </button>
            </div>
          </form>
        )}

        {authStatus?.allow_dev_quick_login && (
          <div style={{ marginTop: 20, paddingTop: 16, borderTop: "1px solid var(--border)" }}>
            <div style={{ fontSize: 12, color: "var(--muted)", marginBottom: 8 }}>
              Development Quick-Login (local testing only)
            </div>
            <button
              type="button"
              className="secondary"
              style={{ width: "100%", marginBottom: 10 }}
              onClick={() => onAuthenticated("ga_dev_alpha_admin_0001")}
            >
              Continue with Local Dev Admin Key
            </button>
            <div className="row">
              <input
                type="password"
                placeholder="Or paste API Key / Session Token"
                style={{ flex: 1 }}
                value={manualKey}
                onChange={(e) => setManualKey(e.target.value)}
              />
              <button
                type="button"
                className="secondary"
                disabled={!manualKey.trim()}
                onClick={() => onAuthenticated(manualKey.trim())}
              >
                Use Key
              </button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
