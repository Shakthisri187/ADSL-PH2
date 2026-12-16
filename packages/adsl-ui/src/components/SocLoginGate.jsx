import React, { useState } from 'react';

const SESSION_KEY_PREFIX = 'adsl_session_';

export function getStoredSession(dashboard) {
  try {
    const raw = window.sessionStorage.getItem(`${SESSION_KEY_PREFIX}${dashboard}`);
    if (!raw) return null;
    const parsed = JSON.parse(raw);
    if (!parsed?.token || !parsed?.role) return null;
    if (parsed.expires_at && Number(parsed.expires_at) * 1000 < Date.now()) {
      window.sessionStorage.removeItem(`${SESSION_KEY_PREFIX}${dashboard}`);
      return null;
    }
    return parsed;
  } catch {
    return null;
  }
}

export function clearStoredSession(dashboard) {
  try {
    window.sessionStorage.removeItem(`${SESSION_KEY_PREFIX}${dashboard}`);
  } catch {
    // ignore storage errors
  }
}

export function SocLoginGate({
  title,
  dashboard,
  allowedRoleLabel,
  defaultUsername = '',
  credentialHint = '',
  showBankSelect = false,
  onAuthenticated,
}) {
  const [username, setUsername] = useState(defaultUsername);
  const [password, setPassword] = useState('');
  const [bankScope, setBankScope] = useState('SBI');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);

  const handleSubmit = async (e) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const res = await fetch('/api/auth/login', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          username: username.trim(),
          password,
          dashboard,
          bank_scope: showBankSelect ? bankScope : undefined,
        }),
      });
      const text = await res.text();
      let data = {};
      try {
        data = text ? JSON.parse(text) : {};
      } catch {
        data = { detail: text };
      }
      if (!res.ok) {
        const msg = data?.error?.message || data?.detail || `Sign-in failed (${res.status})`;
        throw new Error(msg);
      }
      try {
        window.sessionStorage.setItem(`${SESSION_KEY_PREFIX}${dashboard}`, JSON.stringify(data));
      } catch {
        // ignore storage errors
      }
      onAuthenticated?.(data);
    } catch (err) {
      setError(err?.message || 'Authentication failed');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div
      style={{
        minHeight: '100vh',
        background: 'var(--soc-bg)',
        color: 'var(--soc-text)',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        padding: 20,
      }}
    >
      <form
        onSubmit={handleSubmit}
        style={{
          width: '100%',
          maxWidth: 400,
          background: 'var(--soc-surface)',
          border: '1px solid var(--soc-border-strong)',
          borderRadius: 'var(--soc-radius-md)',
          padding: 24,
          display: 'flex',
          flexDirection: 'column',
          gap: 14,
        }}
      >
        <div style={{ display: 'flex', flexDirection: 'column', gap: 6, borderBottom: '1px solid var(--soc-border)', paddingBottom: 12 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
            <span style={{ fontSize: 15, fontWeight: 700, letterSpacing: '0.02em' }}>{title}</span>
            <span className="soc-chip soc-chip--amber">{allowedRoleLabel}</span>
          </div>
          <span style={{ fontSize: 12, color: 'var(--soc-text-secondary)' }}>
            Role-based sign-in required. Unauthorized roles are denied and audited.
          </span>
        </div>

        {error && (
          <div
            role="alert"
            style={{
              padding: '8px 10px',
              background: 'var(--soc-red-bg)',
              border: '1px solid var(--soc-red-border)',
              color: 'var(--soc-red)',
              borderRadius: 'var(--soc-radius-sm)',
              fontSize: 12,
            }}
          >
            {error}
          </div>
        )}

        <div style={{ display: 'flex', flexDirection: 'column', gap: 5 }}>
          <label className="soc-section-label" style={{ marginBottom: 0 }}>Username</label>
          <input
            type="text"
            className="soc-input soc-input--mono"
            value={username}
            onChange={(e) => setUsername(e.target.value)}
            placeholder="Enter username"
            autoComplete="username"
            required
          />
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: 5 }}>
          <label className="soc-section-label" style={{ marginBottom: 0 }}>Passcode</label>
          <input
            type="password"
            className="soc-input soc-input--mono"
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            placeholder="Enter role passcode"
            autoComplete="current-password"
            required
          />
        </div>

        {showBankSelect && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 5 }}>
            <label className="soc-section-label" style={{ marginBottom: 0 }}>Bank Scope</label>
            <select className="soc-select" value={bankScope} onChange={(e) => setBankScope(e.target.value)}>
              <option value="SBI">SBI</option>
              <option value="AXIS">AXIS</option>
              <option value="IOB">IOB</option>
            </select>
          </div>
        )}

        <button type="submit" className="soc-btn soc-btn--green" style={{ padding: '9px 12px', fontWeight: 600 }} disabled={busy}>
          {busy ? 'Authenticating...' : 'Sign In'}
        </button>

        {credentialHint && (
          <div
            className="soc-mono"
            style={{
              fontSize: 11,
              color: 'var(--soc-text-muted)',
              paddingTop: 8,
              borderTop: '1px solid var(--soc-border)',
            }}
          >
            {credentialHint}
          </div>
        )}
      </form>
    </div>
  );
}
