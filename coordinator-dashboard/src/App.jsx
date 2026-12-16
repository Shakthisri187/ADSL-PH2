import React, { useCallback, useEffect, useMemo, useState } from 'react';
import { SocLoginGate, SocShell, clearStoredSession, getStoredSession } from '@adsl/ui';
import { extractPortalError, portalApi, setPortalSession } from './api/portalApi.js';
import { DossierViewer } from './components/DossierViewer.jsx';
import { EvidenceRequestPanel } from './components/EvidenceRequestPanel.jsx';
import { NotificationsDrawer } from './components/NotificationsDrawer.jsx';
import { PortalCaseList } from './components/PortalCaseList.jsx';

const SEEN_NOTIF_KEY = 'adsl_portal_seen_event_id';

function PortalWorkspace({ session, onLogout }) {
  const role = session.role;
  const adminBank = session.bank_scope || '';

  const [portalData, setPortalData] = useState({ kpis: {}, cases: [] });
  const [casesLoading, setCasesLoading] = useState(true);
  const [casesErr, setCasesErr] = useState(null);

  const [selectedCaseId, setSelectedCaseId] = useState(null);
  const [dossier, setDossier] = useState(null);
  const [dossierLoading, setDossierLoading] = useState(false);
  const [dossierErr, setDossierErr] = useState(null);

  const [notifications, setNotifications] = useState([]);
  const [notifOpen, setNotifOpen] = useState(false);
  const [seenEventId, setSeenEventId] = useState(() => {
    try {
      return window.localStorage.getItem(SEEN_NOTIF_KEY) || '';
    } catch {
      return '';
    }
  });

  const loadListAndNotifs = useCallback(async () => {
    try {
      const [listRes, notifRes] = await Promise.all([
        portalApi.listCases(role, adminBank, true),
        portalApi.getNotifications(role, adminBank),
      ]);
      setPortalData(listRes);
      setNotifications(notifRes.notifications || []);
      setCasesErr(null);

      const listCases = listRes.cases || [];
      if (listCases.length > 0 && (!selectedCaseId || !listCases.some((c) => c.case_id === selectedCaseId))) {
        setSelectedCaseId(listCases[0].case_id);
      }
    } catch (err) {
      setCasesErr(extractPortalError(err));
    } finally {
      setCasesLoading(false);
    }
  }, [role, adminBank, selectedCaseId]);

  const loadDossier = useCallback(
    async (cid) => {
      if (!cid) return;
      setDossierLoading(true);
      setDossierErr(null);
      try {
        const res = await portalApi.getDossier(role, adminBank, cid);
        setDossier(res);
      } catch (err) {
        setDossierErr(extractPortalError(err));
      } finally {
        setDossierLoading(false);
      }
    },
    [role, adminBank]
  );

  useEffect(() => {
    loadListAndNotifs();
    const t = setInterval(loadListAndNotifs, 7000);
    return () => clearInterval(t);
  }, [loadListAndNotifs]);

  useEffect(() => {
    if (selectedCaseId) {
      loadDossier(selectedCaseId);
    }
  }, [selectedCaseId, loadDossier]);

  const refreshAll = useCallback(() => {
    loadListAndNotifs();
    if (selectedCaseId) loadDossier(selectedCaseId);
  }, [loadListAndNotifs, loadDossier, selectedCaseId]);

  const unreadCount = useMemo(() => {
    if (notifications.length === 0) return 0;
    if (!seenEventId) return notifications.length;
    const idx = notifications.findIndex((n) => n.event_id === seenEventId);
    return idx === -1 ? notifications.length : idx;
  }, [notifications, seenEventId]);

  const handleOpenNotifications = () => {
    setNotifOpen(true);
    if (notifications[0]?.event_id) {
      const latest = notifications[0].event_id;
      setSeenEventId(latest);
      try {
        window.localStorage.setItem(SEEN_NOTIF_KEY, latest);
      } catch {
        // ignore storage errors
      }
    }
  };

  const kpis = useMemo(() => {
    const k = portalData?.kpis || {};
    return [
      {
        label: 'Shared Cases',
        value: Number(k.shared_dossiers || 0),
        sub: 'Cases shared from Ops Console',
        tone: 'green',
      },
      {
        label: 'Signed Reports',
        value: Number(k.verified_signatures || 0),
        sub: 'Locked until manual hashcode verify',
        tone: 'amber',
      },
      {
        label: 'Open Evidence Requests',
        value: Number(k.open_evidence_requests || 0),
        sub: 'Awaiting bank-admin reply',
        tone: Number(k.open_evidence_requests || 0) > 0 ? 'amber' : 'green',
      },
      {
        label: 'Pending Decisions',
        value: Number(k.pending_reviews || 0),
        sub: 'Shared cases awaiting decision',
        tone: Number(k.pending_reviews || 0) > 0 ? 'amber' : 'green',
      },
    ];
  }, [portalData]);

  return (
    <SocShell
      title="ADSL Evidence Portal"
      streamStatus={casesErr ? 'error' : 'connected'}
      streamLabel={casesErr ? 'API ERROR' : 'INVESTIGATOR PORTAL'}
      kpis={kpis}
      rightSlot={
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <span className="soc-chip soc-chip--green soc-mono">
            INVESTIGATOR &middot; SHARED CASES
          </span>
          <button
            type="button"
            className="soc-btn soc-btn--amber"
            onClick={handleOpenNotifications}
            style={{ position: 'relative', display: 'inline-flex', alignItems: 'center', gap: 6 }}
          >
            {unreadCount > 0 && (
              <span
                aria-label="New notification"
                style={{
                  width: 8,
                  height: 8,
                  borderRadius: '50%',
                  background: '#ef4444',
                  display: 'inline-block',
                  boxShadow: '0 0 0 2px rgba(239,68,68,0.28)',
                }}
              />
            )}
            <span>Notifications ({notifications.length})</span>
          </button>
          <button type="button" className="soc-btn soc-btn--red" onClick={onLogout}>
            Sign Out
          </button>
        </div>
      }
    >
      <div className="d3-grid">
        <PortalCaseList
          cases={portalData?.cases || []}
          loading={casesLoading}
          error={casesErr}
          selectedCaseId={selectedCaseId}
          onSelectCase={(cid) => setSelectedCaseId(cid)}
          onRetry={refreshAll}
        />

        <DossierViewer
          role={role}
          bank={adminBank}
          dossier={dossier}
          loading={dossierLoading}
          error={dossierErr}
          onRefresh={refreshAll}
        />

        <EvidenceRequestPanel
          role={role}
          adminBank={adminBank}
          selectedCase={dossier?.case}
          requests={dossier?.evidence_requests || []}
          onChanged={refreshAll}
        />
      </div>

      <NotificationsDrawer
        open={notifOpen}
        onClose={() => setNotifOpen(false)}
        notifications={notifications}
        onSelectCaseId={(cid) => setSelectedCaseId(cid)}
      />
    </SocShell>
  );
}

export default function App() {
  const [session, setSession] = useState(() => {
    const s = getStoredSession('portal');
    if (s) setPortalSession(s);
    return s;
  });

  const handleAuth = (sess) => {
    setPortalSession(sess);
    setSession(sess);
  };

  const handleLogout = () => {
    clearStoredSession('portal');
    setPortalSession(null);
    setSession(null);
  };

  if (!session) {
    return (
      <SocLoginGate
        title="ADSL Evidence Portal"
        dashboard="portal"
        allowedRoleLabel="Investigator Only"
        defaultUsername="investigator"
        credentialHint="Investigator login: investigator / adsl-inv-2026"
        onAuthenticated={handleAuth}
      />
    );
  }

  return <PortalWorkspace session={session} onLogout={handleLogout} />;
}
