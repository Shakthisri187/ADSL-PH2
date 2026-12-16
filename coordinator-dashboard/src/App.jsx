import React, { useCallback, useEffect, useMemo, useState } from 'react';
import { SocLoginGate, SocShell, clearStoredSession, getStoredSession } from '@adsl/ui';
import { extractPortalError, portalApi, setPortalSession } from './api/portalApi.js';
import { DossierViewer } from './components/DossierViewer.jsx';
import { EvidenceRequestPanel } from './components/EvidenceRequestPanel.jsx';
import { NotificationsDrawer } from './components/NotificationsDrawer.jsx';
import { PortalCaseList } from './components/PortalCaseList.jsx';

function PortalWorkspace({ session, onLogout }) {
  const role = session.role;
  const adminBank = session.bank_scope || '';
  const [sharedOnly, setSharedOnly] = useState(false);

  const [portalData, setPortalData] = useState({ kpis: {}, cases: [] });
  const [casesLoading, setCasesLoading] = useState(true);
  const [casesErr, setCasesErr] = useState(null);

  const [selectedCaseId, setSelectedCaseId] = useState(null);
  const [dossier, setDossier] = useState(null);
  const [dossierLoading, setDossierLoading] = useState(false);
  const [dossierErr, setDossierErr] = useState(null);

  const [notifications, setNotifications] = useState([]);
  const [notifOpen, setNotifOpen] = useState(false);

  const loadListAndNotifs = useCallback(async () => {
    try {
      const [listRes, notifRes] = await Promise.all([
        portalApi.listCases(role, adminBank, sharedOnly),
        portalApi.getNotifications(role, adminBank),
      ]);
      setPortalData(listRes);
      setNotifications(notifRes.notifications || []);
      setCasesErr(null);

      if (!selectedCaseId && listRes.cases?.[0]?.case_id) {
        setSelectedCaseId(listRes.cases[0].case_id);
      }
    } catch (err) {
      setCasesErr(extractPortalError(err));
    } finally {
      setCasesLoading(false);
    }
  }, [role, adminBank, sharedOnly, selectedCaseId]);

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

  const kpis = useMemo(() => {
    const k = portalData?.kpis || {};
    return [
      {
        label: 'Shared Dossiers',
        value: Number(k.shared_dossiers || 0),
        sub: 'Sealed & shared from Ops Console',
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
        label: 'Pending Reviews',
        value: Number(k.pending_reviews || 0),
        sub: 'Open consortium cases',
        tone: Number(k.pending_reviews || 0) > 0 ? 'amber' : 'green',
      },
    ];
  }, [portalData]);

  return (
    <SocShell
      title="ADSL Evidence Portal"
      streamStatus={casesErr ? 'error' : 'connected'}
      streamLabel={casesErr ? 'API ERROR' : 'READ-ONLY PORTAL'}
      kpis={kpis}
      rightSlot={
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <span className="soc-chip soc-chip--green soc-mono">
            INVESTIGATOR &middot; READ-ONLY
          </span>
          <button type="button" className="soc-btn soc-btn--amber" onClick={() => setNotifOpen(true)}>
            Notifications ({notifications.length})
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
          sharedOnly={sharedOnly}
          onToggleSharedOnly={setSharedOnly}
          onSelectCase={(cid) => setSelectedCaseId(cid)}
          onRetry={refreshAll}
        />

        <DossierViewer
          role={role}
          bank={adminBank}
          dossier={dossier}
          loading={dossierLoading}
          error={dossierErr}
          onRefresh={() => loadDossier(selectedCaseId)}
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
