import React, { useCallback, useEffect, useMemo, useState } from 'react';
import { SocShell } from '@adsl/ui';
import { extractPortalError, portalApi } from './api/portalApi.js';
import { DossierViewer } from './components/DossierViewer.jsx';
import { EvidenceRequestPanel } from './components/EvidenceRequestPanel.jsx';
import { NotificationsDrawer } from './components/NotificationsDrawer.jsx';
import { PortalCaseList } from './components/PortalCaseList.jsx';

const PORTAL_ROLES = ['investigator', 'bank-admin', 'top-authority', 'operator'];
const BANKS = ['SBI', 'AXIS', 'IOB'];

export default function App() {
  const [role, setRole] = useState('investigator');
  const [adminBank, setAdminBank] = useState('SBI');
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

      // Auto-select first case cleanly if nothing selected yet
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
        sub: 'Published from ADSL Ops Console',
        tone: 'green',
      },
      {
        label: 'Verified Signatures',
        value: Number(k.verified_signatures || 0),
        sub: 'Ed25519 cryptographic reports',
        tone: 'green',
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
      question="What do we know and what else is needed?"
      streamStatus={casesErr ? 'error' : 'connected'}
      streamLabel={casesErr ? 'API ERROR' : 'READ-ONLY PORTAL'}
      kpis={kpis}
      rightSlot={
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <select
            className="soc-select soc-mono"
            style={{ width: 155 }}
            value={role}
            onChange={(e) => setRole(e.target.value)}
            aria-label="Portal RBAC role"
          >
            {PORTAL_ROLES.map((r) => (
              <option key={r} value={r}>
                Role: {r}
              </option>
            ))}
          </select>

          {role === 'bank-admin' && (
            <select
              className="soc-select soc-mono"
              style={{ width: 90 }}
              value={adminBank}
              onChange={(e) => setAdminBank(e.target.value)}
              aria-label="Bank admin scope"
            >
              {BANKS.map((b) => (
                <option key={b} value={b}>{b}</option>
              ))}
            </select>
          )}

          <button type="button" className="soc-btn soc-btn--amber" onClick={() => setNotifOpen(true)}>
            Notifications ({notifications.length})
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
