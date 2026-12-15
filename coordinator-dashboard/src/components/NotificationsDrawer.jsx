import React from 'react';
import { ActionChip, EmptyState, SideDrawer } from '@adsl/ui';

export function NotificationsDrawer({ open, onClose, notifications = [], onSelectCaseId }) {
  return (
    <SideDrawer
      open={open}
      title="PORTAL NOTIFICATIONS"
      subtitle={`${notifications.length} recent portal & evidence events`}
      onClose={onClose}
    >
      {notifications.length === 0 ? (
        <EmptyState title="No notifications yet" detail="Shared dossiers and bank-admin replies will appear here." />
      ) : (
        notifications.map((n) => {
          const isPositive = ['REPORT_SHARED_TO_PORTAL', 'EVIDENCE_REQUEST_ANSWERED', 'EVIDENCE_BUNDLE_SIGNED', 'REPORT_VERIFIED'].includes(n.action);
          const isAlert = n.action === 'REPORT_VERIFICATION_FAILED';
          const linkedCase = n.payload?.case_id;
          return (
            <div
              key={n.event_id}
              className="d3-box"
              style={{ gap: 5, cursor: linkedCase ? 'pointer' : 'default' }}
              onClick={() => {
                if (linkedCase) {
                  onSelectCaseId?.(linkedCase);
                  onClose?.();
                }
              }}
            >
              <div className="d3-kv-row">
                <ActionChip
                  action={isAlert ? 'LIEN' : isPositive ? 'SETTLED' : 'WATCH'}
                  label={n.action}
                />
                <span className="soc-mono" style={{ fontSize: 10.5, color: 'var(--soc-text-muted)' }}>
                  {String(n.created_at || '').slice(11, 19)}
                </span>
              </div>
              <div className="soc-mono" style={{ fontSize: 11, color: 'var(--soc-text-secondary)' }}>
                {n.resource_type}: {n.resource_id} ({n.bank_scope})
              </div>
              {linkedCase && (
                <div className="soc-mono" style={{ fontSize: 10.5, color: 'var(--soc-green)' }}>
                  Open {linkedCase} &rarr;
                </div>
              )}
            </div>
          );
        })
      )}
    </SideDrawer>
  );
}
