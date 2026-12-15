import React from 'react';

export function SideDrawer({ open, title, subtitle, headerExtra, onClose, children }) {
  if (!open) return null;
  return (
    <aside className="soc-drawer" aria-label={title || 'Detail drawer'}>
      <div className="soc-drawer-header">
        <div style={{ minWidth: 0 }}>
          <div className="soc-drawer-title soc-mono" style={{ wordBreak: 'break-all' }}>
            {title}
          </div>
          {subtitle && <div className="soc-drawer-sub soc-mono">{subtitle}</div>}
          {headerExtra && <div style={{ marginTop: 6 }}>{headerExtra}</div>}
        </div>
        {onClose && (
          <button type="button" className="soc-drawer-close" onClick={onClose} title="Close drawer" aria-label="Close drawer">
            &times;
          </button>
        )}
      </div>
      <div className="soc-drawer-body">{children}</div>
    </aside>
  );
}
