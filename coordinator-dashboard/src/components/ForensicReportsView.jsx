import React, { useState, useEffect, useCallback } from 'react';
import { coordinatorApi } from '../api';
import { Download, FileText, RefreshCw } from 'lucide-react';

export function ForensicReportsView() {
  const [bankScope, setBankScope] = useState('CONSORTIUM');
  const [reports, setReports] = useState([]);
  const [investigations, setInvestigations] = useState([]);
  const [selectedInvId, setSelectedInvId] = useState('');
  const [preview, setPreview] = useState(null);
  const [msg, setMsg] = useState('');

  const loadAll = useCallback(async () => {
    try {
      const [repRes, invRes] = await Promise.all([
        coordinatorApi.v1GetReports(bankScope, 30),
        coordinatorApi.v1GetInvestigations('ALL', 30, bankScope),
      ]);
      setReports(repRes.reports || []);
      const invs = invRes.investigations || [];
      setInvestigations(invs);
      if (!selectedInvId && invs.length > 0) setSelectedInvId(invs[0].investigation_id);
    } catch (e) {
      setMsg(e.message);
    }
  }, [bankScope, selectedInvId]);

  useEffect(() => {
    loadAll();
  }, [loadAll]);

  const handleGenerate = async () => {
    if (!selectedInvId) return;
    setMsg('');
    try {
      const res = await coordinatorApi.v1GenerateReport(selectedInvId, bankScope);
      setPreview(res.report);
      await loadAll();
    } catch (e) {
      setMsg(`Report generation error: ${e.message}`);
    }
  };

  const handleSelectReport = async (reportId) => {
    try {
      const res = await coordinatorApi.v1GetReportDetail(reportId, bankScope);
      setPreview(res.report);
    } catch (e) {
      setMsg(e.message);
    }
  };

  return (
    <div style={{ padding: '20px 28px', display: 'flex', flexDirection: 'column', gap: 16, maxWidth: 1460, margin: '0 auto', color: '#E2E8F0' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', borderBottom: '1px solid rgba(255,255,255,0.08)', paddingBottom: 10 }}>
        <div>
          <h2 style={{ fontSize: '1.05rem', fontWeight: 700, color: '#F1F5F9', margin: 0 }}>Bank-Scoped Forensic Reports</h2>
          <div style={{ fontSize: '0.74rem', color: '#94A3B8', marginTop: 2 }}>
            17-section visual ReportLab PDF dossiers enforcing bank isolation and evidence provenance
          </div>
        </div>
        <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
          <span style={{ fontSize: '0.72rem', color: '#94A3B8' }}>Bank Scope:</span>
          <select value={bankScope} onChange={(e) => { setBankScope(e.target.value); setPreview(null); setSelectedInvId(''); }} style={inpStyle}>
            <option value="CONSORTIUM">CONSORTIUM</option>
            <option value="SBI">SBI</option>
            <option value="AXIS">AXIS</option>
            <option value="IOB">IOB</option>
          </select>
          <select value={selectedInvId} onChange={(e) => setSelectedInvId(e.target.value)} style={inpStyle}>
            {investigations.map((i) => (
              <option key={i.investigation_id} value={i.investigation_id}>
                {i.investigation_id} ({i.primary_bank})
              </option>
            ))}
          </select>
          <button onClick={handleGenerate} disabled={!selectedInvId} style={btnStyle('#2563EB')}>
            <FileText size={12} /> Generate Visual PDF Report
          </button>
          <button onClick={loadAll} style={btnStyle('#1E293B')}><RefreshCw size={12} /></button>
        </div>
      </div>

      {msg && <div style={{ fontSize: '0.74rem', color: '#FCA5A5' }}>{msg}</div>}

      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1.35fr', gap: 14 }}>
        <div style={panelStyle}>
          <div style={secHeader}>Generated Reports ({reports.length})</div>
          <table style={tblStyle}>
            <thead>
              <tr style={thRowStyle}>
                <th style={thStyle}>Report ID</th>
                <th style={thStyle}>Inv ID</th>
                <th style={thStyle}>Scope</th>
                <th style={thStyle}>Model</th>
                <th style={thStyle}>PDF</th>
              </tr>
            </thead>
            <tbody>
              {reports.map((r) => (
                <tr key={r.report_id} onClick={() => handleSelectReport(r.report_id)} style={{ ...trStyle, cursor: 'pointer' }}>
                  <td className="mono" style={tdStyle}>{r.report_id}</td>
                  <td className="mono" style={tdStyle}>{r.investigation_id}</td>
                  <td className="mono" style={tdStyle}>{r.bank_scope}</td>
                  <td className="mono" style={tdStyle}>{r.model_version}</td>
                  <td style={tdStyle}>
                    <a
                      href={coordinatorApi.v1GetReportPdfUrl(r.report_id)}
                      onClick={(e) => e.stopPropagation()}
                      target="_blank"
                      rel="noreferrer"
                      style={{ color: '#60A5FA', display: 'inline-flex', alignItems: 'center', gap: 4, textDecoration: 'none' }}
                    >
                      <Download size={12} /> PDF
                    </a>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div style={panelStyle}>
          <div style={secHeader}>Report Preview</div>
          {!preview ? (
            <div style={{ fontSize: '0.75rem', color: '#94A3B8' }}>Select or generate a bank-scoped report to preview its 17 sections.</div>
          ) : (
            <div style={{ maxHeight: 440, overflowY: 'auto', fontSize: '0.73rem', display: 'flex', flexDirection: 'column', gap: 8 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', borderBottom: '1px solid rgba(255,255,255,0.08)', paddingBottom: 6 }}>
                <span className="mono"><strong>{preview.report_id}</strong> ({preview.bank_scope} • v{preview.version})</span>
                <a href={coordinatorApi.v1GetReportPdfUrl(preview.report_id)} target="_blank" rel="noreferrer" style={btnStyle('#2563EB')}>
                  <Download size={12} /> Download PDF
                </a>
              </div>
              {Object.entries(preview.report_payload?.sections || {}).map(([k, v]) => (
                <div key={k} style={{ background: '#04060A', border: '1px solid rgba(255,255,255,0.06)', borderRadius: 4, padding: '6px 8px' }}>
                  <div className="mono" style={{ color: '#94A3B8', fontWeight: 700, marginBottom: 2 }}>{k}</div>
                  <div style={{ color: '#CBD5E1', wordBreak: 'break-word' }}>
                    {typeof v === 'string' ? v : JSON.stringify(v)}
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

const panelStyle = { background: '#090D14', border: '1px solid rgba(255,255,255,0.08)', borderRadius: 6, padding: '14px 16px' };
const inpStyle = { padding: '5px 8px', background: '#04060A', border: '1px solid rgba(255,255,255,0.12)', borderRadius: 4, color: '#F1F5F9', fontSize: '0.73rem' };
const btnStyle = (bg) => ({ padding: '5px 10px', background: bg, border: '1px solid rgba(255,255,255,0.14)', borderRadius: 4, color: '#F1F5F9', fontSize: '0.72rem', fontWeight: 600, cursor: 'pointer', display: 'inline-flex', alignItems: 'center', gap: 5, textDecoration: 'none' });
const secHeader = { fontSize: '0.73rem', fontWeight: 700, color: '#94A3B8', textTransform: 'uppercase', marginBottom: 8 };
const tblStyle = { width: '100%', borderCollapse: 'collapse', fontSize: '0.71rem' };
const thRowStyle = { borderBottom: '1px solid rgba(255,255,255,0.08)', color: '#64748B', textAlign: 'left' };
const thStyle = { padding: '5px 6px' };
const trStyle = { borderBottom: '1px solid rgba(255,255,255,0.04)' };
const tdStyle = { padding: '5px 6px', color: '#CBD5E1' };
