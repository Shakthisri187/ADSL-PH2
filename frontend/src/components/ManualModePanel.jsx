import React, { useEffect, useState } from 'react';
import { ActionChip, ErrorBanner } from '@adsl/ui';
import {
  createManualChain,
  extractErrorMessage,
  fetchSampleAccounts,
  previewPair,
  stepManualChain,
  submitManualTx,
} from '../api/simulatorV2Api.js';

const BANKS = ['SBI', 'AXIS', 'IOB'];
const CHANNELS = ['UPI', 'IMPS', 'NEFT', 'CASH_LIKE'];

export function ManualModePanel({ onTxSubmitted }) {
  const [samples, setSamples] = useState({ SBI: [], AXIS: [], IOB: [] });
  const [senderBank, setSenderBank] = useState('SBI');
  const [senderId, setSenderId] = useState('');
  const [receiverBank, setReceiverBank] = useState('AXIS');
  const [receiverId, setReceiverId] = useState('');
  const [amount, setAmount] = useState(25000);
  const [channel, setChannel] = useState('IMPS');
  const [deviceIp, setDeviceIp] = useState('Mobile:103.21.45.10');

  const [preview, setPreview] = useState(null);
  const [singleReceipt, setSingleReceipt] = useState(null);

  // Chain stepper state
  const [hops, setHops] = useState([]);
  const [activeChain, setActiveChain] = useState(null);

  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);

  useEffect(() => {
    let mounted = true;
    fetchSampleAccounts(6)
      .then((data) => {
        if (!mounted) return;
        setSamples(data);
        if (data.SBI?.[0]) setSenderId(data.SBI[0].account_id);
        if (data.AXIS?.[0]) setReceiverId(data.AXIS[0].account_id);
      })
      .catch((err) => mounted && setError(extractErrorMessage(err)));
    return () => {
      mounted = false;
    };
  }, []);

  const handleBankChange = (side, bank) => {
    const first = samples[bank]?.[0]?.account_id || '';
    if (side === 'sender') {
      setSenderBank(bank);
      setSenderId(first);
    } else {
      setReceiverBank(bank);
      setReceiverId(first);
    }
  };

  const handlePreview = async () => {
    if (!senderId || !receiverId) return;
    setBusy(true);
    setError(null);
    try {
      const res = await previewPair({
        sender_bank: senderBank,
        sender_account_id: senderId,
        receiver_bank: receiverBank,
        receiver_account_id: receiverId,
      });
      setPreview(res);
    } catch (err) {
      setError(extractErrorMessage(err));
    } finally {
      setBusy(false);
    }
  };

  const handleSubmitSingle = async (e) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const receipt = await submitManualTx({
        sender_bank: senderBank,
        sender_account_id: senderId,
        receiver_bank: receiverBank,
        receiver_account_id: receiverId,
        amount: Number(amount),
        channel,
        device_ip: deviceIp,
      });
      setSingleReceipt(receipt);
      onTxSubmitted?.(receipt.transaction_id);
    } catch (err) {
      setError(extractErrorMessage(err));
    } finally {
      setBusy(false);
    }
  };

  const addCurrentHopToChain = () => {
    if (!senderId || !receiverId) return;
    setHops((prev) => [
      ...prev,
      {
        sender_bank: senderBank,
        sender_account_id: senderId,
        receiver_bank: receiverBank,
        receiver_account_id: receiverId,
        amount: Number(amount),
        channel,
        device_ip: deviceIp,
      },
    ]);
    // Pre-populate next hop sender from current receiver for quick chaining (A->B->C)
    setSenderBank(receiverBank);
    setSenderId(receiverId);
    const nextBank = BANKS.find((b) => b !== receiverBank) || 'IOB';
    setReceiverBank(nextBank);
    setReceiverId(samples[nextBank]?.[0]?.account_id || '');
  };

  const startChain = async () => {
    if (hops.length === 0) return;
    setBusy(true);
    setError(null);
    try {
      const res = await createManualChain(hops);
      setActiveChain({ ...res, step_results: [], current_hop_idx: 0, status: 'ACTIVE' });
    } catch (err) {
      setError(extractErrorMessage(err));
    } finally {
      setBusy(false);
    }
  };

  const stepNext = async () => {
    if (!activeChain?.chain_id) return;
    setBusy(true);
    setError(null);
    try {
      const res = await stepManualChain(activeChain.chain_id);
      setActiveChain((prev) => ({
        ...prev,
        current_hop_idx: res.next_hop_idx,
        status: res.status,
        step_results: res.step_results || prev.step_results,
      }));
      if (res.latest_receipt?.transaction_id) {
        onTxSubmitted?.(res.latest_receipt.transaction_id);
      }
    } catch (err) {
      setError(extractErrorMessage(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <>
      <ErrorBanner error={error} onRetry={() => setError(null)} />

      <form className="d1-panel-box" onSubmit={handleSubmitSingle}>
        <div className="soc-section-label" style={{ marginBottom: 2 }}>Manual Transaction</div>

        <div className="d1-field-row">
          <div className="d1-field-group">
            <label className="d1-label">Sender Bank</label>
            <select className="soc-select" value={senderBank} onChange={(e) => handleBankChange('sender', e.target.value)}>
              {BANKS.map((b) => <option key={b} value={b}>{b}</option>)}
            </select>
          </div>
          <div className="d1-field-group">
            <label className="d1-label">Sender Account</label>
            <select className="soc-select soc-mono" value={senderId} onChange={(e) => setSenderId(e.target.value)}>
              {(samples[senderBank] || []).map((a) => (
                <option key={a.account_id} value={a.account_id}>
                  {a.account_id} ({a.persona})
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="d1-field-row">
          <div className="d1-field-group">
            <label className="d1-label">Receiver Bank</label>
            <select className="soc-select" value={receiverBank} onChange={(e) => handleBankChange('receiver', e.target.value)}>
              {BANKS.map((b) => <option key={b} value={b}>{b}</option>)}
            </select>
          </div>
          <div className="d1-field-group">
            <label className="d1-label">Receiver Account</label>
            <select className="soc-select soc-mono" value={receiverId} onChange={(e) => setReceiverId(e.target.value)}>
              {(samples[receiverBank] || []).map((a) => (
                <option key={a.account_id} value={a.account_id}>
                  {a.account_id} ({a.persona})
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="d1-field-row">
          <div className="d1-field-group">
            <label className="d1-label">Amount (INR)</label>
            <input type="number" min={1} className="soc-input soc-input--mono" value={amount} onChange={(e) => setAmount(e.target.value)} />
          </div>
          <div className="d1-field-group">
            <label className="d1-label">Channel</label>
            <select className="soc-select" value={channel} onChange={(e) => setChannel(e.target.value)}>
              {CHANNELS.map((c) => <option key={c} value={c}>{c}</option>)}
            </select>
          </div>
        </div>

        <div className="d1-field-group">
          <label className="d1-label">Device IP Signature</label>
          <input className="soc-input soc-input--mono" value={deviceIp} onChange={(e) => setDeviceIp(e.target.value)} />
        </div>

        <div style={{ display: 'flex', gap: 6, marginTop: 4 }}>
          <button type="button" className="soc-btn" style={{ flex: 1 }} onClick={handlePreview} disabled={busy}>
            Preview
          </button>
          <button type="submit" className="soc-btn soc-btn--green" style={{ flex: 1 }} disabled={busy || !senderId || !receiverId}>
            {busy ? 'Submitting...' : 'Submit Tx'}
          </button>
        </div>
      </form>

      {preview && (
        <div className="d1-panel-box">
          <div className="soc-section-label" style={{ marginBottom: 0 }}>Baseline Preview</div>
          <div className="d1-kv-grid">
            <div>
              <div style={{ color: 'var(--soc-text-muted)' }}>Sender</div>
              <div className="soc-mono">{preview.sender?.persona || 'n/a'} &middot; INR {Number(preview.sender?.current_balance || 0).toLocaleString()}</div>
            </div>
            <div>
              <div style={{ color: 'var(--soc-text-muted)' }}>Receiver</div>
              <div className="soc-mono">{preview.receiver?.persona || 'n/a'} &middot; INR {Number(preview.receiver?.current_balance || 0).toLocaleString()}</div>
            </div>
          </div>
        </div>
      )}

      {singleReceipt && (
        <div className="d1-panel-box">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <span className="soc-mono" style={{ fontSize: 11 }}>{singleReceipt.transaction_id}</span>
            <ActionChip action={singleReceipt.decision} />
          </div>
          <div className="soc-mono" style={{ fontSize: 11, color: 'var(--soc-text-secondary)' }}>
            state={singleReceipt.lifecycle_state} &middot; receiver_credited={String(singleReceipt.receiver_credited)}
          </div>
        </div>
      )}

      {/* Hop-by-hop Chain Stepper */}
      <div className="d1-panel-box">
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <span className="soc-section-label" style={{ marginBottom: 0 }}>Chain Stepper ({hops.length} hops)</span>
          <div style={{ display: 'flex', gap: 6 }}>
            <button type="button" className="soc-btn" onClick={addCurrentHopToChain} disabled={busy || !senderId || !receiverId}>
              + Add Hop
            </button>
            {hops.length > 0 && (
              <button type="button" className="soc-btn" onClick={() => { setHops([]); setActiveChain(null); }}>
                Clear
              </button>
            )}
          </div>
        </div>

        {hops.length === 0 ? (
          <div style={{ fontSize: 11.5, color: 'var(--soc-text-muted)' }}>
            Configure a hop above and click + Add Hop to build a multi-hop chain (A &rarr; B &rarr; C).
          </div>
        ) : (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
            {hops.map((h, i) => {
              const res = activeChain?.step_results?.[i];
              return (
                <div
                  key={`${h.sender_account_id}-${h.receiver_account_id}-${i}`}
                  style={{
                    padding: '6px 8px',
                    background: 'var(--soc-bg)',
                    border: '1px solid var(--soc-border)',
                    borderRadius: 'var(--soc-radius-sm)',
                    display: 'flex',
                    justifyContent: 'space-between',
                    alignItems: 'center',
                    gap: 6,
                  }}
                >
                  <span className="soc-mono" style={{ fontSize: 11 }}>
                    #{i + 1} {h.sender_bank}:{h.sender_account_id.slice(-5)} &rarr; {h.receiver_bank}:{h.receiver_account_id.slice(-5)}
                  </span>
                  {res ? (
                    <ActionChip action={res.decision} />
                  ) : (
                    <span className="soc-mono" style={{ fontSize: 10.5, color: 'var(--soc-text-muted)' }}>QUEUED</span>
                  )}
                </div>
              );
            })}
          </div>
        )}

        <div style={{ display: 'flex', gap: 6 }}>
          <button
            type="button"
            className="soc-btn soc-btn--amber"
            style={{ flex: 1 }}
            disabled={busy || hops.length === 0}
            onClick={startChain}
          >
            Init Chain
          </button>
          <button
            type="button"
            className="soc-btn soc-btn--green"
            style={{ flex: 1 }}
            disabled={busy || !activeChain || activeChain.status === 'COMPLETED'}
            onClick={stepNext}
          >
            {activeChain?.status === 'COMPLETED' ? 'Chain Done' : `Step Hop #${(activeChain?.current_hop_idx || 0) + 1}`}
          </button>
        </div>
      </div>
    </>
  );
}
