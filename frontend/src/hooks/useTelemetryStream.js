import { useCallback, useEffect, useState } from 'react';
import {
  connectTelemetryStream,
  extractErrorMessage,
  fetchDashboardSnapshot,
} from '../api/simulatorV2Api.js';

export function useTelemetryStream() {
  const [snapshot, setSnapshot] = useState({
    kpis: {
      txns_per_sec: 0,
      total_recent: 0,
      pct_allowed: 0,
      pct_held: 0,
      avg_latency_ms: 0,
      funds_in_lien_inr: 0,
      active_holds_count: 0,
    },
    feed: [],
    automated_status: null,
  });
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [streamState, setStreamState] = useState({ status: 'reconnecting', label: 'CONNECTING' });
  const [reconnectNonce, setReconnectNonce] = useState(0);

  const refresh = useCallback(async () => {
    try {
      const data = await fetchDashboardSnapshot(50);
      setSnapshot(data);
      setError(null);
    } catch (err) {
      setError(extractErrorMessage(err));
    } finally {
      setLoading(false);
    }
  }, []);

  const reconnect = useCallback(() => {
    setLoading(true);
    setError(null);
    setReconnectNonce((n) => n + 1);
  }, []);

  useEffect(() => {
    refresh();
    const stop = connectTelemetryStream({
      onSnapshot: (data) => {
        setSnapshot(data);
        setLoading(false);
        setError(null);
      },
      onStatus: (status, label) => {
        setStreamState({ status, label });
      },
      onError: (msg) => {
        if (msg) setError(msg);
      },
    });
    return () => stop();
  }, [refresh, reconnectNonce]);

  return { snapshot, loading, error, streamState, refresh, reconnect };
}
