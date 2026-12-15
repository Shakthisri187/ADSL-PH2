import React, { useEffect, useMemo, useRef, useState } from 'react';
import cytoscape from 'cytoscape';
import { EmptyState, ErrorBanner, LoadingState } from '@adsl/ui';

function beliefColor(belief, isHoneypot) {
  if (isHoneypot || Number(belief || 0) >= 0.7) return '#ef4444';
  if (Number(belief || 0) >= 0.35) return '#f59e0b';
  return '#10b981';
}

function bankShape(bank) {
  const b = String(bank || '').toUpperCase();
  if (b === 'AXIS') return 'diamond';
  if (b === 'IOB') return 'round-rectangle';
  return 'ellipse'; // SBI = circle
}

export function CytoscapeGraphPanel({
  graph,
  loading,
  error,
  selectedKey,
  onSelectSubject,
  onRefresh,
}) {
  const containerRef = useRef(null);
  const cyRef = useRef(null);

  const allNodes = graph?.nodes || [];
  const allEdges = graph?.edges || [];

  const [stepLimit, setStepLimit] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [layoutName, setLayoutName] = useState('cose');

  // Default timeline slider to show full observed ring growth when data updates
  useEffect(() => {
    setStepLimit(allEdges.length);
  }, [allEdges.length]);

  useEffect(() => {
    if (!playing || allEdges.length === 0) return;
    const timer = setInterval(() => {
      setStepLimit((prev) => {
        if (prev >= allEdges.length) {
          setPlaying(false);
          return prev;
        }
        return prev + 1;
      });
    }, 550);
    return () => clearInterval(timer);
  }, [playing, allEdges.length]);

  const visibleSlice = useMemo(() => {
    if (allEdges.length === 0) return { nodes: allNodes, edges: [] };
    const visEdges = allEdges.slice(0, Math.max(0, stepLimit));
    const activeIds = new Set();
    visEdges.forEach((e) => {
      activeIds.add(e.source);
      activeIds.add(e.target);
    });
    const visNodes = visEdges.length > 0 ? allNodes.filter((n) => activeIds.has(n.id)) : allNodes;
    return { nodes: visNodes, edges: visEdges };
  }, [allNodes, allEdges, stepLimit]);

  const currentTsLabel = useMemo(() => {
    if (visibleSlice.edges.length === 0) return 'T0 (Initial)';
    const last = visibleSlice.edges[visibleSlice.edges.length - 1];
    return String(last.timestamp || '').slice(0, 19).replace('T', ' ');
  }, [visibleSlice.edges]);

  useEffect(() => {
    if (!containerRef.current) return;
    const elements = [
      ...visibleSlice.nodes.map((n) => ({
        data: {
          id: n.id,
          label: `${n.bank}:${n.label}${n.is_honeypot ? ' [HP]' : ''}`,
          bank: n.bank,
          shape: bankShape(n.bank),
          color: beliefColor(n.belief, n.is_honeypot),
          isHoneypot: n.is_honeypot ? 'yes' : 'no',
          underLien: n.under_lien ? 'yes' : 'no',
          caseId: n.case_id || '',
          belief: n.belief,
        },
      })),
      ...visibleSlice.edges.map((e) => ({
        data: {
          id: e.id,
          source: e.source,
          target: e.target,
          transactionId: e.transaction_id,
          sourceBank: e.source_bank,
          edgeKind: e.is_shadow ? 'shadow' : e.is_lien_held ? 'lien' : 'settled',
          edgeLabel: e.is_shadow
            ? `SHADOW ₹${Number(e.amount || 0).toLocaleString()}`
            : e.is_lien_held
              ? `LIEN ₹${Number(e.amount || 0).toLocaleString()}`
              : `₹${Number(e.amount || 0).toLocaleString()}`,
        },
      })),
    ];

    if (cyRef.current) {
      cyRef.current.destroy();
      cyRef.current = null;
    }

    if (elements.length === 0) return;

    const cy = cytoscape({
      container: containerRef.current,
      elements,
      style: [
        {
          selector: 'node',
          style: {
            shape: 'data(shape)',
            'background-color': 'data(color)',
            label: 'data(label)',
            color: '#e6ebf2',
            'font-family': 'JetBrains Mono, monospace',
            'font-size': 10,
            'text-valign': 'bottom',
            'text-margin-y': 5,
            width: 26,
            height: 26,
            'border-width': 2,
            'border-color': '#1e2733',
          },
        },
        {
          // Honeypot ring marker: distinct red double halo
          selector: 'node[isHoneypot = "yes"]',
          style: {
            'border-width': 5,
            'border-style': 'double',
            'border-color': '#ef4444',
            width: 32,
            height: 32,
          },
        },
        {
          selector: 'node[underLien = "yes"]',
          style: {
            'border-width': 3,
            'border-style': 'dashed',
            'border-color': '#f59e0b',
          },
        },
        {
          selector: `node[id = "${selectedKey}"]`,
          style: {
            'overlay-color': '#10b981',
            'overlay-opacity': 0.25,
            'overlay-padding': 6,
          },
        },
        {
          selector: 'edge',
          style: {
            width: 1.6,
            'line-color': '#38465a',
            'target-arrow-color': '#38465a',
            'target-arrow-shape': 'triangle',
            'curve-style': 'bezier',
            label: 'data(edgeLabel)',
            'font-family': 'JetBrains Mono, monospace',
            'font-size': 8.5,
            color: '#98a2b3',
            'text-background-color': '#080b0f',
            'text-background-opacity': 0.8,
            'text-background-padding': 2,
          },
        },
        {
          // Dashed edges for lien-held flows
          selector: 'edge[edgeKind = "lien"]',
          style: {
            width: 2.5,
            'line-style': 'dashed',
            'line-color': '#f59e0b',
            'target-arrow-color': '#f59e0b',
            color: '#f59e0b',
          },
        },
        {
          // Distinct dotted red vee style for shadow edges
          selector: 'edge[edgeKind = "shadow"]',
          style: {
            width: 3,
            'line-style': 'dotted',
            'line-color': '#ef4444',
            'target-arrow-color': '#ef4444',
            'target-arrow-shape': 'vee',
            color: '#ef4444',
          },
        },
      ],
      layout: {
        name: layoutName,
        animate: false,
        padding: 28,
      },
    });

    cy.on('tap', 'node', (evt) => {
      const d = evt.target.data();
      onSelectSubject?.({
        subjectKey: d.caseId || d.id,
        accountToken: d.id,
        bankHint: d.bank,
        transactionId: null,
      });
    });

    cy.on('tap', 'edge', (evt) => {
      const d = evt.target.data();
      onSelectSubject?.({
        subjectKey: d.transactionId || d.source,
        accountToken: d.source,
        bankHint: d.sourceBank,
        transactionId: d.transactionId,
      });
    });

    cyRef.current = cy;
    return () => {
      if (cyRef.current) {
        cyRef.current.destroy();
        cyRef.current = null;
      }
    };
  }, [visibleSlice, layoutName, selectedKey]);

  const togglePlay = () => {
    if (playing) {
      setPlaying(false);
    } else {
      if (stepLimit >= allEdges.length) setStepLimit(1);
      setPlaying(true);
    }
  };

  return (
    <section className="d2-graph-pane" aria-label="Cross-bank Cytoscape network graph">
      <div className="d2-toolbar">
        <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
          <span className="soc-section-label" style={{ marginBottom: 0 }}>
            Cross-Bank Ring Topology ({visibleSlice.nodes.length} nodes &middot; {visibleSlice.edges.length} edges)
          </span>
          <span className="soc-mono" style={{ fontSize: 10.5, color: 'var(--soc-text-muted)' }}>
            SBI=&bull; AXIS=&#9670; IOB=&#9632; | Solid=Settled &middot; Dashed=Lien &middot; Dotted=Shadow &middot; DoubleRing=Honeypot
          </span>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
          <select className="soc-select" style={{ width: 112 }} value={layoutName} onChange={(e) => setLayoutName(e.target.value)}>
            <option value="cose">Force (COSE)</option>
            <option value="breadthfirst">Layered Tree</option>
            <option value="circle">Circle Ring</option>
          </select>
          <button type="button" className="soc-btn" onClick={() => cyRef.current?.fit?.()}>
            Fit
          </button>
          <button type="button" className="soc-btn" onClick={onRefresh}>
            Refresh
          </button>
        </div>
      </div>

      {error && (
        <div style={{ padding: '8px 14px' }}>
          <ErrorBanner error={error} onRetry={onRefresh} />
        </div>
      )}

      <div className="d2-cy-wrap">
        {loading && allNodes.length === 0 ? (
          <LoadingState message="Building cross-bank ring graph from PostgreSQL..." />
        ) : allNodes.length === 0 ? (
          <EmptyState
            title="No network edges observed yet"
            detail="Run a multi-hop scenario or manual chain in the Simulator Console to visualize cross-bank rings."
          />
        ) : (
          <div ref={containerRef} className="d2-cy-canvas" />
        )}
      </div>

      {/* Ring Growth Replay Time Slider */}
      <div className="d2-timeline-bar">
        <button type="button" className="soc-btn soc-btn--amber" onClick={togglePlay} disabled={allEdges.length === 0}>
          {playing ? 'Pause' : 'Replay Ring'}
        </button>
        <input
          type="range"
          min={0}
          max={Math.max(0, allEdges.length)}
          value={stepLimit}
          onChange={(e) => {
            setPlaying(false);
            setStepLimit(Number(e.target.value));
          }}
          style={{ flex: 1 }}
          aria-label="Replay ring growth timeline"
        />
        <span className="soc-mono" style={{ fontSize: 11, color: 'var(--soc-text-secondary)', minWidth: 185, textAlign: 'right' }}>
          {stepLimit}/{allEdges.length} &middot; {currentTsLabel}
        </span>
      </div>
    </section>
  );
}
