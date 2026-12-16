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
  graphMode = 'single',
  selectedCaseLabel = '',
  checkedCount = 0,
  onChangeGraphMode,
  onSelectSubject,
  onRefresh,
}) {
  const containerRef = useRef(null);
  const cyRef = useRef(null);
  const onSelectRef = useRef(onSelectSubject);
  onSelectRef.current = onSelectSubject;

  const allNodes = graph?.nodes || [];
  const allEdges = graph?.edges || [];

  const [stepLimit, setStepLimit] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [layoutName, setLayoutName] = useState('breadthfirst');

  const edgeIdSig = useMemo(() => allEdges.map((e) => e.id).join('|'), [allEdges]);
  const nodeIdSig = useMemo(() => allNodes.map((n) => n.id).join('|'), [allNodes]);

  // Reset timeline step only when the underlying graph edge set changes
  useEffect(() => {
    setStepLimit(allEdges.length);
    setPlaying(false);
  }, [edgeIdSig, graphMode]);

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

  // Stable structural signature: Cytoscape only re-renders layout when topology/mode/step/layout changes — never on 6s polls or clicks
  const cyStructureKey = `${graphMode}::${layoutName}::${nodeIdSig}::${edgeIdSig}::${stepLimit}`;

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

    const layoutOpts =
      layoutName === 'cose'
        ? { name: 'cose', animate: false, randomize: false, nodeRepulsion: 6500, idealEdgeLength: 95, padding: 30 }
        : layoutName === 'circle'
          ? { name: 'circle', animate: false, padding: 30 }
          : { name: 'breadthfirst', directed: true, spacingFactor: 1.25, animate: false, padding: 30 };

    const cy = cytoscape({
      container: containerRef.current,
      elements,
      userPanningEnabled: true,
      userZoomingEnabled: true,
      boxSelectionEnabled: false,
      autoungrabify: false,
      minZoom: 0.25,
      maxZoom: 3.0,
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
          selector: 'node.selected-node',
          style: {
            'overlay-color': '#10b981',
            'overlay-opacity': 0.28,
            'overlay-padding': 7,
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
            'text-background-opacity': 0.85,
            'text-background-padding': 2,
          },
        },
        {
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
      layout: layoutOpts,
    });

    if (selectedKey) {
      cy.nodes().filter((n) => n.id() === selectedKey).addClass('selected-node');
    }

    cy.on('tap', 'node', (evt) => {
      const d = evt.target.data();
      onSelectRef.current?.({
        subjectKey: d.caseId || d.id,
        accountToken: d.id,
        bankHint: d.bank,
        transactionId: null,
      });
    });

    cy.on('tap', 'edge', (evt) => {
      const d = evt.target.data();
      onSelectRef.current?.({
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
  }, [cyStructureKey]);

  // Update node highlight class strictly in-place without disturbing layout or zoom
  useEffect(() => {
    const cy = cyRef.current;
    if (!cy) return;
    cy.nodes().removeClass('selected-node');
    if (selectedKey) {
      cy.nodes().filter((n) => n.id() === selectedKey).addClass('selected-node');
    }
  }, [selectedKey]);

  const handleZoom = (factor) => {
    const cy = cyRef.current;
    if (!cy) return;
    const nextZoom = Math.max(0.25, Math.min(3.0, cy.zoom() * factor));
    cy.zoom({ level: nextZoom, renderedPosition: { x: cy.width() / 2, y: cy.height() / 2 } });
  };

  const handleRotate = (deg) => {
    const cy = cyRef.current;
    if (!cy) return;
    const nodes = cy.nodes();
    if (nodes.length === 0) return;
    const rad = (deg * Math.PI) / 180;
    const cos = Math.cos(rad);
    const sin = Math.sin(rad);
    let cx = 0;
    let cySum = 0;
    nodes.forEach((n) => {
      const p = n.position();
      cx += p.x;
      cySum += p.y;
    });
    cx /= nodes.length;
    cySum /= nodes.length;
    cy.batch(() => {
      nodes.forEach((n) => {
        const p = n.position();
        const dx = p.x - cx;
        const dy = p.y - cySum;
        n.position({ x: cx + dx * cos - dy * sin, y: cySum + dx * sin + dy * cos });
      });
    });
  };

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
      <div className="d2-toolbar" style={{ flexWrap: 'wrap', gap: 8 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
          <span className="soc-section-label" style={{ marginBottom: 0 }}>
            {graphMode === 'entire'
              ? 'Entire Bank Network'
              : graphMode === 'multi'
                ? `Selected Cases (${checkedCount})`
                : selectedCaseLabel
                  ? `Case Network · ${selectedCaseLabel}`
                  : 'Case Network'}
            {' '}({visibleSlice.nodes.length} nodes &middot; {visibleSlice.edges.length} edges)
          </span>
          <div style={{ display: 'inline-flex', gap: 4 }}>
            <button
              type="button"
              className={`soc-btn ${graphMode === 'single' ? 'soc-btn--green' : ''}`}
              onClick={() => onChangeGraphMode?.('single')}
              title="Show only the active case's ring subgraph"
            >
              Active Case
            </button>
            <button
              type="button"
              className={`soc-btn ${graphMode === 'multi' ? 'soc-btn--green' : ''}`}
              onClick={() => onChangeGraphMode?.('multi')}
              title="Show graph for checked cases"
            >
              Multi-Case ({checkedCount})
            </button>
            <button
              type="button"
              className={`soc-btn ${graphMode === 'entire' ? 'soc-btn--amber' : ''}`}
              onClick={() => onChangeGraphMode?.('entire')}
              title="View entire bank-scoped network"
            >
              Entire Network
            </button>
          </div>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 5, flexWrap: 'wrap' }}>
          <select className="soc-select" style={{ width: 118 }} value={layoutName} onChange={(e) => setLayoutName(e.target.value)}>
            <option value="breadthfirst">Layered Tree</option>
            <option value="circle">Circle Ring</option>
            <option value="cose">Force Static</option>
          </select>
          <button type="button" className="soc-btn" title="Zoom in" onClick={() => handleZoom(1.22)}>
            Zoom +
          </button>
          <button type="button" className="soc-btn" title="Zoom out" onClick={() => handleZoom(0.82)}>
            Zoom &minus;
          </button>
          <button type="button" className="soc-btn" title="Rotate graph counter-clockwise" onClick={() => handleRotate(-15)}>
            &#8634; 15&deg;
          </button>
          <button type="button" className="soc-btn" title="Rotate graph clockwise" onClick={() => handleRotate(15)}>
            &#8635; 15&deg;
          </button>
          <button type="button" className="soc-btn" onClick={() => cyRef.current?.fit?.(undefined, 28)}>
            Fit
          </button>
          <button type="button" className="soc-btn" onClick={onRefresh}>
            Refresh
          </button>
        </div>
      </div>

      <div style={{ padding: '4px 12px', borderBottom: '1px solid var(--soc-border)', background: 'var(--soc-surface-alt)' }}>
        <span className="soc-mono" style={{ fontSize: 10.5, color: 'var(--soc-text-muted)' }}>
          SBI=&bull; AXIS=&#9670; IOB=&#9632; | Solid=Settled &middot; Dashed=Lien &middot; Dotted=Shadow &middot; DoubleRing=Honeypot | Static layout (drag nodes, scroll/buttons to zoom &amp; rotate)
        </span>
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
            title="No network edges for this selection"
            detail="Select a case from Cases, check multiple cases, or click Entire Network to inspect connected transfers."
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
