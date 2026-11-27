/** Canvas 2 — compute graph & fusion editor (`graph` + `graph_patch`). */
import { memo, useCallback, useMemo, useRef, useState } from 'react';
import { Background, Controls, Handle, Position, ReactFlow, type Node, type NodeChange, type NodeProps } from '@xyflow/react';
import { useDocs, useStudio } from '../store/context';
import { previewKey, type GraphView } from '../store/store';
import { findGraphNode, hasStoredPositions, isSupernode, moveGraphNodes, resetGraphLayout, setGroupCollapsed, fusionSource } from '../model/graph';
import { resolvePositions } from '../model/placement';
import { resolveGraphDrop } from '../model/collision';
import { isPatchEmpty, normalisePatch } from '../model/patch';
import { setFusionPreset } from '../model/deployment';
import { boundMeta, fmtNum, nodeBounds, rowRole, BOUND_META } from '../model/results';
import type { BoundType } from '../api/types';
import type { GraphDoc } from '../model/types';
import { graphFlow, type GroupNodeData, type OpNodeData } from './graphFlow';
import { Empty, ErrorBox, Loading } from './common';
import { FuseDialog } from './FuseDialog';
import { useMeasured } from './useMeasured';
import { InitialViewport, PlacedLabelEdge } from './flowExtras';

function BoundTag({ bound }: { bound?: { bound_type: string; t_total_ms: number } }) {
  if (!bound) return null;
  const m = boundMeta(bound.bound_type);
  return (
    <span className={`bound-tag bound-${bound.bound_type}`} data-testid="bound-tag" data-bound={bound.bound_type}>
      <span aria-hidden="true">{m.icon}</span> {m.label} · {fmtNum(bound.t_total_ms)} ms
    </span>
  );
}

const OpNode = memo(function OpNode({ id, data, selected }: NodeProps<Node<OpNodeData>>) {
  const toggleExpanded = useStudio((s) => s.toggleExpanded);
  const n = data.node;
  const supernode = isSupernode(n);
  const cls = [
    'gnode',
    supernode ? 'supernode' : '',
    data.bound ? `bound-${data.bound.bound_type}` : '',
    selected ? 'selected' : '',
    data.derived && !supernode ? 'derived' : '',
    data.unbilled ? 'unbilled' : '',
  ]
    .filter(Boolean)
    .join(' ');
  return (
    <div
      className={cls}
      data-testid="graph-node"
      data-node-id={id}
      data-group-id={data.groupId ?? ''}
      data-bound={data.bound?.bound_type ?? ''}
      data-unbilled={data.unbilled ? 'true' : undefined}
      data-inserted-by={data.insertedBy}
    >
      <Handle type="target" position={Position.Top} />
      <div className="gnode-head">
        <strong title={n.node_id}>{n.name ?? n.node_id}</strong>
        <span className="op-type">{n.op_type}</span>
      </div>
      {data.insertedBy ? (
        <div className="gnode-badges">
          <span className="auto-badge" data-testid="auto-badge" title={`Inserted by ${data.insertedBy}`}>
            auto
          </span>
          {data.transfer ? (
            <span className="transfer-roles" data-testid="transfer-roles">
              {data.transfer.src} → {data.transfer.dst}
            </span>
          ) : null}
        </div>
      ) : null}
      <BoundTag bound={data.bound} />
      {data.unbilled ? (
        <span className="unbilled-tag" data-testid="unbilled-tag">
          {data.unbilled}
        </span>
      ) : null}
      {supernode ? (
        <div className="members">
          <button
            type="button"
            className="link-btn nodrag"
            aria-expanded={data.expanded}
            onClick={(e) => {
              e.stopPropagation();
              toggleExpanded(id);
            }}
          >
            {data.expanded ? '▾' : '▸'} {data.members.length} members
          </button>
          {data.expanded ? (
            <ul data-testid="supernode-members">
              {data.members.map((m) => (
                <li key={m.node.node_id} className={m.bound ? `bound-${m.bound.bound_type}` : ''}>
                  {m.node.name ?? m.node.node_id} <span className="op-type">{m.node.op_type}</span> <BoundTag bound={m.bound} />
                </li>
              ))}
            </ul>
          ) : null}
        </div>
      ) : null}
      <Handle type="source" position={Position.Bottom} />
    </div>
  );
});

const GroupBox = memo(function GroupBox({ data }: NodeProps<Node<GroupNodeData>>) {
  const edit = useStudio((s) => s.edit);
  return (
    <div className="group-box" data-testid="layer-group" data-group-id={data.groupId} style={{ width: data.width, height: data.height }}>
      {/* The node wrapper is click-through (issue #51): only the header takes pointer events and drags the group. */}
      <div className="group-head" style={{ pointerEvents: 'all' }}>
        <button
          type="button"
          className="link-btn nodrag"
          aria-expanded="true"
          aria-label={`Collapse ${data.title}`}
          onClick={() => edit('graph', (g) => setGroupCollapsed(g, data.groupId, true))}
        >
          ▾
        </button>
        <strong>{data.title}</strong>
        <span className="repeat-badge" data-testid="repeat-badge" title="layer_groups.repeat">
          ×{data.repeat}
        </span>
        <span className="stage">{data.stage}</span>
      </div>
    </div>
  );
});

const GroupCard = memo(function GroupCard({ data }: NodeProps<Node<GroupNodeData>>) {
  const edit = useStudio((s) => s.edit);
  return (
    <div className="group-card" data-testid="layer-group" data-group-id={data.groupId} style={{ width: data.width, minHeight: data.height }}>
      <Handle type="target" position={Position.Top} />
      <div className="group-head">
        <button
          type="button"
          className="link-btn nodrag"
          aria-expanded="false"
          aria-label={`Expand ${data.title}`}
          onClick={() => edit('graph', (g) => setGroupCollapsed(g, data.groupId, false))}
        >
          ▸
        </button>
        <strong>{data.title}</strong>
        <span className="repeat-badge" data-testid="repeat-badge">
          ×{data.repeat}
        </span>
      </div>
      <div className="stage">
        {data.count} ops · {data.stage}
      </div>
      <Handle type="source" position={Position.Bottom} />
    </div>
  );
});

const nodeTypes = { op: OpNode, groupBox: GroupBox, groupCard: GroupCard };
const edgeTypes = { placed: PlacedLabelEdge };

/** Edge styles on Canvas 2 (issue #55): never colour-only — the dash pattern is drawn in the legend. */
export function EdgeLegend() {
  return (
    <ul className="legend edge-legend" aria-label="Edge legend" data-testid="edge-legend">
      <li>
        <svg className="edge-swatch" width="26" height="8" aria-hidden="true">
          <line x1="1" y1="4" x2="25" y2="4" />
        </svg>
        tensor
      </li>
      <li>
        <svg className="edge-swatch control" width="26" height="8" aria-hidden="true">
          <line x1="1" y1="4" x2="25" y2="4" strokeDasharray="6 4" />
        </svg>
        control
      </li>
    </ul>
  );
}

export function BoundLegend() {
  return (
    <ul className="legend" aria-label="Bound type legend" data-testid="bound-legend">
      {(Object.keys(BOUND_META) as BoundType[]).map((b) => (
        <li key={b} className={`bound-tag bound-${b}`}>
          <span aria-hidden="true">{BOUND_META[b].icon}</span> {BOUND_META[b].label}-bound
        </li>
      ))}
    </ul>
  );
}

/** The graph currently displayed on Canvas 2 and its status. */
export function useDisplayedGraph(): { view: GraphDoc | null; loading: boolean; error: string | null } {
  const docs = useDocs();
  const graphView = useStudio((s) => s.graphView);
  const lowered = useStudio((s) => s.lowered);
  const fused = useStudio((s) => s.fused);
  const preview = useStudio((s) => s.preview);
  if (!docs.graph) return { view: null, loading: false, error: null };
  if (graphView === 'lowered') {
    return { view: lowered.data, loading: lowered.status === 'loading', error: lowered.status === 'error' ? lowered.error : null };
  }
  if (isPatchEmpty(docs.graph_patch)) return { view: docs.graph, loading: false, error: null };
  const key = previewKey(docs);
  const f = key ? fused[key] : undefined;
  if (f) return { view: f, loading: false, error: null };
  const p = preview.key === key ? preview : { status: 'loading', error: null };
  return {
    view: docs.graph,
    loading: p.status === 'loading' || p.status === 'idle',
    error: p.status === 'error' ? p.error : null,
  };
}

export function GraphCanvas() {
  const docs = useDocs();
  const s = useStudio((st) => st);
  const { view, loading, error } = useDisplayedGraph();
  const [fuseOpen, setFuseOpen] = useState(false);
  const sim = s.simulation;
  const bounds = useMemo(() => (sim.status === 'ok' && sim.data ? nodeBounds(sim.data, sim.rowIndex) : new Map()), [sim.status, sim.data, sim.rowIndex]);
  const stepRole = sim.status === 'ok' && sim.data ? rowRole(sim.data, sim.rowIndex) : null;
  const doc = docs.graph;
  const { attach, record, sizes } = useMeasured();
  /** Document nodes moved by the drag gesture in progress, and its undo coalesce key. */
  const drag = useRef<{ moved: Set<string>; key: string | null }>({ moved: new Set(), key: null });
  const built = useMemo(
    () => (view && doc ? graphFlow(view, doc, { selected: s.sel2, bounds, expanded: s.expanded, stepRole }) : { nodes: [], edges: [] }),
    [view, doc, s.sel2, bounds, s.expanded, stepRole],
  );
  const flow = useMemo(() => ({ nodes: attach(built.nodes), edges: built.edges }), [built, attach]);

  const onNodesChange = useCallback(
    (changes: NodeChange[]) => {
      record(changes);
      if (!view || !doc) return;
      const st = s;
      const selected = new Set(st.sel2);
      let selChanged = false;
      const moves = new Map<string, { x: number; y: number }>();
      const current = resolvePositions(view, doc);
      let sealAfter = false;
      for (const c of changes) {
        if (c.type === 'select') {
          if (c.id.startsWith('group:')) continue;
          selChanged = true;
          if (c.selected) selected.add(c.id);
          else selected.delete(c.id);
        } else if (c.type === 'position') {
          if (!c.dragging) sealAfter = true; // drag end (may carry no position) closes the undo step
          if (!c.position) continue;
          const p = { x: Math.round(c.position.x), y: Math.round(c.position.y) };
          if (c.id.startsWith('group:')) {
            // Dragging a group container moves all its members.
            const gid = c.id.slice('group:'.length);
            const box = flow.nodes.find((n) => n.id === c.id);
            if (!box) continue;
            const dx = p.x - box.position.x;
            const dy = p.y - box.position.y;
            for (const n of doc.nodes) {
              if (n.layer_group_id !== gid) continue;
              const q = current.get(n.node_id);
              if (q) moves.set(n.node_id, { x: q.x + dx, y: q.y + dy });
            }
          } else if (findGraphNode(doc, c.id)) {
            moves.set(c.id, p);
          } else {
            // Supernode / derived node: move the document members by the same delta.
            const vn = view.nodes.find((n) => n.node_id === c.id);
            const q = current.get(c.id);
            const members = vn && isSupernode(vn) ? (vn.attributes?.members as { node_id: string }[] | undefined) ?? [] : [];
            if (!q) continue;
            for (const m of members) {
              const mq = current.get(m.node_id);
              if (mq) moves.set(m.node_id, { x: mq.x + p.x - q.x, y: mq.y + p.y - q.y });
            }
          }
        }
      }
      if (moves.size) {
        const key = `move-graph:${[...moves.keys()].sort().join(',')}`;
        st.edit('graph', (g) => moveGraphNodes(g, moves), key);
        for (const id of moves.keys()) drag.current.moved.add(id);
        drag.current.key = key;
      }
      if (sealAfter) {
        // Issue #51: a drop never leaves blocks overlapping; the push is part of the same undo step.
        const { moved, key } = drag.current;
        drag.current = { moved: new Set(), key: null };
        if (moved.size) st.edit('graph', (g) => resolveGraphDrop(g, moved, { sizes }), key ?? undefined);
        st.sealHistory();
      }
      if (selChanged) st.select2([...selected]);
    },
    [view, doc, s, flow.nodes, record, sizes],
  );

  if (!doc) return <Empty>No graph document. Load a sample or import a SimGraph JSON file.</Empty>;
  const presets = s.meta?.fusion_presets ?? [];
  const selectedNodes = view ? s.sel2.map((id) => view.nodes.find((n) => n.node_id === id)).filter((n): n is NonNullable<typeof n> => !!n) : [];
  const single = selectedNodes.length === 1 ? selectedNodes[0]! : null;
  // Fuse groups reference source-graph node ids (the API fuses the document graph), so
  // supernodes created by the patch cannot be members: unfuse them first.
  const canFuse = s.graphView === 'source' && selectedNodes.length >= 2 && selectedNodes.every((n) => !!findGraphNode(doc, n.node_id));
  const canUnfuse = !!single && isSupernode(single);
  const patch = normalisePatch(docs.graph_patch);
  const viewToggle: { id: GraphView; label: string }[] = [
    { id: 'source', label: 'Source graph' },
    { id: 'lowered', label: `Lowered (${s.role ?? 'no role'})` },
  ];
  return (
    <div className="canvas-wrap" data-testid="graph-canvas">
      <div className="canvas-toolbar" role="toolbar" aria-label="Graph tools">
        <div className="segmented" role="radiogroup" aria-label="Graph view">
          {viewToggle.map((v) => (
            <button key={v.id} type="button" role="radio" aria-checked={s.graphView === v.id} className={s.graphView === v.id ? 'active' : ''} onClick={() => s.setGraphView(v.id)} disabled={v.id === 'lowered' && !docs.deployment}>
              {v.label}
            </button>
          ))}
        </div>
        <button type="button" disabled={!canFuse || s.fuseBusy} onClick={() => setFuseOpen(true)} title={s.graphView === 'lowered' ? 'Fuse in the Source view' : 'Shift-click or Shift-drag to select ≥ 2 nodes'}>
          Fuse ({selectedNodes.length})
        </button>
        <button type="button" disabled={!canUnfuse || s.fuseBusy} onClick={() => single && void s.unfuse(single.node_id)}>
          Unfuse
        </button>
        <label className="inline">
          Fusion preset
          <select value={docs.deployment?.fusions?.preset ?? ''} disabled={!docs.deployment} onChange={(e) => s.edit('deployment', (d) => setFusionPreset(d, e.target.value))}>
            {presets.map((p) => (
              <option key={p.name} value={p.name} title={p.description}>
                {p.name}
              </option>
            ))}
            {docs.deployment?.fusions?.preset && !presets.some((p) => p.name === docs.deployment?.fusions?.preset) ? <option value={docs.deployment.fusions.preset}>{docs.deployment.fusions.preset}</option> : null}
          </select>
        </label>
        <button
          type="button"
          disabled={!hasStoredPositions(doc)}
          title="Clear every stored node position and return to the automatic layout"
          onClick={() => {
            s.sealHistory();
            s.edit('graph', resetGraphLayout);
            s.sealHistory();
          }}
        >
          Reset layout
        </button>
        <span className="hint" data-testid="patch-summary">
          graph_patch: {patch.fusion_groups.length} group(s){patch.unfuse.length ? `, ${patch.unfuse.length} unfuse` : ''}
        </span>
        {bounds.size ? <BoundLegend /> : null}
        {view?.edges.some((e) => e.edge_kind === 'control') ? <EdgeLegend /> : null}
      </div>
      {loading ? <Loading label={s.graphView === 'lowered' ? 'Lowering graph…' : 'Applying graph_patch…'} /> : null}
      {error ? <ErrorBox>{error}</ErrorBox> : null}
      <div className="canvas" aria-label="Compute graph canvas">
        {view ? (
          <ReactFlow
            nodes={flow.nodes}
            edges={flow.edges}
            nodeTypes={nodeTypes}
            edgeTypes={edgeTypes}
            onNodesChange={onNodesChange}
            onPaneClick={() => s.select2([])}
            multiSelectionKeyCode={['Shift', 'Meta', 'Control']}
            selectionKeyCode="Shift"
            nodesConnectable={false}
            deleteKeyCode={null}
            minZoom={0.1}
            proOptions={{ hideAttribution: true }}
          >
            <InitialViewport fitKey={`graph:${doc.graph_id}`} />
            <Background />
            <Controls />
          </ReactFlow>
        ) : !loading && !error ? (
          <Empty>Nothing to display.</Empty>
        ) : null}
      </div>
      {fuseOpen ? (
        <FuseDialog
          memberIds={selectedNodes.map((n) => n.node_id)}
          onClose={() => setFuseOpen(false)}
          existing={[...(view?.nodes.map((n) => n.node_id) ?? []), ...patch.fusion_groups.map((g) => g.group_id)]}
        />
      ) : null}
      {single && fusionSource(single) === 'preset' ? <p className="hint">Unfusing a preset supernode adds it to graph_patch.unfuse.</p> : null}
    </div>
  );
}
