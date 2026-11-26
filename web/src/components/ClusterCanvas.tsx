/** Canvas 1 — cluster & network topology (`hardware` + `deployment`). */
import { memo, useCallback, useMemo } from 'react';
import {
  Background,
  Controls,
  Handle,
  MarkerType,
  Position,
  ReactFlow,
  type Connection,
  type Edge,
  type Node,
  type NodeChange,
  type EdgeChange,
  type NodeProps,
} from '@xyflow/react';
import { useDocs, useStudio } from '../store/context';
import {
  addClusterNode,
  addLink,
  clusterPositions,
  computeNodeInfo,
  moveClusterNode,
  removeClusterNode,
  removeLink,
} from '../model/hardware';
import { rolesOnNode } from '../model/deployment';
import { CLUSTER_NODE_KINDS, type ClusterNodeKind, type HardwareDoc } from '../model/types';
import { Empty } from './common';
import { useMeasured } from './useMeasured';
import { InitialViewport, SelfLoopEdge, selfLoopExtent } from './flowExtras';

const KIND_META: Record<string, { label: string; icon: string }> = {
  compute_node: { label: 'compute', icon: '▣' },
  switch: { label: 'switch', icon: '⇄' },
  gateway: { label: 'gateway', icon: '⇥' },
  kv_storage: { label: 'storage', icon: '⛁' },
};

export type ClusterNodeData = {
  id: string;
  kind: string;
  chip?: string;
  gpus?: number;
  profile?: string;
  roles: string[];
};

const ClusterNodeView = memo(function ClusterNodeView({ data, selected }: NodeProps<Node<ClusterNodeData>>) {
  const meta = KIND_META[data.kind] ?? { label: data.kind, icon: '?' };
  return (
    <div className={`cnode kind-${data.kind}${selected ? ' selected' : ''}`} data-testid="cluster-node" aria-label={`${meta.label} ${data.id}`}>
      <Handle type="target" position={Position.Top} />
      <div className="cnode-head">
        <span aria-hidden="true">{meta.icon}</span> <strong>{data.id}</strong>
        <span className="cnode-kind">{meta.label}</span>
      </div>
      {data.kind === 'compute_node' ? (
        <div className="cnode-body">
          <span>{data.chip ?? '?'}</span> · <span>{data.gpus ?? '?'} GPU</span>
          {data.roles.length ? (
            <div className="cnode-roles">
              {data.roles.map((r) => (
                <span key={r} className="chip-role">
                  {r}
                </span>
              ))}
            </div>
          ) : null}
        </div>
      ) : null}
      <Handle type="source" position={Position.Bottom} />
    </div>
  );
});

const nodeTypes = { cluster: ClusterNodeView };
/** `src === dst` links (e.g. a node's own RoCE fabric) are drawn as a labelled loop (issue #31). */
const edgeTypes = { selfLoop: SelfLoopEdge };

export function linkLabel(l: { fabric_type: string; bandwidth_gbps: number; latency_us: number; oversubscription?: number }): string {
  const os = l.oversubscription && l.oversubscription !== 1 ? ` · ${l.oversubscription}:1` : '';
  return `${l.fabric_type} · ${l.bandwidth_gbps} Gb/s · ${l.latency_us} µs${os}`;
}

export function clusterFlow(hw: HardwareDoc, deployment: Parameters<typeof rolesOnNode>[0], selected: { type: string; id: string } | null) {
  const pos = clusterPositions(hw);
  const nodes: Node<ClusterNodeData>[] = hw.cluster_nodes.map((n) => {
    const info = n.kind === 'compute_node' ? computeNodeInfo(hw, n) : {};
    return {
      id: n.id,
      type: 'cluster',
      position: pos.get(n.id)!,
      selected: selected?.type === 'node' && selected.id === n.id,
      data: { id: n.id, kind: n.kind, chip: info.chip, gpus: info.gpus, profile: n.profile, roles: rolesOnNode(deployment, n.id) },
    };
  });
  const edges: Edge[] = (hw.cluster_links ?? []).map((l) => ({
    id: l.id,
    type: l.src === l.dst ? 'selfLoop' : undefined,
    source: l.src,
    target: l.dst,
    label: linkLabel(l),
    selected: selected?.type === 'link' && selected.id === l.id,
    markerEnd: l.bidirectional === false ? { type: MarkerType.ArrowClosed } : undefined,
    data: { fabric: l.fabric_type },
    className: `link fabric-${l.fabric_type}`,
  }));
  return { nodes, edges };
}

export function ClusterCanvas() {
  const docs = useDocs();
  const sel = useStudio((s) => s.sel1);
  const edit = useStudio((s) => s.edit);
  const select1 = useStudio((s) => s.select1);
  const seal = useStudio((s) => s.sealHistory);
  const hw = docs.hardware;
  const measured = useMeasured();
  const built = useMemo(() => (hw ? clusterFlow(hw, docs.deployment, sel) : { nodes: [], edges: [] }), [hw, docs.deployment, sel]);
  const { attach, record } = measured;
  const flow = useMemo(() => ({ nodes: attach(built.nodes), edges: built.edges }), [built, attach]);
  // Self-loops are drawn right of their node: include them in the initial viewport.
  const loopExtents = useCallback(
    (nodes: Node[]) =>
      built.edges.flatMap((e) => {
        const n = e.type === 'selfLoop' ? nodes.find((m) => m.id === e.source) : undefined;
        if (!n?.measured?.width || !n.measured.height) return [];
        return [selfLoopExtent({ x: n.position.x, y: n.position.y, width: n.measured.width, height: n.measured.height }, String(e.label ?? ''))];
      }),
    [built.edges],
  );

  const onNodesChange = useCallback(
    (changes: NodeChange[]) => {
      record(changes);
      let removed = false;
      for (const c of changes) {
        if (c.type === 'position') {
          const p = c.position;
          if (p) edit('hardware', (h) => moveClusterNode(h, c.id, { x: Math.round(p.x), y: Math.round(p.y) }), `move-cluster:${c.id}`);
          if (!c.dragging) seal(); // drag end (may carry no position) closes the undo step
        } else if (c.type === 'remove') {
          // One keyboard delete = one undo step (node + its links).
          edit('hardware', (h) => removeClusterNode(h, c.id), 'delete-selection');
          removed = true;
        } else if (c.type === 'select' && c.selected) {
          select1({ type: 'node', id: c.id });
        }
      }
      if (removed) seal();
    },
    [edit, select1, seal, record],
  );
  const onEdgesChange = useCallback(
    (changes: EdgeChange[]) => {
      let removed = false;
      for (const c of changes) {
        if (c.type === 'remove') {
          edit('hardware', (h) => removeLink(h, c.id), 'delete-selection');
          removed = true;
        } else if (c.type === 'select' && c.selected) select1({ type: 'link', id: c.id });
      }
      if (removed) seal();
    },
    [edit, select1, seal],
  );
  const onConnect = useCallback(
    (c: Connection) => {
      if (c.source && c.target) edit('hardware', (h) => addLink(h, { src: c.source, dst: c.target }));
    },
    [edit],
  );

  if (!hw) return <Empty>No hardware document. Load a sample or import a cluster_hardware JSON file.</Empty>;
  return (
    <div className="canvas-wrap" data-testid="cluster-canvas">
      <div className="canvas-toolbar" role="toolbar" aria-label="Cluster tools">
        {CLUSTER_NODE_KINDS.map((k: ClusterNodeKind) => (
          <button key={k} type="button" onClick={() => edit('hardware', (h) => addClusterNode(h, { kind: k }))}>
            + {KIND_META[k]!.label}
          </button>
        ))}
        <button
          type="button"
          disabled={!sel || (sel.type !== 'node' && sel.type !== 'link')}
          onClick={() => {
            if (!sel) return;
            if (sel.type === 'node') edit('hardware', (h) => removeClusterNode(h, sel.id));
            if (sel.type === 'link') edit('hardware', (h) => removeLink(h, sel.id));
            select1(null);
          }}
        >
          Delete selected
        </button>
        <span className="hint">Drag between handles to draw a link · Del removes the selection</span>
      </div>
      <div className="canvas" aria-label="Cluster topology canvas">
        <ReactFlow
          nodes={flow.nodes}
          edges={flow.edges}
          nodeTypes={nodeTypes}
          edgeTypes={edgeTypes}
          onNodesChange={onNodesChange}
          onEdgesChange={onEdgesChange}
          onConnect={onConnect}
          onPaneClick={() => select1(null)}
          minZoom={0.2}
          deleteKeyCode={['Delete', 'Backspace']}
          proOptions={{ hideAttribution: true }}
        >
          <InitialViewport fitKey={`cluster:${hw.cluster_id}`} extra={loopExtents} />
          <Background />
          <Controls />
        </ReactFlow>
      </div>
    </div>
  );
}
