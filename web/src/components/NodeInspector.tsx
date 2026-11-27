/** Canvas 2 side panel: details of the selected op (from the displayed graph). */
import { useDocs, useStudio } from '../store/context';
import { insertedExplanation, isSupernode, sharding, supernodeMembers } from '../model/graph';
import { normalisePatch, restorePresetGroup } from '../model/patch';
import type { GraphNode, TensorMeta } from '../model/types';
import { Empty, Panel } from './common';
import { useDisplayedGraph } from './GraphCanvas';

function Tensors({ title, list }: { title: string; list?: TensorMeta[] }) {
  if (!list?.length) return null;
  return (
    <>
      <h4>{title}</h4>
      <table className="kv">
        <tbody>
          {list.map((t) => (
            <tr key={t.name}>
              <th scope="row">{t.name}</th>
              <td>[{t.shape.join(', ')}]</td>
              <td>{t.dtype}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </>
  );
}

function Json({ value }: { value: unknown }) {
  return <pre className="json">{JSON.stringify(value, null, 2)}</pre>;
}

export function NodeDetails({ node }: { node: GraphNode }) {
  const { members: _m, internal_edges: _i, boundary_edges: _b, restore_index: _r, ...attrs } = (node.attributes ?? {}) as Record<string, unknown>;
  void _m; void _i; void _b; void _r;
  const shard = sharding(node);
  const why = insertedExplanation(node);
  return (
    <div data-testid="node-details">
      {why ? (
        <p className="inserted-note" data-testid="inserted-explanation">
          <span className="auto-badge">auto</span> {why}
        </p>
      ) : null}
      <table className="kv">
        <tbody>
          <tr><th scope="row">node_id</th><td>{node.node_id}</td></tr>
          <tr><th scope="row">name</th><td>{node.name ?? '—'}</td></tr>
          <tr><th scope="row">op_type</th><td>{node.op_type}</td></tr>
          <tr><th scope="row">compute_dtype</th><td>{node.compute_dtype ?? '—'}</td></tr>
          <tr><th scope="row">layer_group</th><td>{node.layer_group_id ?? '—'}</td></tr>
        </tbody>
      </table>
      <Tensors title="inputs" list={node.inputs} />
      <Tensors title="weights" list={node.weights} />
      <Tensors title="outputs" list={node.outputs} />
      {Object.keys(attrs).length ? (<><h4>attributes</h4><Json value={attrs} /></>) : null}
      {shard ? (<><h4>sharding</h4><Json value={shard} /></>) : null}
      {isSupernode(node) ? (
        <>
          <h4>members</h4>
          <ul>{supernodeMembers(node).map((m) => <li key={m.node_id}>{m.name ?? m.node_id} <span className="op-type">{m.op_type}</span></li>)}</ul>
        </>
      ) : null}
    </div>
  );
}

export function NodeInspector() {
  const docs = useDocs();
  const sel2 = useStudio((s) => s.sel2);
  const edit = useStudio((s) => s.edit);
  const { view } = useDisplayedGraph();
  const patch = normalisePatch(docs.graph_patch);
  const nodes = view ? sel2.map((id) => view.nodes.find((n) => n.node_id === id)).filter((n): n is GraphNode => !!n) : [];
  return (
    <div className="side">
      <Panel title="Node inspector" testId="node-inspector">
        {nodes.length === 0 ? <Empty>Select a node (Shift-click / Shift-drag for multi-select).</Empty> : nodes.length === 1 ? <NodeDetails node={nodes[0]!} /> : (
          <ul>{nodes.map((n) => <li key={n.node_id}>{n.name ?? n.node_id} <span className="op-type">{n.op_type}</span></li>)}</ul>
        )}
      </Panel>
      <Panel title="graph_patch">
        {patch.fusion_groups.length === 0 && patch.unfuse.length === 0 ? <Empty>No custom fusion groups.</Empty> : (
          <ul data-testid="patch-groups">
            {patch.fusion_groups.map((g) => <li key={g.group_id}><strong>{g.group_id}</strong> {g.fusion_kind ? `(${g.fusion_kind})` : ''}: {g.member_node_ids.join(', ')}</li>)}
            {patch.unfuse.map((u) => (
              <li key={u}>
                unfuse <strong>{u}</strong>{' '}
                <button type="button" className="link-btn" onClick={() => edit('graph_patch', (p) => restorePresetGroup(p, u))}>restore</button>
              </li>
            ))}
          </ul>
        )}
      </Panel>
    </div>
  );
}
