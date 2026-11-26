/** Side panel of Canvas 1: node / link / profile editors and the role panel. */
import { useEffect, useState } from 'react';
import { useDocs, useStudio } from '../store/context';
import { addProfile, findClusterNode, findLink, updateClusterNode, updateLink, updateProfile } from '../model/hardware';
import { addRole, parseBindings, removeRole, setRoleAxis, setRoleBindings } from '../model/deployment';
import { CLUSTER_NODE_KINDS, FABRIC_TYPES, PARALLEL_AXES, type HardwareDoc } from '../model/types';
import { Check, Empty, ErrorBox, Field, LeafEditor, Loading, Panel, Select } from './common';
import { fmtNum } from '../model/results';
import type { Route } from '../api/types';

function NodeEditor({ hw, id }: { hw: HardwareDoc; id: string }) {
  const edit = useStudio((s) => s.edit);
  const select1 = useStudio((s) => s.select1);
  const n = findClusterNode(hw, id);
  if (!n) return <Empty>Node {id} no longer exists.</Empty>;
  const set = (path: (string | number)[], v: unknown) => edit('hardware', (h) => updateClusterNode(h, id, path, v));
  return (
    <div data-testid="node-editor">
      <Field
        label="id"
        value={n.id}
        onCommit={(v) => {
          const next = String(v).trim();
          edit('hardware', (h) => updateClusterNode(h, id, ['id'], next));
          if (next && !findClusterNode(hw, next)) select1({ type: 'node', id: next });
        }}
      />
      <Select label="kind" value={n.kind as never} options={CLUSTER_NODE_KINDS} onChange={(v) => v && set(['kind'], v)} />
      {n.kind === 'compute_node' ? (
        <>
          <Select label="profile" value={(n.profile ?? '') as never} options={Object.keys(hw.node_profiles ?? {})} allowEmpty="—" onChange={(v) => set(['profile'], v || undefined)} />
          <Field label="count" kind="integer" value={n.count ?? 1} onCommit={(v) => set(['count'], v)} />
        </>
      ) : null}
      <h4>attributes</h4>
      <LeafEditor value={n.attributes ?? {}} onEdit={(p, v) => set(['attributes', ...p], v)} />
    </div>
  );
}

function LinkEditor({ hw, id }: { hw: HardwareDoc; id: string }) {
  const edit = useStudio((s) => s.edit);
  const l = findLink(hw, id);
  if (!l) return <Empty>Link {id} no longer exists.</Empty>;
  const set = (path: (string | number)[], v: unknown) => edit('hardware', (h) => updateLink(h, id, path, v));
  const ids = hw.cluster_nodes.map((n) => n.id);
  return (
    <div data-testid="link-editor">
      <Field label="id" value={l.id} onCommit={(v) => set(['id'], String(v))} />
      <Select label="src" value={l.src as never} options={ids} onChange={(v) => v && set(['src'], v)} />
      <Select label="dst" value={l.dst as never} options={ids} onChange={(v) => v && set(['dst'], v)} />
      <Select label="fabric_type" value={l.fabric_type as never} options={FABRIC_TYPES} onChange={(v) => v && set(['fabric_type'], v)} />
      <Field label="bandwidth_gbps" kind="number" value={l.bandwidth_gbps} onCommit={(v) => set(['bandwidth_gbps'], v)} />
      <Field label="latency_us" kind="number" value={l.latency_us} onCommit={(v) => set(['latency_us'], v)} />
      <Field label="oversubscription" kind="number" value={l.oversubscription ?? 1} onCommit={(v) => set(['oversubscription'], v)} />
      <Check label="bidirectional" checked={l.bidirectional !== false} onChange={(v) => set(['bidirectional'], v)} />
    </div>
  );
}

function ProfilesEditor({ hw, table }: { hw: HardwareDoc; table: 'node_profiles' | 'chip_profiles' }) {
  const edit = useStudio((s) => s.edit);
  const names = Object.keys(hw[table] ?? {});
  const [cur, setCur] = useState<string>(names[0] ?? '');
  useEffect(() => {
    if (!names.includes(cur)) setCur(names[0] ?? '');
  }, [names, cur]);
  const body = (hw[table] ?? {})[cur];
  return (
    <div>
      <div className="row">
        <Select label={table} value={cur as never} options={names} onChange={(v) => setCur(v)} />
        <button
          type="button"
          onClick={() => {
            let created = '';
            edit('hardware', (h) => {
              const r = addProfile(h, table, cur || undefined);
              created = r.name;
              return r.hw;
            });
            if (created) setCur(created);
          }}
        >
          + clone
        </button>
      </div>
      {body ? <LeafEditor value={body} onEdit={(p, v) => edit('hardware', (h) => updateProfile(h, table, cur, p, v))} /> : <Empty>No {table}.</Empty>}
    </div>
  );
}

export function RouteLine({ route }: { route: Route }) {
  return (
    <span className="route">
      {route.fabric_type} · {fmtNum(route.effective_bw_gbps)} Gb/s eff · {fmtNum(route.latency_us)} µs · {route.hops} hop{route.hops === 1 ? '' : 's'}
      {route.is_intra_node ? ' · intra-node' : ''}
    </span>
  );
}

function RolePanel() {
  const docs = useDocs();
  const edit = useStudio((s) => s.edit);
  const routes = useStudio((s) => s.routes);
  const refreshRoutes = useStudio((s) => s.refreshRoutes);
  const dep = docs.deployment;
  useEffect(() => {
    // Initial fetch; afterwards the store refreshes (debounced) on every committed edit.
    if (routes.status === 'idle' && dep && docs.hardware) void refreshRoutes();
  }, [routes.status, dep, docs.hardware, refreshRoutes]);
  if (!dep) return <Empty>No deployment document.</Empty>;
  return (
    <div data-testid="role-panel">
      {Object.entries(dep.roles).map(([role, cfg]) => {
        const r = routes.data?.roles[role];
        return (
          <fieldset key={role} className="role">
            <legend>
              {role}{' '}
              <button type="button" className="icon-btn" aria-label={`Remove role ${role}`} onClick={() => edit('deployment', (d) => removeRole(d, role))}>
                ×
              </button>
            </legend>
            <Field
              label="node_bindings"
              value={(cfg.node_bindings ?? []).join(' ')}
              placeholder="node-0:0-3 node-1"
              onCommit={(v) => edit('deployment', (d) => setRoleBindings(d, role, parseBindings(String(v))))}
            />
            <div className="axes">
              {PARALLEL_AXES.map((a) => (
                <Field key={a} label={a} kind="integer" value={cfg[a] ?? 1} onCommit={(v) => edit('deployment', (d) => setRoleAxis(d, role, a, v as number))} />
              ))}
            </div>
            {routes.status === 'ok' && r ? (
              <div className="routes" data-testid={`routes-${role}`}>
                <div>
                  <strong>{r.n_ranks}</strong> ranks · collective: <RouteLine route={r.collective_route} />
                </div>
                <div className="placements" aria-label={`${role} rank placements`}>
                  {r.placements.map((p) => (
                    <span key={p.global_rank} className="placement" title={`${p.chip_name} / ${p.node_profile_name}`}>
                      r{p.global_rank}→{p.node_id}:{p.local_gpu_id}
                    </span>
                  ))}
                </div>
                {r.hourly_cost_cny !== null ? <div>cost {fmtNum(r.hourly_cost_cny, 2)} CNY/h</div> : null}
              </div>
            ) : null}
          </fieldset>
        );
      })}
      <button type="button" onClick={() => edit('deployment', (d) => addRole(d).dep)}>
        + role
      </button>
      <div className="routes-status">
        {routes.status === 'loading' ? <Loading label="Resolving routes…" /> : null}
        {routes.status === 'error' ? <ErrorBox>Routes: {routes.error}</ErrorBox> : null}
        {routes.status === 'ok'
          ? routes.data!.p2d_routes.map((p) => (
              <div key={`${p.src_role}-${p.dst_role}`} data-testid="p2d-route">
                P→D {p.src_role}→{p.dst_role}: <RouteLine route={p.route} />
              </div>
            ))
          : null}
      </div>
    </div>
  );
}

export function ClusterPanel() {
  const docs = useDocs();
  const sel = useStudio((s) => s.sel1);
  const hw = docs.hardware;
  return (
    <div className="side">
      <Panel title="Selection" testId="cluster-selection">
        {!hw ? (
          <Empty>No hardware document.</Empty>
        ) : sel?.type === 'node' ? (
          <NodeEditor hw={hw} id={sel.id} />
        ) : sel?.type === 'link' ? (
          <LinkEditor hw={hw} id={sel.id} />
        ) : (
          <Empty>Select a node or link on the canvas.</Empty>
        )}
      </Panel>
      {hw ? (
        <Panel title="Profiles">
          <details>
            <summary>node_profiles</summary>
            <ProfilesEditor hw={hw} table="node_profiles" />
          </details>
          <details>
            <summary>chip_profiles</summary>
            <ProfilesEditor hw={hw} table="chip_profiles" />
          </details>
        </Panel>
      ) : null}
      <Panel title="Roles & routes">
        <RolePanel />
      </Panel>
    </div>
  );
}
