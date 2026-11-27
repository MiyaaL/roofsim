/**
 * Component tests (jsdom) for the Studio, driven by the recorded real API fixtures.
 * React Flow renders nodes/edges in jsdom thanks to the measurement stubs in
 * src/test/setup.ts. No visual verification happens here.
 */
import { describe, expect, it } from 'vitest';
import { act, fireEvent, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { renderStudio } from '../../test/render';
import { F } from '../../test/fixtures';
import { opsForRow, fmtNum, boundMeta } from '../../model/results';

const edgesIn = (el: HTMLElement) => el.querySelectorAll('.react-flow__edge');

async function waitEdges(el: HTMLElement, n: number) {
  await waitFor(() => expect(edgesIn(el)).toHaveLength(n), { timeout: 3000 });
}

async function loaded() {
  const r = renderStudio();
  await waitFor(() => expect(r.store.getState().docs().workload).not.toBeNull());
  return r;
}

async function openGraph(user: ReturnType<typeof userEvent.setup>) {
  await user.click(screen.getByRole('tab', { name: /Compute graph/ }));
  return screen.findByTestId('graph-canvas');
}

describe('Studio shell', () => {
  it('loads the samples: Canvas 1 renders cluster_nodes and cluster_links', async () => {
    await loaded();
    const canvas = await screen.findByTestId('cluster-canvas');
    const hw = F.sampleHardware.body;
    await waitFor(() => expect(within(canvas).getAllByTestId('cluster-node')).toHaveLength(hw.cluster_nodes.length));
    await waitEdges(canvas, hw.cluster_links!.length);
    // compute node shows chip, GPU count and roles bound to it
    const node0 = within(canvas).getByLabelText('compute node-0');
    expect(node0).toHaveTextContent('B300');
    expect(node0).toHaveTextContent('8 GPU');
    expect(node0).toHaveTextContent('prefill');
    expect(node0).toHaveTextContent('decode');
    // link labels: fabric, bandwidth, latency
    expect(canvas).toHaveTextContent('ethernet · 25 Gb/s · 150 µs');
  });

  it('Canvas 1 role panel shows routes from /hardware/routes', async () => {
    await loaded();
    const decode = await screen.findByTestId('routes-decode');
    const r = F.routes.body.roles.decode!;
    expect(decode).toHaveTextContent(`${r.n_ranks} ranks`);
    expect(decode).toHaveTextContent('nvlink5 · 900 Gb/s eff · 1.5 µs · 1 hop');
    expect(within(decode).getByLabelText('decode rank placements')).toHaveTextContent('r0→node-0:4');
    expect(screen.getByTestId('p2d-route')).toHaveTextContent('P→D prefill→decode');
  });

  it('Canvas 1 shows the routes API error inline', async () => {
    const r = renderStudio({ 'POST /api/v1/hardware/routes': () => F.routesError });
    await waitFor(() => expect(r.store.getState().docs().hardware).not.toBeNull());
    expect(await screen.findByText(/Routes: Unknown cluster node 'node-9'/)).toBeInTheDocument();
  });

  it('Canvas 1 add node / delete / undo / redo', async () => {
    const user = userEvent.setup();
    const { store } = await loaded();
    const canvas = await screen.findByTestId('cluster-canvas');
    await waitFor(() => expect(within(canvas).getAllByTestId('cluster-node')).toHaveLength(2));
    await user.click(screen.getByRole('button', { name: '+ switch' }));
    await waitFor(() => expect(within(canvas).getAllByTestId('cluster-node')).toHaveLength(3));
    expect(store.getState().docs().hardware!.cluster_nodes.at(-1)).toEqual({ id: 'switch-2', kind: 'switch' });
    await user.click(screen.getByRole('button', { name: 'Undo' }));
    await waitFor(() => expect(within(canvas).getAllByTestId('cluster-node')).toHaveLength(2));
    await user.click(screen.getByRole('button', { name: 'Redo' }));
    await waitFor(() => expect(within(canvas).getAllByTestId('cluster-node')).toHaveLength(3));
    // keyboard undo
    fireEvent.keyDown(window, { key: 'z', ctrlKey: true });
    await waitFor(() => expect(within(canvas).getAllByTestId('cluster-node')).toHaveLength(2));
  });

  it('Canvas 1 link editor validates numeric type client-side and commits on blur', async () => {
    const user = userEvent.setup();
    const { store } = await loaded();
    act(() => store.getState().select1({ type: 'link', id: 'link-gw-node0' }));
    const editor = await screen.findByTestId('link-editor');
    const bw = within(editor).getByLabelText('bandwidth_gbps');
    await user.clear(bw);
    await user.type(bw, 'fast');
    await user.tab();
    expect(within(editor).getByRole('alert')).toHaveTextContent('expected a number');
    expect(store.getState().docs().hardware!.cluster_links![0]!.bandwidth_gbps).toBe(25);
    await user.clear(bw);
    await user.type(bw, '100{Enter}');
    expect(store.getState().docs().hardware!.cluster_links![0]!.bandwidth_gbps).toBe(100);
  });

  it('Canvas 2 renders the graph folded by layer_groups with ×repeat badges', async () => {
    const user = userEvent.setup();
    await loaded();
    const canvas = await openGraph(user);
    const g = F.sampleGraph.body;
    await waitFor(() => expect(within(canvas).getAllByTestId('graph-node')).toHaveLength(g.nodes.length));
    expect(within(canvas).getAllByTestId('layer-group')).toHaveLength(g.layer_groups.length);
    expect(within(canvas).getAllByTestId('repeat-badge').map((b) => b.textContent)).toEqual(['×2', '×1']);
    await waitEdges(canvas, g.edges.length);
    // collapse the decoder block: 13 members become one card
    await user.click(within(canvas).getByRole('button', { name: 'Collapse Sparse MoE Block' }));
    await waitFor(() => expect(within(canvas).getAllByTestId('graph-node')).toHaveLength(3));
    await waitEdges(canvas, 3);
  });

  it('Canvas 2: group bodies are click-through, headers drag; Reset layout clears positions and is undoable (issue #51)', async () => {
    const user = userEvent.setup();
    const { store } = await loaded();
    const canvas = await openGraph(user);
    await waitFor(() => expect(within(canvas).getAllByTestId('layer-group').length).toBeGreaterThan(0));
    for (const box of canvas.querySelectorAll<HTMLElement>('.react-flow__node-groupBox')) {
      expect(box.style.pointerEvents).toBe('none');
      expect(box.querySelector<HTMLElement>('.group-head')!.style.pointerEvents).toBe('all');
    }
    const reset = within(canvas).getByRole('button', { name: 'Reset layout' });
    expect(reset).toBeDisabled();
    const before = store.getState().docs().graph!;
    const id = before.nodes[0]!.node_id;
    act(() => store.getState().edit('graph', (g) => ({ ...g, nodes: g.nodes.map((n) => (n.node_id === id ? { ...n, ui_layout: { x: 5, y: 7 } } : n)) })));
    await waitFor(() => expect(reset).toBeEnabled());
    await user.click(reset);
    expect(store.getState().docs().graph!.nodes.find((n) => n.node_id === id)!.ui_layout).toBeUndefined();
    expect(reset).toBeDisabled();
    act(() => store.getState().undo());
    expect(store.getState().docs().graph!.nodes.find((n) => n.node_id === id)!.ui_layout).toEqual({ x: 5, y: 7 });
  });

  it('Canvas 2 lowered view shows the API-lowered graph for the role', async () => {
    const user = userEvent.setup();
    const { calls } = await loaded();
    const canvas = await openGraph(user);
    await user.click(within(canvas).getByRole('radio', { name: /Lowered \(decode\)/ }));
    await waitFor(() => expect(within(canvas).getAllByTestId('graph-node')).toHaveLength(F.lowerDecode.body.graph.nodes.length));
    expect(calls.some((c) => c.path === '/api/v1/graph/lower')).toBe(true);
    const sn = canvas.querySelector('[data-node-id="dec_grouped_experts__megamoe"]') as HTMLElement;
    expect(sn).toHaveTextContent('fused_supernode');
    await user.click(within(sn).getByRole('button', { name: /4 members/ }));
    expect(within(sn).getByTestId('supernode-members')).toHaveTextContent('topk_router');
  });

  it('Lowered view: pd_kv_transfer is muted with "billed on prefill" under decode, bound under prefill; auto badge, inspector note, dashed control edge (#55)', async () => {
    const user = userEvent.setup();
    const { store } = await loaded();
    await user.click(screen.getByRole('button', { name: 'Run' }));
    await waitFor(() => expect(store.getState().simulation.status).toBe('ok'));
    const sim = F.simulate.body;
    const decodeRow = sim.summary.findIndex((r) => r.role === 'decode');
    const prefillRow = sim.summary.findIndex((r) => r.role === 'prefill');
    expect(store.getState().simulation.rowIndex).toBe(decodeRow);
    const canvas = await openGraph(user);
    await user.click(within(canvas).getByRole('radio', { name: /Lowered \(decode\)/ }));
    await waitFor(() => expect(canvas.querySelector('[data-node-id="pd_kv_transfer"]')).not.toBeNull());
    const kv = () => canvas.querySelector('[data-node-id="pd_kv_transfer"]') as HTMLElement;

    // Decode step: no cost row → muted, with a text tag (not colour only), still visible.
    expect(opsForRow(sim, sim.summary[decodeRow]!).some((o) => o.node_id === 'pd_kv_transfer')).toBe(false);
    expect(kv()).toHaveClass('unbilled');
    expect(kv().dataset.unbilled).toBe('true');
    expect(within(kv()).getByTestId('unbilled-tag')).toHaveTextContent('billed on prefill');
    expect(within(kv()).queryByTestId('bound-tag')).toBeNull();
    // Auto-inserted marker and roles.
    expect(within(kv()).getByTestId('auto-badge')).toHaveTextContent('auto');
    expect(within(kv()).getByTestId('transfer-roles')).toHaveTextContent('prefill → decode');
    // Billed nodes of the same step are not muted and carry no auto badge.
    const attn = canvas.querySelector('[data-node-id="dec_gqa_attn"]') as HTMLElement;
    expect(attn).not.toHaveClass('unbilled');
    expect(within(attn).queryByTestId('auto-badge')).toBeNull();
    expect(within(attn).getByTestId('bound-tag')).toBeInTheDocument();

    // Control edge is dashed and the legend explains it.
    const ctrl = canvas.querySelector('.react-flow__edge.kind-control') as HTMLElement;
    expect(ctrl).not.toBeNull();
    expect(ctrl.querySelector('path.react-flow__edge-path')!.getAttribute('style') ?? '').toMatch(/stroke-dasharray/);
    expect(canvas.querySelector('.react-flow__edge.kind-tensor path.react-flow__edge-path')!.getAttribute('style') ?? '').not.toMatch(/stroke-dasharray/);
    expect(within(canvas).getByTestId('edge-legend')).toHaveTextContent('control');
    expect(within(canvas).getByTestId('edge-legend')).toHaveTextContent('tensor');

    // Prefill step (the billing role): normal bound tag and time, no muted state.
    act(() => store.getState().setRowIndex(prefillRow));
    const billed = opsForRow(sim, sim.summary[prefillRow]!).find((o) => o.node_id === 'pd_kv_transfer')!;
    await waitFor(() => expect(kv()).not.toHaveClass('unbilled'));
    expect(within(kv()).queryByTestId('unbilled-tag')).toBeNull();
    expect(within(kv()).getByTestId('bound-tag')).toHaveTextContent(`${boundMeta(billed.bound_type).label} · ${fmtNum(billed.t_total_ms)} ms`);
    expect(within(kv()).getByTestId('auto-badge')).toBeInTheDocument();

    // Node inspector: one-line plain-language explanation at the top.
    act(() => store.getState().select2(['pd_kv_transfer']));
    const details = await screen.findByTestId('node-details');
    const note = within(details).getByTestId('inserted-explanation');
    expect(note).toHaveTextContent('Inserted by the sharding pass: KV-cache hand-off from prefill to decode.');
    expect(details.firstElementChild).toBe(note);
    // A source-graph node gets no such note.
    act(() => store.getState().select2(['dec_gqa_attn']));
    await waitFor(() => expect(screen.getByTestId('node-details')).toHaveTextContent('dec_gqa_attn'));
    expect(screen.queryByTestId('inserted-explanation')).toBeNull();
  });

  it('Source view without a simulation shows no muted nodes; its own control edges are dashed with a legend (#55)', async () => {
    const user = userEvent.setup();
    await loaded();
    const canvas = await openGraph(user);
    await waitFor(() => expect(within(canvas).getAllByTestId('graph-node').length).toBe(F.sampleGraph.body.nodes.length));
    expect(canvas.querySelectorAll('.gnode.unbilled')).toHaveLength(0);
    expect(within(canvas).queryAllByTestId('auto-badge')).toHaveLength(0);
    // The sample graph has a control edge of its own: same dashed style and legend.
    await waitFor(() => expect(canvas.querySelectorAll('.react-flow__edge.kind-control')).toHaveLength(F.sampleGraph.body.edges.filter((e) => e.edge_kind === 'control').length));
    expect(within(canvas).getByTestId('edge-legend')).toHaveTextContent('control');
  });

  it('run simulation → bound colouring on Canvas 2 and inspector values match the fixture', async () => {
    const user = userEvent.setup();
    const { store } = await loaded();
    await user.click(screen.getByRole('button', { name: 'Run' }));
    await waitFor(() => expect(store.getState().simulation.status).toBe('ok'));
    const sim = F.simulate.body;
    const rowIndex = sim.summary.findIndex((r) => r.role === 'decode');
    const row = sim.summary[rowIndex]!;
    const ops = opsForRow(sim, row);

    // Canvas 2 colouring (source view: members of the preset supernode are coloured from op_results.members)
    const canvas = await openGraph(user);
    await waitFor(() => expect(within(canvas).getAllByTestId('graph-node').length).toBeGreaterThan(0));
    for (const o of ops.filter((x) => F.sampleGraph.body.nodes.some((n) => n.node_id === x.node_id))) {
      const el = canvas.querySelector(`[data-node-id="${o.node_id}"]`) as HTMLElement;
      expect(el.dataset.bound).toBe(o.bound_type);
      expect(el).toHaveClass(`bound-${o.bound_type}`);
      const tag = within(el).getByTestId('bound-tag');
      expect(tag).toHaveTextContent(boundMeta(o.bound_type).label); // not colour-only
      expect(tag).toHaveTextContent(`${fmtNum(o.t_total_ms)} ms`);
    }
    const router = canvas.querySelector('[data-node-id="dec_moe_router"]') as HTMLElement;
    const member = sim.records[rowIndex]!.result!.op_results.flatMap((o) => o.members).find((m) => m.node_id === 'dec_moe_router')!;
    expect(router.dataset.bound).toBe(member.bound_type);
    const legend = within(canvas).getByTestId('bound-legend');
    expect(legend).toHaveTextContent('Compute-bound');
    expect(legend).toHaveTextContent('▲');

    // Inspector
    await user.click(screen.getByRole('tab', { name: 'Inspector' }));
    expect(screen.getByTestId('card-step')).toHaveTextContent(`${fmtNum(row.step_ms)} ms`);
    expect(screen.getByTestId('card-bottleneck')).toHaveTextContent(boundMeta(row.dominant_bottleneck).label);
    expect(screen.getByTestId('card-tps')).toHaveTextContent(fmtNum(row.tokens_per_s, 0));
    expect(screen.getByTestId('hbm-gauge')).toHaveTextContent(`${fmtNum(row.hbm_peak_gb, 2)} / ${fmtNum(row.hbm_capacity_gb, 0)} GB`);
    expect(screen.getByTestId('hbm-gauge')).not.toHaveTextContent('OOM');
    const rows = within(screen.getByTestId('op-breakdown')).getAllByTestId('op-row');
    expect(rows).toHaveLength(ops.length);
    const slowest = [...ops].sort((a, b) => b.t_total_ms - a.t_total_ms)[0]!;
    expect(rows[0]!.dataset.nodeId).toBe(slowest.node_id); // default sort: t_total desc
    await user.click(screen.getByRole('button', { name: /t_total ms/ }));
    expect(within(screen.getByTestId('op-breakdown')).getAllByTestId('op-row')[0]!.dataset.nodeId).not.toBe(slowest.node_id);
    expect(screen.getByTestId('roofline')).toBeInTheDocument();
    expect(screen.getByTestId('ceiling-compute')).toBeInTheDocument();
    expect(screen.getByTestId('ceiling-hbm')).toBeInTheDocument();
    expect(screen.getAllByTestId('result-row')).toHaveLength(sim.summary.length);

    // click an op in the breakdown selects it on Canvas 2
    const target = ops.find((o) => o.n_members === 0 && o.op_type !== 'kv_transfer')!;
    await user.click(within(screen.getByTestId('op-breakdown')).getByRole('button', { name: target.name! }));
    expect(store.getState().tab).toBe('graph');
    expect(store.getState().sel2).toEqual([target.node_id]);
    expect(await screen.findByTestId('node-details')).toHaveTextContent(target.node_id);
  });

  it('sweep results show error rows as such', async () => {
    const user = userEvent.setup();
    const { store } = await loaded();
    await user.click(screen.getByRole('tab', { name: 'Inspector' }));
    await user.click(screen.getByRole('button', { name: 'Run sweep' }));
    await waitFor(() => expect(store.getState().simulation.kind).toBe('sweep'));
    const sw = F.sweep.body;
    expect(screen.getByTestId('sweep-counts')).toHaveTextContent(`${sw.n_points} points · ${sw.n_ok} ok · ${sw.n_error} error`);
    const errs = screen.getAllByTestId('result-row-error');
    expect(errs).toHaveLength(sw.n_error);
    expect(errs[0]).toHaveTextContent('✗ error: Role');
    expect(screen.getAllByTestId('result-row')).toHaveLength(sw.n_ok);
  });

  it('fuse / unfuse flow through the API', async () => {
    const user = userEvent.setup();
    const { store, calls } = await loaded();
    const canvas = await openGraph(user);
    await waitFor(() => expect(within(canvas).getAllByTestId('graph-node').length).toBeGreaterThan(0));
    const fuseBtn = within(canvas).getByRole('button', { name: /^Fuse/ });
    expect(fuseBtn).toBeDisabled();
    act(() => store.getState().select2(['dec_qkv_proj', 'dec_gqa_attn']));
    expect(fuseBtn).toHaveTextContent('Fuse (2)');
    await user.click(fuseBtn);
    const dialog = await screen.findByTestId('fuse-dialog');
    await user.clear(within(dialog).getByLabelText('group_id'));
    await user.type(within(dialog).getByLabelText('group_id'), 'qkv_attn');
    await user.selectOptions(within(dialog).getByLabelText('fusion_kind'), 'compute_hbm');
    await user.click(within(dialog).getByRole('button', { name: 'Fuse' }));
    await waitFor(() => expect(screen.queryByTestId('fuse-dialog')).toBeNull());
    const fuseCall = calls.find((c) => c.path === '/api/v1/graph/patch/fuse')!;
    expect((fuseCall.body as { group: unknown }).group).toEqual({ group_id: 'qkv_attn', member_node_ids: ['dec_qkv_proj', 'dec_gqa_attn'], fusion_kind: 'compute_hbm' });
    // canvas now shows the API-fused graph: supernode replaces the two members
    await waitFor(() => expect(within(canvas).getAllByTestId('graph-node')).toHaveLength(F.fuse.body.graph.nodes.length));
    const sn = canvas.querySelector('[data-node-id="qkv_attn"]') as HTMLElement;
    expect(sn).toHaveTextContent('fused_supernode');
    expect(canvas.querySelector('[data-node-id="dec_qkv_proj"]')).toBeNull();
    expect(within(canvas).getByTestId('patch-summary')).toHaveTextContent('graph_patch: 1 group(s)');
    // a patch supernode cannot be a fuse member (the API fuses source-graph ids)
    act(() => store.getState().select2(['qkv_attn', 'dec_o_proj']));
    expect(within(canvas).getByRole('button', { name: /^Fuse/ })).toBeDisabled();
    act(() => store.getState().select2(['qkv_attn']));
    const sn2 = () => canvas.querySelector('[data-node-id="qkv_attn"]') as HTMLElement;
    await user.click(within(sn2()).getByRole('button', { name: /2 members/ }));
    expect(within(sn2()).getByTestId('supernode-members')).toHaveTextContent('qkv_gemm');
    // unfuse
    const unfuse = within(canvas).getByRole('button', { name: 'Unfuse' });
    expect(unfuse).toBeEnabled();
    await user.click(unfuse);
    await waitFor(() => expect(store.getState().docs().graph_patch).toEqual(F.unfuse.body.graph_patch));
    await waitFor(() => expect(within(canvas).getAllByTestId('graph-node')).toHaveLength(F.sampleGraph.body.nodes.length));
  });

  it('Source view shows an unfuse-only graph_patch via /graph/patch/apply', async () => {
    const user = userEvent.setup();
    const { store, calls } = await loaded();
    const canvas = await openGraph(user);
    await waitFor(() => expect(within(canvas).getAllByTestId('graph-node')).toHaveLength(F.sampleGraph.body.nodes.length));
    act(() => store.getState().setDocument('graph_patch', F.applyUnfusePreset.request.graph_patch as never));
    await waitFor(() => expect(calls.some((c) => c.path === '/api/v1/graph/patch/apply')).toBe(true));
    await waitFor(() => expect(within(canvas).getAllByTestId('graph-node')).toHaveLength(F.applyUnfusePreset.body.graph.nodes.length));
    expect(within(canvas).getByTestId('patch-summary')).toHaveTextContent('graph_patch: 0 group(s), 1 unfuse');
    expect(canvas.querySelector('[data-node-id="dec_grouped_experts__megamoe"]')).toBeNull();
    expect(canvas.textContent).not.toMatch(/see the Lowered view/);
    expect(screen.queryByTestId('toast')).toBeNull();
  });

  it('an unfuse-only graph_patch without a deployment shows the deployment_required toast', async () => {
    const user = userEvent.setup();
    const { store } = await loaded();
    const canvas = await openGraph(user);
    act(() => {
      store.getState().setDocument('deployment', null);
      store.getState().setDocument('graph_patch', F.applyDeploymentRequired.request.graph_patch as never);
    });
    const toast = await screen.findByTestId('toast');
    expect(toast).toHaveTextContent('graph_patch preview');
    expect(toast).toHaveTextContent('deployment_required');
    expect(toast).toHaveTextContent('must be supplied');
    // the source graph stays visible with the error inline
    expect(within(canvas).getAllByTestId('graph-node')).toHaveLength(F.sampleGraph.body.nodes.length);
  });

  it('a 400 from the API is surfaced in a toast with type and message', async () => {
    const user = userEvent.setup();
    const { store } = renderStudio({ 'POST /api/v1/simulate': () => F.error400Unbound });
    await waitFor(() => expect(store.getState().docs().workload).not.toBeNull());
    await user.click(screen.getByRole('button', { name: 'Run' }));
    const toast = await screen.findByTestId('toast');
    expect(toast).toHaveTextContent('Simulation failed');
    expect(toast).toHaveTextContent('HTTP 400');
    expect(toast).toHaveTextContent('unbound_symbols');
    expect(toast).toHaveTextContent('Unbound symbolic dimensions: H');
    await user.click(within(toast).getByRole('button', { name: /Dismiss/ }));
    expect(screen.queryByTestId('toast')).toBeNull();
    await user.click(screen.getByRole('tab', { name: 'Inspector' }));
    expect(screen.getAllByRole('alert').some((a) => /Unbound/.test(a.textContent ?? ''))).toBe(true);
  });

  it('a 400 from fuse is surfaced and keeps the dialog open', async () => {
    const user = userEvent.setup();
    const { store } = renderStudio({ 'POST /api/v1/graph/patch/fuse': () => F.fuseError });
    await waitFor(() => expect(store.getState().docs().graph).not.toBeNull());
    const canvas = await openGraph(user);
    await waitFor(() => expect(within(canvas).getAllByTestId('graph-node').length).toBeGreaterThan(0));
    act(() => store.getState().select2(['dec_qkv_proj', 'dec_gqa_attn']));
    await user.click(within(canvas).getByRole('button', { name: /^Fuse/ }));
    await user.click(within(await screen.findByTestId('fuse-dialog')).getByRole('button', { name: 'Fuse' }));
    expect(await screen.findByTestId('toast')).toHaveTextContent('unknown node ids');
    expect(screen.getByTestId('fuse-dialog')).toBeInTheDocument();
  });

  it('API unreachable: bootstrap error state is shown', async () => {
    renderStudio({ 'GET /api/v1/meta': () => new Response('down', { status: 503 }) });
    expect(await screen.findByText(/Cannot reach the RoofSim API/)).toBeInTheDocument();
    expect(screen.getByTestId('toast')).toHaveTextContent('HTTP 503');
  });

  it('validate button reports per-document results', async () => {
    const user = userEvent.setup();
    await loaded();
    await user.click(screen.getByRole('button', { name: 'Validate' }));
    expect(await screen.findByTestId('validation-status')).toHaveTextContent('✓ 4 valid');
  });

  it('theme toggle switches data-theme', async () => {
    const user = userEvent.setup();
    await loaded();
    await user.click(screen.getByRole('button', { name: /dark theme/ }));
    expect(document.documentElement.dataset.theme).toBe('dark');
  });
});
