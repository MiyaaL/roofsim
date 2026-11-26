import { describe, expect, it } from 'vitest';
import { clusterFlow } from '../ClusterCanvas';
import { graphFlow } from '../graphFlow';
import { F } from '../../test/fixtures';
import { GROUP_HEADER } from '../../model/graph';

describe('edge typing (issue #31)', () => {
  it('Canvas 1 draws src === dst links as labelled self-loops, others as default edges', () => {
    const hw = F.sampleHardware.body;
    const { edges } = clusterFlow(hw, null, null);
    for (const l of hw.cluster_links ?? []) {
      const e = edges.find((x) => x.id === l.id)!;
      expect(e.type).toBe(l.src === l.dst ? 'selfLoop' : undefined);
      expect(e.label).toContain(l.fabric_type);
    }
    expect(edges.some((e) => e.type === 'selfLoop')).toBe(true);
  });

  it('Canvas 2 edges avoid every group header', () => {
    const g = F.sampleGraph.body;
    const { nodes, edges } = graphFlow(g, g, { selected: [], bounds: new Map(), expanded: new Set() });
    const groups = nodes.filter((n) => n.id.startsWith('group:'));
    expect(groups.length).toBeGreaterThan(0);
    for (const e of edges) {
      expect(e.type).toBe('placed');
      expect(e.data!.obstacles).toHaveLength(groups.length);
      for (const o of e.data!.obstacles) expect(o.height).toBe(GROUP_HEADER);
    }
  });
});
