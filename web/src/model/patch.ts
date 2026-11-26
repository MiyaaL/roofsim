/**
 * Pure `graph_patch` edits. They mirror the documented `/graph/patch/fuse|unfuse`
 * bookkeeping so the Studio's patch document is a function of the previous one;
 * the fused graph itself always comes from the API (tests pin both to recorded
 * API responses).
 */
import type { FusionGroupSpec, GraphPatchDoc } from './types';

export const GRAPH_PATCH_SCHEMA_VERSION = '0.1';

export function emptyPatch(): GraphPatchDoc {
  return { schema_version: GRAPH_PATCH_SCHEMA_VERSION, fusion_groups: [], unfuse: [] };
}

export function normalisePatch(p: GraphPatchDoc | null | undefined): GraphPatchDoc {
  if (!p) return emptyPatch();
  return {
    ...p,
    schema_version: p.schema_version ?? GRAPH_PATCH_SCHEMA_VERSION,
    fusion_groups: [...(p.fusion_groups ?? [])],
    unfuse: [...(p.unfuse ?? [])],
  };
}

export function isPatchEmpty(p: GraphPatchDoc | null | undefined): boolean {
  return !p || ((p.fusion_groups ?? []).length === 0 && (p.unfuse ?? []).length === 0);
}

/** Append a fusion group (drops `undefined`/`null` fields, removes the id from `unfuse`). */
export function fuseGroup(p: GraphPatchDoc | null | undefined, group: FusionGroupSpec): GraphPatchDoc {
  const base = normalisePatch(p);
  if (base.fusion_groups.some((g) => g.group_id === group.group_id)) {
    throw new Error(`fusion group '${group.group_id}' already exists in graph_patch`);
  }
  const item = Object.fromEntries(Object.entries(group).filter(([, v]) => v !== undefined && v !== null)) as FusionGroupSpec;
  return {
    ...base,
    unfuse: base.unfuse.filter((u) => u !== group.group_id),
    fusion_groups: [...base.fusion_groups, item],
  };
}

/** Remove a patch group, or — for a preset supernode — append its id to `unfuse`. */
export function unfuseGroup(p: GraphPatchDoc | null | undefined, groupId: string): GraphPatchDoc {
  const base = normalisePatch(p);
  const kept = base.fusion_groups.filter((g) => g.group_id !== groupId);
  if (kept.length !== base.fusion_groups.length) return { ...base, fusion_groups: kept };
  if (base.unfuse.includes(groupId)) return p ?? base; // no-op keeps identity (no undo step)
  return { ...base, unfuse: [...base.unfuse, groupId] };
}

/** Undo an `unfuse` entry (re-enable a preset supernode). */
export function restorePresetGroup(p: GraphPatchDoc | null | undefined, groupId: string): GraphPatchDoc {
  const base = normalisePatch(p);
  return { ...base, unfuse: base.unfuse.filter((u) => u !== groupId) };
}
