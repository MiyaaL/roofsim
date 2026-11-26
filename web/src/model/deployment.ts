/** Pure edit functions for the `deployment` document (role panel, fusion preset). */
import type { DeploymentDoc, ParallelAxis, RoleConfig } from './types';
import { setIn, uniqueId } from './util';

export function roleNames(dep: DeploymentDoc | null): string[] {
  return dep ? Object.keys(dep.roles ?? {}) : [];
}

export function setRoleAxis(dep: DeploymentDoc, role: string, axis: ParallelAxis, value: number): DeploymentDoc {
  if (!dep.roles[role]) return dep;
  return setIn(dep, ['roles', role, axis], value);
}

export function setRoleBindings(dep: DeploymentDoc, role: string, bindings: string[]): DeploymentDoc {
  if (!dep.roles[role]) return dep;
  return setIn(dep, ['roles', role, 'node_bindings'], bindings.map((b) => b.trim()).filter(Boolean));
}

/** Parse a comma/newline separated binding text. Commas inside a GPU list (`node-0:0,2`) are kept. */
export function parseBindings(text: string): string[] {
  // GPU selectors are digits / ranges / '*', so a comma followed by a letter starts a new binding.
  return text
    .split(/[\n;\s]+/)
    .flatMap((tok) => tok.split(/,(?=[A-Za-z_])/))
    .map((s) => s.trim().replace(/^,+|,+$/g, ''))
    .filter(Boolean);
}

export function addRole(dep: DeploymentDoc, name?: string): { dep: DeploymentDoc; name: string } {
  const role = uniqueId(name?.trim() || 'role', Object.keys(dep.roles ?? {}));
  const cfg: RoleConfig = { node_bindings: [], tp: 1, dp: 1, ep: 1, pp: 1, cp: 1 };
  return { dep: { ...dep, roles: { ...dep.roles, [role]: cfg } }, name: role };
}

export function removeRole(dep: DeploymentDoc, role: string): DeploymentDoc {
  if (!dep.roles[role]) return dep;
  const roles = { ...dep.roles };
  delete roles[role];
  return { ...dep, roles };
}

export function setFusionPreset(dep: DeploymentDoc, preset: string): DeploymentDoc {
  return setIn(dep, ['fusions', 'preset'], preset);
}

/** `role -> node_bindings` for `/hardware/routes` (roles without bindings are skipped). */
export function roleBindingsMap(dep: DeploymentDoc | null): Record<string, string[]> {
  const out: Record<string, string[]> = {};
  for (const [role, cfg] of Object.entries(dep?.roles ?? {})) {
    if (cfg.node_bindings && cfg.node_bindings.length) out[role] = [...cfg.node_bindings];
  }
  return out;
}

/** Node id part of a binding string (`node-0:0-3` -> `node-0`). */
export function bindingNode(binding: string): string {
  return binding.split(':', 1)[0]!.trim();
}

/** Roles whose `node_bindings` reference `nodeId`. */
export function rolesOnNode(dep: DeploymentDoc | null, nodeId: string): string[] {
  return Object.entries(dep?.roles ?? {})
    .filter(([, cfg]) => (cfg.node_bindings ?? []).some((b) => bindingNode(b) === nodeId))
    .map(([role]) => role);
}
