/** Small pure helpers shared by the edit functions (no React, no I/O). */
import type { JsonObject } from './types';

export function isObject(v: unknown): v is JsonObject {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

/**
 * Returns `base` if unused, else `base-1`, `base-2`, ... (first free).
 * Deterministic: depends only on the set of taken ids.
 */
export function uniqueId(base: string, taken: Iterable<string>): string {
  const set = new Set(taken);
  if (!set.has(base)) return base;
  for (let i = 1; ; i += 1) {
    const id = `${base}-${i}`;
    if (!set.has(id)) return id;
  }
}

export type Path = readonly (string | number)[];

/** Read a nested value; `undefined` when any segment is missing. */
export function getIn(obj: unknown, path: Path): unknown {
  let cur: unknown = obj;
  for (const seg of path) {
    if (Array.isArray(cur) && typeof seg === 'number') cur = cur[seg];
    else if (isObject(cur) && typeof seg === 'string') cur = cur[seg];
    else return undefined;
  }
  return cur;
}

/**
 * Immutable nested set: copies only the objects along `path`, every sibling
 * (known or unknown) is shared by reference. Missing intermediate objects are
 * created. Throws on an empty path.
 */
export function setIn<T>(obj: T, path: Path, value: unknown): T {
  if (path.length === 0) throw new Error('setIn: empty path');
  const [head, ...rest] = path as [string | number, ...(string | number)[]];
  const child = getIn(obj, [head]);
  const next = rest.length === 0 ? value : setIn(child ?? (typeof rest[0] === 'number' ? [] : {}), rest, value);
  if (Array.isArray(obj) && typeof head === 'number') {
    const copy = obj.slice();
    copy[head] = next;
    return copy as T;
  }
  return { ...(isObject(obj) ? obj : {}), [head]: next } as T;
}

/** Immutable delete of the last path segment (no-op when absent). */
export function deleteIn<T>(obj: T, path: Path): T {
  if (path.length === 0) throw new Error('deleteIn: empty path');
  const parentPath = path.slice(0, -1);
  const key = path[path.length - 1] as string | number;
  const parent = parentPath.length ? getIn(obj, parentPath) : obj;
  if (Array.isArray(parent) && typeof key === 'number') {
    if (key < 0 || key >= parent.length) return obj;
    const copy = parent.filter((_, i) => i !== key);
    return parentPath.length ? setIn(obj, parentPath, copy) : (copy as T);
  }
  if (!isObject(parent) || !(String(key) in parent)) return obj;
  const { [String(key)]: _drop, ...restObj } = parent;
  void _drop;
  return parentPath.length ? setIn(obj, parentPath, restObj) : (restObj as T);
}

/** Leaf (scalar) entries of a nested object, depth-first in key order. */
export interface Leaf {
  path: (string | number)[];
  value: string | number | boolean | null;
}

export function leaves(obj: unknown, prefix: (string | number)[] = []): Leaf[] {
  if (Array.isArray(obj)) return obj.flatMap((v, i) => leaves(v, [...prefix, i]));
  if (isObject(obj)) return Object.keys(obj).flatMap((k) => leaves(obj[k], [...prefix, k]));
  if (obj === null || ['string', 'number', 'boolean'].includes(typeof obj)) {
    return [{ path: prefix, value: obj as Leaf['value'] }];
  }
  return [];
}

/**
 * Client-side type-only check for a numeric form field (real validation is
 * `/validate`). Returns the parsed number or `null` when not a finite number.
 */
export function parseNumber(text: string): number | null {
  const t = text.trim();
  if (t === '') return null;
  const n = Number(t);
  return Number.isFinite(n) ? n : null;
}

export function parseInteger(text: string): number | null {
  const n = parseNumber(text);
  return n !== null && Number.isInteger(n) ? n : null;
}
