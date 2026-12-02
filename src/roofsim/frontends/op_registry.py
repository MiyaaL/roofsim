"""Pluggable Canonical Op Registry fed by JSON rule packs.

The registry maps framework-specific operator names (``aten::linear``,
``vllm::unified_attention``, ``deep_gemm::m_grouped_gemm_fp8`` ...) onto the
canonical :class:`~roofsim.ir.simgraph.OpType` vocabulary.  It is pure standard
library Python: importing this module never imports PyTorch.

Rule packs
----------
All mapping knowledge is data.  The bundled packs live in ``configs/op_rules/``
(a wheel installs them under ``<prefix>/share/roofsim/configs/op_rules``): one
file per framework / kernel library plus a neutral ``aten`` pack.  A pack is a
JSON document ``{"pack": <name == file stem>, "framework": ..., "load_order":
<int>, "description": ..., "rules": [...]}``; :func:`default_registry` loads
every bundled pack in ``(load_order, name)`` order, or the packs named in
``packs=`` (bundled names or paths to any pack / rule file).  Adding a
framework, kernel library or model family is adding a pack -- no Python change.

A rule entry has ``pattern`` (or ``patterns``: a list expanded into one rule per
pattern, in order), ``match``, ``canonical_op``, ``framework`` (default: the
document's), ``default_attributes``, ``skip``, ``prologue_op`` and
``attribute_extractor``: the **name** of a generic extractor from
:mod:`roofsim.frontends.attribute_extractors`.

Matching semantics
------------------
Each :class:`OpMappingRule` matches by ``exact`` name, shell-style ``glob``
(:func:`fnmatch.fnmatchcase`, e.g. ``aten::*_``) or Python ``regex``
(:func:`re.fullmatch`).  When several rules match, precedence is
deterministic:

1. any ``exact`` rule;
2. the most specific ``glob`` (most literal, non-wildcard characters, then the
   longest pattern);
3. any ``regex`` rule;
4. remaining ties are broken by registration order: the **most recently**
   registered rule wins, so user rule files loaded after the built-in tables
   override them.

Registering a rule with the same ``(match, pattern)`` as an existing rule
replaces it (and moves it to the most recent registration slot).

A lookup may pass several candidate names for one operator (most specific
first, e.g. ``["aten::add.Tensor", "aten::add"]``); precedence tiers are
evaluated across all candidates before falling back to the next tier.
"""

from __future__ import annotations

import fnmatch
import json
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from roofsim.bundled import bundled_config_dir
from roofsim.frontends.attribute_extractors import attribute_extractor_name, get_attribute_extractor
from roofsim.ir.simgraph import OpType

MATCH_KINDS = ("exact", "glob", "regex")
_RULE_KEYS = {
    "pattern", "match", "canonical_op", "framework", "default_attributes", "skip", "prologue_op",
    "attribute_extractor",
}
#: Directory name of the bundled rule packs (``configs/op_rules``).
OP_RULES_DIRNAME = "op_rules"
_PACK_KEYS = {"pack", "framework", "load_order", "description", "rules"}
_GLOB_WILDCARDS = frozenset("*?[]")


def _coerce_op_type(value: Any) -> OpType:
    if isinstance(value, OpType):
        return value
    try:
        return OpType(str(value))
    except ValueError:
        valid = ", ".join(op.value for op in OpType)
        raise ValueError(f"Invalid canonical_op {value!r}; expected one of: {valid}") from None


@dataclass
class OpMappingRule:
    """One mapping from a framework op name pattern to a canonical ``OpType``.

    ``skip=True`` marks shape-only / view / bookkeeping ops (reshape, permute,
    getitem, ...): frontends drop the op and pass its input tensors straight
    through to its consumers.  ``attribute_extractor`` receives a frontend
    specific context object (for FX capture an ``FxOpContext``) and returns
    extra ``SimNode.attributes``; ``default_attributes`` are applied first.
    ``attribute_extractor`` may be given as the registered name of a generic
    extractor (see :mod:`roofsim.frontends.attribute_extractors`); the name is
    kept in ``extractor_name`` and serialised by :meth:`to_dict`.

    Patterns starting with ``module::`` name a module class
    (``module::<python.module>.<Class>``); FX capture collapses every call of
    a matching module into one node (see :mod:`roofsim.frontends.module_scopes`).
    ``prologue_op`` (module rules only) splits such a call at its join point,
    e.g. a fused ``residual add + RMSNorm`` layer becomes an ``elementwise``
    prologue followed by the ``norm``.
    """

    target_pattern: str
    canonical_op: OpType = OpType.CUSTOM
    framework: str = "generic"
    attribute_extractor: Callable[[Any], dict[str, Any]] | str | None = None
    default_attributes: dict[str, Any] = field(default_factory=dict)
    match: str = "exact"
    skip: bool = False
    prologue_op: OpType | None = None
    extractor_name: str | None = field(default=None, init=False, compare=False)
    _compiled: re.Pattern[str] | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.target_pattern, str) or not self.target_pattern:
            raise ValueError(f"Rule pattern must be a non-empty string, got {self.target_pattern!r}")
        if self.match not in MATCH_KINDS:
            raise ValueError(f"Rule match kind must be one of {MATCH_KINDS}, got {self.match!r}")
        self.canonical_op = _coerce_op_type(self.canonical_op)
        if isinstance(self.attribute_extractor, str):
            self.extractor_name = self.attribute_extractor
            self.attribute_extractor = get_attribute_extractor(self.attribute_extractor)
        elif self.attribute_extractor is not None:
            if not callable(self.attribute_extractor):
                raise ValueError(f"attribute_extractor must be callable or a registered name, "
                                 f"got {self.attribute_extractor!r}")
            self.extractor_name = attribute_extractor_name(self.attribute_extractor)
        if not isinstance(self.default_attributes, dict):
            raise ValueError("default_attributes must be a dict")
        if not isinstance(self.skip, bool):
            raise ValueError(f"skip must be a bool, got {self.skip!r}")
        if self.prologue_op is not None:
            self.prologue_op = _coerce_op_type(self.prologue_op)
        if self.match == "regex":
            try:
                self._compiled = re.compile(self.target_pattern)
            except re.error as exc:
                raise ValueError(f"Invalid regex pattern {self.target_pattern!r}: {exc}") from None

    @property
    def is_module_rule(self) -> bool:
        """True for rules naming a module class (``module::...``)."""
        return self.target_pattern.startswith("module::")

    @property
    def key(self) -> tuple[str, str]:
        return (self.match, self.target_pattern)

    def matches(self, name: str) -> bool:
        if self.match == "exact":
            return name == self.target_pattern
        if self.match == "glob":
            return fnmatch.fnmatchcase(name, self.target_pattern)
        assert self._compiled is not None
        return self._compiled.fullmatch(name) is not None

    def glob_specificity(self) -> tuple[int, int]:
        literal = sum(1 for ch in self.target_pattern if ch not in _GLOB_WILDCARDS)
        return (literal, len(self.target_pattern))

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "pattern": self.target_pattern,
            "match": self.match,
            "canonical_op": self.canonical_op.value,
            "framework": self.framework,
        }
        if self.extractor_name is not None:
            out["attribute_extractor"] = self.extractor_name
        if self.default_attributes:
            out["default_attributes"] = dict(self.default_attributes)
        if self.skip:
            out["skip"] = True
        if self.prologue_op is not None:
            out["prologue_op"] = self.prologue_op.value
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, default_framework: str = "custom") -> OpMappingRule:
        if not isinstance(data, Mapping):
            raise ValueError(f"Rule entry must be an object, got {type(data).__name__}")
        unknown = set(data) - _RULE_KEYS
        if unknown:
            raise ValueError(f"Unknown rule keys {sorted(unknown)}; allowed: {sorted(_RULE_KEYS)}")
        if "pattern" not in data:
            raise ValueError("Rule entry is missing required key 'pattern'")
        skip = data.get("skip", False)
        attrs = data.get("default_attributes") or {}
        if not isinstance(attrs, Mapping):
            raise ValueError(f"Rule {data['pattern']!r}: default_attributes must be an object")
        if "canonical_op" not in data and not skip:
            raise ValueError(f"Rule {data['pattern']!r} is missing 'canonical_op' (required unless skip=true)")
        extractor = data.get("attribute_extractor")
        if extractor is not None and not isinstance(extractor, str):
            raise ValueError(f"Rule {data['pattern']!r}: attribute_extractor must be an extractor name")
        return cls(
            target_pattern=data["pattern"],
            canonical_op=_coerce_op_type(data.get("canonical_op", OpType.CUSTOM.value)),
            framework=str(data.get("framework", default_framework)),
            default_attributes=dict(attrs),
            match=str(data.get("match", "exact")),
            skip=skip,
            prologue_op=data.get("prologue_op"),
            attribute_extractor=extractor,
        )


def _expand_entries(entries: Sequence[Any]) -> list[Any]:
    """Expand ``{"patterns": [...], ...}`` entries into one entry per pattern (order kept)."""
    out: list[Any] = []
    for entry in entries:
        if isinstance(entry, Mapping) and "patterns" in entry:
            patterns = entry["patterns"]
            if "pattern" in entry:
                raise ValueError("Rule entry has both 'pattern' and 'patterns'")
            if not isinstance(patterns, list) or not patterns:
                raise ValueError(f"Rule entry 'patterns' must be a non-empty list, got {patterns!r}")
            rest = {k: v for k, v in entry.items() if k != "patterns"}
            out.extend({"pattern": pattern, **rest} for pattern in patterns)
        else:
            out.append(entry)
    return out


def bundled_op_rules_dir(
    *, source_root: str | Path | None = None, prefixes: Iterable[str | Path] | None = None
) -> Path | None:
    """Bundled rule-pack directory: source checkout first, then an installed wheel."""
    return bundled_config_dir(OP_RULES_DIRNAME, source_root=source_root, prefixes=prefixes)


def _read_pack(path: Path) -> dict[str, Any] | None:
    """The pack document at ``path``, or ``None`` for a plain rule file (no ``"pack"`` key)."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc, Mapping) or "pack" not in doc:
        return None
    unknown = set(doc) - _PACK_KEYS
    if unknown:
        raise ValueError(f"{path}: unknown rule-pack keys {sorted(unknown)}; allowed: {sorted(_PACK_KEYS)}")
    if doc["pack"] != path.stem:
        raise ValueError(f"{path}: pack name {doc['pack']!r} must equal the file stem {path.stem!r}")
    order = doc.get("load_order", 0)
    if not isinstance(order, int) or isinstance(order, bool):
        raise ValueError(f"{path}: load_order must be an integer, got {order!r}")
    return dict(doc)


def bundled_rule_packs(directory: str | Path | None = None) -> dict[str, Path]:
    """Rule packs in ``directory`` (default: the bundled one), name -> path, in load order.

    A pack is a ``*.json`` file with a top-level ``"pack"`` key; other JSON files
    (plain rule files such as examples) are ignored.  Order is ``(load_order, name)``.
    """
    root = Path(directory) if directory is not None else bundled_op_rules_dir()
    if root is None:
        return {}
    found: list[tuple[int, str, Path]] = []
    for path in sorted(root.glob("*.json")):
        doc = _read_pack(path)
        if doc is not None:
            found.append((doc.get("load_order", 0), path.stem, path))
    return {name: path for _, name, path in sorted(found)}


def _pack_path(pack: str | Path, available: Mapping[str, Path] | None, directory: str | Path | None) -> Path:
    """File of ``pack``: an existing ``*.json`` path, else a pack name in ``available``."""
    path = Path(pack)
    if path.suffix == ".json" and path.is_file():
        return path
    if available is None:
        available = bundled_rule_packs(directory)
    try:
        return available[str(pack)]
    except KeyError:
        raise ValueError(f"Unknown rule pack {str(pack)!r}; available: {sorted(available)}") from None


class CanonicalOpRegistry:
    """Maps framework-specific ops to canonical SimGraph ops, from JSON rule packs."""

    def __init__(self, rules: Iterable[OpMappingRule] | None = None) -> None:
        self._rules: dict[tuple[str, str], OpMappingRule] = {}
        self._seq: dict[tuple[str, str], int] = {}
        self._counter = 0
        self._cache: dict[tuple[str, ...], OpMappingRule | None] = {}
        for rule in rules or ():
            self.register(rule)

    # ------------------------------------------------------------------ build
    def register(self, rule: OpMappingRule) -> None:
        if not isinstance(rule, OpMappingRule):
            raise TypeError(f"Expected OpMappingRule, got {type(rule).__name__}")
        key = rule.key
        self._rules.pop(key, None)  # re-insert so iteration order == registration order
        self._rules[key] = rule
        self._counter += 1
        self._seq[key] = self._counter
        self._cache.clear()

    def register_many(self, rules: Iterable[OpMappingRule]) -> None:
        for rule in rules:
            self.register(rule)

    def load_pack(self, pack: str | Path, *, directory: str | Path | None = None) -> CanonicalOpRegistry:
        """Register one rule pack: a pack name from ``directory`` (default: bundled) or a file path."""
        self.load_rules(_pack_path(pack, None, directory))
        return self

    def load_builtin(self, name: str) -> CanonicalOpRegistry:
        """Register one bundled rule pack by name (alias of :meth:`load_pack`)."""
        return self.load_pack(name)

    def load_rules(self, source: str | Path | Mapping[str, Any] | Sequence[Any]) -> int:
        """Load rules from a JSON file path, a parsed dict or a list of entries.

        Accepted documents: ``[{...}, ...]``, ``{"framework": "...", "rules": [...]}``
        or a rule pack (see the module docstring); ``patterns`` entries are expanded.
        Every entry is validated before any rule is registered, so an invalid
        file leaves the registry untouched.  Returns the number of rules loaded.
        """
        doc: Any = source
        if isinstance(source, (str, Path)):
            doc = json.loads(Path(source).read_text(encoding="utf-8"))
        default_framework = "custom"
        if isinstance(doc, Mapping):
            default_framework = str(doc.get("framework", default_framework))
            entries = doc.get("rules")
            if not isinstance(entries, list):
                raise ValueError("Rule document must contain a 'rules' list")
        elif isinstance(doc, list):
            entries = doc
        else:
            raise ValueError(f"Unsupported rule document type: {type(doc).__name__}")
        parsed = [
            OpMappingRule.from_dict(e, default_framework=default_framework) for e in _expand_entries(entries)
        ]
        self.register_many(parsed)
        return len(parsed)

    @classmethod
    def from_rules(cls, source: str | Path | Mapping[str, Any] | Sequence[Any]) -> CanonicalOpRegistry:
        registry = cls()
        registry.load_rules(source)
        return registry

    def copy(self) -> CanonicalOpRegistry:
        return CanonicalOpRegistry(self.rules)

    # ---------------------------------------------------------------- resolve
    def resolve(self, target_name: str | Sequence[str]) -> OpMappingRule | None:
        """Return the winning rule for ``target_name`` (or candidate names), else ``None``."""
        names = (target_name,) if isinstance(target_name, str) else tuple(target_name)
        if names in self._cache:
            return self._cache[names]
        result = self._resolve_uncached(names)
        self._cache[names] = result
        return result

    def _resolve_uncached(self, names: tuple[str, ...]) -> OpMappingRule | None:
        for name in names:
            rule = self._rules.get(("exact", name))
            if rule is not None:
                return rule
        best: OpMappingRule | None = None
        best_key: tuple[Any, ...] | None = None
        for rule in self._rules.values():
            if rule.match != "glob":
                continue
            for rank, name in enumerate(names):
                if rule.matches(name):
                    key = (*rule.glob_specificity(), -rank, self._seq[rule.key])
                    if best_key is None or key > best_key:
                        best, best_key = rule, key
                    break
        if best is not None:
            return best
        for name in names:
            for rule in reversed(list(self._rules.values())):
                if rule.match == "regex" and rule.matches(name):
                    return rule
        return None

    # ----------------------------------------------------------- introspection
    @property
    def rules(self) -> list[OpMappingRule]:
        """All rules in registration order."""
        return list(self._rules.values())

    def list_rules(self) -> list[str]:
        return sorted({rule.target_pattern for rule in self._rules.values()})

    def __len__(self) -> int:
        return len(self._rules)

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and self.resolve(name) is not None


def default_registry(
    packs: Iterable[str | Path] | None = None, *, rules_dir: str | Path | None = None
) -> CanonicalOpRegistry:
    """Return a registry populated from rule packs.

    ``packs`` are pack names in ``rules_dir`` (default: the bundled
    ``configs/op_rules``) or paths to pack / rule files, loaded in the given
    order (later packs win ties).  Default: every pack in ``rules_dir``.
    """
    available = bundled_rule_packs(rules_dir)
    if packs is None:
        if not available:
            where = rules_dir if rules_dir is not None else f"configs/{OP_RULES_DIRNAME}"
            raise RuntimeError(f"No op-rule packs found in {where}; is RoofSim's data installed?")
        packs = list(available)
    registry = CanonicalOpRegistry()
    for pack in packs:
        registry.load_rules(_pack_path(pack, available, rules_dir))
    return registry
