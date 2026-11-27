"""Pluggable Canonical Op Registry for aten, vLLM, SGLang, and custom JSON rules.

The registry maps framework-specific operator names (``aten::linear``,
``vllm::unified_attention``, ``deep_gemm::m_grouped_gemm_fp8`` ...) onto the
canonical :class:`~roofsim.ir.simgraph.OpType` vocabulary.  It is pure standard
library Python: importing this module never imports PyTorch.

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

from roofsim.ir.simgraph import OpType

MATCH_KINDS = ("exact", "glob", "regex")
_RULE_KEYS = {
    "pattern", "match", "canonical_op", "framework", "default_attributes", "skip", "prologue_op",
}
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
    attribute_extractor: Callable[[Any], dict[str, Any]] | None = None
    default_attributes: dict[str, Any] = field(default_factory=dict)
    match: str = "exact"
    skip: bool = False
    prologue_op: OpType | None = None
    _compiled: re.Pattern[str] | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.target_pattern, str) or not self.target_pattern:
            raise ValueError(f"Rule pattern must be a non-empty string, got {self.target_pattern!r}")
        if self.match not in MATCH_KINDS:
            raise ValueError(f"Rule match kind must be one of {MATCH_KINDS}, got {self.match!r}")
        self.canonical_op = _coerce_op_type(self.canonical_op)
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
        return cls(
            target_pattern=data["pattern"],
            canonical_op=_coerce_op_type(data.get("canonical_op", OpType.CUSTOM.value)),
            framework=str(data.get("framework", default_framework)),
            default_attributes=dict(attrs),
            match=str(data.get("match", "exact")),
            skip=skip,
            prologue_op=data.get("prologue_op"),
        )


class CanonicalOpRegistry:
    """Maps framework-specific ops (aten/vllm/sglang/custom) to canonical SimGraph ops."""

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

    def load_builtin(self, name: str) -> CanonicalOpRegistry:
        """Register one built-in rule set (``"aten"``, ``"vllm"``, ``"sglang"`` or ``"roofsim"``)."""
        from roofsim.frontends._builtin_rules import builtin_rule_set

        self.register_many(builtin_rule_set(name))
        return self

    def load_rules(self, source: str | Path | Mapping[str, Any] | Sequence[Any]) -> int:
        """Load rules from a JSON file path, a parsed dict or a list of entries.

        Accepted documents: ``[{...}, ...]`` or ``{"framework": "...", "rules": [...]}``.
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
        parsed = [OpMappingRule.from_dict(e, default_framework=default_framework) for e in entries]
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


def default_registry(frameworks: Iterable[str] | None = None) -> CanonicalOpRegistry:
    """Return a registry populated with built-in rule sets (default: all of them)."""
    from roofsim.frontends._builtin_rules import BUILTIN_RULE_SETS

    registry = CanonicalOpRegistry()
    for name in frameworks if frameworks is not None else BUILTIN_RULE_SETS:
        registry.load_builtin(name)
    return registry
