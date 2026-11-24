"""Pluggable Canonical Op Registry for aten, vLLM, SGLang, and custom JSON rules."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from roofsim.ir.simgraph import OpType


@dataclass
class OpMappingRule:
    target_pattern: str
    canonical_op: OpType
    framework: str = "generic"
    attribute_extractor: Callable[[Any], dict[str, Any]] | None = None
    default_attributes: dict[str, Any] = field(default_factory=dict)


class CanonicalOpRegistry:
    """Maps framework-specific ops (aten/vllm/sglang/custom) to canonical SimGraph ops."""

    def __init__(self) -> None:
        self._rules: dict[str, OpMappingRule] = {}

    def register(self, rule: OpMappingRule) -> None:
        self._rules[rule.target_pattern] = rule

    def resolve(self, target_name: str) -> OpMappingRule | None:
        return self._rules.get(target_name)

    def list_rules(self) -> list[str]:
        return sorted(self._rules.keys())
