"""Registry of lightweight structural reference models (Milestone M2-04).

The coverage matrix is deliberately small and framework-agnostic: each fixture
exposes ``build_simgraph()`` (pure stdlib) and an optional ``build_torch_module()``
(tiny ``nn.Module``, ``None`` when PyTorch is unavailable).
"""

from __future__ import annotations

from types import ModuleType

from . import mini_dense_gqa, mini_mla_sparse, mini_sparse_moe, mini_vlm

# Canonical primitive coverage expected from the *collective* matrix.
EXPECTED_OP_TYPES = frozenset(
    {
        "gemm",
        "grouped_gemm",
        "attention",
        "sparse_indexer",
        "moe_router",
        "norm",
        "activation",
        "lm_head",
        "collective",
    }
)
EXPECTED_STAGES = frozenset({"vision", "encoder", "decoder", "head"})

FIXTURES: dict[str, ModuleType] = {
    "mini_dense_gqa": mini_dense_gqa,
    "mini_sparse_moe": mini_sparse_moe,
    "mini_mla_sparse": mini_mla_sparse,
    "mini_vlm": mini_vlm,
}


def all_fixtures() -> list[ModuleType]:
    """Return all four structural reference-model fixture modules."""
    return [FIXTURES[name] for name in FIXTURES]


def get_fixture(name: str) -> ModuleType:
    """Return a single fixture by registry name."""
    return FIXTURES[name]


def build_all_simgraphs() -> dict:
    """Build the canonical SimGraph for every fixture, keyed by name."""
    return {name: module.build_simgraph() for name, module in FIXTURES.items()}


def build_all_torch_modules() -> dict:
    """Build every optional tiny torch module (values may be ``None``)."""
    return {name: module.build_torch_module() for name, module in FIXTURES.items()}


def build_all_dummy_inputs() -> dict:
    """Build dummy tensors for every fixture (values may be ``None``)."""
    return {name: module.build_dummy_inputs() for name, module in FIXTURES.items()}


__all__ = [
    "EXPECTED_OP_TYPES",
    "EXPECTED_STAGES",
    "FIXTURES",
    "all_fixtures",
    "get_fixture",
    "build_all_simgraphs",
    "build_all_torch_modules",
    "build_all_dummy_inputs",
]
