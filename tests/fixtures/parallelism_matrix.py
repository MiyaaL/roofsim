"""Cross-parallelism coverage fixtures: TP, EP and P-D disaggregation (M2-04).

Contains three schema-valid ``deployment`` documents (TP=8 colocated, EP=8
colocated, and a 2P2D Prefill/Decode-disaggregated deployment) plus a dedicated
Prefill->Decode graph wrapper whose ``kv_transfer`` node models the KV-cache
hand-off between the two roles.

The matrix helpers collect the graph primitives that prove each strategy is
actually exercised -- ``all_reduce`` (TP), ``all_to_all`` (EP) and
``kv_transfer`` (P-D) -- and return errors when any strategy or primitive is
missing, so omission is caught by the tests.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from roofsim.frontends.spec_builder import SpecGraphBuilder
from roofsim.ir.simgraph import LayerGroup, OpType, SimGraph, SimNode, TensorMeta

#: Parallelism strategies the structural matrix must cover.
REQUIRED_PARALLELISM_STRATEGIES: tuple[str, ...] = ("TP", "EP", "P-D")

#: Canonical collective kinds that must appear somewhere in the graph matrix.
REQUIRED_COLLECTIVE_KINDS: frozenset[str] = frozenset({"all_reduce", "all_to_all"})


def _tensor(name: str, shape: list[int | str], dtype: str = "bf16") -> TensorMeta:
    return TensorMeta(name=name, shape=shape, dtype=dtype)


# --------------------------------------------------------------------------- #
# Deployment fixtures (validated against schemas/deployment.schema.json)      #
# --------------------------------------------------------------------------- #
def build_tp_deployment() -> dict[str, Any]:
    """Tensor-parallel (TP=8) colocated deployment."""
    return {
        "schema_version": "0.1",
        "deployment_id": "tp8-colocated-sglang",
        "runtime": "sglang",
        "mode": "colocated",
        "roles": {
            "worker": {
                "node_bindings": ["node-0:0-7"],
                "tp": 8,
                "dp": 1,
                "ep": 1,
                "pp": 1,
                "cp": 1,
                "max_running_requests": 256,
            }
        },
        "fusions": {
            "preset": "none",
            "enable_comm_sm_contention": True,
            "enable_launch_floor": False,
            "two_batch_overlap": False,
            "graph_patch_path": None,
            "custom_fusion_groups": [],
        },
        "kv_cache": {
            "dtype": "fp8_e4m3",
            "bytes_per_token_override": None,
            "p_radix_cache": True,
            "d_radix_cache": True,
        },
    }


def build_ep_deployment() -> dict[str, Any]:
    """Expert-parallel (EP=8) colocated deployment."""
    return {
        "schema_version": "0.1",
        "deployment_id": "ep8-colocated-sglang",
        "runtime": "sglang",
        "mode": "colocated",
        "roles": {
            "worker": {
                "node_bindings": ["node-0:0-7"],
                "tp": 1,
                "dp": 1,
                "ep": 8,
                "pp": 1,
                "cp": 1,
                "max_running_requests": 256,
            }
        },
        "fusions": {
            "preset": "sglang_megamoe",
            "enable_comm_sm_contention": False,
            "enable_launch_floor": False,
            "two_batch_overlap": False,
            "graph_patch_path": None,
            "custom_fusion_groups": [],
        },
        "kv_cache": {
            "dtype": "fp8_e4m3",
            "bytes_per_token_override": None,
            "p_radix_cache": True,
            "d_radix_cache": True,
        },
    }


def build_pd_deployment() -> dict[str, Any]:
    """Prefill/Decode-disaggregated deployment (P-D, KV transferred over NVLink)."""
    return {
        "schema_version": "0.1",
        "deployment_id": "pd-2p2d-sglang",
        "runtime": "sglang",
        "mode": "pd_disaggregated",
        "roles": {
            "prefill": {
                "node_bindings": ["node-0:0-1"],
                "tp": 2,
                "dp": 1,
                "ep": 2,
                "pp": 1,
                "cp": 1,
                "chunk_size": 8192,
            },
            "decode": {
                "node_bindings": ["node-0:2-3"],
                "tp": 2,
                "dp": 1,
                "ep": 2,
                "pp": 1,
                "cp": 1,
                "max_running_requests": 256,
            },
        },
        "fusions": {
            "preset": "none",
            "enable_comm_sm_contention": False,
            "enable_launch_floor": False,
            "two_batch_overlap": True,
            "graph_patch_path": None,
            "custom_fusion_groups": [],
        },
        "kv_cache": {
            "dtype": "fp8_e4m3",
            "bytes_per_token_override": None,
            "p_radix_cache": True,
            "d_radix_cache": False,
            "pd_transfer": {"fabric": "nvlink", "layerwise_async": True},
        },
    }


def build_deployments() -> dict[str, dict[str, Any]]:
    """Return the ``{strategy: deployment_dict}`` parallelism matrix."""
    return {
        "TP": build_tp_deployment(),
        "EP": build_ep_deployment(),
        "P-D": build_pd_deployment(),
    }


# --------------------------------------------------------------------------- #
# Dedicated Prefill -> Decode graph with an explicit KV_TRANSFER primitive     #
# --------------------------------------------------------------------------- #
def build_pd_simgraph() -> SimGraph:
    """Build a minimal P-D graph: prefill attention -> ``kv_transfer`` -> decode."""
    h = "H"
    graph = (
        SpecGraphBuilder("mini_pd_disaggregated", model_name="Mini P-D Disaggregated Wrapper")
        .add_layer_group(
            LayerGroup(
                group_id="prefill_layer",
                repeat=1,
                stage="decoder",
                display_name="Prefill Worker",
                active_in_phases=["prefill"],
            )
        )
        .add_layer_group(
            LayerGroup(
                group_id="decode_layer",
                repeat=1,
                stage="decoder",
                display_name="Decode Worker",
                active_in_phases=["decode"],
            )
        )
        .add_node(
            SimNode(
                node_id="p_attn",
                op_type=OpType.ATTENTION,
                layer_group_id="prefill_layer",
                name="prefill_attention",
                inputs=[
                    _tensor("p_qkv", ["M", "QKV_DIM"]),
                    _tensor("p_kv_cache", ["B", "S_prefill", "KV_DIM"]),
                ],
                outputs=[_tensor("p_attn_out", ["M", h])],
                attributes={
                    "attention_kind": "gqa",
                    "phase": "prefill",
                    "num_q_heads": 16,
                    "num_kv_heads": 4,
                    "head_dim": 128,
                },
            )
        )
        .add_node(
            SimNode(
                node_id="pd_kv_transfer",
                op_type=OpType.KV_TRANSFER,
                name="prefill_to_decode_kv_transfer",
                inputs=[_tensor("p_kv_cache", ["B", "S_prefill", "KV_DIM"])],
                outputs=[_tensor("remote_kv_cache", ["B", "S_prefill", "KV_DIM"])],
                attributes={
                    "transfer": "prefill_to_decode",
                    "fabric": "nvlink",
                    "kv_dtype": "fp8_e4m3",
                },
            )
        )
        .add_node(
            SimNode(
                node_id="d_attn",
                op_type=OpType.ATTENTION,
                layer_group_id="decode_layer",
                name="decode_attention",
                inputs=[
                    _tensor("d_qkv", ["M", "QKV_DIM"]),
                    _tensor("remote_kv_cache", ["B", "S_prefill", "KV_DIM"]),
                ],
                outputs=[_tensor("d_attn_out", ["M", h])],
                attributes={
                    "attention_kind": "gqa",
                    "phase": "decode",
                    "num_q_heads": 16,
                    "num_kv_heads": 4,
                    "head_dim": 128,
                },
            )
        )
        .connect("p_attn", "pd_kv_transfer", tensor_name="p_kv_cache")
        .connect("pd_kv_transfer", "d_attn", tensor_name="remote_kv_cache")
        .build()
    )
    graph.symbolic_dims = {
        "M": "M",
        "B": "B",
        "S_prefill": "S_prefill",
        "H": 2048,
        "QKV_DIM": 3072,  # (num_q_heads (16) + 2 * num_kv_heads (4)) * head_dim (128)
        "KV_DIM": 1024,  # 2 (K, V) * num_kv_heads (4) * head_dim (128) -- #75, as #41
    }
    return graph


# --------------------------------------------------------------------------- #
# Coverage collection / validation helpers                                   #
# --------------------------------------------------------------------------- #
def collect_collective_kinds(graphs: Mapping[str, SimGraph]) -> set[str]:
    """Return every ``collective_kind`` declared by collective nodes in ``graphs``."""
    kinds: set[str] = set()
    for graph in graphs.values():
        for node in graph.nodes:
            if node.op_type is OpType.COLLECTIVE:
                kind = node.attributes.get("collective_kind")
                if kind:
                    kinds.add(str(kind))
    return kinds


def has_kv_transfer(graphs: Mapping[str, SimGraph]) -> bool:
    """Return True if any graph contains a ``KV_TRANSFER`` node."""
    return any(
        node.op_type is OpType.KV_TRANSFER for graph in graphs.values() for node in graph.nodes
    )


def validate_parallelism_matrix(
    graphs: Mapping[str, SimGraph],
    deployments: Mapping[str, Mapping[str, Any]],
) -> list[str]:
    """Return coverage errors for the parallelism matrix (empty == complete).

    Checks that every required strategy has a deployment with meaningful
    parallelism, and that the graphs exercise ``all_reduce``, ``all_to_all``
    and ``kv_transfer`` primitives.
    """
    errors: list[str] = []

    missing_strategies = sorted(set(REQUIRED_PARALLELISM_STRATEGIES) - set(deployments))
    if missing_strategies:
        errors.append(
            "missing parallelism deployment strategies: " + ", ".join(missing_strategies)
        )

    collective_kinds = collect_collective_kinds(graphs)
    missing_kinds = sorted(REQUIRED_COLLECTIVE_KINDS - collective_kinds)
    if missing_kinds:
        errors.append("graphs missing collective kinds: " + ", ".join(missing_kinds))

    if not has_kv_transfer(graphs):
        errors.append("graphs missing a kv_transfer (P-D) node")

    tp_dep = deployments.get("TP")
    if tp_dep is not None:
        if not any(role.get("tp", 1) > 1 for role in tp_dep.get("roles", {}).values()):
            errors.append("TP deployment declares no role with tp > 1")

    ep_dep = deployments.get("EP")
    if ep_dep is not None:
        if not any(role.get("ep", 1) > 1 for role in ep_dep.get("roles", {}).values()):
            errors.append("EP deployment declares no role with ep > 1")

    pd_dep = deployments.get("P-D")
    if pd_dep is not None:
        if pd_dep.get("mode") != "pd_disaggregated":
            errors.append("P-D deployment must use mode 'pd_disaggregated'")
        if "pd_transfer" not in pd_dep.get("kv_cache", {}):
            errors.append("P-D deployment kv_cache must declare 'pd_transfer'")
        role_names = set(pd_dep.get("roles", {}))
        if not {"prefill", "decode"} <= role_names:
            errors.append("P-D deployment must declare both 'prefill' and 'decode' roles")

    return errors


__all__ = [
    "REQUIRED_COLLECTIVE_KINDS",
    "REQUIRED_PARALLELISM_STRATEGIES",
    "build_deployments",
    "build_ep_deployment",
    "build_pd_deployment",
    "build_pd_simgraph",
    "build_tp_deployment",
    "collect_collective_kinds",
    "has_kv_transfer",
    "validate_parallelism_matrix",
]
