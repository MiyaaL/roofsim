"""Canonical SimGraph IR (.simgraph.json) data structures and validation.

Core IR is strictly standard-library Python with zero hard dependency on PyTorch.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any


class OpType(str, Enum):
    GEMM = "gemm"
    GROUPED_GEMM = "grouped_gemm"
    ATTENTION = "attention"
    SPARSE_INDEXER = "sparse_indexer"
    MOE_ROUTER = "moe_router"
    MOE_FUSED = "moe_fused"
    NORM = "norm"
    ACTIVATION = "activation"
    ELEMENTWISE = "elementwise"
    EMBEDDING = "embedding"
    LM_HEAD = "lm_head"
    COLLECTIVE = "collective"
    KV_TRANSFER = "kv_transfer"
    MEMORY_PREFETCH = "memory_prefetch"
    FUSED_SUPERNODE = "fused_supernode"
    CUSTOM = "custom"


DTYPE_DEFAULT_BYTES: dict[str, float] = {
    "fp4": 0.5,
    "mxfp4": 0.53125,
    "fp4_e2m1_g16": 0.5625,
    "fp8": 1.0,
    "fp8_e4m3": 1.0,
    "int8": 1.0,
    "bf16": 2.0,
    "fp16": 2.0,
    "fp32": 4.0,
    "int32": 4.0,
    "int64": 8.0,
}


@dataclass
class TensorMeta:
    name: str
    shape: list[int | str]
    dtype: str
    quant_recipe: str | None = None
    bytes_per_elem: float | None = None

    def effective_bytes_per_elem(self) -> float:
        if self.bytes_per_elem is not None:
            return self.bytes_per_elem
        if self.quant_recipe and self.quant_recipe in DTYPE_DEFAULT_BYTES:
            return DTYPE_DEFAULT_BYTES[self.quant_recipe]
        return DTYPE_DEFAULT_BYTES.get(self.dtype, 2.0)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "shape": list(self.shape),
            "dtype": self.dtype,
        }
        if self.quant_recipe is not None:
            out["quant_recipe"] = self.quant_recipe
        if self.bytes_per_elem is not None:
            out["bytes_per_elem"] = self.bytes_per_elem
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TensorMeta:
        return cls(
            name=str(data["name"]),
            shape=list(data["shape"]),
            dtype=str(data["dtype"]),
            quant_recipe=data.get("quant_recipe"),
            bytes_per_elem=data.get("bytes_per_elem"),
        )


@dataclass
class LayerGroup:
    group_id: str
    repeat: int
    stage: str = "decoder"
    display_name: str | None = None
    active_in_phases: list[str] = field(default_factory=lambda: ["prefill", "decode"])
    ui_layout: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "group_id": self.group_id,
            "repeat": self.repeat,
            "stage": self.stage,
            "active_in_phases": list(self.active_in_phases),
        }
        if self.display_name is not None:
            out["display_name"] = self.display_name
        if self.ui_layout is not None:
            out["ui_layout"] = dict(self.ui_layout)
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LayerGroup:
        return cls(
            group_id=str(data["group_id"]),
            repeat=int(data["repeat"]),
            stage=str(data.get("stage", "decoder")),
            display_name=data.get("display_name"),
            active_in_phases=list(data.get("active_in_phases", ["prefill", "decode"])),
            ui_layout=data.get("ui_layout"),
        )


@dataclass
class SimNode:
    node_id: str
    op_type: OpType
    inputs: list[TensorMeta] = field(default_factory=list)
    weights: list[TensorMeta] = field(default_factory=list)
    outputs: list[TensorMeta] = field(default_factory=list)
    name: str | None = None
    layer_group_id: str | None = None
    compute_dtype: str = "bf16"
    attributes: dict[str, Any] = field(default_factory=dict)
    execution: dict[str, Any] = field(default_factory=dict)
    ui_layout: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "node_id": self.node_id,
            "op_type": self.op_type.value if isinstance(self.op_type, OpType) else str(self.op_type),
            "inputs": [t.to_dict() for t in self.inputs],
            "weights": [t.to_dict() for t in self.weights],
            "outputs": [t.to_dict() for t in self.outputs],
            "compute_dtype": self.compute_dtype,
            "attributes": dict(self.attributes),
            "execution": dict(self.execution),
        }
        if self.name is not None:
            out["name"] = self.name
        if self.layer_group_id is not None:
            out["layer_group_id"] = self.layer_group_id
        if self.ui_layout is not None:
            out["ui_layout"] = dict(self.ui_layout)
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SimNode:
        return cls(
            node_id=str(data["node_id"]),
            op_type=OpType(data["op_type"]),
            inputs=[TensorMeta.from_dict(x) for x in data.get("inputs", [])],
            weights=[TensorMeta.from_dict(x) for x in data.get("weights", [])],
            outputs=[TensorMeta.from_dict(x) for x in data.get("outputs", [])],
            name=data.get("name"),
            layer_group_id=data.get("layer_group_id"),
            compute_dtype=str(data.get("compute_dtype", "bf16")),
            attributes=dict(data.get("attributes", {})),
            execution=dict(data.get("execution", {})),
            ui_layout=data.get("ui_layout"),
        )


@dataclass
class SimEdge:
    src: str
    dst: str
    edge_kind: str = "tensor"
    tensor_name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "src": self.src,
            "dst": self.dst,
            "edge_kind": self.edge_kind,
        }
        if self.tensor_name is not None:
            out["tensor_name"] = self.tensor_name
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SimEdge:
        return cls(
            src=str(data["src"]),
            dst=str(data["dst"]),
            edge_kind=str(data.get("edge_kind", "tensor")),
            tensor_name=data.get("tensor_name"),
        )


@dataclass
class SimGraph:
    graph_id: str
    source_frontend: str = "declarative_spec"
    schema_version: str = "0.1"
    model_name: str = ""
    symbolic_dims: dict[str, int | str] = field(default_factory=dict)
    layer_groups: list[LayerGroup] = field(default_factory=list)
    nodes: list[SimNode] = field(default_factory=list)
    edges: list[SimEdge] = field(default_factory=list)

    def validate(self) -> list[str]:
        """Return a list of structural validation errors (empty if valid)."""
        errors: list[str] = []
        if self.schema_version != "0.1":
            errors.append(f"Unsupported schema_version: {self.schema_version}")
        group_ids = {g.group_id for g in self.layer_groups}
        node_ids: set[str] = set()
        for n in self.nodes:
            if n.node_id in node_ids:
                errors.append(f"Duplicate node_id: {n.node_id}")
            node_ids.add(n.node_id)
            if n.layer_group_id is not None and n.layer_group_id not in group_ids:
                errors.append(f"Node {n.node_id} references unknown layer_group_id: {n.layer_group_id}")
        adj: dict[str, list[str]] = {nid: [] for nid in node_ids}
        indeg: dict[str, int] = {nid: 0 for nid in node_ids}
        for e in self.edges:
            if e.src not in node_ids:
                errors.append(f"Edge references unknown src node: {e.src}")
            if e.dst not in node_ids:
                errors.append(f"Edge references unknown dst node: {e.dst}")
            if e.src in node_ids and e.dst in node_ids:
                adj[e.src].append(e.dst)
                indeg[e.dst] += 1
        # Acyclicity check (Kahn's algorithm)
        queue = [nid for nid, deg in indeg.items() if deg == 0]
        visited = 0
        while queue:
            u = queue.pop()
            visited += 1
            for v in adj[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    queue.append(v)
        if visited != len(node_ids):
            errors.append("SimGraph contains at least one cycle; must be a DAG.")
        return errors

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "graph_id": self.graph_id,
            "model_name": self.model_name,
            "source_frontend": self.source_frontend,
            "symbolic_dims": dict(self.symbolic_dims),
            "layer_groups": [g.to_dict() for g in self.layer_groups],
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SimGraph:
        return cls(
            schema_version=str(data.get("schema_version", "0.1")),
            graph_id=str(data["graph_id"]),
            model_name=str(data.get("model_name", "")),
            source_frontend=str(data.get("source_frontend", "declarative_spec")),
            symbolic_dims=dict(data.get("symbolic_dims", {})),
            layer_groups=[LayerGroup.from_dict(g) for g in data.get("layer_groups", [])],
            nodes=[SimNode.from_dict(n) for n in data.get("nodes", [])],
            edges=[SimEdge.from_dict(e) for e in data.get("edges", [])],
        )

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json() + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> SimGraph:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
