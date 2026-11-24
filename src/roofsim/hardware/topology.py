"""Hierarchical cluster hardware & network topology loader and validator (Milestone M1-02)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class ClusterTopology:
    cluster_id: str
    chip_profiles: dict[str, dict[str, Any]]
    node_profiles: dict[str, dict[str, Any]]
    cluster_nodes: list[dict[str, Any]]
    cluster_links: list[dict[str, Any]]
    schema_version: str = "0.1"

    def validate(self) -> list[str]:
        errors: list[str] = []
        if self.schema_version != "0.1":
            errors.append(f"Unsupported cluster schema_version: {self.schema_version}")
        for np_name, np_cfg in self.node_profiles.items():
            chip = np_cfg.get("chip")
            if chip not in self.chip_profiles:
                errors.append(f"node_profile '{np_name}' references unknown chip '{chip}'")
        node_ids: set[str] = set()
        for cn in self.cluster_nodes:
            nid = cn.get("id", "")
            if not nid:
                errors.append("cluster_node missing non-empty 'id'")
                continue
            if nid in node_ids:
                errors.append(f"Duplicate cluster_node id: '{nid}'")
            node_ids.add(nid)
            if cn.get("kind") == "compute_node":
                prof = cn.get("profile")
                if prof not in self.node_profiles:
                    errors.append(f"compute_node '{nid}' references unknown node_profile '{prof}'")
        for lk in self.cluster_links:
            src, dst = lk.get("src"), lk.get("dst")
            if src not in node_ids:
                errors.append(f"cluster_link '{lk.get('id')}' references unknown src '{src}'")
            if dst not in node_ids:
                errors.append(f"cluster_link '{lk.get('id')}' references unknown dst '{dst}'")
        return errors

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ClusterTopology:
        return cls(
            schema_version=str(data.get("schema_version", "0.1")),
            cluster_id=str(data["cluster_id"]),
            chip_profiles=dict(data["chip_profiles"]),
            node_profiles=dict(data["node_profiles"]),
            cluster_nodes=list(data["cluster_nodes"]),
            cluster_links=list(data.get("cluster_links", [])),
        )

    @classmethod
    def load(cls, path: str | Path) -> ClusterTopology:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
