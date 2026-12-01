"""Hierarchical cluster hardware & network topology (Milestone M1-02).

The module is deliberately **pure Python stdlib** (no torch, no third-party
dependencies) so that the headless simulation core can run anywhere.

It provides three layers of functionality on top of the raw ``cluster_hardware``
JSON document:

* :meth:`ClusterTopology.resolve_precision` — chip precision-capability lookup
  with automatic quantization/dequantization fallback (e.g. FP4 native on
  Blackwell B300 vs. ``dequant_to_fp8`` on Hopper H200).
* :meth:`ClusterTopology.resolve_rank_bindings` — parse human-readable rank
  binding strings (``node-0:0-3``, ``node-0:0,2,4``, ``node-0``) into typed
  :class:`RankPlacement` records.
* :meth:`ClusterTopology.route_collective`, :meth:`ClusterTopology.route_p2d`
  and :meth:`ClusterTopology.role_hourly_cost_cny` — topology-aware fabric
  routing (intra-node NVLink vs. inter-node IB/RoCE, including
  oversubscription) and pro-rated heterogeneous role cost.
"""

from __future__ import annotations

import heapq
import itertools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class PrecisionResolution:
    """Resolved compute precision for a ``(chip, dtype)`` pair.

    ``effective_compute_dtype`` differs from ``requested_dtype`` when the chip
    lacks native support and must dequantize to a wider type.  The FLOPs figure
    is always the effective (native) dtype peak so the roofline cost model gets
    physically meaningful numbers.
    """

    requested_dtype: str
    effective_compute_dtype: str
    compute_pflops: float
    capability: str
    requires_dequant: bool
    emulated: bool = False


@dataclass(frozen=True)
class RankPlacement:
    """A single global rank bound to a concrete node-local GPU."""

    global_rank: int
    node_id: str
    local_gpu_id: int
    chip_name: str
    node_profile_name: str


@dataclass(frozen=True)
class FabricRoute:
    """Effective fabric characteristics between one or more rank groups.

    ``effective_bw_gbps`` is unidirectional GB/s after dividing raw link
    bandwidth by the link oversubscription ratio; for multi-link paths it is
    the bottleneck (minimum) value.  ``oversubscription`` reports the most
    aggressive ratio encountered along the path (conservative view).
    """

    is_intra_node: bool
    fabric_type: str
    effective_bw_gbps: float
    latency_us: float
    hops: int
    topology_kind: str
    oversubscription: float


_NATIVE_CAPABILITY = "native"
_UNSUPPORTED_CAPABILITY = "unsupported"
_DEQUANT_PREFIX = "dequant_to_"
_EMULATED_PREFIX = "emulated_"


@dataclass
class ClusterTopology:
    cluster_id: str
    chip_profiles: dict[str, dict[str, Any]]
    node_profiles: dict[str, dict[str, Any]]
    cluster_nodes: list[dict[str, Any]]
    cluster_links: list[dict[str, Any]]
    schema_version: str = "0.1"

    # ------------------------------------------------------------------
    # Loading / validation (stable v0.1 public contract)
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # Internal node / profile helpers
    # ------------------------------------------------------------------
    def _node_entry(self, node_id: str) -> dict[str, Any]:
        for cn in self.cluster_nodes:
            if cn.get("id") == node_id:
                return cn
        raise ValueError(f"Unknown cluster node '{node_id}'")

    def _compute_node(self, node_id: str) -> tuple[dict[str, Any], str, dict[str, Any]]:
        """Return ``(cluster_node, node_profile_name, node_profile)`` for a compute node."""
        node = self._node_entry(node_id)
        if node.get("kind") != "compute_node":
            raise ValueError(
                f"Cluster node '{node_id}' is kind '{node.get('kind')}', not a compute_node"
            )
        profile_name = node.get("profile")
        profile = self.node_profiles.get(profile_name)
        if profile is None:
            raise ValueError(
                f"Compute node '{node_id}' references unknown node_profile '{profile_name}'"
            )
        return node, str(profile_name), profile

    @staticmethod
    def _gpus_per_node(profile: dict[str, Any], node_id: str) -> int:
        try:
            gpus = int(profile.get("gpus_per_node", 0))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"node_profile for '{node_id}' has invalid gpus_per_node") from exc
        if gpus <= 0:
            raise ValueError(f"node_profile for '{node_id}' must have gpus_per_node > 0")
        return gpus

    # ------------------------------------------------------------------
    # Precision capability resolution
    # ------------------------------------------------------------------
    def resolve_precision(self, chip_name: str, dtype: str) -> PrecisionResolution:
        """Resolve the effective compute dtype and peak FLOPs for ``dtype``.

        Capability semantics (from ``cluster_hardware.schema.json``):

        * ``native`` — run as requested at the native peak.
        * ``dequant_to_<dtype>`` — dequantize to ``<dtype>`` and bill compute at
          that dtype's peak (``requires_dequant=True``).
        * ``emulated_<dtype>`` — emulate at ``<dtype>``'s peak (``emulated=True``,
          ``requires_dequant=False``).
        * ``unsupported`` — raise :class:`ValueError`.

        ``<dtype>`` may be any key of the chip's ``compute_pflops``; a target
        dtype the chip has no positive peak for raises :class:`ValueError`
        naming the chip and the dtype.

        For legacy profiles that omit a ``precision_capabilities`` entry, the
        dtype is considered native when a positive ``compute_pflops`` exists.
        """
        chip = self.chip_profiles.get(chip_name)
        if chip is None:
            raise ValueError(f"Unknown chip profile '{chip_name}'")

        dtype_key = str(dtype)
        capabilities: dict[str, Any] = chip.get("precision_capabilities") or {}
        compute: dict[str, Any] = chip.get("compute_pflops") or {}

        capability = capabilities.get(dtype_key)
        if capability is None:
            if float(compute.get(dtype_key, 0.0) or 0.0) > 0.0:
                capability = "native"
            else:
                raise ValueError(
                    f"Chip '{chip_name}' has no precision capability for dtype '{dtype_key}'"
                )

        capability = str(capability)
        if capability == _UNSUPPORTED_CAPABILITY:
            raise ValueError(f"Chip '{chip_name}' does not support dtype '{dtype_key}'")

        requires_dequant = emulated = False
        if capability == _NATIVE_CAPABILITY:
            effective_dtype = dtype_key
        elif capability.startswith(_DEQUANT_PREFIX) and len(capability) > len(_DEQUANT_PREFIX):
            effective_dtype = capability[len(_DEQUANT_PREFIX):]
            requires_dequant = True
        elif capability.startswith(_EMULATED_PREFIX) and len(capability) > len(_EMULATED_PREFIX):
            effective_dtype = capability[len(_EMULATED_PREFIX):]
            emulated = True
        else:
            raise ValueError(
                f"Chip '{chip_name}' declares unknown precision capability "
                f"'{capability}' for dtype '{dtype_key}'"
            )

        compute_pflops = float(compute.get(effective_dtype, 0.0) or 0.0)
        if compute_pflops <= 0.0:
            raise ValueError(
                f"Chip '{chip_name}' has no positive compute_pflops for effective "
                f"dtype '{effective_dtype}' (requested '{dtype_key}')"
            )

        return PrecisionResolution(
            requested_dtype=dtype_key,
            effective_compute_dtype=effective_dtype,
            compute_pflops=compute_pflops,
            capability=capability,
            requires_dequant=requires_dequant,
            emulated=emulated,
        )

    # ------------------------------------------------------------------
    # Rank binding parsing
    # ------------------------------------------------------------------
    def resolve_rank_bindings(self, bindings: list[str]) -> list[RankPlacement]:
        """Parse rank binding strings into ordered :class:`RankPlacement` records.

        Supported forms::

            node-0:0-3      # inclusive GPU range
            node-0:4,6,7    # explicit GPU list
            node-0:0-1,4    # ranges and lists may be combined
            node-0          # every GPU on the node
            node-0:*        # explicit alias for every GPU on the node

        Global ranks are assigned sequentially in binding order, then in GPU
        index order within each binding.  Unknown nodes, non-compute nodes,
        out-of-range GPU ids and duplicate GPU allocations raise
        :class:`ValueError`.
        """
        placements: list[RankPlacement] = []
        seen: dict[tuple[str, int], int] = {}
        next_rank = 0

        for raw in bindings:
            if not isinstance(raw, str) or not raw.strip():
                raise ValueError(f"Rank binding must be a non-empty string, got: {raw!r}")
            spec = raw.strip()
            if ":" in spec:
                node_id, gpu_part = spec.split(":", 1)
                node_id = node_id.strip()
                gpu_part = gpu_part.strip()
            else:
                node_id, gpu_part = spec, ""

            if not node_id:
                raise ValueError(f"Rank binding '{raw}' is missing a node id")

            _, profile_name, profile = self._compute_node(node_id)
            gpus_per_node = self._gpus_per_node(profile, node_id)
            chip_name = str(profile.get("chip", ""))

            for gpu_id in self._parse_gpu_selector(gpu_part, gpus_per_node, raw):
                key = (node_id, gpu_id)
                if key in seen:
                    raise ValueError(
                        f"Duplicate GPU allocation: node '{node_id}' GPU {gpu_id} "
                        f"already used by global rank {seen[key]}"
                    )
                seen[key] = next_rank
                placements.append(
                    RankPlacement(
                        global_rank=next_rank,
                        node_id=node_id,
                        local_gpu_id=gpu_id,
                        chip_name=chip_name,
                        node_profile_name=profile_name,
                    )
                )
                next_rank += 1

        return placements

    @staticmethod
    def _parse_gpu_selector(part: str, gpus_per_node: int, raw_spec: str) -> list[int]:
        if part in ("", "*"):
            return list(range(gpus_per_node))

        gpu_ids: list[int] = []
        for token in part.split(","):
            token = token.strip()
            if not token:
                raise ValueError(f"Rank binding '{raw_spec}' contains an empty GPU selector")

            try:
                gpu_ids.append(int(token))
                continue
            except ValueError:
                pass

            if "-" not in token:
                raise ValueError(
                    f"Rank binding '{raw_spec}' has invalid GPU selector '{token}'"
                )

            lo_s, hi_s = token.split("-", 1)
            try:
                lo, hi = int(lo_s.strip()), int(hi_s.strip())
            except ValueError as exc:
                raise ValueError(
                    f"Rank binding '{raw_spec}' has invalid GPU range '{token}'"
                ) from exc
            if lo > hi:
                raise ValueError(
                    f"Rank binding '{raw_spec}' has reversed GPU range '{token}'"
                )
            gpu_ids.extend(range(lo, hi + 1))

        for gpu_id in gpu_ids:
            if gpu_id < 0 or gpu_id >= gpus_per_node:
                raise ValueError(
                    f"Rank binding '{raw_spec}' GPU index {gpu_id} out of range "
                    f"[0, {gpus_per_node})"
                )
        return gpu_ids

    # ------------------------------------------------------------------
    # Fabric routing
    # ------------------------------------------------------------------
    def _placements_node_ids(self, placements: list[RankPlacement], label: str) -> list[str]:
        if not placements:
            raise ValueError(f"{label} must contain at least one placement")
        node_ids: list[str] = []
        for placement in placements:
            _, _, profile = self._compute_node(placement.node_id)
            gpus_per_node = self._gpus_per_node(profile, placement.node_id)
            if placement.local_gpu_id < 0 or placement.local_gpu_id >= gpus_per_node:
                raise ValueError(
                    f"Placement global rank {placement.global_rank} references GPU "
                    f"{placement.local_gpu_id} outside [0, {gpus_per_node}) on "
                    f"node '{placement.node_id}'"
                )
            if placement.node_id not in node_ids:
                node_ids.append(placement.node_id)
        return node_ids

    def _intra_node_route(self, node_id: str) -> FabricRoute:
        _, _, profile = self._compute_node(node_id)
        fabric = profile.get("intra_node_fabric") or {}
        if not fabric:
            raise ValueError(f"node_profile for '{node_id}' has no intra_node_fabric")
        unidir_tbps = float(fabric.get("unidir_tbps", 0.0) or 0.0)
        return FabricRoute(
            is_intra_node=True,
            fabric_type=str(fabric.get("type", "")),
            effective_bw_gbps=unidir_tbps * 1000.0,
            latency_us=float(fabric.get("latency_us", 0.0) or 0.0),
            hops=1,
            topology_kind=str(fabric.get("topology", "")),
            oversubscription=1.0,
        )

    def _find_link_path(
        self, src: str, dst: str, fabric_override: str = "auto"
    ) -> list[dict[str, Any]]:
        """Find the lowest-latency link path from ``src`` to ``dst``.

        Ties on latency are broken by preferring the path with the higher
        bottleneck bandwidth.  ``fabric_override`` (anything other than
        ``"auto"``) restricts the search to links of that fabric type.
        """
        override = None if fabric_override in ("auto", "", None) else str(fabric_override)

        if src == dst:
            return []

        adjacency: dict[str, list[tuple[str, dict[str, Any]]]] = {}
        for link in self.cluster_links:
            link_src, link_dst = link.get("src"), link.get("dst")
            if link_src == link_dst:
                # Self-loops (e.g. a node's local RoCE rail) carry no inter-node traffic.
                continue
            if override is not None and str(link.get("fabric_type", "")) != override:
                continue
            directions = [(link_src, link_dst)]
            if link.get("bidirectional", False):
                directions.append((link_dst, link_src))
            for a, b in directions:
                adjacency.setdefault(a, []).append((b, link))

        counter = itertools.count()
        # State ordering: primary = latency, secondary = -bottleneck bandwidth.
        heap: list[tuple[float, float, int, str, tuple[dict[str, Any], ...]]] = [
            (0.0, float("-inf"), next(counter), src, ())
        ]
        best: dict[str, tuple[float, float]] = {src: (0.0, float("inf"))}
        best_path: tuple[dict[str, Any], ...] | None = None
        best_cost: tuple[float, float] | None = None

        while heap:
            latency, neg_bw, _, node, path = heapq.heappop(heap)
            if best_cost is not None and latency > best_cost[0]:
                break
            if best.get(node) != (latency, -neg_bw):
                continue
            if node == dst:
                best_path = path
                best_cost = (latency, -neg_bw)
                continue

            for neighbor, link in adjacency.get(node, []):
                link_latency = float(link.get("latency_us", 0.0) or 0.0)
                raw_bw = float(link.get("bandwidth_gbps", 0.0) or 0.0)
                oversub = float(link.get("oversubscription", 1.0) or 1.0)
                if oversub <= 0.0:
                    oversub = 1.0
                link_bw = raw_bw / oversub

                candidate_latency = latency + link_latency
                candidate_bw = min(-neg_bw, link_bw)
                current = best.get(neighbor)
                if current is None or (
                    candidate_latency < current[0]
                    or (candidate_latency == current[0] and candidate_bw > current[1])
                ):
                    best[neighbor] = (candidate_latency, candidate_bw)
                    heapq.heappush(
                        heap,
                        (
                            candidate_latency,
                            -candidate_bw,
                            next(counter),
                            neighbor,
                            path + (link,),
                        ),
                    )

        if best_path is None:
            kind = f" using fabric '{override}'" if override else ""
            raise ValueError(f"No cluster link path from '{src}' to '{dst}'{kind}")
        return list(best_path)

    @staticmethod
    def _route_from_links(links: list[dict[str, Any]]) -> FabricRoute:
        if not links:
            raise ValueError("Cannot build a fabric route from an empty link path")

        latency_us = 0.0
        effective_links: list[tuple[float, float, str]] = []
        max_oversubscription = 1.0
        for link in links:
            latency_us += float(link.get("latency_us", 0.0) or 0.0)
            oversub = float(link.get("oversubscription", 1.0) or 1.0)
            if oversub <= 0.0:
                oversub = 1.0
            bw = float(link.get("bandwidth_gbps", 0.0) or 0.0) / oversub
            effective_links.append((bw, oversub, str(link.get("fabric_type", ""))))
            max_oversubscription = max(max_oversubscription, oversub)

        bottleneck_bw, _, bottleneck_fabric = min(effective_links, key=lambda item: item[0])
        return FabricRoute(
            is_intra_node=False,
            fabric_type=bottleneck_fabric,
            effective_bw_gbps=bottleneck_bw,
            latency_us=latency_us,
            hops=len(links),
            topology_kind="direct" if len(links) == 1 else "switched",
            oversubscription=max_oversubscription,
        )

    def route_collective(
        self,
        placements: list[RankPlacement],
        fabric_override: str = "auto",
    ) -> FabricRoute:
        """Route a collective across ``placements``.

        All ranks on a single node use that node's intra-node fabric (NVLink /
        PCIe).  A multi-node collective uses the best link path between each
        involved node pair and reports the worst-case pair (highest latency,
        lowest bottleneck bandwidth), which bounds the collective's fabric
        cost.  ``fabric_override`` restricts inter-node paths to one fabric
        type (for example ``"roce"`` or ``"ib"``); intra-node routing always
        uses the node's physical fabric.
        """
        node_ids = self._placements_node_ids(placements, "placements")
        if len(node_ids) == 1:
            return self._intra_node_route(node_ids[0])

        routes: list[FabricRoute] = []
        for index, src in enumerate(node_ids):
            for dst in node_ids[index + 1 :]:
                path = self._find_link_path(src, dst, fabric_override)
                routes.append(self._route_from_links(path))
        return self._aggregate_routes(routes)

    @staticmethod
    def _aggregate_routes(routes: list[FabricRoute]) -> FabricRoute:
        fabrics = {route.fabric_type for route in routes}
        kinds = {route.topology_kind for route in routes}
        return FabricRoute(
            is_intra_node=False,
            fabric_type=fabrics.pop() if len(fabrics) == 1 else "mixed",
            effective_bw_gbps=min(route.effective_bw_gbps for route in routes),
            latency_us=max(route.latency_us for route in routes),
            hops=max(route.hops for route in routes),
            topology_kind="direct" if kinds == {"direct"} else "switched",
            oversubscription=max(route.oversubscription for route in routes),
        )

    def route_p2d(
        self,
        prefill_placements: list[RankPlacement],
        decode_placements: list[RankPlacement],
        fabric_override: str = "auto",
    ) -> FabricRoute:
        """Route prefill→decode KV transfer between two rank pools.

        If the pools share a node, the transfer is local and uses that node's
        intra-node fabric.  Otherwise the lowest-latency P→D link path is used,
        which naturally yields RoCE/IB for cross-node heterogeneous P/D pools.
        """
        prefill_nodes = self._placements_node_ids(prefill_placements, "prefill_placements")
        decode_nodes = self._placements_node_ids(decode_placements, "decode_placements")

        shared = [node_id for node_id in prefill_nodes if node_id in decode_nodes]
        if shared:
            return self._intra_node_route(shared[0])

        best_route: FabricRoute | None = None
        failures: list[str] = []
        for prefill_node in prefill_nodes:
            for decode_node in decode_nodes:
                try:
                    path = self._find_link_path(prefill_node, decode_node, fabric_override)
                except ValueError as exc:
                    failures.append(str(exc))
                    continue
                route = self._route_from_links(path)
                if best_route is None or (
                    route.latency_us < best_route.latency_us
                    or (
                        route.latency_us == best_route.latency_us
                        and route.effective_bw_gbps > best_route.effective_bw_gbps
                    )
                ):
                    best_route = route

        if best_route is None:
            raise ValueError(
                f"No fabric path between prefill nodes {prefill_nodes} and decode "
                f"nodes {decode_nodes}: {'; '.join(failures)}"
            )
        return best_route

    # ------------------------------------------------------------------
    # Role economics
    # ------------------------------------------------------------------
    def role_hourly_cost_cny(self, placements: list[RankPlacement]) -> float:
        """Pro-rated hourly CNY cost for the nodes used by ``placements``.

        Each node contributes ``monthly_rental_cny / (30 * 24) * used_gpus /
        gpus_per_node`` where ``used_gpus`` counts distinct local GPU ids.
        Because nodes are costed independently, heterogeneous P/D pools (for
        example B300 prefill + H200 decode) are handled correctly.
        """
        used_gpus: dict[str, set[int]] = {}
        for placement in placements:
            _, _, profile = self._compute_node(placement.node_id)
            gpus_per_node = self._gpus_per_node(profile, placement.node_id)
            if placement.local_gpu_id < 0 or placement.local_gpu_id >= gpus_per_node:
                raise ValueError(
                    f"Placement global rank {placement.global_rank} references GPU "
                    f"{placement.local_gpu_id} outside [0, {gpus_per_node}) on "
                    f"node '{placement.node_id}'"
                )
            used_gpus.setdefault(placement.node_id, set()).add(placement.local_gpu_id)

        total = 0.0
        for node_id, gpu_ids in used_gpus.items():
            _, _, profile = self._compute_node(node_id)
            gpus_per_node = self._gpus_per_node(profile, node_id)
            monthly = float(profile.get("monthly_rental_cny", 0.0) or 0.0)
            total += monthly / (30.0 * 24.0) * (len(gpu_ids) / gpus_per_node)
        return total
