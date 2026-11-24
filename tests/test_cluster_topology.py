"""Unit tests for Milestone M1-02 topology-aware cluster routing.

Covers single-node homogeneous NVLink, multi-node cross-RoCE/IB fabrics,
heterogeneous P/D pools, chip precision fallback, rank binding parsing and
pro-rated role cost.  Runs under both ``unittest`` and ``pytest``.
"""

from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from roofsim.hardware.topology import (  # noqa: E402
    ClusterTopology,
    FabricRoute,
    PrecisionResolution,
    RankPlacement,
)

HARDWARE_DIR = ROOT / "configs" / "hardware"
SINGLE_NODE = HARDWARE_DIR / "cluster_b300_single_node.json"
MULTINODE = HARDWARE_DIR / "cluster_multinode_roce.json"
HETERO_PD = HARDWARE_DIR / "cluster_hetero_pd_b300_h200.json"

MONTHLY_HOURS = 30.0 * 24.0


def _minimal_topology(links: list[dict]) -> ClusterTopology:
    return ClusterTopology.from_dict(
        {
            "schema_version": "0.1",
            "cluster_id": "mini-test",
            "chip_profiles": {
                "X": {
                    "compute_pflops": {"bf16": 1.0},
                    "precision_capabilities": {"bf16": "native"},
                    "hbm": {"capacity_gb": 16.0, "bandwidth_tbps": 1.0},
                }
            },
            "node_profiles": {
                "mini-node": {
                    "chip": "X",
                    "gpus_per_node": 2,
                    "host_ddr": {"capacity_tb": 1.0, "bandwidth_tbps": 0.1},
                    "intra_node_fabric": {
                        "type": "pcie",
                        "unidir_tbps": 0.064,
                        "latency_us": 2.0,
                        "topology": "pcie_tree",
                    },
                    "monthly_rental_cny": 7200.0,
                }
            },
            "cluster_nodes": [
                {"id": "a", "kind": "compute_node", "profile": "mini-node"},
                {"id": "b", "kind": "compute_node", "profile": "mini-node"},
            ],
            "cluster_links": links,
        }
    )


class TestConfigsAndBackwardCompatibility(unittest.TestCase):
    def test_all_hardware_configs_validate(self) -> None:
        for path in sorted(HARDWARE_DIR.glob("*.json")):
            with self.subTest(config=path.name):
                topo = ClusterTopology.load(path)
                self.assertEqual(topo.validate(), [], f"{path.name} failed validation")

    def test_from_dict_and_load_are_equivalent(self) -> None:
        data = json.loads(SINGLE_NODE.read_text(encoding="utf-8"))
        from_dict = ClusterTopology.from_dict(data)
        loaded = ClusterTopology.load(SINGLE_NODE)
        self.assertEqual(from_dict.cluster_id, loaded.cluster_id)
        self.assertEqual(from_dict.chip_profiles, loaded.chip_profiles)
        self.assertEqual(from_dict.node_profiles, loaded.node_profiles)
        self.assertEqual(from_dict.cluster_nodes, loaded.cluster_nodes)
        self.assertEqual(from_dict.cluster_links, loaded.cluster_links)
        self.assertEqual(loaded.schema_version, "0.1")
        self.assertEqual(loaded.validate(), [])

    def test_multinode_and_hetero_metadata(self) -> None:
        multinode = ClusterTopology.load(MULTINODE)
        self.assertEqual(len([n for n in multinode.cluster_nodes if n["kind"] == "compute_node"]), 4)
        hetero = ClusterTopology.load(HETERO_PD)
        nodes = {n["id"]: n for n in hetero.cluster_nodes}
        self.assertEqual(hetero.node_profiles[nodes["node-p0"]["profile"]]["chip"], "B300")
        self.assertEqual(hetero.node_profiles[nodes["node-d0"]["profile"]]["chip"], "H200")


class TestPrecisionResolution(unittest.TestCase):
    def setUp(self) -> None:
        self.single = ClusterTopology.load(SINGLE_NODE)

    def test_b300_fp4_is_native_peak(self) -> None:
        res = self.single.resolve_precision("B300", "fp4")
        self.assertIsInstance(res, PrecisionResolution)
        self.assertEqual(res.requested_dtype, "fp4")
        self.assertEqual(res.effective_compute_dtype, "fp4")
        self.assertEqual(res.capability, "native")
        self.assertAlmostEqual(res.compute_pflops, 10.0)
        self.assertFalse(res.requires_dequant)

    def test_b300_fp8_native(self) -> None:
        res = self.single.resolve_precision("B300", "fp8")
        self.assertEqual(res.effective_compute_dtype, "fp8")
        self.assertAlmostEqual(res.compute_pflops, 5.0)
        self.assertFalse(res.requires_dequant)

    def test_h200_fp4_falls_back_to_fp8_dequant(self) -> None:
        res = self.single.resolve_precision("H200", "fp4")
        self.assertEqual(res.requested_dtype, "fp4")
        self.assertEqual(res.capability, "dequant_to_fp8")
        self.assertEqual(res.effective_compute_dtype, "fp8")
        self.assertAlmostEqual(res.compute_pflops, 1.979)
        self.assertTrue(res.requires_dequant)

    def test_h200_fp8_native(self) -> None:
        res = self.single.resolve_precision("H200", "fp8")
        self.assertEqual(res.effective_compute_dtype, "fp8")
        self.assertAlmostEqual(res.compute_pflops, 1.979)
        self.assertFalse(res.requires_dequant)

    def test_unknown_chip_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.single.resolve_precision("A100", "fp16")

    def test_dtype_without_capability_or_compute_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.single.resolve_precision("H200", "int8")

    def test_explicit_unsupported_capability_raises(self) -> None:
        data = copy.deepcopy(json.loads(SINGLE_NODE.read_text(encoding="utf-8")))
        data["chip_profiles"]["B300"]["precision_capabilities"]["fp4"] = "unsupported"
        topo = ClusterTopology.from_dict(data)
        with self.assertRaises(ValueError):
            topo.resolve_precision("B300", "fp4")

    def test_dequant_to_bf16_capability(self) -> None:
        data = copy.deepcopy(json.loads(SINGLE_NODE.read_text(encoding="utf-8")))
        data["chip_profiles"]["H200"]["precision_capabilities"]["fp4"] = "dequant_to_bf16"
        topo = ClusterTopology.from_dict(data)
        res = topo.resolve_precision("H200", "fp4")
        self.assertEqual(res.effective_compute_dtype, "bf16")
        self.assertAlmostEqual(res.compute_pflops, 0.989)
        self.assertTrue(res.requires_dequant)

    def test_unknown_capability_value_raises(self) -> None:
        data = copy.deepcopy(json.loads(SINGLE_NODE.read_text(encoding="utf-8")))
        data["chip_profiles"]["B300"]["precision_capabilities"]["fp4"] = "quantize_to_int4"
        topo = ClusterTopology.from_dict(data)
        with self.assertRaises(ValueError):
            topo.resolve_precision("B300", "fp4")


class TestRankBindings(unittest.TestCase):
    def setUp(self) -> None:
        self.single = ClusterTopology.load(SINGLE_NODE)
        self.multinode = ClusterTopology.load(MULTINODE)

    def test_inclusive_range_binding(self) -> None:
        placements = self.single.resolve_rank_bindings(["node-0:0-3"])
        self.assertEqual([p.global_rank for p in placements], [0, 1, 2, 3])
        self.assertEqual([p.local_gpu_id for p in placements], [0, 1, 2, 3])
        self.assertTrue(all(p.node_id == "node-0" for p in placements))
        self.assertTrue(all(p.chip_name == "B300" for p in placements))
        self.assertTrue(all(p.node_profile_name == "hgx-b300-8gpu" for p in placements))

    def test_comma_list_binding(self) -> None:
        placements = self.single.resolve_rank_bindings(["node-0:0,2,4"])
        self.assertEqual([p.local_gpu_id for p in placements], [0, 2, 4])
        self.assertEqual([p.global_rank for p in placements], [0, 1, 2])

    def test_mixed_range_and_list_binding(self) -> None:
        placements = self.single.resolve_rank_bindings(["node-0:0-1, 4, 6-7"])
        self.assertEqual([p.local_gpu_id for p in placements], [0, 1, 4, 6, 7])

    def test_bare_node_binding_uses_all_gpus(self) -> None:
        placements = self.single.resolve_rank_bindings(["node-0"])
        self.assertEqual([p.local_gpu_id for p in placements], list(range(8)))
        self.assertEqual(len(placements), 8)

    def test_star_node_binding_uses_all_gpus(self) -> None:
        placements = self.single.resolve_rank_bindings(["node-0:*"])
        self.assertEqual(len(placements), 8)

    def test_multi_node_bindings_get_sequential_global_ranks(self) -> None:
        placements = self.multinode.resolve_rank_bindings(["node-0:0-3", "node-2:0-1"])
        self.assertEqual([p.global_rank for p in placements], list(range(6)))
        self.assertEqual([p.node_id for p in placements], ["node-0"] * 4 + ["node-2"] * 2)

    def test_unknown_node_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.single.resolve_rank_bindings(["node-99:0"])

    def test_non_compute_node_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.single.resolve_rank_bindings(["gw-0"])

    def test_gpu_out_of_range_raises(self) -> None:
        for binding in ("node-0:8", "node-0:6-9"):
            with self.subTest(binding=binding), self.assertRaises(ValueError):
                self.single.resolve_rank_bindings([binding])

    def test_negative_gpu_index_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.single.resolve_rank_bindings(["node-0:-1"])

    def test_reversed_range_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.single.resolve_rank_bindings(["node-0:3-1"])

    def test_duplicate_gpu_within_binding_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.single.resolve_rank_bindings(["node-0:0,0"])

    def test_duplicate_gpu_across_bindings_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.single.resolve_rank_bindings(["node-0:0-1", "node-0:1-2"])

    def test_invalid_binding_syntax_raises(self) -> None:
        for binding in ("", "   ", "node-0:abc", "node-0:1-", "node-0:1,,2", ":0-1"):
            with self.subTest(binding=binding), self.assertRaises(ValueError):
                self.single.resolve_rank_bindings([binding])

    def test_empty_binding_list_returns_empty(self) -> None:
        self.assertEqual(self.single.resolve_rank_bindings([]), [])


class TestFabricRouting(unittest.TestCase):
    def setUp(self) -> None:
        self.single = ClusterTopology.load(SINGLE_NODE)
        self.multinode = ClusterTopology.load(MULTINODE)
        self.hetero = ClusterTopology.load(HETERO_PD)

    def test_intra_node_nvlink5_route(self) -> None:
        placements = self.single.resolve_rank_bindings(["node-0:0-3"])
        route = self.single.route_collective(placements)
        self.assertIsInstance(route, FabricRoute)
        self.assertTrue(route.is_intra_node)
        self.assertEqual(route.fabric_type, "nvlink5")
        self.assertAlmostEqual(route.effective_bw_gbps, 900.0)
        self.assertAlmostEqual(route.latency_us, 1.5)
        self.assertEqual(route.hops, 1)
        self.assertEqual(route.topology_kind, "nvswitch_full")
        self.assertAlmostEqual(route.oversubscription, 1.0)

    def test_single_node_ignores_fabric_override(self) -> None:
        placements = self.single.resolve_rank_bindings(["node-0:0-1"])
        route = self.single.route_collective(placements, fabric_override="roce")
        self.assertTrue(route.is_intra_node)
        self.assertEqual(route.fabric_type, "nvlink5")

    def test_multinode_cross_roce_switch_route(self) -> None:
        placements = self.multinode.resolve_rank_bindings(["node-0:0-1", "node-2:0-1"])
        route = self.multinode.route_collective(placements)
        self.assertFalse(route.is_intra_node)
        self.assertEqual(route.fabric_type, "roce")
        # 400 Gbps / 2.0 oversubscription is the path bottleneck.
        self.assertAlmostEqual(route.effective_bw_gbps, 200.0)
        # node-0 -> switch (5us) -> node-2 (5us)
        self.assertAlmostEqual(route.latency_us, 10.0)
        self.assertEqual(route.hops, 2)
        self.assertEqual(route.topology_kind, "switched")
        self.assertAlmostEqual(route.oversubscription, 2.0)

    def test_auto_prefers_low_latency_direct_ib(self) -> None:
        placements = self.multinode.resolve_rank_bindings(["node-0:0", "node-1:0"])
        route = self.multinode.route_collective(placements)
        self.assertEqual(route.fabric_type, "ib")
        self.assertAlmostEqual(route.effective_bw_gbps, 800.0)
        self.assertAlmostEqual(route.latency_us, 2.0)
        self.assertEqual(route.hops, 1)
        self.assertEqual(route.topology_kind, "direct")

    def test_fabric_override_forces_roce(self) -> None:
        placements = self.multinode.resolve_rank_bindings(["node-0:0", "node-1:0"])
        route = self.multinode.route_collective(placements, fabric_override="roce")
        self.assertEqual(route.fabric_type, "roce")
        self.assertAlmostEqual(route.effective_bw_gbps, 200.0)
        self.assertAlmostEqual(route.latency_us, 10.0)
        self.assertEqual(route.hops, 2)

    def test_fabric_override_without_path_raises(self) -> None:
        placements = self.multinode.resolve_rank_bindings(["node-0:0", "node-2:0"])
        with self.assertRaises(ValueError):
            self.multinode.route_collective(placements, fabric_override="ib")

    def test_bidirectional_links_route_in_reverse(self) -> None:
        placements = self.multinode.resolve_rank_bindings(["node-2:0", "node-0:0"])
        route = self.multinode.route_collective(placements)
        self.assertEqual(route.fabric_type, "roce")
        self.assertAlmostEqual(route.latency_us, 10.0)

    def test_three_node_collective_reports_worst_case(self) -> None:
        placements = self.multinode.resolve_rank_bindings(
            ["node-0:0", "node-1:0", "node-2:0"]
        )
        route = self.multinode.route_collective(placements)
        # pair (node-0, node-1) uses direct IB; pairs with node-2 use RoCE.
        self.assertEqual(route.fabric_type, "mixed")
        self.assertAlmostEqual(route.effective_bw_gbps, 200.0)
        self.assertAlmostEqual(route.latency_us, 10.0)
        self.assertEqual(route.hops, 2)

    def test_no_path_raises(self) -> None:
        topo = _minimal_topology([])
        placements = topo.resolve_rank_bindings(["a:0", "b:0"])
        with self.assertRaises(ValueError):
            topo.route_collective(placements)

    def test_unidirectional_link_is_respected(self) -> None:
        topo = _minimal_topology(
            [
                {
                    "id": "ab",
                    "src": "a",
                    "dst": "b",
                    "bidirectional": False,
                    "fabric_type": "roce",
                    "bandwidth_gbps": 100.0,
                    "latency_us": 4.0,
                    "oversubscription": 1.0,
                }
            ]
        )
        forward = topo.resolve_rank_bindings(["a:0", "b:0"])
        self.assertAlmostEqual(topo.route_collective(forward).latency_us, 4.0)
        reverse = topo.resolve_rank_bindings(["b:0", "a:0"])
        with self.assertRaises(ValueError):
            topo.route_collective(reverse)

    def test_empty_placements_raise(self) -> None:
        with self.assertRaises(ValueError):
            self.single.route_collective([])

    def test_duplicate_node_placements_stay_intra(self) -> None:
        placements = self.single.resolve_rank_bindings(["node-0:0-1", "node-0:6-7"])
        route = self.single.route_collective(placements)
        self.assertTrue(route.is_intra_node)


class TestP2DRouting(unittest.TestCase):
    def setUp(self) -> None:
        self.single = ClusterTopology.load(SINGLE_NODE)
        self.multinode = ClusterTopology.load(MULTINODE)
        self.hetero = ClusterTopology.load(HETERO_PD)

    def test_p2d_on_same_node_uses_intra_nvlink(self) -> None:
        prefill = self.single.resolve_rank_bindings(["node-0:0-3"])
        decode = self.single.resolve_rank_bindings(["node-0:4-7"])
        route = self.single.route_p2d(prefill, decode)
        self.assertTrue(route.is_intra_node)
        self.assertEqual(route.fabric_type, "nvlink5")
        self.assertAlmostEqual(route.effective_bw_gbps, 900.0)

    def test_hetero_p2d_cross_node_uses_roce(self) -> None:
        prefill = self.hetero.resolve_rank_bindings(["node-p0:0-3"])
        decode = self.hetero.resolve_rank_bindings(["node-d0:0-3"])
        route = self.hetero.route_p2d(prefill, decode)
        self.assertFalse(route.is_intra_node)
        self.assertEqual(route.fabric_type, "roce")
        self.assertAlmostEqual(route.effective_bw_gbps, 200.0)
        self.assertAlmostEqual(route.latency_us, 10.0)
        self.assertEqual(route.hops, 2)
        self.assertEqual(route.topology_kind, "switched")

    def test_p2d_multinode_decode_pool_picks_best_pair(self) -> None:
        prefill = self.hetero.resolve_rank_bindings(["node-p0:0-1"])
        decode = self.hetero.resolve_rank_bindings(["node-d0:0-1", "node-d1:0-1"])
        route = self.hetero.route_p2d(prefill, decode)
        self.assertEqual(route.fabric_type, "roce")
        self.assertAlmostEqual(route.latency_us, 10.0)

    def test_p2d_shared_node_prefers_intra(self) -> None:
        prefill = self.multinode.resolve_rank_bindings(["node-0:0-1", "node-1:0-1"])
        decode = self.multinode.resolve_rank_bindings(["node-1:2-3", "node-2:0-1"])
        route = self.multinode.route_p2d(prefill, decode)
        self.assertTrue(route.is_intra_node)
        self.assertEqual(route.fabric_type, "nvlink5")

    def test_p2d_auto_prefers_direct_ib(self) -> None:
        prefill = self.multinode.resolve_rank_bindings(["node-0:0-1"])
        decode = self.multinode.resolve_rank_bindings(["node-1:0-1"])
        route = self.multinode.route_p2d(prefill, decode)
        self.assertEqual(route.fabric_type, "ib")
        self.assertAlmostEqual(route.latency_us, 2.0)

    def test_p2d_fabric_override_forces_roce(self) -> None:
        prefill = self.multinode.resolve_rank_bindings(["node-0:0-1"])
        decode = self.multinode.resolve_rank_bindings(["node-1:0-1"])
        route = self.multinode.route_p2d(prefill, decode, fabric_override="roce")
        self.assertEqual(route.fabric_type, "roce")
        self.assertAlmostEqual(route.latency_us, 10.0)

    def test_p2d_empty_pools_raise(self) -> None:
        prefill = self.single.resolve_rank_bindings(["node-0:0"])
        with self.assertRaises(ValueError):
            self.single.route_p2d(prefill, [])
        with self.assertRaises(ValueError):
            self.single.route_p2d([], prefill)


class TestRoleHourlyCost(unittest.TestCase):
    def setUp(self) -> None:
        self.single = ClusterTopology.load(SINGLE_NODE)
        self.hetero = ClusterTopology.load(HETERO_PD)

    def test_partial_node_cost_is_prorated(self) -> None:
        placements = self.single.resolve_rank_bindings(["node-0:0-3"])
        expected = 280000 / MONTHLY_HOURS * (4 / 8)
        self.assertAlmostEqual(self.single.role_hourly_cost_cny(placements), expected)

    def test_full_node_cost(self) -> None:
        placements = self.single.resolve_rank_bindings(["node-0"])
        self.assertAlmostEqual(
            self.single.role_hourly_cost_cny(placements), 280000 / MONTHLY_HOURS
        )

    def test_heterogeneous_pd_cost_sums_both_profiles(self) -> None:
        prefill = self.hetero.resolve_rank_bindings(["node-p0:0-3"])
        decode = self.hetero.resolve_rank_bindings(["node-d0:0-1"])
        expected = (
            280000 / MONTHLY_HOURS * (4 / 8)
            + 180000 / MONTHLY_HOURS * (2 / 8)
        )
        self.assertAlmostEqual(
            self.hetero.role_hourly_cost_cny(prefill + decode), expected
        )

    def test_multinode_cost_sums_each_node(self) -> None:
        topo = ClusterTopology.load(MULTINODE)
        placements = topo.resolve_rank_bindings(["node-0:0-3", "node-1:0-3"])
        expected = 2 * (280000 / MONTHLY_HOURS * (4 / 8))
        self.assertAlmostEqual(topo.role_hourly_cost_cny(placements), expected)

    def test_empty_placements_cost_zero(self) -> None:
        self.assertEqual(self.single.role_hourly_cost_cny([]), 0.0)

    def test_duplicate_placements_not_double_counted(self) -> None:
        placement = self.single.resolve_rank_bindings(["node-0:0"])[0]
        one = self.single.role_hourly_cost_cny([placement])
        doubled = self.single.role_hourly_cost_cny([placement, placement])
        self.assertAlmostEqual(one, doubled)

    def test_missing_rental_defaults_to_zero(self) -> None:
        topo = _minimal_topology([])
        topo.node_profiles["mini-node"].pop("monthly_rental_cny")
        placements = topo.resolve_rank_bindings(["a:0"])
        self.assertEqual(topo.role_hourly_cost_cny(placements), 0.0)

    def test_invalid_placement_gpu_raises(self) -> None:
        bogus = RankPlacement(
            global_rank=0,
            node_id="node-0",
            local_gpu_id=99,
            chip_name="B300",
            node_profile_name="hgx-b300-8gpu",
        )
        with self.assertRaises(ValueError):
            self.single.role_hourly_cost_cny([bogus])


if __name__ == "__main__":
    unittest.main()
