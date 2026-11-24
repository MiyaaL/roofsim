"""Cross-chip hardware coverage matrix fixtures (Milestone M2-04, Agent B / QA).

Provides schema-valid ``cluster_hardware`` topology documents for the four
accelerators required by the M2-04 acceptance criteria:

===========  ==============  ============  =============  =============
Chip         FP4 capability  FP4 PFLOPS    FP8 PFLOPS     HBM (GB @ TB/s)
===========  ==============  ============  =============  =============
``B300``     native          10.0          5.0            288 @ 8.0
``H200``     dequant_to_fp8  0.0 (-> 1.979) 1.979         141 @ 4.8
``H100``     dequant_to_fp8  0.0 (-> 1.979) 1.979          80 @ 3.35
``H20``      dequant_to_fp8  0.0 (-> 0.296) 0.296          96 @ 4.0
===========  ==============  ============  =============  =============

The helpers below also compute the *effective* compute throughput that a given
weight precision actually receives on a chip (native FP4 vs. the
``dequant_to_fp8`` fallback) and validate whole-matrix coverage so that
omitting any required chip fails loudly.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

#: Accelerators that M2-04 requires the structural matrix to cover.
REQUIRED_CHIPS: tuple[str, ...] = ("B300", "H200", "H100", "H20")

#: Structural models whose reference weights are quantised to FP4.  These are
#: the models whose effective throughput depends on native FP4 support.
FP4_MODELS: frozenset[str] = frozenset({"mini_sparse_moe", "mini_mla_sparse"})

#: Reference weight precision per structural model.
MODEL_WEIGHT_PRECISION: dict[str, str] = {
    "mini_dense_gqa": "fp8",
    "mini_sparse_moe": "fp4",
    "mini_mla_sparse": "fp4",
    "mini_vlm": "fp8",
}

#: Per-chip profiles.  Values mirror published vendor datasheets; the H200 and
#: H100 share FP8/FP4-fallback numbers while H20 trades FP8 throughput for HBM.
CHIP_PROFILES: dict[str, dict[str, Any]] = {
    "B300": {
        "architecture": "blackwell_sm103",
        "compute_pflops": {
            "fp4": 10.0,
            "fp8": 5.0,
            "bf16": 2.5,
            "fp16": 2.5,
            "fp32": 1.25,
            "int8": 10.0,
        },
        "precision_capabilities": {
            "fp4": "native",
            "fp8": "native",
            "bf16": "native",
            "fp16": "native",
            "fp32": "native",
            "int8": "native",
        },
        "hbm": {"capacity_gb": 288.0, "bandwidth_tbps": 8.0},
        "sram_mb": 256.0,
        "launch_overhead_us": 4.0,
        "efficiency_model": {
            "mode": "roofline_ideal",
            "default_compute_eff": 1.0,
            "default_hbm_eff": 1.0,
            "calibration_profile": None,
        },
    },
    "H200": {
        "architecture": "hopper_sm90",
        "compute_pflops": {
            "fp4": 0.0,
            "fp8": 1.979,
            "bf16": 0.989,
            "fp16": 0.989,
            "fp32": 0.495,
            "int8": 1.979,
        },
        "precision_capabilities": {
            "fp4": "dequant_to_fp8",
            "fp8": "native",
            "bf16": "native",
            "fp16": "native",
            "fp32": "native",
            "int8": "native",
        },
        "hbm": {"capacity_gb": 141.0, "bandwidth_tbps": 4.8},
        "sram_mb": 50.0,
        "launch_overhead_us": 5.0,
        "efficiency_model": {
            "mode": "roofline_ideal",
            "default_compute_eff": 1.0,
            "default_hbm_eff": 1.0,
            "calibration_profile": None,
        },
    },
    "H100": {
        "architecture": "hopper_sm90",
        "compute_pflops": {
            "fp4": 0.0,
            "fp8": 1.979,
            "bf16": 0.989,
            "fp16": 0.989,
            "fp32": 0.495,
            "int8": 1.979,
        },
        "precision_capabilities": {
            "fp4": "dequant_to_fp8",
            "fp8": "native",
            "bf16": "native",
            "fp16": "native",
            "fp32": "native",
            "int8": "native",
        },
        "hbm": {"capacity_gb": 80.0, "bandwidth_tbps": 3.35},
        "sram_mb": 50.0,
        "launch_overhead_us": 5.0,
        "efficiency_model": {
            "mode": "roofline_ideal",
            "default_compute_eff": 1.0,
            "default_hbm_eff": 1.0,
            "calibration_profile": None,
        },
    },
    "H20": {
        "architecture": "hopper_sm90",
        "compute_pflops": {
            "fp4": 0.0,
            "fp8": 0.296,
            "bf16": 0.148,
            "fp16": 0.148,
            "fp32": 0.074,
            "int8": 0.296,
        },
        "precision_capabilities": {
            "fp4": "dequant_to_fp8",
            "fp8": "native",
            "bf16": "native",
            "fp16": "native",
            "fp32": "native",
            "int8": "native",
        },
        "hbm": {"capacity_gb": 96.0, "bandwidth_tbps": 4.0},
        "sram_mb": 50.0,
        "launch_overhead_us": 5.0,
        "efficiency_model": {
            "mode": "roofline_ideal",
            "default_compute_eff": 1.0,
            "default_hbm_eff": 1.0,
            "calibration_profile": None,
        },
    },
}


def _single_chip_topology(chip: str) -> dict[str, Any]:
    """Return a schema-valid single-chip 8-GPU cluster topology for ``chip``."""
    node_profile = f"{chip.lower()}-hgx-8gpu"
    # Blackwell Ultra (B300) ships NVLink 5 at 0.9 TB/s unidirectional;
    # Hopper (H200/H100/H20) remains NVLink 4 at 0.45 TB/s unidirectional.
    is_blackwell_ultra = CHIP_PROFILES[chip]["architecture"] == "blackwell_sm103"
    intra_node_fabric = {
        "type": "nvlink5" if is_blackwell_ultra else "nvlink4",
        "unidir_tbps": 0.9 if is_blackwell_ultra else 0.45,
        "latency_us": 1.5,
        "topology": "nvswitch_full",
    }
    return {
        "schema_version": "0.1",
        "cluster_id": f"cluster-{chip.lower()}-8gpu",
        "chip_profiles": {chip: CHIP_PROFILES[chip]},
        "node_profiles": {
            node_profile: {
                "chip": chip,
                "gpus_per_node": 8,
                "host_ddr": {"capacity_tb": 2.0, "bandwidth_tbps": 1.0},
                "pcie": {"unidir_gbps": 64.0, "latency_us": 2.5},
                "cpu": {"tokenizer_cores": 32, "tokens_per_core_sec": 450000},
                "intra_node_fabric": intra_node_fabric,
                "monthly_rental_cny": 200000,
            }
        },
        "cluster_nodes": [
            {"id": "node-0", "kind": "compute_node", "profile": node_profile, "count": 1},
            {
                "id": "gw-0",
                "kind": "gateway",
                "attributes": {"max_rps": 1000, "base_latency_ms": 1.5},
            },
        ],
        "cluster_links": [
            {
                "id": "link-gw-node0",
                "src": "gw-0",
                "dst": "node-0",
                "bidirectional": True,
                "fabric_type": "ethernet",
                "bandwidth_gbps": 25.0,
                "latency_us": 150.0,
                "oversubscription": 1.0,
            },
            {
                "id": "link-node0-roce",
                "src": "node-0",
                "dst": "node-0",
                "bidirectional": True,
                "fabric_type": "roce",
                "bandwidth_gbps": 400.0,
                "latency_us": 8.0,
                "oversubscription": 1.0,
            },
        ],
    }


def build_chip_matrix() -> dict[str, dict[str, Any]]:
    """Return ``{chip: cluster_topology_dict}`` for every required chip."""
    return {chip: _single_chip_topology(chip) for chip in REQUIRED_CHIPS}


def get_chip_profile(chip: str) -> dict[str, Any]:
    """Return the validated chip profile for ``chip``."""
    return CHIP_PROFILES[chip]


def effective_compute_pflops(chip_profile: Mapping[str, Any], weight_precision: str) -> float:
    """Compute the throughput a ``weight_precision`` GEMM actually receives.

    Native precisions use their own PFLOPS entry; ``dequant_to_fp8`` /
    ``dequant_to_bf16`` fallbacks run at the dequantised target precision's
    rate.  Unsupported precisions yield ``0.0``.
    """
    caps = chip_profile.get("precision_capabilities", {})
    compute = chip_profile.get("compute_pflops", {})
    capability = caps.get(weight_precision, "unsupported")
    if capability == "native":
        return float(compute.get(weight_precision, 0.0))
    if capability.startswith("dequant_to_"):
        target = capability.removeprefix("dequant_to_")
        return float(compute.get(target, 0.0))
    return 0.0


def validate_chip_matrix(matrix: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Return coverage errors for a ``{chip: topology}`` matrix.

    Empty list means every required chip is present and each topology defines
    a usable profile for its own chip.  Omitting any required chip yields a
    non-empty result naming the missing chips.
    """
    errors: list[str] = []
    missing = sorted(set(REQUIRED_CHIPS) - set(matrix))
    if missing:
        errors.append("missing required chips: " + ", ".join(missing))
    for chip, topology in matrix.items():
        profiles = topology.get("chip_profiles", {})
        if chip not in profiles:
            errors.append(f"chip topology '{chip}' does not define its own chip_profile")
            continue
        profile = profiles[chip]
        for required_field in ("compute_pflops", "hbm", "precision_capabilities"):
            if required_field not in profile:
                errors.append(f"chip profile '{chip}' missing '{required_field}'")
        hbm = profile.get("hbm", {})
        for hbm_field in ("capacity_gb", "bandwidth_tbps"):
            if hbm_field not in hbm:
                errors.append(f"chip profile '{chip}' hbm missing '{hbm_field}'")
    return errors


__all__ = [
    "CHIP_PROFILES",
    "FP4_MODELS",
    "MODEL_WEIGHT_PRECISION",
    "REQUIRED_CHIPS",
    "build_chip_matrix",
    "effective_compute_pflops",
    "get_chip_profile",
    "validate_chip_matrix",
]
