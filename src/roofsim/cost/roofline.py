"""Dual-mode physical Roofline & calibrated cost model contracts (Milestone M1-04)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CostModelConfig:
    mode: str = "roofline_ideal"  # "roofline_ideal" | "calibrated"
    enable_launch_floor: bool = False
    enable_comm_sm_contention: bool = False


@dataclass
class OpCostResult:
    node_id: str
    repeat: int
    flops: float
    hbm_weight_bytes: float
    hbm_act_kv_bytes: float
    comm_bytes: float
    t_compute_ms: float
    t_hbm_ms: float
    t_comm_ms: float
    t_launch_ms: float
    t_layer_ms: float
    t_total_ms: float
    bound_type: str  # "compute" | "hbm" | "comm" | "launch"
