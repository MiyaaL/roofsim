"""Offline vLLM capture harness for the production model suite (Issue #34, Phase B).

Import-gated: requires ``vllm`` (not installed in the local ``roofsim-dev`` test
environment, so this module has **never been run**).  It mirrors
``sglang_harness``: build the vLLM model from a HuggingFace ``config.json`` on
the meta device, replace attention with the
:mod:`roofsim.frontends.capture_ops` stub, and capture prefill / decode with
``capture_fx``.  Expect breakage on first contact with a real vLLM install --
the vLLM internals used here (``VllmConfig``, ``set_current_vllm_config``,
``Attention`` layer, ``get_model_architecture``) were written against the vLLM
public layout, not tested.  Every failure is reported by
``test_vllm_model_suite.py``, never silently skipped.

Rules: vLLM's own module classes (``vllm.model_executor.layers.*``) can be
mapped with ``module::`` registry rules exactly like the SGLang ones; none are
built in yet because no vLLM graph has been captured to derive them from.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

VLLM_CPU_ENV = {"CUDA_VISIBLE_DEVICES": "", "VLLM_TARGET_DEVICE": "cpu"}


def configure_environment() -> None:
    for key, value in VLLM_CPU_ENV.items():
        os.environ.setdefault(key, value)


def build_model(config: Mapping[str, Any]) -> tuple[Any, Any]:  # pragma: no cover - needs vllm
    """Construct the vLLM model on the meta device; returns ``(model, vllm_config)``."""
    import torch
    from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed import init_distributed_environment, initialize_model_parallel
    from vllm.model_executor.model_loader.utils import get_model_architecture

    tmp = tempfile.mkdtemp(prefix="roofsim-vllm-suite-")
    (Path(tmp) / "config.json").write_text(json.dumps(config), encoding="utf-8")
    model_config = ModelConfig(model=tmp, tokenizer=tmp, dtype="bfloat16", skip_tokenizer_init=True)
    vllm_config = VllmConfig(model_config=model_config)
    init_distributed_environment(world_size=1, rank=0, local_rank=0, backend="gloo",
                                 distributed_init_method=f"tcp://127.0.0.1:{21000 + os.getpid() % 20000}")
    initialize_model_parallel(1, 1)
    model_cls, _ = get_model_architecture(model_config)
    with set_current_vllm_config(vllm_config), torch.device("meta"):
        model = model_cls(vllm_config=vllm_config)
    model.requires_grad_(False)
    model.eval()
    return model, vllm_config


def parameter_bytes(model: Any) -> int:  # pragma: no cover - needs vllm
    seen: dict[Any, int] = {}
    for p in model.parameters():
        seen[(p.untyped_storage()._cdata, p.storage_offset(), tuple(p.shape))] = p.numel() * p.element_size()
    return sum(seen.values())


def _patch_attention(model: Any, kv_holder: dict[str, Any]) -> None:  # pragma: no cover - needs vllm
    """Route every ``vllm.attention.Attention`` layer through the capture stub."""
    from vllm.attention import Attention

    from roofsim.frontends import capture_ops

    for module in model.modules():
        if not isinstance(module, Attention):
            continue
        hq, hkv = module.num_heads, module.num_kv_heads
        dk = module.head_size
        dv = getattr(module, "head_size_v", dk)

        def forward(q: Any, k: Any, v: Any, *args: Any, _m: Any = module, _g=(hq, hkv, dk, dv), **kw: Any) -> Any:
            hq_, hkv_, dk_, dv_ = _g
            kind = capture_ops.classify_attention(hq_, hkv_, dk_, dv_)
            ctx = kv_holder["kv_context"]
            batch, context = ctx.shape
            k_cache = ctx.new_empty(batch, context, hkv_ * dk_, dtype=q.dtype)
            v_cache = None if kind == "mla" else ctx.new_empty(batch, context, hkv_ * dv_, dtype=q.dtype)
            return capture_ops.attention(q, k, v, k_cache, v_cache, num_q_heads=hq_, num_kv_heads=hkv_,
                                         head_dim=dk_, v_head_dim=dv_, attention_kind=kind,
                                         window_size=int(getattr(_m, "sliding_window", None) or -1))

        module.forward = forward


def capture_family(family: Mapping[str, Any], capture: Mapping[str, Any], *, model: Any = None,
                   fold_layers: bool = True) -> dict[str, Any]:  # pragma: no cover - needs vllm
    """Same contract as ``sglang_harness.capture_family``."""
    import torch
    from vllm.config import set_current_vllm_config
    from vllm.forward_context import set_forward_context

    from roofsim.frontends.fx_capture import capture_fx

    model, vllm_config = build_model(family["config"]) if model is None else model
    kv_holder: dict[str, Any] = {}
    _patch_attention(model, kv_holder)
    sizes = capture["example_sizes"]
    b, s, c = int(sizes["B"]), int(sizes["S_new"]), int(sizes["S_ctx"])
    dims = {k: {int(d): v for d, v in spec.items()} for k, spec in capture["dynamic_dims"].items()}

    class _Step(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.m = model

        def forward(self, input_ids: Any, positions: Any, kv_context: Any) -> Any:
            kv_holder["kv_context"] = kv_context
            batch, seq = input_ids.shape
            with set_forward_context(None, vllm_config):
                hidden = self.m(input_ids.reshape(-1), positions.reshape(-1))
            last = hidden.reshape(batch, seq, -1)[:, -1]
            return self.m.compute_logits(last)

    out: dict[str, Any] = {"model_class": type(model).__name__, "param_bytes": parameter_bytes(model), "phases": {}}
    step = _Step()
    with set_current_vllm_config(vllm_config):
        for phase in capture["phases"]:
            seq = 1 if phase == "decode" else s
            args = (torch.zeros(b, seq, dtype=torch.int64, device="meta"),
                    torch.zeros(b, seq, dtype=torch.int64, device="meta"),
                    torch.zeros(b, c, dtype=torch.int64, device="meta"))
            dyn = {"input_ids": dims["input_ids"], "positions": dims["input_ids"], "kv_context": dims["kv_context"]}
            kwargs = dict(graph_id=f"{family['id']}_{phase}", model_name=family["model_class"],
                          dynamic_shapes=dyn, trace_mode="export", source_frontend="torch_fx_fake",
                          fold_min_block_size=int(capture.get("fold_min_block_size", 4)))
            result = capture_fx(step, args, fold_layers=fold_layers, **kwargs)
            entry = {"graph": result.graph.to_dict(), "report": result.report.to_dict()}
            if fold_layers:
                entry["unfolded_graph"] = capture_fx(step, args, fold_layers=False, **kwargs).graph.to_dict()
            out["phases"][phase] = entry
    return out


__all__ = ["VLLM_CPU_ENV", "build_model", "capture_family", "configure_environment", "parameter_bytes"]
