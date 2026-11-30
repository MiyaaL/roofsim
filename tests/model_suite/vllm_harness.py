"""Offline vLLM capture harness for the production model suite (Issues #34, #58).

Mirrors ``sglang_harness``.  The model is built from a HuggingFace
``config.json`` through **vLLM's own loader** (``initialize_model`` inside
``set_current_vllm_config``) on the meta device with no weights and no GPU.
It runs on vLLM's CPU platform (``VLLM_TARGET_DEVICE=cpu``) with every
``CustomOp`` on its pure-PyTorch ``forward_native`` path
(``CompilationConfig(custom_ops=["none"])``), and captures one prefill and
one decode step with :func:`roofsim.frontends.fx_capture.capture_fx`.

Only the runtime kernels that cannot run offline are replaced, at vLLM's own
kernel boundary, by :mod:`roofsim.frontends.capture_ops` stubs:

* attention: ``Attention.forward`` and the kernel part of ``MLAAttention``.
  For MLA, vLLM's own decompression (``kv_b_proj``) is kept in prefill, and so
  is the absorption (``W_UK_T`` / ``W_UV`` BMMs, ``_prepare_mqa_query`` /
  ``_v_up_proj``) in decode;
* MoE: ``router.select_experts`` (native top-k kernels) and
  ``routed_experts.forward_modular`` (fused expert kernels).  The gate GEMM,
  shared experts, routed scaling and reduction stay vLLM code;
* the CPU GEMM dispatcher: ``layer.cpu_linear`` is set to
  ``torch.nn.functional.linear``, which is vLLM's own CPU fallback.  The
  packed oneDNN / sgl-kernel paths need native ``_C`` CPU kernels that the
  CUDA wheel does not ship.

Everything vLLM-specific lives here (tests only); ``src/roofsim`` stays
runtime-agnostic.  Must run in a fresh process after
:func:`configure_environment` (vLLM picks its platform at import time);
``tests/model_suite/run_capture.py`` is the subprocess entry point.
"""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

#: CPU platform, no GPU visible, quiet logs.
VLLM_CPU_ENV = {
    "CUDA_VISIBLE_DEVICES": "",
    "VLLM_TARGET_DEVICE": "cpu",
    "VLLM_LOGGING_LEVEL": "WARNING",
    "TOKENIZERS_PARALLELISM": "false",
}


def configure_environment() -> None:
    for key, value in VLLM_CPU_ENV.items():
        os.environ[key] = value


_BOOTSTRAPPED: dict[str, Any] = {}


def _bootstrap(vllm_config: Any) -> None:
    """Single-rank gloo process group + model-parallel groups, once per process."""
    if _BOOTSTRAPPED:
        return
    from vllm.distributed import init_distributed_environment, initialize_model_parallel

    port = 21000 + os.getpid() % 20000
    init_distributed_environment(world_size=1, rank=0, local_rank=0, backend="gloo",
                                 distributed_init_method=f"tcp://127.0.0.1:{port}")
    initialize_model_parallel(1, 1)
    _BOOTSTRAPPED["ok"] = True


def make_vllm_config(config: Mapping[str, Any]) -> Any:
    """``VllmConfig`` for an offline capture of the HF ``config``.

    MLA models get vLLM's reference ``CPU_MLA`` backend: the CPU platform
    otherwise prefers ``AMX_MLA`` on AMX hosts, whose load-time weight packing
    needs native CPU kernels and would make the capture host-dependent.
    """
    from vllm.config import AttentionConfig, CompilationConfig, LoadConfig, ModelConfig, VllmConfig
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    tmp = tempfile.mkdtemp(prefix="roofsim-vllm-suite-")
    (Path(tmp) / "config.json").write_text(json.dumps(config), encoding="utf-8")
    model_config = ModelConfig(model=tmp, tokenizer=tmp, dtype="bfloat16", skip_tokenizer_init=True,
                               enforce_eager=True, trust_remote_code=False)
    attention = AttentionConfig(backend=AttentionBackendEnum.CPU_MLA if model_config.use_mla else None)
    return VllmConfig(model_config=model_config, load_config=LoadConfig(load_format="dummy"),
                      compilation_config=CompilationConfig(custom_ops=["none"]), attention_config=attention)


def build_model(config: Mapping[str, Any]) -> tuple[Any, Any]:
    """Construct the vLLM model on the meta device; returns ``(model, vllm_config)``."""
    import torch
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.layers.attention.mla_attention import MLAAttention
    from vllm.model_executor.model_loader.utils import initialize_model
    from vllm.utils.torch_utils import set_default_torch_dtype

    vllm_config = make_vllm_config(config)
    with set_current_vllm_config(vllm_config):
        _bootstrap(vllm_config)
        with set_default_torch_dtype(torch.bfloat16), torch.device("meta"):
            model = initialize_model(vllm_config)
        for module in model.modules():
            # vLLM's CPU fallback GEMM (the packed paths need native CPU kernels).
            if hasattr(module, "quant_method") and hasattr(module, "weight"):
                module.cpu_linear = torch.nn.functional.linear
            # What the dummy loader's post-load pass does for MLA: derive the
            # absorbed W_UK_T / W_UV from kv_b_proj (read by decode).
            if isinstance(module, MLAAttention):
                with torch.device("meta"):
                    module.process_weights_after_loading()
    model.requires_grad_(False)
    model.eval()
    return model, vllm_config


def parameter_bytes(model: Any) -> int:
    """Bytes of every unique parameter storage of ``model``."""
    seen: dict[Any, int] = {}
    for p in model.parameters():
        seen[(p.untyped_storage()._cdata, p.storage_offset(), tuple(p.shape))] = p.numel() * p.element_size()
    return sum(seen.values())


# --------------------------------------------------------------------------- #
# Kernel-boundary capture stubs                                               #
# --------------------------------------------------------------------------- #
class _StepState:
    """Per-step inputs the stubs read: ``kv_context`` (``[B, S_ctx]``) and the phase."""

    kv_context: Any = None
    mode: str = "prefill"

    def cache(self, width: int, dtype: Any) -> Any:
        batch, context = self.kv_context.shape
        return self.kv_context.new_empty(batch, context, width, dtype=dtype)


def _attention_forward(layer: Any, state: _StepState) -> Any:
    from roofsim.frontends import capture_ops

    hq, hkv, dk = int(layer.num_heads), int(layer.num_kv_heads), int(layer.head_size)
    dv = int(getattr(layer, "head_size_v", dk) or dk)
    window = int(getattr(layer, "sliding_window", None) or -1)

    def forward(query: Any, key: Any, value: Any, output_shape: Any = None, output_dtype: Any = None) -> Any:
        kind = capture_ops.classify_attention(hq, hkv, dk, dv)
        k_cache = state.cache(hkv * dk, query.dtype)
        v_cache = state.cache(hkv * dv, query.dtype)
        out = capture_ops.attention(query, key, value, k_cache, v_cache, num_q_heads=hq, num_kv_heads=hkv,
                                    head_dim=dk, v_head_dim=dv, attention_kind=kind, window_size=window)
        return out.reshape(-1, hq * dv)

    return forward


def _mla_forward(layer: Any, state: _StepState) -> Any:
    """``MLAAttention.forward`` with only the attention kernel stubbed.

    The KV cache is the latent ``[B, S_ctx, kv_lora_rank + rope]`` in both
    phases.  Prefill runs vLLM's MHA path (``kv_b_proj`` decompression),
    decode runs the absorbed MQA path (``W_UK_T`` before and ``W_UV`` after the
    kernel).
    """
    import torch

    from roofsim.frontends import capture_ops

    heads, rank, rope = int(layer.num_heads), int(layer.kv_lora_rank), int(layer.qk_rope_head_dim)
    nope, v_dim = int(layer.qk_nope_head_dim), int(layer.v_head_dim)

    def forward(q: Any, kv_c_normed: Any, k_pe: Any, output_shape: Any = None, **_: Any) -> Any:
        latent = state.cache(rank + rope, q.dtype)
        k_pe = k_pe.reshape(-1, 1, rope)
        if state.mode == "decode":
            ql_nope, q_pe = layer._prepare_mqa_query(q, False)
            mqa_q = torch.cat([ql_nope, q_pe], dim=-1)
            mqa_k = torch.cat([kv_c_normed.reshape(-1, 1, rank), k_pe], dim=-1)
            attn = capture_ops.attention(mqa_q, mqa_k, None, latent, None, num_q_heads=heads, num_kv_heads=1,
                                         head_dim=rank + rope, v_head_dim=rank, attention_kind="mla")
            out = attn.new_empty(attn.shape[0], heads * v_dim)
            layer._v_up_proj(attn, out)
            return out
        kv_nope = layer.kv_b_proj(kv_c_normed)[0].view(-1, heads, nope + v_dim)
        k_nope, v = kv_nope.split([nope, v_dim], dim=-1)
        k = torch.cat([k_nope, k_pe.expand(-1, heads, -1)], dim=-1)
        return capture_ops.attention(q, k, v, latent, None, num_q_heads=heads, num_kv_heads=heads,
                                     head_dim=nope + rope, v_head_dim=v_dim, attention_kind="mha")

    return forward


def _router_forward(router: Any) -> Any:
    from roofsim.frontends import capture_ops

    top_k = int(router.top_k)
    bias = getattr(router, "e_score_correction_bias", None)

    def select_experts(hidden_states: Any, router_logits: Any, *args: Any, **kwargs: Any) -> tuple[Any, Any]:
        return capture_ops.moe_router(router_logits, top_k=top_k, correction_bias=bias)

    return select_experts


def _experts_forward(experts: Any) -> Any:
    from roofsim.frontends import capture_ops

    def forward_modular(x: Any, topk_weights: Any, topk_ids: Any, *args: Any, **kwargs: Any) -> Any:
        return capture_ops.moe_experts(x, topk_weights, topk_ids, experts.w13_weight, experts.w2_weight,
                                       w13_bias=getattr(experts, "w13_bias", None),
                                       w2_bias=getattr(experts, "w2_bias", None))

    return forward_modular


def install_capture_stubs(model: Any, state: _StepState) -> dict[str, int]:
    """Patch every attention / MoE layer of ``model``; returns per-kind counts."""
    from vllm.model_executor.layers.attention.attention import Attention
    from vllm.model_executor.layers.attention.mla_attention import MLAAttention
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

    counts = {"attention": 0, "mla": 0, "moe": 0}
    for module in model.modules():
        if isinstance(module, MLAAttention):
            module.forward = _mla_forward(module, state)
            counts["mla"] += 1
        elif isinstance(module, Attention):
            module.forward = _attention_forward(module, state)
            counts["attention"] += 1
        elif isinstance(module, MoERunner):
            if module.routed_experts.quant_method.is_monolithic:
                raise NotImplementedError(f"{type(module.routed_experts.quant_method).__name__}: monolithic MoE")
            module.router.select_experts = _router_forward(module.router)
            module.routed_experts.forward_modular = _experts_forward(module.routed_experts)
            counts["moe"] += 1
    return counts


@contextlib.contextmanager
def _meta_autocast() -> Iterator[None]:
    """``torch.autocast(device_type="meta")`` is unsupported; map it to ``cpu``."""
    import torch

    original = torch.autocast.__init__

    def patched(self: Any, device_type: str, *args: Any, **kwargs: Any) -> None:
        original(self, "cpu" if device_type == "meta" else device_type, *args, **kwargs)

    torch.autocast.__init__ = patched  # type: ignore[method-assign]
    try:
        yield
    finally:
        torch.autocast.__init__ = original  # type: ignore[method-assign]


@contextlib.contextmanager
def _traced_data_reads() -> Iterator[None]:
    """Make ``tensor.data`` reads a traced ``detach()`` while capturing.

    vLLM layers pass ``self.weight.data`` to their kernels (e.g.
    ``RMSNorm.forward_native``).  ``.data`` is invisible to ``torch.export``,
    which then lifts the parameter as an untraceable fake constant; ``detach``
    is the same read but traced, so the weight stays a parameter.  Writes keep
    the original setter.
    """
    import torch

    original = torch._C.TensorBase.data
    torch.Tensor.data = property(lambda t: t.detach(), original.__set__)  # type: ignore[assignment]
    try:
        yield
    finally:
        del torch.Tensor.data


# --------------------------------------------------------------------------- #
# Step module                                                                 #
# --------------------------------------------------------------------------- #
def _image_features(model: Any, pixel_values: Any) -> Any:
    """Vision tower + projector -> ``[image_tokens, hidden]`` (one image)."""
    tower = getattr(model, "vision_tower", None)
    projector = getattr(model, "multi_modal_projector", None)
    if tower is None or projector is None:
        raise NotImplementedError(f"{type(model).__name__}: no vision_tower / multi_modal_projector")
    return projector(tower(pixel_values)).flatten(0, 1)


def make_step_module(model: Any, vllm_config: Any, state: _StepState, mode: str, *, with_image: bool = False) -> Any:
    """``nn.Module`` running one step: ``(input_ids, positions, kv_context[, pixels]) -> logits``."""
    import torch
    from vllm.forward_context import set_forward_context

    class _Step(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.m = model

        def _run(self, input_ids: Any, positions: Any, kv_context: Any, pixel_values: Any) -> Any:
            state.kv_context, state.mode = kv_context, mode
            batch, seq = input_ids.shape
            ids, pos = input_ids.reshape(-1), positions.reshape(-1)
            with set_forward_context(None, vllm_config):
                if pixel_values is None:
                    hidden = self.m(input_ids=ids, positions=pos)
                else:
                    image = _image_features(self.m, pixel_values)
                    text = self.m.embed_input_ids(ids)
                    embeds = torch.cat([image.to(text.dtype), text], 0)
                    all_pos = torch.cat([pos.new_zeros(image.shape[0]), pos])
                    hidden = self.m(input_ids=None, positions=all_pos, inputs_embeds=embeds)
                if isinstance(hidden, tuple):
                    hidden = hidden[0]
                # Logits for the last position of each sequence (what sampling consumes).
                last = hidden[-batch * seq:].reshape(batch, seq, -1)[:, -1]
                return self.m.compute_logits(last)

    if with_image:
        class _StepImage(_Step):
            def forward(self, input_ids: Any, positions: Any, kv_context: Any, pixel_values: Any) -> Any:
                return self._run(input_ids, positions, kv_context, pixel_values)

        return _StepImage()

    class _StepText(_Step):
        def forward(self, input_ids: Any, positions: Any, kv_context: Any) -> Any:
            return self._run(input_ids, positions, kv_context, None)

    return _StepText()


# --------------------------------------------------------------------------- #
# Capture                                                                     #
# --------------------------------------------------------------------------- #
def capture_family(
    family: Mapping[str, Any],
    capture: Mapping[str, Any],
    *,
    model: Any = None,
    fold_layers: bool = True,
) -> dict[str, Any]:
    """Same contract as ``sglang_harness.capture_family``."""
    import torch
    from vllm.config import set_current_vllm_config
    from vllm.ir.op import enable_torch_wrap

    from roofsim.frontends.fx_capture import capture_fx

    model, vllm_config = build_model(family["config"]) if model is None else model
    state = _StepState()
    install_capture_stubs(model, state)
    sizes = capture["example_sizes"]
    b, s, c = int(sizes["B"]), int(sizes["S_new"]), int(sizes["S_ctx"])
    dims = {k: {int(d): v for d, v in spec.items()} for k, spec in capture["dynamic_dims"].items()}
    image_shape = (family.get("inputs") or {}).get("pixel_values")
    out: dict[str, Any] = {"model_class": type(model).__name__, "param_bytes": parameter_bytes(model), "phases": {}}
    # ``enable_torch_wrap(False)``: vLLM IR ops (``vllm_ir::rms_norm``, ...) dispatch to
    # their native PyTorch implementation instead of an opaque torch custom op, so
    # module scopes can peel the fused residual add (vLLM's non-Inductor mode).
    with (set_current_vllm_config(vllm_config), enable_torch_wrap(False), _meta_autocast(),
          _traced_data_reads()):
        for phase in capture["phases"]:
            with_image = image_shape is not None and phase == "prefill"
            step = make_step_module(model, vllm_config, state, "decode" if phase == "decode" else "prefill",
                                    with_image=with_image)
            args = [torch.zeros(b, s, dtype=torch.int64, device="meta"),
                    torch.zeros(b, s, dtype=torch.int64, device="meta"),
                    torch.zeros(b, c, dtype=torch.int64, device="meta")]
            dyn: dict[str, Any] = {"input_ids": dims["input_ids"], "positions": dims["input_ids"],
                                   "kv_context": dims["kv_context"]}
            if with_image:
                args.append(torch.zeros(*image_shape, dtype=torch.bfloat16, device="meta"))
                dyn["pixel_values"] = None
            with torch.no_grad():  # eager warm-up: lazy initialisation must not happen mid-trace
                step(*args)
            kwargs = dict(graph_id=f"{family['id']}_{phase}", model_name=family["model_class"], dynamic_shapes=dyn,
                          trace_mode="export", fold_min_block_size=int(capture.get("fold_min_block_size", 4)))
            result = capture_fx(step, tuple(args), fold_layers=fold_layers, **kwargs)
            entry = {"graph": result.graph.to_dict(), "report": result.report.to_dict()}
            if fold_layers:
                entry["unfolded_graph"] = capture_fx(step, tuple(args), fold_layers=False, **kwargs).graph.to_dict()
            out["phases"][phase] = entry
    return out


__all__ = [
    "VLLM_CPU_ENV",
    "build_model",
    "capture_family",
    "configure_environment",
    "install_capture_stubs",
    "make_step_module",
    "make_vllm_config",
    "parameter_bytes",
]
