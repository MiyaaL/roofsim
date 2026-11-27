"""Offline SGLang capture harness for the production model suite (Issue #34).

Builds an SGLang model from a HuggingFace ``config.json`` document (no weights,
``torch.device("meta")``), replaces the stateful attention backend with the
:mod:`roofsim.frontends.capture_ops` stub and captures one prefill and one
decode step with :func:`roofsim.frontends.fx_capture.capture_fx`.

Everything SGLang-specific lives here (tests only); ``src/roofsim`` stays
runtime-agnostic.  Must be imported **in a fresh process** after
:func:`configure_environment` -- SGLang reads its platform flags at import
time.  ``tests/model_suite/run_capture.py`` is the subprocess entry point.
"""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

#: Environment SGLang needs to build and run models on CPU / meta with the
#: pure-PyTorch reference kernels, and with no GPU visible.
SGLANG_CPU_ENV = {
    "CUDA_VISIBLE_DEVICES": "",
    "SGLANG_USE_CPU_ENGINE": "1",
    "TOKENIZERS_PARALLELISM": "false",
}


def configure_environment() -> None:
    for key, value in SGLANG_CPU_ENV.items():
        os.environ[key] = value


# --------------------------------------------------------------------------- #
# SGLang runtime bootstrap                                                    #
# --------------------------------------------------------------------------- #
_BOOTSTRAPPED: dict[str, Any] = {}


def bootstrap(port: int | None = None) -> None:
    """Single-rank (gloo) process group + published server args, once per process."""
    if _BOOTSTRAPPED:
        return
    from sglang.srt.distributed import (
        init_distributed_environment,
        initialize_model_parallel,
        parallel_state,
    )
    from sglang.srt.runtime_context import SpawnRanks, get_parallel, publish, reset_context
    from sglang.srt.server_args import ServerArgs

    port = port or 20000 + os.getpid() % 20000
    init_distributed_environment(
        backend="gloo", world_size=1, rank=0, local_rank=0,
        distributed_init_method=f"tcp://127.0.0.1:{port}",
    )
    reset_context()
    publish(ServerArgs(model_path="dummy", device="cpu", tp_size=1), role="test",
            ranks=SpawnRanks(world_rank=0))
    get_parallel().override_permanently(world_group=parallel_state._WORLD)
    initialize_model_parallel()
    import sglang.srt.models.registry  # noqa: F401  (lazy registry used by VLM wrappers)

    _BOOTSTRAPPED["ok"] = True


@contextlib.contextmanager
def _meta_autocast() -> Iterator[None]:
    """``torch.autocast(device_type="meta")`` is unsupported; map it to ``cpu``.

    Some model code opens ``torch.autocast(device_type=x.device.type,
    enabled=False)``; with meta tensors that raises before any op runs.
    """
    import torch

    original = torch.autocast.__init__

    def patched(self: Any, device_type: str, *args: Any, **kwargs: Any) -> None:
        original(self, "cpu" if device_type == "meta" else device_type, *args, **kwargs)

    torch.autocast.__init__ = patched  # type: ignore[method-assign]
    try:
        yield
    finally:
        torch.autocast.__init__ = original  # type: ignore[method-assign]


def build_model(config: Mapping[str, Any]) -> Any:
    """Construct the SGLang model for ``config`` on the meta device (no weights)."""
    import torch
    from sglang.kernels.fused_op import BaseFusedOp
    from sglang.srt.configs.load_config import LoadConfig
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.model_loader.loader import _initialize_model

    bootstrap()
    with tempfile.TemporaryDirectory(prefix="roofsim-model-suite-") as tmp:
        (Path(tmp) / "config.json").write_text(json.dumps(config), encoding="utf-8")
        model_config = ModelConfig(model_path=tmp, dtype="bfloat16", trust_remote_code=False)
        previous = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            with torch.device("meta"):
                model = _initialize_model(model_config, LoadConfig(load_format="dummy"), None)
        finally:
            torch.set_default_dtype(previous)
    # A few constructors build caches with an explicit ``device=`` (CPU); keep
    # the whole model on meta so FakeTensor tracing never mixes devices.
    model.to("meta")
    model.requires_grad_(False)
    model.eval()
    # MLA runtimes cache one latent vector per token (kv_lora_rank + rope dims),
    # whichever attention path (absorbed MLA or decompressed MHA) reads it.
    if getattr(getattr(model_config, "attention_arch", None), "name", "") == "MLA":
        model._roofsim_latent_kv_dim = int(model_config.kv_lora_rank) + int(model_config.qk_rope_head_dim)
    if hasattr(model, "post_load_weights"):  # what SGLang's dummy loader calls
        model.post_load_weights()
    # Route every fused op through its compile-safe pure-torch path.
    for module in model.modules():
        for obj in (module, getattr(module, "quant_method", None)):
            if isinstance(obj, BaseFusedOp):
                obj.enter_torch_compile(num_tokens=1)
    return model


def parameter_bytes(model: Any) -> int:
    """Bytes of every unique parameter storage of ``model``."""
    seen: dict[Any, int] = {}
    for p in model.parameters():
        seen[(p.untyped_storage()._cdata, p.storage_offset(), tuple(p.shape))] = p.numel() * p.element_size()
    return sum(seen.values())


# --------------------------------------------------------------------------- #
# Capture attention backend                                                   #
# --------------------------------------------------------------------------- #
class _KVPoolStub:
    dtype = None

    def set_kv_buffer(self, *args: Any, **kwargs: Any) -> None:
        return None

    def set_mla_kv_buffer(self, *args: Any, **kwargs: Any) -> None:
        return None


class CaptureAttentionBackend:
    """Stand-in for SGLang's ``AttentionBackend``: emits ``roofsim_capture::attention``.

    The KV cache is declared as ``[B, S_ctx, kv_heads * head_dim]`` tensors whose
    batch / context sizes come from the ``kv_context`` model input, so they are
    symbolic in the captured graph.
    """

    prefill_attention_backend_str = "torch_native"
    decode_attention_backend_str = "torch_native"

    def __init__(self, latent_kv_dim: int | None = None) -> None:
        import torch

        self.latent_kv_dim = latent_kv_dim
        self.kv_context: Any = None
        self.token_to_kv_pool = _KVPoolStub()
        self.token_to_kv_pool.dtype = torch.float32

    def forward(self, q: Any, k: Any, v: Any, layer: Any, forward_batch: Any,
                save_kv_cache: bool = True, **kwargs: Any) -> Any:
        import torch

        from roofsim.frontends import capture_ops

        tokens = q.shape[0]
        hq, hkv = layer.tp_q_head_num, layer.tp_k_head_num
        dk, dv = layer.qk_head_dim, layer.v_head_dim
        q_rope, k_rope = kwargs.get("q_rope"), kwargs.get("k_rope")
        if q_rope is not None:  # absorbed MLA: rope part passed separately
            q = torch.cat([q.reshape(tokens, hq, -1), q_rope.reshape(tokens, hq, -1)], -1)
            k = torch.cat([k.reshape(tokens, hkv, -1), k_rope.reshape(tokens, hkv, -1)], -1)
        kind = capture_ops.classify_attention(hq, hkv, dk, dv)
        batch, context = self.kv_context.shape
        if self.latent_kv_dim is not None:  # MLA model: one latent cache, any attention path
            k_cache = self.kv_context.new_empty(batch, context, self.latent_kv_dim, dtype=q.dtype)
            v_cache = None
        else:
            k_cache = self.kv_context.new_empty(batch, context, hkv * dk, dtype=q.dtype)
            v_cache = None if kind == "mla" else self.kv_context.new_empty(batch, context, hkv * dv, dtype=q.dtype)
        return capture_ops.attention(
            q, k, None if kind == "mla" else v, k_cache, v_cache,
            num_q_heads=hq, num_kv_heads=hkv, head_dim=dk, v_head_dim=dv,
            attention_kind=kind, window_size=int(getattr(layer, "sliding_window_size", -1) or -1),
        )


def _new_forward_batch(mode: str, input_ids: Any, batch: int, seq: int) -> Any:
    from sglang.srt.model_executor.forward_batch_info import (
        CaptureHiddenMode,
        ForwardBatch,
        ForwardMode,
    )

    fb = ForwardBatch(
        forward_mode=ForwardMode.DECODE if mode == "decode" else ForwardMode.EXTEND,
        batch_size=batch, input_ids=input_ids, req_pool_indices=None, seq_lens=None,
        out_cache_loc=None, seq_lens_sum=0,
        extend_prefix_lens_cpu=[0], extend_seq_lens_cpu=[seq], extend_logprob_start_lens_cpu=[seq],
    )
    fb.capture_hidden_mode = CaptureHiddenMode.NULL
    return fb


def _language_parts(model: Any) -> tuple[Any, Any, Any]:
    """(decoder ``model`` module, lm_head, logits_processor) of a CausalLM or VLM wrapper."""
    lm = getattr(model, "language_model", None)
    owner = lm if lm is not None and hasattr(lm, "model") else model
    return owner.model, owner.lm_head, owner.logits_processor


def _image_features(model: Any, pixel_values: Any) -> Any:
    """Vision tower + projector -> ``[image_tokens, hidden]`` (one image)."""
    tower = getattr(model, "vision_tower", None)
    projector = getattr(model, "multi_modal_projector", None)
    if tower is None or projector is None:
        raise NotImplementedError(f"{type(model).__name__}: no vision_tower / multi_modal_projector")
    return projector(tower(pixel_values=pixel_values)).flatten(0, 1)


def make_step_module(model: Any, mode: str, *, with_image: bool = False) -> Any:
    """``nn.Module`` running one ``mode`` step: ``(input_ids, positions, kv_context[, pixels]) -> logits``.

    ``input_ids`` / ``positions`` are ``[B, S_new]``; ``kv_context`` is a
    ``[B, S_ctx]`` placeholder whose sizes define the declared KV cache.  For
    VLMs in prefill the image tokens are prepended to the flattened prompt.
    """
    import torch
    from sglang.srt.model_executor.forward_context import ForwardContext, set_forward_context

    decoder, lm_head, logits_processor = _language_parts(model)
    backend = CaptureAttentionBackend(getattr(model, "_roofsim_latent_kv_dim", None))

    class _Step(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.m = model

        def _run(self, input_ids: Any, positions: Any, kv_context: Any, pixel_values: Any) -> Any:
            backend.kv_context = kv_context
            batch, seq = input_ids.shape
            ids, pos = input_ids.reshape(-1), positions.reshape(-1)
            fb = _new_forward_batch(mode, ids, batch, seq)
            previous = set_forward_context(ForwardContext(attn_backend=backend))
            try:
                if pixel_values is None:
                    hidden = decoder(ids, pos, fb)
                else:
                    image = _image_features(self.m, pixel_values)
                    text = decoder.embed_tokens(ids)
                    embeds = torch.cat([image.to(text.dtype), text], 0)
                    all_pos = torch.cat([pos.new_zeros(image.shape[0]), pos])
                    hidden = decoder(None, all_pos, fb, input_embeds=embeds)
                if isinstance(hidden, tuple):
                    hidden = hidden[0]
                # Logits for the last position of each sequence (what sampling consumes).
                last = hidden[-batch * seq :].reshape(batch, seq, -1)[:, -1]
                decode_fb = _new_forward_batch("decode", ids, batch, 1)
                return logits_processor(ids, last, lm_head, decode_fb).next_token_logits
            finally:
                set_forward_context(previous)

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
    """Capture every phase of ``family``; returns JSON-able results.

    ``{"model_class", "param_bytes", "phases": {phase: {"graph", "report",
    "unfolded_graph"}}}``.  ``unfolded_graph`` (only when ``fold_layers``) is
    the same capture without layer folding, for folded/unfolded parity checks.
    """
    import torch

    from roofsim.frontends.fx_capture import capture_fx

    if model is None:
        model = build_model(family["config"])
    sizes = capture["example_sizes"]
    b, s, c = int(sizes["B"]), int(sizes["S_new"]), int(sizes["S_ctx"])
    dims = {k: {int(d): v for d, v in spec.items()} for k, spec in capture["dynamic_dims"].items()}
    image_shape = (family.get("inputs") or {}).get("pixel_values")
    out: dict[str, Any] = {
        "model_class": type(model).__name__,
        "param_bytes": parameter_bytes(model),
        "phases": {},
    }
    with _meta_autocast():
        for phase in capture["phases"]:
            with_image = image_shape is not None and phase == "prefill"
            step = make_step_module(model, "decode" if phase == "decode" else "prefill", with_image=with_image)
            args = [
                torch.zeros(b, s, dtype=torch.int64, device="meta"),
                torch.zeros(b, s, dtype=torch.int64, device="meta"),
                torch.zeros(b, c, dtype=torch.int64, device="meta"),
            ]
            dyn: dict[str, Any] = {"input_ids": dims["input_ids"], "positions": dims["input_ids"],
                                   "kv_context": dims["kv_context"]}
            if with_image:
                args.append(torch.zeros(*image_shape, dtype=torch.bfloat16, device="meta"))
                dyn["pixel_values"] = None
            # Warm-up forward (eager, meta): some layers finish lazy initialisation
            # on their first call (as in SGLang's own warm-up run), which must not
            # happen half-way through a trace.
            with torch.no_grad():
                step(*args)
            graph_id = f"{family['id']}_{phase}"
            kwargs = dict(graph_id=graph_id, model_name=family["model_class"], dynamic_shapes=dyn,
                          trace_mode="export", fold_min_block_size=int(capture.get("fold_min_block_size", 4)))
            result = capture_fx(step, tuple(args), fold_layers=fold_layers, **kwargs)
            entry = {"graph": result.graph.to_dict(), "report": result.report.to_dict()}
            if fold_layers:
                flat = capture_fx(step, tuple(args), fold_layers=False, **kwargs)
                entry["unfolded_graph"] = flat.graph.to_dict()
            out["phases"][phase] = entry
    return out


__all__ = [
    "SGLANG_CPU_ENV",
    "CaptureAttentionBackend",
    "bootstrap",
    "build_model",
    "capture_family",
    "configure_environment",
    "make_step_module",
    "parameter_bytes",
]
