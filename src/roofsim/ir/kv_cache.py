"""KV-cache declaration helpers shared by passes and the cost model.

Lives in the neutral ``roofsim.ir`` layer so ``roofsim.passes`` (Layer 1) can
identify cache-declaring attention without importing ``roofsim.cost``
(Layer 2).  ``roofsim.cost.roofline`` re-exports :func:`kv_cache_inputs`.
"""

from __future__ import annotations

from roofsim.ir.simgraph import SimNode, TensorMeta

__all__ = ["kv_cache_inputs"]


def kv_cache_inputs(node: SimNode) -> list[TensorMeta]:
    """KV-cache tensors declared on an attention node.

    ``attributes["kv_cache_inputs"]`` (list of input names) wins; otherwise any
    input with >= 3 dimensions is a KV cache (canonical ``[batch, seq, ...,
    feature]`` cache layout, while in-step activations are token-flattened
    ``[rows, feature]``).
    """
    names = node.attributes.get("kv_cache_inputs")
    if isinstance(names, (list, tuple)):
        wanted = {str(n) for n in names}
        return [t for t in node.inputs if t.name in wanted]
    return [t for t in node.inputs[1:] if len(t.shape) >= 3]
