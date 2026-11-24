# Structural Model Coverage Matrix (`tests/fixtures/models/`)

Owned by **Agent B (QA / Test Runner)** under Milestone **M2-04**.

Instead of overfitting RoofSim to a single large production model, this directory holds lightweight, structurally complete reference models (small layer counts / hidden dims) covering the core building blocks across **vLLM** and **SGLang**:

1. **Mini Dense GQA** (`mini_dense_gqa`): RMSNorm + RoPE + QKV + GQA + SwiGLU + LM Head + TP AllReduce.
2. **Mini Sparse MoE** (`mini_sparse_moe`): Top-K Router + Routed Experts + Shared Experts + EP AllToAll / MegaMoE vs DeepEP presets.
3. **Mini MLA & Sparse/Hybrid Attention** (`mini_mla_sparse`): Low-rank KV compression + absorbed Q + sparse indexer / SWA hybrid layers.
4. **Mini Multimodal VLM** (`mini_vlm`): Vision Encoder (ViT) + Projector + LLM Backbone (multi-stage heterogeneous graph).
