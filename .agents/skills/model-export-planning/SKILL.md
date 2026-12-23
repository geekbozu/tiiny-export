---
name: model-export-planning
description: Plan tiiny_export model exports by architecture type on the native Craft pipeline. Use when starting or refactoring an exporter; splitting runtime, CPU ONNX, and native Craft NPU components; designing CraftBuildGroup bundles, 64-aligned buckets, tiling, precision config, tensor assets, and runtime config.json contracts.
---

# Model Export Planning

Design the component split, bucket/tiling strategy, weight bindings, and runtime ABI before writing exporter code.

## Companion Skills (Load Alongside Planning)

- [xh2-hardware-and-ops](../xh2-hardware-and-ops/SKILL.md) — confirm native `tiiny_craft` op support, 64-element alignment, and 4 MiB/tile SM constraints before locking shapes.
- [exporter-porting-style](../exporter-porting-style/SKILL.md) — enforce R1–R8 layout, `.safetensors` asset rules, and minimal `config.json` contracts.
- [xh2-precision-tuning](../xh2-precision-tuning/SKILL.md) — keep default W4/W8 + SEFP8 + HMFP8 unless end-to-end ASIC evidence justifies targeted overrides.

## Planning Workflow

1. **Verify upstream source**: run or inspect the HF/native demo to lock down exact inputs, shapes, masks, RoPE, and outputs.
2. **Classify & split components**: partition into `runtime`, `craft` (NPU), and optional `cpu_onnx` helpers.
3. **Design buckets, capacities & tiling**: choose 64-aligned sequence/channel buckets or dynamic-capacity windows (`active_tokens`); tile spatial/audio activations when intermediates strain the 4 MiB/tile SM budget.
4. **Design `CraftBuildGroup` bundles**: group components that share physical `weights.bin` pools while keeping each group's `params`, `checkpoint_configs`, and resolver dirs strictly isolated.
5. **Plan weight bindings & assets**: map `CraftWeightResolver` / `TensorTransform` rules and declare row-lookup tables (e.g., `token_embedding.safetensors`) via `AssetSpec`.
6. **Plan quantization**: define per-component defaults and `--quant-groups` names (`attention`, `ffn`/`mlp`, `moe`, `lmhead`, etc.).
7. **Specify `config.json` & verification**: list only runtime-consumed keys and define the Tier 1 (`craft.Session`) → Tier 2 (XH2 ASIC) verification plan ([export-debugging](../export-debugging/SKILL.md)).

## Runtime vs Native Craft vs CPU ONNX Split

| Owner | What Belongs Here |
|---|---|
| **`runtime`** | Tokenization, prompt/image preprocessing, sampling loop, request branching, integer embedding/timestep lookup (pass float tensors into graph), additive float mask construction, KV/state offset bookkeeping, tiling window slicing/stitching, `arange`/`nonzero`, and large unavoidable `Gather`/`Scatter` boundaries when ASIC benchmarks show `NPU -> host Gather/Scatter -> NPU` is faster. |
| **`craft` (NPU)** | Static/bucketed compute: Linear/MLP/MoE blocks, `FlashAttention` / `static_attention`, `KVCache` in-place updates, `Conv2d`/VAE/codec cores, `RMSNorm`/`LayerNorm`, `RoPE` (with baked tables), SSM/GDR/RNN scans, last-token gather + LM head. |
| **`cpu_onnx`** | Lightweight CPU-owned helpers/postprocessors whose operators intentionally run on CPU (must stay free of `xhquant`). |

## Architecture Decision Matrix

| Architecture | Typical Craft / Asset Split |
|---|---|
| **Dense / MoE LLM** | `llm` Craft bundle (prefill + decode buckets sharing `weights.bin`; last-token gather before final FFN/LM head; fused `MoeBlock`/`MoeBlockOss` where `H >= 256`) + `token_embedding.safetensors` + tokenizer. |
| **Hybrid SSM / GDR LLM** | `llm` Craft bundle with explicit loop-carried KV + recurrent state ports (`Mamba*` / `GDR*`) and shared cache contracts. |
| **VLM / OCR** | Dynamic/bucketed `vision_encoder` Craft bundle (`vision_ports_path`) + `llm` Craft bundle (+ optional `cpu_onnx` helpers when declared). |
| **Embedding / Reranker** | Bidirectional Craft backbone (`text_encoder` or `llm`); rerankers gather last-token hidden state and prune output head classes before projection. |
| **Image Gen (DiT + VAE)** | Separate `text_encoder`, `transformer` (buckets rounded to 64/32 multiples, `preferred_static_attention_config`), and `vae` Craft build groups (with runtime tiling for high-res VAE). |
| **TTS / Audio Codec** | Separate `talker` / `predictor` / `denoiser` / `codec` Craft bundles; fold reciprocal Q/K or AdaLN range scaling in `CraftWeightResolver`; tile long audio codec frames. |

## Detailed Docs

- [Export Planning](../../../docs/exporter/planning.md) — full [Architecture Decision Tree](../../../docs/exporter/planning.md#architecture-decision-tree), [Tiling](../../../docs/exporter/planning.md#tiling), and [Export Plan Template](../../../docs/exporter/planning.md#export-plan-template).
- [Exporter Architecture](../../../docs/exporter/architecture.md) and [Native Craft Backend](../../../docs/exporter/craft.md).

- [Porting an LLM family to XH2 playbook](../../../docs/models/llm/porting-playbook.md) — decode-bandwidth ceiling, draft/sampling patterns, and porting checklist from prior porting work and the long-context runtime lessons.
