---
name: export-debugging
description: Diagnose tiiny_export Craft compilation, weight binding, port/cache ABI, and numerical bugs using ASIC-first verification. Use when hitting tiiny_ir/MLIR lowering errors, CraftWeightResolver mismatches, ports.json or KV/state errors, shape mismatches, NaN/Inf, quantization drops, or when deciding how to verify compiled operators/models on XH2 ASIC instead of the slow ISIM simulator.
---

# Export Debugging and ASIC-First Verification

Isolate the first failing boundary (`PyTorch HF Ref -> craft.Session -> Craft Compile -> XH2 ASIC`) using the smallest reproducing check, and **run compiled graphs directly on XH2 ASIC** rather than wasting minutes or hours in the ISIM simulator.

## Hard Verification Rule: ASIC First, Never Default to Slow Simulator (ISIM)

| Tier | Tool | Speed | What It Proves & When to Use |
|---|---|---|---|
| **Tier 1** | `craft.Session` (CPU/CUDA PyTorch reference) | **Seconds** | Always run first for topology, shapes, masks, RoPE, and `CraftWeightResolver` bindings. Does **not** emulate SSFP/SEFP quantization or stateful host-writeback on `KVCache`/Mamba/GDR. |
| **Tier 2 (DEFAULT)** | **Direct XH2 ASIC** (`tiiny_runtime` / `tiiny_example` `CraftSession`) | **Fastest real hardware check** | **Mandatory default** for iterative op/graph edits, quantized numerics, stateful KV/SSM caches, and real latency. Runs in seconds on real silicon. |
| **Tier 3 (RESTRICTED)** | ISIM simulator | **Very slow (minutes–hours)** | **FORBIDDEN** for routine iteration, regression checks, or accuracy validation when XH2 ASIC is accessible. Allowed **only** if no ASIC exists anywhere, or an ASIC hang/crash requires simulator-only macro/RV traces on a **minimal 1-op reproducer**. |

Check local ASIC availability first (`/dev/xh2a_ipu*`, `hm_smi`, or `tiiny_runtime.is_device_present()`). See [Verification Ladder & ASIC Execution](references/verification-ladder.md).
Before trusting a model after weight-format changes, also verify that the prompt
template/token IDs and sampling settings match the reference oracle, and include
rare-token/open-ended prompts (not only math or repetitive text): a naive W4/W8
quantization mismatch can pass hidden/argmax parity against a self-oracle while failing
real text quality. See [the porting playbook](../../../docs/models/llm/porting-playbook.md)
and [xh2-precision-tuning](../xh2-precision-tuning/SKILL.md).

Before writing a custom HDPL kernel or a new MoE/offload path, read the **Toolchain, HDPL, and Host Offload** section in [xh2-hardware-and-ops](../xh2-hardware-and-ops/SKILL.md): the compiler already exposes `xh2.moe_loop` (expert grouping) and built-in host offload (`--moe-offload`, `offloaded_weight_indices`, `HmirMoeLoopRuntime.h`), and the local toolchain headers/binaries are under `~/.cache/tiiny-export-toolchain/<hash>/`. Re-measuring basic latent facts (e.g. that RVV int4 GEMV is slower than TE, or that batched MoE already groups duplicate experts) wastes a full iteration; check the skill first.

### Mandatory batch-causality gate

Before trusting any graph/bucket with `sequence_length > 1` (prefill, verify,
MTP prime, or draft block), run the XH2 row-causality probe in the
[Iteration and Batch-Causality Runbook](../../../docs/exporter/iteration-runbook.md):
hold row 0 and prefix state fixed, perturb row 1/future rows for each input
role (Q/K/V, value/k_cumdecay, gates, routing), and require `maxdiff == 0.0`
on row 0 and prefix states against a deterministic CPU oracle. CPU/Craft
`Session` parity alone does not prove XH2 causal independence: `G32E8` shared
exponents on `FlashAttention` V (`axis=2`), `GDRChunkScan` value paths, and
`MatMul` right-operand 64-row K groups can couple future token rows. Also remember HMCC's direct-root `MoeBlock` codegen
segfault workaround (`mul(..., 2.0)` consumer) before diagnosing a probe
compile crash.

## Symptom Routing

| Symptom | First Check | Owning Guide / Skill |
|---|---|---|
| Lowering error, unsupported op, or weight-group reshape crash | Check `latest/status.json` & `<block>.readable.mlir`; verify op support & 64-alignment | [xh2-hardware-and-ops](../xh2-hardware-and-ops/SKILL.md) + [Symptom Routing](../../../docs/exporter/debugging.md#symptom-routing) |
| Quantization accuracy drop, outliers, or FP16 overflow/underflow | Follow Stages 1–4 before touching any bit-width; **no blanket 16-bit fallback** | [xh2-precision-tuning](../xh2-precision-tuning/SKILL.md) |
| Slow kernel or unexpected RVV/tail codegen | Inspect `output.codegen.json` & `<block>.readable.mlir` for RVV/tail ops or 32-bit transposes | [xh2-hardware-and-ops](../xh2-hardware-and-ops/SKILL.md) |
| `CraftWeightResolver` / `TensorTransform` key or shape mismatch | Inspect `ir/<graph>/index.json` parameter bindings & `craft/weights.py` | [Weight Binding](../../../docs/exporter/craft.md#weight-binding) |
| Silent saturation (`±65504`), NaN/Inf, garbled decode, KV/RoPE/mask/DynamicSlice bug | Most XH2 ops use `SATURATE` — "no Inf/NaN" does **not** rule out overflow; check `abs(x) >= 65504`, FP32 `inv_freq`, `0`/`finfo.min` mask, `past_seq_length`, zeroed pad tokens | [xh2-hardware-and-ops](../xh2-hardware-and-ops/SKILL.md) + [Attention State and Layout](../../../docs/exporter/debugging.md#attention-state-and-layout) |
| Broken runtime `config.json` paths or missing `ports.json` entries | Inspect `artifacts.json` (never hand-edit) and `config_builder.py` | [Top-Level Exporter Checks](../../../docs/exporter/debugging.md#top-level-exporter-checks) |

## Diagnostic Workspace Quick Map

Native builds save full diagnostics automatically under `<work-dir>/<output-name>/latest/` (no shell `tee` needed):
- `latest/status.json` & `latest/run.log` — current/failed phase, command, timing, and tracebacks.
- `latest/components/<stage>/ir/<graph>/` — `index.json`, `schedule.mlir`, `<module>.readable.mlir`, and `compiled/index.json` (`compiled/blocks/*/build.log`).
- For full workspace layout and environment recovery, read [Native Craft Export Diagnostics](../../../docs/exporter/debugging.md#native-craft-export-diagnostics), [Diagnostic IR Layout](../../../docs/exporter/craft.md#diagnostic-ir-layout), and [Troubleshooting](../../../docs/troubleshooting.md).
