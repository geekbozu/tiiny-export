---
name: xh2-hardware-and-ops
description: XH2 NPU hardware architecture, 64-element vector alignment, SSFP/SEFP/G32E8 formats, SATURATE (±65504) overflow semantics (where isfinite passes), double -65504 masking, RVV-only ops (bitwise/logical/mod/CumSum/Gather/Scatter), and native tiiny_craft operator selection/boundaries. Use when designing Craft graphs, choosing native operators, diagnosing RVV tail fallbacks or silent FP16 saturation, fixing non-64-aligned dims, or checking unsupported operator modes.
---

# XH2 Hardware Architecture and Operator Selection

XH2 is a dual-core, multi-tile NPU with dedicated matrix, vector, nonlinear LUT, and DMA macro engines. Graphs perform well when tensor layouts, pack formats, and operator choices map cleanly to those macro engines instead of falling back to the RISC-V vector (RVV) soft core.

## XH2 Hardware Mental Model

| Resource | Specification | Graph & Exporter Implication |
|---|---|---|
| Compute topology | Up to 2 cores, 4 tiles/core (8 tiles max), 4 RISC-V harts/tile (`1400 MHz`) | Each tile has 1 macro queue; RVs issue async macro cmds. Large shapes benefit from dual-core tiling (`preferred_static_attention_config`). |
| Tensor Engine (TE) | 4 CIM macros/tile (`3x3x32x64` MACs/macro), ping/pong dual Weight Buffer (WB) | Default **SSFP4–8** weights + **SEFP8** (`G32E8`, `nshare=64`) inputs; `SSFPLinear` & grouped `SSFPConv2d` require `Ci % 64 == 0`, `Co % 32 == 0`. |
| Vector Pipeline (VP) | `VP0..VP3` per tile, **64 elements per vector instruction** | Fast axis (`C`) multiples of 64 avoid RVV tail-rearrange fallbacks. |
| Nonlinear + LUT | Native NL unit with **280-entry FP16 LUT** (`[259]` values + `[11]` cuts + `[10]` scales) | Prefer native `Softmax`, `SiLU`, `SnakeBeta`, `MoeBlock`, `GRUScan`/`LSTMScan` over hand-rolled piecewise approximations. |
| **VP / RVV Hazard** | Same-indexed **RVV** and **VP** share hardware (`VP_RVV_LOCK`) | RVV and VP **cannot run concurrently** on the same lane, and RVV uses `streaming_port`. Keep hot paths off RVV (avoid RVV-only ops like bitwise/logical/`mod`/`CumSum`/`GridSample` on large tensors). |
| On-chip SRAM (SM) | **4 MiB/tile** (32 banks x 128 KiB, `64B` block, `16B` addr unit, bank-interleaved) | Each tile's SM is private; cross-tile/core data moves via DMA. Oversized activations require runtime tiling. |
| DDR (GM) | ~95 GB/s (1 core) / ~131 GB/s total (2 cores) | Avoid redundant high-bit transfers, 32-bit transposes (~8x slower), and per-layer layout churn. |
| Saturating arithmetic | Most FP16/INT ops lower to `SATURATE` (clamping overflow to `±65504`) | Overflow rarely produces `Inf`/`NaN` — checking `isfinite()` alone is misleading; masks add `-65504` twice so even `+65504` scores saturate to `-65504`. |

## Alignment & Irregular-Indexing Core Rules

1. **Fix alignment where the tensor is produced, not where it is consumed.** Permute/widen weights via `TensorTransform` in `CraftWeightResolver`, widen host RoPE angle buffers, or choose 64-aligned buckets so the graph receives aligned inputs.
2. **Never add a standalone `Pad`, `Concat`, or `Slice` solely to align.** Moving bytes every forward costs more than the tail it removes; only let alignment ride along inside weights, baked constants, or host-prepared buffers.
3. **Prefer export-time static computation over in-graph work.** Bake static `cos`/`sin` tables, fold constant transforms into `CraftWeightResolver`, and use explicit static slices instead of generic `chunk`/`split` chains.
4. **Keep the ABI honest.** Publish any alignment-driven shape or layout change (e.g., wider `rope_cos`, padded embeddings) in `config.json` and update the runtime in the same change.
5. **Inspect IR and codegen, not just numerical parity.** Check `<block>.readable.mlir` for extra `Slice`/`Concat`/`Pad` ops and inspect `output.codegen.json` for unexpected RVV/tail kernels.
6. **Check block-float token coupling on batched graphs.** `G32E8` packs 32/64-element groups under a shared exponent; on `FlashAttention` the value operand is packed along the token/sequence axis (`pack_hmfp8(value, axis=2)`), and `GDRChunkScan` value/k_cumdecay paths can similarly couple token rows. A causal mask does not undo a shared exponent from later value rows. Run the XH2 row-causality probe in the [Iteration and Batch-Causality Runbook](../../../docs/exporter/iteration-runbook.md); note `MatMul` right operands also pack along 64-row K groups, so explicit MatMul attention is not automatically causal. For small verify buckets use per-row FlashAttention with future K/V cache slots masked to zero and decode query geometry instead of blanket 16-bit escalation.
7. **Question every `Gather`/`Scatter` before emitting it.** First check whether it can be expressed as contiguous, compile-time-known data + static `Slice` (or export-time `CraftWeightResolver` layout). If `Gather`/`Scatter` is unavoidable and touches large tensors, benchmark on **XH2 ASIC** whether splitting into `NPU compute -> host Gather/Scatter -> NPU compute` beats running it on NPU.

## Toolchain, HDPL, and Host Offload (read before reinventing)

- Local toolchain cache: `~/.cache/tiiny-export-toolchain/<hash>/`.
- Large-context compiles: HMCC materializes one FP16 entry-template cache type per layer in host RAM; a 44-layer/256K model can need ~47 GB during compile and OOM a 24 GB host. Check host RAM before compiling large cache shapes and keep cache templates lazy/split rather than mutating golden INT32/NPY inputs.
  - `bin/hmcc-opt --help` lists compiler passes/options (`--moe-offload=<0..1>`, `--moe-device-sharding`, `--prepare-moe-offload`).
  - `bin/hdplc++`, `bin/hdpl-ld`, `bin/hdpl-compile`, `lib/libhdplrt.so`.
  - Headers: `include/Primitive/device/xh2/Xh2.h`, `CppInclude.h`, `hmir/HmirMoeLoopRuntime.h`, `hmir/Hmir.h`.
- Custom HDPL kernels are possible (past work injected a custom `sdk_entry` into a generated package while keeping HMCC's model/schedule/link), but **do not write int4 GEMV in RVV**: measured RVV int4 GEMV is 4–5× slower than TE (~0.365 ms/linear vs 0.070 ms). Use RISC-V/RVV for control, gather, reduction, and host-table sync; use TE/load engines for GEMMs. See [the porting playbook](../../../docs/models/llm/porting-playbook.md) §0/§6 and [profiling-and-bottlenecks](../../xh2-performance-optimization/references/profiling-and-bottlenecks.md).
- `xh2.moe_block` expands to `xh2.moe_loop`:
  - decode `sparse_expert`: loops experts, skips unselected ones, runs one active-expert block for all tokens; duplicate experts across rows are grouped automatically.
  - prefill `sparse_token`: gathers/scatters active tokens per expert.
- **Built-in host MoE offload exists — use it before building a custom offload path.**
  - Compiler option `--moe-offload` (`BuildOption.moe_offload`, 0..1; `0<r<1` single-device host JIT, `1.0` device-only requires host runner).
  - `xh2.moe_loop` attrs/operands: `offloaded_weight_indices` (three gate/up/down weight indices replaced by a shared signed-i32 expert address table), `host_partial_output`, `block_id`.
  - Device runtime header `HmirMoeLoopRuntime.h`: `ResidentWeights`, `OffloadWeights`, `pendingExperts`, `hostPartialBase/Addr`, `wait_expert_addr`, `add_host_partial`, replay-on-pending-hit. `Hmir.h` exposes `primitive_hmir_moe_loop_{load_expert_addr,wait_expert_addr,add_host_partial,...}`.
  - Constraints found in `hmcc-opt` strings: pruning unsupported with MoE offload; exactly three offloaded weights sharing one address table; signed i32 address operands; `moe_expert_score` metadata required by compiler pass machinery.
  - `tiiny_ir.BuildOptions` currently does **not** expose `moe_offload`; `_block_build_option()` hardcodes `create_default_build_option(...)`. Naive monkeypatchs hit these exact gates (recorded so they are not rediscovered):
    - `moe_offload=0.5, ndevice=0`: `device-only MoE offload requires moe-offload=1`.
    - `moe_offload=0.5, ndevice=1` on a bare `tir` block: `requires exactly one device kernel containing MoE ops when ndevice=1` (built-in expects the tcim host/device `tcim.parallel` wrapper).
    - Gated 3-projection probe with `topk_outside=False`: `cannot infer a unique positive top-k value from router_probs for MoE offload`; with explicit `topk_outside=True` selected indices and `moe_offload=1.0, ndevice=0`, **all HMCC passes complete** and emit offload C++ (`OffloadWeights`, `pendingExperts`, `add_host_partial`, model.json special inputs `moe_input`, `moe_expert_score`, `moe_expert_addr`, `moe_partial_output`), but `tiiny_ir._compile_block` then raises `unexpected block port count` because offload adds hidden ports. Wiring built-in offload therefore requires extending the `tiiny_ir` block ABI + host runtime (expert address table, host partial, table population), not just setting an option.
    - `hmcc-opt` strings also require `moe_partial_output` placeholder with static ranked type, exactly one host `moe_expert_addr` argument, host entry + `tcim.parallel` for ndevice=1, and exactly one `moe_expert_score` metadata argument.
- Measured XH2 MoE facts (full-512 expert block, M1/M4, static inputs):
  - M1 = 0.61 ms/layer; M4 same-10-experts = 0.68 ms; M4 23 unique = 1.12 ms; M4 random 40 = 1.88 ms.
  - Current per-row verify calls cost 4×0.61 = 2.44 ms/layer and throw away grouping. A row-exact batched call at real overlap would be ~1.12 ms (2.2× faster).
  - Forced-oracle prose expert overlap: B4 1.5–1.8× reuse, B8 1.9–2.5×, B16 2.6–3.8×; some hot experts appear in nearly every row.
  - Batched M4 originally showed ~0.00195–0.0039 row-0 coupling. Root cause was **not** probability quantization: `runSparseExpert` sharded experts between the 2 cores by `activeExpertIdx++ % shardings` (ordinal in the token-union of active experts), so another token's active expert shifted earlier experts to the other core and changed cross-core reduction order. `moe_hmfp_act_bits=16` and shape `(4,1)` did not fix it (0.0039).
  - Custom HDPL C++ injection is done by monkeypatching `tiiny_ir.xh2.compiler._compile_cpp_block` to rewrite generated `output.cpp.split_cpp` before `hdplc++`, plus adding a marker to `BuildOptions.cache_dict()` to bust the HMCC block cache. This works without touching the external toolchain binary; use the same hook for custom `runSparseExpert`/primitives.
  - Generated MoE code is sync-heavy (~17k lines/core, 586 `sync_cmd`, 210 loads, 155 tensor cmds per block).
- **Long-context / sparse-DSA graph checks (generic):**
  - Persistent scalar/control inputs shared across graph variants (`past_len`, `current_len`, shared cache aliases) must be refreshed for **every** graph key, including scan-tagged variants (`*_4k`, `*_16k`, `*_64k`). A skip condition written against a base key name is a latent correctness bug: dense works while sparse decode silently writes/masks at position 0. Unit-test that the owning session publishes the shared value before a tagged graph runs.
  - Validate task-level retrieval at every context regime (dense, each sparse scan bucket, and the post-bucket fallback) against an external/reference oracle and a forced-dense local control. Matching tokens between two local implementations is not evidence of correctness when both share the same runtime bug.
  - Long-context scan scratch scales with `scan_length`. At scan-bucket transitions, drain tail stages and close all transient prefill sessions so the coalescing slab allocator can provide the large contiguous block for the next graph; a pool can have enough total free bytes yet fail with `MemoryFragmented` because the largest contiguous span is too small.
  - Weight install maps and streams the whole weight binary; process peak RSS can transiently be tens of GB even when steady state is small (clean file pages are dropped after install). Measure steady-state RSS separately from `ru_maxrss` when debugging context memory.
- Profiling reference (compact all-CPU tail, 320 prose): plain `cpre` ≈ 48.8 ms; verify `vpre` ≈ 159.5 ms dominates (B4 prefix attention/GDP/MoE); `vpre` optimization is the main verify bottleneck.

## Reference Guides & Authoritative Sources

Read the private reference for the decision you are making:

- [XH2 Architecture, Memory, Layouts & Pack Formats](references/xh2-architecture.md) — execution units, `VP_RVV_LOCK`, SM/GM memory model, 32-bit transpose cost, alignment table, and `G32E8` / `G32E8S11` contracts.
- [Operator Selection & Hard Boundaries](references/operator-selection.md) — PyTorch-to-`tiiny_craft` op mapping, RVV-only ops & implicit RVV fallback triggers, and explicit rejection boundaries.
- [Graph Optimization & Worked Cases](../../../docs/exporter/optimization.md#npu-vector-alignment) — partial RoPE 96-of-128 permutation, depthwise quant-group widening, and baked angle tables.
- Authoritative `tiiny_craft` docs (read-only): [CAPABILITIES](../../../tiiny_export/vendor/tiiny_craft/CAPABILITIES.md) (261 ops, 31 modules), [KNOWN_LIMITATIONS](../../../tiiny_export/vendor/tiiny_craft/KNOWN_LIMITATIONS.md), [ARCHITECTURE](../../../tiiny_export/vendor/tiiny_craft/ARCHITECTURE.md), and [Operator Reference](../../../tiiny_export/vendor/tiiny_craft/docs/operator-reference.md).

Cross-skill routing:
- Fixing accuracy or overflow without falling back to 16-bit → load `xh2-precision-tuning`.
- Profiling and optimizing end-to-end XH2 ASIC latency → load `xh2-performance-optimization`.
- Verifying compiled ops/graphs → load `export-debugging` (ASIC-first; never default to slow ISIM).
- Enforcing directory, boundary, and graph-style rules → load `exporter-porting-style`.
