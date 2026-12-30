---
name: tiiny-model-porting
description: Model porting and optimization guide for Tiiny XH2 — reusable operator patterns, cache ABI and ring-wrap lessons, and suggested workflows for porting models from reference HMMs/runtime into tiiny_craft, starting from the Qwen4-35B-A3B reference case.
metadata:
  version: "2.0"
  scope: model porting and XH2 optimization
---

# Tiiny XH2 model porting and optimization guide

This skill is a **model porting guide**, not a Qwen-only rulebook. Qwen4 is the
reference case that produced the measurements and ABI facts, but the operator
patterns, cache contracts, measurement discipline, and workflows apply to other
models ported onto Tiiny XH2.

Every performance or parity failure so far came from **how we used the tools**,
not from a missing toolchain capability. Before calling anything blocked,
inspect `tiiny_ir`, `mlir_hmcc`, `tcim`, `tiiny_craft`, `tiiny_runtime` and the
reference HMM/runtime, then fix the graph/runtime usage.

Qwen reference baseline: production plain decode **20.79 tok/s** (ctx256),
official `decode_1.hmm` **33 ms (~30.3 tok/s)**. Production serving paths stay
untouched until a change is proven faster and coherent.

## How to use this skill

1. Identify every operator/runtime feature in scope and read its reference below.
2. Prove new operator behavior in a focused cache-port/device proof first
   (correctness + device-resident timing), then layer once into the real model
   pipeline.
3. Measure with `model.run(); model.sync()` resident loops, not runner wall
   time. Use the target model's real endpoint / benchmark (`--concurrency 1`)
   for UAT.
4. Keep production fast decode safe; speculative features stay opt-in until
   they beat the plain baseline end-to-end without coherence regression.
5. Treat the workflows below as **suggestions**, not rigid mandates; adapt
   them to the model and keep the useful lessons in the references.

## Core rules

- **Fusing = no host callback.** Keep chains inside one device graph; avoid
  host copies/round-trips and giant materialized intermediates.
- **Cache ABI is a graph contract.** Prefill/decode must declare identical cache
  roles, shapes, dtypes, layouts, and block/stride metadata; use cache ports
  (`layer_ports`), not plain graph inputs/outputs, for writable caches.
- **Ring wrap is capacity-aware.** Keep raw `valid_length` in the graph, compute
  the wrapped cache position with `CppScalar` modulo capacity, and never assume
  `Mod64` wraps capacity (`Mod64` compiles to `% 64`).
- **Measure the operator, not the harness.** Copies/Python setup can dominate
  90%+ of a toy runner; separate resident op time from runner wall time.
- **Precision discipline.** Keep quantized bulk weights + packed KV defaults
  unless evidence proves otherwise; no blanket 16-bit fallbacks.
- **Reference HMMs/runtime are ABI ground truth.** Inspect ABI dumps,
  disassembly, converter source, and probes before changing shapes/schedules.
- **Never blame the compiler without layer/op proof.** Many “toolchain bugs”
  were cache ABI, layout, DCE, host copy, or reference mistakes.
- **Production safety.** Keep production packages/serving untouched during
  experiments; clean up device sessions/OOM.

## Op and topic reference index

Each operator/topic has its own focused reference file. Read the one needed for
the task; details live there rather than in this entry file. Qwen4 examples are
evidence, not a restriction on the model being ported.

| Op / topic | What it does / when to use | Reference |
|---|---|---|
| `CppScalar` | Inline device scalar computation (single hart, DCache invalidate/flush, all-core barrier). Use for ring-wrap modulo and small control scalars with raw input ABI. | [cpp-scalar.md](references/cpp-scalar.md) |
| `kv_cache_write_batch` / KV cache write | Cache-port graph ABI, `CacheSpec` vs plain `TensorSpec` callouts, full-cache copy traps, FP16 + HMFP8 K/V updates, capacity-aware ring wrap, guard rows, group-local packed V update, DCE traps. Use when changing KV caches or batch writes. | [kv-cache-write.md](references/kv-cache-write.md) |
| `TopK` / `PenalizedTopK` | Five-input TopK semantics, masked `-inf`/`-1`, ranking-only bias, ties, timing status, and long-context selection. | [topk.md](references/topk.md) |
| QSA / sparse indexer + select + attention | Compressed index cache/tail states, sparse select contract, score/tail rules, fused vs dense+aux, sparse prototype and timings. | [qsa-indexer-select.md](references/qsa-indexer-select.md) |
| GDN / linear-attention decode | Isolated GDN decode toy timings (projection vs core), SSFP4 projection dominance, build-knob parity results, state/conv cache traps, and fused-scheduling direction. | [gdn-decode.md](references/gdn-decode.md) |
| Dynamic `xh2.attention` / prefix compaction | Dynamic lengths work, masks are silently ignored; static masked attention expands to huge TE graph. Compact valid rows to a prefix (`where` tail rows), use lengths, verify short+long cases, and inspect block store/load metrics. | [dynamic-masked-attention.md](references/dynamic-masked-attention.md) |
| Dynamic sparse QSA attention (s9) | Exact compose path for long-context QSA: `xh2.attention` dynamic over selected+tail with `past=2048+tail_count-1`, no mask/compaction, valid>=2047; dense fallback below 2047; full ABI/measurements/failure modes. | [dynamic-sparse-attention.md](references/dynamic-sparse-attention.md) |
| Verify tree / scratch state | Tree masks, scratch-slot contract, per-layer KV/GDN scratch, tree vs sequential parity, and G32E8 V coupling. | [verify-tree.md](references/verify-tree.md) |
| Commit / pointer-offset commit | Commit ABI, in-place caches, accepted-index semantics, pointer-offset commit via `DeviceSlice::subslice`, measured commit cost. | [commit-pointer.md](references/commit-pointer.md) |
| Draft ABI / DFlash | Draft shapes/rings/selector, extra V guard rows, G32E8 tolerances, own-stack DFlash status and opt-in gate. | [draft-abi.md](references/draft-abi.md) |
| Hardware / roofline | Device/Pcie bandwidth, write amplification, wide ops, SM capacity and alignment constraints. | [hardware-roofline.md](references/hardware-roofline.md) |
| Resident measurement gate | Two-pass toy proof protocol, device-resident timing loop, copy vs op separation, and timing ledger. | [resident-measurement.md](references/resident-measurement.md) |
| Runtime state sharing | Device input/output aliasing, cache sharing, zero-copy handoff, request state resets, shared weight package. | [runtime-state.md](references/runtime-state.md) |
| Graph authoring | DO/DON'T for fusing, batching, cache-port wiring, scratch/state layout, DCE-safe cache outputs, and when not to rewrite ops. | [graph-authoring.md](references/graph-authoring.md) |
| Build options / toolchain | `llm_opt` vs explicit cache packing, build flags, LLVM/native-IO constraints, tooling commands. | [build-options.md](references/build-options.md) |
| Precision / quantization | Quantization defaults, SSFP/MFroPE transforms, G32E8 cache coupling, precision debugging order. | [precision.md](references/precision.md) |
| Official/reference parity | Reference ABI facts, examples of what we got wrong and corrected practice. | [official-hmm-parity.md](references/official-hmm-parity.md) |
| Misdiagnosis ledger | Symptom → real cause → lesson table for past failures (DCE, cache ABI, stale scalar, V `process_tail`, etc.). | [misdiagnosis-ledger.md](references/misdiagnosis-ledger.md) |
| MoE verify widths | Odd-T sharding cliff, adaptive {3,7} draft routing, acceptance fallback gate; how spec width interacts with sparse QSA economics. | [moe-verify-widths.md](references/moe-verify-widths.md) |
| Suggested model-porting workflow | Start-to-finish adaptation checklist for a new model port: survey, ABI, operator proofs, integration, validation. | [model-porting-workflow.md](references/model-porting-workflow.md) |
| Local-first parity gate | Prove ABI/cache/dtype/layout/reference matching locally from ports JSON, `readhmm` HMM metadata, IR/C++, and host checks before spending NPU deploy/run cycles. | [local-first-parity.md](references/local-first-parity.md) |

## Suggested workflows (adapt as needed)

These are starting points, not mandatory process. Pick the order that fits the
model; keep proof gates and production safety.

| Situation | Suggested workflow | Helpful references |
|---|---|---|
| New model port | Survey reference runtime/HMM ABI → split NPU vs runtime vs CPU ONNX → prove operators one at a time → layer once into real pipeline → validate end-to-end | [model-porting-workflow.md](references/model-porting-workflow.md), [official-hmm-parity.md](references/official-hmm-parity.md), [precision.md](references/precision.md) |
| Cache / recurrent state | Declare cache ports and exact roles/layouts for every bucket → **local-first preflight** (ports JSON + actual `readhmm` HMM dtype + physical layouts + `cache_layouts`/IR full-cache store audit) → implement raw-valid + scalar wrap → prove guard rows/ring wrap → measure resident op time | [kv-cache-write.md](references/kv-cache-write.md), [local-first-parity.md](references/local-first-parity.md), [cpp-scalar.md](references/cpp-scalar.md), [runtime-state.md](references/runtime-state.md) |
| Attention / sparse selector | Pin official attention/selection contract from reference disassembly/converter → prove kernel/toy correctness/timing → use dynamic prefix attention over selected+tail for valid>=2047 with dense fallback → integrate as replacement, not auxiliary | [qsa-indexer-select.md](references/qsa-indexer-select.md), [dynamic-sparse-attention.md](references/dynamic-sparse-attention.md), [resident-measurement.md](references/resident-measurement.md), [graph-authoring.md](references/graph-authoring.md) |
| GDN / linear attention | Build one-layer GDN decode toy with real weights → split full vs projection vs full-linear-layer timing → compare exact outputs and build knobs → target packed/fused scheduling, not single-op flags | [gdn-decode.md](references/gdn-decode.md), [resident-measurement.md](references/resident-measurement.md) |
| Speculative / verify / commit | Prove verify-tree masks/scratch and commit ABI on XH2 → use pointer-offset commit → batch draft/verify rows wide → keep state on device → gate end-to-end speedup | [verify-tree.md](references/verify-tree.md), [commit-pointer.md](references/commit-pointer.md), [draft-abi.md](references/draft-abi.md) |
| Performance debugging | Separate copy/runner overhead from resident op time → follow top-down bottlenecks (host transfers → graph fusion/alignment/quant → single-op isolation) → record ledger → update guide | [resident-measurement.md](references/resident-measurement.md), [hardware-roofline.md](references/hardware-roofline.md), [misdiagnosis-ledger.md](references/misdiagnosis-ledger.md) |

## Scripts

Reusable validation helpers live in `scripts/` (stdlib-only, self-contained):

- [`scripts/validate_skill.py`](scripts/validate_skill.py) — checks `SKILL.md`
  frontmatter, name/directory match, description limits, and all relative links.
- [`scripts/check_cache_ports.py`](scripts/check_cache_ports.py) — compares
  `ports.json` files across prefill/decode buckets for cache role, shape, dtype,
  packing, strides, and block compatibility.

Run them from the repo root with `python3 <script> <args>`.

## Reference case

Qwen4-35B-A3B-Unbound is the worked example throughout the references:
production 20.79 tok/s, official decode_1 33 ms; QSA/sparse, cache hooks,
TopK, verify/commit/draft timings, and ABI lessons are recorded in the
references and `docs/exporter/`. Keep new model findings in this same structure:
one proposal entry in `SKILL.md` plus a focused operator reference.
