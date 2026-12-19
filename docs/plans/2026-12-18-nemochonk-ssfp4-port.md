# NemoChonk-Nano-95B-A7B-Preview on XH2 — port handoff and design intent

Status: handoff for the next agent. No checkpoint download, conversion, exporter or
runtime code has been written for NemoChonk yet. This document is the intended starting
point for the `nemochonk` branch (fork `origin` =
`https://github.com/geekbozu/tiiny-export.git`, based on `origin/nanbeige-upstream` at
`7efe801`; upstream remote is `https://github.com/Tiiny-AI/tiiny-export.git`).

## Goal

Run **NemoChonk-Nano-95B-A7B-Preview** on the Tiiny Pocket as a **4-bit SSFP4** package:

- Total device budget: **48 GB NPU / 32 GB CPU**.
- Non-experts and the hot routed experts reside on the NPU; CPU is only the slow overflow
  tier for cold routed experts. Most MoE work must stay on the NPU.
- Target context: **128K**; **256K / 512K** are desirable if memory and runtime hold up.
  The estimated comfortable SSFP4 ceiling is **512K**; 1M is not comfortable.
- Prefer the best quality that fits, but correctness and a working port come before tuning.
  **SSFP4 is the intended format**, not a GGUF Q2/Q3/Q4 runtime format.
- Reuse the Nanbeige/upstream porting patterns and `tiiny_runtime`; do not regress the
  Nanbeige branch.

## Ground rules (non-negotiable)

- **Tiiny device**: write only under `/data/tiiny-ops/<task>/`; run only our own code;
  never touch system files or kill an unknown running process. Never print the SSH key.
  Check NPU pool usage before testing (`pool_free` can be low because another server is
  loaded). If an unknown process is holding the NPU, leave it alone and report it.
- **Device facts**: 12-core ARM (8× Cortex-A720 big + 4× Cortex-A520 little, no SMT),
  32 GB RAM, ~47.88 GiB NPU pool, two cores are normally reserved so assume 10 CPU cores
  available. CPU supports NEON dotprod/i8mm/SVE2; `gcc`, `python3`.
- **Host**: ask before using the local Windows GPU; keep work on CPU. The user values wall
  time and small context windows: pipe/truncate large logs, prefer codemode/targeted
  checks, never dump huge base64 or full compiler output.
- **Weights and packages never go into git.** Do not commit GGUF, safetensors, packages,
  probe artifacts or generated builds. Delete scratch downloads of this ~63 GB source
  checkpoint after conversion/testing.
- **Compiler/codegen**: never mutate golden INT32/NPY inputs to make a device check pass;
  it corrupts `.asm.hu`. Validate compile-path work against known-good `.asm.hu` and real
  hardware. The Nanbeige large-context workaround is Nanbeige-specific and must not be
  generalized into a hack for NemoChonk.
- **Docker/host hygiene**: keep only the caddy stack; remove validation containers/images,
  scratch models and worktrees when done. Watch C: free space and Docker VHDX growth.
- **Design gate**: write the design intent before code, get approval, then implement.
  Update this document as decisions are made; keep current truth in docs, history in
  commits.

## Model and source facts

### Conversion source and reference GGUF

- **Base checkpoint**:
  `mistralai/NemoChonk-Nano-95B-A7B-Preview`
  revision **`9cd610c3f4de49ebdaed5ca745acee74757713d6`** (pinned by the reference GGUF
  author; a newer repo metadata hash `734979ee6f2e51b194a223139ce58b00f7a6dde2` was
  observed on 2026-12-17 — verify which revision to pull before downloading).
  - **63.28 GB**, 4 shards, **60,861 tensors**.
  - Base repo does **not** ship a standard HF config/tokenizer config; get architecture
    and tokenizer details from the modeling code / GGUF metadata.
  - Routed experts are already packed as **MXFP4**: `w1 [4096,384] U8`,
    `w1.weight_scale [4096,24] F32`, `w2 [768,2048] U8`,
    `w2.weight_scale [768,128] F32`; roughly **3.93 MB per expert**, about **56.4 GB**
    across 512 experts × 28 MoE layers.
  - Non-expert weights are mostly **BF16 + F32 qscale**.
- **Reference GGUF**:
  `AtomicChat/NemoChonk-Nano-95B-A7B-Preview-GGUF`
  revision **`e3cf896f7168b65f16151c622fb47fcee80fac7b`**.
  - Text-only build; requires **llama.cpp PR #35028**.
  - Metadata claims `context_length=1048576`, but the current build must be run with
    **`-c 2048`** (maximum 2048 tokens). Do not assume 128K behavior can be checked
    against this GGUF until the PR/modeling limitation is understood.
  - No vision, no MTP, no long-context sparse-attention implementation in this build.
  - Sizes: IQ2_S 28.79 GB (experimental), IQ2_XXS 28.95 GB, IQ2_M 34.71 GB,
    Q3_K_M 47.57 GB, MXFP4_MOE 53.38 GB, Q4_K_M 59.05 GB.
  - Quality checks reported: IQ2_S 4/5; IQ2_XXS and IQ2_M passed all five; use IQ2_M if
    testing a Q2 option and treat IQ2_S cautiously.
- **Why the base checkpoint rather than a small GGUF**: no smaller suitable GGUF exists
  for a clean SSFP4 conversion; Unsloth Q5 offers no meaningful saving and would
  double-quantize. `MXFP4_MOE` GGUF is useful as a format/oracle reference, not as the
  conversion source.
- **Oracle consistency**: target output validation against llama.cpp CPU built at PR
  #35028. The closest reference GGUF is `MXFP4_MOE`; the base checkpoint's non-experts
  are BF16, so first verify that MXFP4 expert dequantization matches the GGUF and record
  where quantization differences can cause near-tie flips. Define the fixture prompts and
  tolerances before measuring speed. Long-context oracle coverage is blocked by the 2048
  token GGUF cap and must be resolved from the base config/modeling source.

### Architecture summary (from GGUF tensor inspection)

- **40 GGUF blocks**; **95.2 B total / 6.7 B active** parameters.
- Hidden **3072**, vocab **262144** (untied), head count **16**, rope theta **10000**.
- **28 MoE blocks**: **512 routed experts**, **top-10 + 1 shared expert**; expert hidden
  **4096**; MoE latent dimension **768**; routed scale **3.16**; expert weights scale
  **3.16**; hyper-connection count **3**.
- **4 dense blocks** at indices **0, 1, 38, 39** (confirm the final block schedule from
  the modeling code/PR source; block-type counts in the GGUF tensor summary overlap).
- **8 attention/indexer (DSA)** blocks: 1 KV head, 4 indexer heads × 128,
  indexer `top_k=2048`, FP8; **32 SSM** blocks with state **128**, **24 groups**,
  inner **1536**, conv kernel **4**.
- The base is described as a **72-layer** model; the mapping to the 40-block GGUF
  (`nemochonk` custom architecture) is **not yet understood** and must be read out of
  the llama.cpp PR #35028 / modeling source before writing the exporter.
- `26.52 GB` of the IQ2_S GGUF is routed experts; non-routed codes are about `2.25 GB`.

### Why SSFP4, and known XH2 kernel facts

The only fast validated XH2 weight path is **SSFP4 packed into 4-bit `PipelinedTe`**
(packed weight last dim 16). Other routes measured on Nanbeige are neutral or worse:

- native int4 via-SM (`TeOp + weight_zero_point`) is real but ~1.6–1.65× slower and limited
  to 512×512 flat tiles/rank-4 online layout;
- `FusedTeOp` rejects zero point and int4;
- auto-int4 / `TeOp` no-zp expands via `int4_to_wb`, ~2.5–3× slower;
- 2-bit PQ2 is ~2.7× slower; HDPL GEMV is ~4–5× slower; W8 source (`pack_low_bits=False`)
  is ~4–5% slower; no native 3-bit TE exists;
- decode is destination-side expanded-int8 fill bound (~125–150 GB/s, ~64 expanded
  B/cycle/core), TE compute hidden; on-chip WB/SM capacity is ~1 MB-class scratchpad.

SSFP4 costs roughly **4.4 bits/weight**. Rough expected single-stream decode ceilings
(not measured for NemoChonk): Q2 ~23–30 tok/s, Q3 ~20–23 tok/s, SSFP4 ~17–20 tok/s.
MoE speculative-verify work hits the union of active experts, so verify gives less
amortization than dense models; SSM/indexer overhead is additional.

## Memory and context math (derived; validate with the first real package)

Assumptions: 48 GB NPU, 32 GB CPU, SSFP4 ~4.4 bits/weight; non-expert weights + scratch
are resident on NPU. From those estimates:

- routed experts: **46.2 GiB** for SSFP4;
- non-expert weights: **2.15 GiB**;
- scratch: **1.5 GiB**;
- NPU expert-cache capacity: **`cache_GiB ≈ 44.23 − ctx/131072`**;
- routed-expert overflow: **`overflow_GiB ≈ 1.97 + ctx/131072`**.

| Context | Overflow GiB | Resident fraction `f` | Overflow expert-tokens/token | Affected layers/token | CPU aggregate | CPU int8 overflow RAM |
|---|---:|---:|---:|---:|---:|---:|
| 128K | 2.97 | 0.936 | 18 | 13.6 | 2.5 ms | 5.4 GiB |
| 256K | 3.97 | — | — | 16.6 | 3.4 ms | 7.2 GiB |
| 512K | 5.97 | — | — | 21.0 | 5.1 ms | 10.9 GiB |
| 768K | 7.97 | — | — | 23.8 | 6.7 ms | 14.5 GiB |
| 1M | 9.97 | — | — | 25.5 | 8.4 ms | 17.9 GiB |

- **512K is the comfortable target** with SSFP4 + CPU overflow; **1M is not comfortable**
  (CPU RAM + indexer scan).
- **FP8 DSA KV + indexer cache** is roughly **8 KiB/token**: ~1 GiB at 128K, ~4 GiB at
  512K, ~8 GiB at 1M. Add it to the NPU budget separately from the expert cache.
- **CPU overflow cost measured on the Tiiny CPU**: int8×int8 ARM NEON dotprod kernel,
  6.29 M MACs / 12.6 MFLOP, 6.29 MB expanded int8 per expert:
  - dynamic 10 threads pinned 8 big + 2 little: **median 165 µs** (p90 170, p99 195),
    ~38.1 GB/s;
  - 8 big cores static: 153 µs (~41.0 GB/s); 6 big: 153–155 µs;
  - 12 threads static: 181 µs (worse p99); naive int8→float: 3.24 ms;
  - activation transfer is negligible at these sizes.
- Per affected layer the CPU overflow work is ~0.2–0.4 ms versus an estimated NPU MoE
  layer window of ~0.6–0.8 ms. **Hiding it requires real async overlap between the NPU
  resident-expert work and CPU overflow work.** Serial fallback adds the full CPU
  aggregate per token (2.5 ms at 128K, 5.1 ms at 512K, 8.4 ms at 1M).
- These are capacity estimates, not measurements. They ignore hyper-connections, SSM
  state/conv buffers, routing imbalance, and real NPU graph scratch; measure the actual
  package memory first.

Quant comparisons if the fit is tight:

- **Q2** fits the whole model in NPU memory (~27–32 GiB) with no CPU overflow, but needs
  non-SSFP4 fast support (currently not available; Q2/Q3 kernels are kernel-hostile).
- **Q3** is borderline at ~44 GiB; small/no overflow.
- **SSFP4** is the chosen balance: 128–512K with CPU overflow.
- Q4/MXFP4 would need ~80% NPU + ~10–15 GiB CPU overflow, and is still SSFP4 on the NPU
  side.

## Intended design

### 1. Conversion and weight path

- Implement an **MXFP4-aware converter** for the base checkpoint:
  - read base `safetensors` shards (sharded checkpoint, 60,861 tensors);
  - dequantize MXFP4 U8 + F32 scales correctly (verify shapes/orientation against the
    `MXFP4_MOE` GGUF tensor names and values);
  - emit the intermediate FP16 safetensors/config/tokenizer checkpoint layout the
    existing `CraftWeightResolver` and exporter expect, **or** feed the exporter directly
    if a clean direct path is smaller; keep the conversion deterministic and testable;
  - generate the missing HF config/tokenizer metadata from the GGUF metadata/modeling
    source, and record tokenizer source/revision.
- Build the exporter on the existing `tiiny_export` pipeline and `core/gguf_checkpoint.py`
  patterns from the Nanbeige branch. The closest existing references are the hybrid SSM
  exporter (`llm/nemotron_h`) and MoE exporters (`llm/qwen3_moe` / Gemma/Qwen3 variants);
  read their graph/weight/quantization conventions before inventing new ones.
- **SSFP4 quantization** for the routed and shared expert projections:
  - `PipelinedTe` W4 is the fast path; preserve per-projection group/packing rules and
    32/64/128 alignment requirements (dims 3072, 4096, 768 are all alignment-friendly;
    `moe_latent=768` needs explicit checking);
  - keep non-expert precision/quantization decisions open until memory is measured;
    MLP/attention/SSM/indexer and embedding/head formats need a documented recipe;
  - avoid double-quantization: source experts are already MXFP4; go through FP16 (or a
    deliberate MXFP4→SSFP4 requantization) and validate the error.

### 2. NPU expert cache + CPU overflow runtime

- The NPU package should contain **all non-expert weights plus a resident routed-expert
  cache** sized from `cache_GiB`; the CPU tier stores overflow experts in a layout ready
  for the ARM int8 dotprod kernel (expanded int8 copies, not naive float).
- Static placement is the simplest first version; evaluate a hot-expert placement policy
  from routing traces before optimizing. Decide whether cache slots are global or
  per-layer and how experts are packed/loaded into the NPU package.
- **Critical runtime problem: true async overlap.** The router top-k is only known after
  the gate computation. The runtime needs to know which experts are overflow on each
  MoE layer, dispatch those to CPU worker threads, and let the NPU compute the resident
  experts in parallel, then combine routed/shared outputs. A serial
  "NPU layer → sync → CPU overflow → resume" implementation is a correctness stepping
  stone only; it leaves 2.5–8.4 ms/token on the table.
  - Design the smallest correct split first: expose router decisions per MoE layer from
    the NPU graph (or compute routing in host/C++ if affordable), launch CPU experts with
    a lazily allocated thread pool, and pipeline layer `L` CPU work against layer `L+1`
    NPU work if possible.
  - CPU thread pool: 10 threads total (8 big + 2 little) with dynamic work stealing gave
    the best measured result; handle 0-overflow fast path and avoid spawning per token.
  - Validate both tiers get the same output on CPU-only/reference paths before relying on
    async timing.
- Start with a single-process `tiiny_runtime`/Torch-session wrapper like the ported
  Nanbeige runtime; only move hot orchestration into C++ if host Python overhead appears
  in the profile. No OpenAI server is needed for the first correctness milestone.

### 3. Graph/compiler workstream

The model has four distinct functional pieces; validate each in isolation before the
full 40-block graph:

1. Dense blocks (0, 1, 38, 39) and embeddings/untied head.
2. Attention/DSA blocks (8): 1 KV head, 4 indexer heads × 128, top-k 2048, FP8 indexer;
   verify whether Craft has the required top-k/indexer ops or a usable decomposition.
3. SSM blocks (32): state 128, 24 groups, inner 1536, conv 4; inspect `nemotron_h`
   patterns and confirm scan/conv/state ops compile on XH2.
4. MoE blocks (28): 512 experts, top-10 + shared; routed scale 3.16, latent 768,
   expert hidden 4096; test one block with synthetic small experts first, then real
   shapes, then add the NPU/CPU split.
- Determine the 72-layer-to-40-block mapping and every tensor shape from the llama.cpp PR
  before writing the exporter. Treat the GGUF tensor summary as a checklist to confirm,
  not a substitute for the model definition.
- Watch compile time and memory early: Nanbeige's 9 graphs took ~12–20 minutes cold and
  needed the large-context guard; NemoChonk's 95 B / 28 MoE blocks are much larger.
  Cache blocks where possible, profile compiler time, and test a single block debug
  compile before any full export.
- Check graph port limits from Nanbeige (`unexpected block port count` on profiler,
  device check constraints) and avoid relying on unsupported optimizations.

## Milestones and acceptance checks

### M0 — understand and oracle (before code)

- Read llama.cpp PR #35028 and the base modeling/config source; produce a table mapping
  base layers/tensors → 40 GGUF blocks → exporter modules.
- Build llama.cpp CPU on the PR and run the `MXFP4_MOE` GGUF at `-c 2048`; record fixture
  prompts, logits/top-k and greedy output. Confirm what the 2048 cap means for long
  context and where the base model's 128K behavior is specified (context/rope/indexer).
- Decide the exact oracle/long-context validation plan; record tolerances and near-tie
  policy in this document.

### M1 — converter and weight tests

- Download only the needed base shard(s)/metadata to scratch; implement MXFP4-aware
  conversion and tokenizer/config generation; add unit tests for dequantization,
  orientation, shapes and deterministic output.
- Produce one dequantized expert and compare against the corresponding GGUF tensor;
  document any expected differences.
- No full export yet; clean scratch after the test.

### M2 — single-block graphs and compiler checks

- Build/test one dense, one DSA, one SSM and one MoE block as small Craft graphs on host;
  run Torch session numerics against reference math, then compile one block and run on
  device under `/data/tiiny-ops/nemochonk/`.
- Identify missing XH2 ops (SSM scan/conv, indexer top-k, hyper-connection) and decide
  decomposition vs. unsupported-feature fallback; report blockers early.

### M3 — full 128K package correctness

- Export all 40 blocks at 128K with SSFP4 and the NPU resident/CPU overflow split.
- Validate tokenizer, logits at fixture positions, greedy output against the oracle
  (respecting the GGUF context cap for short prompts; verify long-context behavior
  separately from base config/training expectations).
- Run all overflow and resident paths; check memory headroom (NPU pool and CPU RSS),
  fallback behavior and error handling when the NPU pool is occupied.
- Only after correctness, measure layer/block times, CPU overlap, decode tok/s and
  prefill; then try 256K and 512K and record actual memory/runtime against the table.

## Open questions and risks

1. **Architecture mapping**: 72 base layers → 40 GGUF blocks; exact block schedule,
   tensor names, shared expert, hyper-connections, and DSA/indexer/SSM state layouts must
   come from the PR/modeling source.
2. **Long context**: GGUF caps at `-c 2048` despite metadata claiming 1M. Confirm model
   context/rope/indexer behavior and whether the GGUF cap is a llama.cpp limitation or a
   model limitation. 128K is the stated target; do not promise it before checking.
3. **Oracle**: base checkpoint is not directly loadable by llama.cpp and non-experts are
   BF16 while `MXFP4_MOE` GGUF is quantized. Define the reference output and tolerance;
   near-tie flips between MXFP4 and SSFP4 are expected.
4. **Expert cache policy**: static vs dynamic expert placement, per-layer vs global
   capacity, and how routing traces affect `f`/overflow. Measure real routing before
   assuming uniform distribution.
5. **Async overlap feasibility**: whether router indices can be exported cheaply from
   the NPU graph and whether CPU overflow for layer L can overlap NPU layer L/L+1.
   Without overlap the CPU cost is additive.
6. **Compiler op coverage and scale**: SSM scan/conv, DSA indexer top-k, FP8 indexer,
   hyper-connections, and a 95 B/28-MoE-block graph. Test early, small.
7. **CPU tier integration**: the 165 µs benchmark kernel is standalone; production needs
   a thread pool, weight loading/layout, task batching and a robust zero-overflow path.
8. **Quant recipe**: which non-expert components stay FP16/BF16/FP8 and whether shared
   experts use SSFP4 or higher precision; keep memory math and accuracy trade-offs
   explicit once measured.
9. **Disk/time on host**: base download is ~63 GB and conversion is CPU-heavy; clean
   scratch and container artifacts after each stage.

## References on this branch (`nemochonk` based on `nanbeige-upstream`)

- `docs/models/llm/porting-playbook.md` — XH2 decode bottleneck, compiler/op-surface
  findings, and porting checklist.
- `docs/models/llm/nanbeige.md` — Nanbeige package, context builds and large-context guard.
- `docs/plans/2026-12-14-nanbeige-gguf-port.md` and
  `docs/plans/2026-12-15-dflash-sampling-perf.md` — Nanbeige design/measurements.
- `tiiny_export/core/gguf_checkpoint.py` — GGUF → FP16 checkpoint front-end.
- `tiiny_export/exporters/llm/nanbeige/` — exporter structure and Craft graph patterns.
- `tiiny_export/exporters/llm/nemotron_h/` and `qwen3_moe/` — closest hybrid SSM and
  MoE references.
- `tiiny_export/vendor/tiiny_example/tiiny_example/llm/nanbeige_dflash/` and
  `tiiny_export/vendor/tiiny_example/tiiny_example/common/runtime/` — ported
  `tiiny_runtime` session wrapper.
- `tiiny_export/vendor/tiiny_craft/` — Craft backend/SSFP4/PipelinedTe implementation.
- Existing device package: `/data/tiiny-ops/nanbeige/nanbeige43-3b-256k` (reference for
  package layout and validation commands); leave it intact.

## First actions for the next agent

1. Open a `nemochonk` working branch from `origin/nanbeige-upstream`, read the
   playbook/Nanbeige plan, then inspect llama.cpp PR #35028 + base modeling code and write
   the tensor/block mapping into this document.
2. Build llama.cpp CPU and run `MXFP4_MOE` at `-c 2048`; capture a small oracle fixture
   and resolve the long-context question (what the 128K target requires).
3. Implement and unit-test the MXFP4-aware converter against one expert and the config /
   tokenizer metadata; then start with a single-block graph before attempting a full
   export. Stop and report if SSM/indexer/hyper-connection ops are missing from XH2.
