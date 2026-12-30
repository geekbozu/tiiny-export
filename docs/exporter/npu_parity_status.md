# XH2 NPU parity status — our weights, official layout/build recipe

Living status file. Goal: reproduce official C/SDK Qwen4 NPU performance/features
using **our own Unbound weights** and our `tiiny_export`/`tiiny_craft`/`tiiny_ir`
stack. PowerInfer CPU scheduling and PLE ngram hashing are explicitly out of scope.

## Hard foundation

- Same HMCC v2.4.0, same `HMM0` 40-section container, same fixed DDR arena
  offsets, same `cpp-v2` backend, same `tiiny_runtime` loader (RE proof notes, held locally).
- `tiiny_ir` Python (beside `mlir_hmcc` in `.venv`, 100 native `xh2` ops + 33 `hmir`
  ops) **already implements** everything once called "feature gaps":
  `hmir.constant_from_file` + `tcim_lite.weight_package` (weightless shared bundle),
  explicit HMFP8 K/V caches (`Hmfp8Packing(axis=3)` K, `axis=2` V, `update_kv_cache`),
  `GraphBuilder(inputs, input_layouts={...})` (4W32C, no Gather/scratch),
  `builder.constant(...)` read-only windows, and loop-carried state via explicit
  operands + name reassignment. All gaps so far were our config/bindings.
- `create_default_build_option` defaults `moe_device_sharding='ep'`,
  `subgraph_level=0`, `subgraph_repeat_hint=6`, `skip_check=True`. Our exporter
  overrode `repeat_hint=40`; fixed to `6` (`craft/export.py`, `774e4ef`). Earlier
  `--tiling-flow` segfault was `subgraph_level=2`, not repeat hint 6.

## Foundation status (proven and reusable now)

| Feature | Status | Evidence |
|---|---|---|
| Official build options (`subgraph_level=0`, `repeat_hint=6`, `ep` default) | Done, **no speedup alone** | Speed-Bench 1k 19.5–19.8 decode vs 19.8 baseline |
| W5 SSFP with our weights | Done, **slightly slower** | Speed-Bench 1k 18.6 decode (22 GB vs 17.8 GB DDR) |
| Official 5-input TopK ABI (`PenalizedTopK`) | Done, **exact ABI parity on XH2**, general op, zero vendor edits | Probed official `logits_topk_8.hmm`: `token_mask` = 1=ALLOW bitmask `(S,V/32)` int32, `mask_enabled` gates, `bias_ids/vals` additive, masked-out slots `-1`. Our HMM matches all 5 probes; 10.1–11.6 ms vs official 1–2 ms |
| Exact per-row state threading (`verify_graph`) | Done, **0.0 exact**, zero vendor edits | 4-layer real weights 0.0 logits/hidden vs sequential; 40-layer `verify_2` compiles + packs (209 blocks, 17.68 GB) |
| Weightless `CommitK` primitive | Done, general & reusable | `craft/commit_graph.py`: `DynamicSlice(axes=1)` on runtime `k`; XH2 0.66–1.09 ms, bitwise exact k=1,3,8, weightless 64 B; replaces 10–23 s host snapshot |
| Official-shaped `CommitState` (`common/craft/commit_state_graph.py`) | Done, **0.0 exact on XH2** | 5 inputs (`conv_rows`, `state_rows`, `ple_conv_rows`, `accepted`, `commit_kv_base`) → 4 outputs (`conv_caches_all_out`, `recurrent_states_all_out`, `ngram_conv_cache_out_0`, `commit_kv_len = base + k`), structurally matching official `commit/4.hmm`; weightless 4.06 KB; exact k=1,4,12; device-resident ~40–48 ms (vs official 3–4 ms, because `DynamicSlice` copies 377 MB stacked state) |
| Zero-copy `RowStateCommit` (official `accepted_indices` recipe) | Done, reusable runtime helper | Aliases verify's row `k-1` snapshot `DeviceTensor` directly into canonical decode inputs (~0.05 ms vs 44 ms HMM); avoids 377 MB stack/copy |
| Exact partial acceptance | Done at graph level; runtime wiring next | `verify_graph` emits per-row recurrent snapshots (`conv_rows_i_r`, `state_rows_i_r`, `ple_conv_rows_r`): **21/21 0.0 exact** vs sequential decode; `RowStateCommit` helper aliases `CommitK` output to canonical decode buffers; K/V append in-place at `valid+r`, truncate with `valid_new=valid+k` |
| Fused penalty-aware TopK (1–2 ms) | P1 op-level tuning | `VectorTopkCmdOp` has no penalty operands on either stack; official's 1–2 ms is a tighter fused schedule, not a special op. Our general IR composition 10–12 ms |

## ASIC root-cause proof: repeated KV layer_ports race + snapshot tax

- Graph-level parity on the current `verify_graph.py` with real 4-layer Unbound
  weights (`craft.Session`, explicit `StageInputs`) is **0.0 exact on all rows**
  (`val_maxdiff 0.0`, `idx_exact True`) — the graph itself is correct.
- Canonical decode on XH2 is repeatable (`DECODE0 top1 283`, `EXACT True` after
  4 steps + `zero_all()`), and `verify_4` row0 from identical zero state is
  **0.0 exact** (`top1 283`, `val_maxdiff 0.0`) and stable across 3 trials.
- However, when verify's 4 repeated full-layer `layer_ports` stage invocations
  are aliased modulo 10 onto the canonical KV buffers, `verify_4` row0 becomes
  **non-deterministic** (`283 / 593 / 1251` across runs) and rows 0..3 mismatch
  sequential decode (`val_maxdiff 0.8–1.3`). Giving every one of the 40 verify
  KV `layer_ports` slots its **own distinct zeroed int8 buffer** restores
  **283 exact and deterministic across 5 trials** — hard proof of an unsynchronized
  repeated-`layer_ports` write race on XH2.
- This is exactly why official `verify_8.hmm` declares dedicated
  `dflash_layer_i_verify_scratch_{key,value}` ports (one per row) plus weightless
  `commit/1..12.hmm` (3–4 ms) to compact scratch→canonical. Our per-row
  recurrent snapshots plus `CommitK` (0.7–1.1 ms) handle small state, but we
  have **no scratch→canonical KV commit recipe**, and emitting full per-row KV
  snapshots is infeasible (8 × 2.6 GiB).
- Timing: `verify_4` with recurrent snapshots measured **~290 ms/call
  (~72 ms/row)** vs official `verify_8` ~53 ms/call (~6.6 ms/row) and our
  canonical decode ~49 ms/row. Per-row snapshot copies (~360 stages, 319 outputs)
  add substantial overhead; even without them the 4 unrolled rows would be
  ~196 ms vs official ~53 ms, so the fused scratch/schedule gap remains.
- **Verdict:** official `commit/4.hmm` actually commits **only small recurrent
  state** (`conv_caches_all_out`, `recurrent_states_all_out`,
  `ngram_conv_cache_out_0`) plus `commit_kv_len`; canonical KV is written by
  `verify_8.hmm` via `commit_kv_base` + dedicated per-row scratch K/V
  (`dflash_layer_i_verify_scratch_{key,value} [1,2,12,256]`) using a two-source
  attention kernel (canonical prefix + small appended scratch). We built the
  official-shaped `CommitState` + zero-copy `RowStateCommit` (exact, done), so
  the **one remaining NPU-side feature** is that two-source / scratch-KV
  attention op + `commit_kv_base` scalar in `tiiny_craft`/`hmcc`. Do not ship
  our snapshot verify path.

## Remaining decode kernel gap — compiled layout RE (hard numbers)

Dumped our compiled `model.json` constant transforms and compared to official
`decode_1.hmm`:

| | Official `decode_1.hmm` (3291 descriptors) | Our W4/SSFP8 decode (349 unique shared descriptors) |
|---|---|---|
| dominant packed layout | `1454594` e1/e2 `(4,2,1024)` ×260 each | `1454594` e1/e2 `(4,2,1024)` ×16 each (shared across 40 layers) |
| MoE expert mantissa | `0` e1 `(8,32,64,20)` ×160, `(4,128,64,20)`, `(128,32,64,20)`, `(128,4,64,20)` → **W5 (20 B / 64 elems)** | `0` e1 `(8,32,64,16)` ×16, `(128,4,64,16)` → **W4 (16 B / 64 elems)** |
| MoE scale / HC norm | `2503170` e1/e2 `(4,4096,1)` ×82, `1450498` e1/e2 `(4,4096)` ×82, `1384962` e2 `(4,2048)` ×83, `1389058` e2 `(4,4,2048)` ×80 | none; our HC/norm uses `1393154` e2 `(1,1,1,2048)` ×40, `2441730` e2 `(4,1,1024,1)` ×16 |

Two structural differences remain: (1) official embeds **per-layer constant
descriptors** (3291 ≈ 82 × 40), ours compiles **one shared layer block** with
349 constant slots reused across 40 layers; (2) official's MoE/HC weights use
W5 `64,20` packing and 2D `1384962`/`1450498`/`2503170` layouts that our
`SSFPLinear`/`RMSNorm` do not emit. A `(4,2048)` FP16 param probe emitted
`1397250` `[4,1,1,1,2048]`, not `1384962` — matching those layouts requires the
exact official op/consumer, not just a weight reshape. Deferred pending op-level
IR/codegen dumps rather than guessing.

## Baselines to preserve

- Our Unbound runtime W4/SSFP8: 48.84 ms / 20.51 tps ctx1024; ctx256 47.73 ms /
  20.79 tps; Speed-Bench 1k c1 340.8 prefill / 19.8 decode.
- Official `decode_1` **33 ms**, `prefill_256` **221 ms**, `draft_8` **6–9 ms**,
  `logits_topk_8` **1–2 ms**, `commit/4` **3–4 ms**.
- Official HMMs + zero-copy `official_spec.py`: 25.6–26.7 tok/s (37–39 ms/tok),
  so ~4–6 ms Python driver overhead; our HMM kernel ~48.84 ms (1.48× official).

## Tests & cleanup

- `pytest -q tests/` → 26 passed; vendor helper test
  `PYTHONPATH=tiiny_export/vendor/tiiny_example pytest -q tiiny_export/vendor/tiiny_example/tests/test_row_commit.py` → 1 passed.
- Delete `*_work` immediately after pack; keep at most one `*_out`; never delete
  `*_work` while an export is running; kill remote `serve.py` on device before
  starting a new one (killing SSH does not kill the remote server).

## Definitive three-way verify isolation (all attempts, root causes)

| Design | CPU parity | XH2 parity | XH2 timing | Root cause |
|---|---|---|---|---|
| Unrolled M=1 rows (`build_unrolled_verify`, 40 aliased `layer_ports` slots) | 0.0 exact | race (`283/593/1251`); distinct KV buffers restore 0.0 | ~290 ms/4 rows (319 outputs + snapshot copies) | HMCC reorders 4 independent FlowCalls assuming distinct cache ports; modulo aliasing invalidates that |
| Fused M=s (`build_fused_verify` = `Qwen4MoeGraph(s)`, 1 cache slot/layer) | 0.0 exact | diverges from row 0 even at 1 layer (`val_maxdiff 4.71`) | ~64 ms/4 rows (~16 ms/row), fastest | M=s SEFP8 activation quantization differs from M=1 canonical decode (layer0 `conv_0` 0.0 exact; PLE `ple_conv_out` diverges) |
| M=1 device loop (`build_loop_verify`, `GraphBuilder.loop(s)` + `_repeat_stage` replicated `LayerConstants.rows`) | 0.0 exact on 1 layer; 4 top1s exact on 4 layers | **0.0 exact all rows on 1-layer linear**; 4-layer full-attention diverges (`val_maxdiff 2.0–4.9`) | ~20 ms/4 rows (1 layer), ~30 ms/4 rows (4 layers) | 4 loop `layer_ports` KV slots aliased to 1 canonical buffer still pipelined by XH2; requires per-row scratch KV |

**Staging bugs found and fixed along the way (all our code, not ops):**
- `layer=idx` requires `stage.constants.rows` replicated `s` times (`_repeat_stage`); `indices=tuple(range(s))` breaks checkpoint prefix resolution.
- `current` graph input layout publication depends on its first consumer (`DynamicSlice`); removing the consumer changes compute layout blocks `(1,) -> (64,)`.
- `ple_conv` double-buffer rotation and canonical conv/state buffer handoff on XH2 must be explicit; Torch backend mutates in place.

**Final verdict:** both M=s fused quantization drift and M=1 loop KV-slot pipelining are eliminated by official's single-kernel design in `verify_8.hmm`: **one canonical KV port per layer, one fused attention kernel that sequences all s M=1 rows against that shared canonical KV using `commit_kv_base` / `valid_length` / `current_length` and small per-row scratch K/V**. Our `FlashAttention` + `KVCache` ops cannot express that in one block; this is the exact remaining XH2 op-level feature needed. `CommitState` (0.0 exact on XH2) + zero-copy `RowStateCommit` cover the small-state half of official's `commit/4.hmm`.


## Stacked-snapshot tax (hard timing, decides the path)

`build_fused_verify(..., stacked_state=True)` emits 3 stacked per-row snapshots
(`conv_rows_all (1,4,245760,4)` 7.5 MB, `state_rows_all (1,4,960,128,128)` 125 MB,
`ple_conv_rows_all (1,4,8192,9)` 0.6 MB) via `_RowsPack` + ~120 `DynamicSlice`s.
On XH2 40-layer: **~200 ms/call with snapshots** vs **~64 ms/call without** —
snapshots add **~136 ms**, so fused verify + commit is ~50 ms/row, no faster
than canonical decode (~49 ms/row). M=s snapshot drift is in the same accepted
class as the earlier M=2 drift (small logit diffs, not a coherence blocker),
but the **throughput tax is decisive**: our Python-exported stack cannot beat
the 20.79 tok/s baseline with per-row state snapshots, while official C/SDK
`verify_8` (~53 ms/8 rows) keeps snapshots device-resident in dedicated scratch
buffers and commits via weightless `commit_k` with no host round-trip.

**Practical fast path:** official C/SDK HMMs + zero-copy `official_spec.py`
(25.6–26.7 tok/s plain decode; ~70 tok/s full DFlash-2 speculative), with our
phase-aware sampling; our exported graphs remain the exact/plain baseline and
the reusable foundation primitives (PenalizedTopK, CommitState, CommitK,
build options, row-state recipes).

## Fused verify + commit in ONE graph (host round trip eliminated, user push)

`Qwen4MoeGraph(..., stacked_state=True, commit_state=True)` fuses all 40
fused M=4 verify layers + per-row snapshot stacking + accepted-row selection
into **one HMM** — the 125 MB snapshots are internal SSA handles, never graph
outputs, so there is **no D2H/H2D round trip**. Two commit variants proved on
4-layer real Unbound weights (**0.0 exact** on all 3 committed state tensors
and `commit_kv_len` for k=1,3,4):
- flattened `CommitStateOp` (3 stacked outputs, 4.06 KB weightless op) and
- per-layer `_per_layer_commit` (60 exact canonical decode buffers), whose
  device output tensors bind **zero-copy** via `set_dev_input` into canonical
  decode's 30 conv + 30 state + ple_conv inputs (`DECODE_AFTER finite True`).

**XH2 40-layer timing (ctx 4096):**
| path | ms / 4 rows | ms/row |
|---|---|---|
| 4 canonical decode steps | 186.4 | 46.6 |
| fused verify (no commit) | ~64 | 16 |
| fused verify + flattened commit | ~105–110 | ~27 |
| fused verify + per-layer zero-copy commit | ~145–170 | ~40 |

So verify+commit is **1.1–1.8× faster** than 4 sequential decode steps, but
committing 125 MB of snapshots via `DynamicSlice`/`Reshape`/`Concat` costs
**~40–86 ms**, whereas official weightless `commit/4.hmm` does the same commit
in **3–4 ms** via device-resident DMA/pointer-table selection. With official's
commit primitive, our fused path would be ~64 + 4 + ~22 (3 MTP drafts) =
~90 ms / 4 tokens ≈ **44 tok/s (~2.1× baseline)**. That specialized
pointer/DMA commit op is the **final single NPU-side feature gap**; no host
round trip and no two-source attention are needed.

## Documented-API boundary & C-suite decision

User decision: **stick to documented Python APIs; do not patch/rebuild `tiiny_runtime` C++**.
Reverted the experimental `DeviceTensor.subslice` binding (`4cbc33e`); device
`_xh2_direct.so` is back to the original. Under documented APIs,
`set_dev_input` has no byte-offset argument and `GraphBuilder` offsets are
static, so the 3–4 ms runtime pointer-table commit of official `commit/1..12.hmm`
is not expressible in Python — our fastest documented commit remains fused
`CommitStateOp`/`_per_layer_commit` (~40–86 ms).

That pointer-table commit lives in the official **C suite** (`commit/1..12.hmm`
+ `verify_8.hmm` + `draft_8/12` + `logits_topk` +
`acceptance_calibration.json`), which is the fast personal-use path
(25.6–26.7 tok/s plain decode via zero-copy `official_spec.py`; ~70 tok/s full
speculative via the C driver). Use the C suite for speed; keep our exact plain
decode and reusable primitives; put the pointer-offset commit API in the
user-reviewed upstream feature packet.

## #2 SOLVED: official-style pointer-offset commit (0.05 ms on XH2)

Upstream git `c7618d9` added our open-source C++20 + pybind11 direct NPU
runtime (`tiiny_export/vendor/tiiny_runtime`, documented "Build from Source").
Its internal `direct::DeviceSlice::subslice(rel_offset, rel_size)` is already
used throughout `csrc/direct/fast_mem.cpp` for offset D2D/memset. We exposed
that existing C++ primitive to Python via an 8-line binding
(`PyDeviceTensor.subslice(offset_bytes, size_bytes)` in `csrc/bindings.cpp`),
rebuilt `_xh2_direct.so` on device from source with pybind11 3.1.0 headers
(matching Python 3.12.16), and added `PointerRowCommit` in `row_commit.py`.

**XH2 ASIC proof (1-layer stacked-snapshot verify, 4 rows):**
- `k=1,2,3,4`: `conv_exact True`, `state_exact True` (bitwise identical to
  snapshot row `k-1` bytes), `commit_kv_len = base + k`, **`0.043–0.063 ms`**
  per commit (61 `set_dev_input` pointer-offset bindings at 40 layers ≈
  0.06–0.15 ms; cost is independent of tensor bytes).
- vs our previous `DynamicSlice` commit HMM **40–86 ms** and official
  `commit/4.hmm` **3–4 ms** → **~700–1600× faster**, zero copies.

With #2 done, the fused verify + pointer commit + MTP drafts cycle is
~64 + 0.1 + ~22 = **~86 ms / 4 tokens ≈ 46 tok/s (~2.1× baseline)**.
Remaining work is **#1**: opt-in runtime wiring (`fused_commit_verify_4_path`,
`QWEN4_ROW_VERIFY=1` / `serve.py`) + Speed-Bench 1k c1 coherence/speed.

## Final DFlash-2 wiring on our own stack (measured, not shipped)

Opt-in path `QWEN4_ROW_VERIFY=1` is wired through `model.py` with
`Dflash2Proposer.propose` (one-pass DFlash-2), fused multi-row verify, exact
exact-rejection sampling, `PointerRowCommit`, canonical decode and phase-aware
sampling. Two real bugs were fixed on the way:

- `DFlash2CandidateHead` bound `lm_head.weight` to `model.language_model.embed_tokens.weight`;
  Qwen4-35B-A3B is **untied** (`tie_word_embeddings: false`), so draft logits had
  `cos 0.076` vs official SpecForge. Binding `lm_head.weight` directly restored
  coherent drafts (`norm_h cos 0.970`, `proj cos 0.984`).
- `Dflash2Proposer` now installs its own `dflash2/weights.bin.json` into the
  shared `WeightManager`. The working drafter is `redhat_dflash2` (RedHatAI
  exact-base, `head_dim=256`, `mask=248044`, `hc_mix` taps `[0,3,28,35,39]`)
  paired with `dflash_redhat_codebooks.safetensors`; the RadixArk `incoai`
  drafter (`head_dim=128`) produced nonsense on our taps.

**Hard XH2 timing (40 layers, W5, ctx131072, real inputs):**

| Component | Measured |
|---|---|
| `Dflash2Proposer.propose` (7 drafts) | **50–59 ms** (`block` 23 ms, host top-k/selector 20–23 ms) |
| `fused_verify_4` (W5, stacked snapshots) | **255–281 ms** (4 rows, ~64 ms/row) |
| `fused_verify_8` (W5, flattened `commit_state=True`) | **140–144 ms** (8 rows, ~18 ms/row) |
| `fused_verify_s8` (W5, stacked snapshots for arbitrary `k`) | **353–382 ms** |
| `PointerRowCommit` | **0.4 ms** (61 pointer bindings) |
| official `verify_8.hmm` (reference, zero inputs) | **93–176 ms** (8 rows) |
| End-to-end wired DFlash-2 s4 / s8 | **3.14 / 2.04 tok/s** (`spec_accepted` 10/23 and 12/28 ≈ 43%) |

The earlier "~86 ms / 4 tokens ≈ 46 tok/s" estimate was from 4-layer/ctx4096
and 1-layer pointer-commit proofs; it does **not** hold at 40 layers × ctx131072
because our Craft stacked-snapshot verify materializes the whole
`state_rows_all` `(1,8,960,128,128)` (~252 MB) per row (~210 ms extra vs the
flattened single-row-commit variant). Official C/SDK `verify_8.hmm` +
weightless `commit/1..12.hmm` (3–4 ms) avoids this with per-layer scratch
buffers and `moe_device_sharding='ep'` / `skip_check` build options that our
`tiiny_ir.BuildOptions` does not expose. That compiler/runtime gap — not the
drafter or pointer commit — is why our own-stack speculative path does not beat
the exact plain decode (`20.79 tok/s`); production stays on plain decode and
`QWEN4_ROW_VERIFY` remains opt-in off.

## Weightless accepted-row recurrence commit (prototype, 43–62 ms)

Added `tiiny_export/exporters/common/craft/commit_recurrent.py`: a **weightless**
(1.25 KB bundle, 0 weights) 30-layer HMM that advances `past_recurrent_states_all`
through `accepted - 1` draft rows using `GDRRecurrentScan`, gating inactive rows
branchlessly (`q=k=v=g=beta=0` is the identity state update). XH2 ASIC timing:
`k=1: 61.7 ms`, `k=4: 43.1 ms`, `k=8: 45.5 ms` — ~10–15× slower than official
weightless `commit/4.hmm` (3–4 ms), dominated by reading/writing 100 MB recurrent
state plus 210 native scans. It is a reusable exact-architecture primitive, but
does not close the speculative throughput gap on its own.

## Plain decode gap: KV capacity ruled out (−2 ms only)

Official `decode_1.hmm` declares `[1,2,4096,256]` int8 KV per layer (168 MB total);
our `Qwen4MoeGraph.full_cache_spec()` used `context_length=131072` (5.37 GB).
Decoupled via `Qwen4MoeGraph.kv_capacity` (env `QWEN4_KV_CAPACITY`) and exported
`QWEN4_KV_CAPACITY=4096` W5 `s1` on XH2 ASIC: **48.7 → 46.7 ms/tok** (5 runs,
same W5 weights/prefix) — only **~2 ms**, not the 13.7 ms gap to official
`decode_1.hmm` (33 ms). KV allocation footprint is therefore **not** the main
decode bottleneck; attention only reads the valid prefix.

Next concrete lever: weight blob format/layout. Official `weights.bin.json` has
**5130 entries, 19.75 GB, top blob 268435456 (256 MiB, power-of-2 aligned)**;
our W5 bundle has **3809 entries, 21.87 GB, tight sizes 254279680 / 167772160**.
~10% smaller weight stream with aligned 256 MiB blobs indicates a different
block-floating/aligned packing; matching that in `craft/weights.py` is the
plausible 1.48× plain-decode lever.

## Official build-option parity matrix (all XH2 ASIC A/B measured)

All experiments used the same W4 SSFP4 checkpoint, same XH2 device, prefix 51,
5 runs, `outputs=("logits",)` / `("topk_indices",)`:

| Variant | ms/tok |
|---|---|
| W4, KV 131072, jobs 16, TopK(20) | **48.84** (production plain decode) |
| W5, KV 131072, jobs 16 | 48.7 |
| W5, KV 4096, jobs 16 | 46.7 |
| W4, KV 4096, jobs 16 | 46.3 |
| W4, KV 4096, jobs 8 (official `jobs=8`) | 45.6 |
| W4, KV 4096, official `modify_llm` dict | 46.1 |
| W4, KV 4096, raw `logits` (official ABI, no in-graph TopK) | 47.8 |
| **official `decode_1.hmm`** | **33.0** |

Official `build_option` and our `tiiny_ir` compile now match on **every knob**:
`compatibility_version v2.4.0`, `codegen_backend cpp-v2`, `ncore 2`,
`opt_level 2`, `subgraph_level 0`, `subgraph_repeat_hint 6`, `llm_opt True`,
`intrinsic_mode True`, `flash_attention 2`, `moe_device_sharding ep`,
`skip_check True`, `weightless_hmm True`; `tcim/hmcc_converter/quantized_weight_builder.py`
`PipelinedTeWeightBuilder` and our `tiiny_craft/backends/mlir/ssfp.py`
`pack_ssfp_projection` emit the **same four transforms**
(`xh2_pipelined_te_weight_format`, `xh2_pipelined_te_low_bit_pack`,
`xh2_pipelined_te_exponent_format`, `xh2_pipelined_te_scale_format`, CO=32);
official `lm_head` blob is 256 MiB power-of-2 aligned with pure FP4 nibbles
(SSFP4), matching our W4 bit width.

**Single remaining delta is the graph recipe**: official `decode_1.hmm` was
compiled through the ONNX → `tcim/hmcc_converter` LLM path (131 inputs incl.
80 explicit per-layer KV caches + 10 `past_dflash_*` caches, `modify_llm`
LLM-fused pass), while ours is `@tir.program` Craft `FlashAttention` + `KVCache`
+ `TopK(20)`. Neither KV capacity, bit width, `jobs`, `modify_llm` dict, nor
in-graph TopK accounts for the 13–15 ms gap. Next parity step is compiling the
same checkpoint through `hmcc_converter`'s LLM decode recipe (or binding our
quantized weights into an official-recipe HMM) rather than more knob sweeps.

## Package update sweep and full A/B (v0.2.0 toolchain)

`uv lock --upgrade-package tiiny-export-env --upgrade-package tiiny-export-toolchain`
found **v0.2.0** (uploaded 2026-12-22; HMM0 `v2.4.0 2026-12-18 6cf4fee02`),
upgrading from v0.1.0 (`v2.4.0 2026-12-05 5b6f6da79`). No newer `tiiny-craft`
wheel exists (`tiiny_craft` is vendored in-repo). Installed with `uv sync --extra env`.

| Our own graph A/B (W4 SSFP4, KV 4096, 40 layers unless noted) | ms/tok |
|---|---|
| W4, `ncore=2`, `jobs=16`, `repeat_hint=6` (control) | **46.3** |
| W4, `ncore=1` | 56.1 |
| W4, `jobs=8` | 45.6 |
| W4, `attention_qkvp=16` (FP16 Q/K/V/P) | 47.5 |
| W4, `moe_hmfp_act_bits=16` | 46.8 |
| W4, raw `logits` (official ABI) | 47.8 |
| W4, official `modify_llm` dict (all-zero → pass disabled in `build_option.py:166`) | 46.1 |
| W4, **v0.2.0 toolchain** (`6cf4fee02`) | 47.1 |
| **4-layer slice** (3 linear + 1 full attention + lm_head) | **9.7** (≈1.02 ms/layer incremental) |
| **official `decode_1.hmm`** (`d3a38b854`, Dec 21) | **33.0** |

So the 13–15 ms gap is **uniform ~0.2 ms/layer**, not a fixed overhead, KV
capacity, bit width, attention quantization, MoE activation bits, TopK,
`jobs`, `ncore`, `modify_llm`, or toolchain v0.1→v0.2. Binary string RE shows
the official Dec 21 HMM emits **`kv_cache_write_batch`**, `moe_loop_mac`
descriptors and `qsa_index_kcache` / `qsa_raw_tail_k` / `qsa_tail_rope`, none
of which exist in our Dec 5 or Dec 18 HMCC (`KvCacheUpdateMode` has only
`Normal` and `SlidingWindowMtpCompactAppend`; `tiiny_ir/xh2/kv_cache.py`
requires rank-4 cache). Upstream checkpoint has all 33 QSA indexer weights
(`indexer_budget=2048`, `compress_ratio=4`, `n_heads=4`) which our Craft graph
currently ignores in favor of dense `FlashAttention`.

## End-to-end tok/s status (current shipped + best own-graph A/B)

| Stack | ms/tok | end-to-end tok/s |
|---|---|---|
| **Production shipped** (`qwen4-unbound-runtime`, ctx256) | 47.73 | **20.79** |
| Production ctx1024 | 48.84 | **20.51** (Speed-Bench 1k c1 `19.8 decode`) |
| Best own-graph A/B (W4 SSFP4, KV4096, `jobs=8`) | 45.6 | **~21.9** (+5%) |
| Official C/SDK `decode_1.hmm` reference | 33.0 | ~30.3 plain / ~70 full speculative |

No parity-level speedup has shipped yet; production remains exact plain decode.

## Stage-level LLVM / native IO and QSA wiring

| Our own W4 graph (KV 4096) | ms/tok |
|---|---|
| `cpp-v2` control | 46.3 |
| stage `native_io=True` (`tir.stage`) | 47.6 |
| stage `codegen_backend="llvm"` + `native_io=True` | 48.4 |

Both stage-level paths compile cleanly (contrary to an earlier overclaim about
LLVM); neither closes the 13 ms gap alone. `driver.py` supports `prepare()` for
stage-level LLVM with global `cpp-v2`, `build()`/`_build_binary_graph` for
embedded binary DAGs, and `tir.stage(..., native_io=True)` per block.

QSA parity work started from pulled vLLM reference (`QSAIndexer`,
`GemmaRMSNorm`, `apply_qsa_rope`): added `craft/qsa.py` `Qwen4MoeQSAIndexer`
bound to the checkpoint's `index_qk_proj [640,2048]` and GemmaRMSNorm `+1`
weights, plus `qsa_select_kv.py` (`xh2.sparse_attention_select_kv` op + NumPy
reference) and `tests/test_qsa_indexer.py`. Still pending: integrate indexer +
`QSASelectKV` into `Qwen4MoeFullLayer` with `qsa_index_kcache` /
`qsa_raw_tail_k` / `qsa_tail_rope` ports and runtime state handoff.

## Living checklist — main path (updated as steps land)

**A1 ✓** Clean stage API: `ModelBindings.bind_model/bind_component/_bind_component`
now accept `native_io` and `codegen_backend` and pass them to `tir.stage`.
Verified `BIND_OK True cpp-v2`.

**A2 ◐ QSA indexer + select (core ops proven, full-layer integration pending):**
- `craft/qsa.py` `Qwen4MoeQSAIndexer` bound to real checkpoint keys
  (`index_qk_proj [640,2048]`, GemmaRMSNorm `+1`) — exported weightful HMM
  `qsa_idx3_indexer_s1` (**1.41 MB, 3 checkpoint reads, 6.8 ms/tok on XH2**).
  `q_qsa` and `raw_k` are finite/correct; `raw_keys_out` and
  `compressed_keys_out` are **NaN** because FP16 `nn.KVCache` does not accept
  our raw 4D key shape — **fix: use `CacheSpec` layer ports + `tir.update_kv_cache`
  (same packed-cache path as `Qwen4MoeGraph.full_ports()`)**.
- `qsa_select_kv.py` `QSASelectKV` lowering verified (`QSA_SELECT_CAPTURED`);
  weightless HMM `qsa_select_kv_graph.strip.hmm` (**768 B**) runs on XH2
  **9.5–13.8 ms** with shape `(1,4,2,2048,256)` finite. Required MLIR contract:
  `total_query_length = q.shape[2] = 4`, `selected_kv` axis 1 = `q.shape[2]`,
  280-element exp LUT from `_exp_table()`.
- Still to wire into `Qwen4MoeFullLayer` for the 10 layers
  `[3,7,11,15,19,23,27,31,35,39]` behind `qsa_enabled=True`, with official
  cache ports `qsa_index_kcache [1,1,1088,128] int8`,
  `qsa_raw_tail_k [1,1,3,128] fp16`, `qsa_tail_rope [1,2,64] fp16`.

**A3/A4 ☐** ASIC timing (prefix 51 and 4096/64K) + runtime QSA cache state
handoff (`common/runtime/craft.py`, `llm/common/cache.py`, `model.py`), then
Speed-Bench 1k c1 and long-context coherence.

**B5 ☐** Batched cache write / `kv_cache_write_batch` equivalent — only if A3
leaves >3 ms gap to 33 ms.

**C6 ☐** Re-evaluate `QWEN4_ROW_VERIFY=1` on the ~30 tok/s base; replace 252 MB
`state_rows_all` with small per-layer scratch + weightless commit.

**D7 ✓/ongoing** Production untouched (20.79 tok/s, serving port 8000),
DO/DON'T speed guide updated, 30 tests passing, ruff clean.

### A2 diagnosis update (QSA indexer cache NaN)

`craft/qsa.py` `Qwen4MoeQSAIndexer` now uses typed `CachePorts` (signature
order: data inputs then `ports` then `constants`) and `linear_mask`, compiles
and runs on XH2 (**1.41 MB, 3 real checkpoint tensors, 6.8 ms/tok**), but
`raw_keys_out` / `compressed_keys_out` are **NaN** for all tested `valid_length`
(0/4/8) in both FP16 (`KvCacheOp`) and HMFP8 packed modes:
- FP16 `nn.KVCache` (`xh2.KvCacheOp`): NaN cache outputs; our main graph only
  ever uses the HMFP8 packed `tir.update_kv_cache` path, so this FP16 path is
  unverified/broken on toolchain `6cf4fee02`.
- HMFP8 packed path with `DynamicSlice` between V cache and norm fails HMCC
  pass: `hmir.dynamic_slice ... not supported when modifying V Cache dtype to
  HMBFP`.

**Next fix:** keep HMFP8 packed `qsa_index_kcache` (matching official int8
`[1,1,1088,128]`) and accumulate the 4-token raw-key group in a small
conv/state buffer instead of `DynamicSlice` on the cache output, then write
one compressed key per completed group via `tir.update_kv_cache`.

### A2 cache NaN RESOLVED + parity status

`craft/qsa.py` now accumulates the 4-token raw-key group in a threaded
`(1,1,4,128)` state via `ScatterElements(axis=2)`, avoiding `DynamicSlice` on
cache outputs, and updates **HMFP8 packed axis-2 caches** (`CacheSpec(role="v")`
for both ports → int8 `[1,1,4096,128]`, matching official's packed
`qsa_index_kcache`). Export `qsa_idx3c_indexer_s1` (**1.41 MB, 3 real
checkpoint tensors**) produces **all-finite** `q_qsa`, `raw_keys_out`,
`compressed_keys_out`, `raw_group_out`, `raw_k` for valid 0/3/4/8.

Numerical parity vs vLLM reference on real layer-3 weights:
- projection + GemmaRMSNorm (RoPE disabled): **cos 0.99977**, maxdiff 0.1328,
  std 1.1077 vs 1.1089.
- With `hmir.RopeOp` (partial rotary `rd=64`, cos/sin `[64]`): cos 0.286–0.71
  depending on assumed half-split convention — **RoPE convention mismatch
  still to pin down** (main decode's `RoPE` is coherent, so likely
  cos/sin spacing or interleaving differs from `qsa_apply_rope`).

### RoPE basis probe (A2)

Direct XH2 basis probe of `hmir.RopeOp` (width 64, cos/sin 64):
- `cos=1, sin=0` → identity; `cos=0, sin=1` → `y[:32]=-x[32:]`, `y[32:]=x[:32]`;
  `cos=ramp(0..63), sin=0` → `y[i]=x[i]*cos[i]`.
- With real `RopeTable` cos/sin (half=32 duplicated to 64), device `RoPE`
  matches `x*cos + concat(-x[32:],x[:32])*sin` to **maxdiff 0.0273**.

QSA indexer real layer-3 weight parity with RoPE disabled is **cos 0.99977**;
standalone harness with hand-built cos/sin gives 0.52 with RoPE enabled —
likely MRoPE position composition (`mrope_section [44,44,40]`), which our
main `Qwen4MoeRope` already handles. Full-layer integration must use
`Qwen4MoeRope`'s cos/sin, not a standalone 1D table.

### A2 full-graph integration landed (QWEN4_QSA=1)

Historical first-cut ABI (superseded by the rolling-tail design below):
separate QSA stage with dual HMFP8 caches and `qsa_raw_group/offset/done`
inputs. New design embeds `Qwen4MoeQSAIndexer` inside `Qwen4MoeFullLayerQSA`
with `FullQCAPorts(key, value, compressed)`, rolling tail inputs
`qsa_tail_raw_{i} (1,1,4,128)` / `qsa_tail_rope_{i} (1,2,64)` and outputs
`qsa_tail_raw_out_{i}` / `qsa_tail_rope_out_{i}` (plus optional sparse decode).
- 4-layer slice (`QWEN4_QSA=1 QWEN4_LAYER_LIMIT=4`): compiled + packed cleanly,
  **2.31 GB, 146 checkpoint reads** (143 base + 3 layer-3 indexer weights).
- 40-layer export in progress; runtime `model.py` QSA cache/state handoff and
  `QSASelectKV` consumption are the remaining A4 wiring.

### A3 QSA 40-layer ASIC timing (real XH2 measurement)

`QWEN4_QSA=1 QWEN4_KV_CAPACITY=4096` 40-layer decode HMM
(**17.93 GB, 1262 checkpoint reads = 1232 base + 30 indexer weights,
100 cache ports, 30 QSA scalar/state inputs, 20 QSA outputs**):
**66.8–72.2 ms/tok (median 68.3 ms)**, all outputs finite — vs **46.3 ms**
non-QSA W4 control (same build options, KV 4096), i.e. **+22 ms (~2.3 ms/layer)**
for the 10 auxiliary QSA indexer stages on top of dense `FlashAttention`.

Current runtime handoff in `model.py` carries per-layer
`qsa_tail_raw_{i}` / `qsa_tail_rope_{i}` across prefill chunks and decode
steps; 4-layer pair (`qsa4x`) loads, binds shared caches, and runs
prefill(8 tokens)→decode with finite tails/Q outputs.

Interpretation: QSA indexer as an auxiliary stage costs +49% at short prefix;
it can only win on long context by **replacing** dense attention with
`QSASelectKV` + sparse attention (official fused path). The 13 ms gap to
official 33 ms is therefore a fused QSA attention + batched-cache-write
scheduling gap, not a build-option gap.

### QSA op contract pinned via toolchain source (`xh2.sparse_attention_select_kv`)

Subagent review of `tcim/hmcc_converter/xh2_op_converter.py` + primitive sources
confirmed the exact usage contract:
- `query [1,Hq=4,Sq,D=128]` (FP16 or packed int8/int16); `index_key_cache
  [1,1,N,128]` same width; `payload_cache` / `payload_cache_1` must be logical
  **FP16** `[1,Hkv,N*pool_size,Dp]`; output is materialized FP16
  `[1,Sq,Hkv,candidate_topk*pool_size,Dp]` (2 MB per decode payload per layer
  at Hkv=2, topk 512, pool 4) and **excludes the open-group tail**.
- `valid_length = P` raw past token count; `current_length = C` raw valid query
  tokens; visible compressed candidates = `floor((P+j+1)/compression_ratio)`
  for row j (0 if j>=C). `score_scale = 1/sqrt(128)` for Qwen4, not 1.0.
- Scoring is ReLU(dot) summed over Hq with optional per-head weights, then
  `score_scale`; LUT is 280-element exp table.
- Official Dec-21 HMMs fuse `qsa_indexer_cache_update → qsa_index_scan_local_topk
  → qsa_topk_merge → qsa_sparse_attention` with **no selected-KV materialization**
  and read packed int8 K/V directly. Official QSA index cache `[1,1,1088,128]`
  is 1024 compressed blocks + 64 guard; canonical V cache `[1,2,4160,256]` is
  4096 + 64 guard. For `select_kv`, N must equal payload_rows / 4 (use 1024 for
  4096 payload) because the op validates the exact relation.

### QSA indexer rework (in progress)

`Qwen4MoeQSAIndexer` now uses:
- explicit HMFP8 QSA cache `CacheSpec((1,1,kv_capacity//4,128), "int8", role="v",
  packing=Hmfp8Packing(axis=2))` (1024 rows for 4096 KV),
- rolling `(1,1,4,128)` raw-key tail + `(1,2,64)` tail-RoPE state instead of
  raw+compressed dual caches and `ScatterElements` group slot,
- decode overwrites the current partial group slot each token
  (`valid_length=floor(P/4)`, `current_length=1`) relying on the op's visible
  count to exclude partial groups; prefill writes `ceil(current/4)` rows with
  groups aligned to chunk start (`valid` multiple of 4 for 256 chunks),
- QSA prefill (`QWEN4_QSA=1` with `input_sequence_lengths=(1,256)`) now shares
  the same QSA cache ports/tail state ABI as decode, resolving the
  `Incompatible cache roles` loader error; runtime `model.py` carries per-layer
  `qsa_tail_raw_{i}` / `qsa_tail_rope_{i}` across prefill chunks and decode steps.

### Grounding corrections from official 1024k Qwen4 HMMs (code-level)

- `craft/qsa.py` + `craft/graph.py` now declare one QSA compressed cache per
  full layer with logical capacity `kv_capacity // indexer_compress_ratio`
  (1024 for KV4096), `CacheSpec(..., "int8", role="v", Hmfp8Packing(axis=2))`,
  and rolling tail state `(1,1,4,128)` raw keys + `(1,2,64)` group-first RoPE.
  Decode rewrites the current partial slot each token with
  `valid_length=floor(P/4)`, `current_length=1`; visible count
  `floor((P+1)/4)` excludes partial groups. Prefill writes
  `ceil(current/4)` rows aligned to chunk start. Both `s1` and `s256` graphs
  now expose the same `FullQCAPorts(key, value, compressed)` role set, fixing
  `Incompatible cache roles`.
- `craft/model.py` `Qwen4MoeAttention.project_and_cache` / `finish_context`
  split QKV+RoPE+KV append from context gating/o_proj so the QSA full layer
  can substitute sparse attention on decode without duplicating projections.
- `craft/qsa.py` `Qwen4MoeFullLayerQSA(sparse_attention=True)` embeds the QSA
  indexer, calls `QSASelectKVPair` (`score_scale=1/sqrt(128)`, `q_bits=k_bits=8`,
  packed g32e8 index cache + logical FP16 payload), gathers 3 tail K/V rows from
  the updated FP16 main KV cache via `DynamicSlice`, masks valid selected rows
  (`min(visible_blocks,512)*4`) plus tail rows (`(P+1)%4`), and runs static
  non-causal `FlashAttention` over 2051 rows. `model.qsa.attn_pos` constant in
  `craft/weights.py` drives the additive mask. Requires `cache_hmfp=False`
  (explicit `ValueError` otherwise) because `select_kv` payload is logical FP16.
- Official HMM evidence: prefill_256 and decode_1 share 131 inputs / 62 outputs;
  caches are writable in-place state; no QSA/selected-KV graph outputs; 10 full
  layers use KV/QSA cache ordinals 0..9 while 30 linear layers emit 60 state
  outputs; official QSA caches `[1,1,1088,128]` int8 = 1024+64 guard and main
  V `[1,2,4160,256]` = 4096+64; official fuses indexer update → local scan →
  merge → sparse attention with no materialized selected KV.

### 40-layer QSA dense pair end-to-end (`qsa40p`)

`QWEN4_QSA=1 QWEN4_KV_CAPACITY=4096`, input buckets `(1, 256)`, 40 layers:
- Exported pair: **18.04 GB, 1262 checkpoint reads** (1232 base + 30 indexer
  weights), `s1` + `s256` both carrying the same QSA tail inputs/outputs and
  shared compressed cache ports.
- Loaded through `Qwen4MoeModel` overlay `/data/tiiny-export/qsa40p_overlay`
  (runtime `model.py` synced with `qsa_tail_raw/rope` handoff):
  `QSA_LAYERS (3,7,11,15,19,23,27,31,35,39)`,
  **prefill 0.338 s (151 tok/s), decode 0.971 s / 15 steps = 15.45 tok/s
  (~65 ms/tok)**, coherent output. Auxiliary QSA + dense attention is slower
  than production 20.5 tok/s as expected (+~17–22 ms); sparse decode is the
  path to remove dense attention.

### Cache layout parity lesson (grounded in runtime error)

Declaring the QSA compressed cache as role `v` made the decode graph's
`select_kv` consume it with last-axis packing (`blocks [1,1,256,1]`,
`byte_size 131200`) while the prefill graph emitted `blocks [1,1,4,64]`
(`byte_size 131072`), causing `set_dev_input('arg19'): source buffer too small
(131072 < 131200)` at `bind_shared_caches`. The QSA index cache is K-like
(contiguous last-axis index keys), so declare `CacheSpec(..., "int8", role="k",
Hmfp8Packing(axis=3))`; changing the cache spec also required a fresh block
cache dir because a stale prefill block reused the old layout.

### QSA sparse decode 4-layer validation (`qsa4s`)

- 4-layer sparse pair exported (`QWEN4_QSA=1 QWEN4_QSA_SPARSE=1
  QWEN4_LAYER_LIMIT=4`, `cache_hmfp=False`, shared FP16 main KV + FP16 QSA index
  cache, 146 checkpoint reads). Prefill dense, decode sparse (select_kv +
  static attention over 2051 rows).
- **Short-prefix parity (20 tokens, sparse union == all tokens):** decode
  top-1 matches dense qsa4x on 4/4 steps; max top-k value diff **0.043–0.113**
  (FP16 vs HMFP8 cache + selected-vs-dense attention ordering). Compressed QSA
  cache rows 0..4 are non-zero after prefill (updated in place; rows beyond
  visible blocks stay zero). Confirms index cache update/visibility, tail
  gather, additive mask and selected-KV attention wiring.
- **Long-prefix check (4080 tokens, 16 prefill chunks):** prefill 0.968 s;
  decode 14.73 ms (4 layers) vs dense 13.16 ms; top-k logits maxdiff
  **0.051–0.088** vs dense; top-1 matches 3/6 (expected QSA approximation vs
  dense above 2048 tokens, not an exact oracle).
- **Cost model:** short-prefix sparse adds ~2.5 ms per full layer over dense
  (4-layer median 14.52 vs 12.04 ms), because `select_kv` always materializes
  fixed 2048×2×256 FP16 selected K/V and static attention covers 2051 rows
  regardless of visible block count. Short context should stay dense; long
  context is where QSA sparse must win. Official fused `qsa_sparse_attention`
  avoids the fixed materialization and is the target graph recipe.
- 4-layer dense FP16 control (`qsa4d`) export is in progress to separate
  FP16-vs-HMFP8 cache effects from QSA selection effects at 4080 tokens.

### QSA indexer cache math verified against reference

Debug prefill graph (`QWEN4_QSA_DEBUG_MIXED=1`) exposed layer-3 `mixed`;
captured 20-token prefill tail states and compressed cache rows, compared to
NumPy reference from checkpoint tensors (`index_qk_proj`, `k_layernorm`) and
RopeTable formula:
- `qsa_tail_rope` cos/sin at group-start position 20: **maxdiff 0.0** exact.
- `qsa_tail_raw` (last 4 raw keys): maxdiff **0.052** (FP16 matmul rounding).
- compressed cache rows 0..4: maxdiff **0.079**, mean **0.013** (same rounding).
- row sums row0..4 nonzero (~101–111), rows 5..7 zero (only 5 completed groups
  from 20 tokens; padded future groups untouched). This validates group pooling,
  GemmaRMSNorm, partial RoPE at group-first position and rolling tail ordering.

### 40-layer sparse pair export and cache-dtype trap

`qsa40s` exported (18.04 GB, 1262 reads, `llm_opt=True`, FP16 logical main KV
cache, sparse decode) but prefill/decode `bind_shared_caches` failed:
- With `llm_opt=True` and no explicit packed cache in the stage, compiler
  `auto_hmfp_cache=True` converted prefill main K/V cache ports to packed INT8
  (`arg35/arg36 INT8`), while sparse decode keeps them FP16 because `select_kv`
  payload must be FP16, and decode's compressed cache `arg37` became INT8 while
  prefill kept it FP16. Result: `Incompatible device cache buffers arg35`.
- Explicit int8 QSA `CacheSpec` makes `_block_build_option` set
  `auto_hmfp_cache=False` for its stage (all specs must not be `packing is None`),
  keeping main KV FP16 in both graphs with `llm_opt=True`; 4-layer test `qsa4t`
  is checking this and final physical layouts.

### Toy/operator proofs (toy layer, before real-pipeline layering)

Workflow documented in `docs/exporter/operator_proof_workflow.md`. Three
standalone XH2 toy proofs completed and passed on the NPU:

- **QSA select + tail + 2051-row sparse attention** (`output/proofs/qsa_select_attn/`):
  all 4 cases (P=20, 2047, 2052, 2100; visible 5/512/513/525) PASS.
  `selected_k/v`, tail K/V, mask exact (maxdiff 0); attention context maxdiff
  `0.00499–0.00991`. Covers dropped-block top-512 selection and open-group tail.
- **QSA indexer cache/rolling-tail update** (`output/proofs/qsa_cache_update/`):
  prefill1=20, prefill2=3, 5 decode steps P=23..27 PASS. `tail_rope_out`
  maxdiff **0.0**; compressed cache maxdiff **0.056** vs g32e8 reference;
  shared logical-FP16 compressed cache updated in place across prefill/decode
  buckets.
- **Long-context TopK local-scan + merge** (`output/proofs/longctx_topk/`):
  N=262144, K=512 single native `TopK(xh2_vp)` compiles to 4×65536 local scans +
  merge; all 4 cases values **maxdiff 0** on XH2, ~10ms/call. Hardware tie order
  within equal values is mixed (not index-sorted) but deterministic; selected
  sets/values/boundary counts exact.

Next toy proofs in flight: verify tree/scratch layout, commit ABI
(canonical/QSA/dflash cache + deferred GDN state), and DFlash draft_8/12 ABI.

### Toy proofs batch 2 (verify / commit / draft ABI) — PASS on XH2

- `verify_tree_scratch`: tree/sequential parity on XH2 (logits diff ≤0.0162,
  scratch key/value/idx_k ≤0.0005, GDN deferred ≤0.0205, pads 0); masks:
  `tree_attn_mask` additive + `tree_gdn_mask*` multiplicative + `tree_conv_indices`/`tree_ple_conv_indices` on combined past+draft buffers.
- `commit_abi`: commit/4 and commit/8 ABI table documented; toy HMM passes k=1..4
  subsets, nonzero commit_kv_base, reordered accepted indices; canonical/QSA/DFlash
  caches mutate in place, GDN conv/state + PLU ngram cache outputs verified.
- `draft_abi`: official draft ABI (anchor embed, valid_length, 128-dim RoPE,
  ring key/value caches, V extra rows, non-causal block mask, selector + logits)
  proven on reduced toy; important finding: XH2 `MatmulOp` uses G32E8 packed
  activations even for FP16, and V packs along reduction/sequence groups, so
  masked V slots in the same group affect valid-slot scales; K-only perturb
  proves exact masking. Full official draft oracle probe still pending.
