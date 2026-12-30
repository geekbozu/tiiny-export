# Device-Loop, Layout, and Runtime State Patch Ledger

All local experimental patches from the Qwen4 exact-fast speculative verify
investigation, with outcomes so they are never re-derived from scratch. All
were reverted; production HMFP8 decode remains untouched.

## 1. Exact device-loop M=1 body (toy MoE win)

`GraphBuilder.loop(current, capacity=8, tile=1)` calling the canonical M=1
`Qwen4MoeSparseMLP` stage inside one HMM (nested fixed capacity-1 loop for
layer constants), synthetic H=2048, I=512, E=256, k=8, W4:

- Row-0 parity vs M=1: **0.0 exact** (compiled MoE block is the M=1 block, same
  narrow K-chunk TE commands and weight transforms).
- M=8: **3.14 ms / 8 rows = 0.393 ms/tok** vs M=1 **0.78 ms/tok** → **2.0×
  faster per token**. HMCC `--extract-cmd-for` / `--reuse-te-weight-buffer`
  hoists weight loads across loop iterations.
- Compile: 6.4 s, 1/2 blocks cached from M=1. No manual bitfield patching.

## 2. Outer loop index exposure (`loop_index.py`)

The scalar stages inside the device loop need the row index. Three attempts:

| Approach | Result |
|---|---|
| `v + 0` constant scalar | row0 exact, but no row-varying positions |
| direct inner loop arg (`j12`) | always 0; row1 used pos 34 → `maxdiff 5.824` |
| device-static global set by device loop | static global corrupts schedule; row0 fails even with `v + 0` value equivalence |
| **outer `i10` passed to `sdk_invoke_N(frame, ..., size_t index)`** | **ROW 0 and ROW 1 0.0 exact** with zeroed caches |

Final working patch to compiled `schedule.cpp`: scalar helper takes
`int32_t tiiny_tile_index`, `sdk_invoke_N` sets
`const int32_t tiiny_tile_index = static_cast<int32_t>(index);`, and scalar
stages are invoked with outer loop index `i10` (not inner `j12`).

## 3. Conv recurrent-state layout wall (`entry_layout.py`)

SSA device-loop verify requires loop-carried conv backedges. Canonical decode
relies on runtime `_state_pairs` buffer rotation instead of SSA, so HMCC picks
different physical layouts:

| HMM | conv entry port | strides |
|---|---|---|
| canonical decode (`ctx131072_s1`) | `[1, 8192, 4]`, `layout_block_shape [1,1,1]` | `[0, 8, 2]` |
| SSA device-loop verify | `[1, 8192, 4]`, `layout_block_shape [1,32,4]` (`4C32W`) | `[0, 2, 16384]` |

- `entry_layout.py` patched compiled entry `model.json` conv ports where
  `layout_block_shape == [1,1,1]` to `[1,32,4]` / `[0,2,16384]`; state ports
  `[1,32,128,128]` were `[1,1,1,1]` on both and needed no patch.
- With **zeroed caches**, A/B D (outer index + entry layout) was 0.0 exact on
  rows 0/1, verify_2 ~91 ms / 2 rows.
- With **real prefill state**, row 0 diverged (`[271,25,561,760]` vs decode
  `[561,271,198,7806]`), even though all 80 cache ports + `ple_conv_in`
  device handles were bitwise identical (`BAD 0`): the two HMMs interpret the
  same bytes with different physical layouts.
- Patching **decode** to `[1,32,4]` broke baseline decode (`maxdiff 19.95`,
  top4 `[110467,110393,139148,96381]` vs `[561,271,198,7806]`).
- Declaring no `input_layouts` failed the SSA backedge with
  `incompatible block connection zero-trip value -> conv_38: (0,8,2)[1,1,1]
  -> (0,2,16384)[1,32,4]`.
- Explicit conv layout transfers with `input_layout="NativeLayout"` /
  `output_layout="4C32W"` segfaulted HMCC `--determine-layout`.

**Conclusion:** exact + fast batched verify needs vendor support for (1)
row-invariant MoE core dispatch and (2) loop-carried recurrent state in the
native `[1,1,1]` conv layout (or a reliable layout-conversion primitive).

## 4. Runtime state handoff and error ledger

- `HmSession.sync()` rotates `_state_pairs` after every run and propagates
  rotated buffers to `_state_consumers` registered by `share_inputs`.
  `configure_state` records `_initial_outputs` for restoring output bindings.
- Bind cache handles by **role** (`port_map.cache_bindings`), not physical
  `argN`: physical numbering shifts across HMMs with different input counts.
- Publishing fused `verify` recurrent state into canonical `decode` on full
  accept triggered `xh2a graph_instance.validate_bindings failed:
  category=Layout reason=OverlapViolation ... output 'result4' overlaps input
  'arg8'`. Replaying canonical single-token decode for accepted tokens removed
  the crash, but fused verify still degenerated on `17 * 23` into
  `'\n3917 × 3 = 391.\n 使用深度优先搜索解决数独...'` at 10.3 tps.
- Other failures seen: `set_input('arg6'): byte size mismatch: got 2, expected
  logical=4 or physical=256` (fused capacity-s `linear_mask` must be
  `(1, s)`, not `(1, 1)`); `subgraph_level=2` segfault in `--tiling-flow`;
  `NativeLayout` segfault in `--determine-layout`; `nn.MoE` bare graph output
  segfault in `--emit-cpp`.

## 5. Exact unrolled M1 verify (shipped local exact artifact)

`craft/verify_graph.py` runs canonical M=1 stages unrolled for `s` rows in one
dataflow graph with `input_layouts` on conv/state, 0/1780 weight transform
diffs, and ~0.28-logit residual; coherent text and 3-prompt greedy exactness:

| path | verify_2 | verify_3 | verify_4 | end-to-end |
|---|---|---|---|---|
| unrolled exact M1 | 88.9 ms | 126.5 ms | 167.7 ms | 10.5 tps vs 20.4 plain |
| fused adaptive (drifting) | 53.42 ms | 59.69 ms | 61.93 ms | high-accept 40.98 tps, rejection 9–10 tps |
| MTP draft | — | — | — | 7.51 ms/call |

Even at 100% acceptance, unrolled s4 `167.7 + 4×7.51 = 197.7 ms / 4 = 49.4
ms/tok` ≈ plain 49.1 ms/tok, so unrolled M1 cannot beat plain decode. Skip
staying on this branch once the vendor row-invariant dispatch lands.
