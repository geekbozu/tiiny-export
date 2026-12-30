---
name: xh2-compiler-forensics
description: Forensic workflow for XH2/HMCC compiler-level parity and performance bugs — generated C++ command inspection, HDPL/device-loop and layout patching, state-buffer binding A/B, controlled parity testing, ULP calibration, and exactness gates for batched/speculative decode. Use when an operator is bitwise exact at M=1 but drifts at M>1, when loop-carried cache layouts disagree, when manual TE command patching is tempting, or when reproducing a vendor compiler bug with a standalone reproducer.
---

# XH2 Compiler Forensics, Patch Ledger, and Parity Testing

Load this skill together with `export-debugging` (ASIC-first ladder) and
`xh2-hardware-and-ops` (engine/alignment boundaries) when the failure is inside
HMCC lowering, generated C++ command scheduling, layout assignment, or runtime
state-buffer binding rather than model Python.

**Core rule:** hold the input, weights, and canonical reference fixed and vary
**one** compiler/runtime axis at a time. Record exact `maxdiff`, `bitwise`,
`cosine`, and `ms/tok` for each A/B; never conclude from a single number or a
single prompt.

## 1. Testing protocol (run in this order)

1. **Tier-1 sanity:** `craft.Session` for topology, shapes, masks, and
   `CraftWeightResolver` bindings (seconds). It does not model SSFP/SEFP or
   stateful cache writeback.
2. **Canonical M1 baseline on XH2 ASIC:** run the sequential single-token graph
   and save `logits`, `topk_values`, `topk_indices`, `hidden_nextn` as the
   reference. Verify a repeated run is bitwise identical (zero drift in the
   harness itself).
3. **Isolate the op:** compare `SSFPLinear`, shared expert, norm, gate,
   softmax, router, then the suspect op (e.g. `nn.MoE`) at M=1 vs M=8 with
   identical row-0 input. Use `add(sparse, hidden)` as a downstream consumer:
   an op whose output is the graph result directly can hit an HMCC
   `--emit-cpp` segfault (observed on `nn.MoE`-only graphs).
4. **Batch-composition A/B (the decisive test for row-independence):**
   hold row 0 fixed and vary rows 1..7: `RANDOM_ROWS`, `ALL_IDENTICAL`
   (all rows = row 0), `ROW0_PLUS_7_ZEROS`. If `ALL_IDENTICAL` is **0.0
   bitwise** while `RANDOM_ROWS` differs, the compiled math is invariant to
   TE widening and quantization, and the bug is **batch-dependent dispatch /
   accumulation order**.
5. **State-buffer identity check before blaming compute:** on real prefill
   state, bind the candidate HMM's cache inputs from canonical decode and
   compare **all** `port_map.cache_ports` plus `ple_conv_in` device input
   handles (`get_dev_input(phys)` on both sessions) for bitwise equality. If
   handles match but results diverge, check physical `layout_block_shape` /
   `strides` in compiled `model.json` — identical bytes with different physical
   layouts produce different recurrent state.
6. **ULP calibration:** compare `maxdiff` to the FP16 ULP of the **trained
   model's output magnitude**, not to a synthetic toy's scale. A random-weight
   toy with near-degenerate router logits amplifies the same bug into a
   categorical expert-set flip (large diff, low cosine). Never quote toy
   `maxdiff` as the trained-model ULP.
7. **Exactness + coherence gate:** bitwise `0.0` on `topk_values`,
   `topk_indices`, `hidden_nextn` for every affected bucket/profile AND
   coherent greedy/sampled generation on 3+ open-ended prompts (short math,
   explanation, code). A fast path with ~1-logit drift can pass single-step
   top-1 and still degenerate into repetition loops after 40+ tokens.
8. **Timing:** measure per-call `ms`, `ms/tok`, `tps`, and draft/verify/replay
   costs separately (`Wall` vs `kernel_seconds` vs H2D/D2H). End-to-end
   speculative speedup must include draft cost and rejection replays.

See [Parity Test Protocol](forensics/parity-test-protocol.md) for commands,
metrics, and the compiled-C++ inspection recipe.

## 2. Generated C++ and command-level forensics

HMCC emits `output.cpp.split_cpp/*.cpp` partitions containing `xh2.load_cmd`,
`xh2.dma_sm2wb_cmd`, `xh2.tensor_cmd`, and `xh2.sync_cmd`. Count them across
all partitions to distinguish weight-traffic changes from command-schedule
changes. Inspect `declaredResourceMask`, `moe_activated_experts`,
`// line: NNNN; xh2.tensor_cmd`, `cmdLogicalIter0..3`,
`ft_in_d2_w`, `ft_in_d2_stride_in_bytes`, `ft_in_d3_h`,
`ft_out_d2/d3_stride_in_bytes`, `kernel_num_no_m1`, and `rs0..rs3` base
registers. See [C++ Command Forensics](forensics/cpp-command-forensics.md).

For `xh2.moe_block` specifically, the root cause of synthetic-input M=1 vs M>1
row-0 drift is **cross-core FP16 reduction order**: `SHORT_MOE_MAX_TOKENS = 8`,
both M=1 and M=8 take `sparse_expert`, and `activeExpertIdx++ % 2 == coreId`
dispatches active experts round-robin across 2 IPU cores with a global counter.
Other rows shift the parity of row-0's experts, re-partitioning them into
different `(S0, S1)` FP16 sums before `core_reduce`; `PipelinedTe` keeps
`ft_in_d3_h = Cin/64`, so TE K-chunk fusion is innocent.

**Impact calibration (decisive, 30,000-instance control):** on 30,000 real
Qwen4 decode hidden states with real layer-0 MoE weights, M=1 vs M=8 is **100.0%
bitwise identical (maxdiff 0.0)**; a random-input control on the same HMMs
drifts `0.0476`. The 1–2 ULP drift is a synthetic-input determinism corner
case, **not** a model-level accuracy bug. PR #12 and issue #13 were closed on
this basis. Never claim a compiler rounding difference breaks the model without
a matched end-to-end A/B on real states and a flip-rate measurement.

## 3. HDPL / device-loop and layout patch ledger

Local workarounds tried on Qwen4 and their exact outcome are recorded in
[Device-Loop and Layout Patch Ledger](forensics/device-loop-and-layout-patches.md):

- `GraphBuilder.loop(current, capacity=8, tile=1)` with the canonical M=1 body
  gave **0.0 exact** and **2.0×/tok** on a toy MoE via `--extract-cmd-for` /
  `--reuse-te-weight-buffer` (hoisted weight reuse without manual bitfields).
- Wiring it into the full 40-layer graph required exposing the **outer** loop
  index (`i10`) to `tir.CppScalar` (`tiiny_tile_index`) via `schedule.cpp`;
  direct inner-loop args were always 0 and a device-static global corrupted
  the schedule. With zeroed caches, rows 0/1 were 0.0 exact (~91 ms / 2 rows).
- With **real prefill state**, row 0 diverged because canonical decode's conv
  recurrent-state entry port is `[1,1,1]` (`strides [0,8,2]`) while the SSA
  backedge required `[1,32,4]` (`4C32W`, `strides [0,2,16384]`). Patching
  decode to `[1,32,4]` broke baseline decode (`maxdiff 19.95`); `_layout_transfer`
  with `NativeLayout` segfaulted HMCC `--determine-layout`.
- Manual TE command bitfield patching was abandoned: register fields cross-couple
  (`d2_w`, `d2_stride`, `ft_out_*_stride`, `ft_in_base_addr` overlap `rs0..rs3`);
  a hand-derived patch produced garbage (`maxdiff 14807.6`).
- Ruled-out knobs: `opt_level` 0–3, `subgraph_level` 1/3 (`2` segfaults Qwen4
  in `--tiling-flow`), `cpp-v1`, `loop_layout=auto`, `enable_xh2_stable_output`,
  `--precision-mode=high-precision`, `moe_hmfp_act_bits=16`,
  `bfp=g32e8/g32e8s11`, `moe_device_sharding=er` (1 ULP; `tp` aborts),
  `normalize_routing_weights=False`/`topk_outside=True` (HMCC segfault / lost
  layer slots), forced M=1 `moe_activated_experts` metadata, per-row M1
  `MoeBlock` calls, and post-export `weights.bin.json` transform-hash patching.
- Precision: W4A8 vs W8A8 produced identical M-parity drift; A16 verify was
  slower and did not fix parity; FP16 cache improved parity but slowed decode.
  HMFP8 V cache packs along the sequence axis in G32E8 groups, so future tokens
  change earlier tokens' quantized V (expected quantization, not a graph bug).

## 4. Runtime state-handoff checks for batched/speculative verify

- `HmSession.sync()` rotates `_state_pairs` after every run and propagates
  rotated buffers to `_state_consumers` (`share_inputs`). Never leave a
  candidate session's output buffer aliased to a live input of another session.
- Bind cache handles **by role** (`port_map.cache_bindings`), not by physical
  `argN` names — `argN` numbering shifts across HMMs with different input counts.
- Publishing fused verify recurrent state into canonical decode on full accept
  caused `validate_bindings ... OverlapViolation: output 'result4' overlaps
  input 'arg8'`. Replaying canonical single-token decode for accepted tokens
  removes the crash. Even with canonical state replay and W8A8 experts, fused
  verify still degenerated into `#lang` repetition on `17 * 23`, ruling out
  quantization and state propagation as the root cause.
- Keep production HMFP8 decode untouched; leave speculative verify behind its
  default-off flag until bitwise parity and end-to-end speed are both proven.

## 5. Correct architecture: canonical block unification

Do not build separate `*Explicit` or capacity-N stage classes for verify.
Change canonical decode stage `forward` signatures to take explicit cache
operands (`conv, state` / `key, value`), bind those exact canonical classes in
decode, verify, and MTP graphs, pass `current = 1` (conv `DynamicSlice` start
offset, not token count), and populate `PortMap.cache_ports` from explicit
cache `logical_inputs`. Then every `verify_N` reuses 100% of decode's compiled
stage blocks (86/87, 129/130, 172/173 cached for N=2/3/4) and row 0 is bitwise
identical by construction. This is what enables dynamic MTP heads (runtime
chosen N) without per-bucket recompilation. See
[Canonical Block Unification](forensics/canonical-block-unification.md).

## 6. Worked case and standalone reproducer

[Worked Qwen4 MoE M-Parity Case](forensics/worked-qwen4-moe-m-parity.md)
links the mainline-only reproducer (`.local-re/repro_moe_m_parity.py`,
`.local-re/repro_moe_m_parity_eval.py`), the full report
(`docs/exporter/xh2_moe_block_m_parity_report.md`), and vendor issue #13 /
PR #12. Use it as the template for isolating any future compiler-level drift.
