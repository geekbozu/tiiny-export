# Vendor report: `xh2.moe_block` M>1 accumulation parity (XH2 / HMCC)

**Status:** diagnosed to generated TE command schedule; no Craft-side knob fixes it. **Reproduces on mainline `tiiny_craft` / HMCC with synthetic weights** (`ops/moe.py` and `backends/mlir/moe.py` are identical to `main` — no Qwen4 PR code required). Prepared for Tiiny compiler/ops vendor.

## 1. Summary

On XH2, the native `xh2.moe_block` op produces a **1-ULP (0.0009765625) row-0 difference** when the same row is evaluated as part of an `M=8` batch instead of `M=1`. Every surrounding operator (`SSFPLinear` W4/W8, FP16 router gate, `xh2.softmax`, shared expert, RMSNorm, HC) is **bitwise exact (0.0)** between M=1 and M=8. Through 40 layers the 1 ULP grows to ~0.28–1.0 logit, flips near-tie argmax decisions, and makes speculative verify diverge from single-token decode.

The cause is visible in HMCC's generated C++: at M=1 the MoE epilogue issues **8 narrow `xh2.tensor_cmd` instructions with `ft_in_d2_w=1, ft_in_d3_h=32`**; at M=8 HMCC fuses those into **1 wide `xh2.tensor_cmd` with `ft_in_d2_w=8`**, changing the K-chunk issue order/accumulation. That fusion is also what gives batched MoE its weight reuse, so avoiding it (unrolling M=1 blocks) recovers parity but loses the performance benefit.

## 2. Op declaration and lowering path

- Public op: `tiiny_export/vendor/tiiny_craft/tiiny_craft/ops/moe.py:18` (`MoeBlock`, frozen dataclass).
- MLIR lowering: `tiiny_export/vendor/tiiny_craft/tiiny_craft/backends/mlir/moe.py:16` (`lower_moe_block`), building `xh2.MoeBlockOp` at lines 97–135.
- Qwen4 usage: `tiiny_export/exporters/llm/qwen4_moe/craft/model.py:842` (`Qwen4MoeSparseMLP`: `self.experts = nn.MoE(2048, 512/1536, 256, k=8, gated=True, activation_type="silu", normalize_routing_weights=True, topk_outside=False, bits=4, bfp="none")`).
- Key op attributes emitted: `bfp=#hmcc<bfp none>`, `moe_hmfp_act_bits=8`, `saturate=true`, `num_block_region=0`, `moe_block_type=#xh2<moe_type normal>`, `normalize_routing_weights=true`, `topk_outside=false`.
- Expert-count metadata emitted by `lower_moe_block:138–149`:
  - `num_tokens=1` → `unique_experts=k (8)`, `total_routes=8`
  - `num_tokens=8` → `unique_experts=256`, `total_routes=64`

## 3. Minimal reproduction and result

**PR-ready parity test:** `tests/test_xh2_moe_m_parity.py` — `test_torch_reference_moe_is_row_independent` (host, passes: `0.0`) and `test_xh2_moe_m1_vs_m8_row0_bitwise_parity` (`@pytest.mark.xfail(strict=True)`, XH2 ASIC: `maxdiff=0.001953125`, `EXACT=False`). Removing `xfail` makes it a direct CI failure on the current toolchain.

**Mainline-only standalone reproducer:** `.local-re/repro_moe_m_parity.py` (uses only `tiiny_craft`, `tiiny_ir`, `tiiny_export.exporters.common.craft` from `main`, a synthetic safetensors checkpoint with `H=2048, I=512, E=256, k=8, bits=4`, plus a trivial `add(sparse, hidden)` downstream consumer). Compiled and run on XH2 ASIC: **M=8 row-0 vs M=1 maxdiff `0.001953125` (2 ULP), `exact=False`**. No model exporter or PR branch involved.

**Secondary mainline bug found while isolating:** an `nn.MoE`-only graph with no downstream consumer op (MoE output directly as the graph result) **segfaults HMCC at `--emit-cpp`**; adding `add(sparse, hidden)` makes it compile. Likely the same expert-outlining pass assuming a consumer.

**Qwen4 isolated-layer reproduction (same root cause):**

Isolated exporter for the layer-0 `Qwen4MoeSparseMLP` only (no other layers), compiled with `opt_level=2`, `subgraph_level=0`, `intrinsic_mode=True`, `cache_hmfp=False`, `codegen_backend="cpp-v2"`, `ncore=2`, then loaded on XH2 ASIC with identical FP16 row-0 input and random remaining rows:

| Isolated op (M=1 vs M=8, row 0) | maxdiff |
|---|---|
| `nn.SSFPLinear(2048,512,bits=8)` | 0.0 |
| `nn.SSFPLinear(2048,512,bits=4)` | 0.0 |
| `nn.Linear(2048,256,precision=None)` (router gate) | 0.0 |
| gate + `softmax(dim=-1)` | 0.0 |
| `Qwen4MoeSharedExpert` | 0.0 |
| **`Qwen4MoeSparseMLP` / `nn.MoE` (`xh2.moe_block`)** | **0.0009765625** |

Compile-time paired weight bindings: 1780 source keys; embedded constants 45/45 identical.

## 4. Generated command-level evidence

Comparing `output.cpp.split_cpp/1.cpp` of the isolated MLP block at M=1 vs M=8 (same weights, same `moe_activated_experts` for experts except token count):

- `declaredResourceMask`: `0x10002` (M=1) vs `0x50002` (M=8).
- Total `xh2.tensor_cmd`: `311` (M=1) vs `293` (M=8); `xh2.sync`: `1678` vs `1827`; `xh2_sm2sm`: `559` vs `644`.
- **Smoking gun — MoE epilogue `xh2.tensor_cmd` group:**
  - M=1: 4 loop-wrapped commands (`cmdLogicalIter0..3`, each `< 2`) at `// line: 3978; xh2.tensor_cmd(...)` with `ft_in_d2_w=1 : i64`, `ft_in_d2_stride_in_bytes=0`, `ft_in_d3_h=32`, `ft_out_d2_stride_in_bytes=64`, `kernel_num_no_m1=8`.
  - M=8: replaced by a **single** command at `// line: 3982; xh2.tensor_cmd(...)` with `ft_in_d2_w=8 : i64`, `ft_in_d2_stride_in_bytes=512`, `ft_out_d3_stride_in_bytes=64`, `ft_out_d2_stride_in_bytes=0`, `kernel_num_no_m1=8`.
  - Packed register words for that command:
    - `rs1`: `0x350e581403ca4607` → `0x350e581403d80607` (base addr `248384` → `251904`)
    - `rs2`: `0x800040000000` → `0x8000800040000000`
    - `rs3`: `0x61f0000` → `0x40000061f7000`
    - `rs0`, `rs4`, `rs5` unchanged (`0x1e52000001c900` / `0x1ec0000001c900`, `0x400000000`, `0xe58000000000000`).
  - Followed by `xh2.sync_cmd(indicator_to_sync=7)` and `xh2.vector_mul_cmd` in both cases (M=8 widens `in0_tensor_d3_h=8`, `in0_tensor_d3_stride_in_bytes=256`, `in1_tensor_d3_stride_in_bytes=64`).

Fusing 8 narrow K-chunk TE issues into 1 wide-row issue changes summation order by ~0.5 ULP; that is the entire row-0 divergence.

## 5. Knobs ruled out (all measured on isolated MLP, M=1 vs M=8 row-0)

| Setting / change | Result |
|---|---|
| `opt_level` 0/1/2/3, `subgraph_level` 1/3, `cpp-v1`, `loop_layout=auto` | 1 ULP; same 66 uniform `d2_w=1` vs 52×`d2_w=8` + 8×`d2_w=2` TE command split |
| `enable_xh2_stable_output=True` (BuildOption) | 1 ULP; split unchanged (60 vs 46+8) |
| `--precision-mode=high-precision` (`mlir_compile_extra_args`) | 1 ULP; split unchanged |
| `moe_hmfp_act_bits=16` in `lower_moe_block` | 1 ULP (but M8 MLP 3.06→1.78 ms) |
| `bfp="g32e8"` / `bfp="g32e8s11"` | 1 ULP |
| `moe_device_sharding="er"` | 1 ULP (`tp` aborts in compiler) |
| `normalize_routing_weights=False` / `topk_outside=True` | HMCC segfault / `did not preserve layer slots {'p1'}` |
| Forced `moe_activated_experts` = M=1 metadata (`unique_experts=k, total_routes=k, num_tokens=1`) on M=8 op | 1 ULP |
| Per-row M1 `MoeBlock` calls inside an M=8 graph | 1 ULP (23/45 weight `transform_id`s differ from graph-level M context) |
| Post-export `weights.bin.json` patched to M=1 `transform_id` / `weight_hash` | 1 ULP (row0 still `[271,561,...]` vs `[561,271,...]`) |

## 6. Downstream impact and workaround cost

- Full Qwen4-35B-A3B verify graphs: fused M=2/3/4 `verify` gives single-step hidden RMS diff ~0.694 on norm 175 (~0.4%), ~0.28–1.0 logit output drift, near-tie argmax flips, and incoherent generation over 40+ tokens. Single-step verify time: 53.4 ms (s2), 59.7 ms (s3), 61.9 ms (s4) vs 48.8 ms M1 decode (up to 3.1×/token).
- Exact workaround: unroll canonical M1 stages in one dataflow graph (`tiiny_export/exporters/llm/qwen4_moe/craft/verify_graph.py`) — 0/1780 weight transform diffs, ~0.28-logit residual, coherent text, but only 1.1–1.25× per target token (88.9/126.5/167.7 ms for s2/3/4 vs 48.7 ms M1). With MTP draft at 7.51 ms/call and ~50% acceptance, end-to-end speculative is 10.5 vs 20.4 tok/s plain. Even at 100% acceptance, s4 `167.7 + 4×7.51 = 197.7 ms / 4 = 49.4 ms/tok` ≈ plain 49.1 ms/tok.

## 7. Requested vendor fix

Make `xh2.moe_block` **row-independent in accumulation order for M>1**, i.e. process each row with the exact M=1 K-chunk (`ft_in_d3_h=32`) summation sequence while still sharing/pipelining weight tile loads across rows so batched MoE keeps its throughput advantage. Equivalent alternatives:

1. Expose a compile/primitive option forcing the M=1 TE command sequence per row (e.g. `--moe-stable-output` / `num_block_region` or `moe_hmfp_act_bits`-style attribute).
2. Fix HMCC `--tiling-flow`/`--extract-cmd-for` so that row-axis widening does not change K-chunk ordering or `ping_pang`/SRAM bank assignment for `xh2.moe_block` (same property `SSFPLinear`/`FlashAttention` already satisfy on this chip).
3. Provide an explicit row-loop (`scf.for`) lowering for `MoeBlockOp` with M=1 body and hoisted weight loads.

Acceptance test for any fix: evaluate `Qwen4MoeSparseMLP` layer-0 at M=1 and M=8 on identical row-0 input (and full Qwen4-35B-A3B greedy decode vs `verify_2/3/4` on `Explain in two sentences why the sky is blue.` with `enable_thinking=False`) and require `maxdiff == 0.0` on `topk_indices` and `hidden_nextn`.

### 7.1 Vendor root cause (issue #13, 2026-12-25)

The XH2 implementation confirms the drift is **cross-core FP16 reduction order**, not TE K-chunk fusion. `SHORT_MOE_MAX_TOKENS = 8`, so both M=1 and M=8 use the `sparse_expert` path: two IPU cores iterate over experts `0..E-1`, dispatching each active expert with `activeExpertIdx++ % 2 == coreId` and reducing `S0 + S1` in FP16. At M=1 row-0's 8 experts split `{e0,e2,e4,e6}` / `{e1,e3,e5,e7}`; at M=8 other rows increment the global counter between row-0's experts, flipping parity and re-partitioning row-0's experts across cores. FP16 addition is non-associative, so the two-way reduction tree changes by 1–2 ULP. `PipelinedTe` keeps `ft_in_d3_h = Cin/64 = 32` for both M=1 and M=8 (only `ft_in_d2_w` changes), matching the observed 0.0 exactness of `SSFPLinear` and the shared expert.

**Smallest vendor fix:** make `sparse_expert` core dispatch **row-invariant** — e.g. `expert_idx % 2 == coreId` instead of the global `activeExpertIdx++ % 2`, or reset the counter per token. Row-0's FP16 reduction tree then cannot depend on other rows, giving 0.0 row parity while keeping native batched weight reuse (~3.1×/tok at s4). This supersedes the heavier `--moe-stable-output` / external device-loop workaround requested above. A full-graph device-loop M=1 prototype confirmed 0.0 exactness with zeroed caches but hit a separate HMCC conv-layout limitation (`[1,1,1]` vs `[1,32,4]`) on loop-carried recurrent state with real prefill state.

## 8. Related public issue (for context)

`Tiiny-AI/tiiny-export#10` reports a near-flat next-token distribution at one step of exported `qwen3_4b` (both prefill and single-token decode), where the HF checkpoint is certain. Not confirmed to be the same root cause, but worth checking whether the same MoE/HMCC layout-sensitive lowering is involved.

## 9. Regeneration commands and exact results

Mainline-only reproducer (no Qwen4 PR code; `tiiny_craft.nn.MoE`, H=2048, I=512, E=256, k=8, router FP16, `moe_hmfp_act_bits=8`):

```bash
# Host: compile M=1 and M=8 HMMs for W4A8 (default) and W8A8 (--bits 8)
python3 .local-re/repro_moe_m_parity.py --model-dir /tmp/moe_repro --output-dir /tmp/moe_repro_out
python3 .local-re/repro_moe_m_parity.py --model-dir /tmp/moe_repro_w8 --output-dir /tmp/moe_repro_w8_out --bits 8

# Device (XH2 ASIC): copy 4 flat files (moe_m1_graph.strip.hmm, moe_m8_graph.strip.hmm,
# weights.bin, weights.bin.json) from each output dir to <dir_on_device>, then:
python3 .local-re/repro_moe_m_parity_eval.py <dir_on_device>
```

Exact XH2 ASIC results (identical for `--bits 4` and `--bits 8`; fixed RNG seed 7):

| M=8 case (row 0 fixed) | row-0 maxdiff vs M=1 | bitwise |
|---|---|---|
| `RANDOM_ROWS` (rows 1..7 random) | `0.09259033203125` | `False` |
| `ROW0_PLUS_7_ZEROS` | `0.0` | `True` |
| `ALL_IDENTICAL` (all 8 rows = row 0) | `0.0` | `True` |

**Magnitude caveat:** the toy's `0.09259033203125` is **not** a 1–2 ULP difference. On the trained Qwen4 isolated `Qwen4MoeSparseMLP` (§2) the row-0 drift is `0.0009765625` = **1 FP16 ULP** (and `0.001953125` = **2 ULP** for another synthetic seed in PR #12). The toy uses random normal weights at std `0.02` and tiny input, giving a near-degenerate router (top-8 logit gap `4.2e-4`) and tiny expert outputs (`max |ref| = 0.065`); cosine similarity between M=1 and M=8 row 0 is `0.0118`, so batch-dependent dispatch flips which experts contribute and amplifies the same row-independence bug into a categorical output change. Larger toy inputs hit FP16 saturation (`maxdiff 1715` at input scale `0.2`), so the toy is an amplified failure-mode demo, not a ULP calibration.

`ALL_IDENTICAL` uses the same M=8 compiled graph (wide `ft_in_d2_w=8` TE command) and the same W4/W8 quantization as `RANDOM_ROWS`, yet reproduces M=1 row 0 bitwise. That isolates the drift to batch-dependent cross-core expert dispatch (`activeExpertIdx++ % 2 == coreId`), not TE command fusion or weight/activation quantization.

Full Qwen4 W8A8 control (`--quant-groups 'moe=8'`, FP16 cache, fused `verify_2/3/4` with canonical decode state replay): plain canonical decode is coherent on all 3 validation prompts (19.4–20.1 tok/s, `'\n391'` for `What is 17 * 23? Answer briefly.`), while fused verify still degenerates on that prompt into `'\n3917 × 3 = 391.\n 使用深度优先搜索解决数独...'` at 10.3 tok/s. Weight quantization is therefore not the cause of the incoherence either.

```bash
# Inspect MoE epilogue command difference
grep -n "line: 3978; xh2.tensor_cmd" /tmp/cpp_1/blocks/*/output.cpp.split_cpp/1.cpp
grep -n "line: 3982; xh2.tensor_cmd" /tmp/cpp_8/blocks/*/output.cpp.split_cpp/1.cpp
```

## 10. Closing correction (30,000-instance and paired end-to-end controls)

Two later controls reversed the vendor-bug conclusion. On **30,000 real Qwen4
decode hidden states** with real layer-0 MoE weights, M=1 vs M=8 row 0 is
**100.0% bitwise identical (maxdiff 0.0)**; a random-input control on the same
HMMs gives `maxdiff 0.0476`. The 1–2 ULP drift is a synthetic-input determinism
corner case, not a model-level accuracy bug.

A paired 3,050-step end-to-end check showed both the exact-unrolled M1 verify
and fused capacity-2 verify diverge ~1–2 logits from canonical single-token
decode on real prefill state and can loop repetitively; running capacity-2 as
the sole decode path also degenerates. All 80 cache ports + `ple_conv_in` were
bitwise identical with matching conv layouts, so the incoherence came from our
separately compiled verify/capacity-N stage blocks and state handling, not from
`xh2.moe_block`. PR #12 and issue #13 are closed; see
the forensics refs under `.agents/skills/tiiny-model-porting/references/` for the corrected path forward.
