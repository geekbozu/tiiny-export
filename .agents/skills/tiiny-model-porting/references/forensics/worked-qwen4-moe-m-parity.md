# Worked Case: Qwen4-35B-A3B `xh2.moe_block` M=1 vs M>1 Parity

Vendor-facing artifacts: PR #12
(https://github.com/Tiiny-AI/tiiny-export/pull/12), Issue #13
(https://github.com/Tiiny-AI/tiiny-export/issues/13). Full report:
[`docs/exporter/xh2_moe_block_m_parity_report.md`](../../../../../../docs/exporter/xh2_moe_block_m_parity_report.md).
Standalone mainline-only reproducer:
[`.local-re/repro_moe_m_parity.py`](../../../../../../.local-re/repro_moe_m_parity.py)
and
[`.local-re/repro_moe_m_parity_eval.py`](../../../../../../.local-re/repro_moe_m_parity_eval.py).

## Timeline and exact measurements

1. **Fused adaptive speculative verify** (FP16 cache, `cache_hmfp=False`,
   `attention_qkvp=16`) was 53.42 / 59.69 / 61.93 ms for `verify_2/3/4`
   (up to 3.1×/token at s4) and 40.98 tps on acceptance-heavy generation, but
   degenerated into repetitive/incoherent text. Token-0 top-1 matched canonical
   decode but top-k values maxdiff `0.242`, hidden maxdiff `1.742`; token-1
   top-1 `68` vs `75`.
2. **Option C** (FP16 cache, additive masks) improved parity (`0.2969` vs
   `4.0437` logits) but was slower (`1.37s/186 tps` prefill ctx256,
   `4.08s/251` ctx1024, `50.52ms/19.77 tps` decode) and failed exactness.
3. **HMFP8 V-cache host proof** (`output/hmfp8_host_proof.py` with real layer-3
   weights + `sefp_torch`): masked attention token0 sensitivity `0.0`; V
   sequence-axis pack manbit7 token0 V maxdiff `0.00488281`, ctx0 sensitivity
   `0.00488281`; manbit8 `0.00292969`; K head-dim pack sensitivity `0.0`.
   Cross-token V leakage is expected G32E8 sequence-axis exponent quantization.
4. **M64 capacity + per-token query loop** reached exact verify rows 0/1 but
   was ~3× slower decode (`139.2–159.8 ms/token`, `6.27–7.16 tps`) and doubled
   KV memory. Reverted.
5. **Op isolation on XH2 ASIC:** `SSFP8`/`SSFP4` linears, FP16 router gate,
   gate+softmax, and `Qwen4MoeSharedExpert` all `0.0` exact M=1 vs M=8;
   `Qwen4MoeSparseMLP` / `nn.MoE` row0 maxdiff `0.0009765625` (**1 FP16 ULP**).
   Mainline-only toy repro (H=2048, I=512, E=256, k=8, W4) gave
   `0.001953125` (**2 ULP**) for PR #12's seed.
6. **Vendor root cause (BL-GS, issue #13):** `SHORT_MOE_MAX_TOKENS=8`;
   `sparse_expert` uses `activeExpertIdx++ % 2 == coreId` round-robin over 2
   IPU cores with a global counter, then FP16 `core_reduce`. Other rows shift
   row-0's expert parity → different `(S0,S1)` split → 1–2 ULP on trained
   weights. `PipelinedTe` keeps `ft_in_d3_h=32` for both M=1 and M=8.
7. **Device-loop M=1 body with hoisted weights:** 0.0 exact and 2.0×/tok on
   toy MoE; 0.0 exact rows 0/1 with zeroed caches on full 40-layer graph with
   outer `i10` scalar index, but real prefill state exposed the conv layout
   wall (`[1,1,1]` vs `[1,32,4]`), and unifying decode's layout broke baseline
   decode (`maxdiff 19.95`). Local patches reverted.
8. **W8A8 + state-handoff controls:** toy W4A8 and W8A8 gave identical M-parity
   results (`RANDOM_ROWS maxdiff 0.09259033203125`, bitwise False;
   `ALL_IDENTICAL` and `ROW0_PLUS_7_ZEROS` `0.0`, bitwise True); the toy's
   0.09259 is an amplified near-degenerate-routing regime (cosine `0.0118`),
   **not** 1–2 ULP. Full Qwen4 `--quant-groups 'moe=8'` plain decode was
   coherent on all 3 prompts (19.4–20.1 tps, `'\n391'`), while fused verify
   with canonical single-token decode replay (no fused state publish) still
   degenerated on `17 * 23` at 10.3 tps. Publishing fused state instead crashed
   with `OverlapViolation: output 'result4' overlaps input 'arg8'`.

## Baseline numbers to preserve

| Path | Prefill ctx256 | Decode ctx1024 / ctx256 |
|---|---|---|
| Production HMFP8 W4/SSFP8 | 0.705 s / 363 tps | 48.84 ms / 20.51 tps (ctx1024); 47.73 ms / 20.79 tps (ctx256) |
| Option C FP16 cache | 1.37 s / 186 tps | 50.52 ms / 19.77 tps |
| M64 exact | — | 139.2–159.8 ms / 6.27–7.16 tps |

## Reproduce the standalone check

```bash
# Host (mainline-only; no Qwen4 PR code)
python3 .local-re/repro_moe_m_parity.py --model-dir /tmp/moe_repro --output-dir /tmp/moe_repro_out
python3 .local-re/repro_moe_m_parity.py --model-dir /tmp/moe_repro_w8 --output-dir /tmp/moe_repro_w8_out --bits 8

# Device (XH2 ASIC): copy 4 flat files (moe_m1_graph.strip.hmm,
# moe_m8_graph.strip.hmm, weights.bin, weights.bin.json) into <dir_on_device>
python3 .local-re/repro_moe_m_parity_eval.py <dir_on_device>
```

Expected for both `--bits 4` and `--bits 8` (seed 7):
`RANDOM_ROWS: maxdiff 0.09259033203125 bitwise False`,
`ALL_IDENTICAL: maxdiff 0.0 bitwise True`,
`ROW0_PLUS_7_ZEROS: maxdiff 0.0 bitwise True`.
The invariant to check on any vendor build is `ALL_IDENTICAL == 0.0 bitwise`
vs `RANDOM_ROWS != 0.0`; the toy magnitude is not the trained-model ULP.

## Closing correction (30,000-instance + paired end-to-end controls)

After issue #13's initial reports, two larger controls reversed the conclusion:

- **30,000 real hidden states**, real Qwen4 layer-0 MoE weights, M=1 vs M=8,
  row 0 fixed: **100.0% bitwise identical, maxdiff 0.0** (median output max
  `0.0575`). Random-input positive control on the same HMMs: `maxdiff 0.0476`,
  bitwise False. The 1–2 ULP drift only appears on random/out-of-distribution
  inputs.
- **Paired end-to-end (3,050 real steps)**: both the exact-unrolled M1 verify
  and fused capacity-2 verify diverge ~1–2 logits from canonical single-token
  decode on real prefill state and can enter repetition loops; running the
  capacity-2 graph as the **sole** decode path (no separate M1 graph) also
  produces repetitive output. All 80 cache ports + `ple_conv_in` were bitwise
  identical with matching conv layouts (`[1,1,1]`, `[0,8,2]`), so the root
  cause was **separately compiled capacity-N / explicit verify stage blocks and
  state handling on our side**, not `xh2.moe_block`.

PR #12 and issue #13 were closed with this correction. The correct path for
M=N>1 is one capacity-parameterized graph that reuses canonical decode's
compiled M=1 stage blocks with layout-compatible loop-carried state and hoisted
weight reuse, validated against the HF reference before enabling speculation.
