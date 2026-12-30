# MoE verify widths & the odd-T sharding cliff

Source: external Roofline v3 ablations on the Tiiny Pocket Lab
(LQ50-48GB @ 1400 MHz, `maci0/tiinyos-linux` mistral5 docs) +
our own M=1-vs-M=8 findings (`forensics/canonical-block-unification.md`,
`docs/exporter/xh2_moe_block_m_parity_report.md`).

## Rule

**Prefer odd speculative/verify widths (T = 1, 3, 7).** hmcc token-shards even T
across the 2 IPU cores into a slower `moe_loop`, while odd T replicates TopK and
weight-shards `moe_loop` across both cores — bit-exact (`cos = 1.0`, `max_diff = 0.0`)
and faster:

- isolated 512-expert layer: T=1 0.748 ms, T=2 1.184, **T=3 0.752 (0.667 with
  50%-shared weights)**, T=4 1.570, T=6 2.723, **T=7 1.304 (0.934 shared)** vs
  T=8 3.323 ms
- full 40-layer forward: T=1 55.35 ms, **T=3 63.97 ms (+8.6 ms for 3× tokens!)**,
  T=7 86.60 ms min

This is the same cross-core FP16 reduction-order story as our retracted
"vendor bug": expert parity per row shifts with batch composition; ≤1 ULP is expected
and harmless at realistic activations (30k real states bitwise exact).

## Draft/spec width guidance:

- Adaptive `{3, 7}` beats fixed any single width across workloads
  (10/10 prompts, 1.02–1.47× over plain T=1); route by acceptance history.
- One-way fallback: after ~6 speculative batches, if cumulative acceptance ≤ 1.70,
  finish greedily in plain decode (prevents late low-acceptance
  patches causing a bad switch).
- Odd-T works *because* the graph is row-unrolled canonical stages; that also makes
  partial rejection cheap via weightless commit graphs.

## Interaction with sparse QSA (see qsa-indexer-select.md):

Sparse select/gather is a fixed per-layer cost (~0.5–0.9 ms); wider odd verify rows
amortize it. Below ~4096 KV cache, dense flash plus odd-T spec can beat sparse-dense
hybrid; above, dynamic-prefix s9 compose stays the right long-context path.
