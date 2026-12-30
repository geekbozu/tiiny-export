# Precision / quantization rules

## Defaults (no blanket 16-bit fallback)

- Bulk linear/MoE: **W4 SSFP4**
- Sensitive attention/head projections: **W8**
- Router `mlp.gate`, GDN `in_proj_a/b`: **FP16**
- KV/attention cache: **HMFP8 g32e8** (K axis=3, V axis=2)
- QKVP comparison: **8-bit**
- Tiny/sensitive weights: FP16 where needed, not blanket W8/A16

Measured fallback cost: W5 **18.6 tok/s**, FP16 KV **19.77 tok/s** vs
W4+HMFP8 **20.79 tok/s**.

## Quantization mechanics

- SSFP4/8 weight transforms match official: SSFP pipelined-TE weight/exp/scale;
  `modify_llm` all-zero disables `--modify-llm` (do not expect fusion).
- G32E8 HMFP8 packs 32-element groups sharing an exponent; V packed along
  sequence (axis=2) means groups of 64 rows share exponent → rewriting one row
  can change other row dequantized values in that group. Zero invalid padded
  tokens before packing; keep guard rows zero.
- Audit actual KV precision from `ports.json` (`pack_encoding`, `pack_axis`,
  `dtype`), not only config flags.
- Diagnose drops on XH2 by layer-0/MoE/attention isolation; exhaust zero-graph
  cost remedies (Q/K scaling, norm folding, AdaLN folding) before changing op
  precision.
- MFroPE/QSA RoPE convention: `x*cos + concat(-x[half:], x[:half])*sin` with
  MRoPE `cos/sin (1,1,S,64)` from `Qwen4MoeRope` (`mrope_section=[11,11,10]`),
  not standalone 1D table.
