# TopK ops (`logits_topk_{1,6,8,12}` and long-context selection)

## Official 5-input TopK ABI (`PenalizedTopK`)

Official `logits_topk_{1,6,8,12}` inputs:

- `logits [1,S,248320] float16`
- `token_mask [S,7760] int32` — 1 bit = token allowed; bit 31 uses sign-bit
  handling
- `mask_enabled [S] int32` — 0 disables the mask for that row
- `bias_ids [S,64] int32`, `bias_vals [S,64] float16` — additive ranking bias
- outputs: `topk_values [1,S,128] float16`, `topk_indices [1,S,128] int32`

Official semantics verified on XH2 (probe + toy):

- `topk_values` are the **unbiased raw masked logits**; bias only changes rank.
- Banned/invalid slots emit value **`-inf`** and index **`-1`** (not `-65504`).
- Duplicate/equal biased scores may be returned in any tie order; validate
  biased-score multiset/descending order plus index->raw-value mapping.
- Masking happens before ranking; a large positive bias cannot resurrect a
  banned token.

Shared implementation: `tiiny_export/exporters/common/craft/penalized_topk.py`.
Toy proof: `output/proofs/topk_perf/`.

## Resident timings (XH2, median ms, 3 warmups + 25 runs)

| S | official | baseline | index_gather | index_gather_stable |
|---:|---:|---:|---:|---:|
| 1 | 0.59 | 1.47 | 1.48 | 26.8 |
| 6 | 0.65 | 7.35 | 7.34 | 55.4 |
| 8 | 0.67 | 6.37 | 6.37 | 30.7 |
| 12 | 1.05 | 10.34 | 10.38 | 84.1 |

- Official remains 2–10× faster; `index_gather_stable` is discarded.
- Semantics are PASS for all 3 craft variants across all 4 buckets; earlier
  failures were stale `-65504`/biased-value reference and strict tie ordering.

## Long-context selection TopK

Native `TopK(512, xh2_vp)` over N=262144 lowers to 4×65536 local scans +
`mergeTopK`. XH2 proof (`output/proofs/longctx_topk/`):

- all values maxdiff 0 vs reference
- device-resident median **9.66 ms** (runner wall ~10.2 ms; copies ~0.5 ms)
- tie index order is not index-sorted; assert value mapping, not raw index order

## Performance direction

- Keep all TopK/penalty/mask work on device; avoid 8 MB logits D2H.
- Do not assume official speed comes from the same graph/special primitive; the
  official `topk` HMMs are weightless small components.
- Current craft baseline is correct but open on performance; do not re-enable
  blanket 16-bit fallbacks to chase it.
