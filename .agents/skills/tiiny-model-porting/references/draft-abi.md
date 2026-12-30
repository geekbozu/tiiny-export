# Draft ABI (`draft_8` / `draft_12`)

## Official contract

Official `draft_8.hmm` has 14 inputs / 2 outputs:

- inputs:
  - `anchor_input_embeds [1,1,2048]`
  - `valid_length [1]`
  - `dflash_rope_cos/sin [1,1,8,128]`
  - 5 layers of `past_dflash_key_cache_i [1,2,2048,128] int8` and
    `past_dflash_value_cache_i [1,2,2112,128] int8` (value includes +64 guard rows)
- outputs:
  - `logits [1,8,248320]`
  - `selector_hidden [1,8,256]`

Official `draft_12` scales sequence length to 12.

## Proven XH2 toy (`output/proofs/draft_abi/`)

- All 7 cases PASS (`P=0,5,63,64,67,131`, alternate anchor)
- determinism and perturbation checks pass
- verifies:
  - mask/ring behavior
  - extra V guard rows stay zero
  - ring slot wrapping
  - selector semantics
- tolerance note: max logits diff ~0.447 and selector ~0.474 due XH2 G32E8
  activation packing; K-only perturbations isolate mask correctness because
  G32E8 packs V along sequence axis groups and masked V rows in a group can
  alter valid-row scales.

## DFlash-2 own-stack status

- Drafter port `redhat_dflash2` + codebooks works; on-device candidate head and
  weightless TopK HMMs remove host `lm_head`/TopK tax.
- End-to-end own-stack speculative currently 2.0–3.1 tok/s (draft 50–59 ms,
  verify 140–382 ms), coherent but slower than production 20.79 tok/s; opt-in
  only until fused verify/commit/draft beats plain decode.
- Do not reuse official HMM weights (0 hash overlap W4 vs official W5 bundle).
