# Verify tree / scratch state (`verify_8` contract)

## Official ABI facts

Official `verify_8.hmm` has 106 inputs / 45 outputs:

- logits output
- per full layer scratch:
  - `verify_scratch_key [1,2,12,256]`
  - `verify_scratch_value [1,2,12,256]`
  - `idx_k [1,1,12,128]`
- 5 DFlash layer scratch states
- recurrent/GDN scratch:
  - `recurrent_mixed_qkv [1,12,30,8192]`
  - `recurrent_beta/g [1,12,30,32]`
  - `ple_conv_input [1,12,8192]`
- tree masks:
  - `tree_attn_mask [1,1,8,8]`
  - `tree_conv_indices [3,8]`
  - `tree_gdn_mask` / `tree_gdn_mask_strict`
  - `tree_ple_conv_indices [3,8]`

`max_commit_length = 12`: scratch has 12 slots, verify_8 uses slots 0..7.

## Proven XH2 toy results (`output/proofs/verify_tree_scratch/`)

- Both cases PASS on XH2
- tree logits vs sequential verify parity: ≤ 9.5e-7 host, ≤ 0.0162 on XH2
- scratch key/value/idx_k maxdiff ≤ 0.0005
- GDN deferred state maxdiff ≤ 0.0205
- padding rows remain zero

## Semantics / traps

- Tree mask/index semantics must match official slot -> parent mapping; do not
  treat verify as dense causal over rows.
- Keep per-layer scratch small and internal instead of returning stacked full
  state rows; old `verify_s4` stacked 252 MB caused +210 ms.
- In-place cache state mutates on verify; commit must apply only accepted rows
  in order.
- G32E8 V group quantization couples masked V rows in a 64-row group; prove
  masks with K-only perturbations when validating masking semantics.
