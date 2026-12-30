# Pointer-offset commit / commit ABI

## Official commit ABI facts

- Official `commit_4.hmm`: 112 inputs / 3 outputs (`commit_8` scales accepted
  length)
- `accepted_indices` has length k (`[4]` / `[8]`), no `-1` sentinel; each entry
  `j` commits to `commit_kv_base + j`
- `commit_kv_base`, `kv_capacity`, `commit_rope_cos/sin [1,1,k,64]`
- canonical KV, QSA, DFlash caches are in-place inputs (no cache outputs)
- GDN deferred tensors and PLE conv state passed in
- only outputs:
  - `conv_caches_all_out`
  - `recurrent_states_all_out`
  - `ngram_conv_cache_out_0`

## Craft implementation

- Pointer-offset commit (`PointerRowCommit`) implemented via
  `DeviceSlice::subslice` exposed/rebuild in runtime; pybindings:
  `DeviceTensor.subslice`, `get_dev_input`, `set_dev_input`.
- Commit row write cost on XH2: **0.043–0.063 ms**.
- DynamicSlice-based commit was **40–86 ms**; avoid.

## Proven toy (`output/proofs/commit_abi/`)

- k=1..4 cases PASS on XH2 (after runner was fixed to read in-place mutated
  device cache buffers, not returned outputs)
- canonical KV/QSA/DFlash caches mutate in place; GDN state maxdiff ≤ 0.0156
- keep cache inputs writable and shared across verify/commit graph sessions
- accepted-row pointer offset: `(accepted - 1) * row_bytes` when selecting
  last accepted row; zero-length/host rewind is the old slow path

## Rules

- Do not use `DynamicSlice` to copy or rewind caches for commit.
- Do not rotate/copy full recurrent state to host; hand off device pointers.
- Commit outputs only the three state outputs above; caches are side-effect
  inputs.
