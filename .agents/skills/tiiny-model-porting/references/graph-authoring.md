# Graph authoring — fuse, batch, share, minimize

## Meaning of "fusing"

Fusing in Tiiny means **keeping the chain on device without a host callback**.
The compiler already fuses device ops inside one graph; you do not hand-write
operator fusion. Put the chain in one device graph and avoid Python/host steps,
graph boundaries, host copies, and giant materialized intermediates between
ops.

## DO

- Batch rows into wide graphs/ops (M=4/8/64).
- Keep whole chains in one graph: indexer → selection → attention → gate → MLP.
- Put verify + commit + state handoff in one graph where possible; use pointer
  offsets / device buffers instead of returning huge state rows.
- Hoist/transform weights outside loops (`TensorTransform`, CheckpointBinding).
- Use one shared weight package for all weightless HMMs.
- Emit small per-layer scratch; publish only externally consumed outputs.
- Consume/return cache write-back handles so DCE cannot drop cache updates.
- Keep cache ports declared and matched between prefill/decode.

## DON'T

- Don't split device chains into Python calls just to "fuse manually".
- Don't copy per-token logits/state to host for sampling/TopK/commit.
- Don't return giant full-row recurrent state snapshots.
- Don't use `DynamicSlice` on cache outputs or for commit rewinds.
- Don't materialize a parallel cache/layout unless proven necessary.
- Don't leave prefill/decode cache roles or physical layouts mismatched.
- Don't add standalone Pad/Concat/Slice to fix alignment; fix at producer.

## Evidence

- `fused_verify_8`: 143 ms / 8 rows (18 ms/row) vs `fused_verify_4`: 255 ms /
  4 rows (64 ms/row)
- Hoisted device loop: 0.393 ms/tok vs 0.78 M=1
- Zero-copy decode: 25.6–26.7 tok/s vs 7.7 tok/s host copies
- QSA dense+aux 40-layer: +22 ms over dense alone → graph recipe dominates
