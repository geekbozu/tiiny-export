# Dynamic sparse attention for QSA decode (compose path)

This is the proven local way to compose QSA sparse decode attention from
existing XH2 primitives without selected-K/V compaction or host callbacks.
Never re-litigate mask-based dynamic attention first; the key is runtime
prefix lengths over the already-materialized selected+tail rows.

## Exact geometry

Qwen4 QSA selects `candidate_topk=512` compressed blocks with
`compression_ratio=pool_size=4`, producing `selected_k/selected_v` shaped
`[1, Hkv=2, 2048, 256]` (valid selected rows first, zero padding after), plus
up to 3 open-group tail rows from the main KV cache.

- `selected = 512 * 4 = 2048`.
- `visible_blocks = min(floor((valid + 1) / 4), 512)`; `visible_rows =
  visible_blocks * 4`.
- `tail_count = (valid + 1) % 4` (0..3). Tail rows 0..`tail_count-1` follow
  the selected rows in `concat((selected_k, tail_k), dim=2)` at positions
  `2048..2050`.
- **Full-selection condition: `visible_blocks == 512`, i.e. `valid >= 2047`.**
  Then all 2048 selected rows are valid, and the valid rows of
  `concat(selected, tail)` form a contiguous prefix of length
  `2048 + tail_count`.

## Composed dynamic-attention recipe (`s9` -> packed `s10`, default)

For `valid >= 2047`, use native dynamic `xh2.attention` directly over the
concatenated selected+tail rows. **Use the packed K/V FP16->HMFP8 form** (s10;
proven faster and same output as FP16 s9):

```text
keys   = concat((selected_k, tail_k), dim=2)   # [1,2,2051,256] fp16
values = concat((selected_v, tail_v), dim=2)   # [1,2,2051,256] fp16
pad    = zeros(1, 2, 61, 256, fp16)            # 2051 -> 2112 = 33*64
keys_p   = concat((keys,   pad), dim=2)        # [1,2,2112,256]
values_p = concat((values, pad), dim=2)
k_packed = pack_hmfp8(keys_p,   axis=3)        # G32E8 int8
v_packed = pack_hmfp8(values_p, axis=2)        # G32E8 int8 (seq axis 64-aligned)
past = 2048 + tail_count - 1                   # INT32[1]
cur  = 1                                       # INT32[1]
context = FlashAttention(num_heads=16, num_kv_heads=2, is_causal=True,
                         q_bits=8,k_bits=8,v_bits=8,p_bits=8)(
    query, k_packed, v_packed,
    past_seq_length=past, current_input_length=cur)   # xh2.attention dynamic
```

Equivalent low-level op: `xh2.attention` with `is_static_attention=false`,
`flash=true`, `is_kv_in_gm=true`, no `attention_mask`, packed G32E8 K/V,
`old_cache_length=past`, `new_cache_length=cur`. It attends rows
`[0, old+current) = [0, 2048+tail_count)` — exactly selected + valid tail.
The FP16 dynamic form (s9, `DynamicAttention`) is exact and `~0.3 ms/layer`
slower; use packed s10 for production. K/V must be padded to equal shape
(2051->2112) and both packed; V sequence axis must be a multiple of 64.

Do **not** use `attention_mask` here: the dynamic primitive silently ignores
masks. Do **not** compact padding with `where`/`gather` for long contexts;
that adds ~1.3 ms/layer of device work and was slower end-to-end (`s8`).

## Correctness and performance proof (XH2)

Single-layer real layer-3 toy (`output/proofs/qsa_select_attn/layer_toy/`,
W4/int8, FP16 caches, resident incl ~0.19 ms launch):

| full-attention layer | valid 2047 | valid 2100 | valid 4095 |
|---|---:|---:|---:|
| dense QSA (`xh2.attention` flash) | 1.44 ms | 1.60 ms | 1.82 ms |
| manual masked (`s6`) | 3.66 ms | 3.66 ms | 3.66 ms |
| dynamic FP16 (`s9`) | 2.37 ms | 2.53 ms | 2.35 ms |
| **dynamic packed (`s10`, default)** | **2.08 ms** | **2.13 ms** | **2.08 ms** |

- Output parity vs manual `s6` at valid 2047 / 2100 / 4095: maxabs
  `0.0053 / 0.0 / 0.0053` for both s9 and s10; finite.
- `s10` saves **~1.5–1.6 ms/full layer** → **~15–16 ms across 10 full layers**
  vs `s6`, and stays flat as context grows to 1M.
- Residual vs dense flash is **~0.26–0.53 ms/layer** (s10 at 4095/2100):
  almost entirely the `sparse_attention_select_kv` 4 MB selected-KV gather.
  A fused packed QSA primitive is still the only way to remove that last
  selection cost; dense grows unbounded at 1M.
- Full 40-layer dual package (`qsa40dual`, 3 graphs sharing a 17.85 GB weight
  package, KV capacity 4096, resident decode-only): dense bucket1 **46.50 ms
  valid34 / 49.05 valid2047 / 51.06 valid2100 / 52.43 valid4095**; dynamic
  packed sparse bucket **56.53 / 56.99 / 56.85 ms** at valid 2047/2100/4095
  (flat). Older manual sparse `qsa40s6` was **65.97 / 70.91 ms** at
  valid34/2100 -> sparse penalty cut from ~20 ms to ~5.9 ms at2100
  (16 ms -> 5.7 ms at4095); residual ~0.5 ms/layer is select/gather.

## Short-context guard and dual decode wiring

The recipe above is **wrong for `valid < 2047`**: `selected` contains zero
padding before the tail, so a contiguous prefix includes invalid zero rows.
Below 2047, use the dense flash path (faster anyway: 1.4–1.6 ms/layer).

Sparse-decode packages therefore emit two decode graphs sharing one FP16 cache
ABI:

1. bucket `1` — dense QSA decode (`decode_path`, used when `valid < 2047`);
2. extra bucket `decode_sparse` — dynamic sparse decode
   (`decode_sparse_path`, `decode_sparse_ports_path`,
   `decode_sparse_min_valid=2047`, used when `valid >= 2047`).

Both graphs must use the same FP16 main KV caches and logical-FP16 QSA
compressed cache; sparse `select_kv` requires FP16 payload. Both are built
with `QWEN4_QSA=1 QWEN4_QSA_SPARSE=1` and `cache_hmfp=False`;
`build_graphs()` emits the extra graph, `ComponentSpec` declares the
`decode_sparse` bucket, and runtime binds prefill + both decode sessions to the
same device cache buffers and picks the session by `past_length` against
`decode_sparse_min_valid`.

## Why the old paths are wrong (do not repeat)

- **Masked manual attention (`s6`)**: correct all lengths but expanded device
  code ~5× dense (sparse `output.cpp` ~880k lines / 4677 barriers vs dense
  166k / 1396); the helper code has only the generic
  `sparse_attention_select_kv_prefill` path, ~2 ms/layer penalty.
- **Dynamic attention with a mask**: `attention_mask` is accepted in IR but
  **ignored**. Passing mask with `full_valid_kv=true` is rejected.
- **Compaction**: `gather` ~4–5 ms toy; `where` tail insert ~1.3 ms toy and
  full-layer `s8` measured 91.75 ms (worse than `s6` 70.97).
- **Host-copy suspicion**: sparsity is **not** moving to the host. The HMM
  links device primitives `primitive_xh2_sparse_attention_score` /
  `primitive_xh2_sparse_attention_topk_gather`; direct runtime `execute()` is
  synchronous on device with no callback path. Selected K/V are materialized
  in **device DDR/GM DRAM** (~4 MB/layer), then read by the attention op.
- **`llm_opt=true` as a silver bullet**: tested with a monkeypatched
  `auto_hmfp_cache=false` so FP16 ABI stayed matched (`qsa4opt`, 4 layers):
  10.75 ms valid34 / 11.06 valid2100 vs `qsa4s` 10.83 / 11.35 — no win.
  ABI mismatch (`Incompatible device cache buffers`) comes from `llm_opt`
  auto-converting unmarked FP16 caches to HMFP8; disable it for sparse graphs
  (`llm_opt=false`) and keep explicit FP16 caches.

## Toolchain gap / next optimization

Local toolchain lacks the official fused
`qsa_indexer_cache_update -> scan_local_topk -> merge -> qsa_sparse_attention`
chain. The local `sparse_attention_select_kv` accepts only FP16 payload (packed
payload rejected) and lower stage still materializes selected K/V. That op is
the remaining ~0.9 ms/layer cost; a fused packed QSA primitive is needed to
remove it. Until then, `s9` + short dense dispatch is the correct 1M-context
composition.
