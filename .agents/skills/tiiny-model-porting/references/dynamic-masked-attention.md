# Dynamic `xh2.attention`: lengths work, masks are ignored

## What the compiler intrinsic actually supports

`xh2.AttentionOp` with `is_static_attention=false`, `flash=true`,
`full_valid_kv=false` compiles to the single `primitive_xh2_attention` kernel
and accepts an `attention_mask` operand in its IR signature. **The dynamic
primitive ignores that mask.**

Verified on XH2 with a zero-query toy (K=0, V row index in dim0):

- mask all-zero vs all `-65504`: output identical
- mask valid only row 1000: dynamic output = average of all 2051 rows
  (1024.0), static attention output = 1000.0
- `old_cache_length=20,current=1` -> dynamic output = average of rows 0..20
  (`10.0`); `old=0,current=1` -> row 0; `old=100,current=1` -> average rows
  0..100 (50.0). So dynamic attention attends a contiguous prefix
  `old_length + 1` rows (for query length 1).
- `full_valid_kv=true` + `attention_mask` is rejected by the op verifier.
- `flash=false` compiled to the primitive but produced wrong constant-like
  outputs in the same test; do not use it for masking.

The Python `FlashAttention` wrapper forbids dynamic+mask and routes non-causal
masked attention through `is_static_attention=true`, which lowers to a huge
TE/LUT graph (toy `attn_only8`: 50,926 ops, ~80 MB load; full sparse layer:
~62k ops, ~125 MB load, selected-KV stores). That path is correct but slow.

## Compact-prefix recipe (toy-correct, full-layer slower)

Use `DynamicAttention` in
`tiiny_export/exporters/common/craft/dynamic_attention.py`:

- pre-scaled query (`head_dim ** -0.5`),
- keys/values whose valid rows are contiguous from row 0,
- `past_length` = valid_rows - 1, `current_length` = 1.

For QSA decode, built-in select returns valid selected blocks in the first
slots (tested P20/P2047/P2052/P2100), and tail rows must follow them. Put tail
rows at `visible_rows..visible_rows+2`:

```python
keys = concat((selected_k, tail_k), dim=2)
values = concat((selected_v, tail_v), dim=2)
for t in range(3):
    row = reshape(equal(attn_pos, add(visible_rows, t)), (1, 1, 2051, 1))
    keys = where(row, Slice(2, t, t + 1)(tail_k), keys)
    values = where(row, Slice(2, t, t + 1)(tail_v), values)
attn_past = sub(add(visible_rows, tail_count), 1)
context = DynamicAttention(...)(q_scaled, keys, values, attn_past, current)
```

- This parses and is correct on all toy cases (maxdiff vs FP32 ref matches the
  8-bit attention baseline; P20 0.1028, long cases ~0.674).
- Three `where` updates cost ~1.28 ms in the toy; `hmir.gather` compaction
  cost ~3 ms (avoid; sorted/gather_macro DMA/Load did not fix it).
- Full-layer block metrics (40-layer decode `s1`):
  - static/manual (`qsa40s5`): 62k ops, 125 MB load, 27 MB store (10 MB after
    `only_stage_one`), 8× selected-KV stores
  - dynamic + prefix compaction (`qsa40s8`): 17.9k ops, 48.1 MB load,
    10.4 MB store, 2× `primitive_xh2_attention`, no explicit selected-KV store
  - dense QSA reference block: 9.3k ops, 38.8 MB load, 0.9 MB store
- **Measured full-layer result reversed the metric expectation:**
  `qsa40s8` resident decode-only **91.75 ms** vs `qsa40s6` (manual/static +
  `only_stage_one`) **70.97 ms** and dense `qsa40r` **50.36 ms**. Pair+
  wrap validation passed finite; compare prompt2100 top1 matched dense, prompt100
  top1 differed (dense 220, sparse 197; check against s6 before blaming
  compaction). The `where` compaction/dynamic-attention route was reverted from
  `qsa.py`; static/manual remains the faster full-layer implementation for now.
- Why the block summary lied: fewer ops/load/store bytes do not capture the
  runtime of the compaction/layout path; `hmir.where` lowering and dynamic
  attention operand layouts add latency that the cycle estimate did not show.
  Always take the XH2 resident measurement, not block `model.json` stats.

## Rejected alternative: divide by valid-weight fraction

Run full attention over all 2051 rows with invalid K/V zeroed, then rescue the
valid numerator by dividing by a second attention pass whose V is `1` on valid
rows and `0` on invalid rows (output `f = Z_valid / (Z_valid + n_inv)`).

- Long contexts (n_inv ≤ 3): toy output matches baseline (~0.676 vs FP32 ref).
- Short context P20 (n_inv ≈ 2030): `f` is tiny and FP16 rounding magnifies on
  division; maxdiff vs ref **0.468** vs baseline **0.103** -> rejected.
- Toy time **2.332 ms** (faster than where 2.90 ms, but not numerically safe).

## Proof scripts

- `output/proofs/qsa_select_attn/dynmask_toy.py` + `run_dynmask_toy.py`:
  lengths/mask semantics probe (shows mask ignored, lengths honored).
- `output/proofs/qsa_select_attn/select_compact_toy.py`: select + tail-prefix
  compaction + dynamic attention, checked on cases P20/2047/2052/2100.

## Rules

- Never rely on `attention_mask` for dynamic `xh2.attention`; prove mask
  behavior with a zero-query V-index toy first.
- Dynamic lengths (`old_cache_length`, `current_length`) are real and useful;
  use them to stop attention at a compacted valid prefix.
- Check high-level wrappers vs low-level op support: the Python wrapper rejects
  some combinations the compiler accepts, and the compiler accepts a mask
  operand that the dynamic primitive silently ignores.
- Validate any compaction/reordering toy against both a long case and a short
  case where many selected slots are invalid (`P=20`); long-only tests hide
  ignored-mask and gap bugs.
- Block-level ops/load/store metrics are diagnostics, not proof of speedup:
  qsa40s8 had 3.5× fewer ops and 2.6× less load than qsa40s6 yet ran 20.8 ms
  slower on XH2. Do not claim an optimization until resident decode time
  drops in the full pipeline.
