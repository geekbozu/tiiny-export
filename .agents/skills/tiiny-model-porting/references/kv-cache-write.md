# KV cache write / `kv_cache_write_batch`

## Official contract (from `decode_1.hmm` RE)

- Official `decode_1.hmm` calls one `primitive_tiiny_xh2_kv_cache_write_batch`
  for the 5 DFlash layers: 10 new FP16 tensors `[1,2,1,128]`, 10 paired cache
  tensors (`K [1,2,2048,128] int8`, `V [1,2,2112,128] int8` = 2048 tokens +
  64 guard rows), then `valid_length` and `current_length`.
- `prefill_256.hmm` does not use the batch op; it uses per-cache
  `primitive_tiiny_xh2_kv_cache_write` for DFlash plus main `kv_cache` ops.
- Decoded kernel instructions confirm capacity-aware ring wrap, not fixed 64:
  - `0x34b99c`: `remuw a0, s8, s7` with `s7 = cache shape[2]`
  - `0x34b8e0`: `remuw a2, a4, a2` with `a2 = cache shape[2]`
- Our local toolchain has no `kv_cache_write_batch` Python/C++ API; craft
  equivalent uses `xh2.KvCacheOp` (and shared wrapper for ring-aware packed V).

## Cache-port graph ABI (not plain graph I/O)

Declare K/V caches through `layer_ports` (`TensorSpec` or `CacheSpec`). Cache
buffers are persistent in-place device state.

- Plain graph inputs/outputs for caches produce separate output buffers/layout
  copies; input readback can look scrambled. Do not test cache semantics with
  ordinary graph outputs.
- Correct test: declare layer cache ports, only pass scalar/new-token graph
  inputs, read persistent cache port buffers after `run`.
- Keep write-back handles live/consumed so DCE does not drop cache writes
  (`compiled kernel did not preserve layer slots {'p1'}` trap).
- `CacheSpec(shape, dtype, role="k"/"v", packing=Hmfp8Packing(axis=3/2))`
  must match prefill and decode; verify physical `cache_layouts` and byte sizes
  before deploying.

## Cache callouts: TensorSpec vs CacheSpec and hidden copies

`PortMap` still persists a layer port declared as plain `TensorSpec` (role falls
back to the logical field name `key`/`value`/`compressed`), so ABI checks can
pass while the compiler has lost cache semantics.

40-layer QSA decode `s1` full-attention block (`Qwen4MoeFullLayerQSA`):

| block property | dense `qsa40r` | sparse `qsa40s5` |
|---|---|---|
| `ports.json cache_layouts` | 20 (`k`/`v` int8 `g32e8`) | 0 (`key`/`value`/`compressed` FP16) |
| main KV input layouts | `256C` | `128C` |
| full-cache stores in IR | none | 8× `[1,1,4096,256]` FP16 |
| selected-KV stores in IR | none | 8× `[1,1,2051,256]` FP16 |
| block baseline load/store | ~38.8 MB / ~0.9 MB | ~125.2 MB / ~27.1 MB |

Dense packed `CacheSpec` writes the packed cache back in GM and attention reads
it directly. Sparse logical-FP16 `TensorSpec` main caches make `xh2.kv_cache`
produce a local/SM full-cache tensor that the compiler stores to the temp GM
buffer before select/attention, plus selected-KV stores/loads.

Rules:

- Inspect `ports.json cache_layouts` count, physical input layouts, and
  `ir_before_convert_to_cmd_ops` for `hmint.store` of full cache shapes. A
  matching prefill/decode cache ABI (`check_cache_ports.py` PASS) does not prove
  the cache path is packed or copy-free.
- `sparse_attention_select_kv` requires unpacked FP16 payload, so its main K/V
  cannot simply use an HMFP8 `CacheSpec`. Declaring
  `CacheSpec(shape, "float16", role="k")` with `llm_opt=False` compiles to
  FP16 but fails validation (`cache key: expected HMFP g32e8 ... got float16`),
  and the pre-validation block still emitted full-cache stores. Relabeling is
  not a fix.
- Dropping the updated `xh2.kv_cache` result and reading the input cache port
  directly lets DCE remove projections/cache writes
  (`compiled kernel did not preserve layer slots {'p11'...}`). Keeping the result
  live only through a tail slice still leaves the full-cache materialization.
- Plain FP16 cache ports are a validation scaffold, not a final speed recipe.
  Avoiding this copy requires a packed/fused path (or compiler support for
  unpacked in-place cache updates), not just an exporter flag.

### No-C workaround discovered: `only_stage_one=True` on single-token FP16 updates

`xh2.KvCacheOp` exposes `only_stage_one`. On a plain FP16 cache update with
`write_back=True`, the default (`only_stage_one=False`) returns a full-cache
tensor in local/SM layout, so the compiler stores the whole cache to temp GM.
Setting `only_stage_one=True` makes the result alias the input cache GM layout:

- Toy probe (FP16 `[1,1,4096,256]`, `valid=10`, `current=1`):
  `only_stage_one=True` updated row 10 exactly (rowdiff/otherdiff = 0.0, all
  finite); default mode materialized a different full-cache result.
- Full 40-layer sparse QSA `s1` full-layer block: full-cache stores disappeared
  (`8× [1,1,4096,256]` removed); `final_store_bytes` dropped from **27.1 MB**
  to **10.3 MB** (remaining stores are selected-KV materialization); block
  `cycles` estimate unchanged but runtime must be checked on XH2.
- Shared exporter wrapper `KVCacheUpdate(only_stage_one=True)` implements the
  direct `xh2.KvCacheOp` path. Restrict to the **single-token decode bucket**
  (`s=1`, FP16 caches); keep default/prefill behavior unchanged.
- This is not the same as a packed `CacheSpec` cache (still `cache_layouts=0`);
  it only removes the redundant full-cache write-back copy inside the layer.
  Selected-KV stores and FP16 payload decoding remain.

## Craft ring-wrap implementation

- FP16 cache: pass raw `valid_length` through `CppScalar` modulo capacity, then
  `KVCache(axis=2, need_align=True, write_back=True)` writes at the wrapped row.
  `output/verify` cases at capacity 64, valid 64/67, current 1 and 4 all PASS.
- HMFP8 K (`axis=3`): direct packed `xh2.KvCacheOp` with wrapped old length PASS.
- HMFP8 V (`axis=2`): vendor `tir.update_kv_cache` assumes a linear prefix and
  uses `process_tail=True`; with a wrapped slot it clears previously stored rows
  in the 64-row group. Shared `KVCacheUpdate(ring_token_capacity=...)` now
  performs group-local ring update:
  1. `DynamicSlice` the affected 64-row packed group
  2. unpack g32e8 -> FP16 (`BfpCast`)
  3. build row->new-token map `(row - offset) % 64 < new_length`, gather from
     `new_cache` and `where(valid, gathered, history)` to preserve all other rows
  4. pack group back to g32e8
  5. write group at floor-64-aligned offset with `old_cache_len_type=Floor64`
- **Do not implement the row splice with `ScatterND`/`ScatterElements`:** that
  lowering took **48.9 ms** for 3 pairs on XH2. Gather+where replacement runs in
  **0.486 ms decode / 0.514 ms prefill** (3 pairs) — ~100× faster.
- Scope: group-local path handles `new_capacity <= 64`; production prefill
  buckets (`s=256`) fall back to base update with wrapped length (linear, no
  wrap at typical prefill positions). Official batch decode writes
  `current=1`, always inside one 64-row group.
- V guard rows stay zero in the 8-case XH2 probe (FP16 + HMFP8).
- Production wiring: Qwen4 graph computes one `CppScalar(valid % capacity)` per
  forward and passes wrapped cache position to attention/QSA cache paths while
  keeping raw `valid` for attention masks/visible counts. `KVCacheUpdate` is
  used by `Qwen4MoeAttention` and `Qwen4MoeQSAIndexer` (compressed cache ring
  capacity = `kv_capacity / 4`). Main cache capacity in paired runs uses
  `QWEN4_KV_CAPACITY=4096` to match official ABI.
- Real 40-layer validation (`qsa40r`, 18.04 GB, KV capacity 4096): ports ABI
  check PASS; prefill s256 + decode s1 loaded on XH2 with shared caches; small
  `valid=0,current=4` run finite (decode 59.0 ms); ring wrap
  `valid=4092,current=4 -> valid=4096,current=1` finite (decode 62.8 ms).
  Validation script: `output/proofs/kv_write_batch/validate_real_40l_pair.py`.

## Verified results

`output/proofs/kv_write_batch/` on XH2:

- FP16 cache-port: **8/8 PASS** including `valid=64/67` wrap and multi-token
  `valid=64, current=4`
- HMFP8 explicit cache-port: **8/8 PASS** with guard rows checked; K/V dequant
  within tol, all 3 layer pairs update in place

## Trap list

- `old_cache_len_type=Mod64` is literal `oldLength %= 64`, not capacity modulo.
- A computed scalar passed as cache old length can be read stale through the
  fast path; use `CppScalar` wrapped graph operand instead.
- V cache shape includes guard rows in official ABI (`+64`); craft main cache
  shape uses exact capacity unless explicit guard added. Do not let guard rows
  enter ring indexing.
- `xh2.kv_cache` with `need_align=False` still uses direct old offset (no ring).
- HMFP8 V group packing shares exponent over 64 rows; rewriting one row can
  requantize other rows in that group (expected g32e8 coupling). Compare against
  quantized/packed reference, not unquantized history, and preserve guard rows.
