# QSA indexer / cache update / sparse select-attention

## Official ABI facts

Official Dec-21 Qwen4 HMMs have 10 full-attention layers
`[3,7,11,15,19,23,27,31,35,39]`, each with:

- main `kcache [1,2,4096,256] int8`, `vcache [1,2,4160,256] int8` (4096+64 guard)
- `qsa_index_kcache [1,1,1088,128] int8` (1024+64 guard)
- `qsa_raw_tail_k [1,1,3,128] fp16`, `qsa_tail_rope [1,2,64] fp16`
- official fused chain: `qsa_indexer_cache_update → qsa_index_scan_local_topk
  → qsa_topk_merge → qsa_sparse_attention`; no selected-KV materialization

QSA config: `indexer_head_dim=128`, `indexer_n_heads=4`, `compress_ratio=4`,
`head_dim=256`, `rotary_dim=64`, `mrope_section=[11,11,10]`.

## Indexer / cache update (`Qwen4MoeQSAIndexer`)

- `index_qk_proj` outputs 4 query heads ×128 + 1 raw key head ×128.
- Raw K is masked by `linear_mask`, rolled in a `(1,1,4,128)` tail; completed
  groups average 4 raw keys → k RMSNorm → RoPE at group-first position →
  compressed key `(1,1,128)`.
- Rolling tail states:
  - `tail_raw [1,1,4,128] fp16`
  - `tail_rope [1,2,64] fp16`
- Decode rewrites the current compressed slot every token and selection excludes
  it via `visible = floor((p+1)/4)`; prefill writes `ceil(current/4)` rows.
- Cache capacity must equal `kv_capacity // 4`; prefill/decode need the same
  cache port/layout/tail states.

## `xh2.sparse_attention_select_kv` contract

- `query [1,Hq=4,Sq,D=128]` FP16 or packed int8/int16
- `index_key_cache [1,1,N,128]` same width (N = payload_rows / pool_size)
- `payload_cache` / `payload_cache_1`: logical FP16
  `[1,Hkv,N*pool_size,Dp]` — must be FP16
- output `[1,Sq,Hkv,candidate_topk*pool_size,Dp]` (5D if Hkv>1 else 4D),
  unused slots zero
- `valid_length=P` raw past tokens, `current_length=C` valid query rows
- visible compressed count for row j: `floor((P+j+1)/compression_ratio)`
- score = ReLU(dot(q_h,k_n)) summed over heads × `head_weights` ×
  `score_scale=1/sqrt(128)`; LUT is 280-entry exp table
- selected KV **excludes open-group tail**; tail must be included separately

## Toolchain survey for fused packed sparse attention

Official `decode_1.hmm` ELF strings expose dedicated fused primitives:
`primitive_tiiny_xh2_qsa_indexer_cache_update`,
`primitive_tiiny_xh2_qsa_index_scan_local_topk`,
`primitive_tiiny_xh2_qsa_topk_merge`, `primitive_tiiny_xh2_qsa_sparse_attention`.
No local toolchain Python/C++ op exists for `qsa_*`; these are closed official
HMM kernels.

Available local `xh2` building blocks:

- `xh2.sparse_attention_select_kv`: payload cache **must be FP16**, outputs
  materialized FP16 selected KV (`candidate_topk <= 512`).
- Compiler lowers it to `xh2.sparse_attention_score` +
  `xh2.sparse_attention_topk_gather` (+ gathers). `sparse_attention_topk_gather`
  still materializes FP16 selected rows.
- `xh2.sparse_attention_score`: works on packed int8 index cache; outputs FP16
  scores.
- `xh2.sparse_attention` (Sol512) is long-context 512-token page sparse
  attention, not QSA 4-token block selection; requires D=128/equal heads.
- `tir.static_attention` sparse routing block IDs are 512/1024-token tile
  granularity and require equal Q/Hkv; cannot express QSA 4-token blocks + GQA
  16/2. `scheduled_static_attention` with packed K/V supports GQA but lowers to
  per-head loops.
- `xh2.attention` static can read packed K/V with additive mask, but is dense
  over the masked KV capacity; masked rows still cost tile work (decomposed toy
  ~5.9 ms vs 3.82 ms select_kv baseline).

## Craft implementation state

- `Qwen4MoeFullLayerQSA` embeds `Qwen4MoeQSAIndexer` and optional sparse path.
- `QSASelectKV` / `QSASelectKVPair` keep `score_scale = 128**-0.5`.
- Default QSA compressed cache spec is **logical FP16**
  `TensorSpec((1,1,capacity/4,128))`; `select_kv` packs to g32e8
  (`q_bits=k_bits=8`). `QWEN4_QSA_INT8=1` is an explicit-layout experiment but
  prefill/decode layout mismatch remains a known blocker.
- Main KV sparse prototype requires `cache_hmfp=False` because select_kv
  payload must be FP16; this is a validation scaffold, not final speed path.
- Sparse prototype: `QSASelectKVPair` selects 512×4=2048 K/V rows + 3 tail rows
  via `DynamicSlice`, static non-causal FlashAttention over 2051 rows with
  additive mask from `model.qsa.attn_pos`. For prefixes `<2048` tokens this
  union equals dense causal attention (parity oracle).

## Measured XH2 results

- QSA indexer/cache update toy: PASS; resident **0.32–0.36 ms**
  (runner wall 7–12 ms dominated by host copies)
- `select_kv` + tail + 2051 attention toy: PASS; resident **3.82 ms**
  (runner wall 13–23 ms)
- 40-layer dense+aux QSA (`qsa40`): decode median **68.3 ms** (66.8–72.2) vs
  46.3 ms non-QSA control = +22 ms for 10 indexer stages → **QSA must replace
  dense attention**, not run as aux.
- 4-layer sparse pair (`qsa4s`): 4/4 short-prefix top-1 match vs dense; long
  4080-prefix top-1 3/6; resident 14.5 ms vs 12.0 ms dense due fixed 2048-row
  selected-KV materialization.
- Decomposed packed-cache toy passes correctness at **5.83–5.97 ms** vs 3.82 ms
  baseline; still needs fused packed QSA path for speed.
- Split timing on XH2 (`qsa_select_only` vs `qsa_attn_only{8,16}`):
  - select/topk/gather only: **1.03 ms**
  - 2051-row attention 8-bit (production qkvp=8): **1.99 ms**
  - 2051-row attention 16-bit (toy setting): **3.02 ms**
  - production sparse decode path therefore ~3.0 ms per QSA layer before graph
    overhead; 10 layers ~30 ms, confirming fused packed QSA is needed to
    approach official 33 ms total decode.
  - Tile tuning: `q64_k1024` best at **1.736 ms** (`q64_k512` 1.85 ms,
    `q64_k2048` 1.92 ms, `q128_k1024` 1.78 ms, default 1.99 ms). Scheduled
    `static_attention` + `head_tile=2/4` rejected for this geometry; `head_tile=1`
    was 1.88 ms.
- **Manual decode attention decomposition** (`GroupMatMul(rep)` + `Softmax` +
  `MaskedAdd` + `GroupMatMul(rep)`) on the same FP16 selected K/V + tail:
  - **0.279 ms** resident in the isolated attention toy vs 1.99 ms
    `xh2.attention` (~7× faster); combined select+manual toy **1.01–1.09 ms**
    (context-only or context+keys/mask outputs)
  - matches `xh2.attention` 8-bit output within maxdiff **0.0137**; both differ
    from FP32 reference by ~0.67 because both use 8-bit-equivalent matmul
    quantization (reference tolerance must account for device attention bits)
  - requires FP16 Q/K/V; explicit HMFP8 matmul requires reduction axis multiple
    of 64 (2051 not aligned; pad to 2112 if trying HMFP8)
  - **Full-layer result invalidated the toy speedup:** decode-only 40-layer
    `qsa40s4` (FlashAttention) **74.03 ms** vs `qsa40s5` (manual) **74.85 ms**;
    dense `qsa40r` **50.53 ms**. The sparse full layer emits FP16 full-cache
    and selected-KV stores (`cache_layouts=0`, full-cache `[1,1,4096,256]`
    stores) that dominate; see [kv-cache-write.md](kv-cache-write.md).
- Manual select decomposition (`sparse_attention_score` + `TopK` +
  `GatherElements`) was **3.76 ms** vs built-in select **1.03 ms** — keep the
  built-in `sparse_attention_select_kv` op. Packed int8 payload is rejected by
  op verifier (payload must be FP16).
- 40-layer dense QSA pair (`qsa40p`): 18.04 GB, 1262 checkpoint reads; short
  prompt prefill 151 tok/s, decode 15.45 tok/s (~65 ms); long prompt prefill
  735.57 tok/s, decode 14.13 tok/s. Coherent output.
- 40-layer sparse QSA (`qsa40s4`, KV capacity 4096, logical-FP16 caches,
  `llm_opt=False` for sparse buckets) now validates on XH2: cache-port ABI PASS,
  shared prefill/decode load+wrap PASS, top1 matches dense qsa40r on both short
  (100-token) and 2100-token synthetic prompts.
- Sparse vs dense 40-layer decode timing (same direct test):
  - prompt 100: dense **60.0 ms**, sparse **81.4 ms** (+21.4 ms)
  - prompt 2100: dense **67.7 ms**, sparse **91.7 ms** (+24.0 ms)
  - these `compare_sparse_dense_40l.py` numbers include host-output copying;
    resident decode-only (zero caches, no output D2H): dense `qsa40r` **50.53
    ms**, sparse `qsa40s4` **74.03 ms**, sparse `qsa40s5` **74.85 ms**
  - confirms materialized select_kv + sparse attention adds ~23–24 ms total
    (~2.4 ms per QSA layer) and is slower than dense; the full-layer cache
    callouts/FP16 copies are a major part, not just attention tile time; need
    packed/fused path or proper in-place FP16 cache update.
- ABI trap found in sparse export: with `llm_opt=True`, `modify-llm` auto-HMFP
  converted prefill main KV to INT8 while sparse decode kept it FP16; explicit
  packed int8 QSA cache kept dtypes aligned but produced different prefill vs
  decode physical layouts (`[1,1,256,1]` vs `[1,1,4,64]`). Fix for prototype:
  logical-FP16 main+QSA caches with `llm_opt=False` on sparse graphs (both
  buckets), then validate with `check_cache_ports.py` + real HMM dtype check.
- Sparse `decode` FP16 cache callout fix: `xh2.KvCacheOp(only_stage_one=True)`
  on single-token FP16 updates aliases the cache input GM layout and removes
  the full-cache SM->GM stores; sparse full-layer `final_store_bytes` dropped
  from **27.1 MB to 10.3 MB** with only selected-KV materialization remaining
  (8× `[1,1,2051,256]`). See [kv-cache-write.md](kv-cache-write.md).
- Dynamic `xh2.attention` length behavior (`qsa40s7` probe): masks are accepted
  in IR but **ignored** by the dynamic primitive; `old_length/current_length`
  select a contiguous prefix (`old=L-1` attends L rows). Without mask, s7
  block drops to `final_ops=9,347`, load42.3 MB, store5.25 MB, but is only
  correct when visible selected rows are a full 2048 + contiguous tail.
- Compact-prefix wiring (`qsa40s8`): tail rows (≤3) are overlaid after
  `visible_rows` with three `where` passes; dynamic attention attends
  `visible_rows+tail_count` rows. Toy correctness matches 8-bit ref for short
  and long cases. Full layer block: 17.9k ops, 48.1 MB load, 10.4 MB store
  (dense reference 9.3k ops, 38.8 MB load, 0.9 MB store), **but resident
  decode-only measured 91.75 ms vs `qsa40s6` 70.97 ms and dense 50.36 ms** —
  reverted from `qsa.py`; see [dynamic-masked-attention.md](dynamic-masked-attention.md).
  Compaction via `hmir.gather` was ~3 ms slow in toy; `where` ~1.28 ms in toy.

## Rules

- Never run indexer as an extra dense-attention pass; replace dense attention
  or fuse packed selection+attention.
- Keep `score_scale=1/sqrt(128)`; verify shape contract `N = payload_rows/4`.
- Include open-group tail separately; unused selected slots must be zero.
- Tail/MRoPE use `Qwen4MoeRope` MRoPE cos/sin, not a standalone 1D table.
- Prefill and decode must share identical QSA cache role, shape, dtype, layout.


### 2026-12-28 sparse decode overhead isolation (production unloaded)

- `qsa4s` sparse vs `qsa4d` no-QSA control (4 layers, 3 linear +1 full, W4/int8):
  resident decode-only valid34 **10.83 ms vs 8.71 ms**; sparse adds **~2.04 ms
  on the single full-attention layer**. Same at valid2100 (11.35 vs 8.79).
  Full40: dense QSA `qsa40r` **50.00 ms valid34 / 50.94 ms valid2100**;
  sparse `qsa40s6` **65.97 / 70.91 ms**. Dense `xh2.attention` flash costs
  only ~0.09 ms/full-layer at valid2100, so at ≤4096 cache sparse is a net loss.
- `qsa4opt` tested `llm_opt=True` with a temporary monkeypatch forcing
  `auto_hmfp_cache=False` (monkeypatch is NOT committed): HMMs have FP16 main
  KV + FP16 compressed cache, llm_opt=true, ABI matches. Timing **10.75 /
  11.06 ms** vs sparse llm_opt=false 10.83 / 11.35 -> **no speedup**;
  llm_opt hypothesis rejected. `/tmp/export_qsa4_llmopt.py`.
- Split-compose attention without K/V `concat` (`select_manual_split.py`,
  selected 2048-row + tail 3-row separate matmuls, masked softmax concat):
  toy valid34 **0.559 vs base 0.521 ms**, valid2100 **1.059 vs 1.045 ms**;
  maxdiff 2e-4. No win; concat copies are not the overhead.
- `sparse_attention_select_kv` + manual attention toy base is 0.52ms at
  valid34 / 1.05ms at valid2100 resident incl launch; full-layer delta is
  ~2ms, so local graph composition cannot recover the gap without a fused
  packed `qsa_sparse_attention` primitive (absent local toolchain) or avoiding
  sparse for short/mid contexts.
- Operational: production `qwen4-unbound-runtime` NPU server was unloaded on
  user permission (PID 1973397 terminated; port 8000 closed) to free NPU DDR.
  Local stale QSA work/output dirs were cleaned to fix 100% disk; keep
  `output/proofs/qsa_select_attn/SCRATCH.md` current.


### Dynamic-attention sparse compose (s9, 2026-12-28)

- **Fix for local sparse penalty:** dynamic `xh2.attention` over `keys=concat(selected_k,tail_k)`
  with `past_length = selected(2048) + tail_count - 1`, `current=1`, no mask and no
  compaction. Exact when `valid >= 2047` (all 512 selected blocks visible; no
  padding before tail); wrong below 2047, where dense flash is cheaper anyway.
- Single real layer toy (`output/proofs/qsa_select_attn/layer_toy/`, layer3):
  - dense QSA: 1.206 ms valid34 / 1.596 val2100 / 1.820 val4095
  - manual sparse s6: 3.64–3.66 ms
  - dynamic FP16 s9: **2.37 / 2.53 / 2.35 ms**
  - dynamic packed HMFP8 s10 (default): **2.08 / 2.13 / 2.08 ms** -> saves
    ~1.5–1.6 ms/layer (~15–16 ms across 10 full layers), flat with context;
    residual vs dense only 0.26–0.53 ms/layer (select/gather).
  - output parity vs s6 at valid2047/2100/4095: maxdiff 0.0053 / 0.0 / 0.0053
    for both s9 and s10.
- Wired as `Qwen4MoeFullLayerQSA(sparse_attention_dynamic=True)`; export with
  `QWEN4_QSA=1 QWEN4_QSA_SPARSE=1` emits bucket `1` dense short decode plus
  extra bucket `decode_sparse` (`decode_sparse_path`,
  `decode_sparse_ports_path`, `decode_sparse_min_valid=2047`) and runtime
  dispatches by `past_length`. See [dynamic-sparse-attention.md](dynamic-sparse-attention.md)
  for the complete contract, measurements and failure modes.
- Residual s9 vs dense gap (~0.5–0.9 ms/layer) is the device select/gather op
  (4 MB selected K/V materialization); proven no host copy: HMM ELF contains
  device primitives only, runtime execute is synchronous; generated sparse
  `output.cpp` is 5× dense due generic prefill-grade select/gather expansion.

## External cross-check (maci0 Roofline v3 / Mistral-5-Nano (NemoChonk)

An independent build of the same architecture class (95B-A7B MoE + DSA +
DFlash2 drafter) landed at 17–25 tok/s on the Pocket Lab and confirms/refines
our findings:

- **Odd verify widths win**: hmcc token-shards even T across the 2 IPU cores into
  slow `moe_loop`; odd T (1/3/7) replicates TopK and weight-shards — bit-exact
  AND 1.5–2.5× faster per token (T=7 distinct ≈ T=2 latency). Their default is
  adaptive DFlash2 `--verify-width auto` over {3,7}, with a one-way fallback to
  plain decode after cumulative acceptance ≤ 1.70. This changes the sparse-vs-dense
  economics above: speculative rows amortize the fixed select/gather cost.
- Lazy DSA switch at pos≈2048 with 0 extra weight DDR matches our
  `decode_sparse_min_valid=2047` exactly.
- See [moe-verify-widths.md](moe-verify-widths.md) for the full rule set.
