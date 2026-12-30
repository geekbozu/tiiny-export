# Living status and plan

Last update: Phase 2 cache-callout + dynamic-attention repairs.

## Production baseline (untouched)

- Plain decode: **20.79 tok/s** (ctx256), **20.51 tok/s** (ctx1024)
- Speed-Bench 1k c1: **19.8 decode tok/s**, 340.8 prefill tok/s, 0 errors
- Best own W4 SSFP4 A/B: **45.6 ms / 21.9 tok/s**

## Official reference targets

- `decode_1.hmm`: **33 ms** (~30.3 tok/s plain)
- `prefill_256.hmm`: **221 ms**
- `draft_8.hmm`: **6–9 ms**
- `logits_topk_8.hmm`: **1–2 ms**
- `commit_4.hmm`: **3–4 ms**
- Own graph: decode 48.8 ms, prefill 346 ms, draft 50–59 ms, pointer commit
  0.043–0.063 ms

## Proven on XH2

- QSA select + tail + 2051 attention: PASS, resident **3.82 ms**
- QSA indexer cache/tail update: PASS, resident **0.32–0.36 ms**
- Long-context TopK 262144→512: PASS, resident **9.66 ms**
- Verify tree/scratch: PASS (tree parity ≤0.0205 XH2)
- Commit ABI + pointer commit: PASS, **0.043–0.063 ms**
- Draft 8/12 ABI: PASS
- 5-input TopK semantics: PASS across 4 buckets; baseline ~1.47/7.35/6.37/
  10.34 ms vs official 0.59/0.65/0.67/1.05 ms; `index_gather_stable` discard
- Cache-port KV write: FP16 **8/8 PASS** incl. wrap; HMFP8 **8/8 PASS** incl.
  ring wrap + guard rows; shared `KVCacheUpdate` group-local V update
- Cache-port resident timings (3 pairs): FP16 **0.398 ms decode / 0.366 ms
  prefill**; HMFP8 ring-aware **0.486 ms decode / 0.514 ms prefill** after
  replacing slow ScatterND (48.9 ms) with gather+where
- `CppScalar` capacity modulo wired in Qwen4 graph builder and QSA/attention
  cache paths (raw `valid` ABI unchanged, one scalar per forward capacity);
  `qsa40r` 40-layer dense QSA pair (KV capacity 4096, 18.04 GB) exported,
  cache-port ABI PASS, real XH2 prefill/decode load+run PASS; wrap test
  `valid=4092 current=4 -> valid=4096` PASS (finite, decode 59–63 ms);
  overlay smoke `Qwen4MoeModel` run PASS (32 prompt + 4 gen, coherent text)

## Blockers / open

- 40-layer sparse QSA prototype (`qsa40s4`/`qsa40s5`) validates with matching
  FP16 cache ABI (logical FP16 caches + `llm_opt=False` for sparse buckets) and
  runs on XH2. Resident decode-only (zero caches, no host output copies): dense
  `qsa40r` **50.63 ms**, sparse `qsa40s5` **75.20 ms**; manual toy speedup did
  not transfer.
- Root cause found in full-layer IR: dense `qsa40r` has `cache_layouts=20`
  packed HMFP8 K/V; sparse has `cache_layouts=0` logical FP16 TensorSpec caches
  and emitted full-cache stores (8× `[1,1,4096,256]` FP16) + selected-KV stores
  (8× `[1,1,2051,256]`); block load/store ~125/27 MB vs dense ~39/0.9 MB.
- Fix 1 (`only_stage_one=True` on FP16 single-token `xh2.kv_cache`): removes
  full-cache stores; block store 27.1→10.3 MB; **`qsa40s6` resident decode
  70.99 ms** (validated pair+wrap finite; dense vs sparse prompt2100 top1 match).
  Toy probe exact: row updated, other rows unchanged, finite. See
  [kv-cache-write.md](kv-cache-write.md).
- Fix 2 (dynamic `xh2.attention`): Python wrapper static mask path expanded to
  62k ops/125 MB load; direct dynamic op has intrinsic primitive and honors
  **lengths** (`old=L-1` attracts prefix L) but **ignores `attention_mask`**.
  Recipe tested: compact valid selected rows + tail into a prefix (three
  `where` tail-row inserts; gather was ~3 ms slow, where ~1.28 ms in toy), then
  dynamic attention with `old=visible_rows+tail_count-1, current=1`.
  Toy matches reference on P20/2047/2052/2100. Full block `qsa40s8`: 17.9k ops,
  48.1 MB load, 10.4 MB store vs static 62k/125/10 and dense 9.3k/38.8/0.9,
  **but resident decode-only was 91.75 ms vs `qsa40s6` 70.97 ms / dense 50.36 ms**.
  Reverted from `qsa.py`; block metrics did not translate to runtime. See
  [dynamic-masked-attention.md](dynamic-masked-attention.md). Best sparse/QSA
  timing remains `qsa40s6` 70.97 ms; production plain untouched (47.7 ms).
- Decomposed packed QSA sparse path is 5.83–5.97 ms vs 3.82 ms baseline; no
  local fused QSA sparse op exists (official `qsa_*` primitives are closed ELF
  kernels). Official HMM also embeds `primitive_tiiny_xh2_gdn_decode_block`
  (no local primitive) plus `kv_cache_write_batch`; base graph gap to 33 ms
  still includes GDN/linear scheduling work.
- Isolated GDN decode toy (`output/proofs/gdn_decode/`): W5 full GDN block
  **0.491 ms** incl ~0.194 ms launch floor → **~0.30 ms raw**; W5 projections
  **0.414 ms** (~0.22 raw) for 22.53 MB weights ≈100 GB/s; W5 full linear decode
  layer (GDN+hyper+MoE) **1.032 ms** (~0.84 raw). W4 equivalents: 0.471 / 0.369
  / 0.956 ms. GDN non-projection core ≈0.08 ms; composition tweaks (window
  conv, combined b/a, reduced masks, split/fused projections) are bit-exact
  but ≤0.01 ms noise-level; build knobs ncore1/noopt slower, subgraph/loop
  neutral. GDN projection stream already near practical bandwidth; fused op
  upside bounded ~2.4 ms/30 layers. Production `qwen4w5` has W5 GDN (same bytes
  as official) but W8 lm_head and W5 experts vs official ~W5 head / W4 experts.
  See [gdn-decode.md](gdn-decode.md) and scratch
  `output/proofs/gdn_decode/SCRATCH.md`.
- DFlash-2 own-stack end-to-end 2.0–3.1 tok/s; keep opt-in off until beats
  production with no coherence regression
- TopK performance still behind official (correct semantics done)

## Phase plan

1. **Phase 1 (current)**: finish ring-aware cache writes + wire capacity wrap
   into real graph; validate 40-layer prefill+decode pair loads/runs with
   matching cache ABI; production untouched.
2. **Phase 2**: unblock 40-layer sparse QSA; fused packed selection/attention;
   compare dense/current/official decode.
3. **Phase 3**: fused verify/commit/draft + TopK optimization; speculative gate
   beats 20.79 tok/s end-to-end.
4. **Phase 4**: regression tests, docs, timing ledger closure.

## Living docs

- `docs/exporter/operator_proof_workflow.md`
- `docs/exporter/npu_parity_status.md`
- proof artifacts under `output/proofs/`


## 2026-12-28 QSA dynamic-sparse breakthrough and next plan

- **Solved local sparse penalty without new primitive:** QSA sparse decode now
  composes `sparse_attention_select_kv` + concat(selected, tail) + native
  dynamic `xh2.attention` with `past_length = 2048 + tail_count - 1`, current=1,
  **no mask and no compaction**, exact for `valid >= 2047` (all 512 blocks
  visible). Real layer-3 toy: packed dynamic sparse **s10 2.08/2.13/2.08 ms**
  at valid 2047/2100/4095 (FP16 dynamic s9 2.37/2.53/2.35) vs manual `s6`
  **3.66 ms** and dense **1.44/1.60/1.82 ms**; saves **~1.5–1.6 ms/full layer
  (~15–16 ms full 40)**, flat with context, residual vs dense 0.26–0.53 ms
  from select gather. Full details in
  [dynamic-sparse-attention.md](dynamic-sparse-attention.md).
- **Wiring:** `QWEN4_QSA=1 QWEN4_QSA_SPARSE=1` exporter emits short dense decode
  bucket `1` and extra dynamic sparse decode bucket `decode_sparse`; config
  adds `decode_sparse_path`, `decode_sparse_ports_path`,
  `decode_sparse_min_valid=2047`; runtime binds both decode sessions to the
  same FP16 cache buffers and dispatches on `past_length`. QSA sparse remains
  opt-in env-gated; default production path unchanged.
- **Next (in order of expected value):**
  1. Validate 4-layer dual-decode export/runtime switch on XH2 (cache ABI,
     parity across threshold, no drift at dense→sparse handoff).
  2. Export/validate full 40-layer dual-decode QSA sparse package; measure
     long-context decode at 4k/32k/1M capacity.
  3. Remaining QSA slice (~0.9 ms/layer = ~9 ms full): device
     `sparse_attention_select_kv` FP16 payload gather. Need fused packed QSA
     primitive/toolchain upgrade (official has `qsa_sparse_attention`); local
     composition cannot remove selected-KV materialization.
  4. Non-attention decode gap to official 33 ms: experts W5→W4 (~2–3 ms),
     head W8→W5 (~2 ms), GDN fusion (~2–4 ms), layer scheduling/bytes (see GDN
     scratch/reference).
  5. Phase 3 verify/commit/draft and Phase 4 regression tests/docs closure.


## 2026-12-28 full40 dual-decode validation + revised next steps

- Packed dynamic sparse (s10) is default and s9 FP16 fallback is documented;
  layer residual vs dense only 0.26–0.53 ms/layer (select/gather).
- Full40 `qsa40dual` (3 graphs shared 17.85GB, capacity4096) resident decode:
  dense **46.50/49.05/51.06/52.43 ms** valid34/2047/2100/4095; sparse
  **56.53/56.99/56.85 ms** valid2047/2100/4095. Old manual sparse `s6` was
  65.97/70.91 ms valid34/2100 -> cut sparse penalty from ~20 ms to ~5.9 ms
  at valid2100, ~4.4 ms at4095 (all remaining ~0.5 ms/layer is select/gather).
- Next after this wiring:
  1. Long-context export/validation (capacity 131k/1M) and real prompt
     dense->sparse switch test; verify PLE/cache behavior at long context.
  2. Residual QSA select/gather (~5 ms full40): needs fused packed QSA
     primitive/newer toolchain; composition path exhausted.
  3. Non-attention gaps: experts W5->W4 and head W8->W5 (user accepts quality
     loss), GDN fusion already explored/documented (no simple wiring win; needs
     fused GDN block), then re-baseline full40.
  4. Phase 3 verify/commit/draft + Phase 4 tests/docs closure.
