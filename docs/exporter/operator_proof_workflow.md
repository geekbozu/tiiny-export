# Qwen4 operator proof workflow

This is the gate between "we think the compiler/op does X" and wiring a feature
into the 40-layer production pipeline. It exists because cache layout, dtype,
and graph-boundary assumptions are much cheaper to falsify in a standalone toy
HMM than in a full 18 GB export.

## Two layers, one direction

1. **Toy / operator proof layer** — standalone HMMs or pure NumPy/Torch math.
   - Prove one contract at a time against official HMM ABI (`/tmp/official_abi.json`,
     `/tmp/official_decode_1.hmm`, `/tmp/official_prefill_256.hmm`,
     (RE dumps: `.local-re/official_qwen4/`, gitignored) or an independent NumPy/PyTorch reference.
   - Weightless HMMs or tiny weight packages (few MB max); one stage graph;
     compile time target < 2 min.
   - Deliverables in `output/proofs/<name>/`:
     - `generate_hmm.py` or equivalent host build script;
     - compiled `*.hmm` + `ports/*.json`;
     - `run_on_npu.py` which builds deterministic inputs, computes the reference
       on-device with NumPy/Torch, runs the HMM through `tiiny_runtime` /
       `tiiny_example.common.runtime.craft.load_session`, asserts tolerances and
       prints `PASS/FAIL` + maxdiffs;
     - `README.md` with contract, exact shapes/dtypes, run command, and result.
   - Do not use a 4-layer or 40-layer model export as a proxy for operator
     behavior. Those are integration, not proof.

2. **Real pipeline layer** — only after the toy proof is green.
   - Implement the proven primitive/recipe in the proper location:
     - shared generic op: `tiiny_export/exporters/common/craft/`
     - Qwen4-specific graph/model: `tiiny_export/exporters/llm/qwen4_moe/craft/`
     - runtime wiring: `tiiny_export/vendor/tiiny_example/...`
   - Follow `AGENTS.md` and the normative skills (`exporter-porting-style`,
     `craft-graph-authoring`, `xh2-hardware-and-ops`, `export-debugging`).
   - Validate on the real 40-layer bucket graphs (`prefill_256`/`decode_1` etc +
     any verify/draft/commit buckets, plus optional speculative buckets) through
     the proper package and `serve.py` / Speed-Bench. No toy speed claims.
   - Cache role/dtype/strides/layout checks happen on the real compiled ports
     before packing/deploying.

## Performance is a second pass gate (mandatory for every toy)

Correctness PASS is not enough for an operator proof. Every toy README must also
record a **device-resident timing pass**:

- Allocate inputs/outputs/cache buffers once on the NPU; run warm-up iterations
  then N timed runs without host H2D/D2H copies (or subtract/quote host-copy
  time explicitly). Use `set_dev_input` / device-bound inputs / raw
  `tiiny_runtime` model calls, not `run_named` with fresh NumPy/Torch tensors per
  call.
- Compare apples-to-apples against the official HMM component where one exists
  (`topk/logits_topk_{1,6,8,12}.hmm`, `commit/{1..12}.hmm`, `draft_{8,12}.hmm`,
  `verify_{6,8,12}.hmm`, `decode_1`/`prefill_256`), using the same shapes, dtypes,
  batch, and number of rows. If the official op has no same-shape benchmark,
  state the derived budget and the unknowns explicitly.
 - Timing observations (device-resident `model.run()+sync()`, inputs set once,
  outputs left on device; per-call host copy excluded):
  - `qsa_select_attn` 2051-row select+tail+attention block: **3.82 ms median**
    (runner wall 13–23 ms was mostly host payload/selected-KV copies). Still
    too high for 10 QSA layers inside a 33 ms official decode; fused sparse
    attention/packed payload path needed.
  - `qsa_cache_update` block: **0.36 ms** prefill s256 / **0.32 ms** decode s1
    (runner wall 7–12 ms was host copies + Python tensor setup).
  - `longctx_topk` N=262144,K=512: **9.66 ms median** resident vs ~10.2 ms
    runner wall (~0.5 ms copy overhead). This is genuine op execution for the
    current 4×65536 local TopK + mergeTopK lowering; not directly comparable
    to official `logits_topk_8` (8×248320, k=128, 1–2 ms). Earlier same-ABI
    `PenalizedTopK` 10–12 ms vs official 1–2 ms also needs a resident re-check
    to remove copy artifacts before optimizing.

A toy with correctness PASS but missing or obviously non-competitive timing
stays marked **PROVEN (math only), PERF OPEN**.

## Editing / subclassing rules (from AGENTS.md + skills)

- No changes under `tiiny_export/vendor/**` without explicit human approval.
- Keep model families isolated (R1); shared infrastructure goes under
  `tiiny_export/exporters/common/` or `common/craft/`.
- Prefer explicit Craft `@component`/`@operation` ops and existing SDK APIs over
  one-off graph hacks; fix alignment at the producer (`TensorTransform`, packed
  `CacheSpec`),
- Cache contract is part of the graph ABI: both prefill and decode (and
  verify/commit when they share state) must declare matching cache roles,
  shapes, dtype/encoding, and physical layouts; declare explicit
  `CacheSpec(..., packing=Hmfp8Packing(axis=...))` where packed storage is
  intended and run a compile-only layout audit before packing weights.
- Cache updates must keep the write-back handle live (return/consume it from the
  stage) or DCE drops the update and its bound weights.
- Quantization defaults stay locked (W4 SSFP4 bulk, W8 sensitive projections,
  FP16 router/GDN gate projections, HMFP8 KV unless a proven reason to change).

## Official Qwen4 HMM feature checklist

Evidence source: `official_qwen4` Dec-21 `HMM0 v2.4.0` weightless graphs.

| Feature / official graph | What must be proven | Status |
|---|---|---|
| QSA indexer math + rolling tail + cache update | projection split, GemmaRMSNorm `(1+w)`, MRoPE half-split RoPE, 4-token pooling, group-first RoPE, tail state, partial-group visibility | **PROVEN on XH2** `output/proofs/qsa_cache_update/` (tail_rope exact, cache maxdiff 0.056 bfp8 ref; shared cache in-place across prefill/decode) |
| `xh2.sparse_attention_select_kv` / QSA block selection | ReLU-sum over 4 index heads, `score_scale=1/sqrt(128)`, top-512 blocks, pool=4 expansion, unused slots/ordering, `valid/current` visible count | **PROVEN on XH2** `output/proofs/qsa_select_attn/` |
| Sparse attention over selected KV + open-group tail | 2051-row union (2048 selected + 3 tail), additive mask, static non-causal attention vs NumPy reference | **PROVEN on XH2** `output/proofs/qsa_select_attn/` (selected/tail/mask exact; ctx maxdiff ≤0.0099) |
| Long-context selection >65536 candidates | `qsa_index_scan_local_topk` + `qsa_topk_merge` equivalent / local scan + merge top-512 vs exact global top-k on synthetic scores | **PROVEN on XH2** `output/proofs/longctx_topk/` (N=262144,K=512 values exact; hardware tie order mixed/deterministic) |
| Fused sparse attention over packed KV | packed-cache selection/attention without FP16 selected-KV materialization; equivalent output to reference; shape/layout contract | needed (after selection toy) |
| `kv_cache_write_batch` | paired K/V batch write semantics vs per-layer writes; cache layout compatibility | needed |
| `moe_loop_mac` / MoE loop | MoE M=1 vs M=8 real-state exactness (reversal of vendor-bug theory) + loop ordering | **proven** (30k states bitwise exact; production dense packet) |
| `verify_{6,8,12}` | per-layer verify scratch K/V/idx_k shapes/contents, tree masks (`tree_attn_mask`, `tree_conv_indices`, `tree_gdn_mask*`, `tree_ple_conv_indices`), 8-row verify vs sequential reference; `recurrent_mixed_qkv/beta/g`, `ple_conv_input` handoff | **PROVEN on XH2** `output/proofs/verify_tree_scratch/` (tree/sequential parity ≤0.0205, pads zero) |
| `draft_{8,12}` | official ABI `anchor_input_embeds`, `valid_length`, `dflash_rope_cos/sin`, 5× `past_dflash_{key,value}_cache` int8; outputs `logits (1,S,248320)` and `selector_hidden (1,S,256)`; match SpecForge reference | **PROVEN (reduced toy) on XH2** `output/proofs/draft_abi/` (ABI/mask/ring/extra-V semantics; G32E8 V-coupling documented; official oracle probe pending) |
| `commit_{1..12}` | `accepted_indices`/`commit_kv_base`/`kv_capacity`, `commit_rope_cos/sin`, GDN deferred quantities, canonical + dflash scratch state selection/pointer offsets, outputs `conv_caches_all_out`, `recurrent_states_all_out`, `ngram_conv_cache_out_0` | **PROVEN (reduce toy) on XH2** `output/proofs/commit_abi/` (ABI/semantics documented, cache in-place mutation, GDN state, QSA/DFlash commit); full-scale official oracle probe pending |
| `topk/logits_topk_{1,6,8,12}` | 5-input ABI (`logits`, `token_mask`, `mask_enabled`, `bias_ids`, `bias_vals`) → topk values/indices | **proven** (`PenalizedTopK` exact on 5 official probes) |
| GDN / conv / recurrent state threading | GDN decode block / conv cache / state update / PLE conv state; per-row state threading | production package + existing tests; verify/commit toy will cover handoff |
| PLE assets | NVMe `pread` + page cache bounds, ngram hashing separate from official C backend | production runtime proven; official PLE hashing excluded (vendor-specific) |

## Canonical official ABI facts (from `/tmp/official_abi.json`)

- Prefill (`prefill_256`) and decode (`decode_1`) are the same 131-input /
  62-output shape; caches are writable in-place inputs, no selected-KV/QSA
  outputs. 30 GDN layers expose `conv_cache_out_*`/`recurrent_state_out_*`; 10
  full layers expose canonical `kcache_input [1,2,4096,256] int8`,
  `vcache_input [1,2,4160,256] int8`, `qsa_index_kcache [1,1,1088,128] int8`,
  `qsa_raw_tail_k [1,1,3,128] fp16`, `qsa_tail_rope [1,2,64] fp16`.
- `verify_8`: 106 inputs / 45 outputs; outputs logits + 10 full layers × 3
  verify scratch (`layer_i_verify_scratch_{key,value,idx_k}`) + 5 DFlash layers
  × 2 scratch + `recurrent_mixed_qkv/beta/g` + `ple_conv_input`; tree mask inputs
  included.
- `commit_4`: 112 inputs / 3 outputs; consumes accepted indices, rope tables,
  GDN deferred tensors, canonical + verify scratch caches and QSA caches;
  outputs `conv_caches_all_out [1,30,8192,4]`, `recurrent_states_all_out
  [1,30,32,128,128]`, `ngram_conv_cache_out_0`.
- `draft_8`: 14 inputs / 2 outputs as listed above.
- Toolchain capability vs current pipeline: the toolchain supports long-context
  selection beyond the single-op `sparse_attention_select_kv` 65536 cap —
  `TopK(512, xh2_vp)` over N=262144 lowers to 4×65536 local scans + `mergeTopK`
  and is proven XH2-exact in `output/proofs/longctx_topk/`. Our **current Qwen4
  pipeline** does not yet wire that local-scan/merge selection or fused sparse
  attention into the graph recipe; completing that is graph/pipeline
  composition using supported ops, not a toolchain limitation. Official
  `tiiny_xh2.qsa_*` names describe the target fused recipe we need to match.

## Results log

- 2026-12-27: first three toys PASS on XH2 — QSA select+attention, QSA cache update, long-context TopK. See `output/proofs/*/README.md` (local artifact dirs; scripts generated by toy proofs).
