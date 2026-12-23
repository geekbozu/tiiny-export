# NemoChonk Performance Ledger (2026-12-21)

Running experiment log for NemoChonk verify/prefill/DFlash/CPU-expert performance.
Keep measured numbers, rejected ideas, and next hypotheses here so later sessions do not re-test them.

## Hardware / baseline facts

- XH2: 2 cores, 4 tiles/core, 4 RISC-V harts/tile @1400 MHz; 4 MiB SM/tile; GM estimate ~95 GB/s (1 core), ~131 GB/s (2 cores).
- Host CPU: 12 cores = 8 big Cortex-A720 + 4 little Cortex-A520. CPU worker rule: 7 pinned big workers + main on 8th big core; leave little cores free.
- CPU memory read ceiling measured with a 1 GiB streaming kernel: **~35.9–37.7 GB/s at 8 threads**; (~11–20 GB/s single thread).
- Current production package: `nemochonk-256k-dflash-verifyb` deployed at `/data/tiiny-ops/nemochonk/nemochonk-256k-dflash`; DFlash checkpoint `...-DFlash2`.
- Verify profile reference (11 batches, 16 tokens): `_verify_execute` 198.4 ms; `vpre` ~150.2 ms; CPU MoE 20.3 ms; propose 33.7 ms; head 11.2 ms. DFlash ~6.17 tok/s vs plain ~12.6 tok/s.

## CPU expert kernel (verify / prefill)

Kernel format: one int8 expert record = `INT8_EXPERT_RECORD_BYTES = 6,310,912` B.
Verify batch reads only unique selected experts per MoE prefix; profile per block 26.7–31.7 unique experts.

| Path | Unique experts | Bytes read | Time | Effective BW | Conclusion |
|---|---:|---:|---:|---:|---|
| Verify CPU MoE, 4 prefixes | ~116 total | ~732 MB | 20.3 ms | ~36.1 GB/s | At measured CPU memory ceiling; bandwidth-bound |
| Prefill CPU MoE, 29 tokens, 4 calls | ~148/block | ~4×0.93 GB | 106.4 ms total | ~35 GB/s | Same ceiling |
| Standalone expert / batched multi-expert | — | — | bit-identical (`torch.equal`, maxdiff 0.0) | — | Keep multi kernel (`nemochonk_experts_multi_forward`, 7 pinned workers + main) |

- The int8 dequant is fused into the matmul; activation requantization is small relative to expert-matrix traffic.
- Lower-bit CPU weights (e.g. int6/int4) would reduce the byte term almost linearly, but are a later quality/perf trade. Do not pursue until NPU verify/prefill path is fixed.

## vpre bottleneck investigation (monolithic prefix verify graph)

Measured on device with `WeightManager.stats()` and direct `run()+sync()`:

- `vpre` is **one fused kernel launch** (`kernel_launch_count = 1`); `group_wait_ns` delta ≈ wall time **149–154 ms**. Host staging/sync is not the gap.
- Zeroing `streams` / `linear_mask` only reduced ~5–7 ms → not input/routing-data dependent.
- Running an 8-block `vpre` HMM with the **full 45 GB weight package** gave **23.45 ms** vs **23.5 ms** with its own small package → package size / TLB / memory occupancy is not the cause.
- Full dense `vpre` scratch is linear at **57,726,208 B**; the 331 MB scratch belonged to `vpre_sparse`, not the dense graph.
- Ruled out: output fallback copies (runtime overlap validation rejects overlapping outputs, so direct-output path is used), per-block PipelinedTe lowering (isolated/chunk blocks already use the same cached block kernels and match sums).

### Isolated block probe sum vs prefix graph size

Isolated block timings (S=4, random inputs, cached block kernels):
- GDP MoE block: **3.72 ms**
- DSA MoE block: **3.96 ms**
- GDP attention-only block: **1.61 ms**
- GDP dense block: **2.27 ms**
- Standalone MoE, varying experts: **~2.1 ms** (unique10 ~0.65 ms; unique40 ~2.1 ms)

| Graph / chunk | Expected from isolated blocks | Measured | Notes |
|---|---:|---:|---|
| Prefix blocks 0–3 | 10.1 ms | **10.2 ms** | matches |
| Prefix blocks 0–7 | 23.1 ms | **23.5 ms** | matches |
| Prefix blocks 0–15 | 51.0 ms | **58.9 ms** | +16% over sum |
| Chunk blocks 8–15 alone | 28.0 ms | **28.4 ms** | these same layers are fast standalone |
| Full prefix blocks 0–32 | 106.7 ms | **~150–155 ms** | +40–45% over sum |

**Finding:** the slowdown is caused by the monolithic >8-block prefix HMM graph, not layer weights, block math, package layout, or data. Schedules/builds for 8/16/33 blocks share the same unique block code (`kernel_entry` ~4.1 MB; `FlowFrame.values` grows 109 → 241 → 497; only 9 unique block archives). Root internal mechanism (large kernel flow-frame/stack or schedule-scale effect) is not yet isolated, but chunking behavior is already confirmed.

**Actionable next step:** split prefix verify (`vpre`) into ≤8-block chunk graphs chained on device-aliased `streams`, preserving per-block state/cache bindings. Expected `vpre` ~107–110 ms from ~150 ms (~40 ms saved per verify batch). Sparse variants should be checked for the same size effect.

## DFlash / speculative decode progression (reference)

- DFlash2 initial greedy: 3.92 tok/s (proposal host top-k); native `TopK(xh2_vp)` ~2.2 ms vs stable ~56 ms → 4.19 tok/s.
- CPU multi-expert kernel: verify CPU MoE 45.9 → 20.3 ms/batch; prefill CPU 106.4 ms; plain decode ~12.4–12.6 tok/s.
- Verify batching + parallel CPU kernel: DFlash 3.92 → 4.19 → 5.11 → 6.17 tok/s; acceptance ~1.545 tok/batch; final stage profile above.
- Verify graph valid_len 1–4 is static-cost (~170–178 ms); smaller verify bucket requires a separate compiled graph, not just valid_len.

## Rejected / closed experiments

- A16 / SEFP16 activation experiment: did not fix spelling quality, ~30% slower prefill (114.9 vs 150.7 tok/s); reverted.
- CPU expert dequant/requant reduction: not the bottleneck; CPU path is already at memory ceiling.
- Monolithic full-graph scratch/package-size explanations: ruled out by measurements above.
- Trying `llm_opt=True` on prefix verify graph: compiler currently errors on `xh2.kv_cache` fill-length inference for this graph shape; not usable without deeper compiler work.

## Cleanup / disk lessons

- Do not keep superseded local build dirs/packages or probe exports. Low disk previously hit 97% local; remove probe package weights after extracting HMM/ports/small missing-hash supplements.
- Device package deployment and probe copies use `/data`; keep `/tmp` on device small (tmpfs). Current local free ~359 GB (59% used), device free ~211 GB (75% used) after cleanup.
- Ledger rule: record experiment, result, and conclusion in this file before running the next sweep; delete temporary packages immediately after measurement.

## Open items after vpre chunking

1. Measure chunked dense `vpre` end-to-end and verify state/cache correctness.
2. Apply same chunk check to `vpre_sparse` scan buckets (4k/16k/64k).
3. Re-profile verify/DFlash after `vpre` split; consider verify bucket sizing (2/3/4) and proposal glue.
4. Return to prefill/decode drift (`GDRBlockTriInverse`/`GDRChunkScan`) and sparse context buckets.

## Pack step diagnosis and speedups

Observed full build pack: `materialize_nemochonk.log` showed llm export alone **7m46–8m11** for 44–45 GB weights, plus **58 s** to rebuild `overflow_int8.bin` (16 GB); vision export only ~8 s for 1.6 GB.

Measured single `vpre_0` graph export (7.8 GB output):
- Original: **40.6 s**, with 388 resolver calls totaling 14.0 GB returned payloads.
- Root causes found in `tiiny_export/exporters/common/craft/weights.py`:
  - `_read_qbin()` did `path.read_bytes()` of the entire qbin then `.copy()` of both mantissa and scale on every resolver call, even when only one field was requested.
  - `_cache_implementation` hashed the entire resolver source file; any edit (even unrelated comments) invalidated all 174 GB of `.qbin` caches and silently triggered full re-quantization from the checkpoint. `_shared_cache/.../quantized_params/llm` had grown to ~174–191 GB of stale policy caches.
- Selective `.qbin` reads via `np.fromfile(offset=..., count=...)` per field: **~31–33 s** on the same graph, and no re-quantization when resolver code changes after versioning the cache key + legacy-path fallback.
- The dominant remaining cost is `ConstantTransformPackage.run()` in HMCC: ~654 transform calls per `vpre_0` graph, ~37 s summed wall time, mostly GIL-bound/limited parallel speedup (jobs 1/4/8: 43.3 / 32.1 / 31.5 s).
- Added persistent pack transform cache (`common/craft/pack_cache.py`) keyed by package SHA + transform program + attrs + source content identity; cache payload files are content-addressed (`keys/*.idx` → `content/<weight_hash>.bin`) so duplicate transforms across graphs share bytes. On `vpre_0`, second pack hits cache and drops to **6–10 s** with zero resolver calls.
- Seeding the cache from an existing package (`weights.bin` offsets) takes ~58 s once and stores ~47 GB unique transformed payloads for the full llm package (instead of 195 GB if keyed naively per occurrence).
- Next pack-speed win: cache/reuse the 16 GB `overflow_int8.bin` asset (58 s every build) and skip expensive hash validation of trusted cache files mid-pack.

### Final pack measurements (after cache + asset cache)

- `vpre_0` 7.8 GB graph: 40.6 s -> **~6–10 s** on cache hit, zero checkpoint/qbin reads.
- Full bundle llm pack with transform cache: **2m06 s** (was 7m46–8m11), 60 HMMs, 44.18 GB, **0 checkpoint reads** (`prepared 506 quantized weights` in ~7 s).
- `overflow_int8.bin` 16 GB cached and hardlinked: materialize asset **<0.1 s** (was ~58 s).
- Expected complete pack (llm 2m06 + vision_encoder ~9 s + cached asset) **~2m15** vs previous **8m52–9m16** (~4×).
- Remaining time is mostly reading/copying cached physical payloads (93 GB transform occurrences for 47 GB unique content) + output write; no HMCC transform work on cache hits.
- Disk note: `_shared_cache/.../quantized_params/llm` was pruned from 191 GB to active ~? (freed119.5 GB) after fixing cache-key policy; transform cache stores 47 GB unique content + pointer files. Device transfer/package cleanup still to finish.

## Resolution checkpoint (2026-12-21)

- Dense prefix verify split into 5 chunks (`vpre_0`..`vpre_4`, block bounds 0-7, 8-15, 16-23, 24-31, 32).
- Device chunk timings on the built `nemochonk-256k-dflash-vprec` package (S=4): `vpre_0` 23.9, `vpre_1` 29.1, `vpre_2` 24.5, `vpre_3` 27.9, `vpre_4` 3.5 ms -> **108.9 ms total prefix** (was ~150 ms); full verify path **156.4-160.7 ms** (was ~198 ms). Corrected oracle check: `argmax_equal True`, batch/seq `[1073,1032,27527,1063]`; hidden max diffs `[0.70703,1.625,1.39062,2.0625]`, mean abs `[0.07627,0.13477,0.10823,0.13133]` (same as prior baseline).
- DFlash on this package: **7.54 tok/s** vs plain **12.40 tok/s** (same 24 greedy tokens); up from 6.17 tok/s before chunking, still acceptance-limited.
- Final pack run with transform cache + overflow asset cache: full pack **2m08** (`llm` 2m01 + assets 4.0s + vision 2.8s) vs **8m52–9m16** baseline (~4.2x). `prepared 506 quantized weights` cache check ~7s; `0 checkpoint reads` during llm/vision export.
- Cache footprint explanation: active qbin cache is unpacked int8 mantissa + fp16 scales (~84.5 GB llm, ~1.7 GB vision); transform content cache is packed physical bytes (~47 GB) plus small key pointers. Stale policy qbin copies were pruned (119.5 GB freed). This is why build cache is larger than deployed 44 GB packed weights.

## Second vpre pass: block microarchitecture ceiling probes (2026-12-21)

After chunking, vpre dense chunks = **108.9 ms** (vpre_0 23.9, vpre_1 29.1, vpre_2 24.5, vpre_3 27.9, vpre_4 3.5 ms). Next pass isolated per-op alternatives:

- **MoE topk_outside=True** (pass router indices directly to native MoeBlock): 1.817 ms vs baseline 1.769 ms, output maxdiff 0.0 -> no speed win; do not use.
- **ncore=1 vs ncore=2 MoE**: 3.341 ms vs 1.769 ms (~1.89x) -> MoE already uses both cores near linearly.
- **Fusing pre/route/moe/post into a single stage/module**: 3.83 ms vs baseline 3.736 ms, output maxdiff 0.0 -> stage barriers are not the bottleneck; don't fuse for speed.
- **Fused wq/wk/wv QKV linear** in GDP attention (concat weight transform): attention-only block **1.664 ms vs 1.738 ms** (~4.3% faster), output maxdiff 0.0. Only ~0.07 ms × 26 GDP blocks = **~1.9 ms vpre** theoretical; not worth a full recompile/rebuild by itself.
- **W4 non-expert attention probe** (linear weights halved 63 MB -> 34 MB): **1.756 ms vs W8 1.603 ms**, slightly slower -> W8 PipelinedTe path is not weight-bytes-bound enough for W4 to help; don't trade attention quality for it.
- **GDR recurrent scan probe**: 1 scan 0.326 ms, 4 scans 0.401 ms, 12 scans 0.523 ms (probe includes kernel launch overhead); incremental scan cost ~0.02 ms/step, so 12 sequential householder scans are only ~0.5 ms of a 1.5-1.7 ms attention block. Scan fusion would yield little.
- MoE active expert scaling + PipelinedTe packed-W4 fill (~70-75 GB/s effective) and W8 attention/shared weight fill are the dominant walls; remaining time is fixed norm/conv/router/scan overhead.

### DFlash acceptance profile (current chunked package, 32 greedy tokens)

- Batches 21, accepted histogram `{1: 13, 2: 5, 3: 3, 4: 0}`, mean **1.524** tokens/batch. First draft only matched 8/21 (38%).
- Per batch: verify 153.7 ms, propose 30.7 ms, append 3.0 ms; decode **8.10 tok/s** (plain decode ~12.4).
- S=3 bucket would keep the same observed acceptance (no batch accepted 4) and save roughly one row (~10 ms vpre/CPU), not enough alone to beat plain decode. S=2 would reduce cost further but cap acceptance near 1.38 by this trace.
- Main remaining DFlash lever is **draft acceptance / proposal cost**, not further vpre scheduling: W4 draft model/selector match rate (test W8 draft or selector improvements), plus reducing propose's 30.7 ms host/NPU cost.

## Draft-depth sweep and code/needle testing (2026-12-21)

### Prefix chunk 0 (blocks 0-7) latency by verify sequence length

| Verify S | Drafts | Chunk latency | vs S=4 |
|---:|---:|---:|---:|
| 4 | 3 | 23.90 ms | baseline |
| 3 | 2 | **19.37 ms** | **-4.53 ms (~19%)** |
| 2 | 1 | **15.70 ms** | **-8.20 ms (~34%)** |

S=3 full package (`verify_sequence_length=3`, `nemochonk-256k-dflash-draft2`) build is in progress; S=2 only chunk 0 measured so far.

### Code prompt (S=4 package, 128 greedy tokens, `reasoning_effort=low`)

- Prompt: Python `merge_sorted`, 50 prompt tokens. All 128 generated tokens remained in reasoning phase (`text_head ''`), but the acceptance/speed result is useful.
- DFlash accepted mean **2.246** (hist `{1:18, 2:19, 3:8, 4:12}`, 57 batches) vs plain decode.
- DFlash **12.32 tok/s** vs plain **11.89 tok/s** on this prompt; per batch verify 151.6 ms, propose 27.4 ms, append 2.8 ms. So higher-acceptance contexts can already make DFlash competitive.
- **Parity issue found**: plain vs DFlash greedy token sequences first differ at generated token 40 (`96715` vs `74346`), differing in 88/128 tokens total. Target verify hidden drift under batching is now visible as argmax flips on long reasoning; must be fixed before relying on DFlash for quality-critical/code output.

### Needle tests / device memory

- Needle baseline at 994 prompt tokens (fact `4815162342`, `reasoning_effort=low`) plain decode ran at 12.09 tok/s; 32 generated tokens produced text `'4815162'` (truncated before full answer).
- Opening verify sessions for DFlash after a 512-bucket prefill failed with `DeviceMemoryError: MemoryFragmented` (`pool_free` 59 MB, max contiguous 131 KB). Root cause: 47.4 GB weights + 2.35 GB DSA caches leave ~0.8 GB pool; persistent `ppre_512` + tail512 prefill sessions consume the remainder, and fragmented leftovers cannot allocate verify session buffers.
- Mitigation under test: close persistent prefill sessions before `_spec_init` opens verify sessions (`_close_prefill_sessions()`), freeing 512-bucket prefill workspaces. Fresh-process needle rerun started with this change.
- With `_close_prefill_sessions()` before `_spec_init`, needle_1k **DFlash then worked** in the same process: plain 12.09 tok/s vs DFlash **7.81 tok/s**, acceptance 1.455 (hist `{1:16, 2:3, 3:2, 4:1}`), verify 152.9 ms, propose 30.0 ms, append 2.8 ms; output tokens identical to plain (`same_tokens True`). The 32-token cap truncated the answer to `'4815162'` (prefix of `4815162342`); need a larger cap or earlier stop for the full check.
- Needle_1900 then failed opening the 512-token prefill graph a second time (`MemoryFragmented`, free 1.09 GB, max contiguous 188 MB). Closing sessions frees memory but allocator does not coalesce the 308 MB scratch allocation back into a contiguous span across requests. Fresh-process needle_1900 rerun started separately.

### Needle runs completed (S=4 package, fresh processes)

- **Needle 1K** (994 prompt tokens): plain **12.09 tok/s**, DFlash **7.81 tok/s**, acceptance 1.455 (`{1:16, 2:3, 3:2, 4:1}`), verify 152.9 ms, propose 30.0 ms, append 2.8 ms; 32-token cap truncated answer to `'4815162'`; same tokens as plain.
- **Needle 1.9K** (1897 prompt tokens, fresh process): answer `4815162342` retrieved correctly by both. Plain **10.61 tok/s** (decode 2.83 s); DFlash **6.97 tok/s** (decode 4.30 s), acceptance **1.476** (`{1:14, 2:4, 3:3}`), verify **170.8 ms**, propose 29.7 ms, append 3.6 ms.
- Needle 1.9K plain vs DFlash **same answer but 11 output tokens differ**, first at generated token 9. Combined with the code-prompt divergence, batched verify numerical drift is confirmed on long reasoning/context; fixing verify-vs-decode parity is now a correctness prerequisite for DFlash use.
- `_close_prefill_sessions()` before spec init fixed fresh-process plain→DFlash handoff for 512-bucket prefill; a *second* large prefill in the same process still fragments the allocator (`MemoryFragmented`, 1.09 GB free / 188 MB max contiguous). Needs session/large-buffer pooling or allocator defrag before long-running server use.

### DFlash2 README expectations vs measured acceptance

DominicVonk DFlash2 README (`/tmp/nemochonk-dflash2-src/README.md`) reports held-out 4-row greedy acceptance:
overall 1.897, Python 2.133, TypeScript/SQL 2.010, systems 1.902, prose 1.544; per-position walk hits
[49.9%, 36.4%, 24.8%, 18.8%, 13.2%, 8.6%, 6.5%].

Our quantized draft (W4 attention/FFN/W8 head):
- Code prompt S=4: **2.246** (>= Python 2.133); S=3: **2.182**.
- Math/reasoning prompt: S=4 **1.524**, S=3 **1.667** (~prose 1.544).
- Needle prose: S=4 **1.455-1.476** (~prose 1.544).
Draft quantization and selector look correct vs expectations; low prose acceptance is inherent, high code acceptance is expected.

### S=3 (`verify_length=3`, draft2) full-package device validation

- Full build: 92 HMMs, 45.81 GB; pack 4m42 (new S3 blocks/weights cache misses).
- Math prompt: DFlash **9.72 tok/s** vs plain 11.55; verify **128.7 ms** (S4 ~153.7), propose 32.5 ms, append 2.8 ms, acceptance **1.667** (`{1:9,2:2,3:4}`). Plain/DFlash token parity still fails (first diff token19), same target-verify drift.
- Code prompt (192 tokens, reasoning+code): DFlash **14.05 tok/s** vs plain 11.95 (**+17.6%**); verify **130.3 ms** (S4 151.6), propose 21.4 ms, append 3.1 ms, acceptance **2.182** (`{1:25,2:22,3:41}`).
- Code-prompt plain vs DFlash first divergence is **token40: 96715 vs 74346** — identical to S4 DFlash output, confirming draft size is not causing the parity failure; target verify path differs numerically from plain decode.
- S=2 tradeoff from S=4/S=3 histograms: capping code acceptance at2 would drop 41/88 batch accepts of 3 -> mean 1.716, needing >21% verify savings; S=2 chunk0 is 19% faster than S=3. Math S=2 cap1.40 vs S=3 1.667 (16% drop) ~comparable to 19% latency save. S=3 is the best balanced draft depth, especially for code.

### Proper 1K-input + full-output acceptance tests (S=3 package)

- Protocol: ~1K prompt tokens, `max_new_tokens=2048`, greedy, `reasoning_effort=low`, stop on EOS; measure acceptance overall and split by pre-reasoning-end vs answer phase.
- **Code scenario** (981 prompt tokens; plain generated 335 tokens with 223 reasoning tokens; DFlash generated 243 tokens with 131 reasoning tokens, both completed answer):
  - Plain: decode 28.76 s, **11.65 tok/s**
  - DFlash S=3: decode 18.75 s, **12.96 tok/s (+11.2%)**
  - Acceptance overall **2.122** across 115 batches (`{1:37, 2:27, 3:51}`); pre-answer phase **1.845**, answer/code phase **2.568**
  - Per batch: verify 136.4 ms, propose 23.1 ms, append 3.1 ms
  - Matches the published DFlash2 Python expectation 2.133; draft quantization/selector validated. Both produced the `merge_sorted` code block (410 answer chars).
- S=3 needle full-output test is running; S=2 (`draft1`) full package build also running.
- **Needle scenario S=3, 994 prompt tokens, full think+answer to EOS**: both modes emitted byte-identical `[THINK]...[/THINK]4815162342` (33 generated tokens, 27 reasoning).
  - Plain: decode 2.81 s, **11.73 tok/s**
  - DFlash S=3: decode 4.13 s, **7.99 tok/s**, acceptance **1.36** over 25 batches (`{1:19, 2:3, 3:3}`); verify 131.5 ms, propose 29.8 ms, append 2.7 ms
  - Acceptance split: pre-answer **1.474**, post-answer **1.0**
  - Confirms DFlash is a net loss on low-acceptance prose/needle behavior with S=3; S=2 may do better there.
- **Full-protocol matrix (1K token input, max_new_tokens=2048, greedy)**:

  | Scenario | Mode | Decode tok/s | Acceptance | Verify ms | Propose ms | Append ms |
  |---|---|---:|---:|---:|---:|---:|
  | Code (981 in) | Plain | 11.65 | — | — | — | — |
  | Code | DFlash S=3 | **12.96** | **2.122** | 136.4 | 23.1 | 3.1 |
  | Code | DFlash S=2 | 12.55 | 1.694 | 109.1 | 21.8 | 3.0 |
  | Needle (994 in) | Plain | **11.73** | — | — | — | — |
  | Needle | DFlash S=3 | 7.99 | **1.36** | 131.5 | 29.8 | 2.7 |
  | Needle | DFlash S=2 | 8.72 | 1.259 | 108.4 | 27.9 | 2.9 |

- S=2 acceptance split code: pre 1.553, answer/code 1.898. Needle: pre 1.286, post 1.167.
- All S=2/S=3 needle outputs are byte-identical to plain (`...4815162342`); code answer phase produces the same `merge_sorted` output length/tail (deeper exact token parity check still owed because reasoning length differs).
- Draft-depth decision: **S=3 is the fixed-code optimum** (slightly faster than S=2 and higher acceptance), **S=2 is better on prose/needle but both DFlash depths lose to plain there**; do not ship S=2/S=4 full packages. Adaptive runtime gating (plain on low-acceptance prose, DFlash on code) remains the way to get both wins and is intentionally deferred.
- Deployed S=3 in place at `/data/tiiny-ops/nemochonk/nemochonk-256k-dflash`; removed S=2/S=4 packages locally and on device. Device `/data` now 193 GB free.

## Verify-vs-decode parity drift root cause (2026-12-21)

- Initial setup is bit-identical: after fresh prefill, all GDP `conv_*`/`state_*` inputs and all DSA `key_cache`/`value_cache`/`indexer_key_cache` contents (first 64 slots) loaded into plain decode and verify match at `maxdiff 0.0`. Prefill also reproduces exactly across runs.
- Isolated operators and whole-block components tested at `0.0`: SSFPLinear (W8/W4, batch3 vs row), HMFP16 Linear `w_beta`/`w_decay` (separate single-path packages for layer 0/14), RMSNorm, GroupedRMSNorm, L2 normalization (4D/5D), SiLU/Sigmoid/Softplus elementwise, depthwise conv tail, route probabilities, router, NativeMoE with deterministic sharding, MoE post, GDP decode/verify attention, DSA verify/decode attention.
- Root cause isolated inside **GDP attention decode vs verify graph**: standalone GDP verify vs decode differs on ~30% of random seeds. Intermediate capture on failing seeds (1/5/6) shows `convolved`, normed `q`/`k`, `beta`, and `gate` are exact `0.0`, and `state`/`out` diverge after the recurrent scan. First differing intermediate is **`log_decay`** (`0.000488`–`0.015625` difference) produced by `-1 * neg_exp_A * softplus(w_decay(hidden) + dt_bias)`.
- Decode and verify bind the same `w_decay` payload hash, but `dt_bias`/`neg_exp_A`/`w_beta` HMFP-layout transforms differ by graph context (`dt_bias` payload 256 B padded in decode vs 64 B in verify; `w_beta` 589,824 B vs 884,736 B). Isolated standalone log-decay expression (`w_decay + dt_bias -> softplus -> neg_exp_A`) is `0.0`, so the rounding difference appears only when the decay subgraph is composed inside the larger GDP verify block (compiler batch-3 layout/broadcast lowering), not from a code formula mismatch.
- Effect: one-ULP `log_decay` delta changes recurrent state by ~`0.001`, propagates across 33 blocks (`full prefix streams maxdiff ~1.75` with real prefill states; `31.25` synthetic extreme), and flips greedy argmax around token 40 on long code / token 9 on needle. DFlash acceptance is not the cause (S2/S3/S4 diverge identically).
- Fix path to validate: compute the GDP decay/log-decay subgraph in verify **per row** (row slices with decode geometry/layout), or otherwise force the `dt_bias` broadcast and `softplus` lowering to match the single-token decode layout; `w_beta` should also be checked per-row once decay parity is fixed. This is a small-vector op (24–72 outputs), so per-row verify cost is negligible. Then re-run standalone GDP seed sweep (`0.0` all seeds), full-prefix parity (`0.0`), and 1K code/needle plain-vs-DFlash token equality before further DFlash tuning.

### Parity fix landed and validated (2026-12-21)

- Change (`dd8bc2a`): in `NemoChonkGDPAttentionVerify`, `w_beta` and `w_decay`/`log_decay` now run per verify row with single-token decode geometry instead of batched M=3; previously `log_decay` differed by 1 ULP on seed-dependent inputs. `q/k/v/wo_gate/wo` stay batched.
- Isolated GDP verify-vs-decode sweep after fix: **50/50 seeds `0.0`** on output, conv cache, and recurrent state (was failing on some seeds).
- Full package `nemochonk-256k-dflash-fix`: 92 HMMs, 45.81 GB; build 4m47, pack 2m13.
- Device oracle (`verify_oracle_s3.py`): argmax equal; hidden max/mean diffs **all `0.0`** for all 3 rows (previously `[0.707,1.625,1.391]`).
- **Full 1K code protocol (981 prompt, 2048 max new)**: plain and DFlash now produce identical 335 generated / 223 reasoning tokens, decoded length 1345, same `merge_sorted` output. Plain decode 11.69 tok/s; DFlash S=3 **13.73 tok/s (+17.4%)**; acceptance **2.211** (`{1:44,2:32,3:76}`), pre 2.055, post 2.605; verify 135.2 ms, propose 21.9 ms, append 3.0 ms.
- **Full 1K needle protocol (994 prompt)**: byte-identical decoded output `[THINK]...[/THINK]4815162342` (131 chars, 33 tokens, 27 reasoning). Plain 11.86 tok/s; DFlash **8.01 tok/s**; acceptance **1.36** (`{1:19,3:3,2:3}`), pre 1.474, post 1.0; verify 132.3 ms, propose 28.8 ms, append 3.0 ms.
- Per-row small GDP projections cost is in the noise (verify 135.2 code / 132.3 needle vs old 136.4 / 131.5).
- Deployed fixed S=3 package in place at `/data/tiiny-ops/nemochonk/nemochonk-256k-dflash`; removed old package and old local draft2 output/workdir. Disk: device `/data` 192 GB free; local 358 GB free.
- Remaining performance result stands: DFlash is a clear code/reasoning win (+17%), still a loss on prose/needle (acceptance 1.36) — adaptive runtime gating (plain decode when acceptance is low) is the next useful step.

### Adaptive DFlash gating (2026-12-21)

- Added one-way DFlash→plain fallback in runtime `generate`: after 6 DFlash batches, if cumulative acceptance <= 1.70, bind current verify state buffers into the preserved plain fused decode sessions and finish the request greedily in plain decode. Otherwise stay DFlash for the rest of the request (prevents late low-acceptance code patches from causing a bad switch).
- Verify prefix/tail state handoff:
  - `cpre` state inputs (`conv_i`/`state_i`) bound to current `vpre_*` verify state device buffers; tail `b33_pre`/`t01`..`t04` bound to current `vt*` state buffers.
  - DSA/KV caches are already shared through `cpre`/`t02` owner buffers; verify writes slots at `dsa_position`, and plain decode overwrites rejected draft slots as it advances.
  - Fallback sessions remain alive until the next `_reset_caches`, which closes decode sessions before verify sessions so no aliased device buffer is freed under a live input.
- Tuning trace: code first-6 acceptance mean 1.833 (first-8 1.875; cumulative min 1.657 later), needle first-6 1.667 and first-8 1.5. Chose 6-batch/1.70 rule.
- Device full 1K results with adaptive gating (fresh processes):
  - **Code**: plain 11.41–11.52 tok/s, DFlash 13.44–13.76 tok/s (+17–18%), `fallback False`, 335/335 tokens identical (223 reasoning).
  - **Needle**: plain 11.63–11.75 tok/s, fixed DFlash 8.01 tok/s, adaptive DFlash **10.79 tok/s** (`fallback True` after 6 batches, 33/33 tokens identical, answer `4815162342`). Remaining gap to plain is the 6-batch trial cost (~0.25 s on this short 33-token output).
  - Temporary 8-batch threshold gave needle 10.4 tok/s; 6 is better.
- Same-process follow-up request after fallback succeeds (`second_plain_ok`, fallback flag resets); 23 tests pass, ruff clean.
- Default knobs: `NEMOCHONK_DFLASH_FALLBACK=1`, `NEMOCHONK_DFLASH_FALLBACK_BATCHES=6`, `NEMOCHONK_DFLASH_FALLBACK_THRESHOLD=1.70`.

### Adaptive draft depth on the existing S3 bucket (2026-12-21)

- Runtime supports partial verify batches (`len(tokens) <= verify_length`), optional acceptance-based draft depth (`NEMOCHONK_DFLASH_ADAPT_DEPTH=1`, starts 1 draft, bumps to 2 when last-2 accepted mean >=1.5, drops below 1.2), and `NEMOCHONK_DFLASH_MAX_DRAFTS`.
- **Parity bug found and fixed in runtime**: verify graphs derive per-row DSA append counts from `current_len == compiled s` (GDP verify also uses `current_len`). Running `current_len=valid_len` on the S3 graph wrote DSA cache rows incorrectly and diverged from plain at token 37. Keeping `current_len=s` while gating unused rows with `linear_mask` restored exact parity.
- Adaptive depth proof on S3 (1K code, full 335-token output, fresh process): plain 11.45 tok/s; adaptive depth 13.48 tok/s; **335/335 tokens identical**; 154 batches vs 152 static (starts at S2, bumps to S3 after good windows). Static S3 + fallback remains 13.44–13.76 tok/s / 152 batches, so starting at S2 on a fixed S3 graph is a small net loss: the graph still pays full 3-row verify cost and proposal graph is fixed 8 rows.
- Fallback trigger now uses first-draft match rate (<=0.5 after 6 batches) so S2 early batches do not falsely trigger fallback on code; equivalent trigger on the static S3 traces (code 4/6 vs needle 2/6).
- S3 cap-hit evidence for deeper drafts: code histogram `{1:44, 2:32, 3:76}` = 50% of batches hit the 3-token cap; worth testing S4/S6 on repetitive code/doc contexts.
- S4 build was started briefly then stopped per request to prove S3 first; partial output removed, layout reverted to S3.

### Verify-depth bucket ladder proof (2026-12-21)

- Built `nemochonk-256k-dflash-ladder` with `verify_lengths [2,3,4]` (112 HMMs, 45.81 GB, 4m22; S5 verify compilation aborts HMCC with worker `-6`, S2/S3/S4 compile cleanly).
- Runtime supports per-depth verify graphs mapped by logical key, one active bucket, state snapshot/restore across bucket switches, and shared cpre/t02 KV caches. State transfer is exact: 1K `codecopy` DFlash produced **521/521 identical tokens** to plain while switching buckets.
- Switch cost measured ~130-400 ms per bucket switch (close/open HMM sessions + host state snapshot).
- Initial 2-batch up/down scheduler oscillated 100 times on codecopy (mean acceptance near thresholds), costing ~15 s; result 8.31 tok/s vs 12.51 fixed S3. Ladder scheduler therefore remains **opt-in default off**; needs hysteresis/monotonic promotion or much larger windows before enabling.
- Per-depth fixed S3 remains best on codecopy; S4 hits 4-token accepts on 38/240 batches but extra ~21 ms verify row costs more than gain.

### CPU MXFP4 lossless overflow path (2026-12-21)

- Implemented native source-MXFP4 CPU kernel (`overflow_mxfp4.c`) and materializer layout: record = w1 packed + w2 packed + w1 E8M0 scales + w2 E8M0 scales = **3,342,336 B** vs int8 6,310,912 B; full 2560-record asset **8.56 GB** vs 16.16 GB. Runtime `int8_experts.format="mxfp4"` selects `liboverflow_mxfp4.so` via `_load_int8_asset`.
- Kernel exactness vs float32 source-MXFP4 reference (same int8 activation quantization): maxabs **2.4e-7**, meanabs **4.2e-8**. Existing row-quantized int8 CPU asset differs from source reference maxabs **0.0242**, meanabs **0.00216** (~2.1% relative max).
- Standalone CPU benchmark (64 experts, 1 row each): MXFP4 median **5.41 ms** vs int8 **9.82 ms** = **1.82× faster**; compact bandwidth **39.6 GB/s** (int8 41.1 GB/s) — both at CPU memory ceiling, MXFP4 wins from half bytes.
- Multi-row (16 experts × 4 rows): MXFP4 fast path **3.93 ms** vs int8 **3.24 ms** (0.82×); n=2/3 tasks fall back to generic slower path. Model-level 1K code test on mxfp4 package: oracle exact (`argmax_equal`, hidden diffs 0.0), but DFlash 12.76 tok/s vs int8 package 13.44; generated 307 tokens (193 reasoning) vs 335, so CPU weight precision changes target behavior; prefill +1s due slower multi-row path. Not production-ready until mixed-row kernel optimized and quality impact evaluated (source-lossless CPU weights vs NPU SSFP4 tier mismatch too).
- Device/local temp ladder + mxfp4 test packages/probes removed after measurement; production S3 package untouched.

### CPU/NPU prefill overlap (2026-12-21)

- Added async CPU MoE executor for prefill: CPU tail MoE runs on the pinned 8th big core (7 native workers on other big cores), while main thread drives NPU `ppre` prefix for the next prefill chunk. One future prefix is prefetched per tail CPU call; decode/verify CPU calls stay on the original direct pinned-main path.
- Controlled A/B 1K code prefill (same process config, `NEMOCHONK_PREFILL_OVERLAP=0` vs `1`): **5.97 s → 5.51 s** (−0.46 s, −7.7% prefill). Full 1K code output stayed exact: 335 generated / 223 reasoning tokens, 410-char `merge_sorted` answer, plain==DFlash.
- Limitation: prefill has only 2 chunks at 1K (512-bucket), so only one `ppre` (~1.2 s) can overlap a ~0.26 s CPU tail call; max overlap with chunk pipeline is ~25% of CPU MoE (CPU total ~2.1 s of 6 s prefill). Decode/verify still serial because tail CPU MoE depends on NPU router/output and next NPU stage depends on CPU latent; true decode parallel needs same-block CPU/NPU expert sharding (dynamic MoE placement) or split shared-FFN graphs.

### MXFP4 CPU production flip + verify micro-profile (2026-12-21)

- CPU overflow path flipped to lossless source MXFP4 (`overflow_mxfp4.bin`, 8.56 GB vs 16.16 GB int8; format/config and materializer wired into exporter default `NEMOCHONK_CPU_EXPERT_FORMAT=mxfp4`; int8 remains selectable). Runtime MTP fallback handles mxfp4 via multi kernel.
- Fixed-row CPU kernel vectorized for n=2/3/4; n=1 still ~5.41 ms/64 experts vs int8 9.82 ms.
- Model-level 1K code (S3 DFlash): exact internal parity; DFlash **13.27 tok/s** vs plain **11.57** (+14.7%), 307 generated/193 reasoning (source-lossless CPU weights shift target behavior vs old int8 335-token branch). Batch time ~160 ms; no net speed gain over old int8 because verify drops ~6 ms while acceptance mix/output branch differs; keeps quality + memory win (CPU RAM -7.6 GB).
- DFlash 2-row head experiment: sliced head rows1..3 while keeping block_size8/mask/caches exact. Draft acceptance histogram unchanged `{1:44,2:32,3:76}`, target parity exact, but warm propose stayed ~24 ms (tied target `output.weight` 0.805 GB/flagship LM-head fill dominates, not row count). Reverted graph/weights to baseline dblock8.
- Verify per-batch profile after MXFP4 + shared control buffers (S3, 1K prompt, 12 batches):
  - `_verify_execute` avg **131.0 ms**: `vrun` (NPU) **113.74 ms**, CPU MoE total **13.39 ms** (C kernel essentially all of it), `_vset` 2.77 ms (13 calls), `_vout` 2.16 ms (18 calls), `_valias` 0.24 ms, state swaps 0.41 ms.
  - NPU prefix `vpre_0..4` = 92.2 ms (21-24.5 each), tail NPU ~21.5 ms; NPU alone is at the practical memory fill ceiling (~70-75 GB/s), no large slack.
  - Shared `current_len`/`linear_mask`/`past_len` device aliases + removing `_vout` clones cut host overhead; CPU MoE serial remains ~13 ms; host ~4-5 ms.
  - Budget under fixed SSFP8 non-experts + 256K: S3 verify bytes ~6.94 GB; at 70-75 GB/s floor ~93-99 ms + CPU + draft ~19-24 ms -> theoretical ~17-18 tok/s; 20 needs non-expert bytes/draft reduction.
- Device production package updated in place with MXFP4 asset/config + runtime; rollback backup in `/data/tiiny-ops/nemochonk/backup-dflash-opt` (old int8 config/manifest/dblock/weight tail). Tests 23 pass.

### Option A shared-FFN split probe (2026-12-21)

- Built standalone Craft probes chaining the 4 tail shared experts (layers 59/61/64/66, SSFP8 W1/W2):
  - decode shape s=1: **1.43 ms** median (min1.41)
  - verify shape s=3: **1.67 ms** median (min1.43)
  - prefill shape s=512: **7.21 ms** median (min6.92)
- Upper bound of shared-FFN overlap (Option A) is therefore ~1.7 ms/verify batch and ~1.4 ms/decode token; splitting tail pre graphs adds 4 NPU launches/aliases across decode/verify/prefill/sparse, likely offsetting 0.5-1 ms. Net expected <1-1.5 ms/batch. Not worth the graph/runtime split by itself; prefer packing tail ports (Option C) during next rebuild or moving to prefill/vision.

### CPU memory/ISA audit + verify CPU scheduler guard (2026-12-21)

- CPU: 8× Cortex-A720 (max2.6GHz) + 4× Cortex-A520, 32GB RAM; ISA flags include SVE/SVE2, svei8mm, i8mm, bf16, dotprod. Streaming-read benchmark (2GB buffer): 8 big cores **39.8 GB/s**, all 12 cores **39.5 GB/s**, THP madvise degraded to 32.4 GB/s. MXFP4 kernel reaches **39.6 GB/s** compact on 64 experts; int8 kernel 41 GB/s. The ~36–40 GB/s ceiling is the SoC/memory-controller limit, not missing ISA ops or core count. Building with `-march=armv9-a+sve2+i8mm+bf16` gave identical timings (n1 5.46ms, n4 4.17ms) -> verify kernel is memory-bound, no ISA gain. n4/prefill path is compute-bound (~13GB/s compact) and could only benefit from a larger i8mm/SVE kernel rewrite.
- Verify task distribution: 30 assignments collapse to ~21.8 unique experts, with ~3.7 n2 and ~2.2 n3 tasks per call; MX n2/n3 generic paths were slower per row than n1. For MXFP4 small batches (`selected.size<=32`) runtime now dispatches one assignment per task (sorted row/expert for accumulation parity), running the n1 fast path. Verify CPU MoE **3.33 → 2.92 ms/call** (~1.6 ms/verify batch saved); oracle parity exact (`argmax_equal True`, hidden diffs 0.0).
- Full 1K code after fix: plain **11.87 tok/s**, DFlash **13.80 tok/s (+16.3%)**, 307 tokens/193 reasoning, exact token parity, 144 batches acceptance2.13.
- Shared-FFN split probe per layer: tail shared experts ~0.36 ms decode / ~0.42 ms verify per block (1.43/1.67 ms across all4).

### DFlash/MTP removal + full-context KV cache + image residency (2026-12-22)

- Removed DFlash (`dctx512`, `dctx64`, `dblock8`, codebooks/mask assets), MTP (`mtp_pre`, `mtp_post*`, `mtp_prime`), and all verify graphs (`vpre_*`, `vt*`, sparse verify variants) from exporter declarations/config/package. Clean build: **2m56s, 66 HMMs** (34 llm + 32 vision), llm weights **47,027,430,784 B** (was47,440,270,080 B), CPU MXFP4 asset **2048 records = 6,845,104,128 B** (was8.56 GB with MTP).
- Production package patched in place: removed final DFlash/MTP weight ranges and fixed 28,379,520-byte DFlash-only gap in `weights.bin` (byte-exact reconstruction from manifest offsets), overlaid new graphs/ports/manifests/config, truncated `overflow_mxfp4.bin` to2048 records, removed stale HMM/ports (52 llm), deleted old16 GB `overflow_int8.bin`, `selector_codebooks`, `mask_embedding`, `backup-dflash-opt`. Device package now54 GB, `/data` 201 GB free. Smoke plain greedy16 tokens works; verify/dflash/mtp unavailable flags all False.
- **KV swap measurements** (production package, 8 DSA layers =24 cache tensors, full capacity2.684 GB): single-thread DeviceTensor `.numpy()` full cache download **2.96 s =0.91 GB/s**; uploading 10.486 MB token slice (1024 tokens) via `set_input_slice(axis=2)` **3.8 ms =2.74 GB/s**; restore slice verified bit-identical to source (both restored and untouched regions).
- **Full host context cache implemented** in runtime (`NEMOCHONK_CONTEXT_CACHE` default on, `NEMOCHONK_CONTEXT_CACHE_GB` default8 GiB LRU): stores valid KV/indexer slices (`10 KiB/token`), GDP conv/state snapshots, hidden and logits under blake2b digest of token prefix + image-embedding hash. Restores slices into persistent cpre/t02 cache owners then hands GDP states to decode sessions. 981-token code prompt: first run prefill **8.797 s** (includes ~3 s synchronous full-cache snapshot), cache hit prefill **0.041 s**, tokens/answer bit-identical over3 runs (`64/64` tokens equal); cache memory26.2 MB for981 tokens. Snapshot is synchronous/full-cache read and currently adds ~3 s to first cold prefill.
- **Image embedding cache + LLM/vision co-residency**: image hash = RGB bytes+size+vision config; 1.62 s first encode, **2.3 ms** cache hit, bit-identical embeddings, 128 image tokens (0.75 MB) per image; LRU budget `NEMOCHONK_IMAGE_CACHE_MB` default256. LLM weights stay installed while vision package installs (only vision-exclusive weight hashes installed/uninstalled to preserve shared hashes owned by LLM; shared-hash uninstall caused `MissingWeight` before fix). Image request sequence: first image cold includes LLM install; new image with LLM resident **7.49 s** wall (prefill4.91 includes snapshot, no44 GB reload); repeated image+prompt **1.19 s** (prefill0.038); text-only after image **4.72 s** (prefill3.57 includes snapshot). Installed flags return `(llm=True, vision=False)` after each request.
- **Clean prefill profile at1K (context cache off)**: prefill **5.747 s** (~171 tok/s), wall40.66 s with cold LLM install. Breakdown: `ppre_512` NPU **2.313 s** (2 chunks:1328.7 ms/512 +984.6 ms/469), CPU MXFP4 tail MoE **2.854 s** (8 calls, 3924 token rows; 0.66 ms/assignment synthetic kernel, 40960 assignments), tail NPU/host remainder ~0.58 s. 64-token dense chunks are much slower (`ppre` NPU4.78 s, prefill8.86 s) so512 bucket stays. CPU kernel experiments: decode-weight-reuse n4 rewrite **568 ms vs322 ms** (register pressure) and one-weight-row variant **604 ms vs322 ms**, both reverted (maxdiff0 but slower); existing n4 unrolled kernel remains fastest. Prefill ≥300 tok/s not reached; next lever is chunked/fused prefix NPU graph or a true i8mm multi-row CPU kernel, not runtime scheduling.
- Device runtime `model.py` synced with context/image cache; local tests 23 pass; device production verified smoke/cache exactness.

### Async context snapshot + prefill kernel benchmark correction (2026-12-22)

- Context KV snapshot moved off the prefill critical path via a dedicated pinned-little-core snapshot thread; pending snapshots are flushed before cache reset/session close and completed on lookup. 981-token code prompt: cold prefill **8.797 → 5.659 s** (snapshot5.66 includes no full-cache D2H wait), total wall48.67→45.83 s, cache hit prefill **0.041 s**, 64/64 tokens identical across3 runs. Snapshot D2H overlaps decode (decode6.04 vs5.26 s due contention; still net wall win). First cache fill no longer bottlenecks prefill stats, but cold prefill remains ~5.7 s.
- Benchmark harness defect found: loading multiple copies of `liboverflow_mxfp4.so` in one process leaves each library's detached 7-worker pool spinning on the pinned big cores, corrupting later timings. Isolated per-process benchmarks: production kernel **320.9 ms** vs prior `/tmp` reference **321.7 ms** (same) for the 512-task/5120-assignment prefill mix.
- Vectorized float32 tanh variant (exp2 polynomial + vector divide) benchmarked faster in isolation (**274.5 ms vs321.7 ms**, −15%; n4-only101.0 vs122.6 ms) but produced maxdiff **0.0012** / fp16 != old due int8 activation rounding flips (polynomial max err1.8e-7). Reverted; keep exact `tanhf` path for quality parity.

### Vision acceptance + partial-prefix KV cache validation (2026-12-22)

- Vision OCR/caption smoke on device with synthetic rendered text (1024×512) and portrait image (512×1024):
  - OCR prompt generated `481516234` (reasoning71 tokens, total76) in 44.52 s cold (includes45 GB LLM install); identical prompt+image repeat hit image+context caches: wall6.54 s, prefill **0.037 s**, **76/76 tokens and text identical**, image cache2 entries / context2 entries after second image.
  - New portrait image OCR `CODE 77` generated correctly in **5.71 s** wall (prefill1.967 s, decode2.27 s) with LLM resident and no LLM reload; aspect-ratio/grid path works.
- Partial-prefix context continuation validated: 981-token base cached; appending4 tokens reused KV/GDP state and prefilled only4 new tokens (prefill0.6 s vs cold5.25 s), output8 tokens identical to cleared-cache cold run (`ext_tokens_equal True`). Second entry stored full985-token prefix.

### Sparse-path prefill memory fix + 2.2K cache validation (2026-12-22)

- 4K prompt (4089 tokens) initially failed prefill with `DeviceMemoryError MemoryFragmented` opening sparse tail graph (`pool_free~1.0GB`, `max_contiguous~0.2GB`, request410MB) after dense512 sessions had allocated/freed; closing dense512 prefill sessions did not coalesce allocator holes. Sparse prefill path also failed later opening sparse decode graphs while sparse prefill sessions stayed resident.
- Runtime fixes: (a) avoid allocating dense512 prefill sessions when prompt extends past dense limit2048 (use64-token dense prefix graphs instead for long prompts, keeping dense512 for <=2048 prompts); (b) skip cross-bucket prefetch at dense→sparse boundaries; (c) close stale prefill sessions when required graph key set changes; (d) close sparse prefill sessions before decode activation (`dsa_past > dsa_dense_limit`) so sparse decode graph allocation fits.
- Validation at2199 tokens (first sparse bucket `ppre_sparse_4k`, sparse decode `t02_sparse_4k`): first run wall72.32s / prefill34.68s / decode2.84s; second run **cache hit prefill0.043s**, wall2.90s, **tokens identical** (`[34,1073,2731,1376]` both); cache entry38.11MB. Confirms context restore exact for sparse path, but sparse prefill is still slow (~63 tok/s; 64-token sparse chunks), so true 256K performance remains unsolved.
- 1K dense regression rechecked after changes: cold prefill5.887s, cache hit0.040s, 64/64 tokens identical over3 runs.
- Device runtime synced. Sparse long-context still needs larger sparse prefill buckets/chunking, allocator compaction or clean bucket-switch memory layout, and 128K/256K validation.

### Native runtime coalescing slab allocator + session leak fix (2026-12-22)

- Root cause of `MemoryFragmented`: every `HmSession.close()` cleared `_initial_outputs` but not `_initial_inputs`; `configure_state` stored `DeviceTensor` snapshots of all conv/state input buffers there, so hundreds of closed sessions kept ~670 MB of scattered 135 KB/393 KB device buffers alive. Those holes prevented large sparse prefill/decode workspace allocations (205-410 MB) from finding contiguous space even after sessions closed.
- Fixed `HmSession.close()` to clear `_initial_inputs` and `_state_pairs`.
- Added native runtime coalescing DDR slab allocator in `tiiny_runtime` (`Xh2aDevice::allocate/free_raw`, `SuballocState`): reserves DDR pool as one backing allocation at first DDR alloc, serves all DDR `DeviceBuffer`s from best-fit coalescing free blocks (4 KiB aligned), frees backing in device destructor; non-DDR pools still use direct driver IOCTL. This turns driver non-coalescing holes into a single internal free list.
- Cross-built runtime extension for device Debian12 (GCC12 cross sysroot, `-mno-outline-atomics`, linked libatomic); installed in place with backup `_xh2_direct...so.orig`.
- With slab + leak fix and full dense512+sparse512-capable runtime: 2199-token prompt (dense512 prefix + sparse4k tail) prefill **27.617 s**, decode2.80 s; cache hit prefill **0.039 s**, wall2.85 s, tokens identical. (Previously failed `MemoryFragmented` / needed dense64 workaround at34.68 s.) Runtime slab error reporting includes internal free/maxcontig stats.

### Slice-only native snapshot read (2026-12-22)

- Added `DeviceTensor.slice_numpy(axis, offset, length)` to the native runtime binding; it transfers only the requested contiguous slice via `transfer_d2h` spans instead of unpacking the full 2.68 GB cache.
- `_snapshot_prefix_kv` now snapshots `slice_numpy(2, 0, length)` per cache tensor. 981-token prompt: snapshot transfers only ~10 MiB KV slice instead of2.68 GB; cold wall **45.83 → 44.04 s**, cold prefill5.745 s unchanged, decode contention removed (6.04→5.08 s), cache hit prefill0.036 s, 64/64 tokens identical.

### Context slice read, eviction, and sparse512 compile/performance findings (2026-12-22)

- Native `DeviceTensor.slice_numpy(axis, offset, length)` added; `_snapshot_prefix_kv` transfers only the valid prefix slice. 1K test: cold decode contention gone (decode6.04→5.08 s; cold wall45.83→44.04 s). Image/text requests also lose snapshot overhead: image first prefill1.898 s, second image4.29 s wall, repeated image1.17 s (prefill0.033), text after images1.64 s wall (prefill0.483).
- Context cache LRU eviction test (`NEMOCHONK_CONTEXT_CACHE_GB=0.07`, limit71.7 MB, 3 different ~1K prompts): entries stayed at **2 (52.4 MB)**; oldest alpha evicted and subsequent alpha request missed (prefill5.235 s vs hit prefill0.055 s). Repeated tokens match.
- Tried sparse512 graph rebuild (raw 512-query sparse attention, then tiled64 sparse attention wrapper) to cut sparse prefill launches. Raw512 compile tasks ran >14 min without completing even 4 graphs; tiled64 wrapper also >7 min without completing; both builds killed and sparse512 code/config/test changes reverted to keep the 66-graph package stable. Compiler scaling for the 512-query sparse graph makes this build impractical.
- Sparse64 performance profile at2199 tokens (dense512 first2K + sparse4k tail, new runtime, cache off): dense `ppre_512` 3.676 s/4 chunks; sparse `ppre_sparse_4k` **14.265 s/3 chunks =4.76 s per64-token chunk**; sparse tail `pt34_post_35_36_pre_sparse_4k` 1.966 s/3; CPU tail layers1.4-1.8 s each; total prefill27.67 s, cache-hit prefill0.055 s. Sparse attention is compute/TopK-bound (~74 ms/token pure sparse), so 256K pure-sparse prefill would be hours; larger buckets reduce launch overhead but not this core cost. True256K prefill remains blocked on sparse attention kernel/algorithm cost, not allocator/cache.
- Runtime fixes verified with production package: 1K cache hit0.036 s exact; 2199 sparse hit0.055 s exact; vision OCR/repeat `481516234` and portrait `CODE 77` exact with new runtime and slice snapshot.

### Correction: sparse512 compile slowness is compiler bloat, not RAM thrash (2026-12-22)

- Rechecked the aborted sparse512 compile. Host had **28 GiB available RAM** (31 GiB total, only 7.5 GiB swap used from earlier sessions); no OOM/thrashing evidence. The build was CPU/disk-heavy because each new sparse512 block generated a **~2.0 GB `output.cpp`** and **~4.4 GB `output.device.out`** emulator trace (~9 GB per completed block; 4 concurrent blocks ≈36 GB), plus ~150 GB existing compiler block cache. One block took ~20 min end-to-end (HMCC/C++ generation + split compile + device check). This matches the historical **45+ min cold builds**; it was not "forever", and I killed the jobs prematurely.
- Nanbeige large-context guard relevance: its template shrink only applies to unused `_entry_template`/`_identity` cache-ABI graphs; our estimated cache-template footprint here is ~3 GiB, well under 28 GiB available, so the OOM trigger is not active. Its **parallel device-check tiles** trick (`TIINY_TILE_ONLY`, running the 4 emulator tiles in parallel) would cut only the device-check phase; most time is HMCC lowering + 2 GB C++ generation/split compile.
- Aborted-build orphan worker processes from the first killed job were also found still consuming CPU during later builds (killed manually). Incomplete block cache dirs (~37 GB) cleaned; filesystem back to 180 GB free. Sparse512 graphs were reverted for package stability; if retried, use `--max-concurrent 2`, let it complete (~45+ min cold), clean orphan workers, and consider parallel-tile device check.

### OpenAI-compatible server smoke + sparse512 retry (2026-12-22)

- In-process HTTP smoke (`/tmp/openai_smoke_device.py`, `tiiny_example.llm.nemochonk.serve.make_handler`): POST `/v1/chat/completions` returned HTTP200, model `nemochonk`, content `4`, prompt25/completion58 (reasoning55), stats prefill0.826 s unless cold load; wall40.6 s including model load. Server path verified with new runtime.
- Retrying sparse512 with tiled64 sparse-attention wrapper, threshold `left >= 384` (partial tail stays sparse64), `--max-concurrent 2`, cleaned orphan workers; temporary `sitecustomize.py` applies Nanbeige parallel-tile device-check hook (`TIINY_TILE_ONLY`) to cut check_device wall time. Allowing cold build to run (no premature kill); sparse512 graph keys/assets remain local until validation.

### Sparse512 tiled build success (2026-12-22)

- Fixed scalar graph-input ABI for tiled sparse blocks: `current_len` must remain a live port with 64-lane layout; use `current_len + (64 - current_len)` for each 64-row tile (plain `current_len * 0 + 64` was constant-folded to an unused `blocks=1` port and failed graph dataflow linking `64 -> 1`).
- Built `nemochonk-256k-sparse512t4`: **72 HMMs, 45.46 GB in 16m44s** with tiled64 sparse attention, `--max-concurrent 2`, and the Nanbeige parallel-tile device-check hook. New graphs: `ppre_sparse_{4k,16k,64k}_512`, `pt34_post_35_36_pre_sparse_{4k,16k,64k}_512`; scratch 322 MB/221 MB (vs 2 GB C++ explosions for raw512 blocks).
- Weights assets reuse existing data: only **28 new weight entries / 37,921,152 bytes** appended at end of `weights.bin` (`47,027,430,784 -> 47,065,351,936`), no offset shifts; patched device package by appending delta + overlaying 700 MB of config/manifests/HMMs/ports; metadata backup in `/data/tiiny-ops/nemochonk/backup-pre-sparse512/`.
- Device validation running for ~2.5K prompt: sparse512 chunk versus forced sparse64 reference, cache-hit parity, and prefill timing.

- Deployed sparse512t4 package to device in place: appended 37.9 MB weight delta, overlaid 700 MB patch (config/artifacts/HMMs/ports/manifests), metadata backup `/data/tiiny-ops/nemochonk/backup-pre-sparse512/`.
- First 2.5K sparse512 runtime test hit `MemoryFragmented` opening `ppre_sparse_4k_512` (request644 MB, free1.004 GB, max_contiguous537 MB): four retained dense-tail prefill sessions split the slab free tail around the 322 MB (×2 workspace) graph. Fix: on any prefill bucket-plan key switch, close all transient prefill sessions and reopen required ones from host-saved states; this coalesces the scratch region before sparse512 graphs load.

- **Sparse512 tiled validation result (negative; rolled back)**: 2493-token prompt with tiled sparse512 tail (one padded512-token chunk) vs forced sparse64 reference:
  - sparse512 first prefill **54.288 s** (wall91.96 incl cold load), cache hit prefill **0.044 s**, hit tokens exact/deterministic;
  - sparse64 reference prefill **50.289 s**;
  - prefill hidden last token differed substantially (`[1.81,-1.27,0.61]` vs `[1.07,-1.31,1.25]`) and generated 4th token diverged (`14852` vs `1376`); cache-hit repeat matched sparse512 itself.
  - Root cause is repeated KVCache write-back calls on the same cache port inside one tiled block (tiles cannot rely on per-call cache mutation visibility) plus padded tail geometry; even if fixed, pure sparse attention compute dominates (~74 ms/token) and sparse512 with padding is slower than sparse64. A clamped-tail fix would not deliver meaningful speedup.
  - Action: disabled/reverted sparse512 runtime promotion, exporter graph keys, tiled wrapper, and test expectations; restored device package metadata/HMM set and truncated `weights.bin` back to 47,027,430,784 B; new six HMM/ports removed; production 66-graph/34-llm package verified again (1K cache hit0.037 s, 64/64 identical).
  - Cold sparse512 build did complete successfully in 16m44s (72 HMMs, 45.46 GB) with parallel tile device-check; feasible but not worthwhile without a fundamentally faster sparse-attention kernel.

### Sparse TopK/Gather optimization + SMMLA CPU MXFP4 prefill kernel (2026-12-22)

- ASIC probes isolated the dominant sparse-prefill cost:
  - `TopK(k=2048)` on `[1,64,4096]`: stable **574.2 ms** vs `xh2_vp` **6.0 ms** (95×), identical selected set on random inputs. Scale: `s=1` 0.4K -> 1.0 ms; `s=64` L16K 16.6 ms, L64K 58.8 ms, L256K 226.7 ms.
  - `TopK(k=10)` on `[1,64,512]`: stable 1.37 ms vs `xh2_vp` 0.22 ms; router left on stable to preserve routing parity.
  - `Gather(262144x256, 131072 indices)`: **75.8 ms**; sliced input 4096x256: **53.9 ms**. Sparse DSA still uses full gather per head group.
- Changed `NemoChonkSparseDSAAttention` (`craft/model.py`) to `xh2_vp` TopK and sliced K/V caches to `scan_length` before gather. Clean rebuild: **19m55s**, 66 HMMs, 45.43 GB package structure; 16 sparse HMMs + `weights.bin.json` changed; `weights.bin` grew 688,704 B to 47,028,119,488. Device patched in place (tail from offset 45,220,355,584 = 1.808 GB plus 343 MB HMM/manifest overlay; backup `/data/tiiny-ops/nemochonk/backup-pre-fasttopk`).
- Baseline before both changes: 2,199-token prompt prefill **27.778 s**, tokens `[34,1073,2731,1376]`; 3,984-token prompt prefill **196.954 s**, tokens `[34,1073]`.
- After TopK/Gather only: 2,199 prefill **16.335 s** (profile: CPU MXFP4 tail 6.416 s, sparse `ppre_sparse_4k` 4.255 s, dense `ppre_512` 3.815 s), tokens exact `[34,1073,2731,1376]`.
- CPU MXFP4 kernel rewrite (`overflow_mxfp4.c`, installed as `liboverflow_mxfp4.so`): paired I8MM `SMMLA` multi-row prefill path with up to 16 rows per weight pass (NP1..8 dispatch), while single-row decode tasks retain the original packed `SDOT` path.
  - Isolated prefill mix (512 tasks / 5,120 assignments): **321.0 ms -> 187.1 ms (1.72×)**; 10 rows/task: **335.0 -> 182.2 ms (1.84×)**; k=1 unchanged 40.5 -> 40.7 ms; k=4 122.0 -> 97.8 ms; k=10 335 -> 182 ms.
  - Float32 bit-exact vs old kernel on mixed task counts `[1..23]` (94,464 outputs, maxdiff 0.0); no float32/float16 differences.
- Combined final on device: 2,199 prefill **13.99 s** (CPU tail 6.416 -> 3.579 s; 1.99× vs baseline), tokens exact `[34,1073,2731,1376]`; 3,984 prefill **61.07 s** (3.23× vs baseline), tokens exact `[34,1073]`.
- Remaining 2.2K budget: dense `ppre_512` ~3.9 s, sparse `ppre_sparse_4k` ~4.2 s (~1.42 s/64-token chunk; gather ~0.76 s/chunk), CPU tail ~3.6 s, host ~2 s. Full-256K scaling still limited by linear TopK/indexer + gather cost per sparse chunk.
- 981-token code prompt after kernel: prefill **4.612 s** (vs 5.66-5.75 s before; CPU tail reduction), greedy tokens `[34,1073,9420,14852]`.
- Source + ledger committed/pushed: `ed15756` (sparse TopK/Gather), `ed23714` (SMMLA CPU kernel).

### Tuning pass 2: sparse attention tile/mask experiments (rejected) + exact SMMLA nibble-order optimization (2026-12-22)

- Probe: static sparse attention `kv_tile_size=2048` was faster (89.1 -> 67.3 ms/layer, 64x16x1x256 over 2048 KV) and compiling artifacts dropped from 98 s to 55 s. Full graph build (`tuned2`, 15m19s) deployed, but 2,199-token greedy tokens drifted (`[34,101249,222115,1401]` vs `[34,1073,2731,1376]`; probe maxdiff 5.15e-5 / 248,959 of 262,144 fp16 outputs differed) because KV tile accumulation order changed. Reverted; device restored exact prior package.
- Probe: removing sparse-attention mask gather + `valid_factor` K/V multiplies (attention mask all-zero vs no mask bit-identical on a random attention probe). Full graph build (`tuned3`, 19m52s) still drifted tokens at 2,199 (`[34,210500,112004,50991]`) because Gather output feeding attention directly changed compiler layout/lowering relative to the materialized mul outputs. Reverted both graph changes; source restored to `ed15756` exact graphs.
- Probed dense masked alternative to gather+static attention: query `(1,16,64,256)` over full scan K/V `(1,1,4096,256)` with per-row mask takes only **5.88 ms/layer** vs gather+selected attention ~197 ms, but NPU mask generation via ScatterND costs **643 ms** (2D ScatterElements) / **461 ms** (flat ScatterND) per layer; output also differs maxdiff 1.86e-4 from selected attention (accumulation order), so not adopted. Host mask generation would require splitting the fused prefix HMM at each DSA layer.
- Exact CPU kernel micro-optimization: packed MXFP4 low/high nibbles already encode even/odd K lanes; activation packing now builds the same even/odd layout (`pack_blocked` using `vld2q_s8`) and SMMLA decode drops the four per-group `vzip` shuffles, combining decoded row halves directly. Isolated prefill mix **187.3 -> 181.8 ms (3%)**, counts **187.0 -> 181.4 ms**; mixed task counts 1..23 float32 bit-exact vs previous kernel (maxdiff 0.0). Installed as runtime `liboverflow_mxfp4.so` (backup `.orig-hybrid`); 2,199 prefill **13.56 s**, greedy tokens exact `[34,1073,2731,1376]`.
- Final exact package recheck after rollback + kernel: 3,984-token prefill **60.89 s**, greedy tokens exact `[34,1073]`; 2,199 **13.56 s**, exact `[34,1073,2731,1376]`.

### Scan4K sparse prefill: split prefix/tail graphs + host-built selection mask + dense masked attention (2026-12-22)

- Root cause of 4K penalty: sparse scan4K chunks ran `Gather` selected K/V (108 ms/layer) + per-row static attention (89 ms/layer) per DSA layer, costing ~1.41 s per 64-token chunk; dense prefix runs ~1.9 ms/token.
- Implemented split scan4K path:
  - Prefix blocks 0..32 split into 8 chained HMMs (`ppre_mask_0..7`) at DSA boundaries. Each pre stage updates K/V/indexer caches, computes indexer TopK and outputs `query` + `selected` indices (plus tiny cache-anchor outputs keeping KVCache writeback live).
  - Runtime builds exact 64x4096 FP16 mask on host (`0` selected, `-65504` unselected; ~512 KB), runs post stage masked dense attention directly over full scan cache (`q=(1,16,64,256)`, `k/v=(1,1,4096,256)`), then continues MoE/FFN.
  - Tail scan4K DSA block 36 split into `pt34_mask4k_a` (post34 + block35 GDP + DSA36 pre) and `pt34_mask4k_b` (DSA36 masked attention + FFN pre).
  - States/caches remain device-resident; GDP states saved per segment; cache owners unchanged. Package: 76 HMMs, 45.43 GB; weights appended only +65,536 B.
- Performance:
  - 2,199 tokens: cold prefill **10.13-10.56 s (~208-217 tok/s)**, cache-hit prefill **0.048 s (~45,000 tok/s effective)**; greedy tokens `[34,1073]` exact on acceptance prompt. (Before: 13.56 s / 162 tok/s; original 27.78 s / 79 tok/s.)
  - 3,984 tokens: cold prefill **29.46 s (~135 tok/s)**; tokens `[34,1073]` exact. (Before: 60.89 s / 65 tok/s; original 196.95 s / 20 tok/s.)
  - 981 tokens dense path unchanged: prefill **4.48 s (~219 tok/s)**, tokens exact.
  - Sparse chunk cost dropped from ~1.41 s to ~0.3-0.4 s per 64-token chunk (prefix split probe: first chunk 397 ms, warm chunks ~305-339 ms; ~4x).
- **KVCache writeback bug found and fixed:** the initial split anchor `Slice(2,0,1)(keys/values)` let the compiler narrow the `xh2.kv_cache` input descriptor to 1 sequence row, so sparse-chunk K/V rows were never written back to the shared owner caches (sparse cache positions stayed zero). Fixed by anchoring over the full scan window (`Slice(2,0,scan_length)`), preserving KVCache writeback capacity. Corrected build `nemochonk-256k-masksplit-fix` deployed; 3,984 prefill **29.50 s (~135 tok/s)**, tokens `[34,1073]`; 2,199 prefill **10.63 s (~207 tok/s)**, tokens `[34,1073,2731,1376]`.
- **Remaining numerical caveat (still not bitwise parity):** probe masked dense attention differs from the old selected static attention by maxdiff 1.86e-4 due to reduction/tiling order. After the cache fix, dense prefix KV caches are identical to the old path, but all 136 sparse continuation tokens differ slightly in hidden states (same prompt at 2,184 tokens: hidden maxdiff 2.70, mean 0.26; K cache maxdiff ~0.4-9.5 depending layer). On the main 2.2K/4K acceptance prompts greedy tokens are exact; on an alternate 2,499-token prompt token 4 differs (`1376` vs old `14852`). This small attention perturbation still flips 512-expert MoE top-10 routes. Old exact scan4K HMMs remain in package; config/artifact backups (`backup-pre-masksplit`, `backup-pre-tail`, `backup-pre-fasttopk`, `backup-pre-masksplit-fix`); runtime model backups `.orig-masksplit`, `.orig-masksplit-tail`.

### Exact sparse-prefill research findings (2026-12-22)

- Active device restored to exact scan4K path; approximate masked-dense build kept only as opt-in artifact (`nemochonk-256k-masksplit-fix`).
- Hardware `hmir.Gather` supports `gather_macro_mode=#hmir<gather_mode dma>`; tested direct DMA gather probes:
  - `[4096,256]` -> 2048 rows: generic 1.1 ms, DMA 1.3 ms.
  - `[4096,256]` with `[64,2048]` indices -> `[64,2048,256]`: generic 55.9 ms, DMA **72.3 ms** (1.8 GB/s). DMA gather emits per-row table-prepare commands and is slower than the generic SM copy path; not a speedup.
- Raw `static_attention` explicit `head_tile=2` rejected (unsupported for physical shard/tile/backend); `head_tile=4` with packed K/V also rejected. Existing flash-attention path already uses auto 4-head sparse grouping on two cores.
- Toolchain exposes native sparse attention ops:
  - `xh2.sparse_attention_select_kv` / `sparse_attention_topk_gather` fuse TE QK scoring, NL LUT ReLU, weighted head reduce, TopK, and payload gather, but **candidate_topk is hard-capped at 512** in the MLIR op/verifier (and scoring/tie order uses the selector's TE/LUT path, not our exact indexer TopK path).
  - `xh2.SparseAttentionRouting` precomputed routing uses KV **block granularity 512/1024** shared per query tile; random per-token top-2048 keys touch essentially all blocks at scan4K, so it cannot prune exactly.
  - Sol512 sparse-attention ops require block_size/q_block_size 512, 8-bit Q/K/V, D=128, and block top-k semantics; incompatible with exact per-token top-2048 DSA attention.
- Conclusion: stock toolchain has no exact fused top-2048 token-sparse attention primitive. A proper exact fast path needs one of:
  1. Custom fused gather+selected-attention kernel using SM/scratch space (load selected K/V tiles once per query and preserve the exact selected-order KV-tile512 online-softmax arithmetic); requires HMCC/device-kernel work or SDK primitive extension.
  2. Exact split post stage with host-gather + original selected static attention (preserves arithmetic order, expected ~20-30% sparse gain after transfer costs; can be prototyped using existing split graph infrastructure).
- Using NPU scratch only to replace the CPU mask/branch selection does not fix parity: the difference is the attention reduction order, not mask construction.

### Final exact sparse-prefill solution: wide query-head attention + combined K/V gather (2026-12-22)

- Removed the approximate masked-dense/split-graph experiment from the exporter/runtime source (restored 66-graph exact package).
- Exact optimizations in `NemoChonkSparseDSAAttention` for batched prefill (`s > 1`):
  1. **Query heads as attention sequence**: transpose query to `(s, 1, 16, 256)` with `FlashAttention(num_heads=1, num_kv_heads=1)` (mask broadcasts across the 16 query rows). Probe vs original `(s,16,1,256)` layout: **89.19 -> 10.76 ms/layer**, output **bit-identical** (`maxdiff 0.0`). Decode (`s == 1`) intentionally keeps the original layout because the batch-1 kernel rounds differently.
  2. **Combined K/V gather**: concat scan K/V to `(scan, 512)`, one Gather, reshape `(s,1,topk,2,256)`, transpose `(0,1,3,2,4)`, slice K/V, then the **original** `valid_factor` multiply (kept for exactness). Probe: **118.7 -> 50.9 ms/layer** vs separate gather + old attention, bit-exact.
- Device production updated in place (`exactfast5`; backups `backup-pre-exactfast*`).
- Exact validation:
  - Alternate 2,499-token prompt: greedy tokens `[34,1073,2731,14852]` and last hidden tensor **bit-identical** to old path (`maxdiff 0.0`).
  - 2,199-token prompt: prefill **11.48 s (~192 tok/s)**, tokens `[34,1073,2731,1376]` exact. (Original 27.78 s / 79 tok/s.)
  - 3,984-token prompt: prefill **39.14 s (~102 tok/s)**, tokens `[34,1073]` exact. (Original 196.95 s / 20 tok/s; previous exact 60.89 s / 65 tok/s.)
  - 981-token dense path unchanged: **4.48 s (~219 tok/s)**.
- Performance file/ledger commits pending; old approximate split graphs/artifacts were removed from source and package remains exact.

### Exact layer-pipelined prefill: overlap tail CPU experts with NPU prefix/tail stages (2026-12-22)

- Profiled the exact `exactfast5` 3,984-token run: NPU graph time 31.0 s and CPU MXFP4 tail 6.97 s, but only the block-33 CPU call overlapped the next prefix (`prefill` 39.14 s). The remaining tail CPU calls (blocks 34/36/37 per chunk, ~5.2 s) ran serially between NPU tail graphs.
- Added an exact chunk-layer event pipeline in the runtime prefill (`model.py`, env `NEMOCHONK_PREFILL_TAIL_PIPELINE=1`):
  - Per-layer NPU frontiers (`T33`, `T34`, `T36`, `T37`, `head`) execute as soon as their inputs/CPU results are ready, while the single-worker CPU executor runs the block 33/34/36/37 routed-expert tails asynchronously.
  - Independent future prefix chunks (`ppre`/`ppre_sparse`) are used as NPU filler whenever tail stages are waiting on CPU; exact per-chunk token order and all arithmetic are unchanged.
  - Stored intermediate tensors are cloned across asynchronous stage boundaries so persistent session output buffers cannot alias.
  - Per-stage prefill sessions are closed as frontiers cross dense/sparse plan keys to free NPU scratch before opening the next bucket's graphs (prevents `DeviceMemoryExhausted` from retaining dense `_512` tail sessions while sparse prefix sessions allocate).
  - CPU results preserve the exact original per-chunk calls (`valid_len=chunk_len`); no numerics or precision changes.
- Exact results on device:
  - 3,984-token prompt: prefill **39.11 -> 35.37 s** (profile trace 35.0 s, ~113 tok/s), greedy token `[34]` exact; NPU sum 31.03 s, CPU 7.15 s, overlap ~4.0-4.8 s.
  - 2,199-token prompt: prefill **11.48 -> 9.243 s (~238 tok/s)**, tokens `[34,1073,2731,1376]` exact.
  - 981-token code prompt: prefill **4.48 -> 4.006 s (~245 tok/s)**, tokens `[34,1073,9420,14852]` exact.
  - Alternate 2,499-token prompt: tokens `[34,1073,2731,14852]` exact and last hidden tensor bit-identical to old path (`maxdiff 0.0`).
  - Context cache store/hit rechecked on a 435-token prompt: first prefill 2.65 s, cache-hit prefill 0.041 s, generated tokens identical (`[34,1073,9420,14852]`); fixed cache snapshot to store full logits (not argmax) from the last head.
- A further scattered-selection experiment for reference: batching sparse prefill chunks to sequence128 improves one-block MoE per-64-token cost **21.67 -> 14.39 ms (1.51×)** and proves per-batch arithmetic is not exact (routed MoE output differs on one row, maxdiff 0.002197; GDP attention/router/shared exact). Rejected for the exact path: exact weight reuse across chunks would require a custom MoE kernel preserving per-chunk tile arithmetic. Forcing single-row CPU tasks through SMMLA was also slower (44.16 vs 39.07 ms per 64-token sparse call) and rejected.

### Long-context validation + cache/vision/serving hardening (2026-12-22)

- 40K many-needle test (39,984-token prompt, 10 digit codes at 10 depths; exact runtime):
  - prefill **766.89 s (52.1 tok/s)**, total wall 858.1 s, decode **4.68 tok/s** at ~40K context (generated 256 tokens; hit max_new_tokens=256).
  - No needle code appeared in the 256-token output; generation ended exactly at the token limit in a repetitive numbered sequence, so the test was truncated before a final answer rather than proving retrieval failure. Peak process RSS ~9.2 GB; no OOM during 4k→16k→64k scan-bucket transitions.
  - Cost per sparse chunk rises materially once the 64K scan bucket is used; 40K prefill is dominated by 64K-scan chunks (~1.6 s/chunk late vs ~0.75 s at 4K).
- Cache hardening (`5f51fe7`):
  - Failed KV snapshots now drop the cache entry during both lookup and wait; cache lookup marks the accessed entry MRU before attaching so it cannot evict itself.
  - Unit tests `tests/test_nemochonk_cache.py`: 5 tests covering snapshot failure cleanup, pending reservation/eviction, LRU ordering, oversized snapshots, and partial-prefix/salt lookup (suite 31 passed, 5 skipped).
  - Device cache checks: 406-token cold prefill 2.663 s; exact cache hit prefill **0.055 s**, tokens/text identical; 410-token prompt extending the cached 406-token prefix via cached-prefix restore had prefill0.514 s and matched cold full prefill tokens/text (`b_prefix_eq True`); two cache entries accounted at ~21.6 MB each; pending snapshots attached cleanly.
- Vision/cache/serving combined device run:
  - OCR portrait `CODE 77` and wide `ALPHA 42` passed; OCR long-number image returned `481516234` (one trailing digit dropped, consistent with prior vision behavior) and alt-question with max160 hit the token limit with empty final content.
  - Image cache hit: same image+prompt repeat prefill **0.041 s**, token/text identical; 3 image embeddings cached at 786,432 B each.
  - Forced 3.5 MB image-cache limit evicted cleanly (4 entries, 3,145,728 B ≤ limit); LLM weights stayed resident (`llm=True`) and vision weights uninstalled after encoding (`vision=False`).
  - OpenAI-compatible in-process HTTP smoke: `/v1/models` 200 (`nemochonk`); `/v1/chat/completions` 200, content `4`, prompt25/completion58 (reasoning55), prefill0.859 s, decode12.0 tok/s.
- Package audit: all 66 configured HMMs/ports, manifests, and record samples match; 20 orphan mask-split files (~67 MB) remain for cleanup.

### 64K context validation: cache hit exact; retrieval prompt inconclusive (2026-12-22)

- 64,000-token prompt (10 scattered codes, targeted vault-7 question), exact runtime:
  - prefill **1,309.82 s (48.86 tok/s)**, total wall 1,401.89 s including cold weight load/decode; decode **4.66 tok/s** at 64K.
  - repeat with context cache hit: prefill **0.182 s**, decode 54.9 s, generated tokens **bit-identical** (`hit_tokens_equal True`, `hit_text_equal True`).
  - Peak RSS 25.7 GB, matching the transient weight-install peak observed earlier (process drops to ~7–9 GB steady state), not a context-dependent leak.
  - Retrieval check was inconclusive: 256 generated tokens were all reasoning tokens and ended in a repeated `3068` loop with empty final text; the prompt/format did not reach a final answer within the limit. Prior working needle format used the `"Important note: ... Question: ... Reply with only..."` phrasing with a short 32-token budget, so a retrieval rerun should use that format (or reasoning disabled) rather than the archive-record/list format.
  - Validated full 64K prefill/cache mechanics and the `_64k` scan bucket end-to-end; **not** validated retrieval at 64K yet.

### P0 sparse decode bug fixed: tagged sparse keys missed past_len (2026-12-23)

- Symptoms: 1K dense needle retrieval passed, but 4K/8K sparse retrieval failed even for a single early needle; forced-dense 4K passed and OpenRouter/Mistral-5 reference passed the same prompts, isolating the bug to the local sparse path.
- GLM-5.3-flash reviewer found the root cause: `_run`/`_tail_run` skipped `past_len` for keys outside `("cpre", "cpre_sparse")`, but runtime decode switches to tagged keys (`cpre_sparse_4k`, `t02_sparse_4k`, ...). The shared `past_len` device buffer therefore stayed at 0 during sparse decode, appending K/V at slot 0 and masking attention to position 0 on every step.
- Fix (`506d962`): in `_run_chunk`, when switching to a tagged sparse decode graph, publish the current `past_len` through the untagged `cpre` owner's physical input port (which aliases the shared device buffer before the sparse graph runs). Added `tests/test_nemochonk_dsa_past_len.py`.
- Verified with 16K generation budget:
  - 4K single vault-7: **1357924680** ✅ (prefill35.81s, gen34)
  - 4K single vault-1: **4815162342** ✅
  - 4K all10 ask vault-1: **4815162342** ✅
  - 4K all10 ask vault-10: **2718281828** ✅
  - 8K all10 ask vault-7: **1357924680** ✅ (prefill103.23s)
- 64K retrieval recheck launched with the fixed runtime.

### Delivery hardening: DSA state position + dead exporter cleanup (2026-12-23)

- Reviewer P2 fixed in `_run_stateful`: manual DSA cache slice writes now use `self.dsa_position` instead of `self.position` (matches DSA cache geometry); inert for current fused graphs but covered by `test_stateful_dsa_cache_write_uses_dsa_position`.
- Removed dead DFlash exporter/config files and obsolete `tests/test_nemochonk_dflash.py` (`e6b98f1`); production package already excluded DFlash/MTP graphs. Relevant unit suite: 40 passed, 5 skipped.
- Device runtime updated in place with the runtime DSA fixes.

### 64K retrieval passes after sparse decode fix (2026-12-23)

- Fixed runtime, 16K generation budget, 10 scattered needles at 64K:
  - Prompt 63,990 tokens; prefill **1,301.07 s**; generated **31 tokens** (25 reasoning); decode 7.41 s (4.19 tok/s).
  - Final output `1357924680` — **correct**.
- Re-ran >64K fallback + sparse cache-hit test (65,600 tokens) in `bg297`.

### >64K fallback memory fix and 65K validation (2026-12-23)

- Immediately over the 64K boundary, prefill failed opening the untagged full-context sparse graph: requested 679 MB contiguous, free 735 MB total but only 347 MB contiguous.
- Session-open diagnostic (`bg299`) confirmed all untagged graph sessions fit if transient prefill sessions are closed first.
- Fix (`f6be88f` + follow-up): the pipeline now waits for all tail/head stages of the old scan bucket to finish, then closes all transient prefill sessions at every scan-bucket boundary before opening the next bucket's graph set (saved recurrent states are restored from host state).
- 65,586-token retrieval + cache test with exact runtime:
  - Cold prefill **1,344.07 s** (~22.4 min), generated 32 tokens (26 reasoning), output `1357924680` ✅; ~2.0 tok/s decode in the untagged full-scan path.
  - Repeat cache hit: prefill **0.176 s**, wall 16.5 s, generated tokens/text **bit-identical** ✅.
  - Peak RSS 27.4 GB (weight-install transient), steady ~9 GB.
- Long-context behavior is now verified through ~65.6K tokens; full 262,144-token serving is not validated.

### Final acceptance after sparse fixes (2026-12-23)

- 981-token code prompt (16K budget, low reasoning): prefill **1.008 s**, generated 328 tokens (216 reasoning), produced valid `def merge_sorted` code block.
- 1K needle: prefill 2.391 s, generated 33 (27 reasoning), answer `4815162342` ✅; cache-hit repeat prefill **0.040 s**, tokens/text identical ✅.
- OpenAI HTTP in-process smoke: `/v1/models` 200 (`nemochonk`); `/v1/chat/completions` 200, content `4`, prompt25/completion58 (reasoning55), prefill0.575 s, decode12.3 tok/s.
- Device package/audit clean (66 HMMs, manifests/record samples intact); runtime updated in place with all DSA fixes. Full 262,144-token serving remains unvalidated (verified through 65,586 tokens).
