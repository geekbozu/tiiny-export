# Nanbeige DFlash2: sampling controls, real-world server, performance

Status: in progress (design notes / experiment log).

## Goals

1. Expose normal sampling controls: temperature, top_p, top_k, repetition_penalty, seed, max_new_tokens.
2. Provide a small real-world starting point (OpenAI-compatible `/v1/chat/completions` example server).
3. Optimize aggressively: decode > 100 tok/s, prefill ~1000 tok/s on the Tiiny Pocket.
4. Keep reusable pieces reusable: host sampling lives in `tiiny_example.common.sampling` (not
   nanbeige-specific); graph parts that other models can reuse stay in exporter common/nanbeige
   craft modules with no model-index baking.

## Sampling design

- Reusable `SamplingParams` + `filtered_probs` + `penalize_logits` + `sample_probs` in
  `tiiny_example/common/sampling.py` (numpy only, usable by any speculative/AR model loop).
- Greedy (`temperature=0`) keeps the exact existing argmax draft/verify path (oracle-verified).
- Sampling uses the draft selector path as proposal `q` (softmax over the K selector edge scores
  at request temperature) and standard rejection-sampling verification against the transformed
  target distribution `p` (repetition penalty -> temperature -> top_k -> top_p). On rejection,
  sample from normalized `max(p - q, 0)` over the full vocab; if all drafts accept, sample the
  bonus token from `p`. This is unbiased for the target distribution.
- Device still computes full logits; sampling transforms are host-side for now.

## Baseline profile (device, photosynthesis prompt, P=41)

| stage | ms/step (before) | after selector torch topk |
|---|---:|---:|
| selector (topk + codebook walk + logits copy) | 54.1 | 9.9 |
| draft block run_named (raw 11.6 + copy 8.1) | 20.3 | 20.7 |
| target verify run_named (raw 58.7 + copy 11.8) | 68.3 | 72.8 |
| ctx8 update | 10.7 | 12.3 |
| prefill s256 (41 tok padded) | 165 ms | 180 ms -> 220-224 tok/s reported |
| decode 128 tok, mean_accept 2.26 | 21.3 tok/s | 28.9 tok/s |

Target decode s1 raw ~60 ms; verify s8 raw ~58.7 ms (weights are the floor). Prefill s256 is
~165 ms; 256/0.165 = ~1.5k tok/s raw throughput, reported tok/s is hurt by 256 padding.

## Optimization backlog (ranked)

1. Graph-side outputs to avoid full-vocab copies + host work: block top_k ids/vals (instead of
   logits [8,166k]), verify argmax/logits strategy (greedy vs sampling), ~20 ms/step.
2. Larger draft blocks / higher acceptance to amortize target verify weight floor (test block 16
   in reference; requires verify bucket 16 compile).
3. Prefill buckets (64/128) to cut padding on short prompts (if graph fixed cost allows).
4. Pipeline/async overlap (ctx update, host prep) and reduce host copies.

## Core profile and hardware floor (measured 2026-12-15)

Target graphs raw device times (hidden zeros, real cache shapes):
- s1 decode 51.1 ms (v0) / 54.6 ms (v1024)
- s8 verify 56.2 ms (v0) / 60.3 ms (v1024)
- s256 prefill 140.2 ms

Weight manifest for the s8 target graph references **2.004 GB** of unique weights
(22 physical layers x ~79 MB transformed SSFP4 operands + 255 MB lm_head W4); the two
loops read the same 22 physical layer weight sets twice -> ~3.7 GB of DDR traffic per
forward, so 56 ms is ~66 GB/s = hardware DDR bandwidth wall. Op-census block MLIR:
target layer s8 block = 130 ops (42 constant-folded weight_transform ops, 7 bfp_cast,
7 pipelined_te, 2 rms_norm, 2 rope, 2 kv_cache, 1 attention, ...); the layer s256 block
is similar with 256-row activations. This confirms decode latency cannot drop below
~50 ms/verify with W4 on this card; the lever is tokens accepted per verify plus
trimming host copies/output transfers. Prefill raw 256 = 140 ms (~1.8k tok/s raw;
compute-bound ~23 TOPS after the 51 ms bandwidth floor).

Core changes in progress:
- Target buckets 128 and 64 (same taps) + ctx128/ctx64 draft context graphs, so short
  prompts stop paying 256-padding; runtime picks the largest fitting bucket per chunk.
  Expected bucket curve: s64 ~70-75 ms, s128 ~95-100 ms, s256 ~140 ms raw.
- Next: greedy verify graph outputting native argmax int32 [8] instead of full vocab
  logits (drops ~12 ms output copy + host argmax on greedy path); sampling keeps the
  full-logits verify graph.
- DFlash-on-top after core: draft block top_k outputs, selector polish, accept/ctx overlap.

## Real-world usage

`tiiny_example.llm.nanbeige_dflash.serve` is a minimal stdlib OpenAI-compatible
`POST /v1/chat/completions` + `GET /v1/models` / `GET /health` example on the device; it
forwards temperature/top_p/top_k/repetition_penalty/seed/max_tokens to `DFlashModel`.
CLI and Python usage are documented in `docs/models/llm/nanbeige.md`.

## Experiments (device, real prompt)

- Core verify bucket trim: added `s8_greedy` target graph outputting native argmax int32 [1,8,1] + 5 taps
  (keeps full-logits `s8` for sampling). Verify named time 66.7 -> 59.4 ms; graph math identical.
- Prefill buckets: compiled target s128/s64 with taps and dflash ctx128/64. Named target times:
  s64 74.9 ms, s128 99.0 ms, s256 161.4 ms (raw 69.0 / 89.2 / 144.3 ms). Short prompt prefill
  (41-53 tokens) reported 485-622 tok/s vs 220 before; 100-token prompts hit the s128 bucket.
- Draft block graph TopK experiment: emitting `topk_values`/`topk_ids` (k=16) instead of
  [8,166k] logits made block named time **46.4 ms** (was ~20 ms): device TopK over 166k vocab
  costs ~35 ms, much worse than host torch.topk (~4.5 ms) + 2.6 MB copy (~8 ms). Reverted to
  logits output; runtime supports both ABI shapes.
- Removed double host copy in target/block/ctx outputs (`_run_named_numpy`), fp16 successor
  codebook table with on-the-fly selected-row cast (selector 9.9 -> 6.2 ms), and slice-based
  tap feature fill. Decode on photosynthesis (mean accept 2.26) 28.9 -> 30.7 tok/s pre-revert;
  after verify trimming + block revert expected ~35-38 tok/s.

## Earlier measured numbers (pre-256K package `nanbeige43-3b-q4km-dflash`; final package is `nanbeige43-3b-256k`, see docs/models/llm/nanbeige.md)

Device, real prompts, greedy unless noted:
- `The capital of France is` (40 prompt tok): prefill 465 tok/s (s64 bucket), decode 87.0 tok/s,
  mean_accept 7.00; output matches the Q4_K_M oracle fixture for 16 generated tokens
  (`The capital of France is **Paris**. ...`).
- `Explain briefly how photosynthesis works.` (41 tok): prefill 483 tok/s, decode 36.2 tok/s,
  mean_accept 2.26; non-speculative s1 decode measured 18.0 tok/s on the same prompt (2.0x).
- Long prompts: 107 tok prefill 885 tok/s (s128), 203 tok prefill 1054 tok/s (s256).
- Haiku prompt (44 tok): prefill 522 tok/s, decode 29.4 tok/s (mean_accept 1.67). Note the
  target logits top-2 gap after `Here` is 0.7 (oracle 46.43 vs 45.73); SSFP4 requantization flips
  that near-tie, so greedy text differs from the Q4_K_M oracle from token 2 on this fixture
  (`Here is` vs `Here's`). Prefill top-1 matches oracle and prompt tokens are identical.
- Sampling (`temperature=0.8, top_p=0.9, seed=1`) works and is seed-reproducible; server smoke
  tested over `/v1/chat/completions`.

Per-step decode budget (photosynthesis): verify_greedy named 58.0 ms (raw ~58; <=1 ms copy),
draft block named 16.9 ms (2.6 MB logits copy ~5 ms), selector ~6 ms, ctx8 raw 3.2 ms + host prep.
Verify weight traffic is the wall: ~3.4 GB unique weight reads at ~60-70 GB/s; target s1 raw 52.5 ms.
Theoretical decode ceiling with 8 tokens/verify (7 accepted + bonus) is ~135-150 tok/s if all drafts
accept; at mean accept 2.26 (3.26 tok/step) the ceiling is ~55 tok/s and we measure 36 tok/s.
Getting technical prompts above 100 tok/s needs either higher draft acceptance or more than 7 draft
tokens per verify (currently block_size=8 and the DFlash block was trained for 7 slots).

## Pass 2: context 256K, agentic 1K floor, core decode probes

- Context window raised to 262144 (config max_position_embeddings is 524288, no RoPE scaling).
  Target HMFP8 KV cache cost at 256K: ~44 layers x (256 MB K + 256 MB V) = ~22.5 GB; draft
  caches ~2.6 GB; card has ~49 GiB DDR.
- Prefill bucket curve target raw: s64 69 ms, s128 89 ms, s256 144 ms; 107-token prompt prefill
  885 tok/s, 203-token 1054 tok/s. The 256K package keeps buckets 256/64 so long prompts are
  chunked at 256 tokens (agentic 1K prompt = 4 s256 chunks); a 1024 bucket was measured as too
  costly to compile and is not needed for context capacity or >1k tok/s prefill.
- Compile option probes (s8_greedy, same weights): `flash_attention=0` named 59.0 vs canonical
  baseline 59.9 ms (~1.5% gain, raw 58.0 vs 59.0). `loop_layout='auto'` compile cached; not a
  large expected win. TVM/op fusion probe: fusing q/k/v into one Linear (concat checkpoint binding)
  and gate/up into one Linear: 7 PipelinedTe + 7 bfp_cast -> 4 + 4 (+5 static slices) per layer,
  same weight bytes and identical per-output SSFP quantization.
- DFlash quality pass: candidate top-k 16/32/64 (mean accept 2.04 same on photosynthesis, +0.04
  haiku), selector transition scale alpha 0.5/1.5/2 (no gain), beam-4 path search (worse 1.79 vs 2.04
  on photosynthesis), fp32/W8/W4 draft weights on prompt_chat (identical proposals). Root cause of
  low haiku acceptance on device: target SSFP4 flips a 0.7-logit near tie (token after `Here` is
  ` is` vs oracle `'`), so the BF16/Q4-trained draft disagrees with the requantized target at
  near-ties; draft itself matches the reference exactly.
- Selector host cost measured 1.08 ms with torch threads=8 + topk(sorted=False), loop 0.07 ms
  (earlier 6-9 ms readings were contention). Step budget at 1K context: verify ~60 ms (wall),
  draft block ~17 ms (logits copy ~5 ms), selector ~1 ms, ctx8 ~3-5 ms, host ~1 ms.

## Pass 3: 256K context compile workaround + 1K agentic floor

- Target config `max_position_embeddings=524288`, so context 262144 needs no RoPE scaling.
- HMCC compile OOM at 262144: the dataflow entry-template block has one input per layer
  cache (44 logical layers x K/V = 88 FP16 tensors of 536 MB = 47 GB) and the compiler's
  `--interpret` pass allocates them all. Workaround (`research/patch_large_ctx.py`): compile
  only the entry template with cache shape 64 (body is identity; never executed) and patch
  the emitted model.json cache inputs back to [1,8,262144,128] / strides / mem_size
  536870912. Stage blocks (one cache pair) compile within host RAM. Used via sitecustomize
  in worker processes. Device cache footprint at 256K: 44x2x256 MiB = 22 GiB target HMFP8
  + 5 layers x 2 caches x 256 MiB (ctx) = 2.5 GiB draft = ~24.5 GiB on the 49 GiB card.
- Final 256K buckets are target prefill 256/64 + verify s8/s8_greedy + decode s1, draft
  ctx256/64/8 + block8. Prompt chunking picks the bucket minimizing padded token work.
  Device-check emulation for large cache blocks writes `.asm.hu` only after running the whole
  kernel: `TIINY_SKIP_DEVICE_CHECK=1` skips golden checks and runs the four tiles in parallel via
  `TIINY_TILE_ONLY`; do not mutate golden inputs (they drive kernel paths and corrupt output).
- Current 276-token robot prompt on 8192 package: prefill 1026 tok/s, decode 38.1 tok/s
  (mean accept 2.67). Sampling temp 0.7: accept 1.7 (photosynthesis) / 3.15 (haiku),
  decode 17-22 tok/s because host sampling over V=166k and lower acceptance.
- Device memory (256K DFlash package): lazy allocation 2.43 GiB after session load, 26.93 GiB
  after first generate; card DDR pool 47.88 GiB -> 20.94 GiB free. Earlier OOM at 256MB was
  another model holding NPU memory.
- 256K package verified on device (context 262144, buckets 256/64): Paris greedy matches oracle
  (decode 91.6 tok/s, accept 7.0); 276-token prompt prefill 1074 tok/s, decode 37.9 tok/s
  (accept 2.67); 996-token prompt prefill 1347 tok/s (0.739 s, 4 s256 chunks), decode 25.6 tok/s
  on a repetitive fixture. 7716-token prompt prefill 847 tok/s (9.11 s, 31 s256 chunks) with a
  coherent response; temperature 0.7 sampling on Paris decodes 41.6 tok/s (accept 4.67); the
  OpenAI-compatible server returns chat completions on the 256K package. Compile: 12m28s with
  5-way concurrency; golden-mutating device check
  corrupts compiled kernels, tile-parallel without golden changes preserves `.asm.hu` (matches
  8192-context signatures for the same sequence bucket). Vendor GetGroupInfo errors/warnings
  during session load are benign.
- Baseline cycles from model.json (per layer block s8): cycles 1,135,734,
  estimated_best_load_bytes 107.8MB, final_load_bytes 192.3MB, estimated load cycles
  1,134,916. Actual per-layer time ~1.27ms -> device effective clock ~1.0GHz, so compiler
  baseline cycles predict runtime well. Head block cycles 2.95M (~2.95ms), load 283MB.
  Note final_load_bytes is ~1.8x estimated best; investigating whether core weight shards are
  loaded twice (candidate compile options llm_opt/subgraph/opt_level/ncore1).

## DFlash quality pass (more)

- Hybrid proposal paths (row-argmax vs selector per slot): no consistent gain (row0/rowall lower on
  photosynthesis 1.76 vs 2.04; rowlast 3.0 vs 2.46 haiku but equal on others). Selector stays.
- Draft quant sensitivity: fp32 / W8 / W4 draft weights produce identical proposals on prompt_chat.
- 276-token robot prompt on 8192 package: prefill 1026 tok/s, decode 38.1 tok/s, mean accept 2.67.
- Sampling temp 0.7 lowers acceptance (photosynthesis 1.7, haiku 3.15) and decode (17-22 tok/s)
  because host sampling transforms V=166k per row; greedy remains the fast path.
- Core probe: `llm_opt=False` halves `final_load_bytes` (192 -> 96 MB/layer) but device timing is
  unchanged/slightly worse (raw 59.6 vs 58.8 ms at valid0; 64.1 vs 62.4 ms at valid1024), so the
  load-byte metric is not the runtime bottleneck it appears to be; keep default `llm_opt=True`.
  `flash_attention=0` saves ~1.5% only; fused qkv/gate-up slower (61.1 vs 59.1 ms).


## Pass 4: host vs NPU profile and long-context cache traffic (256K package)

Photosynthesis prompt, 64 new tokens (20 verify steps, mean accept 2.25), 256K package:
- verify_greedy: 62.0 ms wall/call (set_input 2.64, sync/NPU 58.0, output 1.12).
  `valid`/`current` each fan out to 13 physical stage inputs through `set_input` (~1.4 ms/step);
  aliasing all 13 device buffers to the first cuts scalar set to 0.16/0.06 ms.
- draft block: 19.8 ms wall (set 0.23, sync 11.2, output copy 8.27 for 2.66 MB logits at
  ~320 MB/s host DMA path). `block_candidates`: ~2.9-8.4 ms (topk [7,166144] fp16 varies with
  torch scheduling; fp16->fp32 + 4 threads measured ~1.6 ms including cast).
- selector 0.6 ms, ctx8 3.84 ms (set 0.69, sync 2.79, output 0.26), other host ~0.6 ms.
- Step total ~95 ms = NPU waits ~72 ms + host/data movement ~23 ms (~24%). Alias + fp32 topk
  preserved exact greedy text; decode 35.2 -> 35.8 tok/s (~2%, small vs floor). Host copy/topk
  optimizations cap out near ~15-20% step reduction; block logits output dominates host cost.
- Isolated logits: topk fp16 8 threads 2.3-5.1 ms (unstable), fp32 4 threads 0.8-1.6 ms.

Long context scales with cache traffic (real NPU sync time):
- target s1 / s8_greedy ms: valid 0 52.1/58.2; 1K 55.9/62.3; 8K 66.6/80.2; 16K 77.9/100.3;
  64K 147.1/220.0; s8 at 200K 549 ms.
- Attention reads ~90 KB per past token per verify across 44 logical layers (8 kv heads x 128
  dims x K/V, int8). 8K adds ~720 MB and ~1.3 ms/1K tokens of cache streaming (~70 GB/s), plus
  per-query attention compute. Weight stream is ~3.7 GB/verify (3.5 ms/1K equivalent at 70 GB/s).
- Effective sustained card bandwidth is ~66-70 GB/s (weights and cache both hit it); the card's
  49 GiB is capacity, not spare bandwidth. Minimum cache element width is 8-bit
  (`attention_qkvp` accepts 8/16; HMFP8 cache). Long-context decode therefore needs higher
  accepted tokens per verify (amortize cache reads) or prompt-prefix cache reuse; host-side work
  is secondary.


## Pass 5: PCI/readback cuts and direct feature bridge (implemented)

- Target tap outputs are concatenated on-device into one `features` tensor ([1,S,15360]);
  `DFlashModel` binds that device output directly to the matching `ctx` graph input
  (`set_dev_input(ctx_features, target.get_dev_output(features))`). Taps/features no longer
  round-trip through host memory for prefill, verify, or decode.
- Draft block head slices to the 7 predicted rows before lm_head/selector; block outputs
  `[1,7,166144]` + `[1,7,256]`. Runtime accepts both 7-row and legacy 8-row ABIs.
- Runtime fetches only used outputs: verify_greedy copies argmax only, prefill copies logits only
  on the final chunk, ctx fetches no outputs. Old packages without `features` still use host taps.
- After profile (photo 64 tok, 256K package): verify wall 59.0 ms (set 0.61, sync 58.0, get 0.21),
  block 16.9 ms (sync 10.8, get 5.84), ctx8 3.1 ms (set 0.24, sync 2.70), prefill s64 69.9 ms;
  candidate top-k still 2-8 ms in-run. Step ~89 ms -> ~35.6 tok/s; Paris 91.7 tok/s; prefill
  s64 0.074 s. Outputs/acceptance match pre-change (photo accept 2.25; Paris accept 7.0; sampling
  deterministic). Multi-turn 1155 tokens: reuse 1024, prefill 0.89 -> 0.25 s, exact match fresh.
- Copy path limits: `Tensor.get_output()`/`.numpy()`/`to_host()` all copy at ~0.4-0.6 GB/s on
  device (2.33 MB block logits ~5.8 ms); no faster host API found, so byte reduction/device
  binding is the actionable path. Block logits remain the largest host transfer.


## Pass 6: core-decode compiler/layout probes

Compiled/benchmarked `s8_greedy` ctx8192 probes on device (raw = run+sync, valid 0 / 1K / 4K):
- baseline 55.5 / 59.4 / 67.0 ms (cycles 1.135M, best-load 107.8 MB, final-load 192.3 MB per layer).
- `loop_layout="auto"` 55.6 / 59.4 / 67.4 ms; `subgraph_repeat_hint=22` 55.2 / 59.5 / 67.4 ms
  (noise/no gain). Explicit `128C`/`4W32C` fail in compiler ("execution plan has no capture").
- `flash_attention=1` 54.7 / 59.0 / 67.5 ms (~1-2% short context, neutral 4K).
- `llm_opt=False` 56.9 / 61.0 / 69.1 ms (worse; metric drops to 96 MB final-load but runtime
  does not benefit). `ncore=1` 88.3 / 93.7 / 107.7 ms (much worse; cycles +38%).
- Conclusion: exposed BuildOptions/layout/attention knobs do not move core decode materially;
  target weight+KV stream is saturated (~150 GB/s if final-load bytes count real traffic).
  Remaining end-to-end leverage is draft acceptance / tokens per verify and possibly fewer
  target bytes, not compiler flags.


## Pass 7: op-surface audit for graph redesign

Layer block lowers through native path: 42 x `hmint.weight_transform` -> 7 x `xh2.bfp_cast`
+ 7 x `xh2.pipelined_te`, plus `rms_norm`/`rope`/`kv_cache`/`attention`/`lut`. Audit of installed
`mlir_hmcc` dialects (134 ops; ~46 reached by Craft) and generated op definitions:
- `PipelinedTeOp` supports `residual`, `paired_batch`, `pq2_weight`, `inplace_residual`; `nn.Linear`
  only uses the basic path. `paired_batch` semantics are undocumented; worth a tiny direct-op probe
  as a possible two-activation-per-weight-read path for tree/batched verify.
- `FusedTeOp`/`TeOp` are internal TE lowering ops; `FusedTeOp` exposes int4/sparse flags and runtime
  lengths. `FormatWeightOp` is compile-time constant-folded (`must be constant-folded`).
  `DequantLoadOp` loads int4 from GM and dequantizes to int8 into SM: custom-kernel path for cutting
  weight traffic, not reachable through `nn.Linear`.
- `KVCacheOp` supports `max_attention_length` sliding windows and `accepted_count` native MTP
  compact append. KV writes are <1 MB/step so compact append cannot move the 58 ms verify floor;
  sliding/sparse attention would change exact target semantics.
- `FlashAttention` exposes explicit `query_tile_size`/`kv_tile_size` only for dense static
  non-causal attention; dynamic causal (our KV path) uses automatic tiles. `sparse_mode=grouped_q_topp`
  requires non-causal/no-length inputs; `mask` is rejected on dynamic causal attention.
- `PipelinedTe`/`FormatWeight`/`DequantLoad` are the only reachable op levers that could cut the
  1.78x weight-traffic amplification (192 MB final vs 108 MB best per layer). Reaching them means
  direct `tir` blocks or HDPL custom kernels; compiler BuildOptions already exhaustively probed
  (Pass 6: loop_layout, repeat hint, flash_attention, llm_opt, ncore).
- Earlier graph redesign already probed: fused qkv/gate-up via concat weight binding + slices was
  slower (61.1 vs 59.1 ms raw s8). Taps split loop stages; removing taps saves ~4.5% but breaks
  DFlash. Offline-fused projections could retry only with direct `PipelinedTe` weights and fewer
  slice ops, but weight bytes are unchanged so expected gain is small.


## Pass 8: direct op probes (PipelinedTe attributes)

Built a 64x64 SSFP4 linear `@tir.block` probe (`research/probe_te2.py`) and compiled variants:
- baseline: cycles 647, best-load 3392 B, final-load 7168 B, ops 150.
- `paired_batch=True`: compiles, but identical baseline metrics and codegen; no weight-sharing behavior
  exposed for normal shapes (only path/hash differs).
- `residual`/`inplace_residual`: residual fusion compiles; cycles 647->658, best-load 3392->4416 B
  (separate residual operand load), no win; inplace fails verification.
- `pq2_weight=True`: fails MLIR verification with standard packed SSFP4 weights.
- `activation_bits=16`: same cycles/load, final_ops 150->164; no bandwidth benefit.
- `FormatWeight`/`DequantLoad`/`FusedTe` remain direct-IR/HDPL-level only; Craft `nn.Linear` already
  selects PipelinedTe and compiler constant-transforms, and no exposed attribute changes traffic.


## Pass 9: drilled into the 1.78x load amplification

Single-op toy probe (64x64 SSFP4 `PipelinedTe`, constants 2560 B) reports
`estimated_best_load_bytes=3392` and `final_load_bytes=7168` (2.11x) even at ncore=1.
Inspecting its generated `output.cpp`: the packed 2048 B int4 weight is loaded by **two**
`xh2.load_cmd` commands (`dequan_en=true, dequant_precision=4`, source offsets 0 and 1024,
1024 B source each), i.e. the source weight is read **once**, split across dequant tiles.
`final_load_bytes` therefore counts load volume including dequant-expanded/tiled outputs and
input operands, not unique GM weight bytes; it is not a reliable duplicate-traffic metric.
For the target layer the packed constants are 82.5 MB, so actual source weight traffic per
layer is ~82.5 MB, not 165 MB; ~70 GB/s effective weight+cache streaming means the wall is
likely dequant/load scheduling or per-core/tile utilization, not 2x duplicate DRAM reads.
Need hardware DDR/profile counters (or load-throughput microbench) to confirm before chasing
an amplification that may largely be accounting.


## Pass 10: load_cmd inspection / profiler attempt

- Monkeypatch enabling `enable_profile=True, analyze_ddr_bandwidth_usage=True` fails inside
  `tiiny_ir.xh2.compiler._compile_block` with `ValueError: unexpected block port count` (profile
  adds I/O ports the Craft wrapper does not model). Hardware DDR summary not reachable through
  `tir.prepare` without patching compiler internals.
- Parsed generated `output.cpp` for the target layer block: 280 `xh2.load_cmd` commands; weight
  commands use `dequan_en=true, dequan_precision=4`, e.g. `src_d1=24576, src_d2=2` (49,152 source
  bytes) -> `out_tensor_d1_c_in_bytes=98304` (dequant-expanded 98,304 B). So PipelinedTe streams
  packed int4 weights and dequantizes on load into SM; `final_load_bytes` metric counts expanded/
  distributed load volume, not raw GM int4 bytes. The 192 MB figure cannot be treated as duplicate
  DRAM traffic; real GM traffic is smaller and the gap to 150 GB/s is dequant/load scheduling or
  distribution accounting, not a removable 2x copy in graph code.
- To measure actual GM bytes/bandwidth need a hardware trace/counter run outside `tir.prepare`
  (or a direct-HDPL microbenchmark using the same `dequant_precision=4` load path).


## Pass 11: PipelinedTe load-engine microbenchmark (actual bottleneck)

Built standalone SSFP4 linear graphs (HMM inline constants) and chained 14 identical 3072x3072
linears in one graph to amortize launch, then measured on device:
- 1 linear: 0.31-0.37 ms; chain14 two-core: 1.30 ms (incremental ~0.070 ms/linear).
  Each linear source weight = 4.72 MB packed int4 -> **~67-70 GB/s source** on 2 cores.
- chain14 ncore1: 2.02 ms (~38 GB/s equivalent incremental) -> ~2x scaling with cores.
- Generated `output.cpp` weight loads are `dequan_en=true, dequant_precision=4`:
  packed int4 GM -> int8 SM (2x byte expansion). 70 GB/s int4 source = ~140 GB/s int8 writes,
  matching the ~150 GB/s SM/DDR ceiling: the card is saturated, but on **dequant-expanded SM
  bytes**, capping int4 source throughput at half the rated number.
- Hidden passes `adjacent-te-preload` and `reuse-te-weight-buffer` compile (func passes appended
  before emit-cpp) but give no gain (chain14 1.30->1.38 ms, metric unchanged).
- `pack_low_bits=False` (store int8 weights directly): final_load 19.3->37.0 MB, cycles
  56k->106k, ~2x slower � confirms int4 source + SM expansion is the better path.
- Direct Intel/ARM-style native int4 TE without SM expansion (`low_bit_npack`/sm_resident_te/
  int4_to_wb) is gated inside HMCC/HDPL, not reachable from Craft; `pq2_weight` requires a
  different 2-bit-style packed layout and is not equivalent to SSFP4.
Conclusion: with exposed Craft/HMCC paths, ~70 GB/s source-int4 weight throughput (2 cores) is
the hardware/load-engine ceiling; further speed requires native int4 TE/HDPL or quality-changing
quantization.


## Pass 12: native int4 TeOp probe

Built a direct `xh2.TeOp` toy block with `BfpPackOp` weight (g32e8s11), kernel=[1,1,1,1],
stride=[1,1], padding zeros:
- baseline TeOp verifies once `weightHasScale=True`;
- setting `is_int4_weight=True` with a normal BfpPackOp SSFP4 weight crashes HMCC during
  pre-layout-transform with SIGFPE � the native int4 route requires an offline-prepacked
  int4 weight encoding/layout (HMCC strings mention `low_bit_npack` shape
  `[B..., ceil(N/Nblock), alignUp(K,128)*Nblock*bits/8]`, `sm_resident_te`, and `int4_to_wb`,
  none exposed through Craft or documented in the shipped headers).
- `need_move_to_wb=True` alone still hits the g32e8s11 weightHasScale requirement; proper
  int4 weight prepack + WB path remains unresolved without HMCC source/TD definitions.
No package/runtime change; next step requires deriving the exact native int4 weight layout
and tapping internal HMCC ops or writing an HDPL kernel.


## Pass 13: native int4 TeOp / FP4 cascade feasibility

- Probe suite on direct `xh2.TeOp` (128x64 toy): weight must be rank4-5 hmbfp-packed
  (`#hmcc<ti pack=g32e8/g32e8s11>`). Adding `is_int4_weight=True` causes HMCC to crash inside
  `pre-layout-transform` with SIGFPE (rank4) or SIGSEGV (rank5) regardless of
  `need_move_to_wb`, weight encoding (g32e8 vs g32e8s11), or supplied rank5 zero-point
  (verifier rejects zero point on packed weights). This path is not usable from Craft/current
  HMCC for XH2.
- `low_bit_npack`, `sm_resident_te`, `fp4_cascade_npack`, `int4_open_source_dequant` appear only
  in XH3/YH1 generated dialects (checked `_xh3_ops_gen.py`, `_yh1_ops_gen.py`), not XH2; no XH2
  op surface exposes FP4 cascade. Cannot benchmark FP4 cascade on this XH2 card.
- Conclusion: on XH2, native int4/FP4 TE bypasses are blocked by missing/unsupported compiler
  lowering; only remaining paths are custom HDPL kernel (load packed int4 + unpack in vector
  registers) or quality-changing 2-bit PQ2 layout.


## Pass 14: PQ2 2-bit path probe (remaining exposed non-HDPL option)

Constructed valid XH2 `PipelinedTeOp(pq2_weight=True)` toy probes:
- weight si8 `[co/32, ci/64, 64, 8]`; exponent uint8 `[co/32, ci/2]`; scale uint16
  `[co/32, ci/2]`; activation g32e8 **16-bit**; output F16; bias/residual None; ncore=1.
- Generated `output.cpp` weight loads have **no dequant expansion** (`src=1024/out=1024`);
  this does bypass the int4->int8 SM expansion.
- Device timing 3072x3072 chain: 1 op 0.475 ms; 4 ops 1.044 ms -> incremental
  **~0.190 ms/op** vs SSFP4 two-core ~0.070 ms/op (~2.7x slower). PQ2 is restricted to one
  core, and 16-bit activations + 2-bit decode/zero-point work outweigh the byte savings.
- Chains >4 PQ2 ops hit HMCC verifier "PQ2 requires constant weights in DDR" in this toy
  harness. Even ignoring accuracy loss (2-bit quantization vs SSFP4/Q4_K_M), PQ2 is not a
  speed win on XH2.
Conclusion: all non-HDPL weight-format paths are exhausted: SSFP4+PipelinedTe remains the
fastest validated path; native int4 TeOp crashes HMCC; FP4 cascade is XH3/YH1-only; PQ2 is
2.7x slower and quality-risky; custom HDPL kernel is the only remaining route.


## Pass 15: existing int4 TeOp / compiler auto-int4 recipe (no unpacking bypass)

Follow-up to Passes 12-14: reconstructed the valid XH2 `TeOp` int4 route and the
compiler's own int4 lowering. There is no existing recipe that avoids dequant expansion.
- `TeOp` weight accepts `#hmcc<ti pack=g32/g32e8/g32e8s11>`; older `SIGFPE` probes used
  invalid lmbfp/BfpPack operand shapes. A valid baseline TeOp needs weight type
  `pack=g32` plus `weight_exp` (`pack=g32e8`/`g32e8s11` variants also verify), kernel
  `[1,1,ci,co]` (last attr limited by the 5-bit `kernel_num` field; Co must be >=128 or
  the compiler emits an unresolved `xh2_out_tid` four-tile mask), bias rank-1 or formatted
  rank-3, `is_weight_bias_formatted=true`, `is_group_stacked_in_high_dim=true`.
- XH2 `TeOp(is_int4_weight=true)` still generates `xh2.load_cmd{dequan_en=true,
  dequant_precision=4, dequant_type=symbol_extension_mode, dst_type=WB_PING_BUFFER,
  wb_precision=FIXED_POINT}` with source packed int4 -> 2x expanded output (e.g. 128x128:
  src_d1=36864 -> out=73728); `need_move_to_wb=false` produces the same load. So int4 weight
  operands are still unpacked into an int8 WB buffer by the load engine; `WB_PING/PANG` is the
  only difference from `PipelinedTe`'s SM load.
- The compiler auto-selects this path for `LinearOp` when a BfpCast/BfpPack weight has int4
  range: a 3072x3072 FP16-zero `LinearOp` lowers to `xh2.te(is_int4_weight=true)` with weight
  `pack=g32` in GM (split into 2 output subgraphs, `kernel=[1,1,3072,64]`), and a 128x128
  BfpPack g32e8s11 weight does the same. This is the vendor "int4" recipe; it is not native
  int4 compute.
- Device measurement (M=1, 3072x3072, zeros for speed): 4-op auto-int4 TeOp/WB chain
  **1.24-1.45 ms** (median 1.45) vs 4-op PipelinedTe chain **0.52-0.61 ms** (median 0.61),
  ~2.5-3x slower; single int4 op 0.44-0.53 ms vs PipelinedTe 0.31-0.37 ms. `LinearOp`
  3072x3072 auto-int4 model.json cycles 100,069 vs PipelinedTe 55,121 (M=1) / 56,026 (M=8).
- `PipelinedConv2dOp` ignores `weight_in_gm=true` (final IR resets to false) and
  `SSFPConv2d` packing expands 64x64 weights to a 78 KB constant; no conv2d bypass.
- `DequantLoadOp` / `PipelinedTe` / `TeOp` / `LinearOp` / `PipelinedConv2d` all dequantize
  int4 in the load engine on XH2. The `wb_precision` enum only offers HMBFP15/23, HMBSFP15 and
  FIXED_POINT (no 4-bit storage), and `dequant_type` only has `int_scale_dequan` and
  `symbol_extension_mode`.
Conclusion: the 2x source-bandwidth gain cannot be obtained from the existing XH2 op/recipe
surface; eliminating int4->int8 expansion requires a custom HDPL kernel that keeps packed
nibbles in RVV registers (and first benchmarking that RVV GEMV can beat ~70 GB/s source /
0.070 ms per 3072x3072 linear on 2 cores).


## Pass 16: HDPL/RVV int4 GEMV microbenchmark (custom kernel)

Built a custom HDPL device kernel injected into a tiny GraphBuilder package by replacing the
generated `output.cpp` split body with our own `sdk_entry` (keeping HMCC-generated
`model.json`, `main.cpp`, schedule/link path). Benchmarked on the real device with a
packed-int4 layout: each 128-weight row chunk is 64 bytes with low nibble = weights
`0..63` and high nibble = weights `64..127`, activation FP16 loaded into SM, output FP16.
- DMA path: `primitive_xh2_moe_loop_load(ctx, gmAddr, smAddr, bytes)` + `rvWaitForAllCmd(ctx)`
  + `rvWaitForSyncCmdDone(ctx)` per load; each subsequent load requires consuming the sync
  (`rvWaitForSyncCmdDone`) or it hangs. `smAddr` at 8192 works; `smAddr = 65536` hung in our
  tests, so keep DMA/vector SM offsets inside 0..65535 for this helper.
- RVV pointers address SM (raw pointer 0/offset works after waiting); RVV vector loads/stores
  from GM pointers do not work (GM access is scalar / DMA-copy only). `rvWaitForRvvDone(ctx)`
  is required before scalar consumers read vector-store results. `vfredusum` (f16) and
  `vsll_vx_i8m1`/`vsra_vx_i8m1` hung the device in our tests; replaced nibble sign-extension
  with mask/add/sub (`x - 2*(x&8)`) and high-nibble pre-scale (mask 0xF0, scalar `*0.0625`
  after reduction).
- Memory baselines (192 MB effective reads inside kernel, subtract ~0.25 ms launch):
  raw RVV 32-hart stream `~148-177 GB/s` (repeated buffer, includes cache) and 8-tile
  GM->SM DMA `~108-130 GB/s`; both above TE PipelinedTe's ~70 GB/s packed-int4 source.
- Correct full GEMV (3072x3072 int4, FP16 activations, corr 0.99999972 vs FP32 reference,
  max abs 0.072): 8 active tiles (1 hart/tile, 4-row groups, stack reduction) median
  1.47 ms min 1.48 ms; all 32 harts cooperative (4 harts/tile sharing SM via
  `alignRvInThisTile`) median 0.583 ms min 0.529 ms (REPEATS=1, includes ~0.25 ms launch).
  REPEATS=1 vs 9: median (3.5065-0.5832)/8 = **0.365 ms/linear** incremental; no-reduction
  pure inner loop REPEATS=9 median 2.5687 ms -> ~0.26-0.29 ms/linear. Device launch/sync
  baseline ~0.25-0.33 ms (no-op kernel).
- Comparison: TE PipelinedTe 3072x3072 chain incremental **0.070 ms/linear** (~70 GB/s
  source int4). RVV HDPL GEMV is **~4-5x slower** than TE even after using all 32 harts and
  SM DMA, and removing per-group reduction/waits only gets to ~0.26 ms/linear. RVV
  unpack+FP16-convert+FMA vector instruction throughput (14 vector ops per 128 weights per
  row, 64-lane m2 ops) is the bottleneck; the 2x memory headroom cannot compensate.
Conclusion: custom HDPL/RVV int4 GEMV does not beat TE+PipelinedTe on XH2; the TE load
engine's 2x expanded byte traffic is still cheaper than RVV integer/FP16 conversion
throughput. HX2's remaining 2x is not reachable with a simple RVV kernel; it would need a
hardware-native int4 TE datatype (not exposed on XH2) or a fundamentally cheaper unpack/dot
instruction.


## Pass 17: pre-expanded int8 weights vs packed int4 + load dequant (device check)

To separate the load-engine dequant cost from the SM-side 8-bit weight write bandwidth,
benchmarked a 4-layer 3072x3072 `PipelinedTe` chain on device with `pack_low_bits=True`
(SSFP4 packed in GM, 4.72 MB weight constant per layer, `dequan_en=true,
dequant_precision=4`) vs `pack_low_bits=False` (unpacked int8 in GM, 9.44 MB constant per
layer, no dequant load). Corrects the earlier compiler-metric-only note: on device they are
nearly identical, slightly favoring packed int4:
- packed int4 (`pack_p4`): median **0.6767 ms**, min **0.5304 ms**, p10 0.5527 ms
- pre-expanded int8 (`pack_p8`): median **0.7117 ms**, min **0.5538 ms**, p10 0.5917 ms
(~4-5% slower for int8)
Conclusion: the bottleneck is the **int8 bytes written into SM/WB on the destination side**
(~9.4 MB per 3072x3072 layer, loaded at ~140-150 GB/s), not GM read or unpack compute.
Pre-expanding weights in GM does not reduce that destination traffic and doubles GM bytes;
fill-on-load (dequant) is already the optimal representation for TE. Avoiding int8 SM/WB
bytes requires a TE native-int4 datapath not exposed on XH2.

## Pass 18: exposed XH2 native int4 via-SM path (corrects Passes 13-15)

Triple-checking the exposed native-int4 surface found the real XH2 int4 TE path and
measured it on device; it does not beat SSFP4+PipelinedTe.
- Route: `xh2.TeOp(is_int4_weight=true)` with a `weight_zero_point` operand lowers to
  `primitive_xh2_te_load_int4_via_sm` (device/runtime `load_int4_weight_to_sm`), not the
  dequant-to-WB path. Omitting `weight_zero_point` keeps the old `int4_to_wb` dequant load.
  `need_move_to_wb=true/false` produce identical IR/metrics with zero point.
- Required physical operand shapes (runtime asserts after squeezing leading unit dims):
  weight int8 `pack=g32` is rank2 `[macroNum, 9216]` with `9 <= macroNum <= 16` (for
  512x512: 16 rows = 4 tiles x 4 CI macros of 128x128; 147,456 B vs PipelinedTe packed
  131,072 B, i.e. 4.5 bits/weight); `weight_zero_point` int8 is rank3 `[4, 4, 288]`
  (verifier accepts raw rank5 `[1,1,4,4,288]`); `weight_exp` uint8 `[1,1,16,128]`; bias
  f16 `[1,1,1,512]` with `bias_block_size_per_tile=64`; kernel `[1,1,512,512]`;
  `ci_each_group=512, co_each_group=512`; ncore=2. `kernel`/`ci_each_group=288` fails
  SEFP pack-axis divisibility; smaller zero_point/weight dims hit device-check asserts
  (`macroNum in (8,16]`, `weight.shape[1]==9216`, `zeroPoint.rank()==3`,
  `shape[0]==4`, `shape[1]==4`, `shape[2]==288`, bias multiple of tileNum*64).
- Functional check: bias-only 512x512 via op with input 1.0 outputs exactly 1.0; random
  packed weights + exp=127 + input 1.0 produces non-zero output (some FP16 overflow, as
  expected), so the path computes real int4 math (exp=0 outputs zeros).
- Device benchmark, 64-item chain of 512x512 ops (distinct random weight constants, same
  activation quantization between ops for both sides; 64 ops ~1.78x one 3072x3072 linear):
  M=8 via-SM median ~0.97 ms (min 0.94) vs PipelinedTe median ~0.59 ms (min 0.57);
  M=1 via-SM median ~0.98 ms (min 0.93) vs PipelinedTe median ~0.57 ms (min 0.56),
  i.e. ~1.65x slower. Compiler metrics agreed only mildly (single op cycles 2407 vs 2294,
  best_load 163,328 vs 152,576 B; final_load 180,224 vs 305,152 B shows via-SM avoids
  the 2x WB expansion in accounting but device time is worse because the via-SM path is
  serialized per tile and max tile is 512x512 -> a 3072x3072 layer needs 36 TeOps).
- `FusedTeOp` has no zero_point support ("WeightZeroPoint is not supported for fusedTe")
  and rejects int4 layout without it; `PipelinedTeOp` has no zero_point/int4 operand.
  `low_bit_npack`/`sm_resident_te`/`fp4_cascade_npack` remain XH3/YH1-only. Existing
  `DequantLoadOp` only writes int8 to SM (still expansion).
Conclusion: the exposed native int4 path is real but slower and tile-capped; SSFP4 +
`PipelinedTe` (2 cores) remains the fastest validated XH2 decode datapath.

## Pass 19: PipelinedTe int4 settings vs online-format via-SM (follow-up)

Checked whether PipelinedTe has hidden settings for native int4 / zero-point and whether the via-SM
path can run on realistic 3072x3072 matrices:
- PipelinedTe's int4 switch is the packed weight's last-dimension size. `hmint.weight_transform`
  `xh2_pipelined_te_weight_format` + `xh2_pipelined_te_low_bit_pack` with `weight_bit_width=4`
  yields weight shape `[16, ci/64, 64, 16]` (last dim 16 = actual W4, 4 bits/weight);
  `pack_low_bits=False` yields last dim 32 (actual W8). Verifier accepts last dim
  {16,20,24,28,32} = actual W4..W8. This is already the setting used by the Nanbeige package.
  Its output.cpp still emits `load_cmd{dequan_en=true, dequant_precision=4, dst WB_*}`: the
  load engine expands W4 to int8 in WB. No zero-point operand exists in the 6-segment
  PipelinedTe schema; adding an `is_int4_weight` attr is dropped by property conversion.
  Other settings stay as measured: `pq2_weight` 2-bit avoids expansion but ~2.7x slower;
  `paired_batch` was a no-op in prior toy probes; `pack_low_bits=False` (actual W8) ~4-5% slower.
- The via-SM TeOp path does scale to large matrices if the weight uses the rank4 online layout:
  weight `int8 pack=g32` `[1, co/64, ci/256, 9216]`, weight_exp `uint8 [1, co/64, ci/256, 288]`,
  zero_point `int8 [1, co/64, 4, 4, 288]`, bias `f16 [1, co/64, 1, 64]`, kernel `[1,1,ci,64]`,
  ci/co groups full, bias_block_size_per_tile=64. Runtime splits co=3072 into 2 subgraphs of
  `[1,24,12,9216]`; device_check passes (722 cmds, total 0 unsupported). Still slower than
  PipelinedTe: single 3072x3072 M=8 op on device (zeros/constants) via-SM min 0.4836 ms /
  median 0.5075 ms vs PipelinedTe min 0.2927 ms / median 0.3237 ms (~1.6x slower; static
  cycles 61,653 vs PipelinedTe's ~55k). The compiler command lowerer never converts a
  zero-point TeOp (it always remains primitive_xh2_te); device dispatchTeKernel has only
  via_sm / to_wb / core implementations, and PipelinedTe has no int4-via-SM path.
Conclusion: PipelinedTe's W4 setting is real and already active, but it necessarily expands
to int8 in WB; the via-SM native path exists only on TeOp (including full-size online layout)
and remains ~1.6x slower, so there is no faster pipelined native-int4 path on XH2.

## Pass 20: isolating the decode fill bottleneck (device, 3072x3072 PipelinedTe probes)

Built small `tir.prepare`/`export_package` probe packages with shared `tir.constant` SSFP4
weights and `PipelinedTeOp` chains (3072x3072, ncore=2): full vs **load-only** (patched
`output.cpp` after compile: removed `xh2_tensor_*` asm and the matching TE completion sync
waits, leaving all load_cmds), 4 vs 8 sequential ops, shared vs distinct weights, M sweep
1/8/64/256/512, W8-storage (`pack_low_bits=False`) load-only, and custom HDPL
`primitive_xh2_moe_loop_load` SM-DMA loops.

- **Load-only ≈ full**: 4-op M=1 load-only 0.571 ms median vs full 0.599 ms (same run;
  min 0.482 vs 0.566; ~5% difference amid device frequency noise). 4-op full and load-only
  incremental per 3072x3072 linear are both ~0.075 ms. TE compute is hidden behind the
  load path, not contributing to the floor.
- **Linear bytes scaling**: 4-op vs 8-op load-only 0.571 -> 0.869 ms; delta 0.299 ms for
  4 ops = 0.0747 ms/op (intercept ~0.272 ms launch/preamble). Per op ~5.17 MB packed
  source (~69 GB/s) and ~9.44 MB expanded int8 weight destination (~126 GB/s), i.e.
  ~64 expanded B/cycle/core at ~1 GHz.
- **No source-reuse win**: 4 ops sharing one physical weight constant (5.17 MB deduped
  weights.bin) vs 4 distinct weights (20.67 MB weights.bin) ran at the same time within
  noise (0.60-0.72 ms across reruns; shared never faster). Source content/address reuse
  and cache do not reduce the cost.
- **M sweep**: 4-op chain min times M=1 0.566, M=8 0.591, M=64 0.662, M=256 1.051,
  M=512 1.587 ms (medians 0.60/0.72/0.68/1.16/1.71; noisy). 64x more tensor ops from
  M=1 to M=64 adds only ~17% total time; the knee is between 64 and 256 tokens. The M=8
  verify bucket is in the flat fill-bound region.
- **Doubling source at fixed destination** (`pack_low_bits=False` W8 storage, same load_cmd
  geometry/destination bytes, 39.55 vs 20.67 MB weights.bin): 60-rep medians 0.588 ->
  0.657 ms (+12%; minima +18%; one earlier 30-rep pair +37%). Source bytes double while
  destination stays ~9.4 MB; cost rises far less than 2x, confirming destination-side
  expanded bytes dominate (with some secondary source-path cost; Pass 17's 4-5% is the
  low end of this noise band).
- **Custom HDPL SM DMA** (`primitive_xh2_moe_loop_load` with both cores, one RV per tile =
  8 tiles, 16 or 32 KiB chunks, `rvWaitForAllCmd` + `rvWaitForSyncCmdDone`): 256 MiB total
  delivered in 4.49/4.40 ms for 16 KiB chunks with source reused from 16 KiB vs streamed
  from 4 MiB (identical), and 3.46 ms for 32 KiB chunks (~61/61/78 GB/s aggregate).
  Repeated small source vs large source is identical; this generic DMA path is slower and
  issue-limited, so it does not show a faster raw SM write port than the PipelinedTe load
  engine and is not a viable decode path.
- **Hardware counters**: Craft still rejects `enable_profile`/`analyze_ddr_bandwidth_usage`
  with `unexpected block port count` (profile ports not modeled) and exposes no per-port
  load-engine/SM/WB counter API. Timing isolates the wall to the destination-side fill
  path, but cannot distinguish the literal WB/SM write port from the dequant load engine's
  output queue or shared fill pipeline; that needs vendor counters or the load-engine
  output-port width/queue-depth spec.

Mechanism truth for Nanbeige: full vs load-only equality, linear ops scaling with no
source-reuse benefit, flat M=1..64, and the hard ~126 GB/s expanded destination rate all
say the PipelinedTe weight-fill path is the wall; TE compute is fully hidden. The measured
rate corresponds to ~64 expanded B/cycle/core (~32 packed W4 B/cycle/core). Native packed
W4 destination or more accepted tokens per weight load remain the only routes past it.


