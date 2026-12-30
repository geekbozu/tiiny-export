# Porting an LLM Family to XH2: Working Playbook

Distilled operating knowledge from the Nanbeige 4.3 + DFlash2 port. Use this as the
starting checklist for the next dense, MoE, looped, or speculative-decoding LLM so the
same discovery work is not repeated. The generic performance/debugging/precision lessons
have also been folded into the repo `.agents/skills/*` references; conventions for exporter
structure are in [Exporter Architecture](../../exporter/architecture.md),
[Craft MLIR Backend](../../exporter/craft.md), and the skills.

## 0. What limits decode on XH2

Decode is **weight-stream bandwidth bound**, not TE compute or PCI bound. The measured
ceiling for the current SSFP4/`PipelinedTe` schedule is the destination-side int8 fill of
SM/WB:

| Fact | Measured value |
|---|---|
| SSFP4 `PipelinedTe` 3072x3072 linear, 2 cores, incremental | ~0.070-0.075 ms/linear |
| Packed int4 source throughput | ~65-70 GB/s (~5.2 MB per 3072x3072 linear incl. scales/bias) |
| Expanded int8 destination throughput in WB/SM | ~125-150 GB/s measured; ~64 expanded B/cycle/core |
| Load-only vs full 4-linear chain (M=1) | 0.571 vs 0.599 ms (within ~5% device noise; compute hidden) |
| 4 linear ops with shared vs distinct weights | same time (no source-reuse/cache win) |
| M sweep on 4-linear chain (min time) | M=1 0.57, M=8 0.59, M=64 0.66, M=256 1.05, M=512 1.59 ms |
| Doubling source bytes at fixed destination (`pack_low_bits=False`) | ~10-20% slower; destination bytes dominate |
| Custom HDPL SM DMA (`moe_loop_load`, 8 tiles, 32 KiB chunks) | ~78 GB/s aggregate, issue-limited; not faster than load engine |
| Nanbeige layer block (s8 verify) | ~1.14M cycles/layer at ~1 GHz effective; load bound |
| Weight constants per logical layer | ~82.5 MB packed int4 (44 logical layers stream ~3.6 GB/forward) |

`PipelinedTe` loads packed W4 from GM and **expands it to int8 in WB/SM** via
`load_cmd{dequan_en=true, dequant_precision=4}`. For an s8 verify pass that is roughly
7.2 GB of int8 destination writes; at ~125-150 GB/s this is a ~48-58 ms floor before
other ops. With 2.25 accepted tokens/verify the steady real-prompt decode is 28-31 tok/s
and non-speculative s1 decode is 15.8-19.1 tok/s, i.e. the measured path is sitting on
that fill-bandwidth ceiling.

Decode data path: DDR (packed int4) --[load engine: DMA + W4->W8 expand]--> WB/SM
(on-chip SRAM, ping/pong) --[wide TE read ports]--> MAC array. The measured
0.070 ms/3072x3072 linear is the fill stage serializing at ~64B/cycle/core; the TE
read+compute stage is overlapped and waits on that fill. GEMV/verify arithmetic
intensity is only 1 MAC/weight for M=1 and 8 MACs/weight for the M=8 verify bucket,
so the MAC array is not the limit.

SM/WB is on-chip SRAM, but the 125-150 GB/s number is **not** the SRAM array's total
bandwidth and not the DDR read bandwidth: it is the effective output-side fill/write rate
of the load-engine path that streams weights into SM/WB while expanding W4 to int8. The
expanded bytes are post-GM-read; they bound the load engine's port into WB/SM (about one
64B block/cycle/core, ~125-150 GB/s across 2 cores; one core is ~half). TE's compute-side
WB read ports are separate and faster, which is why compute is not the bottleneck. A dense layer is tens of MB packed (a single 3072x3072 linear is
~4.7 MB packed / ~9.4 MB expanded) and cannot stay resident in the ~1 MB-class scratchpad,
so every token re-fills it.

Isolating experiments on 3072x3072 `PipelinedTe` chains confirm the wall is the weight-fill
path: stripping TE `tensor_cmd`/syncs leaves ~95% of chain time; 4 shared-weight ops cost
the same as 4 distinct-weight ops; doubling GM source bytes at fixed destination bytes
costs only ~10-20%; and 64x more tokens (M=1 to M=64) adds only ~17% until the compute knee
near M=256. Timing cannot distinguish the literal WB/SM write port from the load-engine's
dequant output queue or shared fill pipeline; Craft exposes no hardware port counters
(`enable_profile`/DDR analyzer fails `unexpected block port count`). Ask the vendor for the
load-engine output-port width and dequant queue depth; a native packed-W4 destination is
the lever that halves these destination bytes.

To reach ~100 tok/s for the same model, the work per accepted token must fall to roughly
one third or less:

- **~6+ accepted tokens per weight load** (higher draft acceptance, longer draft block,
  MTP heads, tree/multi-token verify, or batching), or
- **native packed-int4 destination path** (vendor hardware/compiler support), or
- **smaller active weight bytes per token** (non-looped model, MoE with small active
  expert set, smaller vocab/head/width).

Do not expect compiler flags or alternate exposed int4 ops to create that bandwidth.

## 1. Pre-flight: read the architecture, pin the oracle

1. Inspect the checkpoint (`config.json`, GGUF metadata, tensor names, README).
   Record: layer count and loop/recurrence structure, attention type, GQA head counts and
   `head_dim`, norm type/eps, activation/gating, vocab, tied/untied head, RoPE convention,
   sliding window/state-space layers, MoE top-k/expert layout, and any draft/MTP tensors.
2. Decide the reference checkpoint **before** writing export code. The oracle is
   llama.cpp CPU on the exact Q4_K_M GGUF; the NPU package is the dequantized same GGUF
   requantized to SSFP4. Do not compare NPU SSFP4 against BF16/FP16 and call the
   difference a bug.
3. Build/run the llama.cpp oracle harness and save fixtures: prompt ids, sampled logits
   (last token per decode step; requesting all logits in a decode call can hit a segfault
   in our harness), top-k, and at least 64 greedy tokens.
4. For GGUF models dequantize once to a sharded FP16 safetensors checkpoint under
   `<work-dir>/gguf_checkpoints/<stem>/` and copy `config.json` + tokenizer files from
   `--tokenizer-dir`. Use the `gguf` package (Q4_K/Q5_K/Q6_K/Q8_0/F16/F32). For draft
   GGUF files, the draft config supplies `block_size`, `draft_vocab_size`,
   `target_layer_ids`, `mask_token_id`, etc.
5. Check RoPE layout: non-Llama GGUF `NORM` rope needs the q/k half-rotation
   unpermutation (`unpermute_rope_weights` in `core/gguf_checkpoint.py`, gated for
   architectures that need it). Do not reuse Llama's row order blindly.
6. Plan buckets and context from memory and compile constraints before exporting:
   - Target: prefill buckets 256/64, verify bucket 8 (8 greedy argmax verify), decode 1.
   - Draft (if any): ctx 256/64/8, block 8.
   - A 256K context package (`context_length=262144`) fits: HMFP8 KV caches are about
     22 GiB + draft ~2.5 GiB; the card pool is 47.88 GiB; allocations are lazy (~2.4 GiB
     after load, ~26.9 GiB after first generation, ~20.9 GiB free).
   - Skip a 1024 prefill/context bucket unless needed; it costs compile time without
     changing decode and 256/64 chunks cover prefill well.

## 2. Exporter implementation recipe

Copy the closest family under `tiiny_export/exporters/llm/<family>/` (Nanbeige started
from Qwen3). Keep the per-model isolation and file roles from `exporter-porting-style`:
`specs.py`, `exporter.py`, `craft/{specs,export,graph,model,weights,dflash}.py`, optional
`config_builder.py`.

- **Registry/specs**: register model type and defaults; put context length, input bucket
  lengths, verify/decode buckets, draft taps/block size, and `ComponentSpec` declarations
  in `specs.py`.
- **Craft module layout**: one `DecoderLayer` per logical layer with a KV cache port;
  bind shared checkpoint tensors with `CheckpointBinding(..., absolute=True)` when layers
  are looped or repeated. The weight package is content-addressed and deduplicates shared
  tensors; verify the exported `weights.bin` size/unique count instead of assuming it.
- **Looped models (Nanbeige pattern)**: 22 physical layers x `num_loops=2` = 44 logical
  layers; each logical layer has its own KV cache. Mid-loop/final RMSNorm placement and
  last-token gather before the final FFN are architecture-specific; mirror the upstream
  forward exactly. Folding `ModuleList(checkpoint="layers")` for the draft/periodic blocks
  lets HMCC fold repeated identical blocks into device loops.
- **Weight resolver**: `CraftWeightResolver` reads safetensors/GGUF-derived checkpoints;
  a `TensorTransform` handles transposes/permutations/quantization. For target+draft
  exports, resolve both checkpoint directories through the same resolver.
- **Quantization defaults**: SSFP4 with `PipelinedTe` is the default and fastest path;
  `--int8` selects W8. Keep quantization groups (`attention`, `ffn`) stable unless
  explicitly changing accuracy policy. HMFP KV caches are the native default
  (`auto_hmfp_cache`); check the KV memory at target context.
- **Compilation**:
  - Large contexts: HMCC interprets the dataflow entry template, which carries one FP16
    input per layer cache (88 caches = ~47 GB at 256K) and can OOM a 24 GB host. Nanbeige's
    `large_ctx.py` guard detects available RAM (cgroup + `/proc/meminfo`), shrinks only the
    unused entry-template cache types to 64 tokens when needed, restores `model.json` cache
    inputs to the requested `[1,8,context,128]` shape/strides/mem_size, and auto-installs
    in fresh compile workers. It remains Nanbeige-specific until the compiler handles large
    cache ABI types lazily. When active, the device-check emulator runs its four tile
    partitions in parallel; `.asm.hu` is emitted only after device emulation, so emulator
    checks remain a compile-time choice, not a free pass.
  - **Never mutate golden INT32/NPY inputs to speed device check.** Those values drive
    real kernel paths/tiling indices; corrupting them produces wrong `.asm.hu` kernels
    (garbage text/outputs). Validate the compiled `.asm.hu` signature against a known
    good build and always run on hardware before trusting a compile-path tweak.
  - Context variants use `--context-length 32768|65536|131072|262144`; raise
    `--max-concurrent` within host RAM. A cold 256K compile can be ~12-14 min; cached
    rebuilds ~2-3 min.

## 3. Draft model / speculative decoding (DFlash2 pattern)

- DFlash2 draft: 5 full-attention layers, block size 8 = 1 verified anchor + 7 mask
  slots initialised to `mask_token_id`, hidden 3072, taps from logical target layers
  `(1, 10, 22, 32, 40)` (config stores 1-based `[2, 11, 23, 33, 41]`), selector
  rank 256/top-k 16.
- Input to the draft is the target embedding of the block tokens plus a projected
  context from the target tap hiddens (`fc` + `hidden_norm`); context K/V are written
  into the draft cache. The block graph predicts all 8 positions in one forward; only
  the 7 predicted logit rows are needed at runtime.
- Dynamic grouped depthwise conv (`conv_kernel_size=2`, `conv_group_size=16`):
  `kernel_projection` produces per-token coefficients, `base_kernel` is learned. Put
  one grouped conv application per component; putting both conv sides in one component
  can segfault HMCC. A layer split into four components (prep, attend, post-attention
  norm, MLP phase) works.
- **Numerical scaling**: real-weight draft activations exceed FP16 range (conv outputs
  ~3e5). Carry the residual stream divided by 16 (`RESIDUAL_STREAM_SCALE`): scale the
  seed embeddings, scale side-1 conv inputs homogeneously by 1/16, and use
  `_residual_eps = rms_norm_eps * s^2` (`1/256`) in residual-stream RMSNorms while
  keeping q/k norm eps unchanged. This keeps the math exact and all graph tensors under
  65504.
- **Device feature bridge**: concatenate target taps into one `features` output
  (`NanbeigeTapConcat`) and alias that device output directly as the draft ctx input;
  avoid host round-trips. The copy path (`get_output`/numpy/to_host) is only
  ~0.4-0.6 GB/s, so any tap/feature/output copy on the hot path dominates small-bucket
  decode.
- **Shared KV cache ownership**: the context graph loaded first owns the KV buffers;
  other draft graphs/capacities load with `dummy_all_caches=True` and bind to the owner
  via `owner.bind_shared_caches(other)`. On Nanbeige the target `prefill` graph is the
  owner for target caches; `ctx256` is the owner for draft caches.
- Verify path: greedy uses target `s8_greedy` (native argmax int32 + tap features);
  sampling uses full-logits `s8` plus host-side rejection sampling. `s16`/longer draft
  blocks require a new target verify bucket and draft cache rollover design; do not
  assume the same block graph rolls forward without fresh target features.

## 4. Runtime, sampling, and host optimizations

- Runtime lives in `tiiny_example.llm.<family>` (for Nanbeige:
  `tiiny_example.llm.nanbeige_dflash`).
- Use `tiiny_example.common.sampling.SamplingParams` (temperature, top_p, top_k,
  repetition_penalty, seed) with host-side penalty/filtering and unbiased rejection
  sampling for draft verify. `serve.py` exposes an OpenAI-compatible `/v1/chat/completions`
  server; device HTTP tests need `ProxyHandler({})` to bypass proxy env vars.
- Prompt-prefix KV reuse: only reuse whole 256-token prefill chunks and keep
  `_cache_safe_prefix` conservative; partial/64-token tails and generated tails are
  re-prefilled so results stay identical to a fresh prefill. `clear_cache()` resets.
  Multi-turn chat and agentic prompts benefit automatically.
- Upstream runtime contract (`tiiny_runtime` + `tiiny_example.common.runtime`): sessions
  take/produce `torch.Tensor`, resolve logical names with
  `run_named(inputs, outputs=("logits",))`, and use `load_session` from
  `tiiny_example.common.runtime.craft`; `PortMap` is in `common.runtime.ports`,
  `install_weight_packages`/`installed_weights` in `common.runtime.weights`, and
  `SessionOwner`/`zero_input`/cache sharing in `common.runtime.resources`/`CraftSession`.
  Standard text graphs declare `hidden`, `valid`, `current` (hybrid linear masks are
  `linear_mask`). Do not import the removed `common.session` or build new code on
  `tcim_lite`; `bench_probe.py` in `nanbeige-min-example/` auto-detects both runtimes.
- Host-side tweaks preserved in the Nanbeige port: `torch.set_num_threads(min(4, ...))`;
  fp32 + unsorted top-k for block candidates (fp16 top-k was slow/unstable); fetch only
  needed outputs from graphs; feature outputs bound directly to draft inputs through
  `tiiny_runtime` device buffers. The old session's shared scalar input aliasing was not
  carried into upstream `CraftSession.set_input` (which loops over physical aliases);
  re-add only if a host profile shows it matters.
- Keep sampling parameters in model config/runtime API, not hard-coded in the server;
  add tests for deterministic sampling, penalty/filter behavior, and prefix reuse.

## 5. Validation ladder (do not skip rungs)

1. **Torch Session** on the host: quantized SSFP simulation vs upstream/FP32 reference;
   check logits/argmax/cos at every fixture position.
2. **Golden/device check**: run compiled model on host emulator; check no unsupported
   primitives, no bank conflicts, `.asm.hu` signature; inspect port layouts.
3. **Real device**: install the package with `tiiny_runtime` (`WeightPackage` +
   `WeightManager`, `load_session`/`CraftSession`, or the low-level `Option(manager)` +
   `load`), run input, compare greedy tokens/logits to the llama.cpp oracle on the exact
   GGUF. Legacy environments may still use `tcim_lite`; upstream needs no
   `LD_LIBRARY_PATH`. Expect SSFP4 near-tie flips on deterministic tie gaps; judge
   correctness by argmax/logit tolerance and multi-prompt agreement.
4. **Performance stats**: measure prefill tokens/s and decode tok/s separately, report
   acceptance length, and use real prompts >=1K tokens for steady-state claims. Short
   prompts (e.g. "capital of France") can show 3-4x higher decode from high acceptance
   and are not representative of long agentic prompts.
5. **Memory/cleanup**: check DDR pool and lazy allocation; clean probe packages from
   host, container `/opt`, container output probes, and device `/data/tiiny-ops/<task>/`
   (device `/tmp` is 5 GB tmpfs; use `/data/tiiny-ops/.../probes` for packages). Never
   write outside `/data/tiiny-ops/<task>/` on the device.

## 6. Op / compiler surface: what is real and what is a dead end

Measured on XH2 (2 cores). Keep this table next to any future optimization attempt.

| Option / path | Result | Verdict |
|---|---|---|
| SSFP4 `PipelinedTe` (packed W4, `load_cmd dequant_precision=4`) | ~0.070-0.075 ms/3072² linear; destination WB/SM fill ~125-150 GB/s | **Use** (fastest) |
| `PipelinedTe` W8 pre-expanded (`pack_low_bits=False`, weight last dim 32) | ~5-20% slower on device (same destination bytes, 2x GM source) | Avoid unless accuracy requires |
| `PipelinedTe` `pq2_weight` 2-bit | 0.190 ms/op (~2.7x slower), one core, 16-bit activation, quality risk | No |
| `PipelinedTe` `paired_batch` / residual / inplace | no-op or extra load; no gain | No |
| Native `TeOp(is_int4_weight=True)` no zero point | `int4_to_wb` still dequant-expands; 2.5-3x slower | No |
| Native `TeOp` + `weight_zero_point` (via-SM primitive) | Real path, but 1.6-1.65x slower than PipelinedTe; 512x512 flat or rank4 online layout (`[1,co/64,ci/256,9216]`, zp `[1,co/64,4,4,288]`); 3072² splits into 2 co subgraphs; never command-lowered | No speed win |
| `FusedTeOp` int4 | rejects `weight_zero_point`; compiler rejects int4/layout | No |
| Custom HDPL / RVV int4 GEMV | Correct (~0.9999997 corr) but 0.583 ms all-32-hart (~0.365 incremental, ~0.26 no-reduction) vs TE 0.070 ms/linear; RVV unpack/convert/FMA throughput bound | No for GEMV; only possible for small non-GEMM / phase-aware kernels |
| `pack_low_bits` / int8 GM pre-expansion | destination-side int8 WB/SM fill is the wall; source reuse gives zero gain, doubling source bytes adds only ~10-20% | No |
| Compiler build options (`loop_layout=auto`, `subgraph_repeat_hint`, `flash_attention=1`, `llm_opt=False`, `ncore=1`, explicit `128C`/`4W32C`) | neutral ~0-2%, slower, or fails compile | Leave defaults (`ncore=2`, `flash_attention=2`, `llm_opt=True`) |
| Fused qkv/gate-up, graph TopK | slower than separate ops / host TopK | Keep separate + host TopK |
| Device-bound feature bridge, shared constants, prefix KV reuse | removes copy/host bottlenecks (~0.4-0.6 GB/s copy path) | Use |
| `final_load_bytes` "amplification" | accounting includes expanded/tiled load volume; actual GM weight read once per dequant load | Ignore metric; measure device time |
| DDR bandwidth profiler config | `enable_profile`/`analyze_ddr_bandwidth_usage` fails with `unexpected block port count` in Craft wrapper | Use `output.cpp` metrics/device timing instead |

The exposed XH2 op surface has no native packed-int4 TE destination operand: every working
TE path either expands to int8 in WB/SM (`PipelinedTe`, `int4_to_wb`) or runs the slower
via-SM primitive; XH3/YH1-only names (`low_bit_npack`, `sm_resident_te`,
`fp4_cascade_npack`, `int4_open_source_dequant`) are not available on XH2.

## 7. Next-model decision checklist

1. **Pick for decode throughput**: calculate active packed weight bytes per token
   (including logical loop repetitions and KV/attention share). A non-looped dense 3B
   halves streamed bytes vs Nanbeige's 22x2 logical layers; a sparse MoE with small active
   experts can cut active bytes further (but check expert load/attention/KV overhead and
   whether DFlash/MTP acceptance differs). Bigger vocab/head adds head bytes per token.
2. **Speculative decode**: verify that the model ships or can be trained with a draft/MTP
   whose block size and acceptance fit the target bucket; DFlash2 draft weights are small
   (~872M params, 5 layers) and only pay off while acceptance > ~1.3 tokens/step
   (target verify ~58 ms + draft block ~17-20 ms vs s1 ~60 ms/token). A real MTP head
   that predicts several tokens per target forward is a better bandwidth shape than a
   separate block diffusion draft when available.
3. **Buckets**: start with target prefill 256/64, verify 8, decode 1; draft ctx
   256/64/8, block 8. Add larger verify buckets only with a measured acceptance win that
   beats the extra compute/draft cost.
4. **Reuse order**: copy the nearest exporter and runtime, add GGUF conversion if needed,
   add DFlash/taps/shared KV only if the model has a draft; run the validation ladder;
   then benchmark on real 1K+ token prompts and report prefill, decode, acceptance, and
   memory.
5. **Do not spend time on** native-int4/PQ2/HDPL GEMV/compiler option hunting unless the
   hardware/vendor exposes a new packed destination operand; the measured ceiling on XH2
   is the SM/WB int8 fill path for the PipelinedTe schedule, and the levers are tokens
   per weight load, smaller active weights, or a new hardware datatype.

## 8. Long-context / shared-state porting checklist (learned from 2026 ports)

Apply these before declaring a long-context model ready:

1. **Test behavior at every context regime, not just token parity.** For models
   with dense→sparse attention transitions and multiple scan buckets, run a
   needle/retrieval or code-completion prompt in each regime, compare against
   the upstream/reference model (e.g. OpenRouter oracle) and against a
   forced-dense local run when possible. Matching tokens between two local
   implementations is not proof if both share the same runtime bug.
2. **Audit every shared device scalar/cache alias for every graph key.**
   `past_len`, `current_len`, shared cache handles, and alias pointers must be
   refreshed through the owning session for tagged variants (`*_4k`, `*_16k`,
   `*_64k`) as well as base decode keys. Add a small fake-session unit test
   asserting the owner port receives the value when dispatch switches keys.
3. **Drain and close transient sessions at bucket boundaries.** Large
   full-context/untagged graphs need contiguous scratch; a pool with enough
   total free memory can still fail `MemoryFragmented` if old bucket sessions
   fragment it. Wait for tail stages, close all transient prefill sessions,
   and verify both `pool_free` and `max_contiguous`. Test the first chunk just
   past each boundary, and use a quick session-open diagnostic instead of
   repeating a 20-minute prefill when debugging allocation layout.
4. **Make thinking-model output budget a default, not an afterthought.** Set
   `generate`, `generate_messages`, and OpenAI server defaults to the model's
   required thinking budget (typically 16K tokens). A 256-token smoke test can
   look like a model/graph failure when it only truncated reasoning. Assert
   generated tokens did not hit the cap before diagnosing numeric quality.
5. **Use proven prompts and external oracles.** Start with the model's own
   chat template and a simple single-fact probe at a small context. Compare a
   failing long prompt against the external reference model; if the reference
   passes, the problem is local. Keep an oracle cache to avoid repeated paid
   requests.
6. **Cache tests are part of correctness.** Verify full prompt-hit restore,
   partial-prefix continuation, LRU eviction, failed snapshot cleanup, and
   bit-identical cached vs fresh token output. Remember cache hits can hide a
   decode bug if both runs share the same stale state; re-test cache after
   runtime fixes.
7. **Measure steady-state vs install-peak memory.** Weight loading may mmap and
   stream the full weight file, making `ru_maxrss` tens of GB while steady RSS
   is small. Report both, and test container limits if the runtime runs inside
   one.
8. **Keep model-specific docs/plans isolated.** General engineering guides and
   the docs branch stay model-agnostic; put model pages, performance ledgers,
   and port-specific incident notes on the model branch so they can be pulled
   in when needed without polluting shared docs.
9. **Exact CPU kernels must be bit-exact and resource-aware.** For CPU
   expert/overflow kernels, compare float32 outputs against the reference on
   mixed batch sizes, keep worker affinity off little cores, and test that
   batching/reordering does not change per-row arithmetic.
10. **Remove dead draft/speculative paths from production and tests**, or keep
    compatibility parameters clearly marked as no-ops; dead graph families add
    build time, memory, and misleading documentation.
