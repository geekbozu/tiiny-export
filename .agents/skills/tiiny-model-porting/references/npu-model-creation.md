---
name: tiiny-npu-model-creation
description: Practical path for building an XH2 Craft/Tiiny HMM that matches an existing reference NPU stack using our own weights — build-option parity, graph recipes, hard-won anti-fake-bug rules, and disk cleanup.
---

# NPU model creation (match a reference stack with our weights)

We ship the **same `hmcc` v2.4.0 + `HMM0` container + `tiiny_runtime`** as the
official C/SDK stack (proof held locally at `.local-re/official_qwen4_hard_proof.md`).
Differences are **graph-build options and recipes**, not the compiler. Use our
checkpoint weights; copy their **layout/quant/build/ABI recipe**.

## 1. Start from the reference HMM, not from prose

- Dump reference `build_option`, `ports.json` / logical port names, constant
  descriptors (`element_byte_size`, `layout_encoding`, `byte_strides`,
  `layout_block_shape`), and per-graph timings on XH2 ASIC first.
- Match `tir.BuildOptions`: `subgraph_level=0`, `subgraph_repeat_hint=6`,
  `llm_opt=True`, `flash_attention=2`, `intrinsic_mode=True`, `cpp-v2`,
  `ncore=2`. Our `default_llm_build_options` defaulted `repeat_hint=num_layers`
  (40); use `6`. **`subgraph_level=2` or `repeat_hint=6` with
  `subgraph_level=2` segfaults HMCC `--tiling-flow`** — that is our option
  choice, not a compiler bug.
- Exception to `llm_opt=True`: sparse QSA buckets whose main KV
  must be logical FP16 (`select_kv` payload), which `llm_opt` auto-flips to INT8 on
  prefill — pin `llm_opt=False` there with matching explicit CacheSpecs; see
  [dynamic-sparse-attention.md](dynamic-sparse-attention.md) and the local-first
  preflight (`readhmm --input`) catch any drift.
- `moe_device_sharding='ep'`, `weightless_hmm=True`, logical in-HMM port names
  are the remaining build-option deltas; expose in `BuildOptions` when needed.

## 2. Known fake bugs — check these before blaming the compiler/quantizer

0. **Before claiming a compiler/IR feature gap, read the Python source and
   `tiiny_craft/docs/operator-reference.md`.** `tiiny_ir` and `tiiny_craft` are
   Python — `decode.axis=-1`, packing axes, and layout publication are explicit
   declarations (e.g. `Hmfp8Packing(axis=3)` for K, `axis=2` for V;
   `compiler.py` publishes `decode.axis` from `BfpCast`). Most 'gaps' are our
   config mismatch.
1. **Tap indexing:** read full vLLM/llama.cpp/SpecForge source first.
   `aux_hidden_state_layers` = `target_layer_id + 1` (`attn_input` = attention
   block input), final tap = `hc_mean` at boundary. Off-by-one gives 0% acceptance.
2. **Reference-driver parity:** conv `finish` takes `d_out`, not `d_in`; compare
   HMM parity with `load_session`/`run_named` (raw `set_input` skips transforms).
3. **Acceptance measurement:** compare draft position `i` to `next_tokens[i]`,
   not every draft against one future token (the latter faked a pos2..7 collapse).
4. **MoE M=1 vs M=8:** on random inputs the diff looks like a 1–2 ULP vendor bug;
   on 30,000 real hidden states M=1/M=8 are 100% bitwise exact. Any residual drift on
   real weights is cross-core FP16 reduction order (even T shards experts across the
   2 IPU cores differently per row) — batch rows wide and treat ≤1 ULP as expected;
   never hunt compiler bugs for it. The genuinely reproducible vendor bug is the
   multi-row causal FlashAttention row-1 drift — see
   [forensics/canonical-block-unification.md](forensics/canonical-block-unification.md).
5. **Host `lm_head`:** ~88 ms/draft on CPU; put `lm_head` + `topk` on NPU and
   avoid transferring `(B, K, 248320)` logits (~4 MiB) to host.
6. **Vector-op count != latency:** removing all 55 RVV mask ops from the draft
   HMM gave **0 ms**; weight bandwidth (1 GiB FP16 head) dominated. Match their
   W5/BFP8 layout encodings before fusing ops.
7. **Per-row state threading:** pass cache tensors (conv/state/PLE-conv/K/V)
   as **explicit operands** and thread them by name reassignment via
   `builder.call(..., outputs=(...))` inside a `for row in range(s)`; bind stages
   with `layer_ports=None`. Implicit shared `layer_ports` make every row see
   the same cache (`ROW0==ROW1`, wrong logits) — that is a graph bug, not a
   missing compiler feature. 4-layer real-weight proof: 0.0 exact vs sequential
   decode (`craft/verify_graph.py`, `Qwen4MoeAttention.forward_core(return_cache=True)`).
8. **State/rewind:** fixed-shape `verify_s8` cannot accept <8 tokens
   (`got 8192, expected 32768`); CPU KV snapshot/restore costs 10–23 s/call.
   Use weightless `commit_k` scratch-to-cache graphs + zero-copy
   `configure_state`/`set_dev_input` (3.5× vs host recurrent copies).
9. **Mask semantics:** base prefix `< anchor_pos`, own non-causal block,
   `-inf` via `MaskedAdd` saturation; pass `anchor_mask` as a host tensor
   rather than generating `arange`/`where` in-graph.
10. **Verify-vs-decode batched small projections:** in NemoChonk, batched M=3
    `w_beta` / `w_decay` / `log_decay` had a 1-ULP layout difference vs
    single-token decode that flipped argmax around token 40. Run those small
    GDP projections per row with decode geometry; q/k/v/wo stay batched.
    Require a 50/50 seed sweep = 0.0 and exact plain-vs-verify token parity.

## 3. Validate in strict order (ASIC-first, known-good suite)

1. `craft.Session` on real captured state → 1-layer / full-graph parity.
2. Compile + pack with reference build options, check `ports.json` / bindings.
3. Measure latency on XH2 ASIC; end-to-end with the project's own runner
   (Speed-Bench `--concurrency 1`, server serializes requests) against the
   known-good baseline before claiming any speedup.
4. Exact rollback: keep the known-good decode path intact in every test runtime;
   only switch paths via config, never edit manifests by hand.

## 3b. External-stage TE kernels (verified)

See [`references/external-stage-pipelined-te.md`](forensics/external-stage-pipelined-te.md) for a
verified `tir.ExternalStage` kernel that enters the real `xh2.pipelined_te` TE
engine with runtime-packed weights (Qwen4 `in_proj_a` 2048->32, SSFP4). It is
bit-identical to the normal HMCC-built HMM on XH2 and shows the exact bundle ABI,
slot patching, and `hdplc++` relink recipe.

## 3c. NemoChonk / Mistral 5 Nano lessons (Roofline v3)

Source notes: [`maci0/tiinyos-linux/docs/mistral5.md`](https://github.com/maci0/tiinyos-linux/blob/main/docs/mistral5.md).
NemoChonk 95B-A7B = Mistral 5 Nano: `5.954B` active matmuls and 1M context.
These are the reusable rules from getting it to deployable speed:

1. **Measure the roofline before choosing precision/placement.** Sustained
   ceilings on `LQ50-48GB` at `1400 MHz`: NPU W8A8 ~126 GB/s, NPU W4A8 SSFP4
   ~101.5 GB/s (2-way head split), host 8 big cores MXFP4 ~37.5 GB/s, PCIe only
   ~6–7 GB/s. Keep hot weights in NPU DDR and cold/overflow experts in host RAM;
   never stream weights per token. Budget compile resources up front (~140 GiB
   disk for ~55 GiB checkpoint + ~53 GiB output, ~16 GiB host RAM with
   `--pack-jobs 1`; `--segments` for parallel subset builds).
2. **Memory split + graph segmentation is part of the design.** Roofline v3
   fits 1M context in 61 graphs: five balanced `seg_0..4` supergraphs plus
   `seg_tail`; W4A8 SSFP4 for GDP/FFN/shared/head/DFlash (`clamped_relu2(16.0)`
   LUT), W8A8 for DSA/router/latent, INT8 KV/indexer, FP16 embeddings. Host RAM
   holds blocks 36–37 native packed OCP MXFP4 experts (`3.19 GiB`), embeddings,
   codebooks, and long-context caches. Avoid monolithic graphs: >8-block prefix
   graphs ran 40–45% slower than the sum of isolated blocks; chunk verify
   graphs and balance segments.
3. **Odd-vs-even T MoE sharding cliff.** Even verify T (2/4/6/8) shards tokens
   into the slower `moe_loop`; odd T (1/3/7) replicates TopK and weight-shards
   the MoE loop across both IPU cores. Prefer odd verify buckets (`3`/`7`), not
   2/4/8, and split large heads 2-way.
4. **Fix barriers and state traffic, not only op count.** Fuse GDP projections
   into W4, keep `qkv_hist` contiguous, use hardware LUT activations, precompute
   `-exp(A_log)`, and use native `RMSNorm(64)` (NemoChonk: 160 -> 128 barriers);
   keep `o_norm` post-norm for accuracy. Replace host state de-tiling with
   weightless `DynamicSlice` commit graphs (`weights.bin = 0 B`), one per segment
   rather than one giant graph.
5. **Keep tiny scalar work off NPU/RVV and overlap CPU offload.** Reuse an
   existing head slice (`HeadSplit2.h0`) instead of adding a draft head; NPU
   `TopK(32)` over 64K vocab took ~15 ms, while an 8-big-core NEON Viterbi
   selector took ~0.53–0.64 ms. Use a GIL-free C async pool (7 pinned big cores +
   main, delayed DVFS pre-wake) for CPU MXFP4 experts, dedupe experts across
   verify tokens, and keep NEON quantize/select/commit glue tiny.
6. **Speculative decode is workload-dependent.** Fixed widths lose on low
   acceptance prose/needle; route `{3,7}` adaptively and compare against plain
   T=1 on a code/needle/math/prose matrix using min/p50 and exact token parity.
   On-device DSA switching above 2K has a one-time graph load cost (~459 ms);
   measure it instead of assuming sparse mode is free.

## 4. Cleanup discipline (non-negotiable)

`export_bundle` writes a full `*_work` compile cache (35 GB) and `*_out` weights
(18 GB) per run. **Delete `*_work` immediately after pack succeeds**, keep at
most one `*_out` bundle, and remove obsolete device runtimes before starting the
next export. Never delete a `*_work` directory while an export job is running.
