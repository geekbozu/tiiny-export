# Nanbeige4.3-3B (+ DFlash2 draft) on XH2 — design intent

Status: draft for approval. No code yet.

## What we are doing and why

First real target for the XH2 NPU work: get **Nanbeige4.3-3B** exporting, running and
verifiably correct on the device, with **Nanbeige4.3-3B-Dflash2** as the follow-on draft
component. It is small (3B, looped 22x2), has a published DFlash2 draft (the spec-decode
mechanism we want before touching Qwen4), and its weights ship as GGUF so the whole
`GGUF -> dequantize -> SSFP4` path gets exercised once, on a model small enough to iterate.

Oracle consistency is the point of the exercise: the input is **Q4_K_M GGUF** for both
sides (base and draft). The reference oracle is **llama.cpp CPU on the exact same GGUF**;
the NPU package is exported from the dequantized same file. If they disagree, the export
is wrong. No BF16-vs-Q4 comparisons in the acceptance loop.

## Inputs

- `models/gguf/Nanbeige4.3-3B-Q4_K_M.gguf` (official, 2.79 GB)
- `models/gguf/Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf` (official, 0.51 GB)
- Tokenizer/config files from `Nanbeige/Nanbeige4.3-3B` HF (tiny: config.json,
  tokenizer.json, tokenizer.model, tokenizer_config.json, special_tokens_map.json,
  added_tokens.json, generation_config.json) into `models/nanbeige-hf/` — the runtime reads
  the standard HF tokenizer layout; the GGUF carries the same vocab in metadata.

## Phase 0 — oracle and fixture (in the build container)

1. Build llama.cpp CPU in the container (`cmake`, already installed). Small harness (C++ or
   `llama-cpp-python`) that loads the Q4_K_M GGUF and writes per-position top-k logits for
   a fixed prompt (`research/oracle/`), plus greedy generation for token agreement.
2. Record the reference outputs as a fixture (prompt ids, logits at chosen positions, 64
   greedy tokens). Every later step is compared against this, not against a re-derived one.
3. Inspect the GGUF: tensor names, quant types, layer count (does llama.cpp unroll the
   2 loops into 44 blocks or keep 22 with a loop?), metadata (rope_theta, etc.).

## Phase 1 — GGUF weight source + `nanbeige4_3_3b` exporter

**Architecture facts** (from `modeling_nanbeige.py`):
- 22 physical layers x `num_loops=2` = 44 logical layers; `self.norm` (RMSNorm) is applied
  after loop 1's layer 21 and again after loop 2's layer 21; KV is per logical layer.
- Llama-style attention, GQA 48/8, head_dim 128, no q/k norm, no bias, RoPE theta 1.2e8.
- SwiGLU, RMSNorm eps 1e-5, hidden 3072, intermediate 10752, vocab 166144, untied lm_head.

**Exporter** `tiiny_export/exporters/llm/nanbeige/` (model_type `nanbeige4_3_3b`), copied
shape from `llm/qwen3/`: `specs.py`, `exporter.py`, `craft/{specs,export,graph,model,weights}.py`.
- `NanbeigeModel` declares 44 logical `DecoderLayer`s that carry their own KV port; layer
  i and i+22 bind the *same* checkpoint tensors (`CheckpointBinding(..., absolute=True)`);
  a shared final-RMSNorm module runs after logical 21 and 43 (same weights).
- No q/k norm; everything else is the qwen3 block.
- `context_length` for the first pass: 8192 (compile time / cache size), buckets (256, 1);
  raise once the loop works.
- Assert the 64/32 alignment checks pass (they do: all dims already checked).
- **Open item**: confirm `tir.export_package` dedupes the 44->22 shared weights in
  `weights.bin`; if not, dedupe via content-addressed weights or accept the 2x and revisit.

**GGUF front-end** (the feature we keep):
- `tiiny_export/exporters/common/gguf_weights.py` (or `core/gguf.py`): read GGUF metadata and
  tensors with the `gguf` package, dequantize any GGML quant type to FP16, map GGUF names
  (`blk.N.attn_q.weight` ...) to the logical checkpoint names.
- Option A (chosen): a conversion step producing a standard FP16 safetensors checkpoint
  dir + HF tokenizer (`tiiny-export convert-gguf ...`), so `CraftWeightResolver`, the
  runtime, and every existing exporter work unchanged. Option B (a resolver backend that
  reads GGUF directly) is deferred until a second consumer needs it.
- Quantization stays the default SSFP4 (`--int8` available), per-projection groups kept
  as the existing `attention` / `ffn` knobs; mixed W8/W4 recipes are a later experiment.

**Acceptance for this phase**: package exports; Craft Torch `Session` (container) matches
the oracle's logits for the same prompt within FP16 tolerance (argmax + top-k agreement at
all fixture positions); then the same package runs on the device through
`tiiny_example.llm.common.demo` and its greedy tokens match the oracle.

## Phase 2 — DFlash2 draft (after the target is verified)

**Reference read** (`research/sglang/dflash.py`, `dflash_worker_v2.py`, `dflash_info_v2.py`):
- Draft backbone: 5 full-attention layers (Qwen3-ish: q/k RMSNorm present, GQA 48/8,
  head_dim 128), input = target embedding of the block tokens, plus per-token context
  projected by `fc` from the concatenated target hiddens at layers [1, 10, 22, 32, 40]
  ([N, 5*3072] -> [N, 3072]) followed by `hidden_norm`; context K/V are written into the
  draft KV cache per layer; final `norm`.
- Each layer wraps attention and MLP in a **grouped dynamic depthwise conv**
  (`conv_kernel_size 2`, `conv_group_size 16`): `kernel_projection` [hidden -> 2*taps*num_groups]
  produces per-token coefficients; `base_kernel` is a learned [2, taps, hidden] (init diag 1);
  causal within the block (position < tap masked) — both on the sublayer input and output.
- Block diffusion: block_size 8 = 1 verified anchor + 7 slots initialised to
  `mask_token_id 166143`; the draft predicts all 8 positions in one forward.
- `CandidateSelector` (DFlash2): top_k=16 candidates per slot from the target lm_head
  (`candidate_topk`), scored by unary logit + `<predecessor_codebook[pred] * hidden_proj(h), successor_codebook[c]>`
  (`selector_rank 256`), walked into one draft path with per-step q for speculative sampling.
  Codebooks are [166144, 256] Q8_0 files in the shipped device package.
- Verify: target forward on anchor + drafted tokens (needs a **multi-token target bucket**
  and KV accept/rollback), accept the matching prefix by the usual speculative sampling
  rule; draft KV cache is rebuilt from target context at the next step (ring buffer in the
  shipped runtime: `ring_capacity 2048`, `sliding_window 2048`).
- All weights live in the draft safetensors/GGUF (`fc.weight`, `hidden_norm.weight`,
  `layers.N.*`, `norm.weight`, `candidate_selector.predecessor/successor_codebook`,
  `candidate_selector.hidden_projection.weight`, `base_kernel`, `kernel_projection`).

**Deliverable order**: draft forward in PyTorch against the oracle's own draft (SGLang
reference or a small reimplementation checked against the GGUF) -> Craft graph for the
draft block -> target multi-token verify bucket + host verify loop (accept/rollback on
`past_seq_length`, draft KV rebuild) -> measure acceptance length and decode tok/s vs
non-speculative.

## Out of scope for now

- Phase-aware thinking sampler (host-side, separate; can land on top of the `tiiny_example`
  loop at any time).
- Qwen4 / n-gram lookup draft.
- Per-layer mixed precision recipes (the INT4 repo's W8 list is noted in the skill for later).

## Open questions / risks

1. Does the GGUF unroll the loop (44 blocks) or keep 22? Changes the front-end mapping.
2. Shared-weight dedup in `weights.bin` (2x size if absent).
3. Compile time / memory for a 44-layer, context 8192 graph; if HMCC struggles, split the
   two loops into two chained graphs (same weights, separate KV halves) — also a natural
   segmentation.
4. What llama.cpp does with `num_loops` at runtime (its graph has 22 blocks x 2 loop
   passes?) — the oracle harness will show it.
5. Context target: 8192 first; device card has ~49 GiB, KV at 44 layers x 8192 x 8 kv x 128
   x 2 B = ~0.7 GB, so RAM is not the limit, compile is.
