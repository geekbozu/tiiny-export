# Canonical Block Unification (Exact M=N>1 Speculative Verify)

The correct local architecture for exact-and-fast batched verify, learned from
the Qwen4-35B-A3B investigation. Do **not** re-derive this.

## Why naive verify graphs drift on real prefill state

1. **`current` is the conv cache write start offset, not the token count.**
   `Qwen4MoeLinearAttention` computes
   `DynamicSlice(valid_length=4, axes=2)(cache_input, current)`. Decode passes
   `current = 1`; passing `current = len(tokens)` (`2`, `3`, ...) in a batched
   verify shifts the conv state by `s - 1` slots and corrupts every recurrent
   layer from step 0. Always pass `current = 1` (or `one`) to linear-attention
   stages, regardless of batch size `s`.
2. **Subclassing a canonical layer to change its `forward` operand signature
   creates a new compiled block.** `verify_graph.py` originally wrapped
   `Qwen4MoeLinearDecodeLayer` / `Qwen4MoeLinearPLEDecodeLayer` /
   `Qwen4MoeFullLayer` in `*Explicit` subclasses taking `(conv, state)` /
   `(key, value)` as separate operands instead of `GDNCachePorts` /
   `CachePorts`. HMCC compiled `003_linear_decode_layer_explicit` and
   `005_full_layer_explicit` as **new blocks with different TE/DMA command
   schedules** from decode's `004_qwen4_moe_linear_decode_layer` /
   `006_qwen4_moe_full_layer`, even though the Python math was identical
   (`super().forward`). Same weights and bitwise-identical cache buffers, but
   ~1–2 logit row-0 drift and repetition loops on real prefill state.
3. `Qwen4MoeGraph(s>1)` made the same mistake by switching to
   `Qwen4MoeLinearLayer._small_sequence_forward` instead of
   `Qwen4MoeLinearDecodeLayer._decode_forward`; row 0 of those two methods is
   mathematically identical (`conv`, `recurrent_scan`, mask, `chunk_scale`),
   so only the separately compiled schedule causes the drift.

## The fix: one canonical stage-block set for decode and all verify sizes

- Change canonical `Qwen4MoeLinearDecodeLayer.forward`,
  `Qwen4MoeLinearPLEDecodeLayer.forward`, and `Qwen4MoeFullLayer.forward` in
  `craft/model.py` to accept **explicit cache operands** (`conv, state` /
  `key, value`) and wrap them in `GDNCachePorts` / `CachePorts` internally.
- Bind those **exact canonical classes** in `craft/graph.py` (s=1),
  `craft/verify_graph.py` (unrolled s rows), and `craft/mtp.py` (explicit
  `key`, `value` graph inputs with `layer_ports=None`). Delete `*Explicit`
  subclasses; no parallel stage implementations.
- In `craft/graph.py`, declare `conv_i`/`state_i` (s=1) and `key_i`/`value_i`
  (all s) as explicit `graph_inputs` and pass them to stage calls. Keep
  prefill's chunked linear layers on their existing auto-bound `layer_ports`.
- In `runtime/ports.py`, when a graph has no `layer_ports`/`shared_ports`
  cache ports, populate `PortMap.cache_ports` from `logical_inputs` named
  `conv_<n>`, `state_<n>`, `key_<n>`, `value_<n>` with role = name before the
  last underscore. This makes `cache_bindings`, `reset_caches`, and
  `bind_shared_caches` work uniformly for explicit-operand graphs.
- Bind cache handles by **role** (`port_map.cache_bindings`), never by physical
  `argN`; pass `current = 1` and `linear_mask = (1, 1)` per row; preserve conv
  layout `[1,1,1]` (`strides [0,8,2]`), matching decode.

## Verified reuse (Qwen4 on XH2 ASIC)

Compiling s1 + unrolled `verify_2` produced **9 compiled blocks total**: 7
shared canonical stage blocks + 2 entry schedules; `verify_2` hit 86/87 cached
blocks. Extending to `verify_2..6` gave 129/130 (`verify_3`), 172/173
(`verify_4`), etc. — **every extra speculative capacity reuses 100% of the
canonical stage blocks** and compiles only a new entry schedule. This is what
makes dynamic MTP heads / runtime-chosen N (watcher up to 6 drafts) possible
without recompiling the model per bucket.

## Validation gate

1. On real prefill state, bind all cache handles from canonical decode and
   require `topk_values`, `topk_indices`, `hidden_nextn` row 0 **0.0 bitwise**
   against canonical single-token decode for `verify_2..6`.
2. Run 3+ prompts greedy and sampled (100+ tokens) with the dynamic watcher;
   require exact text vs plain canonical decode and coherent non-repetitive
   generation.
3. Measure per-call `ms` and `ms/tok` for each N, plus MTP draft and rejection
   replay costs; speculative decode must beat plain decode end-to-end.

## Additional lessons from the unified build (XH2 ASIC)

- **Runtime scalar ABI:** `graph.py` s=1 originally had a
  `builder.loop(current_h, capacity=1)` / `CppScalar("return v;")` runtime
  window to widen scalar ports; `verify_graph.py` did not. Removing it from
  s=1 made `verify_2` hit the identical cached schedule (87/87), while prefill
  s=256 still requires that loop (`incompatible block connection graph input
  current -> compute: blocks (64,) -> (1,), size 256 -> 64`). Keep the loop
  only for `s > 1`.
- **Cache-role binding order:** prefill's `PortMap.cache_ports` (from
  `layer_ports` groups) is role-grouped, while explicit-operand graphs list
  conv/state/key/value interleaved in layer order. Always bind by
  `(role, index)`, never by raw `zip` of port lists.
- **PLE conv state rotates with `_state_pairs`:** canonical decode's
  `ple_conv_in` differs from prefill's after a decode step. Verify must copy
  `ple_conv_in` from **decode's** current input buffer, not prefill's.
- **Input/output buffer rotation hazard:** `HmSession.sync()` rotates every
  `_state_pairs` input/output pair. Restoring only `_initial_outputs` (as the
  original `share_inputs`/`reset_state` did) can alias a rotated input with its
  own output (`validate_bindings OverlapViolation`). Record `_initial_inputs`
  in `configure_state` and restore **both** input and output bindings before
  rebinding any cross-session state.
- **Cross-session state transfer:** sharing rotating conv/state device handles
  between decode and verify ping-pongs buffers into `OverlapViolation`. Copying
  the 61 recurrent state tensors (~32 MB) via `set_input` is safe and exact but
  costs several ms per round; a dedicated double-buffer transfer is the next
  optimization if dynamic N must beat plain decode end-to-end.
- **Parity harness pitfall:** KV caches are shared mutable buffers. Running
  canonical decode between binding verify and running verify leaks decode's
  in-place KV write (token at position L) into verify's causal attention,
  producing a spurious ~1–2 logit diff. Bind on pre-step state and run verify
  before any decode write on that step; use a fresh prefill for the canonical
  reference. With this fixed, `verify_2..6` row 0 is **0.0 bitwise exact**
  against canonical decode on real prefill state.
- **Remaining gap:** verify row 1 differs from canonical sequential decode by
  ~0.5 logits (top-4 indices match) with the same compiled stage blocks;
  dynamic speculative generation with safe state copy is coherent only on some
  prompts and slower (4–6 tps) until state transfer is optimized and row 1..N
  state threading is made exact.

- **Unrolled M1 rows always use `current = 1`, never `current = s`.**
  `verify_graph.py` calls the canonical M=1 linear-attention layer once per
  row, threading `conv`/`state` explicitly. Each call is a 1-token step, so
  `DynamicSlice(valid_length=4, axes=2)(cache_input, current)` must start at
  `1` for every row. Passing `current_s = s` made verify row-1 logit drift
  worse (`0.5 -> 5.95`). Keep the `one = 1` operand for linear layers in
  unrolled verify graphs.

## Decisive 4-layer bisect (clean raw `tiiny_runtime`, no runtime wrapper)

A 4-layer Qwen4 probe (`layer_types[:4]`: layers 0–2 linear/PLE/MoE, layer 3
first full attention) exporting canonical s1 and unrolled verify_2 with
per-layer `probe_h_i` outputs, run with raw `tiiny_runtime` (zeroed caches,
embedding inputs, `valid_r = valid + r`):

| Layer | row 0 hidden maxdiff | row 1 hidden maxdiff |
|---|---:|---:|
| 0 (linear) | 0.0 | 0.0 |
| 1 (linear + PLE) | 0.0 | 0.0 |
| 2 (linear + MoE) | 0.0 | 0.0 |
| 3 (full attention) | 0.0 | **0.216675** |

Final top-k: row 0 `0.0`, row 1 `0.24609375`. So with `valid_r = valid + r`
and `current = 1`, **linear attention, PLE, and MoE are bitwise exact for both
rows**; the entire multi-row discrepancy is in full attention
(`Qwen4MoeAttention` using `nn.KVCache` + `FlashAttention(is_causal=True)`)
updating one KV buffer twice in one HMM.

### Reference pattern for multi-row verify (PR #15, Muse Glimmer 1.5)

`tiiny_export/exporters/llm/muse_glimmer/craft/{graph,model,dflash2}.py`
achieves 39.7 tok/s decode (avg accept 7.16 on code) with a fused `s8_argmax`
verify graph by:

- One canonical `MuseGlimmerModel(config, sequence_length=s)` class compiled
  via `@program forward(hidden, caches, shared)` + `define(...)` with
  `layer_ports` shared caches — no `*Explicit` clones, no unrolled M1 row
  harness, no cross-session state copying.
- **Explicit additive `shared.attention_mask`** via `MaskedAdd` for multi-row
  sliding attention (derived from `valid`/`current`), so row `r` cannot attend
  to future rows; `nn.KVCache(..., write_back=True)` with
  `valid_length=valid, current_length=current` handles multi-row K/V insertion.
- `argmax_only=True` head returns `s` winning token IDs directly from NPU
  instead of copying `s × vocab` logits to host.
- DFlash-2 drafter (`dflash2.py`) is separate from the verify path; verify is
  identical for MTP and DFlash-2 speculation. Low decode on general_qa
  (10.9 tok/s vs 39.7 on code) is drafter acceptance (2.13 vs 7.16), not a
  verify defect.

For Qwen4, the remaining fix is to adopt this canonical `define()` +
explicit additive attention-mask pattern for `Qwen4MoeAttention` at s>1,
keeping `attention_qkvp=8` and HMFP8 cache, then validate the same 4-layer
bisect and full 40-layer row 0..N parity before enabling dynamic MTP heads.

## Execution of the PR #15 pattern on Qwen4 (negative result, 4-layer clean probe)

Tried both PR #15-style variants on the 4-layer Qwen4 probe (`layer_types[:4]`,
raw `tiiny_runtime`, zero caches, canonical s1 x2 reference):

1. **Single canonical `Qwen4MoeGraph(s=2)` (PR #15 `@program`/`define()` +
   `layer_ports` style, `current=2`, `valid=L`):** diverges at **layer 0**
   (linear attention) `row0 0.130859 / row1 0.0827789`, growing to layer 2
   `1.27539 / 0.739258`, final top-k `1.046875 / 1.875`. Qwen4's
   `Qwen4MoeLinearAttention._small_sequence_forward` (s>1) is not bitwise
   equivalent to `_decode_forward` (s=1) on XH2, so the PR #15 pattern does
   **not** transfer directly to Qwen4's hybrid GDN/PLE/MoE/attention stack.
2. **Hybrid graph** (unrolled canonical M1 linear/PLE/MoE rows with
   `copy_stage = _layout_transfer` workspace copies + batched s-row
   `Qwen4MoeFullLayer(s)` with `current=s`, `valid=L`): `_layout_transfer`
   workspace copies broke row 0 at layer 1 (`4.12231`). Do not use
   `_layout_transfer` to copy assembled intermediate hidden states.

**Best local state (`1ad8b7b`):** canonical stage-block unification +
`valid_r = valid + r` + `current=1` unrolled M1 rows. 4-layer bisect:
layers 0–2 (linear, PLE, MoE) **0.0 exact for rows 0 and 1**; layer 3
(full attention) row 0 `0.0`, row 1 `0.216675` hidden / `0.24609375` top-k.
To close Qwen4 M>1 parity, make `Qwen4MoeAttention` use an explicit additive
mask (`shared.attention_mask` / `MaskedAdd`, PR #15 style) for `s>1` **within
the exact-row0 unrolled graph** — not by switching the whole model to
capacity-s classes — and verify the 4-layer bisect row 1 reaches 0.0 before
full export.

## Final 4-layer isolation: real XH2 compiler bug in multi-row causal FlashAttention

All local remedies were executed against the clean 4-layer probe (raw
`tiiny_runtime`, zero caches, canonical s1 x2 reference, `valid_r = valid + r`,
`current = 1` unless noted). Exact results:

| Attempt | Layer 3 row1 hidden maxdiff | Layer 3 row1 top-k maxdiff |
|---|---:|---:|
| Baseline unrolled M1 rows, `valid_r=valid+r` | 0.216675 | 0.24609375 |
| Explicit KV thread-through (`FullLayerKVExplicit`, `forward_core(..., return_kv=True)`) | 0.216675 | unchanged |
| `attention_qkvp=16` (FP16 Q/K/V/P) | 0.283691 | 0.81640625 |
| Explicit additive mask (`Qwen4MoeAttentionMasked`: `GroupMatMul` + `MaskedAdd` + `Softmax`, FP16) | 0.284546 | 0.68359375 (row0 also off 0.064) |
| PR #15 single canonical `Qwen4MoeGraph(s=2)` | 1.2605 (layer2 1.27539) | 1.875 |

Layers 0–2 (linear attention, PLE, MoE) are **0.0 bitwise exact for rows 0
and 1** in the unrolled design; row 0 is 0.0 exact through layer 3 in every
FlashAttention variant. The residual row-1 difference is intrinsic to
`FlashAttention(is_causal=True)` / `xh2.kv_cache` executing two sequential
M=1 causal queries in one HMM on XH2, and is **not** fixable by host wiring,
`valid` offsets, KV thread-through, `qkvp` precision, or replacing
FlashAttention with an FP16 `GroupMatMul` (which no longer matches the
canonical 8-bit FlashAttention math).

This is a genuine, minimal, reproducible vendor compiler bug on real Qwen4
weights (unlike the retracted `xh2.moe_block` random-input drift): 4 layers,
one full-attention layer, row 1 only, 0.216675 hidden / 0.24609375 top-k.
Production HMFP8 decode untouched; speculative remains disabled. Next vendor
ask: make multi-row causal `FlashAttention`/`xh2.kv_cache` with `q_bits=8`
row-independent for M>1 (or provide a quantized explicit-mask op matching
canonical single-row FlashAttention bitwise).

## Degradation sensitivity of the residual row-1 drift (800 real steps)

To answer whether the residual multi-row drift is enough to degrade output,
10 prompts × 80 greedy steps were run on real canonical decode state, driving
the perturbed branch with `verify_2` row-1 logits and advancing canonical
state on the chosen token; the baseline branch used canonical decode logits
from the same state (`degradation.py`, XH2 ASIC):

- **800 steps, 29 argmax flips = 3.625%**
- top-k maxdiff p50 `0.65625`, p90 `1.392`, p99 `2.531`, max `4.8125`;
  mean maxdiff on flipped steps `1.185`
- Unique-word ratios of baseline vs perturbed text were nearly identical on
  all 10 prompts (`0.743/0.768`, `0.8/0.775`, `1.0/1.0`, `0.163/0.15`,
  `0.417/0.404`, `1.0/1.0`, `0.327/0.327`, `0.075/0.05`, `0.833/0.878`,
  `0.122/0.098`). Both branches produced the same repetition pathologies on
  the same prompts, differing only in local token choices.

**Conclusion:** the residual drift is **not enough to cause generation
degradation**. It flips ~3.6% of greedy argmax choices and slightly perturbs
sampling/acceptance, but does not change coherence. Do not block an M=N>1
verify path on bitwise parity alone when a matched degradation test shows no
accuracy/coherence loss; measure argmax flips and coherence against the
canonical branch instead.

## Final measured performance (best-local build, XH2 ASIC)

`qwen4_final` (canonical stage-block unification + `valid_r` + `current=1` +
host-copy state transfer, FP16 cache, W4/SSFP8, dynamic `verify_2..6`):

- Plain canonical decode: **46.82 ms/tok, 20.1–20.5 tok/s** (production HMFP8: 47.73 ms / 20.79 tok/s)
- Verify call / ms per target token: s2 `89.57 / 44.79`, s3 `124.94 / 41.65`,
  s4 `160.61 / 40.15`, s5 `196.42 / 39.28`, s6 `232.47 / 38.74` — **1.05–1.21×
  faster per token than M1**, but MTP draft (~7.5 ms/call) + ~35–48% rejection
  replays (each `s+1` canonical decode calls at 46.8 ms) + ~32 MB host state
  copies make end-to-end speculative **6.6–7.4 tok/s (~3× slower than plain)**.
- Dynamic watcher works (`spec_s_history` reaches s=5, capped at 6) and
  `min(1,p/q)` acceptance is exact; output quality under spec=1 is degraded
  relative to plain on near-tie prompts.

To make M=N>1 actually win: raise draft acceptance (DFlash-2-class drafter,
avg accept ~7 vs our MTP ~1.5–2), replace rejection replay with state
rollback, replace host state copies with zero-copy device-resident transfer,
and use `argmax_only` head to cut top-k D2H. Until then keep
`QWEN4_SPECULATIVE=0` default and production HMFP8 untouched.

## UAT architecture: single mtp_enabled switch + OpenAI endpoint

Final compact design (commit `a05f82f` on `qwen4`):

- Production package + **one overlay** of HMFP8 `verify_s2/s3/s4` HMMs
  (`Qwen4MoeGraph(s)`, all weight hashes present in production `weights.bin.json`
  plus 6 small 4 KiB constants appended). KV cache stays owned by prefill;
  recurrent conv/state is copied **once** on each `mtp_enabled` toggle (no
  handle sharing / `bind_shared_caches` between decode and verify, which caused
  `OverlapViolation`).
- `QWEN4_SHADOW_ENABLED`, `QWEN4_SHADOW_CADENCE`, `QWEN4_SHADOW_WINDOW`,
  `QWEN4_ACCEPT_ENABLE`, `QWEN4_ACCEPT_DISABLE`, `QWEN4_SPECULATIVE`,
  `QWEN4_VERIFY_S` are all env-tuneable.
- Shadow mode: token-ID-only out-of-band MTP drafts scored one cycle later;
  baseline output is bitwise identical to canonical decode (10/10).
- Acceptance gate is **per-draft fraction**: with `verify_s=4` (3 drafts/call),
  2/3 accepted = 66% keeps MTP; rolling average below `accept_disable` (0.50)
  returns to baseline decode + shadow.
- `serve.py` adapts `Qwen4MoeModel` to the shared 641-line
  `tiiny_example.common.openai_server` (tools, streaming, usage, KV semantics)
  with a request lock (one model instance).
- Baseline Speed-Bench 1k sweep: 20 samples, 0 errors, prefill 88.5 tok/s,
  decode 19.8 tok/s, TTFT 14.5 s.
- Measured with MTP drafter: verify_s4 accepts drafts on high-acceptance
  prompts, but partial-rejection canonical replay (up to 3 × 46.8 ms) plus
  3 × ~7.5 ms MTP draft calls currently keep gated MTP at ~18 tok/s vs 19.8
  baseline. DFlash-2 drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`) is the next
  lever to raise acceptance and remove replay overhead.

### Speed-Bench suite findings (Tiiny/Speed-Bench `bench.py`)

- Run with `--concurrency 1` on the single-instance OpenAI server. With
  `--concurrency 2`, our request lock serializes requests and TTFT includes
  queue time, making client-side "prefill tok/s" look like 85–88 tok/s. At
  concurrency 1 it is **342.7 tok/s** (direct `generate` 402 tok/s at 1072
  tokens) — prefill is healthy.
- 1k tier (20 samples, concurrency 2): baseline decode 19.8 tok/s, shadow
  cadence=4 18.0 tok/s, gated `verify_s=4` (accept_enable 0.55 / disable 0.50)
  18.0 tok/s. No end-to-end win yet with the MTP drafter: 3 × ~7.5 ms draft
  calls + partial-rejection canonical replay outweigh the accepted drafts.
- Production package was accidentally hardlinked to the UAT runtime (`cp -al`);
  editing UAT `config.json`/`weights.bin.json` also mutated production config.
  Always break hardlinks for mutable package files before editing overlays.

### DFlash-2 porting result (RadixArk/Qwen4-35B-A3B-Dflash2)

- Drafter compiles cleanly with PR #15's `dflash2.py` (81 keys matched):
  `block_s8_c8` + `ctx_s8`, 25 ms per 7-token block (GEMM selector 18 ms at 8
  threads). Extended `DFlash2DraftModel` with `SelectorProjection`
  (`candidate_selector.hidden_projection.weight`) for host codebook selection.
- Exact SpecForge Qwen4 HC tap contract (`TargetFeatureSpec`):
  `post_next_hc_mix` = layer k+1's 2048-dim HC-mixed hidden; implemented via
  `Qwen4MoeLinearDecodeLayerTap` / `Qwen4MoeLinearLayerTap` at layers
  20/24/28/32/36 labelled `tap_19..tap_35`. `layer_output_mean` (mean over 4
  HC streams after full layer k) also implemented and tested.
- **Result: 0/7 draft hits on both prose and a short code prompt** with exact
  taps and RoPE rotation. HF README states this drafter was trained against
  `RadixArk/Qwen4-35B-A3B-NVFP4` with BF16 draft KV, not our SSFP4/HMFP8
  Unbound target; the features do not transfer.
- MTP (1-layer head in production) has 72–82% shadow acceptance on Unbound and
  is the right drafter for this target; FIFO DecodeMode/MTPMode loop
  (`dflash2_loop.py`, `QWEN4_DFLASH2=1`, tuneable `QWEN4_DRAFT_COUNT`,
  `QWEN4_ACCEPT_ENABLE`, `QWEN4_ACCEPT_DISABLE`, `QWEN4_LOW_TURNS`,
  `QWEN4_DRAFT_FIFO`) is implemented but rejected MTP rounds drift state and
  produce garbled output on near-tie prompts — not shippable without exact
  per-prefix state rollback.

### DFlash-2 source of truth (vLLM / llama.cpp / SpecForge) — read upstream first

**Stop guessing numerically: the tap and mask contract is defined in upstream code.**

- **vLLM PR #73293** (`vllm/model_executor/models/qwen4_exp.py`, `Qwen4ExpModel.forward`,
  `Qwen4ExpDecoderLayer.forward`): `aux_hidden_state_layers` holds **`target_layer_id + 1`**.
  *"the tap of target t is layer t + 1's attention block input"* — `attn_hc.mix(hidden_states)`
  returns `(hidden_states, block_input, injection)` and `tap = block_input.clone()` when
  `return_block_input` is set. So `aux_hidden_state_layer_ids=[0,3,28,35,39]` means taps from
  **layers `[1,4,29,36]` attention block input**, not `[0,3,28,35,39]`.
- **vLLM PR #76618** (`resolve_aux_hidden_state_source`): `"hc_mix"` is the mixed block input;
  **at the last layer boundary `"hc_mix"` uses `final_mixer.combine_and_mix` sample output =
  mean over HC streams (`hc_mean`)**, not the gated mixer output. SpecForge SGLang
  checkpoints default to `hc_mix`; `hc_mean` is the alternative.
- **vLLM `qwen3_dflash2.py` + `dflash2/speculator.py` + `dflash/speculator.py`**:
  `compute_candidates` = `lm_head(hidden_states)` where `hidden_states` is **`norm(h)`**
  (from `DFlashQwen3Model.forward`); `candidate_selector(hidden_states)` applies
  `hidden_projection` to **the same `norm(h)`**, NOT raw `h`. Unary top-k comes from the
  **shared target `lm_head.weight`** (`tie_word_embeddings=False` on Qwen4 — `embed_tokens`
  and `lm_head` are different tensors!). Draft query positions are
  `[last_valid_pos + 1 .. +8]` with `bonus_token` (anchor) at offset 0 and
  `mask_token_id` at 1..7; context positions are the target prefix `0..L-1`.
- **llama.cpp `dflash2.cpp:build_dflash2_selector`**: `gate = hidden_projection(res->t_embd)`
  where `res->t_embd = build_norm(inpL, output_norm)`; candidates = `top_k(res->t_logits)`.
- **llama.cpp** `src/models/qwen4exp.cpp:build_hc_mix` confirms the formula
  (`sigmoid(up(silu(down(xn)/hc))) * xn`, mean over HC streams); `src/models/dflash.cpp`
  (`build_inp_embd_enc`, `build_inp_target_features`) and `src/models/dflash2.cpp`
  (`build_dflash2_selector`: `gate = hidden_projection(res->t_embd)`); `common/speculative.cpp`
  (`dflash.target_feature_tap == "attn_input"` for RadixArk / DBlaze-FT, whose taps are
  `[19,23,27,31,35]` with `head_dim=128`, `mask_token_id=248077`).
- **SpecForge** `models/dflash/attention.py:create_anchor_block_mask_mod`: draft queries see
  base prefix `< anchor_pos` plus their own non-causal 8-token block. Non-causal sliding
  attention still needs the base-prefix mask; XH2 Craft uses `anchor_pos` + `MaskedAdd`
  (`-65504` twice → saturation to `-inf`).

#### Bugs we actually had (all ours, not HMCC or Unbound weights)

1. `craft/graph.py` comment said *"tap k is layer k+1's HC-mixed hidden"* but
   `tap_layer_to_id` used `{0:0,3:3,28:28,35:35,39:39}` — **off-by-one layer**. Fixed
   (`a9e7633`, `fae68e5`, `47ec899`, `b2b0cda`): `{1:0,4:3,29:28,36:35,40:39}`,
   PLE tap variants (layer 1 is the PLE layer), and tap 39 = full `hc_mean` sequence
   from the final mixer.
2. `DFlash2Attention` had **no base-prefix mask**: ~222 zero-padded future KV keys diluted
   softmax. Fixed (`8d7a97b`); masked Craft vs masked FP32 ref cos **0.9997**.
3. `Dflash2Proposer.prime` wrote prefix taps at `[pos..pos+7]` instead of `[pos-N..pos-1]`,
   and `dflash2_loop.py` fed one stale repeated 8-row tap slice instead of full prefix tap
   history. Fixed (`ea9bcc2`).
4. Selector bugs fixed in `7af192b`: unary top-k was computed as `predecessor @ proj`
   instead of shared `lm_head.weight @ norm_h` (predecessor/successor codebooks only score
   bilinear transitions), `proj` had an ad-hoc `/16.0`, and `SelectorProjection` took raw
   `h` instead of `norm(h)`. Stock Qwen4 pos-1 acceptance went from **0/48 to 34/48 (70.8%)**
   with W8 and 36/48 (75%) with FP16, matching RedHatAI's published 68–88% pos-1 range.
   **WARNING — do not measure pos2..7 by comparing every draft against the single
   next greedy token.** That harness bug produced fake "~2% pos2..7" and sent us
   chasing tap/quant/compiler ghosts for hours. With real per-step tap history and
   each draft compared to its own canonical future token, Craft W8 DFlash2 gets
   **[0.667, 0.458, 0.292, 0.208, 0.111, 0.056, 0.083]** over 72 steps — matching
   official PyTorch SpecForge **[0.694, 0.458, 0.306, 0.194, 0.111, 0.056, 0.097]**
   and RedHatAI's published acceptance. Non-causal draft attention beats causal
   (0.694/0.458/0.306 vs 0.681/0.389/0.222); W8 ≈ BF16; RadixArk/incoai draft
   variants score lower. DFlash-2 is solved on the Craft side; the remaining task
   is exact state handoff for verify_s8 on partial rejection (snapshot/restore
   conv/state/ple_conv_in and re-run verify on accepted prefix + correction).
   **Decisive parity check:** running official `speculators.models.dflash2.backbone.DFlash2Backbone`
   (BF16 checkpoint, FP32 CPU) on captured inputs and comparing to the compiled Craft HMM
   gives **cos 0.9995 overall, 0.999–0.9997 per row 0..7** (norm_h std 2.911 vs 2.913,
   maxdiff 1.037); official context K matches `ctx_s8` cos 0.9999 and RoPE cos 1.0.
   So the Craft DFlash-2 graph is exact to official SpecForge on every draft row; the
   remaining acceptance gap is not in the compiled graph or quant policy.
5. Diagnostic bugs that produced the false "HMCC lowering" conclusion: host FP32 ref passed
   conv `d_in` instead of `d_out` to `finish`; HMM parity used raw `set_input` instead of
   `load_session`/`run_named`; ref mask also masked the draft block itself. With those fixed:
   `craft.Session` 1-layer **maxdiff 0.0**, compiled W8 HMM L1 **cos 0.9998**, `ctx_s8` K/V
   **cos 0.9999**, 5-layer `norm_h`/`proj` **cos 0.99962**. W8 and full FP16 compiled HMMs
   were identical; quant policy was never the issue.
6. Stock `Qwen/Qwen4-35B-A3B` vs Unbound: configs identical, shard 33 506/617 tensors
   bit-identical (111 changed ≤5.13%), PLE shard 0 bit-identical; stock target also got 0/7
   with the old taps → **Unbound fine-tune was never the cause**.

#### Rule for any future drafter mismatch

Read upstream vLLM / llama.cpp / SpecForge source for the exact tap layer, tap expression,
and mask before touching quant or runtime knobs. Verify in this order: (1) host FP32 ref
mirroring upstream code, (2) `craft.Session` 1-layer exactness, (3) compiled HMM via
`load_session`/`run_named` against the same ref, (4) real acceptance on stock target.
Only blame compiler lowering after all four pass and a 1-op probe isolates the op.

Native MTP head remains the only high-acceptance drafter on Qwen4-Unbound (**72.77%** shadow
on 20 non-greedy Speed-Bench prompts; LookAtMyQuant reports 84.6% step-1 / 3.054 tok-step
on H100). Verify cost (`verify_s2/3/4` = 53–62 ms vs 48.84 ms baseline) is the remaining
speedup blocker, not drafter accuracy.

#### Hard blocker: fixed-shape verify_s8 cannot rewind partial rejections

`verifys8_llm_ctx131072_s8` (and `verifys8t`) has **fixed `shape=[1,8,2048]`**:
`set_input('arg0')` with fewer than 8 tokens fails with
`byte size mismatch: got 8192, expected logical=32768`. Therefore on partial
rejection (`K+1 < 8` committed), `verify_s8` **cannot re-run on the accepted
prefix + correction** to rewind recurrent conv/state caches. Exact alternatives:
1. full-8-only acceptance (7-token acceptance ≈0.1%),
2. replay `K+1` tokens through canonical `decode` (~3×49 ms, slower than baseline),
3. request a variable-length / looped verify HMM (capacity=8, `current=1..8`).
   Loading `verify_s2..s8` as separate HMMs is **not viable on XH2**: device DDR
   is 51 GiB and each large session requests ~24 GiB, so even with lazy loading
   (at most 2 commit sessions) generation aborts with `DeviceMemoryExhausted`
   (`requested_bytes=67108864, pool_total=51405389824`). Only option 3 can make
   exact partial rejection fit alongside prefill/decode/s8.

DFlash-2 draft quality is solved (Craft W4/W8 == official SpecForge, 67/46/29%),
but an exact faster-than-baseline speculative path requires option 3.

### Static verify_s4 DFlash-2: measured latency budget (closed)

With incremental KV priming (`Dflash2Proposer.primed`) and zero-copy KV sharing
plus small-recurrent-state snapshot/restore (`_state_ports`, `_get_commit_session`),
measured XH2 timings for the static-4 DFlash-2 path:
- DFlash-2 draft block (`ctx_s8` incremental + `block`): **~0.10 s**
- static `verify_s4`: **~0.12–0.22 s** (was 10–23 s before KV zero-copy)
- short commit `verify_s2/s3`: **~0.08–0.10 s**
- canonical `decode` (s=1, also supplies corrected taps): **~0.049 s**

Even with perfect 3/3 acceptance, one round costs at least `0.10 + 0.12 + 0.049
≈ 0.27 s` for ≤3 tokens → **≥90 ms/tok**, vs canonical decode **48.84 ms/tok**
(20.79 tok/s). Static-4 cannot amortize the fixed DFlash-2 draft pass on XH2;
only a 7-draft fused verify with single-state commit could approach baseline,
and exact partial rejection for that needs a variable-length verify HMM that
fits XH2's 51 GiB DDR. Production stays exact plain decode.

### Why our draft/verify lagged official Qwen (root cause found + fixed)

Official vLLM computes the shared target `lm_head` on GPU inside the draft pass
(<1 ms). Our host proposer was doing a **4.1 GFLOP CPU `lm_head @ norm_h` matmul
(~88 ms/draft)** — an 88 ms fixed tax per speculative round. Moving `lm_head`
into `DFlash2CandidateHead` on XH2 (`3ed4645`, FP16 absolute `lm_head.weight`,
host top-16 only; HMCC rejects in-graph TopK on 8×248320) cut draft latency
**97 ms → ~50 ms**. Residual verify gap vs official 70 tok/s: our tap-enabled
per-row verify HMMs run 120–220 ms/call on XH2 (vs ~53 ms for production
`verify_s4`), and exact partial rejection still needs one variable-length verify
HMM fitting 51 GiB DDR.

### Tiiny-NPU official Qwen4 ~70 tok/s: the missing piece is `verify_graph.py`

Tiiny's own fast Qwen4 speculative verify (`verifys234`, ~39–53 ms/round,
~70 tok/s at high acceptance on XH2) was built by `craft/verify_graph.py:build_unrolled_verify`:
**exact M=1 row-unrolled canonical decode stage**, reusing the same compiled
block across rows with recurrent state/KV threaded through one graph. Our
`Qwen4MoeGraph`-based `verifys*t` HMMs (batched M=s + tap/row head stages) run
120–220 ms/call — 2–4× slower, explaining our verify-path gap to Tiiny's own
numbers. `verify_graph.py` was restored with DFlash-2 taps (`58e05d0`), but its
explicit cache-port positional args no longer pass current `tiiny_ir`'s
`inspect.signature(stage.block).bind` check; porting it to the current
`ModelBindings` API (or recompiling the fast HMMs with it) is the concrete
remaining task to reach Tiiny-NPU-class verify throughput.

#### `verify_graph.py` port result (current `tiiny_ir`)

Ported `build_unrolled_verify` to current `ModelBindings` (`layer_ports` instead
of explicit positional cache args): compiles and packs (165/173 blocks cached,
~2 min), but the 4 unrolled rows get **4 independent cache-port sets** with
`state_output_pairs=1` (only `ple_conv_in`), so sequential KV/conv/state
threading between rows is lost. Aliasing all 320 ports onto canonical buffers
zero-copy gives wrong row-0 logits (`DECODE_TOP1 997` vs `VERIFY4 ROW0 220`,
`ROW0==ROW1==220`) and 149 ms/call. Restoring Tiiny's ~39–53 ms/round verify
requires explicit per-row state threading in the current `GraphBuilder`
(`loop` or `state_output_pairs` wiring), i.e. a `tiiny_ir` API port, not a
model-level change. Production stays exact plain decode.

### Official schedule port: `logits_topk` done, draft 97 -> 55 ms

Ported official `topk/logits_topk_{1,6,8,12}.hmm` as weightless Craft graphs
(`craft/topk_graph.py`, ~10 s each, 16 KB total; TopK(128, xh2_vp)), wired into
`Dflash2Proposer` via `topk_path`/`topk_ports_path` (`dflash2.py`). Combined
with on-device `lm_head` (`dflashW4L`), draft latency is now **~55 ms** (was
97 ms with host CPU `lm_head`+topk; official uses W5 `lm_head`, ~0.5 GB).
Official `commit/1..12.hmm` (185 KB each, `weightless_hmm=True`) is the exact
variable-length partial-rejection cleanup: it copies
`dflash_layer_{0..4}_verify_scratch_{key,value}` and canonical recurrent state
outputs for the accepted prefix — porting this weightless `commit_k` graph is
the next concrete step for exact fast verification.

### Official C/SDK graph stack driven from Python (`official_spec.py`)

Copied official `model/lm/{config.json,graphs/,commit/,topk/}`, `model/dflash/`
and `model/lm/weights/manifest.json`+`bundle.bin` (19 GiB) to
`/data/tiiny-export/official_qwen4/`. Converted `powerinfer.weight_bundle.v2`
manifest to our `weights.bin.json` format (hash/offset/size) — **all official
HMMs are `weightless_hmm: true` and load directly via `tiiny_runtime`**.
Measured official kernel latencies: `draft_8.hmm` **9 ms** (vs our 55 ms),
`logits_topk_8.hmm` **1–2 ms**, `decode_1.hmm` **33 ms** (vs our 48.84 ms).
Full ABI dumped to `/tmp/official_abi.json`: `verify_8` emits `logits` +
40 `layer_*_verify_scratch_*` + 10 `dflash_layer_*_verify_scratch_*`;
`commit_k` writes those scratch buffers into `past_dflash_{key,value}_cache_i`
and canonical `conv_caches_all_out`/`recurrent_states_all_out`; `draft_8` reads
`anchor_input_embeds`, rope cos/sin, `valid_length`, and 10 int8 past dflash KV
caches → `logits (1,8,248320)` + `selector_hidden (1,8,256)`.

`official_spec.py` wraps official `prefill_256`/`decode_1` in `HmSession` with
zero-copy `configure_state` + shared KV device buffers, giving **25.6–26.7 tok/s**
with phase-aware sampling (vs 20.79 baseline), but output is repetitive:
official `ngram_embeddings` comes from `per_layer_token_embd.weight`
(`[128, 160003584]` in `model.gguf`, ~41 GiB) hashed via `qwen4exp.ple.*`
metadata; zero/Unbound PLE features are wrong for the official base weights.
Next: reproduce official PLE ngram lookup, then wire `verify_8`+`commit_k`+
`draft_8`+`logits_topk_8`+codebooks for ~70 tok/s.

### What is / isn't reproducible from `tiiny-export` (official HMM RE)

Reproducible from `tiiny-export` + `tiiny_runtime`:
- Full official graph schedule (`lm/config.json`), HMM ABI (all input/output
  names & shapes in `/tmp/official_abi.json`), `weightless_hmm: true` loading via
  converted `powerinfer.weight_bundle.v2` manifest, zero-copy `HmSession`
  state rotation (26.7 tok/s canonical decode), `draft_8` (9 ms),
  `logits_topk_8` (1–2 ms), `verify_8` (45 outputs incl. scratch),
  `commit_1..12` (exact partial-rejection state commit), DFlash-2 config +
  `acceptance_calibration.json` gating.

Not reproducible from `tiiny-export` alone:
- Official PLE ngram lookup: `per_layer_token_embd.weight [128, 160003584]`
  in `model.gguf`, 28 heads / 16 offset buckets (`qwen4exp.ple.head_offsets`,
  `head_vocab_sizes`, `ngram_size=23`, `heads_per_ngram=28`, `conv_kernel=24`),
  hash routine inside UPX-packed C `powerinfer-llm-backend`. Zeros or Unbound
  PLE features make official weights repetitive.
- W5/BFP8-router QAT weight quantization (5130 hashes, 0 overlap with our
  W4 export) needs their C SDK compiler for a weight swap.

Therefore for personal use: drive the official C runtime (which implements PLE)
with our phase-aware sampling proxy rather than recompiling official HMMs.
