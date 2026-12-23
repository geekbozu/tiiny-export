# XH2 Precision Playbook and Proven Remedies

Why standard blanket 16-bit fallbacks fail XH2 efficiency goals, and how to fix quantization/FP16 range issues cleanly.

## 1. How XH2 `G32E8` / `SSFP` Breaks on Outliers (And Why You Don't Need 16-Bit)

In `G32E8` (SEFP8 / HMFP8), every 32-element group shares a single 8-bit exponent, and SSFP4–8 packs weights into 64-element groups (`nshare=64`) with a shared exponent + FP16 scale.
- **Channel outlier / DC offset**: One channel with magnitude `64x` higher than its 31 neighbors forces the shared exponent up, flushing the remaining 31 channels to zero or coarse steps.
- **Deep residual drift / small activations**: Residual streams scaling down to `~1e-4` or spiking near `>65504` underflow SEFP8 or overflow FP16.

Power-of-two scaling and shift folding eliminate both problems at export time (`CraftWeightResolver`) with **zero extra graph ops** and **exact mathematical equivalence**.

## 2. Proven Zero-Graph-Cost Recipes

### Recipe 1: Reciprocal Power-of-Two Q/K Scaling for 8-bit HMFP8 Key Cache

When `k_norm` or `k_proj` has massive rotary channel peaks that blow out 8-bit `G32E8` KV cache precision:
- Each RoPE pair `(i, i + d/2)` commutes with multiplication by a scalar `s_i = 2^p`.
- Multiply Q channels (`q_norm.weight` or `q_proj`) by `2^p` and divide K channels (`k_norm.weight` or `k_proj`) by `2^p` inside `CraftWeightResolver` so `Q @ K^T` is unchanged while K peaks drop below target (e.g., `<= 4.0`).
- For GQA, repeat the inverse Q scale across query head groups (`num_attention_heads // num_key_value_heads`).
- Always include the scaling parameters in `source_fingerprint()` so weight caches stay keyed correctly.
- **Reference implementations**:
  - [qwen3_tts/craft/weights.py](../../../../tiiny_export/exporters/tts/qwen3_tts/craft/weights.py) (`Qwen3TTSTalkerWeightResolver`)
  - [cosyvoice3/craft/weights.py](../../../../tiiny_export/exporters/tts/cosyvoice3/craft/weights.py)

### Recipe 2: Power-of-Two FP16 Range Scaling Folded into RMSNorm + Linear

When deep blocks (e.g., DiT / residual decoders) suffer FP16 overflow or SEFP8 underflow:
- Use the exact invariant `RMSNorm(s * x, s^2 * eps) == RMSNorm(x, eps)` for positive `s = 2^k`.
- Fold input scaling `s_a` into `norm.weight *= s_a` (and `norm.bias *= s_a` if present), multiply downstream `norm.eps *= s^2`, and compensate the adjacent `Linear` weights/biases (`sq / sa`, `so / sv`, etc.) via `TensorTransform.scale(factor)` in `CraftWeightResolver` / parameter bindings.
- Zero runtime compute cost, bit-exact algebra, and keeps checkpoint files untouched.
- **Reference implementation**:
  - [z_image_turbo/fp16_weight_scaling.py](../../../../tiiny_export/exporters/image_gen/z_image_turbo/fp16_weight_scaling.py)
  - [z_image_turbo/craft/transformer.py](../../../../tiiny_export/exporters/image_gen/z_image_turbo/craft/transformer.py) (`stage_scaled_eps`, `TensorTransform.scale`)

### Recipe 3: AdaLN Shift Folding & Non-Rotary Key Centering

When conditioning/AdaLN shifts or constant key offsets dominate a shared `G32E8` exponent:
- Fold static per-step AdaLN shifts into weights/biases before quantization (`cosyvoice3/craft/weights.py`).
- Center non-rotary key channels across heads/positions when softmax shift invariance holds.
- **Reference implementation**: [cosyvoice3/craft/weights.py](../../../../tiiny_export/exporters/tts/cosyvoice3/craft/weights.py)

### Recipe 4: Padded-Token Zeroing & Export-Time Clamping

- **Padded tokens before `pack_hmfp8`**: Explicitly zero out invalid padded token positions *after* QK-norm/RoPE and *before* `pack_hmfp8(x, axis=...)` (see [operator-reference.md](../../../../tiiny_export/vendor/tiiny_craft/docs/operator-reference.md)).
- **Safe parameter clamping**: Clamp static reciprocal/exponent terms inside `CraftWeightResolver` to FP16-safe bounds (e.g., `beta_safe = np.clip(np.exp(beta) + eps, 1/65504, 65504)` in `qwen3_tts/craft/weights.py`).

## 3. Layer Isolation Before Any Precision Upgrade

If end-to-end ASIC quality still degrades after Stage 1–3:
1. **Binary search by component/layer** on ASIC (not full-graph fallback): test W8 on `attention` vs `ffn` vs `lmhead` via `--quant-groups`.
2. **Watch SSFP8 `compile_weights`**: `SSFPLinear(..., bits=8)` compiles with statistics from `compile_weights`; if the compile sample has narrower range and triggers INT4 packing, real weights outside that range will fail at export time. Keep representative compile samples realistic.
3. **Beware hidden 32-bit costs**: Do not set global `ForceFP32` or float32 tensors across residual edges — 32-bit transposes are ~8x slower on XH2. Keep FP32 localized inside `LayerNorm(force_fp32=True)`.

## 4. Evidence Checklist Required for Any `A16` / `FP16-KV` / `double_quant` Change

Before introducing `ActivationQuantization(bits=16)`, `HMFP(...)`, `cache_hmfp=False`, or `double_quant=True`, verify and report all four items:
- [ ] **Stage 1–3 exhausted**: Confirmed no RoPE/mask/cache/binding bug, and tested power-of-two range/Q-K scaling or zero-masking where applicable.
- [ ] **End-to-end ASIC failure recorded**: Named the real task metric that failed under `A8` / `HMFP8` on XH2 ASIC (not just a small raw tensor L2 diff).
- [ ] **Minimal blast radius**: Escalated only the specific proven layer(s)/head (e.g., final projection or waveform upsampler), keeping the backbone in `A8` and KV in `HMFP8`.
- [ ] **Measured trade-off**: Recorded ASIC latency/memory before vs after the surgical escalation.


## 5. Source-Precision Discipline and Quantizer Tuning

- **Match the source checkpoint's precision contract.** If the native model already
  stores routed experts as MXFP4 but keeps non-expert tensors in BF16, do not uniformly
  crush everything to SSFP4 just because the runtime supports it: keep MXFP4-derived
  experts at SSFP4/CPU-int8, and export BF16-source attention/shared/dense/head/projection
  linears at SSFP8. Naive SSFP4 min-max over BF16 weights loses ~10% relative weight norm
  per matrix and can present as rare-token spelling corruption/repetition even when
  arithmetic tests pass (e.g., LM-head rows for rare vocabulary).
- **The LM head is high-sensitivity**: its 262K-row projection produces logits where small
  weight noise dominates low-probability/rare-token margins. Prefer SSFP8 (or selective
  higher precision) for the LM head and other non-expert matrices before escalating
  activations/KV to 16-bit.
- **Improve the offline quantizer before spending runtime memory**: per-group SSFP groups
  (64-element) currently use absmax/min-max; MSE-optimal scale/clipping search, GPTQ-style
  reconstruction-aware scaling, and precision allocation across tensors (4–8 bits) keep
  the same runtime format while reducing error. Remember SSFP's symmetric signed grid has
  no zero-point; gains must come from scale/clip allocation, error compensation, or more
  bits, not GGUF-style offsets.
- **FP16 cast saturation**: CPU/FP32 accumulator outputs cast to FP16 must be clamped to
  ±65504 (XH2 SATURATE), never allowed to produce ±Inf; the latter corrupts downstream
  residual/expert state even if `isfinite` checks later look plausible.
- **Validation**: 4-bit requantization can flip low-margin logits on verify/draft paths;
  check real task prompts (including rare-token spellings and open-ended prompts), not
  just small-tensor cosine or repetitive-prompt parity.
