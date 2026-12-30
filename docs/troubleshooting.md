# Troubleshooting

Keep `output/<package>/logs/`, `artifacts.json`, the failing command, and the model type. Do not edit a manifest manually.

| Symptom | Check first | Recovery |
|---|---|---|
| Model load failure | model directory, tokenizer, `transformers` version | inspect registry and model-page limits |
| Craft compile failure | stage log under `latest/logs/`, diagnostic IR under `components/<stage>/ir/` | fix configuration/input and rerun the failed stage |
| Package has missing artifacts | `artifacts.json` manifest keys | complete missing stages, then run `package` |
| Numerical mismatch | bucket, dtype, mask, RoPE/cache | compare native PyTorch → Craft `Session` → compiled HMM |

For component-level failure isolation and numerical comparisons, read [Export Debugging](exporter/debugging.md). For state/layout issues, read [Attention State and Layout Checks](exporter/debugging.md#attention-state-and-layout); for tail kernels and weight-group failures, read [NPU Vector Alignment](exporter/optimization.md#npu-vector-alignment).

Validate LLM prefill and decode separately; validate VLM vision and LLM separately; image generation pipelines must also cover tile/profile boundaries.
