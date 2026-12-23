# Export Debugging

Use this guide when a `tiiny_export` exporter fails or produces wrong output.

Keep stage logs, `artifacts.json`, the failing command, and model type. Do not hand-edit manifests.

For Craft graph authoring and weight binding, read [Native Craft Backend](craft.md). For environment and package recovery, see [Troubleshooting](../troubleshooting.md). Before trusting any new `sequence_length > 1` bucket or investigating a device-only numerical mismatch, follow the [Iteration and Batch-Causality Runbook](iteration-runbook.md).

## Diagnostic Order

1. Classify the symptom from the error message or output diff.
2. Find the first failing boundary: native PyTorch reference, Craft graph lowering/IR, Craft SDK compile, CPU ONNX (if declared), or runtime packaging/config.
3. Compare shapes and values at the smallest module boundary that reproduces the issue.
4. Fix unsupported or dynamic graph behavior before tuning quantization.
5. Re-run the smallest failing check, then the full export path.

## Symptom Routing

| Symptom | Start here |
|---|---|
| Unsupported op/node or lowering error | [Graph lowering and export failures](#graph-lowering-and-export-failures) |
| Shape mismatch | [Shape mismatch debugging](#shape-mismatch-debugging) |
| NaN or Inf | [NaN or Inf](#nan-or-inf) and [attention state/layout checks](#attention-state-and-layout) |
| Wrong values without NaN | [Numerical mismatch](#numerical-mismatch); for decode or position errors, check [attention state and layout](#attention-state-and-layout) |
| CPU oracle passes, but XH2 row 0 changes when row 1 changes | [Iteration and Batch-Causality Runbook](iteration-runbook.md): probe supplied op axes (`FlashAttention` V / `GDRChunkScan`) and use row-clean explicit attention for small verify buckets |
| Accuracy drops after quantization | [Quantization accuracy](#quantization-accuracy) |
| Craft compile fails | [Compilation failures](#compilation-failures) |
| Runtime artifact/config path wrong | [Top-level exporter checks](#top-level-exporter-checks) |

## Native Craft Export Diagnostics

Native Craft backends save diagnostics automatically
for main-pipeline builds and standalone `mlir` / `compile` debugging runs.
No shell redirection or `tee` command is required. The terminal shows pipeline/phase
progress, log paths, compiler completion and failure summaries. SDK/compiler INFO
logs, raw output, generated commands and detailed reports are saved to files.
The SDK enables MLIR pass timing for block compilation and automatic layout
probes. Look for `Execution time report` in the compile phase log for per-pass
elapsed times. This report is emitted when the pass pipeline finishes; a cache
hit does not execute that pipeline and does not produce a fresh timing report.

```text
<work-dir>/<output-name>/
  latest -> runs/<run-id>
  runs/<run-id>/
    request.json
    status.json
    run.log
    ..._export_<stage>.log
    ..._compile_<graph>.log
    tasks/<batch>/                  # Semantic worker requests and local results
    components/<stage>/
      request.json                  # Stage inputs and build fingerprint
      ir/<graph>/
        index.json                  # Blocks, calls, parameter bindings
        schedule.mlir
        <module>.mlir               # Complete, parseable input IR
        <module>.readable.mlir      # Diagnostic view with constants elided
        compiled/
          index.json                # Live cache paths, status and exceptions
          blocks/001_text_layer/    # Link created before compilation starts
            block.mlir
            build.log
          schedules/000_schedules/
      bundle/                       # Materialized backend files retained in work
  cache/craft/                      # Content-addressed compiler and weight caches
  logs/export_<stage>.log           # Alias to latest execution of that phase

<output-dir>/<output-name>/
  artifacts.json
  config.json
  <stage>/                          # HMM, shared weights and ports
  tokenizer/                        # Runtime assets
  ...
```

Start with the workspace's `latest/status.json`: it records the request, current
or failed phase, graph name, MLIR directory, log path, timing and exception.
`run.log` and serial phase logs capture Python output, native stdout/stderr,
inherited subprocess output and tracebacks. Nested phases mirror detail into
parent phase logs. Parallel workers write detail to their own phase log;
`run.log` records submission and completion. Worker requests and results remain
in that run's `tasks/` directory. `--max-concurrent` limits graph compiler
processes separately from the SDK's internal `jobs` setting.

Native output mirroring uses a separate standard-library process. A native compiler can retain
Python's GIL while writing more than a pipe's capacity; a Python reader thread cannot drain that
pipe until the native call returns. The independent relay prevents this capture deadlock while
preserving phase/run mirrors and descriptor restoration. Phase completion drains pending output
without waiting for unrelated library copies of stdout/stderr to close.

The SDK writes `compiled/index.json` and semantic links as each block, layout
probe or schedule begins. Entries report `running`, `complete` or `failed`,
cache hit/miss and actual cache directories. Failed compiler generations remain
at their original paths with `failure.json`, without a successful cache marker.
`build.log` contains subprocess output; the graph's compile phase log contains
in-process compiler output and pass timing. Cache links require the cache to remain
available; exported MLIR and run logs are standalone files.

Craft publishes only declared deployment files. No build directory moves into
the package on success or failure. Failed replacement restores prior package
files and registry state; successful stages remain recorded if a later stage
fails. Full reruns reuse matching completed stages; explicitly selected stages
rebuild unless `--reuse-artifacts` is supplied. Deployed packages have no links
to the SDK cache. Standalone `mlir`/`compile` commands use their debug output as
the diagnostic workspace; main-pipeline packages keep diagnostics in work.

## Graph Lowering and Export Failures

Common unsupported patterns and fixes:

- Dynamic padding: merge static symmetric padding into Conv or move dynamic padding to runtime.
- Dynamic tensor slicing: use Craft `DynamicSlice` with an explicit runtime start tensor and static bucket width.
- Data-dependent branching (`torch.where`, value-dependent control flow): move the condition to runtime or export separate static graphs.
- Tensor `.shape`, `.size()`, `len()` controlling data flow: replace with static bucket constants or explicit dynamic-capacity graph inputs.
- Dynamic `arange` or `nonzero`: move to runtime and pass prepared indices as inputs.
- Bool tensors in computation: convert before graph entry.
- Unbound or mismatched checkpoint weights: verify `CraftWeightResolver` keys and `TensorTransform` rules in `craft/weights.py`.

Debug steps:

1. Inspect `latest/status.json`, the failing phase log, and `components/<stage>/ir/<graph>/` (`index.json`, `schedule.mlir`, `<module>.readable.mlir`).
2. Locate the offending `GraphBuilder` or op in `craft/<component>.py` (or `*_cpu_export.py` for CPU ONNX components).
3. Fix the graph expression or weight binding and re-run the smallest failing stage or `export_craft_mlir` check.

## Shape Mismatch Debugging

Find the first boundary where shapes diverge between the native PyTorch reference and the Craft graph or lowered IR:

```python
ref_shapes = {}

def hook(name, store):
    def fn(module, inputs, output):
        if isinstance(output, torch.Tensor):
            store[name] = tuple(output.shape)
        elif isinstance(output, tuple):
            store[name] = tuple(tuple(t.shape) if isinstance(t, torch.Tensor) else None for t in output)
    return fn
```

Compare those shapes against `<module>.readable.mlir` and `ports.json`. Check:

- `num_heads`, `num_kv_heads`, `head_dim`, hidden size, and packed qkv split sizes.
- Transpose layout: `[B, L, H, D]` vs `[B, H, L, D]`.
- GQA repeat: `num_groups = num_heads // num_kv_heads`, repeat on head dimension.
- `view` and `reshape` use static or declared dynamic-capacity dimensions, not undeclared dynamic values.
- Broadcast masks match score shape.

## NaN or Inf

Priority checks:

1. Confirm the attention mask mode (`ports.json` and graph inputs); for an explicit additive mask, dtype is float, not bool.
2. Mask values are visible `0`, masked `finfo.min`, not 0/1.
3. Mask shape broadcasts correctly.
4. RoPE layout and cos/sin slicing are correct.
5. Cache contains initialized or expected values and is updated in the returned region.
6. `current_input_length` is nonzero and semantically correct.
7. Weight bindings (`CraftWeightResolver`), `TensorTransform` orientation, and quantization group precision ([Precision](craft.md#precision)) match the checkpoint.
8. Representative weight/activation inputs do not overflow FP16/SEFP ranges.

## Numerical Mismatch

Use this isolation order:

1. Compare top-level native PyTorch reference output against Craft `Session` and compiled HMM output.
2. Compare each submodule boundary and find the first layer where diff exceeds tolerance.
3. At the first bad layer, verify weight binding, bias binding, epsilon, layout, mask, cache offset, and residual connection order.
4. Compare attention internals: q/k/v, RoPE q/k, scores, masked softmax, attention output, output projection.
5. Compare MLP internals: gate/up, activation, multiply, down projection.

Usual tolerance before quantization is around `rtol=1e-3, atol=1e-5`; tighten or loosen based on dtype and model depth.

### Layer-by-Layer Verification Order

1. Weight and bias copy.
2. RMSNorm output.
3. RoPE q/k output.
4. Attention scores.
5. Masked softmax output.
6. Attention output.
7. MLP output.
8. Residual connection order and next-layer input.

## Attention State and Layout

### KV Cache

Common causes of garbled decode:

- `past_seq_length` uses the wrong convention: length before current step vs post-update offset.
- `current_input_length` is wrong: full prefill length for prefill, `1` for decode.
- Cache output is not fed back into the next runtime step.
- Cache shape mismatches k/v in batch, head, or head_dim dimensions.
- GQA repeat happens before cache update instead of after.

Verify prefill:

```python
k_cache_out, v_cache_out = craft_run(..., past_len=0, cur_len=L)
assert torch.allclose(k_cache_out[:, :, :L, :], k_original)
```

Verify decode:

```python
k_cache_out2, v_cache_out2 = craft_run(..., past_len=L, cur_len=1)
assert torch.allclose(k_cache_out2[:, :, L:L+1, :], k2_original)
```

Check `ports.json` and `schedule.mlir` to confirm cache port bindings, cache axis, and loop-carried state match runtime expectations.

### RoPE

Common causes:

- Cos/sin shape is not broadcast-compatible with q/k.
- Cos/sin dtype differs from the expected attention dtype.
- `inv_freq.float()` promoted values that were already rounded when the model was loaded in FP16/BF16. Recompute
  frequencies from the model-specific FP32 initializer and compare long positions, not only the first tokens.
- `DynamicSlice` extracts the wrong position range.
- Interleaved tensors were not fully reordered before half-rotate Craft `Rope`.

Test RoPE alone:

```python
q_ref, k_ref = original_apply_rotary(q, k, cos, sin)
q_my = craft_rope(q, cos, sin)
k_my = craft_rope(k, cos, sin)
torch.testing.assert_close(q_my, q_ref, rtol=1e-5, atol=1e-5)
torch.testing.assert_close(k_my, k_ref, rtol=1e-5, atol=1e-5)
```

For interleaved layouts, also test a known vector through reorder, Rope, and inverse reorder before debugging full attention.

### Masks

For an explicit additive-mask path, pass a float mask with `0` for visible keys and `finfo.min` for masked keys. For causal cache-length softmax paths, pass the cache length scalar rather than an additive mask. Example assertions for a mask containing visible and masked keys:

```python
assert attention_mask.dtype in (torch.float16, torch.float32)
assert attention_mask.max() <= 0
# This example includes at least one masked key and one visible key per row.
masked = attention_mask == torch.finfo(attention_mask.dtype).min
assert masked.any()
assert (~masked).any(dim=-1).all()
```

Verify effect:

```python
scores_masked = scores + attention_mask
attn_weights = torch.softmax(scores_masked, dim=-1)
assert attn_weights.masked_select(masked.expand_as(attn_weights)).max() < 1e-4
```

If attention ignores the mask, check for 0/1 float masks. If attention masks everything, check visible/masked values are not swapped.

### DynamicSlice

Common failures:

- Precomputed buffer is shorter than the requested runtime position.
- Axis parameter is wrong.
- `past_seq_length` is off by one.
- Slice length, axis, or step does not correspond to the intended window.

Check `valid_length`, `axes`, and `steps` in the Craft `DynamicSlice` node. Axes are 0-based; `[input_seq_len], [2], [1]` selects a bucket-width window along sequence in a `[1, 1, S, D]` table. Verify start plus the full bucket window stays inside the table, not only the current valid token count.

## Quantization Accuracy

Checklist:

- Quantization groups (`--quant-groups` / `resolve_weight_groups`) and `--int8` settings match the intended per-layer W4/W8 policy ([Precision](craft.md#precision)).
- `CraftWeightResolver` `TensorTransform` rules (`linear_rhs` vs `matmul_rhs`, transposes, scaling) match the checkpoint layout.
- INT8 / W8 passes before trying W4.
- Activation outliers are localized to specific channels or layers.
- RMSNorm and LayerNorm epsilons match the source checkpoint.

## Compilation Failures

Common causes:

- Dynamic dimension was not declared or bucketed in the Craft graph / schedule.
- Lowered MLIR contains an unsupported op, layout, or schedule constraint.
- Graph or block is too large for compiler memory or layer limits.
- Weight packing or alignment failed (for example non-64-aligned weights).

Actions:

1. Read `latest/status.json`, the graph compile phase log, and `components/<stage>/ir/<graph>/compiled/index.json` to identify the failing block or schedule.
2. Inspect the failing `block.mlir` and `build.log` under `compiled/blocks/`.
3. Replace unsupported ops, fix weight/tensor alignment, or split the graph.
4. Verify dynamic-capacity bounds and fixed bucket shapes.

## Top-Level Exporter Checks

- Craft build groups publish declared HMMs, `.ports.json`, and `<component>/{weights.bin,weights.bin.json}` into `artifacts.json`.
- CPU ONNX artifacts (`kind="cpu_onnx"`) are copied directly with their external data files and never submitted to the Craft compiler.
- `package` validates the complete manifest without recompiling or rematerializing weights.
- `config.json` uses model-output-relative artifact paths (including `weight_manifests` and `vision_ports_path`), not absolute work or checkpoint paths.
- Domain-specific config schema matches runtime expectations.

For RVV/tail kernels or weight-group failures, read [Graph Optimization](optimization.md#npu-vector-alignment).

Native image and text builds retain semantic IR in the work run's
`components/<stage>/ir/<graph>/` directory. Phase-log aliases live under the work
workspace's `logs/`; package-only creates no compiler phases.
