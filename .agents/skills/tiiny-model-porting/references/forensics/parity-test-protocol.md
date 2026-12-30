# Parity Test Protocol (XH2 ASIC)

Use this routine before claiming any fusion, re-layout, batching, speculative
verify, or precision change is correct. One variable at a time; clean stale
artifacts between runs; check every harness output is non-zero and non-empty.

## Step 1 — Canonical reference on XH2 ASIC

```python
# Canonical sequential M1 decode (production graph) on real prefill state.
m = Qwen4MoeModel(PACKAGE); m.reset_state()
ids = m.preprocess_prompt('Explain in two sentences why the sky is blue.', enable_thinking=False)
...  # run m.prefill with padded length, then m._share_ple_state_to_decode()
d = m._decode_target_token(tok, L, L, outputs=('topk_values', 'topk_indices', 'hidden_nextn'))
```

Save `topk_values`, `topk_indices`, `hidden_nextn`, and full `logits`. Run twice
and assert bitwise equality so the harness itself is not a source of drift.

## Step 2 — Isolate the suspect op

Compare at M=1 vs M=8 with the **same row-0 input** and identical weight
transforms. Wrap the suspect op with a downstream `add(sparse, hidden)` so the
result is not a bare graph output (bare `nn.MoE` outputs segfault HMCC
`--emit-cpp`). Measure `maxdiff` and `bitwise` on row 0.

Typical isolation ladder for Qwen4:

| Op | M=1 vs M=8 row0 maxdiff |
|---|---|
| `SSFPLinear` (W4/W8) | `0.0` |
| FP16 router gate, gate+softmax | `0.0` |
| `Qwen4MoeSharedExpert` | `0.0` |
| `nn.MoE` / `Qwen4MoeSparseMLP` | `0.0009765625` (1 ULP, trained Qwen4) |

## Step 3 — Batch-composition A/B (row-independence test)

Hold row 0 fixed and vary rows 1..7:

- `RANDOM_ROWS`: rows 1..7 random
- `ALL_IDENTICAL`: all 8 rows = row 0
- `ROW0_PLUS_7_ZEROS`: row 0 + 7 zero rows

`ALL_IDENTICAL == 0.0 bitwise` with `RANDOM_ROWS != 0.0` proves the compiled
M=8 graph's TE widening and weight quantization are exact; only batch-dependent
dispatch/accumulation order differs.

## Step 4 — State-buffer identity check (before blaming compute)

For a candidate HMM (`verify[s]`) and canonical `decode`, right before running:

```python
src_ports = decode.port_map.cache_ports
dst_names = [n for n in verify.port_map.logical_inputs
             if n.startswith(('conv_', 'state_', 'key_', 'value_'))]
for name, (_, phys, _) in zip(dst_names, src_ports, strict=True):
    verify.set_runtime_input(name, decode.model.get_dev_input(phys))
# Verify all 80 cache ports + ple_conv_in are bitwise identical handles.
```

Then inspect compiled `model.json` `Model.kernels[0].inputs` for
`layout_block_shape` and `strides`. Equal device buffers interpreted with
different physical layouts yield different recurrent state:
canonical decode conv = `[1,1,1]` `strides [0,8,2]`; SSA device-loop conv =
`[1,32,4]` (`4C32W`) `strides [0,2,16384]`.

## Step 5 — ULP calibration (avoid the toy trap)

`1 FP16 ULP` at magnitude `m` is `2 ** (floor(log2(m)) - 10)`. Always compute
ULP from the **trained model's** output magnitude. On random-weight toys with
std `0.02` and tiny inputs, router logits are near-degenerate (top-8 gap
`4.2e-4`) and expert outputs tiny (`max|ref| = 0.065`); batch-dependent
dispatch flips the expert set, giving cosine similarity `0.0118` and
`maxdiff 0.09259` — an amplified categorical failure, **not** a 1–2 ULP
difference. Larger toy inputs hit `SATURATE` (`±65504`): `maxdiff 1715` at
input scale `0.2`. Use toys for batch-invariance proofs, not ULP calibration.

## Step 6 — Exactness and coherence gate

- Bitwise `0.0` on `topk_values`, `topk_indices`, `hidden_nextn` for **every**
  affected bucket (`verify_2/3/4`) against canonical sequential decode on real
  prefill state.
- Coherent greedy and sampled generation on at least 3 prompts (short math,
  explanation, code), 110+ new tokens. Compare against plain canonical decode
  with identical sampling defaults.
- Run the adaptive watcher (`verify_2/3/4` on full accept, drop on rejection)
  through real rejection-heavy and acceptance-heavy cases; assert no
  `validate_bindings ... OverlapViolation` crashes.
- Measure `prefill_tps`, `decode_tps`, per-call `ms`, `ms/tok`, MTP draft cost
  (~7.51 ms/call on Qwen4), and rejection replay cost. End-to-end speculative
  decode must beat plain decode **after** all of those costs.

## Step 7 — Compiled C++ command inspection

See [C++ Command Forensics](cpp-command-forensics.md) for the exact grep
patterns and command-count comparison used to distinguish weight traffic from
command scheduling.
