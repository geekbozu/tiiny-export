# Nanbeige 4.3 Text LLM

Looped dense decoder (22 physical layers applied twice, `num_loops=2`, 44 logical layers with per-layer KV caches) exported on the native Craft backend. A GGUF file can be passed directly as `--model-dir`; it is dequantized to an FP16 safetensors checkpoint (cached under `<work-dir>/gguf_checkpoints/<stem>/`) using `--tokenizer-dir` for the HF config and tokenizer files.

## Canonical final package and pipeline map

Use the 256K DFlash package named **`nanbeige43-3b-256k`**:

- Context 262144; buckets: prefill `256/64`, verify `s8`/`s8_greedy`, decode `1`;
  draft ctx `256/64/8` + block `8` (9 HMM graphs, weights.bin ~2.33 GiB / 2,499,721,728 B).
- Built by the normal `tiiny-export` command with `--context-length 262144`
  (`--output-name nanbeige43-3b-256k`) and the DFlash `--extra-path`; large-context
  RAM handling is automatic in the Nanbeige pipeline.
- Served/run by `tiiny_example.llm.nanbeige_dflash` (`demo.py` and `serve.py`).
- Do not use the older scratch packages (`nanbeige43-3b-q4km`,
  `nanbeige43-3b-q4km-dflash`); they are earlier non-256K/experimental builds.

The code has one model pipeline: `NanbeigeCraftPipeline` in
`tiiny_export/exporters/llm/nanbeige/craft/export.py`, registered as model type
`nanbeige4_3_3b`. The standalone bandwidth probe lives on its own
`nanbeige-min-example` branch, not in the exporter branch. `tiiny_example.llm.common`
is for non-DFlash base packages only; the final DFlash package uses
`tiiny_example.llm.nanbeige_dflash`.

**Runtime contract:** `DFlashModel` subclasses `SessionOwner` and uses the upstream
`tiiny_runtime` package plus `tiiny_example.common.runtime` Torch sessions
(`common.runtime.craft.CraftSession`, `weights.install_weight_packages`,
`PortMap` via `CraftSession.port_map`). Host values are converted to `torch.Tensor`
for `CraftSession.set_input`, graph calls use `run()`/`sync()`, outputs are read through
`session.output`, and `with DFlashModel(...)` closes all sessions. The Nanbeige graph ABI
names (`hidden`, `valid`, `current`; draft `features`, `valid`, `current`) follow the
upstream standard text contract.

Device proof on the canonical `nanbeige43-3b-256k` package with `tiiny_runtime 0.2.0`:
load 1.77 s on a 40-token greedy prompt; 16 tokens generated in 0.25 s with prefill
529 tok/s, decode 94 tok/s, 2 verify steps, mean_accept 7.0 (`Paris` output); the
`serve.py` `/health` and `/v1/chat/completions` paths returned the same completion
(90 tok/s decode). Upstream changed no XH2 compiler or PipelinedTe load-path behavior,
so the decode-bandwidth findings in this page and the playbook still stand.

## Supported Model Types

| Model type | Default model | Layers | Context / buckets | Constraints & backends |
|---|---|---:|---|---|
| `nanbeige4_3_3b` | `Nanbeige/Nanbeige4.3-3B` | 44 logical (22 x 2 loops) | 262144; prefill 256/64, verify 8, decode 1; draft ctx 256/64/8 + block 8 | `craft`; looped layers, RMSNorm, SwiGLU, GQA 48/8, head_dim 128; optional DFlash2 draft (`--extra-path`)

## Submodules and Full Export Command

| Stage | Bucket/profile | Artifact kind | Runtime purpose |
|---|---|---|---|
| `llm` | prefill `[256, 64]`, verify `[8]`/greedy-verify `[8]`, decode `[1]` | Native Craft | autoregressive/speculative text decoding; token embeddings and state in, logits or argmax + tap features out |
| `dflash` | draft ctx `[256, 64, 8]`, block `[8]` | Native Craft | DFlash2 draft context projection and 8-row block diffusion (8 graph buckets + selector codebooks) |

```bash
tiiny-export --model-type nanbeige4_3_3b --model-dir /models/Nanbeige4.3-3B-Q4_K_M.gguf \
  --tokenizer-dir /models/nanbeige-hf --output-name nanbeige43-3b
# with DFlash2 draft:
tiiny-export --model-type nanbeige4_3_3b --model-dir /models/Nanbeige4.3-3B-Q4_K_M.gguf \
  --tokenizer-dir /models/nanbeige-hf --extra-path /models/Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf \
  --output-name nanbeige43-3b-dflash
```

## Context-length builds

`--context-length` selects one of the supported Nanbeige context builds: `32768`,
`65536`, `131072`, or `262144` (default). It rewrites graph cache/RoPE metadata, package
`config.json`, and DFlash validation together; buckets stay prefill `256/64`, verify `8`,
decode `1`, draft ctx `256/64/8`. If `--output-name` is omitted with an explicit context
flag, the default package name gets a `-ctx32k`/`-ctx64k`/`-ctx128k`/`-ctx256k` suffix.

```bash
# Build each context size (with DFlash2 draft)
for ctx in 32768 65536 131072 262144; do
  k=$((ctx / 1024))
  tiiny-export --model-type nanbeige4_3_3b \
    --model-dir /models/Nanbeige4.3-3B-Q4_K_M.gguf \
    --tokenizer-dir /models/nanbeige-hf \
    --extra-path /models/Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf \
    --context-length "$ctx" --output-name "nanbeige43-3b-${k}k"
done
```

HMFP8 target KV cache footprints (44 logical layers, 8 KV heads ×128 head_dim, plus
draft caches ~2.5 GiB): `32K ~2.75 GiB`, `64K ~5.5 GiB`, `128K ~11 GiB`,
`256K ~22 GiB`. Larger contexts lower compile memory headroom and take longer because
attention scans more cache; 256K remains the device-tested ceiling.

The base package is loaded by `tiiny_example.llm.common`; with `--extra-path` the DFlash runtime entry point is `tiiny_example.llm.nanbeige_dflash`.

## Model Module Partitioning

- **Runtime:** tokenization, embedding lookup, sampling, valid/past length inputs (`[1]` int32, batch size 1) and in-place KV cache bookkeeping (44 caches in logical order; causality derives from `past_seq_length` with no mask or position-id input).
- **Exported Graph:** 22 physical decoder layers run twice (`model.layers.N` is bound by both loop passes, so the shared weight package stores one copy); the loop-exit RMSNorm (`model.norm.weight`) runs after logical layer 21 and the final head applies it again; last-token gather before the final layer's FFN; precomputed RoPE table sliced by `past_seq_length`; final RMSNorm and LM head (`[1, 1, vocab_size]`).
- **Copied Assets:** FP16 `token_embedding.safetensors` and tokenizer directory.

## DFlash2 Draft

Passing `--extra-path <Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf>` also exports the DFlash2 block-diffusion draft
(5 layers, block size 8, hidden 3072, taps from logical target layers `[1, 10, 22, 32, 40]`) as the
`dflash_ctx_256`, `dflash_ctx_8` and `dflash_block8` graphs, plus the selector codebooks. The block
graph splits each layer into four components (prep, attend, post-attention norm, MLP phase) with one
grouped dynamic conv application per component; layer weights are shared via `ModuleList(checkpoint="layers")`
so the periodic 4-phase loop folds into a device loop. The draft's real-weight activations exceed FP16
range (conv outputs up to ~3e5), so the carried residual stream is stored divided by 16
(`RESIDUAL_STREAM_SCALE`): the seed scales embeddings, every side-1 conv scales its input homogeneously
by 1/16, and residual-stream RMSNorms use eps scaled by `1/256`, keeping the math exact while all graph
tensors stay inside FP16. Target graphs concatenate the five tap outputs into one device `features` tensor, bound directly to the draft ctx graph input; the draft block emits only the 7 predicted logits rows. The runtime module lives at `tiiny_example.llm.nanbeige_dflash` (`DFlashModel`
spec-decode loop); it loads `ctx256` as the KV-cache buffer owner and aliases `ctx64`/`ctx8` and
the block graph onto those buffers with `dummy_all_caches=True`. Target prefill graphs exist for buckets
256/64 (context 262144 = 256K) and the runtime picks the bucket minimizing padded token work per chunk; the greedy verify
path uses the `s8_greedy` graph (native argmax int32 + taps) while sampling uses the full-logits `s8`
graph.

### Runtime usage

The runtime keeps a prompt-prefix KV cache across calls: full 256-token prefill chunks from a
previous request are reused when the next prompt shares that prefix, while partial/64-token tail
chunks and generated-only tails are re-prefilled so outputs stay identical to a fresh prefill
(`prefill_reused_tokens` in generation stats; `clear_cache()` resets). Multi-turn chat benefits
automatically in `serve.py`.

Sampling controls are exposed through `tiiny_example.common.sampling.SamplingParams` (temperature=0 gives
the greedy trace; otherwise temperature/top_p/top_k/repetition_penalty/seed are applied host-side) and
standard rejection sampling verifies the draft path against the target distribution.

```bash
python -m tiiny_example.llm.nanbeige_dflash.demo --model-dir <package> \
  --prompt "The capital of France is" --max-new-tokens 128 \
  --temperature 0.7 --top-p 0.9 --top-k 40 --repetition-penalty 1.1 --seed 42
```

For an OpenAI-compatible starting point, run the example server on the device and POST chat completions:

```bash
python -m tiiny_example.llm.nanbeige_dflash.serve --model-dir <package> --host 0.0.0.0 --port 8000
curl http://<device>:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"nanbeige4.3-3b-dflash","messages":[{"role":"user","content":"Hello"}],
       "max_tokens":128,"temperature":0.7,"top_p":0.9,"top_k":40,"repetition_penalty":1.1,"seed":42}'
```

`serve.py` supports OpenAI-style SSE streaming with `"stream": true` (chunked
`text/event-stream`: role delta, incremental tokenizer-safe content deltas, finish chunk with
`tiiny_stats`, optional `stream_options.include_usage`, and `[DONE]`) and OpenAI tool calling:
`tools`, `tool_choice` (`auto`/`none`/specific function), `tool_calls` in assistant messages,
and `role: "tool"` result messages are normalized for the Nanbeige chat template. Model
`<tool_call>` output (XML format default, JSON supported; optional nonstandard
`tool_call_format: "json"` request override) is parsed into OpenAI `tool_calls` with
`finish_reason: "tool_calls"`, including streaming `delta.tool_calls` chunks. Tool arguments
are coerced using the request's JSON schema. The server does not execute tools; the client
runs them and sends results back. It keeps a single-threaded server, so no concurrent
streaming requests.

```bash
curl -N http://<device>:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"nanbeige4.3-3b-dflash","messages":[{"role":"user","content":"Hello"}],
       "max_tokens":128,"temperature":0.0,"stream":true,"stream_options":{"include_usage":true}}'
```

## Notes and Limitations

- Weights default to 4-bit `ssfp` (`--int8` selects 8-bit). Quant groups are `attention` and `mlp`. Native Craft defaults to HMFP KV caches.
- Supports tied or untied input embeddings and LM-head weights, and rejects checkpoints with non-SiLU activations, attention bias, `skip_loop_final_norm=True`, or dynamic RoPE.
- `--model-dir` may be a `.gguf` file: the exporter dequantizes it (Q4_K/Q5_K/Q6_K/Q8_0/F16/F32 via the `gguf` package) into a sharded FP16 safetensors checkpoint, copying `config.json` and tokenizer files from `--tokenizer-dir`.
- Shape limits: hidden 3072, intermediate 10752, q out 6144, kv 1024, vocab 166144, head_dim 128, context 32768/65536/131072/262144 (256K configuration max is 524288). HMFP8 KV caches at 256K take ~44x2x256 MiB = ~22 GiB on the card; draft caches ~2.5 GiB. Measured on device: the DFlash package allocates lazily (~2.4 GiB after load, ~26.9 GiB after first prefill/decode), card pool 47.88 GiB, leaving ~20.9 GiB free. On device at 256K: 996-token prompt prefill 1347 tok/s (buckets 256/64); 974-token prompt prefill 1520 tok/s with steady DFlash greedy decode 28.6 tok/s (accept 1.74) vs non-speculative s1 17.1 tok/s; 3834-token prompt prefill 1209 tok/s with DFlash decode 31.1 tok/s (accept 2.25) vs s1 15.8 tok/s; 7716-token prompt prefill 847 tok/s (31 x 256 chunks). Short prompts show higher decode from near-perfect acceptance (Paris greedy 91.6 tok/s, accept 7.0) and are not representative of 1K+ agentic prompts. Decode is limited by SM/WB int8 weight-fill bandwidth (~125-150 GB/s expanded); see [Porting Playbook](porting-playbook.md) section 0.
- Large-context compilation (Nanbeige-specific guard): HMCC's compiler interprets the unused dataflow entry template, which carries 88 FP16 cache inputs (~47 GB at 256K), and can OOM a 24 GB host. `tiiny_export/exporters/llm/nanbeige/craft/large_ctx.py` detects available RAM (cgroup limit/usage and `/proc/meminfo`), estimates the template footprint, and when it exceeds the safe budget compiles the unused template with 64-token cache types and restores the emitted `model.json` cache inputs to the requested context/strides/mem_size. It installs automatically in Nanbeige's pipeline constructor so fresh compile workers inherit it; no `sitecustomize.py`, PYTHONPATH hook, or `TIINY_SKIP_DEVICE_CHECK` is needed. When the guard activates, the device-check emulator's four tile partitions run in parallel. This stays Nanbeige-specific until the compiler handles large cache ABI types lazily; hardware validation on the device is still required.
- See [Porting Playbook](porting-playbook.md) for the distilled next-model checklist, measured XH2 decode limits and dead ends, [Craft backend](../../exporter/craft.md), [CLI reference](../../reference/cli.md), [shared LLM ABI](../common/llm-abi.md), and [RoPE conventions](../common/rope.md).

## License and Attribution

Code attribution and checkpoint terms are separate. `Nanbeige/Nanbeige4.3-3B` is Apache-2.0 with custom modeling code (`modeling_nanbeige.py`, `configuration_nanbeige.py`); the exporter implements the forward in native Craft declarations.
