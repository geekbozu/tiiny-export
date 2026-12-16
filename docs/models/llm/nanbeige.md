# Nanbeige 4.3 Text LLM

Looped dense decoder (22 physical layers applied twice, `num_loops=2`, 44 logical layers with per-layer KV caches) exported on the native Craft backend. A GGUF file can be passed directly as `--model-dir`; it is dequantized to an FP16 safetensors checkpoint (cached under `<work-dir>/gguf_checkpoints/<stem>/`) using `--tokenizer-dir` for the HF config and tokenizer files.

## Canonical final package and pipeline map

Use the 256K DFlash package named **`nanbeige43-3b-256k`**:

- Context 262144; buckets: prefill `256/64`, verify `s8`/`s8_greedy`, decode `1`;
  draft ctx `256/64/8` + block `8` (9 HMM graphs, weights.bin ~2.33 GiB / 2,499,721,728 B).
- Built by `nanbeige-min-example/export_256k/run_export_large_ctx.py` (default
  `--output-name nanbeige43-3b-256k`) with the DFlash `--extra-path`.
- Served/run by `tiiny_example.llm.nanbeige_dflash` (`demo.py` and `serve.py`).
- Do not use the older scratch packages (`nanbeige43-3b-q4km`,
  `nanbeige43-3b-q4km-dflash`); they are earlier non-256K/experimental builds.

The code has one model pipeline: `NanbeigeCraftPipeline` in
`tiiny_export/exporters/llm/nanbeige/craft/export.py`, registered as model type
`nanbeige4_3_3b`. The extra folders are not alternative pipelines:
`nanbeige-min-example/` is only a standalone bandwidth probe, and
`nanbeige-min-example/export_256k/` is only the large-context compile patch/runner used
by the export command above. `tiiny_example.llm.common` is for non-DFlash base packages
only; the final DFlash package uses `tiiny_example.llm.nanbeige_dflash`.

**Runtime contract note:** upstream `main` (`c7618d9`, `96a1665`, `80b8b92`) replaced
the old vendored `tcim_lite`/`common/session.py` numpy session with the standalone
`tiiny_runtime` package (`tiiny-runtime-base`, no `LD_LIBRARY_PATH`) and Torch sessions
under `tiiny_example.common.runtime` (`CraftSession.run_named`, Torch tensor inputs,
on-device `zero_input`/slice ops, `SessionOwner`, `installed_weights`). This branch's
`nanbeige_dflash/model.py` targets the older base `46c548e` contract (it imports
`common.session` and uses NumPy host values); port those imports/calls to
`common.runtime.craft`/`weights` and `torch.Tensor` host inputs, then re-verify on device
before merging onto current upstream. The Nanbeige graph ABI names (`hidden`, `valid`,
`current`; draft `features`, `valid`, `current`) still follow the upstream standard text
contract. Upstream changed no XH2 compiler or PipelinedTe load-path behavior, so the
decode-bandwidth findings in this page and the playbook still stand.

## Model and checkpoint sources

Exact artifacts used for the final `nanbeige43-3b-256k` package (Apache-2.0):

- Base model + config/tokenizer: [Nanbeige/Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B)
  (revision `2840e39d4ab71e0b7fc34c9ee2b3acfcae134a12`)
- Target GGUF: [Nanbeige4.3-3B-Q4_K_M.gguf](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF/blob/main/Nanbeige4.3-3B-Q4_K_M.gguf)
  from [Nanbeige/Nanbeige4.3-3B-GGUF](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF)
  (revision `fe50591c889c2beeb957f0bc39a9bec23783846f`)
- DFlash2 draft GGUF: [Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-Dflash2-GGUF/blob/main/Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf)
  from [Nanbeige/Nanbeige4.3-3B-Dflash2-GGUF](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-Dflash2-GGUF)
  (revision `45d094369a6b9a069431a3b2dd83dcb8bd4d32fc`); upstream draft model:
  [Nanbeige/Nanbeige4.3-3B-Dflash2](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-Dflash2)
  (revision `0cf2149218bd5ea806c0e7c0760b146b036bd2c4`)
- `--tokenizer-dir` uses the target base repo's `config.json` + tokenizer files;
  `--model-dir` is the target Q4_K_M GGUF; `--extra-path` is the DFlash2 Q4_K_M GGUF.
  The llama.cpp CPU oracle runs on the same target Q4_K_M GGUF; the NPU package is
  SSFP4 requantized from the dequantized GGUF (not BF16).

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

## Notes and Limitations

- Weights default to 4-bit `ssfp` (`--int8` selects 8-bit). Quant groups are `attention` and `mlp`. Native Craft defaults to HMFP KV caches.
- Supports tied or untied input embeddings and LM-head weights, and rejects checkpoints with non-SiLU activations, attention bias, `skip_loop_final_norm=True`, or dynamic RoPE.
- `--model-dir` may be a `.gguf` file: the exporter dequantizes it (Q4_K/Q5_K/Q6_K/Q8_0/F16/F32 via the `gguf` package) into a sharded FP16 safetensors checkpoint, copying `config.json` and tokenizer files from `--tokenizer-dir`.
- Shape limits: hidden 3072, intermediate 10752, q out 6144, kv 1024, vocab 166144, head_dim 128, context 262144 (256K; config supports 524288). HMFP8 KV caches at 256K take ~44x2x256 MiB = ~22 GiB on the card; draft caches ~2.5 GiB. Measured on device: the DFlash package allocates lazily (~2.4 GiB after load, ~26.9 GiB after first prefill/decode), card pool 47.88 GiB, leaving ~20.9 GiB free. On device at 256K: 996-token prompt prefill 1347 tok/s (buckets 256/64); 974-token prompt prefill 1520 tok/s with steady DFlash greedy decode 28.6 tok/s (accept 1.74) vs non-speculative s1 17.1 tok/s; 3834-token prompt prefill 1209 tok/s with DFlash decode 31.1 tok/s (accept 2.25) vs s1 15.8 tok/s; 7716-token prompt prefill 847 tok/s (31 x 256 chunks). Short prompts show higher decode from near-perfect acceptance (Paris greedy 91.6 tok/s, accept 7.0) and are not representative of 1K+ agentic prompts. Decode is limited by SM/WB int8 weight-fill bandwidth (~125-150 GB/s expanded); see [Porting Playbook](porting-playbook.md) section 0.
- Large-context compilation: HMCC's compiler interprets the dataflow entry template, which carries one FP16 input per layer cache (88 caches = 47 GB at 256K) and OOMs a 24 GB host. `nanbeige-min-example/export_256k/patch_large_ctx.py` compiles only the unused entry template with 64-token cache shapes and rewrites its `model.json` cache inputs back to `[1,8,262144,128]` (strides/mem_size); run the exporter through `nanbeige-min-example/export_256k/run_export_large_ctx.py` with that directory on `PYTHONPATH` so worker processes load `sitecustomize.py` and apply the patch. With `TIINY_SKIP_DEVICE_CHECK=1` the patcher also skips golden checking and runs the emulator's four tile partitions in parallel (`TIINY_TILE_ONLY`), since `.asm.hu` is written only after full emulation; do not alter the golden input values (the emulator uses them to exercise the kernel's real paths and corrupting them yields wrong compiled kernels). Hardware validation is still required on the device.
- See [Porting Playbook](porting-playbook.md) for the distilled next-model checklist, measured XH2 decode limits and dead ends, [Craft backend](../../exporter/craft.md), [CLI reference](../../reference/cli.md), [shared LLM ABI](../common/llm-abi.md), and [RoPE conventions](../common/rope.md).

## License and Attribution

Code attribution and checkpoint terms are separate. `Nanbeige/Nanbeige4.3-3B` is Apache-2.0 with custom modeling code (`modeling_nanbeige.py`, `configuration_nanbeige.py`); the exporter implements the forward in native Craft declarations.
