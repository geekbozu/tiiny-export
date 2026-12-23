# NemoChonk Nano 95B-A7B

## Supported Model Types

| model type | Default model | Layers | Context / buckets | Constraints & backends |
|---|---|---:|---|---|
| `nemochonk_nano_95b_a7b` | `mistralai/NemoChonk-Nano-95B-A7B-Preview` | 40 blocks | 262144 max; dense prefill `64`/`512`, decode `1`, sparse scan buckets `4k`/`16k`/`64k` | XH2 Craft + CPU MXFP4 overflow experts; text + vision |

## Submodules and Full Export Command

| Stage | Bucket/profile | Artifact kind | Runtime purpose |
|---|---|---|---|
| `llm` prefix prefill | dense `ppre`, `ppre_512`; sparse `ppre_sparse_{4k,16k,64k}` | Native Craft (SSFP4 experts, SSFP8 non-experts) | Runs blocks 0–32 for a prefill chunk, updating GDP/DSA caches |
| `llm` tail prefill | `pt33_pre`, `pt33_post_34_pre`, `pt34_post_35_36_pre`, `pt36_post_37_pre`, `pt37_post_38_39_head`, dense `_512` variants, sparse variants | Native Craft | Alternates tail attention/GDP work with CPU routed-expert calls for blocks 33, 34, 36, 37 |
| `llm` decode | `cpre`, `cpre_sparse_{4k,16k,64k}`, `b33_pre`, `t01`–`t04`, `t02_sparse_{4k,16k,64k}` | Native Craft | Single-token prefix/tail decode with FP16 DSA caches |
| `llm` CPU experts | `overflow_mxfp4.bin` (2048 MXFP4 records, 3,342,336 B each) | Copied CPU asset | Routed experts for tail MoE blocks 33, 34, 36, 37 (`expert_resident=0`) via lossless packed MXFP4 kernel |
| `vision_encoder` | `v_patch`, `v_b00`–`v_b29`, `v_post` | Native Craft (SSFP8) | 512-patch image encoder and 2×2 merge into image embeddings |
| lookup assets | `token_embedding.safetensors` | Copied asset | Host token embedding lookup |

```bash
tiiny-export --model-type nemochonk_nano_95b_a7b --model-dir <NemoChonk-checkpoint> --output-name nemochonk-runtime
```

## Model Module Partitioning

- **Runtime-only:** tokenizer/chat preprocessing, prompt planning across dense/sparse buckets, context snapshot/restore cache, image embedding cache, vision/LLM residency switching, CPU expert task packing/execution, thin OpenAI-compatible server adapter.
- **Native Craft components:** fused prefix blocks 0–32; tail prefill/decode attention, GDP, shared expert and MoE-post stages; head; vision patch/block/post graphs. Blocks 0–32 use all 512 routed experts on NPU; tail MoE blocks 33, 34, 36, 37 use `expert_resident=0` with routed experts in the CPU MXFP4 asset.
- **CPU assets:** `overflow_mxfp4.bin` with the compiled `liboverflow_mxfp4.so` multi-expert kernel (7 pinned big-core workers + main on the 8th big core).
- **Copied assets:** `token_embedding.safetensors` and tokenizer files.

## Notes and Limitations

- Fixed precision contract: SSFP4 routed experts (clip 0.9), SSFP8 non-experts, FP16 DSA KV/indexer caches; dense attention is used through 2,048 tokens, with DSA top-2048 sparse attention above that.
- Prefill uses dense 512-token chunks up to the 2,048 dense limit, then 64-token sparse chunks. Sparse scan lengths are bucketed at 4K, 16K and 64K; prompts beyond 64K fall back to the untagged full-context sparse graphs. Needle retrieval is validated at 1K/4K/8K/64K and at 65,586 tokens (>64K fallback, with exact cache-hit repeat); full 262,144-token serving and long-context decode throughput remain untested/slow (~2 tok/s at 65K).
- Tail prefill CPU/NPU work is overlapped by the runtime pipeline (`NEMOCHONK_PREFILL_TAIL_PIPELINE`, default on; `=0` disables). CPU expert format defaults to lossless MXFP4 (`NEMOCHONK_CPU_EXPERT_FORMAT=mxfp4`).
- Context/KV snapshots are host-RAM LRU entries (`NEMOCHONK_CONTEXT_CACHE_GB`, default 8 GiB; `NEMOCHONK_CONTEXT_CACHE=0` disables). Image embeddings use a host LRU (`NEMOCHONK_IMAGE_CACHE_MB`, default 256 MiB). Vision weights are installed only while encoding and share LLM-resident hashes.
- Single-request/batch-1 runtime. The package contains 66 Craft HMMs (34 LLM + 32 vision), requires an XH2 device with the 47.9 GiB package pool, and copies a ~6.4 GB CPU MXFP4 expert asset. DFlash/MTP draft paths are not part of the production package.
- NemoChonk is a thinking model: runtime `generate`/`generate_messages` and the NemoChonk OpenAI server default to a **16,384-token** generation budget (generic OpenAI handlers still default to 128 unless configured).
- See [Craft backend](../../exporter/craft.md), [CLI reference](../../reference/cli.md), and [getting started](../../getting-started.md).
