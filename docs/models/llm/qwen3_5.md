# Qwen3.5 Vision-Language Model

## Supported Model Types

| Model type | Default model | Layers | Context / buckets | Constraints & backends |
|---|---|---:|---|---|
| `qwen3_5_0.8b` | `Qwen/Qwen3.5-0.8B` | 24 | 65536; 256, 1 | `transformers >= 5.0.0`; `craft` |
| `qwen3_5_2b` | `Qwen/Qwen3.5-2B` | 24 | 65536; 256, 1 | `transformers >= 5.0.0`; `craft` |
| `qwen3_5_4b` | `Qwen/Qwen3.5-4B` | 32 | 65536; 256, 1 | `transformers >= 5.0.0`; `craft` |
| `qwen3_5_9b` | `Qwen/Qwen3.5-9B` | 32 | 65536; 256, 1 | `transformers >= 5.0.0`; `craft` |
| `qwen3_5_27b` | `Qwen/Qwen3.5-27B` | 64 | 65536; 256, 1 | `transformers >= 5.0.0`; `craft` |

## Submodules and Full Export Command

| Stage | Bucket/profile | Artifact kind | Runtime purpose |
|---|---|---|---|
| `vision_encoder` | single-bucket dynamic ViT | Native Craft | vision tower and merger |
| `llm` | prefill `[256]`, decode `[1]` | Native Craft | hybrid text decoder and LM head |

```bash
tiiny-export --model-type qwen3_5_4b --model-dir /models/Qwen3.5-4B --output-name qwen3.5-runtime
```

## Model Module Partitioning

- **Runtime:** tokenization, image resize/patch preparation, position interpolation, separate `time_position_ids` / `height_position_ids` / `width_position_ids` (published under `text_position_inputs`; text-only requests pass matching sequential positions), `linear_mask` for padded prefill, embedding insertion, sampling and cache/state bookkeeping.
- **Exported Graph:** `vision_encoder` (consumes `hidden_states`, `pos_indices`, `pos_weights`, `rotary_pos_ids`, `attention_mask` and `valid_patch_mask`; returns `merged_hidden_states`) and `llm` (hybrid Gated DeltaNet + full-attention decoder, final norm and LM head; prefill uses `GDRBlockTriInverse` / `GDRChunkScan` updating recurrent state in place, decode uses `GDRRecurrentScan` returning updated recurrent state, both return convolution states, and full-attention KV caches update in place).
- **Copied Assets:** `token_embedding.safetensors`, tokenizer files and `generation_config.json` (generated if absent).

## Notes and Limitations

- Checkpoints must contain `vision_config` and `model.visual.*` safetensors weights; vision dimensions must be multiples of `patch_size * spatial_merge_size`.
- Text weights default to 4-bit `ssfp` (`--int8` selects 8-bit); vision uses 8-bit `ssfp` independently of `--int8`. Quant groups are `attention` and `mlp`.
- Context and KV cache capacity are capped at 65536; padded prefill requires `linear_mask`, and the compiler and runtime must support `GDRBlockTriInverse`, `GDRChunkScan` and `GDRRecurrentScan`.
- Packaging requires `vision_encoder` and both `llm` buckets; validate quantized mixed text/vision accuracy on target checkpoints before deployment.
- See [Craft backend](../../exporter/craft.md), [CLI reference](../../reference/cli.md), [shared LLM ABI](../common/llm-abi.md), and [RoPE conventions](../common/rope.md).

## License and Attribution

Reviewed on 2026-10-23. Code attribution and checkpoint terms are separate. This section records verified upstream references; it does not grant a license for tiiny_export's original additions or certify release readiness. See the packaged [LLM attribution inventory](../../../tiiny_export/exporters/llm/THIRD_PARTY_NOTICES.txt) and [license origins/checksums](../../../tiiny_export/exporters/llm/licenses/sources.json).

### Code Sources

Transformers model references below use [v5.16.1, `93c8b7b48596`](https://github.com/huggingface/transformers/tree/93c8b7b485963a10800c91f55304db6be211c2bd); its [Apache-2.0 license and copyright statement](../../../tiiny_export/exporters/llm/licenses/LICENSE.transformers.txt) accompany the Python package. References identify the reviewed implementation, not the unrecorded original copy revision.

| Local scope | Upstream reference | Attribution / local changes |
|---|---|---|
| [qwen3_5/craft/](../../../tiiny_export/exporters/llm/qwen3_5/craft) | [qwen3_5/modeling_qwen3_5.py](https://github.com/huggingface/transformers/blob/93c8b7b485963a10800c91f55304db6be211c2bd/src/transformers/models/qwen3_5/modeling_qwen3_5.py), [qwen3_5_moe/modeling_qwen3_5_moe.py](https://github.com/huggingface/transformers/blob/93c8b7b485963a10800c91f55304db6be211c2bd/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py) | Native Craft declarations implement Qwen3.5 forward computation. |

### Default Checkpoint Terms

These rows cover only the default identifiers in the family's `specs.py`. Revision links freeze the evidence reviewed here; the exporter still loads the caller's local checkpoint and does not pin it to these revisions. A custom checkpoint needs its own review.

| Checkpoint / reviewed revision | Declared terms | Evidence |
|---|---|---|
| `Qwen/Qwen3.5-0.8B` — `2fc06364715b` | apache-2.0 | [model card](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/2fc06364715b967f1860aea9cf38778875588b17/README.md), [LICENSE](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/2fc06364715b967f1860aea9cf38778875588b17/LICENSE) |
| `Qwen/Qwen3.5-2B` — `15852e8c1636` | apache-2.0 | [model card](https://huggingface.co/Qwen/Qwen3.5-2B/blob/15852e8c16360a2fea060d615a32b45270f8a8fc/README.md), [LICENSE](https://huggingface.co/Qwen/Qwen3.5-2B/blob/15852e8c16360a2fea060d615a32b45270f8a8fc/LICENSE) |
| `Qwen/Qwen3.5-4B` — `851bf6e806ef` | apache-2.0 | [model card](https://huggingface.co/Qwen/Qwen3.5-4B/blob/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a/README.md), [LICENSE](https://huggingface.co/Qwen/Qwen3.5-4B/blob/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a/LICENSE) |
| `Qwen/Qwen3.5-9B` — `c20223623576` | apache-2.0 | [model card](https://huggingface.co/Qwen/Qwen3.5-9B/blob/c202236235762e1c871ad0ccb60c8ee5ba337b9a/README.md), [LICENSE](https://huggingface.co/Qwen/Qwen3.5-9B/blob/c202236235762e1c871ad0ccb60c8ee5ba337b9a/LICENSE) |
| `Qwen/Qwen3.5-27B` — `fc05daec18b0` | apache-2.0 | [model card](https://huggingface.co/Qwen/Qwen3.5-27B/blob/fc05daec18b0a78c049392ed2e771dde82bdf654/README.md), [LICENSE](https://huggingface.co/Qwen/Qwen3.5-27B/blob/fc05daec18b0a78c049392ed2e771dde82bdf654/LICENSE) |

### Distribution Scope

The source/wheel attribution inventory does not automatically accompany generated runtime packages. Before sharing ONNX/HMM, embeddings, tokenizer/processor assets or copied scripts, review the actual checkpoint revision and carry its applicable license, attribution, NOTICE and use-policy materials. Compilation or quantization does not by itself establish new distribution permissions. Toolchain licensing is reviewed separately from this model page.
