# LLM and Vision-Language Families

Select a family page for supported model types, stages, bucket capacities, and export commands.

For the cross-model porting workflow, measured XH2 decode ceiling, op/compiler dead ends, and validation ladder, see the [Porting Playbook](porting-playbook.md).

| Family page | Model types | Exporter module | Backends |
|---|---|---|---|
| [Gemma 4](gemma4.md) | `gemma4_12b`, `gemma4_26b_a4b`, `gemma4_31b` | `llm.gemma4` | `craft` |
| [Gemma 4 E-series](gemma4_e.md) | `gemma4_e2b`, `gemma4_e4b` | `llm.gemma4_e` | `craft` |
| [GPT-OSS](gpt_oss.md) | `gpt_oss_20b` | `llm.gpt_oss` | `craft` |
| [Llama / MiniCPM5](llama.md) | `llama_3_1_8b`, `llama_3_2_1b`, `llama_3_2_3b`, `minicpm5_1b` | `llm.llama` | `craft` |
| [MiniCPM-V 4.5](minicpmv4_5.md) | `minicpmv4_5` | `llm.minicpmv4_5` | `craft` |
| [MiniCPM-V 4.6](minicpmv4_6.md) | `minicpmv4_6` | `llm.minicpmv4_6` | `craft` |
| [Ministral 3](ministral3.md) | `ministral_3_3b`, `ministral_3_8b` | `llm.ministral3` | `craft` |
| [Nemotron-H](nemotron_h.md) | `nemotron3_nano_4b` | `llm.nemotron_h` | `craft` |
| [Qwen3](qwen3.md) | `qwen3_0.6b`, `qwen3_4b`, `qwen3_8b` | `llm.qwen3` | `craft` |
| [Nanbeige 4.3](nanbeige.md) | `nanbeige4_3_3b` | `llm.nanbeige` | `craft` |
| [Qwen3 MoE](qwen3_moe.md) | `qwen3_30b_a3b` | `llm.qwen3_moe` | `craft` |
| [Qwen3-VL](qwen3-vl.md) | `qwen3_vl_4b`, `qwen3_vl_8b` | `llm.qwen3_vl` | `craft` |
| [Qwen3 MoE-VL](qwen3_moe_vl.md) | `qwen3_vl_30b_a3b` | `llm.qwen3_moe_vl` | `craft` |
| [Qwen3.5](qwen3_5.md) | `qwen3_5_0.8b`, `qwen3_5_2b`, `qwen3_5_4b`, `qwen3_5_9b`, `qwen3_5_27b` | `llm.qwen3_5` | `craft` |
| [Qwen3.5 / 3.6 MoE](qwen3_5_moe.md) | `qwen3_5_35b_a3b`, `qwen3_6_35b_a3b` | `llm.qwen3_5_moe` | `craft` |

Start with [Getting Started](../../getting-started.md) and [CLI Reference](../../reference/cli.md). For shared input contracts and RoPE layouts, see [LLM ABI](../common/llm-abi.md) and [RoPE Conventions](../common/rope.md). Native Craft exporters standardize weights under `<component>/{weights.bin,weights.bin.json,<stem>.hmm}` with `config.json` `weight_manifests`.
