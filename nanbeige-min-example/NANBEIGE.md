# Nanbeige 4.3-3B traffic math

Source checkpoints (see `docs/models/llm/nanbeige.md` for full links/revisions):
[Nanbeige/Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) (config/tokenizer),
[Nanbeige/Nanbeige4.3-3B-Q4_K_M.gguf](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF/blob/main/Nanbeige4.3-3B-Q4_K_M.gguf),
and [Nanbeige/Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-Dflash2-GGUF/blob/main/Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf).

Model facts relevant to decode throughput:

| Item | Value |
|---|---|
| Architecture | looped transformer, 22 physical layers x `num_loops=2` = 44 logical layers |
| Hidden size | 3072 |
| GQA | 48 query heads / 8 KV heads, `head_dim=128` |
| Vocab / max context | 166144 / 524288 (exported package context 262144) |
| Quantization | GGUF Q4_K_M -> FP16 safetensors -> SSFP4 (packed W4 in GM) |
| Draft | DFlash2, block size 8, taps at logical layers 1/10/22/32/40 |
| Target verify bucket | 8 tokens (`s8` / `s8_greedy`) |
| Real 1K-4K prompt acceptance | 1.74-2.25 accepted tokens per verify |

Steady-state weight math for the target verify graph:

- ~82.5 MB packed int4 constants per logical layer (dominant linear weights)
- 44 logical layers -> ~3.6 GB packed int4 streamed per forward
- W4 -> W8 expansion -> ~7.2 GB written into SM/WB per forward
- measured expanded destination fill ~125-150 GB/s (2 cores, ~64 expanded B/cycle/core)
- fill floor per s8 verify: ~7.2 GB / 125-150 GB/s = ~48-58 ms
- at ~2.25 accepted tokens/verify: ~3.2 GB expanded per accepted token
  -> ~26 ms/token floor (~39 tok/s)
- measured steady real-prompt decode: 28.6-31.1 tok/s with DFlash2; 15.8-19.1 tok/s
  without speculative decoding

Why the minimal example uses 3072x3072 linear chains: one physical transformer layer's
projection traffic is many 3072x3072-class SSFP4 `PipelinedTe` ops, and the observed
time is dominated by streaming those packed constants through the W4->W8 load engine,
not by TE compute. The probe reproduces that path with synthetic constants of the same
shape/layout, so no checkpoint is required.

Levers that change the floor:

- more accepted tokens per weight load (batching, longer/tree draft, MTP)
- fewer active weight bytes per token (non-looped model, sparse MoE, smaller vocab/width)
- native packed-W4 WB/SM destination (halves destination bytes; not exposed on XH2 today)
