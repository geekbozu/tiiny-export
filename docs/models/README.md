# Model Catalog

Pages are organized by exporter family. Types in one family share implementation, while `specs.py` fixes their model defaults, layers, buckets, and resources.

- [LLM and Vision-Language Families](llm/README.md): index of text, MoE, hybrid, and VLM exporters
- [LLM Porting Playbook](llm/porting-playbook.md): distilled next-model workflow, measured XH2 decode ceiling, and op/compiler findings
- [Nemotron-H / Nemotron 3 Nano 4B](llm/nemotron_h.md): native Mamba2/attention/MLP component export and state validation
- [Qwen3 Text LLM](llm/qwen3.md): dense text decoding on the native Craft MLIR backend
- [Nanbeige 4.3 Text LLM](llm/nanbeige.md): looped dense text decoder, direct GGUF input
- [Llama and MiniCPM5 Text LLM](llm/llama.md)
- [Qwen3 MoE Text LLM](llm/qwen3_moe.md): dense MLP and sparse-MoE decoding on the native Craft MLIR backend
- [Gemma 4 Vision-Language Model](llm/gemma4.md)
- [Gemma 4 E-series Vision-Language Model](llm/gemma4_e.md)
- [Qwen3.5 Vision-Language Model](llm/qwen3_5.md)
- [Qwen3.5 / Qwen3.6 MoE Vision-Language Model](llm/qwen3_5_moe.md)
- [Ministral 3 Text LLM](llm/ministral3.md)
- [GPT-OSS Text LLM](llm/gpt_oss.md)
- [Qwen3-VL](llm/qwen3-vl.md)
- [Qwen3 MoE-VL](llm/qwen3_moe_vl.md)
- [MiniCPM-V 4.5](llm/minicpmv4_5.md)
- [MiniCPM-V 4.6](llm/minicpmv4_6.md)
- [Shared LLM ABI](common/llm-abi.md): bucket capacity, valid lengths, padding and exported input names
- [RoPE Conventions](common/rope.md): table lengths, layouts and shared helpers
- [MiniCPM-OCR 1.0](ocr/minicpm_ocr.md)
- [VLM and OCR Families](ocr/README.md)
- [Embedding and Reranker](embedding/README.md)
- [Qwen3 Embedding](embedding/qwen3_embedding.md)
- [Qwen3 Reranker](embedding/qwen3_reranker.md)
- [Nemotron 3 Embedding](embedding/nemotron_3_embedding.md)
- [Qwen3-VL Embedding](embedding/qwen3_vl_embedding.md)
- [Qwen3-VL Reranker](embedding/qwen3_vl_reranker.md)
- [Image Generation](image-gen/README.md)
- [MOSS Image Base / SFT](image-gen/moss_image.md): independent token buckets and tiled VAE decoding
- [MiniMax-H3 Image](image-gen/minimax-h3-image.md): Craft image DiT, text encoder, vision encoder, and VAE export
- [FLUX.2 Klein](image-gen/flux.md): FLUX.2 Klein 4B/9B image generation and packed edit export
- [FLUX 3 Image Klein](image-gen/flux3_klein.md): scaled flow-map DiT and full-frame image autoencoder
- [Z-Image Turbo](image-gen/z_image_turbo.md): DiT, Qwen3 text encoder, and VAE export (`z_image`, `z_image_turbo`)
- [Anima](image-gen/anima.md): Cosmos/Anima transformer, Qwen3/T5 conditioning, and VAE export
- [ERNIE-Image Turbo](image-gen/ernie_image.md): ERNIE-Image transformer, positional embedding, text encoder, and VAE export
- [Stable Diffusion 3.5 Large](image-gen/stable_diffusion_3_5.md): CLIP, T5, MMDiT transformer, and VAE export
- [Krea2 Turbo](image-gen/krea2.md): rectified-flow DiT, text encoder, and VAE export
- [HiDream O1 Image Dev](image-gen/hidream_o1_image.md): denoiser, reference denoiser, and Qwen3-VL vision encoder export
- [SenseNova U1 / U1.5](image-gen/sensenova.md): multimodal image/prompt/text LLM and pixel-head export
- [Qwen Image 2.1](image-gen/qwenimage21.md): cached conditioning/denoising DiT, Qwen3-VL text/vision, and VAE export

Each Craft build group compiles its declared buckets into HMM graphs, `ports.json`, and unified weight packages. CPU ONNX components are copied as ONNX artifacts when declared;
runtime components supply package assets. Stage tables identify graph components, and package assets are listed separately.

The registry and per-family specs define the supported types, version bounds and export profiles. Family pages describe
commands, runtime responsibilities, limits, package contents, source entry points and available validation.
