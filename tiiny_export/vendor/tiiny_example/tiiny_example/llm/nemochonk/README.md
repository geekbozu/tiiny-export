# NemoChonk Nano 95B-A7B runtime

```bash
python -m tiiny_example.llm.nemochonk.demo \
  --model-dir /data/tiiny-ops/nemochonk/nemochonk-nano \
  --prompt "Introduce yourself." --max-new-tokens 16
```

Image prompt (the current vision graphs are fixed to 512 patches / 128 merged
tokens; the runtime resizes the image to the matching 16x32 or 32x16 grid):

```bash
python -m tiiny_example.llm.nemochonk.demo \
  --model-dir /data/tiiny-ops/nemochonk/nemochonk-nano \
  --image-path photo.jpg --prompt "Describe the image." --max-new-tokens 16
```

`--use-mtp` runs the native MTP draft layer and reports draft/target match
statistics. The exported text graphs currently use the decode bucket `1`, so
speculative speedup requires exporting larger sequence buckets and a verify
loop.

The runtime needs Python 3.12+, `tiiny-runtime-base`, `torch`, `transformers`,
`safetensors`, `pillow`, and (for Tekken tokenizers) `mistral-common`. Text
weights are installed from the `llm` weight manifest; the `vision_encoder`
package is installed lazily on the first image request. Cold routed experts
`448..511` are read from `overflow_experts.safetensors` and executed on CPU
using cached BF16 copies.
