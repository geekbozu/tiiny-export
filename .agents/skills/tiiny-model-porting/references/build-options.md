# Build options and toolchain workflow

## `llm_opt` vs `cache_hmfp`

- `default_llm_build_options` historically set `llm_opt=cache_hmfp`; exporting
  logical FP16 KV with `cache_hmfp=False` silently disabled `llm_opt` and could
  produce huge C++/slow compile.
- Now accepts explicit `llm_opt=`; Qwen4 passes `llm_opt=True` regardless.
- `tcim/builder/build_option.py` sets `auto_hmfp_cache=True` when a block has no
  explicit packed `CacheSpec` (`all(spec.packing is None for spec in caches)`),
  which can convert plain prefill KV inputs to INT8 while sparse decode wants
  FP16. Make cache specs explicit/matching and inspect `ports.json` /
  `readhmm --input` on both bucket HMMs before deploying.

## Official parity build flags

Target: `target=xh2`, `opt_level=2`, `cpp-v2`, `flash_attention=2`,
`intrinsic_mode`, `llm_opt`, `ncore=2`, `jobs=8–16`, `subgraph_level=0`,
`subgraph_repeat_hint=6`, `moe_device_sharding=ep`, `skip_check=True`,
`weightless_hmm=True` (strip HMM).

- `subgraph_level=2` segfaults `--tiling-flow`; keep 0.
- `ncore=1` is slower (56.1 vs 46.3 ms measured).
- `attention_qkvp=16` and `moe_hmfp_act_bits=16` were no-ops; keep 8-bit.
- Stage-level `native_io`/llvm via ModelBindings is supported; global
  `prepare(..., llvm)` embeds DAG in binary and is rejected; flipping global
  `enable_model_io_connect_in_device` breaks block chaining. Measured stage
  llvm ~48 ms (no win yet).

## Tool-first debugging

- `readhmm --input --output --mem_usage --save_json` dumps official/own ABI.
- `nm -C`, `llvm-objdump`, `strings` on HMM ELF/toolchain primitive libraries
  reveal op contracts; decode unknown RISC-V words manually when needed.
- `tcim/hmcc_converter/xh2_op_converter.py` is authoritative for `xh2.*` shapes/
  attrs.
- Check newer wheels with `uv lock --upgrade-package ...`; inspect HMM0
  compatibility date/hash, not only `build_option`.
