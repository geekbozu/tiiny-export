# Local-first parity — make it match before spending NPU runs

Structural parity, ABI matching, layout matching, and reference alignment are
**local work**. Prove them from compiled artifacts, IR, ports JSON, HMM metadata,
and host checks. Deploy to XH2 only after the static checks are green, and use
device runs for what only the device can prove: numerical parity/coherence on
real inputs and resident/end-to-end performance.

## Local preflight gate (before every paired deploy)

1. **Ports/cache ABI diff**: run `scripts/check_cache_ports.py` on all bucket
   ports JSON files. Check cache role set/order, shape, dtype, packing axis,
   `cache_layouts` shape/dtype/encoding/`pack_axis`/strides/blocks/byte_size.
2. **Actual HMM IO metadata diff**: `check_cache_ports.py` only sees JSON
   declarations. Also compare the compiled HMMs directly per bucket, e.g.:
   ```bash
   readhmm --input --all  prefill_graph.strip.hmm
   readhmm --input --all  decode_graph.strip.hmm
   readhmm --output --all prefill_graph.strip.hmm
   readhmm --output --all decode_graph.strip.hmm
   ```
   Check actual dtype/format/shape for every shared cache port. JSON specs can
   still be changed by compiler passes (`modify-llm`, `auto_hmfp_cache`).
3. **Layout/physical-storage match**: equal logical dtype/shape is not enough.
   Compare physical tiled `cache_layouts` (`strides`, `blocks`, `pack_axis`,
   `byte_size`). A cache packed along D vs S can have same int8 dtype and
   different block layouts — unusable as a shared device buffer.
4. **IR/op audit**: inspect generated block MLIR/`output.cpp`/`perf_info.json`
   for intended ops, pack axes, layout conversions, cache update live-ness
   (DCE trap), and mask/scale constants. Also check `cache_layouts` count and
   `hmint.store` shapes for unexpected full-cache or selected-KV materialization
   (for example sparse QSA FP16 caches emitted 8× `[1,1,4096,256]` stores and
   27 MB block stores vs dense ~0.9 MB until single-token updates used
   `only_stage_one=True`, dropping stores to ~10 MB). Host-side toy/reference
   checks catch algebra/reference mistakes before device time.
5. **ABI signature diff**: compare input/output names, order, shapes, dtypes,
   extra ports/tails/state between prefill and decode buckets, and against the
   runtime model/overlay expectations.
6. **Only then deploy/run on XH2**:
   - shared-cache bind/load/run smoke
   - numeric parity/coherence on real prompts
   - device-resident op timing and end-to-end Speed-Bench/UAT

## Why

- NPU deploy/load cycles are expensive (19 GB weight copies, session memory,
  OOM risk) and obscure simple static mismatches.
- Recent traps were all discoverable locally:
  - sparse prefill HMM `arg35` actual dtype INT8 while decode was FP16
    (`ports.json` declaration did not show the compiler rewrite)
  - packed QSA cache same dtype on both sides but different physical layouts
    (`[1,1,256,1]` vs `[1,1,4,64]`)
  - earlier cache role/tail omissions and explicit-int8 spec mismatches
- Device failures that are structural should be converted into a local check
  immediately, so the same class of mismatch is caught before deployment next
  time.

## Evidence discipline

- Keep local proof artifacts (ports JSON, `readhmm` dumps, MLIR/C++ snippets,
  host-check logs) with the step; only then claim "matched".
- Use NPU runs to answer "is it numerically right on device?" and "is it fast?",
  not "are the input dtypes/layouts the same?" — that question belongs to the
  local preflight gate.
- A toy speedup is not a full-graph speedup. Validate attention/select
  decompositions against the actual layer block and its cache callouts; toy
  input layouts let the compiler avoid copies that real layer caches trigger.
