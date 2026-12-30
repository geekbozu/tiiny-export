# Suggested model-porting workflow

A starting checklist for porting a new model to Tiiny XH2 using the `tiiny_*`
stack. Adapt the order to the model; keep the proof gates and production-safety
checks.

## 1. Survey the reference

- Inspect source model architecture: attention types, MoE/FFN, stateful caches,
  normalization, RoPE/MRoPE, vision/audio/embedding components.
- Inspect reference HMM/runtime ABI (`readhmm --save_json`), deviating from
  source assumptions only with evidence.
- Record exact shapes, dtypes, cache layouts/roles, build options, and measured
  reference timings per component (decode/prefill/draft/verify/commit/topk).
- Write down what has to live in runtime (tokenization, sampling, request
  branching, cache bookkeeping) vs NPU (static compute blocks).

## 2. Split the architecture

- NPU Craft components: attention blocks, MoE/MLP, projectors, state updates,
  head/TopK when beneficial.
- CPU ONNX or runtime-only components: tokenization, embeddings lookup if
  streaming, sampling, postprocessing.
- Declare every `ComponentSpec` (`craft`, `cpu_onnx`, `runtime`) honestly; never
  fake ONNX paths or silently omit runtime pieces.
- Choose cache representation early (FP16 vs packed int8/g32e8, guard rows,
  prefill/decode bucket capacities, shared state/tail port shapes).
- For models larger than NPU DDR (~47.9 GiB usable), plan segment splits up front
  (Roofline v3 pattern): balanced super-graph segments (`seg_0..N` + `seg_tail`) each
  an independently loadable bundle, so host RAM holds only the overflow tier
  (cold experts, embeddings) with zero PCIe weight streaming. Export subsets with a
  `--segments` flag and merge dirs before regenerating `artifacts.json`/`config.json`
  — parallelizes across build machines. See `docs/exporter/` mistral5/Roofline-v3 notes
  for the measured placement table.

## 3. Prove operators in focused toys

For each non-obvious operator/cache/state contract:

1. Build a weightless or tiny-weight cache-port graph/proof under
   `output/proofs/<name>/`.
2. Check exact ABI and numerical parity on XH2 against a NumPy/Torch or
   reference-runtime oracle.
3. Run the device-resident timing loop (`model.run(); model.sync()`), report
   median, and compare with reference/per-layer budget.
4. Record traps/fixes and update the relevant op reference.

Keep toys for math/operators only; do not use a 4-layer/40-layer export as a
toy proxy.

## 4. Layer once into the real pipeline

- Wire proven operators/caches into the real full model graph; keep cache specs
  identical across prefill/decode buckets.
- Use raw `valid_length` in the graph ABI; compute wrapped cache positions with
  `CppScalar` modulo capacity (not tensor `hmir.binary`, not `Mod64`).
- Keep whole chains on device; avoid host copies/round-trips between phases.
- Share cache/state via device pointers; share one weight package across
  weightless HMM bundles.
- Keep production package/serving untouched while iterating in separate
  output/work dirs.

## 5. Validate — local-first preflight, then device

- **Before deploying or running on NPU**, prove structural parity locally
  (`references/local-first-parity.md`): compare ports JSON cache entries AND
  actual HMM dtype/shape/format via `readhmm --input/--output --all`; compare
  physical `cache_layouts` strides/blocks/pack_axis; inspect generated IR/C++
  for intended ops/axes/scales. Matching JSON alone is not enough because
  compiler passes (`modify-llm`, `auto_hmfp_cache`) can rewrite physical dtypes.
- Only after local preflight is green: load real prefill/decode sessions with
  `ports_path`, verify shared-cache bind/run, compare short and long prompts
  against reference/dense baseline for numerical coherence, and measure timing;
  run target benchmark/UAT at `--concurrency 1`.
- Use device runs for numerical correctness/coherence and performance; do not
  spend NPU cycles discovering static ABI/dtype/layout mismatches that local
  output inspection can reveal.
- Keep speculative/specialized modes opt-in until they beat the plain baseline
  with no coherence regression.

## 6. Close the loop

- Record numbers in the timing ledger / living status reference.
- Add regression tests for any changed shared operator semantics.
- Update affected docs/model pages with traceable source references.
- Update the op reference and misdiagnosis ledger with every new hard-won
  failure mode.
