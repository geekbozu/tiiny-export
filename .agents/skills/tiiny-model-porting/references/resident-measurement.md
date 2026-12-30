# Device-resident measurement gate

## Protocol

1. Load HMM with `load_session(..., ports_path=...)`.
2. Set all inputs once (`set_input` / device pointers); zero cache ports.
3. Warm up 3 calls: `model.run(); model.sync()`.
4. Time 20–25 iterations of `model.run(); model.sync()`; report **median**,
   min, max.
5. Leave outputs on device; do not include H2D/D2H in op timing.

Standalone resident timings still include one HMM launch/sync; in-graph fusion
amortizes that launch overhead.

## Two-pass proof gate

1. **Correctness/parity** against NumPy/Torch reference or official ABI on XH2.
2. **Device-resident timing** vs official same-shape component or explicit
   per-layer budget; mark `PROVEN (math), PERF OPEN` when slow.

Toys prove math/operators only. Do not use a 4-layer/40-layer model as a toy
proxy; after operators are proven, layer once into the real 40-layer pipeline
and evaluate with Speed-Bench / OpenAI endpoint (`--concurrency 1`).

## Local-first before device measurement

Structural parity (cache ABI, dtypes, physical layouts, graph signatures,
reference math) is local work: prove it from ports JSON, `readhmm` HMM metadata,
IR/C++, and host checks before deploying. Spend device runs on numerical
coherence and resident/end-to-end performance; if device finds a static mismatch,
fold it into the local preflight immediately. See
[local-first-parity.md](local-first-parity.md).

## Recorded examples (XH2, 2026-12-27)

| Component | Runner wall | Resident median |
|---|---:|---:|
| QSA indexer cache/tail update | 7–12 ms | **0.32–0.36 ms** |
| QSA select_kv + tail + 2051 attention | 13–23 ms | **3.82 ms** |
| Long-context TopK 262144→512 | ~10.2 ms | **9.66 ms** |
| Verify tree/scratch toy | 4–5 ms/case | pending (host copies) |
| Commit ABI toy | 16–42 ms/case | pending (huge host cache copies) |
| Draft_8/12 ABI toy | ~2 ms/case | pending |
| FP16 cache-port write toy + CppScalar | — | **0.398 ms decode / 0.366 ms prefill** |
| HMFP8 cache-port write toy (3 pairs, ring-aware) | — | **0.486 ms decode / 0.514 ms prefill** (ScatterND version was 48.9 ms) |

## Trap

If a toy is slow, first separate runner copy/setup from device execution;
then judge whether the remaining resident op is genuinely too slow. Both cases
happen: QSA cache update is ~95% copy overhead, while long-context TopK is
genuinely ~9.6 ms.

Status ledger and proof artifacts live in `docs/exporter/operator_proof_workflow.md`
and `output/proofs/`.
