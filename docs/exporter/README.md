# Exporter Engineering Guides

Start with [Exporter Development](../development.md) for the complete integration flow and the [pipeline architecture](../architecture.md) for package layers.

| Guide | Responsibility | Main topics |
|---|---|---|
| [Conventions](conventions.md) | How files, identifiers and artifacts are named and ordered | Model types, stage names, artifact names, exporter/spec/component layouts, process order |
| [Architecture](architecture.md) | Where code and artifacts belong | Directory responsibilities, component contracts, specs, manifests, packaging |
| [Export Planning](planning.md) | How to split a model for deployment | Runtime/CPU/NPU boundaries, exporter choice, buckets, tiling, precision planning |
| [Graph Optimization](optimization.md) | How to improve a correct graph | Fusion, static computation, output pruning, 64-element alignment, verification and worked cases |
| [Export Debugging](debugging.md) | How to locate and verify a failure | Export/compile errors, numerical comparisons, cache/RoPE/mask/slice checks, quantization regressions |
| [Craft MLIR Backend](craft.md) | Native XH2 Craft backend | Native Craft compilation, component lifecycle, parameter/weight binding, diagnostic IR, precision, limits |
| [XH2 MoE M>1 Parity Report](xh2_moe_block_m_parity_report.md) | Vendor-facing diagnosis of `xh2.moe_block` M=1 vs M>1 accumulation drift | Generated TE command diff, ruled-out knobs, minimal repro, requested compiler fix |

Read a guide for its responsibility; use links for the exact Craft contract or implementation detail instead of maintaining copies of the same rules. Checklists summarize acceptance and link to the owning guide. Debugging examples show how to test a contract rather than redefining it.

Model-specific stages, buckets, options, and limits belong in the [Model Catalog](../models/README.md). [LLM ABI](../models/common/llm-abi.md) and [RoPE in Exported Graphs](../models/common/rope.md) describe shared runtime interfaces and model/layout differences. Environment and package recovery belongs in [Troubleshooting](../troubleshooting.md).

Repository-wide invariants and authorization boundaries remain in [AGENTS.md](../../AGENTS.md). Skills under `.agents/skills/` hold normative task workflows (porting rules R1–R8, XH2 architecture and operator selection, precision tuning, performance optimization, and ASIC-first debugging) with links into these guides and `tiiny_export/vendor/tiiny_craft/`. Historical measurements in worked cases are recorded examples; reproduce them for the current model/toolchain before claiming equivalence or speedups.

- [operator_proof_workflow.md](operator_proof_workflow.md) — toy/operator proof gate before real-pipeline layering, plus official Qwen4 feature checklist.
