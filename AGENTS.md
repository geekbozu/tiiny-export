# AGENTS.md

Entry guide for coding agents working in `tiinyexport` (Python package `tiiny_export`).

`tiiny_export` turns HuggingFace / native checkpoints into deployable Tiiny Pocket runtime packages using the native **Craft** compiler pipeline (plus CPU ONNX components where declared).

```text
model dir → Craft build-group compilation → CraftBundle (HMM + ports + weights)
          → CPU ONNX export (where declared) → asset copy → config.json + artifacts.json → tokenizer
```

This file is the entry point: task routing, hard rules, and commands. The rules here are the always-visible minimum; procedures live in `.agents/skills/`, shared export techniques in `docs/exporter/`.

## 0. Start Here

1. Read this file.
2. Load the skill that matches the task (section 1) with the `skill` tool **before** editing code — the catalog in the system prompt lists names only, not instructions. Work under `tiiny_export/exporters/<family>/<model>/` also loads `exporter-porting-style`.
3. Read `docs/README.md`, then `docs/architecture.md`, for the pipeline and layer boundaries.
4. Verify claims in source instead of trusting prose:
   - `tiiny_export/exporters/registry.py` — source of truth for supported `--model-type` values and `transformers` version bounds.
   - a family's `specs.py` / `exporter.py` / `config_builder.py` — source of truth for stages, buckets, artifacts, and runtime `config.json` fields.

> Doc note: shared engineering guidance lives under `docs/exporter/`; start with `docs/exporter/README.md` and `docs/exporter/conventions.md`. Treat `docs/` plus this file as the convention source.

## 1. Skill Router

| Phase | Skill | Load when |
|---|---|---|
| Design | `model-export-planning` | Start, port or refactor an exporter; split runtime, CPU ONNX, and native Craft NPU components; design CraftBuildGroup buckets, tiling, quantization config, assets, or runtime `config.json` |
| Design / Build | `xh2-hardware-and-ops` | Understand XH2 hardware engines (TE/VP/NL/DMA/RVV, `VP_RVV_LOCK`, 4 MiB/tile SM), `SATURATE` (`±65504`, `isfinite` caveats) and double-`-65504` mask semantics, RVV-only ops (`Gather`/`Scatter`/bitwise/logical/`CumSum`), native `tiiny_craft` op limits, or non-64-aligned dims |
| Build | `craft-graph-authoring` | Implement or review `<model>/craft/{model,graph,weights,export,specs}.py`: `@program`/`@component` vs `GraphBuilder`, RAII modules, `CraftBuildGroup` schedules, shared KV/state caches, and `CraftWeightResolver` / `TensorTransform` |
| Build | `exporter-porting-style` | Write or review any file under `tiiny_export/exporters/<family>/<model>/`: enforce normative R1–R8 (isolation, SDK-free boundaries, Craft-only NPU, safetensors assets, minimal `config.json`, locked quant defaults, graph style/cache hygiene, ASIC-first validation) |
| Tune | `xh2-precision-tuning` | Diagnose quantization drops, FP16 overflow/underflow, or outlier channels using zero-graph-cost XH2 remedies (Q/K scaling, norm-folded range scaling, AdaLN folding) without blanket 16-bit fallbacks |
| Optimize | `xh2-performance-optimization` | Optimize slow XH2 ASIC execution in strict top-down order using `tiiny_runtime` and Craft diagnostics: runtime/host boundary (`Wall` vs H2D/D2H vs `kernel_seconds`, device-resident state, slice transfers) first -> computation graph fusion/alignment/bit-width/tiling (`preferred_static_attention_config`) second -> single-block/op ASIC isolation and `output.codegen.json` inspection last |
| Diagnose | `export-debugging` | Craft compile/lowering failures, `CraftWeightResolver` mismatches, `ports.json` or KV/state cache errors, shape mismatches, NaN/Inf, numerical diffs, or running ASIC-first verification (never defaulting to slow ISIM) |
| Porting / optimization | `tiiny-model-porting` | Model porting guide and XH2 optimization references: op/cache ABI patterns, ring wrap, CppScalar, TopK/QSA/verify/commit/draft workflows, scripts, measurement discipline, and Qwen4 as reference case |

Each skill lives at `.agents/skills/<name>/SKILL.md`. `exporter-porting-style` is normative for porting rules R1–R8, `xh2-hardware-and-ops` owns XH2 architecture/alignment/operator boundaries, `xh2-precision-tuning` owns precision discipline, `xh2-performance-optimization` owns ASIC profiling and speedup loops, and `export-debugging` owns ASIC-first verification; all skills link into [docs/exporter/](docs/exporter/README.md) and `vendor/tiiny_craft/`. Load every skill that applies — planning + `xh2-hardware-and-ops` + `craft-graph-authoring` + `exporter-porting-style` is a normal combination.

## 2. Repository Map

| Path | Responsibility | Must not contain |
|---|---|---|
| `tiiny_export/cli.py` | `tiiny-export` CLI: subcommands `export`, `stage`, `package`, `list-stages`; path resolution and exporter kwargs | model logic |
| `tiiny_export/exporters/registry.py` | `model_type` → module spec, version bounds, lazy import, `create_exporter`, `list_model_types` | model implementation |
| `tiiny_export/exporters/base_exporter.py` | `BaseExporter`: stage pipeline, packaging, asset helpers | weight loading, dummy inputs, graph rewrites |
| `tiiny_export/exporters/common/` | Shared infra: `component_spec.py` (`ComponentSpec`, `ArtifactRegistry`), `component_pipeline.py` (`BaseComponentPipelineExporter`), `text_exporter.py`, `vision_language_exporter.py`, `runtime_config.py`, `craft/` | per-model special cases |
| `tiiny_export/core/` | Pipeline runner, postprocess copy, diagnostics, display, progress, memory cleanup | model semantics |
| `tiiny_export/exporters/<family>/<model>/` | One exporter per model family: `exporter.py`, `specs.py`, `config_builder.py`, `craft/` | cross-family shared policy |
| `.agents/skills/` | Task skills (`SKILL.md` + `references/`): normative porting rules R1–R8, XH2 architecture & op selection, precision tuning, performance optimization, and ASIC-first debugging | duplicated docs or model logic |
| `tiiny_export/vendor/` | `tiiny_craft` and `tiiny_example` | project changes — see section 5 |
| `docs/` | Maintained documentation tree (see `docs/README.md`) | duplicated source of truth |
| `work_dirs/`, `output/` | Generated export and package output (gitignored) | committed files |

Model families under `tiiny_export/exporters/`: `llm`, `ocr`, `embedding`, `image_gen`, `tts`, `asr`.

Target layout for a model family: `exporter.py` (orchestration only), `specs.py` (topology, buckets, compile options, `ComponentSpec` list), `config_builder.py` (runtime config from `ArtifactRegistry`), and `craft/` (`model.py`, `graph.py`, `weights.py`, `export.py`, `specs.py`). Small exporters keep the same conceptual boundaries with fewer files — do not create empty directories.

## 3. Hard Rules

1. **Pipeline discipline.** Tokenization, sampling, mask construction, cache bookkeeping, tiling windows and request branching stay in the runtime. Export compute-heavy static blocks as native Craft components. `ComponentSpec.kind` is `craft`, `cpu_onnx` or `runtime`; runtime-only pieces are declared, never silently omitted. Craft materializes all declared buckets as one SDK bundle; it must not record fake ONNX paths.
2. **Orchestration stays thin.** `exporter.py` runs stages, records artifacts, packages and builds config. No weight loading, tensor math, or MLIR graph construction belongs there.
3. **Craft-only NPU path.** Every NPU component exports through `craft/` (`CraftBuildGroup` / `CraftBundle`). Do not reintroduce HMONNX/HMCC/`xhquant` dependencies; CPU-only ONNX helpers (`kind="cpu_onnx"`) must stay free of `xhquant`.
4. **Explicit graph & port ABI.** Every Craft graph input, output, and shared cache port must be declared explicitly and match its emitted `ports.json` and `config.json` contract.
5. **Manifest is authoritative.** Every stage updates `artifacts.json` (active HMM paths, weight packages, Craft metadata). Never hand-edit it. `package` requires a complete manifest and must fail explicitly on a partial one.
6. **NPU vector width is 64.** Fix alignment where a tensor is *produced* (weights via `TensorTransform`, embeddings, buckets, host buffers), not where it is consumed, and never by adding a standalone `Pad`/`Concat`/`Slice` purely to align. See `xh2-hardware-and-ops`.
7. **Honest ABI changes.** Any shape or layout change caused by export-time work must be published in the runtime `config.json` and accompanied by the matching runtime update in the same change. Graph and runtime must never disagree silently.
8. **Change style.** Prefer direct, sequential code and narrow explicit fixes; extract a helper only for real cross-call-site reuse, stateful behavior or logic worth isolated validation. Comment only non-obvious graph or ordering constraints. Formatting: `ruff`, line length 120, lint rules `E`, `F`, `I`.
9. **Validate ASIC-first before claiming done.** Verify Craft IR/ports and weight bindings, check topology/semantics quickly in `craft.Session`, and validate quantized numerics directly on **XH2 ASIC** against the source checkpoint on every affected bucket/profile. Never default to the slow ISIM simulator for routine operator/graph iteration when XH2 ASIC is accessible (see `export-debugging`).
10. **Porting style gate.** Before editing a file under an exporter model directory, run the `exporter-porting-style` pre-check; before reporting the change done, run its post-check over the diff. A new R1–R8 violation blocks the change; pre-existing violations are fixed in the files you touch and left alone elsewhere.
11. **Precision discipline (no blanket 16-bit fallback).** Preserve default W4/W8 + SEFP8 (`A8`) + HMFP8 KV contracts. Never blanket-escalate activations or KV caches to 16-bit for minor numerical diffs; exhaust bug checks, real ASIC task evaluation, and zero-graph-cost XH2 remedies in `xh2-precision-tuning` first.

## 4. Human Approval Required

Ask before:

- modifying anything under `tiiny_export/vendor/**`;
- changing an existing `model_type`'s CLI surface;
- renaming or removing stage names, artifact keys, or `config.json` fields that downstream runtime consumers depend on;
- shipping model weights (Linear/Conv/norm) as a runtime asset instead of exporting them as a component.

## 5. Commands

```bash
# `uv sync` installs tiiny-export and tiiny-craft into .venv/bin

# Full export and runtime package
tiiny-export --model-type qwen3_0.6b --model-dir <hf-model-dir> --max-concurrent 1

# Per-group quantization
tiiny-export --model-type gemma4_26b_a4b --model-dir <hf-model-dir> --quant-groups 'attention=8,ffn=4,moe=4'

# Inspect and rerun stages
tiiny-export --model-type <type> list-stages
tiiny-export --model-type <type> stage <name1,name2> --package
tiiny-export --model-type <type> package

# Lint
ruff check tiiny_export
```

Shared options (`--model-type`, `--model-dir`, `--work-dir`, `--output-dir`, ...) come **before** the subcommand; omitting the subcommand runs `export`. See `docs/reference/cli.md`. Useful run flags: `--skip-postprocess`, `--stages`, `--skip-stages`, `--reuse-artifacts`.

## 6. Documentation Duties

- Navigation starts at `docs/README.md`: `architecture.md`, `getting-started.md`, `troubleshooting.md`, `models/`, `reference/cli.md`, `development.md`, `exporter/`, `contributing.md`.
- Model pages live under `docs/models/` and must follow the four required sections and ordering in `docs/contributing.md`.
- Update the affected model page whenever registry entries, specs, stage names, buckets, or dedicated options change; every claim must be traceable to `registry.py`, `specs.py`, the exporter, or its config builder.
- Keep diagnosis aids (`output/<package>/logs/`, `artifacts.json`, failing command, model type) rather than rewriting manifests when reporting failures.
