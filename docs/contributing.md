# Contributing to Tiiny Export

Thank you for your interest in contributing to Tiiny Export! This guide covers development setup, adding a new model exporter, documentation requirements, and pull request checks.

## Development Setup

Use Python 3.12–3.14 (`>=3.12,<3.15`) and `uv >= 0.8`:

```bash
git clone https://github.com/Tiiny-AI/tiiny-export.git
cd tiiny-export

uv venv --python 3.12
source .venv/bin/activate

# Host setup (CPU + companion compiler wheel + dev tools):
uv sync --extra cpu --extra env --extra dev

# Inside the official Docker image (omit --extra env; /opt already bundles the toolchain):
# uv sync --extra cpu --extra dev
```

Verify the environment:

```bash
python -c "import mlir_hmcc.ir, tcim, tiiny_ir, tiiny_craft; print('OK')"
ruff check tiiny_export
```

## Adding a New Model Exporter

New NPU components target the native **Craft** backend (`tiiny_craft` / `tiiny_ir`). Keep the responsibility boundaries clean:

1. **Register the model type** in `tiiny_export/exporters/registry.py` with explicit `transformers` version bounds.
2. **Create the exporter package** under `tiiny_export/exporters/<family>/<model>/`:
   - `specs.py`: component topology (`ComponentSpec`), buckets/profiles, compile options, and assets.
   - `craft/`: `tiiny_craft` graph builders, weight recipes, and bundle definitions.
   - `exporter.py`: thin stage orchestration (`BaseComponentPipelineExporter`)—no weight loading or graph math here.
   - `config_builder.py`: build the runtime `config.json` from `ArtifactRegistry`.
3. **Follow the repository invariants** in [AGENTS.md](../AGENTS.md) and [docs/exporter/](exporter/README.md):
   - Keep tokenization, sampling, mask construction, cache bookkeeping, and tiling orchestration in the runtime.
   - Align NPU tensors to the 64-element vector width at the producer (weights, embeddings, buckets) rather than inserting standalone alignment pads.
   - Declare all runtime-only or `cpu_onnx` components explicitly in `specs.py`.
4. **Add a model page** under `docs/models/<family>/<model>.md` and link it from `docs/models/README.md`.

## Model Page Template

Every exporter family page under `docs/models/` must include these four sections in order (additional analysis sections may follow):

````markdown
# Model Family

## Supported Model Types
| model type | Default model | Version/resource constraint |

## Submodules and Full Export Command
| Stage | Bucket/profile | Artifact kind | Runtime purpose |

```bash
tiiny-export --model-type <model_type> --model-dir <path-to-hf-model>
```

## Model Module Partitioning
- Runtime-only request logic
- Native Craft components
- CPU ONNX components, if any
- Copied runtime assets

## Notes and Limitations
- Shape/bucket and memory limits
- Required assets and compatibility versions
- Quantization/cache/RoPE/tile constraints
````

Keep all claims traceable to `registry.py`, `specs.py`, the exporter, or `config_builder.py`. Use `Craft`, `CPU ONNX`, or `runtime` as artifact kinds in stage tables, and link shared specs such as [LLM ABI](models/common/llm-abi.md) and [RoPE](models/common/rope.md) instead of repeating them.

## Code Style & Pull Request Checklist

- **Formatting & Lint**: `ruff` with line length `120` and lint rules `E`, `F`, `I`.
- **Before opening a PR**:
  - [ ] `ruff check tiiny_export` passes with no errors.
  - [ ] `git diff --check` is clean (no trailing whitespace or conflict markers).
  - [ ] End-to-end export (`tiiny-export --model-type <type> --model-dir <dir>`) succeeds for affected models/buckets.
  - [ ] `docs/models/` page and `docs/models/README.md` are updated if stages, buckets, CLI options, or model types changed.
  - [ ] No internal URLs, credentials, checkpoints, or generated `work_dirs/` / `output/` artifacts are committed.

## License and Attribution

Tiiny Export's original code is licensed under [Apache-2.0](../LICENSE). When adapting or bundling third-party model code:

- Preserve upstream copyright notices and license texts.
- Update the corresponding `THIRD_PARTY_NOTICES.txt` (and `project.license-files` in `pyproject.toml` if adding new license files).
- Append a `License and Attribution` section to the model page citing the upstream repository, commit/revision, license, and local changes.

## AI-Assisted Documentation

AI drafting is allowed, but verify it against the code before submitting.

Common failure modes: invented parameters/defaults, stale flags or API paths, padding and repeated phrasing, warnings about edge cases that do not exist, generic placeholder models/endpoints, and lossy rewrites that drop constraints, links, or examples during cleanup. Prefer direct prose; avoid filler transitions, "honestly", and repetitive em-dash constructions.

Checklist:

- Every parameter name, default, flag, and file path matches the source code or a verified device/service run.
- Every command or snippet was actually run and produced the stated output; use real registry model names and endpoints rather than placeholders.
- Every relative and external link resolves, and anchors exist.
- Added prose follows the style above and cuts sentences that merely restate headings or visible code.
- For edits, compare with the previous version to ensure no prerequisites, warnings, links, commands, or compatibility constraints were lost.
- A human author has reviewed the final document.
