# Tiiny Export Documentation

- [Architecture](architecture.md): components, artifacts, manifests, and runtime packages.
- TiinyExample [runtime architecture](../tiiny_export/vendor/tiiny_example/docs/architecture.md) and [code style](../tiiny_export/vendor/tiiny_example/docs/code-style.md) for running exported packages.
- [Getting Started](getting-started.md): installation, full exports, stages, and packaging.
- [Troubleshooting](troubleshooting.md): export, compilation, packaging, and numerical issues.
- [Model Catalog](models/README.md): model-family components, limits, commands, and source entry points.
- [CLI Reference](reference/cli.md): commands, options, and artifact workflows.
- [Contributing Documentation](contributing.md): the model-page template and maintenance rules.
- [Exporter Development](development.md): adding exporters and validation.
- [Exporter Engineering Guides](exporter/README.md): export planning, native Craft graphs, numerical debugging, and NPU alignment.
- [Graph Iteration and Batch-Causality Runbook](exporter/iteration-runbook.md): mandatory XH2 causality/op-probe checklist and known failure modes before trusting batched graphs.

For an export, start with Getting Started and the applicable model page. Read Architecture and Exporter Development when changing an exporter. `tiiny_export/exporters/registry.py` (or `tiiny-export --help`) is the source of truth for supported model types.
