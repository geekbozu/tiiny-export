# Tiiny Model Import Package / Model Blob

Self-built models are distributed to Tiiny as a **`*.tiinymodel.tar.zst`** archive (the “model blob”) or as the equivalent unpacked directory. The Tiiny model service imports the package into its model registry and launches it as a Docker container.

## Package layout

```text
my-model.tiinymodel.tar.zst
├── tiiny-model.json      # first tar member, <= 4 MiB
├── model/                # model payload: config.json, artifacts.json, weights, assets
├── runtime/
│   ├── server.sh         # executable entrypoint (mode 0755)
│   ├── tiiny_example/    # serving code (Python package)
│   └── tiiny_runtime/    # native aarch64 runtime package if not baked into the image
└── image.tar.zst         # docker save of the thin serving image, zstd-compressed
```

The importer also accepts an unpacked package directory with the same contents; distributing the single `.tar.zst` blob is optional for local import.

`tiiny-model.json` example:

```json
{
  "schema_version": 1,
  "model_id": "owner/MyModel-Name",
  "type": "Text Generation",
  "display_name": "MyModel Name",
  "description": "Short description.",
  "input": "Text",
  "output": "Text",
  "params": "7B",
  "capabilities": ["main"],
  "container_port": 8080,
  "load_time": 120,
  "npu_usage": 20,
  "version": 20261223
}
```

- Use `type: "Image-Text-to-Text"` for text+image input models.
- `npu_usage` (or `npu_mb`) reserves NPU memory; the inspect step warns if it is wrong, and changing it later requires delete + re-import.
- `tiiny-model.json` must be the first tar member and no larger than 4 MiB.

`model/` is the exported runtime package (`config.json`, `artifacts.json`, weight manifests/bin, tokenizer/lookup assets, CPU overflow assets if any). It is bind-mounted into the container as `/model`.

`runtime/` is bind-mounted at `/runtime`. `server.sh` typically looks like:

```bash
#!/bin/bash
set -euo pipefail
export PYTHONPATH=/runtime
exec python -m tiiny_example.llm.myfamily.serve \
  --model-dir /model --host 0.0.0.0 --port 8080 --model-name MyModel
```

The gateway expects the server to use a threading HTTP server (not single-threaded `HTTPServer`) and expose `/props` with `n_ctx`:

```python
{"default_generation_settings": {"n_ctx": int(model.context_length)}}
```

## Thin image vs baked image

The recommended layout uses one reusable **thin serving image** containing only the Python base and dependencies. Weights live in `model/`, not in the image.

Example `build/Dockerfile` (built from `build/` so the large model payload is excluded from the Docker build context):

```dockerfile
FROM python:3.12-slim
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu torch==2.16.0
RUN pip install --no-cache-dir numpy==2.3.5 transformers==5.27.1 tokenizers==0.23.3 safetensors==0.8.0 sentencepiece==0.2.3 pillow==13.0.0
ENTRYPOINT ["/bin/bash", "/runtime/server.sh"]
```

On the device, `DOCKER_CONFIG=/tmp/dcfg` is needed when `/root` is read-only.

```bash
sudo -n env DOCKER_CONFIG=/tmp/dcfg docker build -t owner/tiiny-serve:mymodel-20261223 build/
sudo -n env DOCKER_CONFIG=/tmp/dcfg docker save owner/tiiny-serve:mymodel-20261223 \
  | zstd -19 -T0 > package/image.tar.zst
```

A fully baked OCI image containing the weights also works, but costs one image per model and still needs a `model/` entry.

## Build the blob

```bash
cd package
chmod -R u=rwX,go=rX .
tar -cf ../my-model-20261223.tiinymodel.tar \
  tiiny-model.json model runtime image.tar.zst
zstd -19 -T0 ../my-model-20261223.tiinymodel.tar \
  -o ../my-model-20261223.tiinymodel.tar.zst
```

For very large models, `zstd -T0` (fast level) is usually preferable; weights are already packed precision and compress poorly, so the blob is roughly the size of `model/` plus the thin image.

## Import and launch on a Tiiny

The importer exposes:

- `POST /api/v1/models/import/local/inspect` — validate metadata/support first
- `POST /api/v1/models/import/local` — import; returns SSE ending with `event: done`
- `POST /api/v1/models/<encoded-model-id>/launch` — launch with `{"model_id": "..."}`
- `GET /api/v1/models/running` — confirm running state and port
- `POST /api/v1/models/<encoded-model-id>/stop`

Local packages are placed under `/data/backend/tiiny_model_data/import-packages/`; the service sees that directory as `/config/...`. Use the service token and `Host: api.tiiny` header for gateway requests. Check the import transaction/state contract in the deployment runbook before automating imports.

Importing unpacks the package and loads the image into Docker; budget roughly the package size plus image size on `/data`. Workspace `model/` and `runtime/` areড় bind-mounted by the launcher.

## Sharing on Hugging Face

- Host the `.tiinymodel.tar.zst` as a release file (or split it into `.partNN` files with a reassembly script/checksum if Hub upload/file-size limits require it).
- A repo can also ship the unpacked package layout (`model/`, `runtime/`, `build/`, `tiiny-model.json`) so users can build the blob or import the directory locally.
- Include the upstream checkpoint license/attribution, runtime/source notices, package checksums, hardware requirements (e.g. XH2 NPU and required memory), and tested model/runtime versions.
- Verify that any bundled `tiiny_runtime` binary is redistributable; otherwise have users provide it from their Tiiny runtime/base image.

## Gotchas

- Validate the manifest with `inspect` before importing; rejected fields fail after download.
- A failed launch can leave a container named `tiiny_model`; clean it up before retrying.
- Wrong `npu_usage` reserves the wrong NPU share and forces a delete/re-import to correct.
- Single-threaded HTTP servers can wedge the launcher’s readiness probe; use `ThreadingHTTPServer`.
- Do not include runtime state, host paths, secrets, or device-specific backups in the shared package.
