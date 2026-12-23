# Tiiny Model Import Package Format

Self-built models are distributed to a Tiiny as a `*.tiinymodel.tar.zst` archive (the "model blob") or as an equivalent unpacked directory. The verified reference is a TiinyOS 0.1.62 local import of Nanbeige4.3-3B; adapt identity fields for other models.

## Package layout

```text
nanbeige4.3-3b-20261217.tiinymodel.tar.zst
├── tiiny-model.json      # first tar member, <= 4 MiB
├── model/                # exported package: config.json, artifacts.json, weights, assets
├── runtime/
│   ├── server.sh         # executable entrypoint (mode 0755)
│   ├── tiiny_example/    # serving code (Python package)
│   └── tiiny_runtime/    # native aarch64 runtime package
└── image.tar.zst         # docker save of the thin serving image, zstd-compressed
```

The importer also accepts an unpacked package directory with these contents, as verified by the Nanbeige import. `model/` is bind-mounted at `/model` inside the container; `runtime/` is bind-mounted at `/runtime`.

## Manifest: `tiiny-model.json`

`tiiny-model.json` must be the first tar member and at most 4 MiB. Verified Nanbeige example:

```json
{
  "schema_version": 1,
  "model_id": "geekboy/Nanbeige4.3-3B",
  "type": "Text Generation",
  "display_name": "Nanbeige4.3-3B",
  "description": "Nanbeige4.3-3B Q4_K_M with DFlash2 speculative decoding on the XH2 NPU.",
  "input": "Text",
  "output": "Text",
  "params": "3B",
  "capabilities": ["main"],
  "container_port": 8080,
  "load_time": 120,
  "npu_usage": 20,
  "version": 20261217
}
```

- Use `type: "Image-Text-to-Text"` for text and image input models.
- `npu_usage` (or `npu_mb`) reserves NPU memory. An incorrect value reserves the wrong share, and changing it later requires deleting and re-importing the model.
- `load_time` in the example was a placeholder; the measured launch-to-ready time was about 7 seconds.

## Runtime entrypoint

`runtime/server.sh` must be executable and start the server on `container_port`:

```bash
#!/bin/bash
set -euo pipefail
export PYTHONPATH=/runtime
exec python -m tiiny_example.llm.nanbeige_dflash.serve \
  --model-dir /model --host 0.0.0.0 --port 8080 --model-name Nanbeige4.3-3B
```

The gateway reads `n_ctx` from `GET /props`, which should return:

```json
{"default_generation_settings": {"n_ctx": 262144}}
```

Use a threading HTTP server (`ThreadingHTTPServer`). A single-threaded server can block the launcher's readiness probe.

## Thin serving image

The recommended layout uses one reusable thin image for the Python base and dependencies. Model weights stay in `model/`, not in the image. The verified Nanbeige build context is the `build/` directory so the large payload is excluded:

```dockerfile
FROM python:3.12-slim
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu torch==2.15.0
RUN pip install --no-cache-dir numpy==2.5.5 transformers==5.27.1 tokenizers==0.23.3 safetensors==0.8.0 sentencepiece==0.2.3 pillow==13.0.0 huggingface_hub==2.7.0
ENTRYPOINT ["/bin/bash", "/runtime/server.sh"]
```

On the device, `/root` is read-only, so set `DOCKER_CONFIG=/tmp/dcfg`:

```bash
sudo -n env DOCKER_CONFIG=/tmp/dcfg docker build -t ours/tiiny-serve:nanbeige-20261217 /data/tiiny-ops/nanbeige-build/build
sudo -n env DOCKER_CONFIG=/tmp/dcfg docker save ours/tiiny-serve:nanbeige-20261217 | zstd -19 -T0 > /data/tiiny-ops/nanbeige-build/package/image.tar.zst
cd /data/tiiny-ops/nanbeige-build/package
chmod -R u=rwX,go=rX .
tar -cf ../nanbeige4.3-3b-20261217.tiinymodel.tar tiiny-model.json model runtime image.tar.zst
zstd -19 -T0 ../nanbeige4.3-3b-20261217.tiinymodel.tar -o ../nanbeige4.3-3b-20261217.tiinymodel.tar.zst
```

A fully baked OCI image containing weights also works, but requires one image per model and still needs a `model/` entry.

## Local import API

The service container sees the host at `/host` and `/data/backend/tiiny_model_data` at `/config`. Place the package under `/data/backend/tiiny_model_data/import-packages/`, then call the gateway with the service token and `Host: api.tiiny`:

```bash
POST /api/v1/models/import/local/inspect
{"package_path": "/config/import-packages/nanbeige4.3-3b-20261217.tiinymodel.tar.zst"}

POST /api/v1/models/import/local
{"package_path": "/config/import-packages/nanbeige4.3-3b-20261217.tiinymodel.tar.zst"}

POST /api/v1/models/geekboy%2FNanbeige4.3-3B/launch
{"model_id": "geekboy/Nanbeige4.3-3B"}

GET  /api/v1/models/running
POST /api/v1/models/geekboy%2FNanbeige4.3-3B/stop
```

`inspect` must report `import_support.supported: true`; check warnings before importing. The import call returns a server-sent event stream whose final event is `event: done` with `status: completed`. The Nanbeige verification imported successfully from the unpacked package directory as well as from the `.tiinymodel.tar.zst` blob.

After launch, verify `/v1/chat/completions` with both non-streaming and streaming requests, then confirm the model and port in `GET /api/v1/models/running`.

## Sharing built models

- Host the `.tiinymodel.tar.zst` as a release asset, or split it into `.partNN` files with a reassembly script and checksum when upload or file-size limits require it.
- A repository can also carry the unpacked layout (`model/`, `runtime/`, `build/`, `tiiny-model.json`) with a script that builds the blob.
- Include the upstream checkpoint license and attribution, runtime/source notices, package checksums, hardware requirements, and tested Tiiny/runtime versions.
- Confirm that `tiiny_runtime` may be redistributed in a public blob; otherwise have users supply it from their Tiiny runtime or base image.
- Keep device state, host paths, secrets, and backups out of shared packages.

## Gotchas

- Run `inspect` first; rejected manifest fields fail after the transfer and unpack stage.
- A failed launch can leave a container named `tiiny_model`; remove it before retrying.
- Importing reads and unpacks the package and loads the Docker image, so keep roughly package size plus image size free under `/data`.
- Changing `npu_usage` after import requires deleting and re-importing the model.
