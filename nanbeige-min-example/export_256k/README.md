# Nanbeige 256K export command (large-context compile patch)

`patch_large_ctx.py` is required on a 24 GB host: HMCC's interpreter would otherwise
allocate ~47 GB for the dataflow entry template's 88 FP16 KV-cache input ports at
262144 tokens. It compiles only that unused entry template with 64-token cache shapes
and patches `model.json` back to 262144; `sitecustomize.py` applies it in export
worker processes too.

Run from the container (adjust env vars for your checkout/model paths):

```bash
MSYS_NO_PATHCONV=1 docker exec -w /work/tiiny-export/nanbeige-min-example/export_256k \
  tiiny-export bash -lc '
  TIINY_SKIP_DEVICE_CHECK=1 \
  PYTHONPATH=/work/tiiny-export/nanbeige-min-example/export_256k:/opt/python:$PYTHONPATH \
  /opt/venv/bin/python run_export_large_ctx.py'
```

Environment overrides: `TIINY_WORK_ROOT` (default `/work`), `NANBEIGE_GGUF`,
`NANBEIGE_TOKENIZER_DIR`, `NANBEIGE_DFLASH_GGUF`, `TIINY_PROJECT_ROOT` (default
`/opt/work`), `NANBEIGE_OUTPUT_NAME`, `NANBEIGE_MAX_CONCURRENT`.

Outputs go to `<TIINY_PROJECT_ROOT>/<work-dir>/...` and `output/<name>` per the normal
CLI. Device check still has to pass on real hardware before trusting a package
(vendor patch skips golden device-check emulator only).
