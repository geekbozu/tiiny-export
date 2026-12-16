"""Export the Nanbeige 4.3-3B 256K package with the large-context compile patch.

Run with this directory on PYTHONPATH so worker processes also load sitecustomize.py:
  PYTHONPATH=/path/to/nanbeige-min-example/export_256k:/opt/python:$PYTHONPATH \
  TIINY_SKIP_DEVICE_CHECK=1 /opt/venv/bin/python run_export_large_ctx.py

Paths default to our /work layout and can be overridden with the NANBEIGE_* and
TIINY_* environment variables below.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import patch_large_ctx

patch_large_ctx.apply()
from tiiny_export.cli import main

work = os.environ.get("TIINY_WORK_ROOT", "/work")
model = os.environ.get("NANBEIGE_GGUF", f"{work}/models/gguf/Nanbeige4.3-3B-Q4_K_M.gguf")
tokenizer = os.environ.get("NANBEIGE_TOKENIZER_DIR", f"{work}/models/nanbeige-hf")
draft = os.environ.get("NANBEIGE_DFLASH_GGUF", f"{work}/models/gguf/Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf")
project = os.environ.get("TIINY_PROJECT_ROOT", "/opt/work")

sys.argv = [
    "tiiny-export", "--model-type", "nanbeige4_3_3b",
    "--model-dir", model,
    "--tokenizer-dir", tokenizer,
    "--extra-path", draft,
    "--project-root", project, "--work-dir", "work_dirs",
    "--output-dir", "output",
    "--output-name", os.environ.get("NANBEIGE_OUTPUT_NAME", "nanbeige43-3b-256k"),
    "--max-concurrent", os.environ.get("NANBEIGE_MAX_CONCURRENT", "5"),
    "--ui", "plain",
]
main()
