"""Small helpers for the lossless MXFP4 CPU overflow expert asset."""

from __future__ import annotations

from pathlib import Path

from tiiny_export.exporters.llm.nemochonk.int8_asset import int8_record_samples
from tiiny_export.exporters.llm.nemochonk.layout import MXFP4_EXPERT_RECORD_BYTES


def mxfp4_record_samples(
    path: str | Path,
    specs: tuple[tuple[str, int, int], ...],
) -> list[dict[str, object]]:
    return int8_record_samples(path, specs, record_bytes=MXFP4_EXPERT_RECORD_BYTES)
