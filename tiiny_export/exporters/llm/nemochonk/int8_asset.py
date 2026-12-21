"""Small helpers shared by the int8 overflow asset exporter and config builder."""

from __future__ import annotations

import hashlib
from pathlib import Path

from tiiny_export.exporters.llm.nemochonk.layout import INT8_EXPERT_RECORD_BYTES


def int8_record_samples(
    path: str | Path, specs: tuple[tuple[str, int, int], ...], *, record_bytes: int = INT8_EXPERT_RECORD_BYTES
) -> list[dict[str, object]]:
    """Hash the first and last record of every CPU prefix so stale assets fail closed."""
    samples: list[dict[str, object]] = []
    base = 0
    with Path(path).open("rb") as stream:
        for prefix, first, count in specs:
            for record in dict.fromkeys((base, base + count - 1)) if count > 0 else ():
                stream.seek(record * record_bytes)
                digest = hashlib.sha256(stream.read(record_bytes)).hexdigest()
                samples.append({"prefix": prefix, "record": record, "sha256": digest, "first": first})
            base += count
    return samples
