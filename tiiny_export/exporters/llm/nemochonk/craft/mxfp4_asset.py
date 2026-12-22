"""Materialize the lossless source-MXFP4 CPU expert asset."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from tiiny_export.exporters.llm.nemochonk.layout import MXFP4_EXPERT_RECORD_BYTES, RESIDENT_EXPERTS, int8_expert_specs
from tiiny_export.exporters.llm.nemochonk.mxfp4_asset import mxfp4_record_samples  # noqa: F401


def _cache_path(resolver, specs, record_bytes: int) -> Path | None:
    cache_dir = getattr(resolver, "cache_dir", None)
    if cache_dir is None:
        return None
    model_dir = Path(resolver.model_dir)
    shards = sorted(
        (path.name, path.stat().st_size, path.stat().st_mtime_ns)
        for path in model_dir.glob("*.safetensors")
    )
    identity = json.dumps(
        ["mxfp4", str(model_dir.resolve()), specs, record_bytes, shards], separators=(",", ":")
    )
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()
    return Path(cache_dir) / "assets" / f"overflow_mxfp4_{digest}.bin"


def _link_or_copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


def materialize_mxfp4_asset(resolver, bundle_root: str | Path, resident: int = RESIDENT_EXPERTS) -> dict[str, str]:
    root = Path(bundle_root)
    root.mkdir(parents=True, exist_ok=True)
    target = root / "overflow_mxfp4.bin"
    specs = int8_expert_specs(resident)
    expected_bytes = sum(count for _, _, count in specs) * MXFP4_EXPERT_RECORD_BYTES
    cached = _cache_path(resolver, specs, MXFP4_EXPERT_RECORD_BYTES)
    if cached is not None and cached.is_file() and cached.stat().st_size == expected_bytes:
        _link_or_copy(cached, target)
        return {target.name: target.name}
    records: list[tuple[int, str, int]] = []
    record = 0
    for prefix, first, count in specs:
        for expert in range(first, first + count):
            records.append((record, prefix, expert))
            record += 1
    with target.open("wb") as stream:
        stream.truncate(record * MXFP4_EXPERT_RECORD_BYTES)

    def build_one(item: tuple[int, str, int]) -> int:
        record_id, prefix, expert = item
        base = f"{prefix}.experts.{expert}"
        w1p = np.ascontiguousarray(resolver._read(f"{base}.w1.weight", cache=False)).tobytes()
        w2p = np.ascontiguousarray(resolver._read(f"{base}.w2.weight", cache=False)).tobytes()
        w1s = np.ascontiguousarray(resolver._read(f"{base}.w1.weight_scale", cache=False)).tobytes()
        w2s = np.ascontiguousarray(resolver._read(f"{base}.w2.weight_scale", cache=False)).tobytes()
        payload = w1p + w2p + w1s + w2s
        if len(payload) != MXFP4_EXPERT_RECORD_BYTES:
            raise ValueError(f"unexpected MXFP4 expert record size {len(payload)}")
        fd = os.open(str(target), os.O_WRONLY)
        try:
            os.pwrite(fd, payload, record_id * MXFP4_EXPERT_RECORD_BYTES)
        finally:
            os.close(fd)
        return record_id

    with ThreadPoolExecutor(max_workers=8) as pool:
        for _ in pool.map(build_one, records, chunksize=1):
            pass
    if cached is not None:
        cached.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(dir=cached.parent, suffix=".tmp")
        os.close(fd)
        try:
            _link_or_copy(target, Path(temporary))
            os.replace(temporary, cached)
        except OSError:
            Path(temporary).unlink(missing_ok=True)
    return {target.name: target.name}
