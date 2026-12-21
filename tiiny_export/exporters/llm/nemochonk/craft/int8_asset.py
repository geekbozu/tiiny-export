"""Materialize row-quantized int8 CPU overflow experts with a fixed record file."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from tiiny_export.exporters.llm.nemochonk.int8_asset import int8_record_samples  # noqa: F401
from tiiny_export.exporters.llm.nemochonk.layout import INT8_EXPERT_RECORD_BYTES, RESIDENT_EXPERTS, int8_expert_specs


def _row_quantize(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    amax = np.max(np.abs(values), axis=1)
    scale = (amax / 127.0).astype(np.float32)
    inv = np.where(scale > 0, 1.0 / np.maximum(scale, 1e-30), 0.0).astype(np.float32)
    quantized = np.clip(np.rint(values * inv[:, None]), -127, 127).astype(np.int8)
    return quantized, scale



def _int8_cache_path(resolver, specs, record_bytes: int) -> Path | None:
    cache_dir = getattr(resolver, "cache_dir", None)
    if cache_dir is None:
        return None
    model_dir = Path(resolver.model_dir)
    shards = sorted(
        (path.name, path.stat().st_size, path.stat().st_mtime_ns)
        for path in model_dir.glob("*.safetensors")
    )
    identity = json.dumps([str(model_dir.resolve()), specs, record_bytes, shards], separators=(",", ":"))
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()
    return Path(cache_dir) / "assets" / f"overflow_int8_{digest}.bin"


def _link_or_copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


def materialize_int8_asset(resolver, bundle_root: str | Path, resident: int = RESIDENT_EXPERTS) -> dict[str, str]:
    root = Path(bundle_root)
    root.mkdir(parents=True, exist_ok=True)
    target = root / "overflow_int8.bin"
    specs = int8_expert_specs(resident)
    expected_bytes = sum(count for _, _, count in specs) * INT8_EXPERT_RECORD_BYTES
    cached = _int8_cache_path(resolver, specs, INT8_EXPERT_RECORD_BYTES)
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
        stream.truncate(record * INT8_EXPERT_RECORD_BYTES)

    def build_one(item: tuple[int, str, int]) -> int:
        record_id, prefix, expert = item
        w1 = np.asarray(
            resolver._dequantize_pair(f"{prefix}.experts.{expert}.w1.weight"), dtype=np.float32
        )
        w2 = np.asarray(
            resolver._dequantize_pair(f"{prefix}.experts.{expert}.w2.weight"), dtype=np.float32
        )
        q1, s1 = _row_quantize(w1)
        q2, s2 = _row_quantize(w2)
        payload = (
            q1.tobytes()
            + q2.tobytes()
            + s1.astype("<f4").tobytes()
            + s2.astype("<f4").tobytes()
        )
        if len(payload) != INT8_EXPERT_RECORD_BYTES:
            raise ValueError("unexpected int8 expert record size")
        fd = os.open(str(target), os.O_WRONLY)
        try:
            os.pwrite(fd, payload, record_id * INT8_EXPERT_RECORD_BYTES)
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
        os.unlink(temporary)
        try:
            _link_or_copy(target, Path(temporary))
            os.replace(temporary, cached)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
    return {target.name: target.name}
