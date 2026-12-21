"""Materialize row-quantized int8 CPU overflow experts with a fixed record file."""

from __future__ import annotations

import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .layout import INT8_EXPERT_RECORD_BYTES, RESIDENT_EXPERTS, int8_expert_specs


def _row_quantize(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    amax = np.max(np.abs(values), axis=1)
    scale = (amax / 127.0).astype(np.float32)
    inv = np.where(scale > 0, 1.0 / np.maximum(scale, 1e-30), 0.0).astype(np.float32)
    quantized = np.clip(np.rint(values * inv[:, None]), -127, 127).astype(np.int8)
    return quantized, scale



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


def materialize_int8_asset(resolver, bundle_root: str | Path, resident: int = RESIDENT_EXPERTS) -> dict[str, str]:
    root = Path(bundle_root)
    root.mkdir(parents=True, exist_ok=True)
    target = root / "overflow_int8.bin"
    records: list[tuple[int, str, int]] = []
    record = 0
    for prefix, first, count in int8_expert_specs(resident):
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
    return {target.name: target.name}
