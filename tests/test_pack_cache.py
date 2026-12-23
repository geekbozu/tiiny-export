"""Pack cache and quantized-weight cache helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from tiiny_export.exporters.common.craft.pack_cache import (
    read_cached_transform,
    store_cached_transform,
    transform_cache_path,
)
from tiiny_export.exporters.common.craft.weights import _read_qbin, _write_qbin


def test_read_qbin_selects_requested_field(tmp_path: Path) -> None:
    path = tmp_path / "weights.qbin"
    mantissa = np.arange(12, dtype=np.int8).reshape(3, 4)
    scale = np.array([0.5, 1.0, 2.0], dtype=np.float16)
    _write_qbin(path, mantissa, scale)
    assert np.array_equal(_read_qbin(path, "mantissa"), mantissa)
    assert np.array_equal(_read_qbin(path, "scale"), scale)
    mantissa_out, scale_out = _read_qbin(path)
    assert np.array_equal(mantissa_out, mantissa)
    assert np.array_equal(scale_out, scale)


def test_transform_cache_is_content_deduplicated(tmp_path: Path) -> None:
    class Resolver:
        cache_dir = tmp_path

        @staticmethod
        def cache_identity(key: str) -> str:
            return "same-source" if key.startswith("alias") else key

    first = transform_cache_path(Resolver(), "pkgsha", "prog", '{"attrs": 1}', ["alias.a"])
    second = transform_cache_path(Resolver(), "pkgsha", "prog", '{"attrs": 1}', ["alias.b"])
    assert first is not None and first == second
    store_cached_transform(first, b"same-payload")
    assert read_cached_transform(second) == b"same-payload"
    assert len(list((tmp_path / "transforms" / "content").glob("*.bin"))) == 1
