"""Nanbeige context build overrides and large-context compiler guard helpers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tiiny_export.exporters import registry
from tiiny_export.exporters.llm.nanbeige.craft.large_ctx import (
    SMALL_CONTEXT,
    restore_model_json,
    should_shrink_template,
    shrink_template_text,
    template_cache_dims,
    template_memory_bytes,
)
from tiiny_export.exporters.llm.nanbeige.exporter import NanbeigeExporter


def _template_text(context: int, caches: int = 88) -> str:
    args = ", ".join(f"%arg{i}: tensor<1x8x{context}x128xf16>" for i in range(caches))
    return f"func.func @sdk_entry({args})"


def test_nanbeige_context_length_config_and_output_name(tmp_path: Path) -> None:
    exporter = NanbeigeExporter(
        "nanbeige4_3_3b",
        project_root=str(tmp_path),
        work_dir="work",
        output_dir="out",
        model_dir=str(tmp_path / "Nanbeige4.3-3B-Q4_K_M"),
        context_length=32768,
    )
    assert exporter.config.context_length == 32768
    assert exporter.output_name == "Nanbeige4.3-3B-Q4_K_M-ctx32k"
    assert exporter._build_component_specs()[0].buckets[0].key == 256


def test_nanbeige_context_length_rejects_unknown_value(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="context_length must be one of"):
        NanbeigeExporter(
            "nanbeige4_3_3b",
            project_root=str(tmp_path),
            work_dir="work",
            output_dir="out",
            model_dir=str(tmp_path),
            context_length=4096,
        )


def test_registry_rejects_context_length_on_unsupported_exporter(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="does not support --context-length"):
        registry.create_exporter(
            "qwen3_0.6b",
            project_root=str(tmp_path),
            work_dir="work",
            output_dir="out",
            exporter_kwargs={"context_length": 32768},
        )


def test_registry_forwards_context_length_to_nanbeige(tmp_path: Path) -> None:
    exporter = registry.create_exporter(
        "nanbeige4_3_3b",
        project_root=str(tmp_path),
        work_dir="work",
        output_dir="out",
        model_dir=str(tmp_path / "Nanbeige4.3-3B"),
        exporter_kwargs={"context_length": 65536},
    )
    assert exporter.config.context_length == 65536
    assert exporter.output_name == "Nanbeige4.3-3B-ctx64k"


def test_large_ctx_template_estimate_depends_on_system_ram() -> None:
    text_256k = _template_text(262144)
    dims = template_cache_dims(text_256k)
    assert len(dims) == 88
    estimated = template_memory_bytes(dims)
    assert 47_000_000_000 < estimated < 48_000_000_000
    assert should_shrink_template(text_256k, 24 * 2**30) is True
    assert should_shrink_template(text_256k, 128 * 2**30) is False
    assert should_shrink_template(_template_text(32768), 24 * 2**30) is False
    assert should_shrink_template(_template_text(131072), 24 * 2**30) is True


def test_large_ctx_shrink_and_restore_model_ports(tmp_path: Path) -> None:
    shrunk = shrink_template_text(_template_text(262144))
    assert shrunk is not None
    small_text, big = shrunk
    assert big == 262144
    assert f"tensor<1x8x{SMALL_CONTEXT}x128xf16>" in small_text
    assert "262144" not in small_text
    assert shrink_template_text(_template_text(SMALL_CONTEXT)) is None

    model_path = tmp_path / "model.json"
    model_path.write_text(json.dumps({
        "Model": {"kernels": [{
            "inputs": [{
                "shape": [1, 8, SMALL_CONTEXT, 128],
                "strides": [0, SMALL_CONTEXT * 128 * 2, 128 * 2, 2],
                "mem_size": 8 * SMALL_CONTEXT * 128 * 2,
                "dtype": {"code": "float", "bits": 16},
            }]
        }]}
    }), encoding="utf-8")
    assert restore_model_json(model_path, big) is True
    port = json.loads(model_path.read_text(encoding="utf-8"))["Model"]["kernels"][0]["inputs"][0]
    assert port["shape"] == [1, 8, big, 128]
    assert port["strides"] == [0, big * 128 * 2, 128 * 2, 2]
    assert port["mem_size"] == 8 * big * 128 * 2
