"""Tests for NemoChonk checkpoint conversion primitives."""

from __future__ import annotations

import json
import os
import struct
from pathlib import Path

import numpy as np
import pytest
from safetensors import safe_open

from tiiny_export.exporters.llm.nemochonk.checkpoint import dequantize_mxfp4


_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def _scalar_decode(packed: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Independent byte-at-a-time decoder used to check the vectorized path."""
    rows, packed_columns = packed.shape
    output = np.empty((rows, packed_columns * 2), dtype=np.float32)
    for row in range(rows):
        for column in range(output.shape[1]):
            byte = int(packed[row, column // 2])
            code = (byte >> (4 * (column % 2))) & 0x0F
            exponent = int(scales[row, column // 32])
            scale = struct.unpack("<f", struct.pack("<I", exponent << 23))[0]
            output[row, column] = _VALUES[code] * scale
    return output



def test_int8_record_samples_hash_prefix_boundaries(tmp_path=None) -> None:
    if tmp_path is None:
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            return test_int8_record_samples_hash_prefix_boundaries(Path(directory))
    from tiiny_export.exporters.llm.nemochonk.craft.int8_asset import int8_record_samples

    record_bytes = 8
    path = tmp_path / "records.bin"
    path.write_bytes(bytes(range(record_bytes * 5)))
    specs = (("layers.59", 0, 2), ("layers.61", 0, 3))
    samples = int8_record_samples(path, specs, record_bytes=record_bytes)
    assert [item["record"] for item in samples] == [0, 1, 2, 4]
    import hashlib

    for item in samples:
        offset = int(item["record"]) * record_bytes
        assert item["sha256"] == hashlib.sha256(path.read_bytes()[offset : offset + record_bytes]).hexdigest()

def test_dequantize_mxfp4_matches_scalar_for_every_byte() -> None:
    packed = np.arange(256, dtype=np.uint8).reshape(1, 256)
    scales = np.full((1, 16), 127, dtype=np.uint8)
    scales[0, 0::2] = 126
    scales[0, 1::3] = 128

    actual = dequantize_mxfp4(packed, scales)
    expected = _scalar_decode(packed, scales)

    np.testing.assert_array_equal(actual, expected)


def test_dequantize_mxfp4_rejects_invalid_inputs() -> None:
    with pytest.raises(TypeError, match="must both be uint8"):
        dequantize_mxfp4(np.zeros(16, dtype=np.int8), np.zeros(1, dtype=np.uint8))
    with pytest.raises(ValueError, match="scale shape"):
        dequantize_mxfp4(np.zeros(16, dtype=np.uint8), np.zeros(2, dtype=np.uint8))
    with pytest.raises(ValueError, match="encodes NaN"):
        dequantize_mxfp4(np.zeros(16, dtype=np.uint8), np.full(1, 255, dtype=np.uint8))


@pytest.mark.parametrize("projection", ["w1", "w2"])
def test_real_expert_matches_scalar(projection: str) -> None:
    model_dir = os.environ.get("NEMOCHONK_MODEL_DIR")
    if model_dir is None:
        pytest.skip("set NEMOCHONK_MODEL_DIR to run the real-checkpoint fixture")
    root = Path(model_dir)
    index = json.loads((root / "consolidated.safetensors.index.json").read_text())
    prefix = f"layers.5.experts.0.{projection}"
    packed_key = f"{prefix}.weight"
    scale_key = f"{prefix}.weight_scale"
    with safe_open(root / index["weight_map"][packed_key], framework="numpy") as shard:
        packed = shard.get_tensor(packed_key)
        scales = shard.get_tensor(scale_key)

    actual = dequantize_mxfp4(packed, scales)
    expected = _scalar_decode(packed[:1], scales[:1])

    np.testing.assert_array_equal(actual[:1], expected)
    assert np.isfinite(actual).all()


def test_weight_resolver_decodes_paired_mxfp4_sources() -> None:
    model_dir = os.environ.get("NEMOCHONK_MODEL_DIR")
    if model_dir is None:
        pytest.skip("set NEMOCHONK_MODEL_DIR to run the real-checkpoint fixture")
    import tiiny_ir as tir

    from tiiny_craft import CheckpointBinding, OperandBinding
    from tiiny_craft.weights.registry import BindingRegistry
    from tiiny_export.exporters.llm.nemochonk.craft.weights import NemoChonkWeightResolver

    root = Path(model_dir)
    key = "layers.5.experts.0.w1"
    binding = CheckpointBinding((f"{key}.weight", f"{key}.weight_scale"), absolute=True)
    spec = tir.TensorSpec((4096, 768))
    registry = BindingRegistry()
    registry.bind({})
    registry.parameter_bindings[key] = binding
    registry.operand_bindings["test_operand"] = OperandBinding(
        "test_operand", key, spec, spec, binding
    )
    resolver = NemoChonkWeightResolver(root, registry)

    actual = resolver.read_logical(key)

    index = json.loads((root / "consolidated.safetensors.index.json").read_text())
    with safe_open(root / index["weight_map"][f"{key}.weight"], framework="numpy") as shard:
        packed = shard.get_tensor(f"{key}.weight")
        scales = shard.get_tensor(f"{key}.weight_scale")
    expected = dequantize_mxfp4(packed, scales, out_dtype=np.float16)
    np.testing.assert_array_equal(actual, expected)
    assert resolver.source_fingerprint(f"{key}.weight")
    assert resolver.source_fingerprint(f"{key}.weight_scale")

def test_resolver_ssfp4_expert_clipping_matches_reference() -> None:
    model_dir = os.environ.get("NEMOCHONK_MODEL_DIR")
    if model_dir is None:
        pytest.skip("set NEMOCHONK_MODEL_DIR to run the real-checkpoint fixture")
    import tiiny_ir as tir
    from tiiny_craft.weights.quantization import SSFPQuantizer
    from tiiny_export.exporters.common.craft.graph import GraphBuilder
    from tiiny_export.exporters.llm.nemochonk.craft.model import NemoChonkNativeMoE
    from tiiny_export.exporters.llm.nemochonk.craft.weights import NemoChonkWeightResolver

    root = Path(model_dir)
    moe = NemoChonkNativeMoE(prefix="layers.5", expert_ids=(0, 1), bits=4, top_k=1)
    inputs = {"hidden": tir.TensorSpec((1, 1, 768)), "probabilities": tir.TensorSpec((1, 1, 2))}
    builder = GraphBuilder(4)
    graph = tir.GraphBuilder(inputs)
    values = dict(zip(inputs, graph.inputs, strict=True))
    output = graph.call(builder.stage(moe, prefix="moe"), values["hidden"], values["probabilities"])
    component = builder.finish(
        "expert_clip_probe", "llm", graph.build({"y": output}), inputs, {"y": tir.TensorSpec((1, 1, 768))}
    )
    resolver = NemoChonkWeightResolver(root, component.registry, cache_size=0)
    group = resolver.quantized["moe.up.mantissa"][0]
    raw = resolver.read_logical(group.source.name).copy()
    actual_mantissa, actual_scale = resolver._quantize_payload(group)

    groups = raw.shape[-1] // 64
    shaped = raw.reshape(*raw.shape[:-1], groups, 64)
    limit = (np.abs(shaped).max(axis=-1, keepdims=True).astype(np.float32) * 0.9).astype(raw.dtype)
    np.clip(shaped, -limit, limit, out=shaped)
    expected = SSFPQuantizer(4, "experts").quantize(shaped.reshape(raw.shape))
    np.testing.assert_array_equal(actual_mantissa, expected.mantissa)
    np.testing.assert_array_equal(actual_scale, expected.scale)


def test_resolver_ssfp8_scales_match_checkpoint_reference() -> None:
    model_dir = os.environ.get("NEMOCHONK_MODEL_DIR")
    if model_dir is None:
        pytest.skip("set NEMOCHONK_MODEL_DIR to run the real-checkpoint fixture")
    from tiiny_craft.weights.quantization import SSFPQuantizer
    from tiiny_export.exporters.llm.nemochonk.craft.graph import build_gdp_decode_graph
    from tiiny_export.exporters.llm.nemochonk.craft.weights import NemoChonkWeightResolver

    root = Path(model_dir)
    component = build_gdp_decode_graph()
    resolver = NemoChonkWeightResolver(root, component.registry)
    logical = resolver.read_checkpoint("layers.0.attention.wq.weight").astype(np.float16)
    expected = SSFPQuantizer(8, "linear").quantize(logical)
    actual_mantissa = resolver("wq.mantissa")
    actual_scale = resolver("wq.scale")
    np.testing.assert_array_equal(actual_mantissa, expected.mantissa)
    np.testing.assert_array_equal(actual_scale, expected.scale)

    # Independent group-64 minmax / FP16-scale / RNE reference for 32 output rows.
    rows = 32
    source = logical[:rows].astype(np.float32).reshape(rows, logical.shape[1] // 64, 64)
    low, high = source.min(axis=2), source.max(axis=2)
    qmin, qmax = -128, 127
    scale32 = np.maximum(np.maximum(low / qmin, 0), np.abs(high / qmax))
    scale = scale32.astype(np.float16)
    scale[(low == 0) & (high == 0)] = 1
    if np.any(scale == 0):
        quantum = np.nextafter(np.float16(0), np.float16(1))
        scale = np.where(scale == 0, quantum, scale)
    quantized = np.clip(np.rint(source / scale.astype(np.float32)[..., None]), qmin, qmax).astype(np.int8)
    np.testing.assert_array_equal(actual_mantissa[:, :, :rows].transpose(2, 0, 1), quantized)
    np.testing.assert_array_equal(actual_scale[:, 0, :rows].T, scale)

    reconstructed = (
        actual_mantissa[:, :, :rows].astype(np.float32) * actual_scale[:, :, :rows].astype(np.float32)
    ).transpose(2, 0, 1).reshape(rows, logical.shape[1])
    relative_error = np.linalg.norm(reconstructed - logical[:rows].astype(np.float32)) / np.linalg.norm(
        logical[:rows].astype(np.float32)
    )
    assert relative_error < 0.25
