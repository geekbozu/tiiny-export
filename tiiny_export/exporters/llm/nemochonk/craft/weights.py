"""NemoChonk checkpoint bindings and MXFP4-aware weight resolution."""

from __future__ import annotations

import hashlib
import json
import re

import numpy as np

from tiiny_craft.weights.quantization import SSFPQuantizer
from tiiny_export.exporters.common.craft.weights import CraftWeightResolver
from tiiny_export.exporters.llm.nemochonk.checkpoint import dequantize_mxfp4


class NemoChonkWeightResolver(CraftWeightResolver):
    """Resolve consolidated tensors, decoding paired MXFP4 sources on demand."""

    # Per-group MSE-optimal clipping for source MXFP4 -> SSFP4; same runtime cost.
    _SSFP4_CLIP_RATIO = 0.9
    _CACHE_POLICY = "nemochonk_ssfp4_clip09_v1"

    def __init__(self, *args, extra_dirs=(), **kwargs) -> None:
        self._extra_dirs = tuple(extra_dirs)
        super().__init__(*args, **kwargs)
        if self.cache_dir is not None:
            self._cache_implementation = hashlib.sha256(
                f"{self._cache_implementation}:{self._CACHE_POLICY}".encode()
            ).hexdigest()
            self._legacy_cache_implementations = tuple(
                hashlib.sha256(f"{legacy}:{self._CACHE_POLICY}".encode()).hexdigest()
                for legacy in self._legacy_cache_implementations
            )

    def _quantize_payload(self, group):
        if group.kind == "experts" and group.bits == 4:
            value = self.read_logical(group.source.name)
            groups = value.shape[-1] // 64
            shaped = value.reshape(*value.shape[:-1], groups, 64)
            limit = (np.abs(shaped).max(axis=-1, keepdims=True).astype(np.float32) * self._SSFP4_CLIP_RATIO)
            limit = limit.astype(value.dtype)
            np.clip(shaped, -limit, limit, out=shaped)
            quantized = SSFPQuantizer(group.bits, group.kind).quantize(shaped.reshape(value.shape))
            return quantized.mantissa, quantized.scale
        return super()._quantize_payload(group)

    @staticmethod
    def _sample_role(weight) -> str:
        name = weight.logical or weight.name
        name = re.sub(r"^nemochonk_[^.]*\.", "", name)
        name = re.sub(r"^b\d+\.", "", name)
        return re.sub(
            r"((?:layers|blocks|block|h|experts|resnets|noise_refiner|context_refiner)\.)\d+(?=\.|$)",
            r"\1*",
            name,
        )

    def _load_index(self) -> dict[str, str]:
        path = self.model_dir / "consolidated.safetensors.index.json"
        if path.is_file():
            index = dict(json.loads(path.read_text(encoding="utf-8"))["weight_map"])
        else:
            index = dict(super()._load_index())
        if self._extra_dirs:
            from pathlib import Path

            from safetensors import safe_open

            for directory in self._extra_dirs:
                for extra in sorted(Path(directory).glob("*.safetensors")):
                    with safe_open(str(extra), framework="np") as handle:
                        for key in handle.keys():
                            index[f"dflash.{key}"] = str(extra)
        return index

    @staticmethod
    def _normalize_expert_source(name: str) -> str:
        """Accept legacy graph source keys lacking the ``experts`` segment."""
        parts = name.split(".")
        for index in range(1, len(parts) - 2):
            if (
                parts[index].isdigit()
                and parts[index - 1] != "experts"
                and parts[index + 1] in ("w1", "w2")
                and parts[index + 2] in ("weight", "weight_scale")
            ):
                return ".".join((*parts[:index], "experts", *parts[index:]))
        return name

    def _checkpoint_location(self, name: str):
        if name.startswith("dflash."):
            from pathlib import Path

            relative = self._index.get(name)
            if relative is None:
                raise FileNotFoundError(f"checkpoint tensor {name!r} not found in DFlash draft")
            path = Path(relative)
            if not path.is_absolute():
                path = self.model_dir / path
            return path, name.removeprefix("dflash.")
        return super()._checkpoint_location(self._normalize_expert_source(name))


    def _read(self, name: str, *, cache: bool = True) -> np.ndarray:
        """Read safetensors through cached headers/mmaps instead of reopening per tensor."""
        if cache:
            with self._lock:
                cached = self._raw.get(name)
                if cached is not None:
                    return cached
        with self._lock:
            self.reads[name] += 1
        path, tensor_name = self._checkpoint_location(name)
        resolved = path.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"checkpoint tensor {name!r} not found under {self.model_dir}")
        base_offset, header = self._get_safetensors_header(resolved)
        meta = header.get(tensor_name)
        if meta is None:
            raise KeyError(tensor_name)
        dtype = meta["dtype"]
        dtypes = {
            "U8": "u1",
            "I8": "i1",
            "I16": "i2",
            "I32": "i4",
            "I64": "i8",
            "F16": "f2",
            "F32": "f4",
            "F64": "f8",
            "BOOL": "b1",
        }
        if dtype not in dtypes:
            return super()._read(name, cache=cache)
        mmaps = self.__dict__.setdefault("_mmaps", {})
        mmapped = mmaps.get(resolved)
        if mmapped is None:
            mmapped = np.memmap(str(resolved), dtype=np.uint8, mode="r")
            mmaps[resolved] = mmapped
        start, stop = meta["data_offsets"]
        array_dtype = np.dtype(dtypes[dtype])
        values = np.frombuffer(
            mmapped,
            dtype=array_dtype,
            count=(stop - start) // array_dtype.itemsize,
            offset=base_offset + start,
        ).reshape(meta["shape"])
        value = np.ascontiguousarray(values)
        if cache:
            with self._lock:
                self._raw[name] = value
        return value

    def _paired_scale(self, name: str) -> str | None:
        name = self._normalize_expert_source(name)
        scale = f"{name}_scale"
        if name.endswith(".weight") and scale in self._index and name in self._index:
            return scale
        return None

    def _dequantize_pair(self, name: str) -> np.ndarray:
        scale = self._paired_scale(name)
        if scale is None:
            raise ValueError(f"{name} is not a paired MXFP4 checkpoint tensor")
        packed = self._read(name, cache=False)
        scales = self._read(scale, cache=False)
        return dequantize_mxfp4(packed, scales, out_dtype=np.float16)

    def _direct_source_name(self, key: str) -> str | None:
        binding = self.parameter_bindings.get(key)
        if binding is not None and any(self._paired_scale(name) is not None for name in binding.sources):
            return None
        return super()._direct_source_name(key)

    def source_fingerprint(self, name: str) -> str:
        scale = self._paired_scale(name)
        if scale is None:
            return super().source_fingerprint(name)
        digest = hashlib.sha256()
        digest.update(b"nemochonk_mxfp4_v1:")
        digest.update(super().source_fingerprint(name).encode())
        digest.update(b":")
        digest.update(super().source_fingerprint(scale).encode())
        return digest.hexdigest()

    def read_checkpoint(self, key: str) -> np.ndarray:
        if self._paired_scale(key) is not None:
            return self._dequantize_pair(key)
        return super().read_checkpoint(key)

    def read_logical(self, key: str) -> np.ndarray:
        binding = self.parameter_bindings.get(key)
        if binding is not None:
            sources = binding.sources
            if len(sources) == 2 and sources[0].endswith(".weight") and sources[1] == f"{sources[0]}_scale":
                return self._dequantize_pair(sources[0])
            if any(self._paired_scale(name) is not None for name in sources) or len(sources) > 2:
                values = tuple(
                    self._dequantize_pair(name)
                    if self._paired_scale(name) is not None
                    else self._read(name, cache=False)
                    for name in sources
                )
                result = values[0] if len(sources) == 1 else values
                for step in binding.transforms:
                    result = step.apply(result)
                if isinstance(result, tuple):
                    raise ValueError("a parameter binding must construct exactly one tensor")
                spec = self.parameter_specs[key]
                if result.shape != spec.shape or result.dtype.kind != np.dtype(spec.dtype).kind:
                    raise ValueError(
                        f"{key}: binding constructed {result.shape} {result.dtype}, expected {spec.shape} {spec.dtype}"
                    )
                return np.ascontiguousarray(result)
        return super().read_logical(key)
