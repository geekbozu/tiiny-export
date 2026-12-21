"""Generic resolver for craft Weight / QuantizationWeight / Constant entries."""

from __future__ import annotations

import fcntl
import hashlib
import inspect
import json
import os
import re
import tempfile
import threading
from collections import Counter, OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from math import prod
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import safe_open

from tiiny_craft.weights.quantization import SEFPQuantizer, SSFPQuantizer
from tiiny_craft.weights.registry import (
    BindingRegistry,
    DerivedConstant,
    QuantizationWeight,
    SEFPWeight,
    Weight,
)


class CraftCompileSamples:
    """Persistent representative snapshots; cache hits need no sample generation.

    Fingerprints hash the raw snapshot in bounded views. SDK compilation rereads
    and verifies the same content only on a miss, before publishing an artifact.
    """

    def __init__(self, resolver: CraftWeightResolver, directory: str | Path) -> None:
        self.resolver = resolver
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        from tiiny_craft.weights import quantization, quantize, sefp

        digest = hashlib.sha256()
        for module in (quantization, quantize, sefp):
            digest.update(Path(module.__file__).read_bytes())
        digest.update(Path(__file__).read_bytes())
        if type(resolver) is not CraftWeightResolver:
            digest.update(inspect.getsource(type(resolver)).encode())
        self.implementation = digest.hexdigest()
        self._lock = threading.RLock()
        self._fp_cache: dict[tuple[Path, int, int, tuple[int, ...], str], str] = {}

    def _path(self, key: str) -> Path:
        resolver = self.resolver
        if key in resolver.constants:
            value = resolver.constants[key].build()
            descriptor = (key, value.shape, value.dtype.str, hashlib.sha256(value.tobytes()).hexdigest())
        elif key in resolver.weights:
            weight = resolver.weights[key]
            descriptor = (resolver._sample_role(weight), weight.shape, weight.dtype)
        else:
            group, field = resolver.quantized.get(key) or resolver.sefp.get(key)
            descriptor = (
                resolver._sample_role(group.source),
                group.source.shape,
                group.bits,
                group.kind,
                field,
                type(group).__name__,
            )
        identity = hashlib.sha256(repr((self.implementation, descriptor)).encode()).hexdigest()
        return self.directory / f"{identity}.npy"

    def __call__(self, key: str) -> np.ndarray:
        path = self._path(key)
        with path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not path.is_file():
                value = self.resolver.sample(key)
                with tempfile.NamedTemporaryFile(dir=self.directory, suffix=".npy", delete=False) as stream:
                    temporary = Path(stream.name)
                    try:
                        np.save(stream, value, allow_pickle=False)
                        stream.close()
                        os.replace(temporary, path)
                    finally:
                        temporary.unlink(missing_ok=True)
        return np.load(path, mmap_mode="r", allow_pickle=False)

    def fingerprint(self, key: str, spec) -> str:
        path = self._path(key)
        if path.is_file():
            try:
                status = path.stat()
            except OSError:
                status = None
            if status is not None:
                cache_key = (path, status.st_mtime_ns, status.st_size, tuple(spec.shape), str(spec.dtype))
                with self._lock:
                    cached = self._fp_cache.get(cache_key)
                if cached is not None:
                    return cached
        value = self(key)
        if value.shape != spec.shape or value.dtype.kind != np.dtype(spec.dtype).kind:
            raise ValueError(f"{key}: persistent compile sample has an incompatible specification")
        digest = hashlib.sha256()
        data = memoryview(value).cast("B")
        for offset in range(0, len(data), 1 << 20):
            digest.update(data[offset : offset + (1 << 20)])
        result = digest.hexdigest()
        try:
            status = path.stat()
        except OSError:
            return result
        cache_key = (path, status.st_mtime_ns, status.st_size, tuple(spec.shape), str(spec.dtype))
        with self._lock:
            self._fp_cache[cache_key] = result
        return result


_QBIN_MAGIC = b"TQBIN001"

_TORCH_DTYPES: dict[str, torch.dtype] = {
    "float16": torch.float16,
    "float32": torch.float32,
    "float64": torch.float64,
    "bfloat16": torch.bfloat16,
    "int8": torch.int8,
    "uint8": torch.uint8,
    "int16": torch.int16,
    "int32": torch.int32,
    "int64": torch.int64,
    "bool": torch.bool,
}


def _write_qbin(path: Path, mantissa: np.ndarray, scale: np.ndarray) -> None:
    """Atomically write an uncompressed (mantissa, scale) cache file without ZIP overhead."""
    m = np.ascontiguousarray(mantissa)
    s = np.ascontiguousarray(scale)
    header = json.dumps(
        {
            "m_shape": list(m.shape),
            "m_dtype": m.dtype.str,
            "s_shape": list(s.shape),
            "s_dtype": s.dtype.str,
            "m_bytes": m.nbytes,
            "s_bytes": s.nbytes,
        },
        separators=(",", ":"),
    ).encode("utf-8")
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".qbin", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(_QBIN_MAGIC)
            stream.write(len(header).to_bytes(4, "little"))
            stream.write(header)
            stream.write(memoryview(m).cast("B"))
            stream.write(memoryview(s).cast("B"))
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def _read_qbin(path: Path, field: str | None = None):
    """Read one or both arrays from an uncompressed ``.qbin`` cache file."""
    with path.open("rb") as stream:
        prefix = stream.read(12)
        if len(prefix) < 12 or prefix[:8] != _QBIN_MAGIC:
            raise ValueError(f"corrupt qbin cache file: {path}")
        header_len = int.from_bytes(prefix[8:12], "little")
        meta = json.loads(stream.read(header_len).decode("utf-8"))
    offset = 12 + header_len
    m_end = offset + int(meta["m_bytes"])
    s_end = m_end + int(meta["s_bytes"])
    if s_end != path.stat().st_size:
        raise ValueError(f"truncated qbin cache file: {path}")

    def load(dtype_key: str, shape_key: str, bytes_key: str, start: int) -> np.ndarray:
        shape = tuple(meta[shape_key])
        array = np.fromfile(path, dtype=np.dtype(meta[dtype_key]), count=int(np.prod(shape)), offset=start)
        if array.size != int(np.prod(shape)):
            raise ValueError(f"truncated qbin cache file: {path}")
        return array.reshape(shape)

    if field == "mantissa":
        return load("m_dtype", "m_shape", "m_bytes", offset)
    if field == "scale":
        return load("s_dtype", "s_shape", "s_bytes", m_end)
    if field is not None:
        raise ValueError(f"unknown qbin field {field!r}")
    return load("m_dtype", "m_shape", "m_bytes", offset), load("s_dtype", "s_shape", "s_bytes", m_end)


class CraftWeightResolver:
    """Read checkpoint tensors, quantize projections and build derived constants."""

    def __init__(
        self,
        model_dir: str | Path,
        registry: BindingRegistry,
        *,
        cache_size: int = 64,
        cache_dir: str | Path | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.weights: dict[str, Weight] = {}
        self.quantized: dict[str, tuple[QuantizationWeight, str]] = {}
        self.sefp: dict[str, tuple[SEFPWeight, str]] = {}
        self.constants: dict[str, DerivedConstant] = {}
        for entry in registry.catalog():
            if isinstance(entry, Weight):
                self.weights[entry.logical or entry.name] = entry
            elif isinstance(entry, QuantizationWeight):
                self.quantized[entry.mantissa.logical or entry.mantissa.name] = (entry, "mantissa")
                self.quantized[entry.scale.logical or entry.scale.name] = (entry, "scale")
            elif isinstance(entry, SEFPWeight):
                self.sefp[entry.mantissa.logical or entry.mantissa.name] = (entry, "mantissa")
                self.sefp[entry.exponent.logical or entry.exponent.name] = (entry, "exponent")
            elif isinstance(entry, DerivedConstant):
                self.constants[entry.name] = entry
            else:
                raise TypeError(f"unsupported registry entry {entry!r}")
        self._index = self._load_index()
        self._raw: dict[str, np.ndarray] = {}
        self._payloads: OrderedDict[tuple, tuple[np.ndarray, np.ndarray]] = OrderedDict()
        self._sefp_payloads: OrderedDict[tuple, tuple[np.ndarray, np.ndarray]] = OrderedDict()
        self._compile_payloads: OrderedDict[tuple, tuple[np.ndarray, np.ndarray]] = OrderedDict()
        self._cache_size = max(0, cache_size)
        self.parameter_bindings = dict(registry.parameter_bindings)
        self.operand_bindings = dict(registry.operand_bindings)
        self.parameter_specs = {item.parameter: item.parameter_spec for item in self.operand_bindings.values()}
        self.cache_dir = None if cache_dir is None else Path(cache_dir)
        self._cache_implementation = ""
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            from tiiny_craft import parameter_binding
            from tiiny_craft.weights import quantization, quantize, ssfp

            implementation = hashlib.sha256()
            for module in (parameter_binding, quantization, quantize, ssfp):
                implementation.update(Path(module.__file__).read_bytes())
            # Version the resolver/quantization logic explicitly; hashing this whole
            # file invalidated every cached weight after unrelated resolver edits.
            implementation.update(b"weight-resolver-cache-v2")
            self._cache_implementation = implementation.hexdigest()
            self._legacy_cache_implementations = (
                "6dc2484a50867372eb124707c548d32da50078f62d10afbe684f67c590a39231",
            )
        else:
            self._legacy_cache_implementations = ()
        self._lock = threading.RLock()
        self._group_locks: dict[tuple, threading.Lock] = {}
        self._fingerprints: dict[tuple, str] = {}
        self._safetensors_headers: dict[Path, tuple[int, dict[str, Any]]] = {}
        self._fingerprint_store_loaded = False
        self._fingerprint_store: dict[str, str] = {}
        self._fingerprint_batch_depth = 0
        self._pending_fingerprints: dict[str, str] = {}
        self.reads: Counter[str] = Counter()

    def _group_lock(self, key: tuple) -> threading.Lock:
        with self._lock:
            lock = self._group_locks.get(key)
            if lock is None:
                lock = threading.Lock()
                self._group_locks[key] = lock
            return lock

    def _fingerprint_store_path(self) -> Path | None:
        return None if self.cache_dir is None else self.cache_dir / "_source_fingerprints.json"

    def _load_fingerprint_store(self) -> None:
        with self._lock:
            if self._fingerprint_store_loaded:
                return
            self._fingerprint_store_loaded = True
            store_path = self._fingerprint_store_path()
            if store_path is None or not store_path.is_file():
                return
            try:
                data = json.loads(store_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return
            if isinstance(data, dict):
                self._fingerprint_store = {str(k): str(v) for k, v in data.items()}

    @contextmanager
    def batch_fingerprints(self) -> Iterator[None]:
        """Defer ``_source_fingerprints.json`` disk writes until leaving the outermost batch."""
        with self._lock:
            self._fingerprint_batch_depth += 1
        try:
            yield
        finally:
            should_flush = False
            with self._lock:
                self._fingerprint_batch_depth -= 1
                should_flush = self._fingerprint_batch_depth == 0
            if should_flush:
                self.flush_fingerprints()

    def flush_fingerprints(self) -> None:
        """Atomically merge and persist all pending source fingerprints to disk once."""
        store_path = self._fingerprint_store_path()
        if store_path is None:
            with self._lock:
                self._pending_fingerprints.clear()
            return
        with self._lock:
            if not self._pending_fingerprints:
                return
            pending = dict(self._pending_fingerprints)
            self._pending_fingerprints.clear()
        lock_path = store_path.with_suffix(".lock")
        with lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            merged: dict[str, str] = {}
            if store_path.is_file():
                try:
                    existing = json.loads(store_path.read_text(encoding="utf-8"))
                    if isinstance(existing, dict):
                        merged.update(existing)
                except (OSError, json.JSONDecodeError):
                    pass
            merged.update(pending)
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=self.cache_dir, suffix=".json", delete=False
            ) as stream:
                temporary = Path(stream.name)
                try:
                    json.dump(merged, stream, sort_keys=True)
                    stream.flush()
                    os.replace(temporary, store_path)
                finally:
                    temporary.unlink(missing_ok=True)

    def _persist_fingerprint(self, store_key: str, value: str) -> None:
        with self._lock:
            self._fingerprint_store[store_key] = value
            self._pending_fingerprints[store_key] = value
            batched = self._fingerprint_batch_depth > 0
        if not batched:
            self.flush_fingerprints()

    def _get_safetensors_header(self, resolved: Path) -> tuple[int, dict[str, Any]]:
        """Cache parsed safetensors JSON header and data base offset per shard file."""
        with self._lock:
            cached = self._safetensors_headers.get(resolved)
        if cached is not None:
            return cached
        with self._group_lock(("st_header", resolved)):
            with self._lock:
                cached = self._safetensors_headers.get(resolved)
            if cached is not None:
                return cached
            with resolved.open("rb") as stream:
                length = int.from_bytes(stream.read(8), "little")
                header = json.loads(stream.read(length))
            entry = (8 + length, header)
            with self._lock:
                self._safetensors_headers[resolved] = entry
            return entry

    def source_fingerprint(self, name: str) -> str:
        """Hash tensor bytes and specification, independently of shard filenames.

        Caches exact content hashes by (realpath, size, mtime_ns, ctime_ns, tensor_name)
        in ``cache_dir`` so warm runs avoid re-reading multi-GB checkpoint payloads.
        """
        path, tensor_name = self._checkpoint_location(name)
        resolved = path.resolve()
        status = resolved.stat()
        identity = (resolved, tensor_name, status.st_size, status.st_mtime_ns, status.st_ctime_ns)
        with self._lock:
            cached_mem = self._fingerprints.get(identity)
        if cached_mem is not None:
            return cached_mem
        store_key = f"{resolved}|{tensor_name}|{status.st_size}|{status.st_mtime_ns}|{status.st_ctime_ns}"
        self._load_fingerprint_store()
        with self._lock:
            cached = self._fingerprint_store.get(store_key)
            if cached is not None:
                self._fingerprints[identity] = cached
                return cached
        base_offset, st_header = self._get_safetensors_header(resolved)
        header = st_header[tensor_name]
        start, stop = header["data_offsets"]
        digest = hashlib.sha256(json.dumps((header["shape"], header["dtype"])).encode())
        with resolved.open("rb") as stream:
            stream.seek(base_offset + start)
            remaining = stop - start
            while remaining:
                chunk = stream.read(min(remaining, 8 << 20))
                if not chunk:
                    raise ValueError(f"{name}: truncated checkpoint tensor")
                digest.update(chunk)
                remaining -= len(chunk)
        result = digest.hexdigest()
        with self._lock:
            self._fingerprints[identity] = result
        self._persist_fingerprint(store_key, result)
        return result

    def _weight_cache_path(self, group: QuantizationWeight, *, implementation: str | None = None) -> Path:
        binding = group.source.checkpoint_binding
        if binding is None:
            raise ValueError("persistent parameter caching requires an explicit CheckpointBinding")
        impl = self._cache_implementation if implementation is None else implementation
        identity = (
            binding.fingerprint(self.source_fingerprint),
            group.source.shape,
            group.source.dtype,
            group.bits,
            group.kind,
            group.mantissa.shape,
            group.scale.shape,
            impl,
        )
        digest = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
        return self.cache_dir / f"{digest}.qbin"

    def _weight_cache_paths(self, group: QuantizationWeight) -> tuple[Path, ...]:
        paths = [self._weight_cache_path(group)]
        paths.extend(self._weight_cache_path(group, implementation=impl) for impl in self._legacy_cache_implementations)
        return tuple(paths)

    def describe(self, key: str) -> dict:
        """Expose parameter provenance to the package writer without payload reads."""
        operand = self.operand_bindings.get(key)
        if operand is not None:
            return operand.to_manifest()
        constant = self.constants.get(key)
        if constant is not None:
            return {"constant": constant.to_manifest()}
        return {"constant_key": key}

    def cache_identity(self, key: str) -> str:
        """Stable identity of a resolved weight source for pack-time transform caching."""
        operand = self.quantized.get(key)
        if operand is not None:
            group, kind = operand
            if self.cache_dir is not None and group.source.checkpoint_binding is not None:
                return f"qbin|{self._weight_cache_path(group).name}|{kind}"
            binding = group.source.checkpoint_binding
            source_id = binding.fingerprint(self.source_fingerprint) if binding is not None else group.source.name
            return f"ssfp|{source_id}|{group.bits}|{group.kind}|{kind}"
        sefp = self.sefp.get(key)
        if sefp is not None:
            group, kind = sefp
            binding = group.source.checkpoint_binding
            source_id = binding.fingerprint(self.source_fingerprint) if binding is not None else group.source.name
            return f"sefp|{source_id}|{group.bits}|{group.kind}|{kind}"
        weight = self.weights.get(key)
        if weight is not None:
            binding = weight.checkpoint_binding
            source_id = (
                binding.fingerprint(self.source_fingerprint)
                if binding is not None
                else self.source_fingerprint(weight.name)
            )
            return f"weight|{weight.shape}|{weight.dtype}|{source_id}"
        constant = self.constants.get(key)
        if constant is not None:
            value = np.ascontiguousarray(constant.build())
            digest = hashlib.sha256(value.tobytes()).hexdigest()
            return f"constant|{value.shape}|{value.dtype}|{digest}"
        return f"key|{key}"

    def _load_index(self) -> dict[str, str]:
        index = self.model_dir / "model.safetensors.index.json"
        if index.is_file():
            return json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        return {}

    def _checkpoint_location(self, name: str) -> tuple[Path, str]:
        return self.model_dir / (self._index.get(name) or "model.safetensors"), name

    def source_tensor_meta(self, name: str) -> tuple[str | None, str, list[int], str] | None:
        """Read checkpoint relative path, tensor key, shape, and dtype without loading payload."""
        path, tensor_name = self._checkpoint_location(name)
        if not path.is_file():
            return None
        resolved = path.resolve()
        try:
            rel_path = path.relative_to(self.model_dir).as_posix()
        except ValueError:
            try:
                rel_path = resolved.relative_to(self.model_dir.resolve()).as_posix()
            except ValueError:
                rel_path = path.name
        _, st_header = self._get_safetensors_header(resolved)
        meta = st_header.get(tensor_name)
        if meta is not None:
            return rel_path, tensor_name, [int(dim) for dim in meta["shape"]], str(meta["dtype"])
        if st_header:
            return None
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            tensor_slice = handle.get_slice(tensor_name)
            shape = [int(dim) for dim in tensor_slice.get_shape()]
            dtype = str(tensor_slice.get_dtype())
        return rel_path, tensor_name, shape, dtype

    def source_component(self, name: str, rel_path: str | None) -> str | None:
        """Optional override mapping a checkpoint tensor/file to its logical source_contract component."""
        del name, rel_path
        return None

    def _read_tensor(self, name: str) -> torch.Tensor | None:
        """Read a raw CPU torch.Tensor directly from safetensors without dtype upcast.

        Returns ``None`` when the key is not backed directly by a safetensors entry
        or when an instance overrides ``_read`` (e.g. test monkeypatches), letting
        callers fall back to ``self._read(name, cache=False)``.
        """
        if "_read" in self.__dict__:
            return None
        path, tensor_name = self._checkpoint_location(name)
        if path.suffix != ".safetensors" or not path.is_file():
            return None
        _, st_header = self._get_safetensors_header(path.resolve())
        if tensor_name not in st_header:
            return None
        with self._lock:
            self.reads[name] += 1
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            return handle.get_tensor(tensor_name)

    def _read_as(self, name: str, dtype: str) -> np.ndarray:
        """Read a tensor and cast directly in PyTorch when possible (avoids BF16->FP32->FP16)."""
        tensor = self._read_tensor(name)
        if tensor is not None:
            target_torch = _TORCH_DTYPES.get(dtype)
            if target_torch is not None:
                return tensor.to(target_torch).contiguous().numpy()
            arr = (tensor.float() if tensor.dtype == torch.bfloat16 else tensor).contiguous().numpy()
            return np.ascontiguousarray(arr.astype(dtype, copy=False))
        return self._read(name, cache=False).astype(dtype, copy=False)

    def _read(self, name: str, *, cache: bool = True) -> np.ndarray:
        if cache:
            with self._lock:
                cached = self._raw.get(name)
                if cached is not None:
                    return cached
        with self._lock:
            self.reads[name] += 1
        path, tensor_name = self._checkpoint_location(name)
        if not path.is_file():
            raise FileNotFoundError(f"checkpoint tensor {name!r} not found under {self.model_dir}")
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            tensor = handle.get_tensor(tensor_name)
            if tensor.dtype == torch.bfloat16:
                # NumPy has no native BF16; FP32 preserves every source BF16 value.
                tensor = tensor.float()
            value = tensor.numpy()
        value = np.ascontiguousarray(value)
        if cache:
            with self._lock:
                self._raw[name] = value
        return value

    def prefetch_quantized(self, keys: Iterator[str] | set[str] | list[str] | tuple[str, ...], *, jobs: int = 1) -> int:
        """Warm quantized weight caches in parallel across distinct QuantizationWeight groups.

        Deduplicates by quantization group before dispatching so concurrent threads never
        contend on the same per-group lock while quantizing or hashing checkpoint tensors.
        """
        if jobs <= 1 or self.cache_dir is None:
            return 0
        groups: list[QuantizationWeight] = []
        seen: set[tuple] = set()
        for key in keys:
            operand = self.quantized.get(key)
            if operand is None:
                continue
            group, _ = operand
            if group.source.checkpoint_binding is None:
                continue
            gkey = (group.source.name, group.bits, group.kind, group.experts)
            if gkey not in seen:
                seen.add(gkey)
                groups.append(group)
        if len(groups) < 2:
            return 0

        from concurrent.futures import ThreadPoolExecutor

        def _warm_one(group: QuantizationWeight) -> None:
            paths = self._weight_cache_paths(group)
            path = paths[0]
            legacy_npz = path.with_suffix(".npz")
            if legacy_npz.is_file() or any(candidate.is_file() for candidate in paths):
                return
            with self._group_lock(("ssfp", (group.source.name, group.bits, group.kind, group.experts))):
                with path.with_suffix(".lock").open("a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    if legacy_npz.is_file() or any(candidate.is_file() for candidate in paths):
                        return
                    payload = self._quantize_payload(group)
                    _write_qbin(path, payload[0], payload[1])

        workers = min(jobs, len(groups), 24)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(_warm_one, groups))
        return len(groups)

    def _payload(self, group: QuantizationWeight, field: str | None = None):
        key = (group.source.name, group.bits, group.kind, group.experts)
        with self._lock:
            payload = self._payloads.get(key)
            if payload is not None:
                self._payloads.move_to_end(key)
                return payload if field is None else payload[0 if field == "mantissa" else 1]
        with self._group_lock(("ssfp", key)):
            with self._lock:
                payload = self._payloads.get(key)
                if payload is not None:
                    self._payloads.move_to_end(key)
                    return payload if field is None else payload[0 if field == "mantissa" else 1]
            if self.cache_dir is not None and group.source.checkpoint_binding is not None:
                paths = self._weight_cache_paths(group)
                path = paths[0]
                legacy_npz = path.with_suffix(".npz")
                with path.with_suffix(".lock").open("a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    existing = next((candidate for candidate in paths if candidate.is_file()), None)
                    if existing is not None:
                        if field is not None:
                            return _read_qbin(existing, field)
                        payload = _read_qbin(existing)
                    elif legacy_npz.is_file():
                        with np.load(legacy_npz, allow_pickle=False) as stored:
                            payload = (stored["mantissa"], stored["scale"])
                    else:
                        payload = self._quantize_payload(group)
                        _write_qbin(path, payload[0], payload[1])
            else:
                payload = self._quantize_payload(group)
            if self._cache_size:
                with self._lock:
                    self._payloads[key] = payload
                    self._payloads.move_to_end(key)
                    if len(self._payloads) > self._cache_size:
                        self._payloads.popitem(last=False)
            return payload if field is None else payload[0 if field == "mantissa" else 1]

    def _direct_source_name(self, key: str) -> str | None:
        """Return the single checkpoint tensor key when ``key`` has no checkpoint transforms."""
        binding = self.parameter_bindings.get(key)
        if binding is None:
            return key
        if binding.absolute and isinstance(binding.source, str) and not binding.transforms:
            return binding.source
        return None

    def _quantize_payload(self, group: QuantizationWeight) -> tuple[np.ndarray, np.ndarray]:
        if group.kind == "linear":
            direct = self._direct_source_name(group.source.name)
            if direct is not None:
                tensor = self._read_tensor(direct)
                if tensor is not None:
                    spec = self.parameter_specs.get(group.source.name)
                    if spec is not None and (tuple(tensor.shape) != spec.shape or not tensor.is_floating_point()):
                        raise ValueError(
                            f"{group.source.name}: checkpoint construction plan produced "
                            f"{tuple(tensor.shape)} {tensor.dtype}, expected {spec.shape} {spec.dtype}"
                        )
                    from tiiny_craft.weights._native_quantize import (
                        quantize_ssfp_linear_torch_native,
                    )

                    native = quantize_ssfp_linear_torch_native(
                        tensor,
                        bits=group.bits,
                        align_co=32,
                        source_dtype=group.source.dtype,
                    )
                    if native is not None:
                        return native
                    target_torch = _TORCH_DTYPES.get(group.source.dtype)
                    if target_torch is not None:
                        value = tensor.to(target_torch).contiguous().numpy()
                    else:
                        value = (tensor.float() if tensor.dtype == torch.bfloat16 else tensor).contiguous().numpy()
                        value = value.astype(group.source.dtype, copy=False)
                    quantized = SSFPQuantizer(group.bits, group.kind).quantize(value)
                    return quantized.mantissa, quantized.scale
        if group.source.name in self.parameter_bindings:
            value = self.read_logical(group.source.name)
        elif group.kind == "experts":
            assert group.experts is not None
            value = np.stack(
                [
                    self._read_as(group.source.name.format(expert=index), group.source.dtype)
                    for index in range(group.experts)
                ]
            )
        else:
            value = self._read_as(group.source.name, group.source.dtype)
        quantized = SSFPQuantizer(group.bits, group.kind).quantize(value.astype(group.source.dtype, copy=False))
        return quantized.mantissa, quantized.scale

    def _sefp(self, group: SEFPWeight) -> tuple[np.ndarray, np.ndarray]:
        key = (group.source.name, group.bits, group.kind)
        with self._lock:
            payload = self._sefp_payloads.get(key)
            if payload is not None:
                self._sefp_payloads.move_to_end(key)
                return payload
        with self._group_lock(("sefp", key)):
            with self._lock:
                payload = self._sefp_payloads.get(key)
                if payload is not None:
                    self._sefp_payloads.move_to_end(key)
                    return payload
            quantized = SEFPQuantizer(group.bits, group.kind).quantize(
                self._read_as(group.source.name, group.source.dtype)
            )
            payload = (quantized.mantissa, quantized.exponent)
            if self._cache_size:
                with self._lock:
                    self._sefp_payloads[key] = payload
                    self._sefp_payloads.move_to_end(key)
                    if len(self._sefp_payloads) > self._cache_size:
                        self._sefp_payloads.popitem(last=False)
            return payload

    def __call__(self, key: str) -> np.ndarray:
        weight = self.weights.get(key)
        if weight is not None:
            direct = self._direct_source_name(weight.name)
            if direct is not None:
                value = self._read_as(direct, weight.dtype)
            else:
                value = self.read_logical(weight.name).astype(weight.dtype, copy=False)
            expected_shape, expected_dtype = weight.shape, weight.dtype
        else:
            operand = self.quantized.get(key)
            sefp = self.sefp.get(key)
            if operand is not None:
                group, kind = operand
                value = self._payload(group, kind)
                expected_shape = group.mantissa.shape if kind == "mantissa" else group.scale.shape
                expected_dtype = "int8" if kind == "mantissa" else "float16"
            elif sefp is not None:
                group, kind = sefp
                mantissa, exponent = self._sefp(group)
                value = mantissa if kind == "mantissa" else exponent
                expected_shape = group.mantissa.shape if kind == "mantissa" else group.exponent.shape
                expected_dtype = "int8"
            else:
                constant = self.constants.get(key)
                if constant is None:
                    raise KeyError(f"weight/constant {key!r} is not registered")
                value = constant.build()
                expected_shape, expected_dtype = constant.shape, constant.dtype
        if value.shape != expected_shape or value.dtype != np.dtype(expected_dtype):
            raise ValueError(f"{key}: expected {expected_shape} {expected_dtype}, got {value.shape} {value.dtype}")
        return np.ascontiguousarray(value)

    def read_checkpoint(self, key: str) -> np.ndarray:
        """Read one source tensor; WeightStore applies its explicit binding plan once."""
        return self._read(key, cache=False)

    def read_logical(self, key: str) -> np.ndarray:
        """Resolve semantic weights/constants without constructing quantized operands."""
        binding = self.parameter_bindings.get(key)
        if binding is not None:
            value = binding.evaluate(lambda source: self._read(source, cache=False))
            spec = self.parameter_specs[key]
            if value.shape != spec.shape or value.dtype.kind != np.dtype(spec.dtype).kind:
                raise ValueError(
                    f"{key}: checkpoint construction plan produced {value.shape} {value.dtype}, "
                    f"expected {spec.shape} {spec.dtype}"
                )
            return value
        weight = self.weights.get(key)
        if weight is not None:
            value = (
                weight.checkpoint_binding.evaluate(lambda source: self._read(source, cache=False))
                if weight.checkpoint_binding is not None
                else self._read(weight.name, cache=False)
            )
            if value.shape != weight.shape or value.dtype.kind != np.dtype(weight.dtype).kind:
                raise ValueError(f"{key}: checkpoint weight has an incompatible specification")
            return value
        if key in self.constants:
            return self(key)
        return self._read(key, cache=False)

    @staticmethod
    def _sample_role(weight: Weight) -> str:
        return re.sub(
            r"((?:layers|blocks|block|h|experts|resnets|noise_refiner|context_refiner)\.)\d+(?=\.|$)",
            r"\1*",
            weight.logical or weight.name,
        )

    @classmethod
    def _random_sample(cls, weight: Weight, *, mode: str, bits: int, kind: str) -> np.ndarray:
        role = cls._sample_role(weight)
        descriptor = ("tiiny_craft.compile_sample.v1", role, weight.shape, weight.dtype, mode, bits, kind)
        seed = int.from_bytes(hashlib.sha256(json.dumps(descriptor).encode()).digest()[:8], "little")
        generator = np.random.default_rng(seed)
        value = generator.random(weight.shape, dtype=np.float32)
        value -= 0.5
        value *= 0.2
        if "norm" in role and role.endswith(".weight"):
            value += 1.0
        if weight.dtype != "float16":
            raise ValueError(f"{weight.name}: compile samples require a floating source or a registered quantizer")
        return np.ascontiguousarray(value.astype(weight.dtype))

    def sample(self, key: str) -> np.ndarray:
        """Return deterministic representative parameters, but preserve mathematical constants verbatim."""
        if key in self.constants:
            return np.ascontiguousarray(self.constants[key].build())
        if key in self.weights:
            return self._random_sample(self.weights[key], mode="float", bits=16, kind="parameter")
        operand = self.quantized.get(key) or self.sefp.get(key)
        if operand is None:
            raise KeyError(f"weight/constant {key!r} is not registered")
        group, field = operand
        mode = "ssfp" if isinstance(group, QuantizationWeight) else "sefp"
        role = self._sample_role(group.source)
        identity = (role, group.source.shape, group.source.dtype, mode, group.bits, group.kind)
        with self._lock:
            payload = self._compile_payloads.get(identity)
            if payload is not None and self._cache_size:
                self._compile_payloads.move_to_end(identity)
        if payload is None:
            value = self._random_sample(group.source, mode=mode, bits=group.bits, kind=group.kind)
            if mode == "ssfp":
                quantized = SSFPQuantizer(group.bits, group.kind).quantize(value)
                payload = (quantized.mantissa, quantized.scale)
            else:
                quantized = SEFPQuantizer(group.bits, group.kind).quantize(value)
                payload = (quantized.mantissa, quantized.exponent)
            for array in payload:
                array.setflags(write=False)
            if self._cache_size:
                with self._lock:
                    self._compile_payloads[identity] = payload
                    self._compile_payloads.move_to_end(identity)
                    if len(self._compile_payloads) > self._cache_size:
                        self._compile_payloads.popitem(last=False)
        value = payload[0 if field == "mantissa" else 1]
        expected = group.mantissa if field == "mantissa" else group.scale if mode == "ssfp" else group.exponent
        if value.shape != expected.shape or value.dtype != np.dtype(expected.dtype) or not np.isfinite(value).all():
            raise ValueError(f"{key}: invalid representative quantized operand")
        return np.ascontiguousarray(value)

    def validate_compiled_weights(
        self,
        compiled,
        *,
        registry: BindingRegistry | None = None,
    ) -> dict[str, int]:
        """Reject lost or specialized parameter bindings before reading deployment weights."""
        if registry is None:
            expected = {
                **self.weights,
                **{
                    key: group.mantissa if field == "mantissa" else group.scale
                    for key, (group, field) in self.quantized.items()
                },
                **{
                    key: group.mantissa if field == "mantissa" else group.exponent
                    for key, (group, field) in self.sefp.items()
                },
            }
        else:
            expected = {}
            for entry in registry.catalog():
                if isinstance(entry, Weight):
                    expected[entry.logical or entry.name] = entry
                elif isinstance(entry, QuantizationWeight):
                    expected[entry.mantissa.logical or entry.mantissa.name] = entry.mantissa
                    expected[entry.scale.logical or entry.scale.name] = entry.scale
                elif isinstance(entry, SEFPWeight):
                    expected[entry.mantissa.logical or entry.mantissa.name] = entry.mantissa
                    expected[entry.exponent.logical or entry.exponent.name] = entry.exponent
        retained = set()
        recipes = set()
        for requirement in compiled.weight_requirements:
            if requirement.sources:
                if requirement.transform_id is None:
                    raise ValueError("compiled weight source has no replaceable transform recipe")
                if requirement.program_id is None:
                    # SDK readonly buffers retain their source but need no compiler transform.
                    source = requirement.sources[0]
                    if (
                        len(requirement.sources) != 1
                        or source.checkpoint_key not in self.constants
                        or source.checkpoint_key in expected
                        or source.slot is not None
                        or requirement.layer is not None
                        or requirement.physical_layout is not None
                        or source.dtype != "float16"
                        or not source.shape
                        or any(dim <= 0 for dim in source.shape)
                        or source.shape[-1] % 128
                        or requirement.byte_size != prod(source.shape) * 2
                    ):
                        raise ValueError(
                            f"invalid raw read-only constant storage for {source.checkpoint_key}; "
                            "expected one registered dense FP16 constant with a 128-aligned final dimension"
                        )
                recipes.add(requirement.transform_id)
            for source in requirement.sources:
                key = source.checkpoint_key
                specification = expected.get(key) or self.constants.get(key)
                if specification is None or (source.shape, source.dtype) != (specification.shape, specification.dtype):
                    raise ValueError(f"{key}: compiled source differs from the registered weight/constant")
                retained.add(key)
        missing = set(expected) - retained
        if missing:
            raise ValueError(f"compiled graph lost replaceable parameter slots: {sorted(missing)}")
        return {"parameter_sources": len(expected), "transform_recipes": len(recipes)}


def index_safetensors_dir(root: Path, subfolder: str, default_file: str) -> dict[str, str]:
    """Index checkpoint tensor keys inside ``root / subfolder`` (sharded index or single file)."""
    subdir = root / subfolder
    for name in ("model.safetensors.index.json", "diffusion_pytorch_model.safetensors.index.json"):
        path = subdir / name
        if path.is_file():
            weight_map = json.loads(path.read_text(encoding="utf-8"))["weight_map"]
            return {key: f"{subfolder}/{shard}" for key, shard in weight_map.items()}
    path = subdir / default_file
    if not path.is_file():
        return {}
    with safe_open(str(path), framework="np") as checkpoint:
        return {key: f"{subfolder}/{default_file}" for key in checkpoint.keys()}


def index_safetensors_file(root: Path, filename: str) -> dict[str, str]:
    """Index all tensor keys inside a single safetensors file ``root / filename``."""
    path = root / filename
    if not path.is_file():
        return {}
    with safe_open(str(path), framework="np") as checkpoint:
        return dict.fromkeys(checkpoint.keys(), filename)
