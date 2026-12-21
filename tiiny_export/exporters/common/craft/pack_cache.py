"""Persistent cache for transformed physical weight payloads during Craft packing."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Any, Iterator


def _cache_root(resolver: Any) -> Path | None:
    cache_dir = getattr(resolver, "cache_dir", None)
    if cache_dir is None or not hasattr(resolver, "cache_identity"):
        return None
    root = Path(cache_dir) / "transforms"
    (root / "keys").mkdir(parents=True, exist_ok=True)
    (root / "content").mkdir(parents=True, exist_ok=True)
    return root


def transform_cache_path(
    resolver: Any,
    package_sha256: str,
    program_id: str,
    attrs_json: str,
    source_keys: list[str] | tuple[str, ...],
) -> Path | None:
    """Return the cache pointer path for one compiled transform requirement."""
    root = _cache_root(resolver)
    if root is None:
        return None
    identities = []
    for key in source_keys:
        try:
            identity = resolver.cache_identity(str(key))
        except Exception:
            identity = str(key)
        identities.append(identity)
    payload = json.dumps(
        [package_sha256, program_id, attrs_json, identities],
        separators=(",", ":"),
        sort_keys=True,
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return root / "keys" / f"{digest}.idx"


def _content_path(key_path: Path, weight_hash: str) -> Path:
    return key_path.parent.parent / "content" / f"{weight_hash}.bin"


def read_cached_transform(key_path: Path) -> bytes | None:
    try:
        weight_hash = key_path.read_text(encoding="ascii").strip()
    except OSError:
        return None
    if not weight_hash:
        return None
    content = _content_path(key_path, weight_hash)
    if not content.is_file():
        return None
    try:
        return content.read_bytes()
    except OSError:
        return None


def store_cached_transform(key_path: Path, data: bytes) -> None:
    digest = hashlib.sha256(data).digest()
    weight_hash = hex(int.from_bytes(digest[:8], "little"))
    content = _content_path(key_path, weight_hash)
    lock_path = content.with_suffix(".lock")
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not content.is_file():
            fd, temporary = tempfile.mkstemp(dir=content.parent, suffix=".tmp")
            try:
                with os.fdopen(fd, "wb") as stream:
                    stream.write(data)
                os.replace(temporary, content)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
    fd, temporary = tempfile.mkstemp(dir=key_path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="ascii") as stream:
            stream.write(weight_hash)
        os.replace(temporary, key_path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


@contextlib.contextmanager
def transform_output_cache(resolver: Any, *, jobs: int | None) -> Iterator[None]:
    """Reuse already-packaged physical weight bytes across builds.

    The HMCC transform interpreter holds the GIL and is the dominant pack cost;
    caching its output keyed by transform program/attrs/source fingerprint turns
    repeat packs into bounded disk copy work.
    """
    if not jobs or jobs < 2 or _cache_root(resolver) is None:
        yield
        return

    import mlir_hmcc.interpret as interpret_mod
    import tiiny_ir.xh2.package as package_mod

    original_checkpoint = package_mod._Checkpoint
    original_transform = interpret_mod.ConstantTransformPackage

    class SourceProxy:
        __slots__ = ("checkpoint", "spec")

        def __init__(self, checkpoint: Any, spec: Any) -> None:
            self.checkpoint = checkpoint
            self.spec = spec

        def load(self) -> Any:
            return original_checkpoint.read(self.checkpoint, self.spec)

    class CachedCheckpoint(original_checkpoint):
        def read(self, spec: Any) -> Any:
            if threading.current_thread() is not threading.main_thread():
                return SourceProxy(self, spec)
            return super().read(spec)

    class LazyLogical:
        __slots__ = ("owner", "program_id", "inputs")

        def __init__(self, owner: "CachedPackage", program_id: str, inputs: list[Any]) -> None:
            self.owner = owner
            self.program_id = program_id
            self.inputs = inputs

        def physical_bytes(self, attrs_json: str) -> bytes:
            owner = self.owner
            source_keys = [str(proxy.spec.checkpoint_key) for proxy in self.inputs if isinstance(proxy, SourceProxy)]
            key_path = transform_cache_path(
                owner.resolver,
                owner.package_sha256,
                self.program_id,
                attrs_json,
                source_keys,
            )
            if key_path is not None:
                cached = read_cached_transform(key_path)
                if cached is not None:
                    return cached
            real_inputs = [proxy.load() if isinstance(proxy, SourceProxy) else proxy for proxy in self.inputs]
            logical = owner.load_real().run(self.program_id, real_inputs)
            del real_inputs
            data = logical.physical_bytes(attrs_json)
            if key_path is not None:
                store_cached_transform(key_path, data)
            return data

    class CachedPackage:
        def __init__(self, package_path: str, package_sha256: str, target: str) -> None:
            self.package_path = package_path
            self.package_sha256 = package_sha256
            self.target = target
            self.resolver = resolver
            self._real_package: Any = None

        def load_real(self) -> Any:
            if self._real_package is None:
                self._real_package = original_transform.load(self.package_path, self.package_sha256, self.target)
            return self._real_package

        def run(self, program_id: str, inputs: list[Any]) -> Any:
            if not all(isinstance(item, SourceProxy) for item in inputs):
                return self.load_real().run(program_id, inputs)
            return LazyLogical(self, program_id, list(inputs))

    class CachedTransformPackage:
        @staticmethod
        def load(package_path: str, package_sha256: str, target: str) -> CachedPackage:
            return CachedPackage(package_path, package_sha256, target)

    package_mod._Checkpoint = CachedCheckpoint
    interpret_mod.ConstantTransformPackage = CachedTransformPackage
    try:
        yield
    finally:
        package_mod._Checkpoint = original_checkpoint
        interpret_mod.ConstantTransformPackage = original_transform
