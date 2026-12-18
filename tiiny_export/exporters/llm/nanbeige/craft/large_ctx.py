"""Nanbeige-only guard against large-context compile OOM in the HMCC interpreter.

The dataflow entry template defines the graph ABI and carries one FP16 cache input per
layer K/V pair (88 inputs for Nanbeige). At 256K that is ~47 GB of emulated tensor
storage before any graph is compiled. This module detects that footprint against the
available host/container RAM and compiles the unused template with tiny cache shapes,
restoring the emitted model.json cache ports afterwards. Remove once the compiler
handles large cache ABI types lazily.
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
from pathlib import Path
from typing import Any


logger = logging.getLogger(__name__)

SMALL_CONTEXT = 64
TEMPLATE_SAFETY_FACTOR = 1.5
_CACHE_TYPE_RE = re.compile(r"tensor<1x8x(\d+)x128xf16>")

_installed = False
_device_check_hook_armed = False
_pending_big_context: dict[int, int] = {}


def _read_int(path: str | Path) -> int | None:
    try:
        text = Path(path).read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if text == "max" or not text:
        return None
    try:
        return int(text)
    except ValueError:
        return None


def available_memory_bytes() -> int | None:
    """Return available RAM, respecting Docker/WSL cgroup limits when present."""
    candidates: list[int] = []
    try:
        with open("/proc/meminfo", encoding="utf-8") as stream:
            for line in stream:
                if line.startswith("MemAvailable:"):
                    candidates.append(int(line.split()[1]) * 1024)
                    break
    except (OSError, ValueError):
        pass
    for limit_path, usage_path in (
        ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
        ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes"),
    ):
        limit = _read_int(limit_path)
        usage = _read_int(usage_path)
        if limit is not None and usage is not None and limit < (1 << 60):
            candidates.append(max(0, limit - usage))
    return min(candidates) if candidates else None


def template_cache_dims(text: str) -> list[int]:
    return [int(match.group(1)) for match in _CACHE_TYPE_RE.finditer(text)]


def template_memory_bytes(dims: list[int]) -> int:
    # tensor<1x8xCx128xf16>: eight FP16 KV heads * C positions * 128 channels.
    return sum(8 * dim * 128 * 2 for dim in dims)


def should_shrink_template(text: str, available_bytes: int | None) -> bool:
    dims = template_cache_dims(text)
    if not dims or max(dims) <= SMALL_CONTEXT:
        return False
    estimated = template_memory_bytes(dims)
    if available_bytes is None:
        return True
    return estimated * TEMPLATE_SAFETY_FACTOR > available_bytes


def shrink_template_text(text: str) -> tuple[str, int] | None:
    dims = template_cache_dims(text)
    if not dims or max(dims) <= SMALL_CONTEXT:
        return None
    big = max(dims)
    replacement = f"tensor<1x8x{SMALL_CONTEXT}x128xf16>"
    return _CACHE_TYPE_RE.sub(replacement, text), big


def restore_model_json(model_path: Path, big_context: int) -> bool:
    if not model_path.is_file():
        return False
    document = json.loads(model_path.read_text(encoding="utf-8"))
    changed = False
    for kernel in document["Model"]["kernels"]:
        for port in kernel["inputs"]:
            if port.get("shape") == [1, 8, SMALL_CONTEXT, 128] and port.get("dtype", {}).get("code") == "float":
                port["shape"] = [1, 8, big_context, 128]
                port["strides"] = [0, big_context * 128 * 2, 128 * 2, 2]
                port["mem_size"] = 8 * big_context * 128 * 2
                changed = True
    if changed:
        model_path.write_text(json.dumps(document), encoding="utf-8")
    return changed


def _parse_template(text: str) -> Any:
    from mlir_hmcc import ir, target
    from mlir_hmcc.dialects import hmint, hmir, xh2

    with ir.Context() as context, ir.Location.unknown():
        target.init_xh2()
        hmir.register_dialect(context)
        hmint.register_dialect(context)
        xh2.register_dialect(context)
        module = ir.Module.parse(text)
        module.operation.verify()
        return module


def _arm_device_check_parallel() -> None:
    """Run the four emulator tiles in parallel when the large-context guard is active."""
    global _device_check_hook_armed
    if _device_check_hook_armed:
        return
    try:
        from tcim.builder.hdpl_compiler import HdplCompiler
    except Exception:  # noqa: BLE001 - already clamped above
        return
    if not hasattr(HdplCompiler, "_run_device_check_executables"):
        return
    _device_check_hook_armed = True
    orig_compile_device_check = HdplCompiler._compile_device_check_executables

    def patch_tile_loop(self) -> None:
        old = "for (int curTileId = 0; curTileId < 4; curTileId++) {"
        new = (
            'const char* _tileOnly = std::getenv("TIINY_TILE_ONLY"); '
            "int _tile0 = _tileOnly ? std::atoi(_tileOnly) : 0; "
            "int _tile1 = _tileOnly ? _tile0 + 1 : 4; "
            "for (int curTileId = _tile0; curTileId < _tile1; curTileId++) {"
        )
        for context in self.cpp_contexts:
            path = Path(context.cpp_file)
            text = path.read_text(encoding="utf-8")
            if old in text:
                path.write_text(text.replace(old, new, 1), encoding="utf-8")

    def compile_device_check(self):
        patch_tile_loop(self)
        return orig_compile_device_check(self)

    def fast_run_device_check(self) -> None:
        processes = []
        for context in self.cpp_contexts:
            for tile in range(4):
                env = dict(os.environ, TIINY_TILE_ONLY=str(tile))
                processes.append(
                    subprocess.Popen(
                        [context.device_exe, "--mute-cmd-print", "--mute-rvv-print"],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        env=env,
                    )
                )
        bad = [process.wait() for process in processes]
        if any(bad):
            raise RuntimeError(f"device check emulator failed: {bad}")

    HdplCompiler._compile_device_check_executables = compile_device_check
    HdplCompiler._run_device_check_executables = fast_run_device_check


def install() -> None:
    """Install the Nanbeige large-context compiler hooks once per process."""
    global _installed
    if _installed:
        return
    try:
        import tiiny_ir.xh2.compiler as comp
    except ImportError:
        return
    _installed = True
    orig_capture = comp._capture_block
    orig_compile = comp._compile_block

    def capture(program, *, collect_constants):
        module, specs = orig_capture(program, collect_constants=collect_constants)
        if getattr(program.block, "__name__", "") in ("_entry_template", "_identity"):
            text = str(module)
            dims = template_cache_dims(text)
            if dims and max(dims) > SMALL_CONTEXT:
                available = available_memory_bytes()
                estimated = template_memory_bytes(dims)
                if should_shrink_template(text, available):
                    shrunk = shrink_template_text(text)
                    if shrunk is not None:
                        shrunk_text, big_context = shrunk
                        module = _parse_template(shrunk_text)
                        _pending_big_context[id(program)] = big_context
                        _arm_device_check_parallel()
                        logger.info(
                            "Nanbeige large-context template guard: shrinking %d cache inputs "
                            "from %d to %d tokens (est %.1f GiB, available %.1f GiB)",
                            len(dims),
                            big_context,
                            SMALL_CONTEXT,
                            estimated / 2**30,
                            (available or 0) / 2**30,
                        )
        return module, specs

    def compile_block(path, module, program, options, sample_dir=None, **kwargs):
        files, h1, h2 = orig_compile(path, module, program, options, sample_dir=sample_dir, **kwargs)
        if getattr(program.block, "__name__", "") in ("_entry_template", "_identity"):
            big_context = _pending_big_context.pop(id(program), None)
            if big_context is not None:
                restore_model_json(Path(path) / "model.json", big_context)
        return files, h1, h2

    comp._capture_block = capture
    comp._compile_block = compile_block
