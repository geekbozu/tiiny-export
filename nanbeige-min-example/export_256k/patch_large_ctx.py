"""Work around HMCC interpreter OOM on huge-context entry-template blocks.

The dataflow entry template only defines the graph ABI and is never executed; its
signature contains every cache port (44 layers x K/V). Compiling it at capacity
262144 makes HMCC interpret allocate ~47 GB. Compile the template with a tiny
cache shape and patch the emitted model.json port metadata back to 262144.
"""
from __future__ import annotations

import json
from pathlib import Path

BIG = 262144
SMALL = 64
BIG_TYPE = f"tensor<1x8x{BIG}x128xf16>"
SMALL_TYPE = f"tensor<1x8x{SMALL}x128xf16>"


def apply() -> None:
    import tiiny_ir.xh2.compiler as comp
    import tiiny_ir.xh2.dataflow as df
    import tiiny_ir.xh2.lowering as lower

    if getattr(comp, "_large_ctx_patch", False):
        return
    comp._large_ctx_patch = True
    orig_capture = comp._capture_block
    orig_compile = comp._compile_block

    def capture(program, *, collect_constants):
        module, specs = orig_capture(program, collect_constants=collect_constants)
        if getattr(program.block, "__name__", "") in ("_entry_template", "_identity"):
            text = str(module)
            if BIG_TYPE in text:
                from mlir_hmcc import ir, target
                from mlir_hmcc.dialects import hmint, hmir, xh2

                with ir.Context() as context, ir.Location.unknown():
                    target.init_xh2()
                    hmir.register_dialect(context)
                    hmint.register_dialect(context)
                    xh2.register_dialect(context)
                    module = ir.Module.parse(text.replace(BIG_TYPE, SMALL_TYPE))
                    module.operation.verify()
        return module, specs

    def compile_block(path, module, program, options, sample_dir=None, **kwargs):
        files, h1, h2 = orig_compile(path, module, program, options, sample_dir=sample_dir, **kwargs)
        if getattr(program.block, "__name__", "") in ("_entry_template", "_identity"):
            model_path = Path(path) / "model.json"
            if model_path.is_file():
                doc = json.loads(model_path.read_text())
                changed = False
                for port in doc["Model"]["kernels"][0]["inputs"]:
                    if port.get("shape") == [1, 8, SMALL, 128] and port.get("dtype", {}).get("code") == "float":
                        port["shape"] = [1, 8, BIG, 128]
                        port["strides"] = [0, BIG * 128 * 2, 128 * 2, 2]
                        port["mem_size"] = 8 * BIG * 128 * 2
                        changed = True
                if changed:
                    model_path.write_text(json.dumps(doc))
        return files, h1, h2

    comp._capture_block = capture
    comp._compile_block = compile_block

    import os
    if os.environ.get("TIINY_SKIP_DEVICE_CHECK") == "1":
        import subprocess
        from tcim.builder.hdpl_compiler import HdplCompiler

        orig_compile_device_check = HdplCompiler._compile_device_check_executables

        def patch_tile_loop(self):
            old = "for (int curTileId = 0; curTileId < 4; curTileId++) {"
            new = (
                'const char* _tileOnly = std::getenv("TIINY_TILE_ONLY"); '
                "int _tile0 = _tileOnly ? std::atoi(_tileOnly) : 0; "
                "int _tile1 = _tileOnly ? _tile0 + 1 : 4; "
                "for (int curTileId = _tile0; curTileId < _tile1; curTileId++) {"
            )
            for context in self.cpp_contexts:
                path = Path(context.cpp_file)
                text = path.read_text()
                if old in text:
                    path.write_text(text.replace(old, new, 1))

        def compile_device_check(self):
            patch_tile_loop(self)
            return orig_compile_device_check(self)

        def fast_run_device_check(self):
            # The device-check emulator writes .asm.hu only after emulating the
            # whole kernel, so run the four tiles in parallel and let it finish.
            procs = []
            for context in self.cpp_contexts:
                for tile in range(4):
                    env = dict(os.environ, TIINY_TILE_ONLY=str(tile))
                    procs.append(subprocess.Popen(
                        [context.device_exe, "--mute-cmd-print", "--mute-rvv-print"],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        env=env,
                    ))
            bad = [proc.wait() for proc in procs]
            if any(bad):
                raise RuntimeError(f"device check emulator failed: {bad}")

        HdplCompiler._compile_device_check_executables = compile_device_check
        HdplCompiler._run_device_check_executables = fast_run_device_check
