"""Build minimal XH2 PipelinedTe probe packages for the Nanbeige bandwidth example.

Run inside the tiiny-export container/environment (requires tiiny_ir, tiiny_craft,
mlir_hmcc). No checkpoint is needed: deterministic synthetic SSFP4 constants are
created with the same shapes/layout as Nanbeige 3072x3072 projections.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import tiiny_ir as tir
from mlir_hmcc import ir
from mlir_hmcc.dialects import hmir, xh2
from tiiny_craft.weights.policy import ActivationQuantization
from tiiny_craft.weights.ssfp import SSFPLinearWeights, pack_ssfp_projection

ROOT = Path(__file__).resolve().parent / "out"


def make_specs(ci: int, co: int, ops: int, shared: bool) -> dict[str, tir.TensorSpec]:
    specs: dict[str, tir.TensorSpec] = {}

    def add(name: str, shape: tuple[int, ...], dtype: str) -> None:
        specs[name] = tir.TensorSpec(shape, dtype)

    if shared:
        add("w", (ci // 64, 64, co), "int8")
        add("m", (ci // 64, 1, co), "float16")
        add("b", (co,), "float16")
    else:
        for j in range(ops):
            add(f"w{j}", (ci // 64, 64, co), "int8")
            add(f"m{j}", (ci // 64, 1, co), "float16")
            add(f"b{j}", (co,), "float16")
    return specs


def make_reader(ci: int, co: int):
    cache: dict[str, np.ndarray] = {}

    def get(key: str) -> np.ndarray:
        if key not in cache:
            seed = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)
            rng = np.random.default_rng(seed)
            if key.startswith("w"):
                arr = rng.integers(-8, 8, size=(ci // 64, 64, co), dtype=np.int8)
            elif key.startswith("m"):
                arr = (rng.random((ci // 64, 1, co), dtype=np.float32) * 0.01 + 0.005).astype(np.float16)
            else:
                arr = (rng.standard_normal(co) * 0.01).astype(np.float16)
            cache[key] = arr
        return cache[key]

    return get


def build_block(ci: int, co: int, ops: int, shared: bool, specs: dict[str, tir.TensorSpec],
                *, pack_low_bits: bool, bits: int):
    @tir.block
    def compute(x: ir.Value) -> ir.Value:
        act = ActivationQuantization(bits=8)
        for j in range(ops):
            suffix = "" if shared else str(j)
            w = tir.constant(f"w{suffix}", specs[f"w{suffix}"])
            s = tir.constant(f"m{suffix}", specs[f"m{suffix}"])
            b = tir.constant(f"b{suffix}", specs[f"b{suffix}"])
            pw = pack_ssfp_projection(SSFPLinearWeights(w, s, b), ci, co, bits,
                                      pack_low_bits=pack_low_bits)
            out_t = ir.RankedTensorType.get((1, x.type.shape[1], co), ir.F16Type.get())
            x = xh2.PipelinedTeOp(output=out_t, input=act.pack(x), weight=pw.mantissa,
                                  weight_exp=pw.exponent, weight_scale=pw.scale,
                                  bias=pw.bias, saturate=True).result
        return x

    return compute


def patch_load_only(text: str) -> str:
    te_inds = set(re.findall(r"xh2\.tensor_cmd\([^\n]*?sync_indicator = (\d+) :", text))
    if not te_inds:
        raise RuntimeError("no xh2.tensor_cmd sync_indicator found in generated output.cpp")
    lines = text.splitlines()
    out = []
    i = 0
    skipped_tensor = 0
    skipped_sync = 0
    while i < len(lines):
        line = lines[i]
        if "xh2_tensor_" in line and "__asm__" in line:
            out.append("      // skipped tensor cmd asm")
            skipped_tensor += 1
            i += 1
            continue
        m = re.search(r"xh2\.sync_cmd\(\) \{indicator_to_sync = (\d+) :", line)
        if m and m.group(1) in te_inds:
            block = [line]
            j = i + 1
            while j < len(lines) and j < i + 12:
                bl = lines[j]
                if "__asm__" in bl and "xh2_sync" in bl:
                    bl = "      // skipped TE completion sync asm"
                    skipped_sync += 1
                block.append(bl)
                if "// end of one cmd" in bl:
                    j += 1
                    break
                j += 1
            out.extend(block)
            i = j
            continue
        out.append(line)
        i += 1
    if skipped_tensor == 0 or skipped_sync == 0:
        raise RuntimeError(f"load-only patch incomplete: tensor={skipped_tensor} sync={skipped_sync}")
    print(f"load-only patch: removed {skipped_tensor} TE tensor asm lines and {skipped_sync} TE sync lines")
    return "\n".join(out) + "\n"


def install_load_only_hook() -> None:
    import tiiny_ir.xh2.compiler as comp

    orig = comp._compile_cpp_block

    def hooked(path: Path, builder, options):
        orig(path, builder, options)
        src = path / "output.cpp"
        src.write_text(patch_load_only(src.read_text()))
        hdpl = builder.get_hdpl_compiler(builder.get_kernel_names())
        hdpl.line_num_for_cpp_split = 1
        parts = hdpl._split_cpp_file(hdpl.cpp_contexts[0])
        if not parts or Path(parts[-1]).name != "main.cpp":
            raise RuntimeError("expected an independent kernel entry from the HMCC splitter")
        for p in path.glob("output.cpp.split_cpp/*.device.o"):
            p.unlink()
        if (path / "block.a").exists():
            (path / "block.a").unlink()

        def compile_partition(source: str) -> Path:
            obj = Path(source).with_suffix(".device.o")
            comp._run([*comp._cc(options), "-DHMCC_IMMUTABLE_CONSTANT_STORAGE",
                       "-Dsdk_entry=sdk_block_body", "--hdpl-device-only", "-c", source, "-o", obj], path)
            return obj

        with ThreadPoolExecutor(max_workers=options.jobs) as pool:
            futures = [pool.submit(compile_partition, s) for s in parts[:-1]]
            try:
                objects = [f.result() for f in futures]
            except BaseException:
                for f in futures:
                    f.cancel()
                raise
        comp._run(["llvm-ar", "rcs", "block.a", *objects], path)
        return ["output.cpp.split_cpp/main.cpp"]

    comp._compile_cpp_block = hooked


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", required=True, help="probe name (output goes to out/<name>/)")
    ap.add_argument("--ci", type=int, default=3072)
    ap.add_argument("--co", type=int, default=3072)
    ap.add_argument("--m", type=int, default=1, help="activation rows / tokens")
    ap.add_argument("--ops", type=int, default=4, help="number of chained 1x1 linear ops")
    ap.add_argument("--shared-weight", action="store_true", help="reuse one physical weight constant")
    ap.add_argument("--load-only", action="store_true", help="strip TE tensor_cmd + completion sync")
    ap.add_argument("--w8", action="store_true", help="pack_low_bits=False (W8 storage, 2x GM source)")
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--ncore", type=int, default=2)
    ap.add_argument("--intrinsic", type=int, default=1)
    args = ap.parse_args()

    specs = make_specs(args.ci, args.co, args.ops, args.shared_weight)
    block = build_block(args.ci, args.co, args.ops, args.shared_weight, specs,
                        pack_low_bits=not args.w8, bits=args.bits)
    prog = tir.for_loop(block, shape=(1, args.m, args.ci), capacity=1, steps=1)

    out = ROOT / args.name / "pkg"
    cache = ROOT / args.name / "cache"
    for p in (out, cache):
        if p.exists():
            shutil.rmtree(p)
    opts = tir.BuildOptions(codegen_backend="cpp-v2", ncore=args.ncore,
                            intrinsic_mode=bool(args.intrinsic), opt_level=2,
                            subgraph_level=2)
    if args.load_only:
        install_load_only_hook()
    compiled = tir.prepare(prog, options=opts, cache_dir=cache, name="bench")
    reader = make_reader(args.ci, args.co)
    tir.export_package(graphs=(compiled,), weights=reader, output_dir=out)

    src = next((ROOT / args.name / "cache").glob("blocks/*/output.cpp"))
    text = src.read_text()
    meta = {
        "name": args.name,
        "ci": args.ci,
        "co": args.co,
        "m": args.m,
        "ops": args.ops,
        "shared_weight": args.shared_weight,
        "load_only": args.load_only,
        "w8": args.w8,
        "ncore": args.ncore,
        "hmm": str(next(out.glob("*_graph.strip.hmm"))),
        "weights_json": str(out / "weights.bin.json"),
        "weight_file_bytes": (out / "weights.bin").stat().st_size,
        "tensor_asm": len(re.findall(r'__asm__ __volatile__\("xh2_tensor_', text)),
        "dequant_load_cmds": len(re.findall(r"dequan_precision = 4", text)),
    }
    (ROOT / args.name / "meta.json").write_text(json.dumps(meta, indent=2))
    print("BUILT", json.dumps(meta))


if __name__ == "__main__":
    main()
