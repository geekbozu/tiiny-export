"""Deterministic expert-to-core MoE sharding for NemoChonk XH2 graphs.

`HmirMoeLoopRuntime.h:runSparseExpert` assigns active experts to cores by their
ordinal in the *union* of active experts across all tokens. Changing another
token's routing therefore moves an earlier token's expert to the other core and
changes the cross-core reduction order, producing 1-ULP row coupling that breaks
batched verify vs sequential decode exactness. Shard by global expert index
instead; every token then sees the same core assignment regardless of other
rows, while duplicate experts are still grouped per expert.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


_INSTALLED = False


def _patched_template() -> str:
    import tiiny_ir.xh2.toolchain as _toolchain

    header = Path(_toolchain.hdpl_root()) / "include/Primitive/device/hmir/HmirMoeLoopRuntime.h"
    src = header.read_text()
    start = src.index("template <int64_t StaticNumTokens = 0, typename Invoke")
    end = src.index("HDPL_KEYWORD_DEVICE inline uint64_t gatherExpertProbs")
    tmpl = src[start:end]
    shard_expr = (
        "(((static_cast<uint64_t>(expertIdx) * 11400714819323198485ull) >> 32) % "
        "static_cast<uint64_t>(moeConfig.shardings) == static_cast<uint64_t>(moeConfig.shardingId))"
    )
    tmpl = tmpl.replace(
        "activeExpertIdx++ % moeConfig.shardings == moeConfig.shardingId",
        shard_expr,
    )
    tmpl = tmpl.replace(
        "pendingIdx % moeConfig.shardings == moeConfig.shardingId",
        shard_expr,
    )
    tmpl = tmpl.replace("  int64_t activeExpertIdx = 0;\n", "")
    if shard_expr not in tmpl:
        raise RuntimeError("could not identify runSparseExpert sharding expression")
    return (
        "\n#define runSparseExpert runSparseExpert_native\n"
        '#include "CppInclude.h"\n'
        "#undef runSparseExpert\n"
        "namespace device::hmir::moe {\n"
        + tmpl
        + "\n}\n"
    )


def install_deterministic_moe_sharding() -> None:
    """Install the XH2 deterministic MoE sharding source patch once per process."""
    global _INSTALLED
    if _INSTALLED:
        return
    import tiiny_ir.xh2.compiler as compiler

    custom_def = _patched_template()

    def compile_cpp_custom(path, builder, options):
        hdpl = builder.get_hdpl_compiler(builder.get_kernel_names())
        hdpl.check_device()
        hdpl.line_num_for_cpp_split = 1
        parts = hdpl._split_cpp_file(hdpl.cpp_contexts[0])
        if not parts or Path(parts[-1]).name != "main.cpp":
            raise RuntimeError("expected an independent kernel entry from the HMCC C++ splitter")
        for source in parts[:-1]:
            source_path = Path(source)
            text = source_path.read_text()
            if "runSparseExpert<" in text and '#include "CppInclude.h"' in text:
                source_path.write_text(text.replace('#include "CppInclude.h"', custom_def, 1))
        def compile_partition(source):
            obj = Path(source).with_suffix(".device.o")
            compiler._run(
                [
                    *compiler._cc(options),
                    "-DHMCC_IMMUTABLE_CONSTANT_STORAGE",
                    "-Dsdk_entry=sdk_block_body",
                    "--hdpl-device-only",
                    "-c",
                    source,
                    "-o",
                    obj,
                ],
                path,
            )
            return obj
        with ThreadPoolExecutor(max_workers=options.jobs) as pool:
            futures = [pool.submit(compile_partition, source) for source in parts[:-1]]
            try:
                objects = [future.result() for future in futures]
            except BaseException:
                for future in futures:
                    future.cancel()
                raise
        compiler._run(["llvm-ar", "rcs", "block.a", *objects], path)
        intrinsic_files = [p.name for p in path.glob("output.cpp.*.asm.hu")]
        return ["output.cpp.split_cpp/main.cpp", *intrinsic_files]

    compiler._compile_cpp_block = compile_cpp_custom
    orig_cache_dict = compiler.BuildOptions.cache_dict

    def cache_dict(self):
        data = orig_cache_dict(self)
        data["nemochonk_deterministic_moe_sharding"] = 2
        return data

    compiler.BuildOptions.cache_dict = cache_dict
    _INSTALLED = True
