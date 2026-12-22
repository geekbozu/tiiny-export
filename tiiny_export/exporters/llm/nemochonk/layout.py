"""Verified NemoChonk block layout and graph bucket names."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BlockSpec:
    index: int
    attention: str
    attn_prefix: str
    ffn_kind: str
    ffn_prefix: str | None = None


BLOCKS = (
    BlockSpec(0, "gdp", "layers.0", "dense", "layers.1"),
    BlockSpec(1, "gdp", "layers.2", "dense", "layers.3"),
    BlockSpec(2, "gdp", "layers.4", "none"),
    BlockSpec(3, "dsa", "layers.5", "moe", "layers.5"),
    BlockSpec(4, "gdp", "layers.7", "moe", "layers.7"),
    BlockSpec(5, "gdp", "layers.9", "moe", "layers.9"),
    BlockSpec(6, "gdp", "layers.11", "none"),
    BlockSpec(7, "dsa", "layers.12", "moe", "layers.12"),
    BlockSpec(8, "gdp", "layers.14", "moe", "layers.14"),
    BlockSpec(9, "gdp", "layers.16", "moe", "layers.16"),
    BlockSpec(10, "gdp", "layers.18", "moe", "layers.18"),
    BlockSpec(11, "gdp", "layers.20", "none"),
    BlockSpec(12, "dsa", "layers.21", "moe", "layers.21"),
    BlockSpec(13, "gdp", "layers.23", "moe", "layers.23"),
    BlockSpec(14, "gdp", "layers.25", "moe", "layers.25"),
    BlockSpec(15, "gdp", "layers.27", "moe", "layers.27"),
    BlockSpec(16, "gdp", "layers.29", "none"),
    BlockSpec(17, "dsa", "layers.30", "moe", "layers.30"),
    BlockSpec(18, "gdp", "layers.32", "moe", "layers.32"),
    BlockSpec(19, "gdp", "layers.34", "moe", "layers.34"),
    BlockSpec(20, "gdp", "layers.36", "moe", "layers.36"),
    BlockSpec(21, "gdp", "layers.38", "none"),
    BlockSpec(22, "dsa", "layers.39", "moe", "layers.39"),
    BlockSpec(23, "gdp", "layers.41", "moe", "layers.41"),
    BlockSpec(24, "gdp", "layers.43", "moe", "layers.43"),
    BlockSpec(25, "gdp", "layers.45", "moe", "layers.45"),
    BlockSpec(26, "gdp", "layers.47", "none"),
    BlockSpec(27, "dsa", "layers.48", "moe", "layers.48"),
    BlockSpec(28, "gdp", "layers.50", "moe", "layers.50"),
    BlockSpec(29, "gdp", "layers.52", "moe", "layers.52"),
    BlockSpec(30, "gdp", "layers.54", "moe", "layers.54"),
    BlockSpec(31, "gdp", "layers.56", "none"),
    BlockSpec(32, "dsa", "layers.57", "moe", "layers.57"),
    BlockSpec(33, "gdp", "layers.59", "moe", "layers.59"),
    BlockSpec(34, "gdp", "layers.61", "moe", "layers.61"),
    BlockSpec(35, "gdp", "layers.63", "none"),
    BlockSpec(36, "dsa", "layers.64", "moe", "layers.64"),
    BlockSpec(37, "gdp", "layers.66", "moe", "layers.66"),
    BlockSpec(38, "gdp", "layers.68", "dense", "layers.69"),
    BlockSpec(39, "gdp", "layers.70", "dense", "layers.71"),
)

RESIDENT_EXPERTS = 448
MAX_CONTEXT_LENGTH = 262144
DSA_TOP_K = 2048
# Per-tail-block resident expert overrides for expert offload experiments.
BLOCK_RESIDENT_OVERRIDES: dict[int, int] = {}
VISION_LAYERS = 30
MTP_PREFIX = "mtp_layers.0"

# Blocks 0..32 use full 512-expert MoE tables inside one fused prefix graph.
# The remaining MoE blocks keep the resident-448 + CPU-tail split.
PREFIX_CHUNK_KEY = "cpre"
PREFIX_CHUNK_SPARSE_KEY = "cpre_sparse"
PREFIX_BLOCKS = tuple(range(0, 33))
OVERFLOW_MOE_BLOCKS = (33, 34, 36, 37)
TAIL_FUSED_KEYS = ("t01", "t02", "t03", "t04")
TAIL_FUSED_SPARSE_KEYS = ("t02_sparse",)
PREFILL_SEQUENCE_LENGTH = 64
PREFILL_LARGE_SEQUENCE_LENGTH = 512
PREFIX_PREFILL_KEY = "ppre"
TAIL_PREFILL_KEYS = (
    "pt33_pre",
    "pt33_post_34_pre",
    "pt34_post_35_36_pre",
    "pt36_post_37_pre",
    "pt37_post_38_39_head",
)
PREFILL_GRAPH_KEYS = (PREFIX_PREFILL_KEY, *TAIL_PREFILL_KEYS)
PREFILL_LARGE_KEYS = tuple(f"{key}_512" for key in PREFILL_GRAPH_KEYS)
VERIFY_SEQUENCE_LENGTH = 3
VERIFY_SEQUENCE_LENGTHS = (3,)
MTP_PRIME_SEQUENCE_LENGTH = 32
PREFIX_VERIFY_KEY = "vpre"
PREFIX_VERIFY_CHUNK_SIZE = 8
PREFIX_VERIFY_CHUNK_SPANS = {
    f"vpre_{index}": (start, min(PREFIX_VERIFY_CHUNK_SIZE, len(PREFIX_BLOCKS) - start))
    for index, start in enumerate(range(0, len(PREFIX_BLOCKS), PREFIX_VERIFY_CHUNK_SIZE))
}
PREFIX_VERIFY_CHUNK_KEYS = tuple(PREFIX_VERIFY_CHUNK_SPANS)
TAIL_VERIFY_KEYS = (
    "vt33_pre",
    "vt33_post_34_pre",
    "vt34_post_35_36_pre",
    "vt36_post_37_pre",
    "vt37_post_38_39_head",
)
VERIFY_GRAPH_KEYS = (*PREFIX_VERIFY_CHUNK_KEYS, *TAIL_VERIFY_KEYS)
VERIFY_DEPTH_GRAPH_KEYS = {
    depth: {
        key: (key if depth == VERIFY_SEQUENCE_LENGTH else f"{key}_s{depth}")
        for key in VERIFY_GRAPH_KEYS
    }
    for depth in VERIFY_SEQUENCE_LENGTHS
}
VERIFY_DENSE_GRAPH_KEYS = tuple(
    dict.fromkeys(
        actual
        for mapping in VERIFY_DEPTH_GRAPH_KEYS.values()
        for actual in mapping.values()
    )
)
VERIFY_GRAPH_KEY_INFO = {
    actual: (logical, depth)
    for depth, mapping in VERIFY_DEPTH_GRAPH_KEYS.items()
    for logical, actual in mapping.items()
}
SPARSE_GRAPHS = (
    "cpre_sparse",
    "t02_sparse",
    "ppre_sparse",
    "pt34_post_35_36_pre_sparse",
    "vpre_sparse",
    "vt34_post_35_36_pre_sparse",
)
SPARSE_SCAN_BUCKETS = (("4k", 4096), ("16k", 16384), ("64k", 65536))
SPARSE_SCAN_KEYS = tuple(f"{key}_{tag}" for key in SPARSE_GRAPHS for tag, _ in SPARSE_SCAN_BUCKETS)


def sparse_scan_info(key: str) -> tuple[str, int | None]:
    for tag, length in SPARSE_SCAN_BUCKETS:
        suffix = f"_{tag}"
        if key.endswith(suffix):
            base = key[: -len(suffix)]
            if base in SPARSE_GRAPHS:
                return base, length
    return key, None


INT8_EXPERT_RECORD_BYTES = 4096 * 768 * 2 + 4096 * 4 + 768 * 4
MXFP4_EXPERT_RECORD_BYTES = (4096 * 384 + 768 * 2048) + (4096 * 24 + 768 * 128)
DFLASH_TARGET_ARCH_LAYERS = (5, 21, 39, 57, 72)
DFLASH_TAP_BLOCKS = (3, 12, 22, 32)
DFLASH_BLOCK_SIZE = 8
DFLASH_CTX_LENGTHS = (512, 64)
DFLASH_CACHE_CAPACITY = 2560
DFLASH_KEYS = (
    *(f"dctx{length}" for length in DFLASH_CTX_LENGTHS),
    f"dblock{DFLASH_BLOCK_SIZE}",
)


def fused_chunk_map() -> dict[str, tuple[int, ...]]:
    return {PREFIX_CHUNK_KEY: PREFIX_BLOCKS}


def int8_expert_specs(resident: int = RESIDENT_EXPERTS) -> tuple[tuple[str, int, int], ...]:
    specs = [
        (
            BLOCKS[index].ffn_prefix or "",
            BLOCK_RESIDENT_OVERRIDES.get(index, resident),
            512 - BLOCK_RESIDENT_OVERRIDES.get(index, resident),
        )
        for index in OVERFLOW_MOE_BLOCKS
    ]
    specs.append((MTP_PREFIX, 0, 512))
    return tuple(specs)


def graph_keys(*, dflash: bool = False) -> dict[str, list[str]]:
    llm = [
        PREFIX_CHUNK_KEY,
        PREFIX_CHUNK_SPARSE_KEY,
        "b33_pre",
        *TAIL_FUSED_KEYS,
        *TAIL_FUSED_SPARSE_KEYS,
        PREFIX_PREFILL_KEY,
        "ppre_sparse",
        *TAIL_PREFILL_KEYS,
        *PREFILL_LARGE_KEYS,
        "pt34_post_35_36_pre_sparse",
        *VERIFY_DENSE_GRAPH_KEYS,
        "vpre_sparse",
        "vt34_post_35_36_pre_sparse",
        *SPARSE_SCAN_KEYS,
        *(DFLASH_KEYS if dflash else ()),
    ]
    mtp = ["mtp_pre", "mtp_post", "mtp_post_hidden", "mtp_post_argmax", "mtp_prime"]
    vision = ["v_patch", *(f"v_b{layer:02d}" for layer in range(VISION_LAYERS)), "v_post"]
    return {"llm": llm, "vision_encoder": vision, "mtp": mtp}
