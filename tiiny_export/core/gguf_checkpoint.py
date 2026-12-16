"""GGUF -> FP16 HuggingFace checkpoint conversion for the export pipeline.

The NPU only consumes SSFP weights produced from floating-point checkpoint
tensors. This module turns a llama.cpp-style GGUF (any quant type the ``gguf``
package can dequantize) into a standard sharded safetensors checkpoint plus
the HF config/tokenizer files, cached by source path/size/mtime. The rest of
the exporter then runs unchanged on the converted directory.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np


if TYPE_CHECKING:
    import torch


_GGUF_GLOBAL_NAMES = {
    "token_embd.weight": "model.embed_tokens.weight",
    "output_norm.weight": "model.norm.weight",
    "output.weight": "lm_head.weight",
}

_GGUF_LAYER_NAMES = {
    "attn_norm.weight": "input_layernorm.weight",
    "ffn_norm.weight": "post_attention_layernorm.weight",
    "attn_q.weight": "self_attn.q_proj.weight",
    "attn_k.weight": "self_attn.k_proj.weight",
    "attn_v.weight": "self_attn.v_proj.weight",
    "attn_output.weight": "self_attn.o_proj.weight",
    "ffn_gate.weight": "mlp.gate_proj.weight",
    "ffn_up.weight": "mlp.up_proj.weight",
    "ffn_down.weight": "mlp.down_proj.weight",
}

_SHARD_TARGET_BYTES = 1_900_000_000
_MARKER_NAME = ".gguf_checkpoint.json"
# llama.cpp runs these architectures with NORM (interleaved-pair) RoPE, so its converter
# stores q_proj/k_proj rows in permuted order; HF code expects the half-rotation layout.
_NORM_ROPE_ARCHS = {"nanbeige"}


def is_gguf_path(path: str | os.PathLike[str]) -> bool:
    return str(path).lower().endswith(".gguf")


def unpermute_rope_weights(weight: "torch.Tensor", n_heads: int) -> "torch.Tensor":
    """Invert llama.cpp's NORM-rope q/k permutation.

    Per head, GGUF rows 2i / 2i+1 come from HF rows i / i+head_dim/2.
    """
    if weight.ndim != 2 or weight.shape[0] % n_heads:
        raise ValueError(
            f"rope unpermute expects [n_heads * head_dim, in], got {tuple(weight.shape)} with {n_heads} heads"
        )
    head_dim = weight.shape[0] // n_heads
    if head_dim % 2:
        raise ValueError("rope unpermute requires an even head_dim")
    return (
        weight.reshape(n_heads, head_dim // 2, 2, *weight.shape[1:])
        .transpose(1, 2)
        .reshape(weight.shape)
        .contiguous()
    )


def gguf_tensor_to_hf_name(name: str) -> str:
    """Map a llama.cpp GGUF tensor name to its HF Nanbeige checkpoint name."""
    if name in _GGUF_GLOBAL_NAMES:
        return _GGUF_GLOBAL_NAMES[name]
    parts = name.split(".")
    if len(parts) == 4 and parts[0] == "blk" and parts[1].isdigit() and parts[2] + "." + parts[3] in _GGUF_LAYER_NAMES:
        return f"model.layers.{parts[1]}.{_GGUF_LAYER_NAMES[parts[2] + '.' + parts[3]]}"
    raise ValueError(f"unsupported GGUF tensor name {name!r}; add it to the GGUF name map")


def _source_fingerprint(gguf_path: Path, tokenizer_dir: Path) -> dict:
    stat = gguf_path.stat()
    return {
        "source": str(gguf_path.resolve()),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "tokenizer_dir": str(tokenizer_dir.resolve()),
        "format": "float16-safetensors-rope-unpermuted-v1",
    }


def _copy_tokenizer_assets(tokenizer_dir: Path, out_dir: Path) -> None:
    skip_suffixes = {".safetensors", ".gguf", ".bin", ".pt", ".npz"}
    for entry in sorted(tokenizer_dir.iterdir()):
        if not entry.is_file() or entry.suffix in skip_suffixes or entry.name.endswith(".index.json"):
            continue
        if entry.name == _MARKER_NAME or entry.name.startswith("model-0"):
            continue
        shutil.copy2(entry, out_dir / entry.name)


_DFLASH_GLOBAL_NAMES = {
    "fc.weight": "fc.weight",
    "enc.output_norm.weight": "hidden_norm.weight",
    "output_norm.weight": "norm.weight",
    "selector_hidden.weight": "candidate_selector.hidden_projection.weight",
    "selector_predecessor.weight": "candidate_selector.predecessor_codebook",
    "selector_successor.weight": "candidate_selector.successor_codebook",
}

_DFLASH_LAYER_NAMES = {
    "attn_norm.weight": "input_layernorm.weight",
    "ffn_norm.weight": "post_attention_layernorm.weight",
    "attn_q.weight": "self_attn.q_proj.weight",
    "attn_k.weight": "self_attn.k_proj.weight",
    "attn_v.weight": "self_attn.v_proj.weight",
    "attn_output.weight": "self_attn.o_proj.weight",
    "attn_q_norm.weight": "self_attn.q_norm.weight",
    "attn_k_norm.weight": "self_attn.k_norm.weight",
    "ffn_gate.weight": "mlp.gate_proj.weight",
    "ffn_up.weight": "mlp.up_proj.weight",
    "ffn_down.weight": "mlp.down_proj.weight",
    "attn_conv_base": "attention_conv.base_kernel",
    "attn_conv_proj.weight": "attention_conv.kernel_projection.weight",
    "ffn_conv_base": "mlp_conv.base_kernel",
    "ffn_conv_proj.weight": "mlp_conv.kernel_projection.weight",
}


def dflash_tensor_to_hf_name(name: str) -> str:
    """Map a llama.cpp DFlash draft GGUF tensor name to its HF checkpoint name."""
    if name in _DFLASH_GLOBAL_NAMES:
        return _DFLASH_GLOBAL_NAMES[name]
    parts = name.split(".")
    if len(parts) == 4 and parts[0] == "blk" and parts[1].isdigit():
        suffix = parts[2] + "." + parts[3]
        if suffix in _DFLASH_LAYER_NAMES:
            return f"layers.{parts[1]}.{_DFLASH_LAYER_NAMES[suffix]}"
    elif len(parts) == 3 and parts[0] == "blk" and parts[1].isdigit() and parts[2] in _DFLASH_LAYER_NAMES:
        return f"layers.{parts[1]}.{_DFLASH_LAYER_NAMES[parts[2]]}"
    raise ValueError(f"unsupported DFlash GGUF tensor name {name!r}; add it to the DFlash name map")


def prepare_dflash_gguf_checkpoint(
    gguf_path: str | os.PathLike[str],
    *,
    checkpoint_root: str | os.PathLike[str],
) -> str:
    """Convert (or reuse) a DFlash draft GGUF into an FP16 HF-layout checkpoint dir."""
    gguf = Path(gguf_path).expanduser().resolve()
    if not gguf.is_file():
        raise FileNotFoundError(f"DFlash GGUF not found: {gguf}")
    out_dir = Path(checkpoint_root).expanduser().resolve() / gguf.stem
    marker_path = out_dir / _MARKER_NAME
    stat = gguf.stat()
    fingerprint = {
        "source": str(gguf),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "format": "dflash-float16-safetensors-v1",
    }
    if marker_path.is_file():
        try:
            cached = json.loads(marker_path.read_text(encoding="utf-8")) == fingerprint
            if cached and (out_dir / "model.safetensors").is_file():
                return str(out_dir)
        except (OSError, json.JSONDecodeError):
            pass
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    import torch
    from gguf import GGUFReader
    from gguf.quants import dequantize
    from safetensors.torch import save_file

    reader = GGUFReader(str(gguf), mode="r")
    fields = {key: field.contents() for key, field in reader.fields.items()}

    def int_field(name: str) -> int:
        return int(fields[f"dflash.{name}"])

    target_layers = [int(v) for v in fields["dflash.target_layers"]]
    tokens = fields.get("tokenizer.ggml.tokens")
    mask_token_id = int(fields["tokenizer.ggml.mask_token_id"]) if "tokenizer.ggml.mask_token_id" in fields else int(
        fields.get("dflash.mask_token_id", -1)
    )
    head_dim = int_field("attention.key_length")
    draft_config = {
        "architectures": ["DFlash2DraftModel"],
        "attention_bias": False,
        "block_size": int_field("block_size"),
        "dflash_config": {
            "attention_mode": "gqa",
            "conv_group_size": int_field("conv_group_size"),
            "conv_kernel_size": int_field("conv_kernel_size"),
            "mask_token_id": mask_token_id,
            "selector_rank": int_field("selector_rank"),
            "selector_top_k": int_field("selector_top_k"),
            "target_layer_ids": target_layers,
        },
        "draft_vocab_size": len(tokens) if tokens is not None else None,
        "head_dim": head_dim,
        "hidden_act": "silu",
        "hidden_size": int_field("embedding_length"),
        "intermediate_size": int_field("feed_forward_length"),
        "max_position_embeddings": int_field("context_length"),
        "num_attention_heads": int_field("attention.head_count"),
        "num_hidden_layers": int_field("block_count"),
        "num_key_value_heads": int_field("attention.head_count_kv"),
        "rms_norm_eps": float(fields["dflash.attention.layer_norm_rms_epsilon"]),
        "rope_theta": float(fields["dflash.rope.freq_base"]),
        "sliding_window": None,
        "use_sliding_window": False,
        "vocab_size": len(tokens) if tokens is not None else None,
    }
    if draft_config["draft_vocab_size"] is None:
        raise ValueError("DFlash GGUF is missing tokenizer.ggml.tokens for vocab size")

    tensors: dict[str, torch.Tensor] = {}
    for tensor in reader.tensors:
        hf_name = dflash_tensor_to_hf_name(tensor.name)
        values = dequantize(tensor.data, tensor.tensor_type)
        array = np.ascontiguousarray(values, dtype=np.float16)
        tensors[hf_name] = torch.from_numpy(array)
    save_file(tensors, str(out_dir / "model.safetensors"), metadata={"format": "pt"})
    (out_dir / "config.json").write_text(json.dumps(draft_config, indent=2), encoding="utf-8")
    marker_path.write_text(json.dumps(fingerprint, indent=2), encoding="utf-8")
    return str(out_dir)


def prepare_gguf_checkpoint(
    gguf_path: str | os.PathLike[str],
    *,
    checkpoint_root: str | os.PathLike[str],
    tokenizer_dir: str | os.PathLike[str] | None = None,
) -> str:
    """Convert (or reuse a cached conversion of) a GGUF into an FP16 HF checkpoint dir."""
    gguf = Path(gguf_path).expanduser().resolve()
    if not gguf.is_file():
        raise FileNotFoundError(f"GGUF checkpoint not found: {gguf}")
    if tokenizer_dir is None:
        candidate = gguf.parent
        if (candidate / "config.json").is_file():
            tokenizer_dir = candidate
        else:
            raise ValueError(
                f"--tokenizer-dir is required to convert {gguf.name}: provide a directory with the HF "
                "config.json and tokenizer files"
            )
    tok_dir = Path(tokenizer_dir).expanduser().resolve()
    if not (tok_dir / "config.json").is_file():
        raise FileNotFoundError(f"{tok_dir}: config.json is required to build the converted checkpoint")

    out_dir = Path(checkpoint_root).expanduser().resolve() / gguf.stem
    marker_path = out_dir / _MARKER_NAME
    fingerprint = _source_fingerprint(gguf, tok_dir)
    if marker_path.is_file():
        try:
            if json.loads(marker_path.read_text(encoding="utf-8")) == fingerprint:
                if (out_dir / "config.json").is_file() and list(out_dir.glob("model-*.safetensors")):
                    return str(out_dir)
        except (OSError, json.JSONDecodeError):
            pass

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    import torch
    from gguf import GGUFReader
    from gguf.quants import dequantize
    from safetensors.torch import save_file

    reader = GGUFReader(str(gguf), mode="r")
    arch = str(reader.fields["general.architecture"].contents()) if "general.architecture" in reader.fields else ""
    hf_config = json.loads((tok_dir / "config.json").read_text(encoding="utf-8"))
    n_heads = int(hf_config.get("num_attention_heads", 0))
    n_kv_heads = int(hf_config.get("num_key_value_heads", n_heads))
    total_bytes = sum(t.n_elements * 2 for t in reader.tensors)
    shard_count = max(1, -(-total_bytes // _SHARD_TARGET_BYTES))
    shards: list[tuple[str, dict[str, torch.Tensor]]] = []
    current: dict[str, torch.Tensor] = {}
    current_bytes = 0

    def flush() -> None:
        nonlocal current, current_bytes
        if not current:
            return
        index = len(shards) + 1
        filename = f"model-{index:05d}-of-{shard_count:05d}.safetensors"
        shards.append((filename, current))
        current = {}
        current_bytes = 0

    for tensor in reader.tensors:
        hf_name = gguf_tensor_to_hf_name(tensor.name)
        values = dequantize(tensor.data, tensor.tensor_type)
        array = np.ascontiguousarray(values, dtype=np.float16)
        weight = torch.from_numpy(array)
        if arch in _NORM_ROPE_ARCHS:
            if hf_name.endswith(".self_attn.q_proj.weight"):
                weight = unpermute_rope_weights(weight, n_heads)
            elif hf_name.endswith(".self_attn.k_proj.weight"):
                weight = unpermute_rope_weights(weight, n_kv_heads)
        current[hf_name] = weight
        current_bytes += weight.numel() * weight.element_size()
        if len(shards) + 1 < shard_count and current_bytes >= _SHARD_TARGET_BYTES:
            flush()
    flush()

    if len(shards) != shard_count:
        shard_count = len(shards)
        renamed = []
        for index, (_, tensors) in enumerate(shards, start=1):
            renamed.append((f"model-{index:05d}-of-{shard_count:05d}.safetensors", tensors))
        shards = renamed

    weight_map: dict[str, str] = {}
    for filename, tensors in shards:
        save_file(tensors, str(out_dir / filename), metadata={"format": "pt"})
        weight_map.update(dict.fromkeys(tensors, filename))
        tensors.clear()
    index_path = out_dir / "model.safetensors.index.json"
    index_path.write_text(
        json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )
    _copy_tokenizer_assets(tok_dir, out_dir)
    marker_path.write_text(json.dumps(fingerprint, indent=2), encoding="utf-8")
    return str(out_dir)
