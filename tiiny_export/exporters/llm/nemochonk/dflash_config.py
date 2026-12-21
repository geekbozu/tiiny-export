"""SDK-free parser for DFlash2 draft checkpoint configuration."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DFlashConfig:
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    max_position_embeddings: int
    vocab_size: int
    block_size: int
    mask_token_id: int
    conv_kernel_size: int
    conv_group_size: int
    selector_rank: int
    selector_top_k: int
    target_layer_ids: tuple[int, ...]
    is_causal: bool = True
    sliding_window: int = 0

    @property
    def num_groups(self) -> int:
        return self.hidden_size // self.conv_group_size

    @property
    def num_context_features(self) -> int:
        return len(self.target_layer_ids)

    @classmethod
    def from_model_dir(cls, model_dir: str | Path) -> DFlashConfig:
        path = Path(model_dir) / "config.json"
        try:
            cfg = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"{model_dir}: invalid DFlash draft config: {exc}") from exc
        dcfg = cfg.get("dflash_config") or {}
        if cfg.get("architectures") != ["DFlash2DraftModel"] and dcfg.get("selector_rank") is None:
            raise ValueError(f"{model_dir}: not a DFlash2 draft config")
        rope_theta = float((cfg.get("rope_parameters") or {}).get("rope_theta", cfg.get("rope_theta", 10000.0)))
        return cls(
            hidden_size=int(cfg["hidden_size"]),
            intermediate_size=int(cfg["intermediate_size"]),
            num_hidden_layers=int(cfg["num_hidden_layers"]),
            num_attention_heads=int(cfg["num_attention_heads"]),
            num_key_value_heads=int(cfg["num_key_value_heads"]),
            head_dim=int(cfg["head_dim"]),
            rms_norm_eps=float(cfg["rms_norm_eps"]),
            rope_theta=rope_theta,
            max_position_embeddings=int(cfg.get("max_position_embeddings", 8192)),
            vocab_size=int(cfg["vocab_size"]),
            block_size=int(dcfg.get("block_size", cfg.get("block_size"))),
            mask_token_id=int(dcfg["mask_token_id"]),
            conv_kernel_size=int(dcfg["conv_kernel_size"]),
            conv_group_size=int(dcfg["conv_group_size"]),
            selector_rank=int(dcfg["selector_rank"]),
            selector_top_k=int(dcfg["selector_top_k"]),
            target_layer_ids=tuple(int(v) for v in dcfg["target_layer_ids"]),
            is_causal=bool(cfg.get("is_causal", True)),
            sliding_window=int(cfg.get("sliding_window") or 0),
        )

    def validate(self, *, context_length: int, block_size: int) -> None:
        problems: list[str] = []
        if self.block_size != block_size:
            problems.append(f"draft block_size={self.block_size} differs from verify bucket {block_size}")
        if self.num_groups * self.conv_group_size != self.hidden_size:
            problems.append("conv_group_size must divide hidden_size")
        if self.conv_kernel_size != 2:
            problems.append("only conv_kernel_size=2 is implemented")
        if not self.is_causal and self.sliding_window <= 0:
            problems.append("non-causal DFlash requires a positive sliding_window")
        if self.hidden_size % 64 or self.intermediate_size % 64:
            problems.append("draft hidden/intermediate must be multiples of 64 for SSFP packing")
        if self.num_attention_heads % self.num_key_value_heads:
            problems.append("num_attention_heads must be a multiple of num_key_value_heads")
        if (self.num_attention_heads * self.head_dim) % 32 or (self.num_key_value_heads * self.head_dim) % 32:
            problems.append("draft projection outputs must be 32-aligned for SSFP packing")
        if context_length < 2 or context_length % 64:
            problems.append("context_length must be a multiple of 64")
        if self.selector_rank % 32:
            problems.append("selector_rank must be 32-aligned")
        if problems:
            raise ValueError("unsupported DFlash draft config: " + "; ".join(problems))


