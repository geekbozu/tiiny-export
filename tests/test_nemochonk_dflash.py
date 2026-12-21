"""Lightweight DFlash draft config checks for NemoChonk."""

from __future__ import annotations

import json

import pytest

from tiiny_export.exporters.llm.nemochonk.craft.dflash import DFlashConfig


def _write_config(tmp_path, **overrides):
    dflash = {
        "block_size": 8,
        "mask_token_id": 500,
        "conv_kernel_size": 2,
        "conv_group_size": 16,
        "selector_rank": 256,
        "selector_top_k": 16,
        "target_layer_ids": [5, 21, 39, 57, 72],
        "capture_final_norm": True,
        "target_hidden_reduction": "next_layer_mix",
    }
    dflash.update(overrides.pop("dflash_config", {}))
    config = {
        "architectures": ["DFlash2DraftModel"],
        "hidden_size": 3072,
        "intermediate_size": 6144,
        "num_hidden_layers": 5,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "rms_norm_eps": 1e-6,
        "vocab_size": 262144,
        "is_causal": False,
        "sliding_window": 2048,
        "dflash_config": dflash,
    }
    config.update(overrides)
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return tmp_path


def test_nemochonk_dflash_config_parses_nested_dflash2(tmp_path) -> None:
    cfg = DFlashConfig.from_model_dir(_write_config(tmp_path))
    assert cfg.block_size == 8
    assert cfg.is_causal is False
    assert cfg.sliding_window == 2048
    assert cfg.target_layer_ids == (5, 21, 39, 57, 72)
    cfg.validate(context_length=262144, block_size=8)


def test_nemochonk_dflash_non_causal_requires_window(tmp_path) -> None:
    cfg = DFlashConfig.from_model_dir(_write_config(tmp_path, sliding_window=0))
    with pytest.raises(ValueError, match="sliding_window"):
        cfg.validate(context_length=262144, block_size=8)
