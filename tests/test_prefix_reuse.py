"""Prompt-prefix KV cache reuse alignment."""

from __future__ import annotations

import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tiiny_export" / "vendor" / "tiiny_example"))

from tiiny_example.llm.nanbeige_dflash.model import _prefix_reuse_tokens  # noqa: E402


def test_reuses_only_whole_256_chunks() -> None:
    prompt = list(range(600))
    cached = list(range(600))
    assert _prefix_reuse_tokens(prompt, cached, 600) == 512
    assert _prefix_reuse_tokens(prompt, cached, 512) == 512
    assert _prefix_reuse_tokens(prompt, cached, 300) == 256


def test_short_prompt_or_unsafe_cache_never_reuses() -> None:
    prompt = list(range(255))
    assert _prefix_reuse_tokens(prompt, list(range(400)), 400) == 0
    assert _prefix_reuse_tokens(list(range(300)), list(range(300)), 0) == 0


def test_diverging_prompt_reuses_common_aligned_prefix() -> None:
    prompt = list(range(600))
    cached = list(range(400)) + [999] * 200
    assert _prefix_reuse_tokens(prompt, cached, 512) == 256


def test_always_leaves_a_suffix_token() -> None:
    prompt = list(range(512))
    assert _prefix_reuse_tokens(prompt, list(range(1000)), 512) == 256
