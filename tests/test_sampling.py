"""Reusable host sampling helpers: greedy, top_k/top_p, repetition penalty."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tiiny_export" / "vendor" / "tiiny_example"))

from tiiny_example.common.sampling import (  # noqa: E402
    SamplingParams,
    filtered_probs,
    make_rng,
    penalize_logits,
    residual_distribution,
    sample_probs,
    speculative_accept,
)


def test_greedy_is_one_hot_argmax() -> None:
    logits = np.array([0.1, 2.0, 1.5, -3.0], dtype=np.float32)
    probs = filtered_probs(logits, SamplingParams(temperature=0.0))
    assert probs.tolist() == [0.0, 1.0, 0.0, 0.0]


def test_top_k_and_top_p_filter_and_normalize() -> None:
    logits = np.array([2.0, 1.0, 0.0, -1.0], dtype=np.float32)
    probs = filtered_probs(logits, SamplingParams(temperature=1.0, top_k=2))
    assert probs[2] == 0.0 and probs[3] == 0.0 and abs(float(probs.sum()) - 1.0) < 1e-6
    probs = filtered_probs(logits, SamplingParams(temperature=1.0, top_p=0.6))
    assert probs[0] > 0.0 and abs(float(probs.sum()) - 1.0) < 1e-6 and probs[0] == probs.max()


def test_repetition_penalty_penalizes_seen_tokens_only() -> None:
    logits = np.array([4.0, -2.0, 1.0], dtype=np.float32)
    out = penalize_logits(logits, [0, 1], 2.0)
    assert np.allclose(out, [2.0, -4.0, 1.0])


def test_sample_is_reproducible_and_within_support() -> None:
    probs = np.array([0.0, 0.25, 0.75, 0.0], dtype=np.float32)
    rng_a, rng_b = make_rng(7), make_rng(7)
    a = [sample_probs(rng_a, probs) for _ in range(200)]
    b = [sample_probs(rng_b, probs) for _ in range(200)]
    assert a == b
    assert set(a) <= {1, 2} and 2 in a and 1 in a


def test_speculative_accept_reproduces_target_distribution() -> None:
    rng = make_rng(123)
    support = np.array([1, 2], dtype=np.int64)
    draft = np.array([0.7, 0.3], dtype=np.float32)
    target = np.array([0.0, 0.25, 0.5, 0.25], dtype=np.float32)
    counts = np.zeros(4)
    for _ in range(4000):
        draw = int(rng.choice(support, p=draft))
        if not speculative_accept(rng, target, support, draft, draw):
            draw = sample_probs(rng, residual_distribution(target, support, draft))
        counts[draw] += 1
    observed = counts / counts.sum()
    assert np.allclose(observed, target, atol=0.03), observed
