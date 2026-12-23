"""Reusable host-side sampling for greedy / temperature speculative decoding."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SamplingParams:
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    repetition_penalty: float = 1.0
    seed: int | None = None
    min_p: float = 0.0

    def validate(self) -> None:
        if not np.isfinite(self.temperature) or self.temperature < 0.0:
            raise ValueError("temperature must be finite and >= 0")
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        if self.top_k < 0:
            raise ValueError("top_k must be >= 0")
        if not np.isfinite(self.min_p) or not 0.0 <= self.min_p <= 1.0:
            raise ValueError("min_p must be in [0, 1]")
        if not np.isfinite(self.repetition_penalty) or self.repetition_penalty <= 0.0:
            raise ValueError("repetition_penalty must be finite and > 0")

    @property
    def greedy(self) -> bool:
        return self.temperature <= 0.0


def make_rng(seed: int | None) -> np.random.Generator:
    return np.random.default_rng(np.random.PCG64(seed))


def penalize_logits(logits: np.ndarray, history_ids: list[int], penalty: float) -> np.ndarray:
    """Apply HF-style repetition penalty to a float32 copy of one logit row."""
    if penalty == 1.0 or not history_ids:
        return logits
    out = logits.copy()
    ids = np.fromiter(set(history_ids), dtype=np.int64)
    values = out[ids]
    out[ids] = np.where(values > 0.0, values / penalty, values * penalty)
    return out


def filtered_probs(logits: np.ndarray, params: SamplingParams) -> np.ndarray:
    """Temperature -> top_k -> top_p -> normalized float32 probabilities."""
    if params.greedy:
        probs = np.zeros_like(logits, dtype=np.float32)
        probs[int(np.argmax(logits))] = 1.0
        return probs
    values = logits.astype(np.float32) / np.float32(params.temperature)
    values -= values.max()
    probs = np.exp(values)
    probs /= probs.sum()
    if params.min_p > 0.0:
        threshold = params.min_p * float(probs.max())
        probs = np.where(probs >= threshold, probs, 0.0)
        total = float(probs.sum())
        if total > 0.0:
            probs /= total
    if params.top_k and params.top_k < probs.size:
        keep = np.argpartition(probs, -params.top_k)[-params.top_k :]
        filtered = np.zeros_like(probs)
        filtered[keep] = probs[keep]
        probs = filtered
    if params.top_p < 1.0:
        order = np.argsort(-probs)
        cumulative = np.cumsum(probs[order])
        # Keep the first token that crosses top_p (HF-style inclusive tail).
        cutoff = int(np.searchsorted(cumulative, params.top_p, side="left")) + 1
        cutoff = min(max(cutoff, 1), probs.size)
        filtered = np.zeros_like(probs)
        keep_ids = order[:cutoff]
        filtered[keep_ids] = probs[keep_ids]
        probs = filtered
    total = probs.sum()
    if not np.isfinite(total) or total <= 0.0:
        probs = np.zeros_like(probs)
        probs[int(np.argmax(logits))] = 1.0
        return probs
    probs /= total
    return probs


def sample_probs(rng: np.random.Generator, probs: np.ndarray) -> int:
    threshold = rng.random() * float(probs.sum())
    index = int(np.searchsorted(np.cumsum(probs), threshold, side="right"))
    return min(index, probs.size - 1)


def residual_distribution(
    target_probs: np.ndarray, support: np.ndarray, draft_probs: np.ndarray
) -> np.ndarray:
    """Normalized max(target - draft, 0) over the full vocab after a draft support."""
    residual = target_probs.copy()
    residual[support] -= draft_probs
    np.maximum(residual, 0.0, out=residual)
    total = float(residual.sum())
    if not np.isfinite(total) or total <= 0.0:
        return target_probs
    return residual / total


def speculative_accept(
    rng: np.random.Generator,
    target_probs: np.ndarray,
    support: np.ndarray,
    draft_probs: np.ndarray,
    token: int,
) -> bool:
    """Standard rejection test: accept draft token x with probability p(x)/q(x)."""
    matches = np.flatnonzero(support == token)
    if not matches.size:
        return False
    q_token = float(draft_probs[matches[0]])
    if q_token <= 0.0:
        return False
    return bool(rng.random() < min(1.0, float(target_probs[token]) / q_token))
