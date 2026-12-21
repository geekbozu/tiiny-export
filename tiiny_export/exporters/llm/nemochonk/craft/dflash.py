"""Native DFlash2 draft graph declarations (context-KV projection and block forward).

The draft projects target hidden taps (layers from the target model) into a
context KV cache and runs a block of ``block_size`` tokens (one anchor plus
mask tokens) through 5 conv-wrapped Qwen3-style layers, then produces target
lm_head logits and selector hidden projections.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Generic, Literal, TypeVar

import numpy as np
import torch

from tiiny_craft import (
    CheckpointBinding,
    DerivedConstant,
    DynamicSlice,
    FlashAttention,
    QuantizationPolicy,
    Tensor,
    TopK,
    WeightQuantization,
    add,
    component,
    concat,
    define,
    mul,
    nn,
    program,
    repeat_interleave,
    reshape,
    silu,
    slice_tensor,
    sub,
    transpose,
)
from tiiny_craft.nn import Parameter as CraftParameter
from tiiny_export.exporters.common.craft import QuantPrecision, kv_cache_ports, shared_length_ports
from tiiny_export.exporters.common.craft.llm import CachePorts, SharedPorts


T = TypeVar("T")


@dataclass(frozen=True)
class DFlashBlockSharedPorts(Generic[T]):
    valid: T
    current: T
    mask: T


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


@dataclass(frozen=True)
class DFlashRopeTable:
    config: DFlashConfig
    length: int
    component: Literal["cos", "sin"]

    def build(self) -> np.ndarray:
        inv = 1.0 / (
            self.config.rope_theta
            ** (torch.arange(0, self.config.head_dim, 2, dtype=torch.float32) / self.config.head_dim)
        )
        positions = torch.arange(self.length, dtype=torch.float32)
        freqs = torch.outer(positions, inv)
        emb = torch.cat((freqs, freqs), dim=-1)
        value = emb.cos() if self.component == "cos" else emb.sin()
        return np.ascontiguousarray(value.to(dtype=torch.float16).numpy())


def _grouped_conv(
    x: Tensor,
    coefficients: Tensor,
    base_kernel: Tensor,
    *,
    side: int,
    rows: int,
    hidden: int,
    groups: int,
    group_size: int,
    taps: int,
    scale: float = 1.0,
) -> Tensor:
    """Dynamic per-group depthwise conv along the block rows (causal, cross-block isolated).

    x: [1, rows, hidden]; coefficients: [1, rows, 2 * taps * groups] from the
    kernel projection; base_kernel: [2, taps, hidden] checkpoint base taps.
    Kept as 3-D ops over the full hidden axis: the equivalent 4-D grouped reshaping
    ([1, rows, groups, 16]) miscompiles on the NPU (wrong values at hidden=3072).
    """
    if scale != 1.0:
        # Homogeneous input scaling lets this side keep its output in the scaled residual stream.
        x = mul(x, scale)
    base_side = slice_tensor(base_kernel, 0, side, side + 1)
    out = None
    for tap in range(taps):
        start = (side * taps + tap) * groups
        cols = slice_tensor(coefficients, 2, start, start + groups)
        cols = repeat_interleave(cols, group_size, dim=2)
        base_tap = reshape(slice_tensor(base_side, 1, tap, tap + 1), (1, 1, hidden))
        weight = add(base_tap, cols)
        if tap == 0:
            source = x
        else:
            zeros = slice_tensor(x, 1, 0, tap)
            zeros = sub(zeros, zeros)
            source = concat((zeros, slice_tensor(x, 1, 0, rows - tap)), dim=1)
        term = mul(weight, source)
        out = term if out is None else add(out, term)
    return out


# Draft conv outputs reach ~3e5 with real weights while every residual-stream norm is
# scale-invariant; storing the residual stream / 16 keeps all FP16 graph tensors below 65504.
RESIDUAL_STREAM_SCALE = 1.0 / 16.0


def _residual_eps(config: DFlashConfig) -> float:
    # RMSNorm(divided_16 * x) matches RMSNorm(x) when eps scales with the stored values squared.
    return config.rms_norm_eps * RESIDUAL_STREAM_SCALE**2


class DFlashProject(nn.Module):
    """fc + hidden_norm: project concatenated target-layer features into draft hidden."""

    def __init__(self, config: DFlashConfig, *, bits: int) -> None:
        policy = QuantizationPolicy(weights=WeightQuantization(bits))
        self.fc = nn.Linear(
            config.num_context_features * config.hidden_size, config.hidden_size, precision=policy, bias=False
        )
        self.hidden_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.set_checkpoint_bindings(
            {
                "fc.weight": CheckpointBinding("dflash.fc.weight", absolute=True),
                "hidden_norm.weight": CheckpointBinding("dflash.hidden_norm.weight", absolute=True),
            }
        )

    @component(checkpoint="")
    def forward(self, features: Tensor) -> Tensor:
        return self.hidden_norm(self.fc(features))


class DFlashCtxAttnParams(nn.Module):
    """K/V projection parameters (checkpoint ``self_attn.*``) used by the context KV graph."""

    def __init__(self, config: DFlashConfig, *, bits: int) -> None:
        policy = QuantizationPolicy(weights=WeightQuantization(bits))
        self.k_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * config.head_dim, precision=policy, bias=False
        )
        self.v_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * config.head_dim, precision=policy, bias=False
        )
        self.k_norm = nn.RMSNorm(config.head_dim, eps=config.rms_norm_eps)


class DFlashCtxLayer(nn.Model):
    """Write projected context K/V rows into one draft layer's KV cache."""

    def __init__(
        self,
        config: DFlashConfig,
        *,
        sequence_length: int,
        context_length: int,
        cache_capacity: int,
        bits: int,
    ) -> None:
        self.sequence_length = sequence_length
        self.kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.self_attn = DFlashCtxAttnParams(config, bits=bits)
        self.rope = nn.RoPE()
        self.cache_k = nn.KVCache(
            axis=2, need_align=True, write_back=True, max_attention_length=config.sliding_window
        )
        self.cache_v = nn.KVCache(
            axis=2, need_align=True, write_back=True, max_attention_length=config.sliding_window
        )
        self.cos_table = DerivedConstant(
            "draft.rotary.cos",
            (context_length, self.head_dim),
            "float16",
            DFlashRopeTable(config, context_length, "cos"),
        )
        self.sin_table = DerivedConstant(
            "draft.rotary.sin",
            (context_length, self.head_dim),
            "float16",
            DFlashRopeTable(config, context_length, "sin"),
        )

    @component
    def forward(self, hidden: Tensor, ports: CachePorts[Tensor], shared: SharedPorts[Tensor]) -> Tensor:
        rows = self.sequence_length
        kv, dim = self.kv_heads, self.head_dim
        att = self.self_attn
        key = reshape(att.k_proj(hidden), (1, rows, kv, dim))
        key = att.k_norm(key)
        key = transpose(key, (0, 2, 1, 3))
        cos = reshape(DynamicSlice(rows, 0)(self.cos_table.value(), shared.valid), (1, 1, rows, dim))
        sin = reshape(DynamicSlice(rows, 0)(self.sin_table.value(), shared.valid), (1, 1, rows, dim))
        key = self.rope(key, cos, sin)
        value = reshape(att.v_proj(hidden), (1, rows, kv, dim))
        value = transpose(value, (0, 2, 1, 3))
        key_cache = self.cache_k(key, ports.key, valid_length=shared.valid, current_length=shared.current)
        value_cache = self.cache_v(value, ports.value, valid_length=shared.valid, current_length=shared.current)
        return add(slice_tensor(key_cache, 2, 0, 1), slice_tensor(value_cache, 2, 0, 1))


class DFlashCtxModel(nn.Module):
    def __init__(
        self,
        config: DFlashConfig,
        *,
        sequence_length: int,
        context_length: int,
        cache_capacity: int,
        bits: int,
    ) -> None:
        self.project = DFlashProject(config, bits=bits)
        self.layers = nn.ModuleList(
            (
                DFlashCtxLayer(
                    config,
                    sequence_length=sequence_length,
                    context_length=context_length,
                    cache_capacity=cache_capacity,
                    bits=bits,
                )
                for _ in range(config.num_hidden_layers)
            ),
            checkpoint="dflash.layers",
        )

    @program
    def forward(
        self,
        features: Tensor,
        caches: tuple[CachePorts[Tensor], ...],
        shared: SharedPorts[Tensor],
    ) -> tuple[Tensor, ...]:
        hidden = self.project(features)
        written: list[Tensor] = []
        for index, layer in enumerate(self.layers):
            written.append(layer(hidden, caches[index], shared))
        return tuple(written)


class ConvBaseKernel(nn.Module):
    """Single grouped-conv base kernel checkpoint tensor."""

    def __init__(self, config: DFlashConfig) -> None:
        self.base_kernel = CraftParameter((2, config.conv_kernel_size, config.hidden_size))


def _conv(x, coefficients, base_kernel, config: DFlashConfig, side: int, *, scale: float = 1.0):
    return _grouped_conv(
        x,
        coefficients,
        base_kernel,
        side=side,
        rows=config.block_size,
        hidden=config.hidden_size,
        groups=config.num_groups,
        group_size=config.conv_group_size,
        taps=config.conv_kernel_size,
        scale=scale,
    )


class DFlashConv(nn.Module):
    """Grouped-conv projection plus base taps (checkpoint ``attention_conv`` / ``mlp_conv``)."""

    def __init__(self, config: DFlashConfig, *, bits: int) -> None:
        self.config = config
        self.kernel_projection = nn.Linear(
            config.hidden_size,
            2 * config.conv_kernel_size * config.num_groups,
            precision=QuantizationPolicy(weights=WeightQuantization(bits)),
            bias=False,
        )
        self.base_kernel = CraftParameter((2, config.conv_kernel_size, config.hidden_size))

    def coefficients(self, hidden):
        return self.kernel_projection(hidden)

    def apply(self, x, coefficients, *, side: int):
        return _conv(x, coefficients, self.base_kernel.value(), self.config, side)


class DFlashAttentionParams(nn.Module):
    """Attention projection parameters (checkpoint ``self_attn.*``)."""

    def __init__(self, config: DFlashConfig, *, bits: int) -> None:
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        policy = QuantizationPolicy(weights=WeightQuantization(bits))
        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, precision=policy, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, precision=policy, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, precision=policy, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, precision=policy, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)


class DFlashMLP(nn.Module):
    def __init__(self, config: DFlashConfig, *, bits: int) -> None:
        policy = QuantizationPolicy(weights=WeightQuantization(bits))
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, precision=policy, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, precision=policy, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, precision=policy, bias=False)

    def forward(self, hidden):
        return self.down_proj(mul(silu(self.gate_proj(hidden)), self.up_proj(hidden)))


class DFlashSeed(nn.Module):
    """Zero carried input for the unified 5-layer draft loop (layer 0 residual seed)."""

    @component(checkpoint="")
    def forward(self, embeds: Tensor) -> tuple[Tensor, Tensor]:
        return sub(embeds, embeds), mul(embeds, RESIDUAL_STREAM_SCALE)


class DFlashPrep(nn.Module):
    """Layer entry for layers 1..N-1: residual add, input norm, attention conv side-0."""

    def __init__(self, config: DFlashConfig, *, block_size: int, bits: int) -> None:
        self.config = config
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=_residual_eps(config))
        self.attention_conv = DFlashConv(config, bits=bits)

    @component
    def forward(self, mlp_done: Tensor, residual: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        residual = add(mlp_done, residual)
        x = self.input_layernorm(residual)
        coefficients = self.attention_conv.coefficients(x)
        x_conv = self.attention_conv.apply(x, coefficients, side=0)
        return x_conv, coefficients, residual


class DFlashAttend(nn.Module):
    """Attention plus its side-1 output convolution and residual add."""

    def __init__(
        self,
        config: DFlashConfig,
        *,
        block_size: int,
        context_length: int,
        cache_capacity: int,
        bits: int,
        qkvp_bits: int,
    ) -> None:
        self.config = config
        self.block_size = block_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.self_attn = DFlashAttentionParams(config, bits=bits)
        self.attention_conv = ConvBaseKernel(config)
        self.rope = nn.RoPE()
        self.cache_k = nn.KVCache(
            axis=2, need_align=True, write_back=True, max_attention_length=config.sliding_window
        )
        self.cache_v = nn.KVCache(
            axis=2, need_align=True, write_back=True, max_attention_length=config.sliding_window
        )
        self.attention = FlashAttention(
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            is_causal=False,
            q_bits=qkvp_bits,
            k_bits=qkvp_bits,
            v_bits=qkvp_bits,
            p_bits=qkvp_bits,
        )
        self.cos_table = DerivedConstant(
            "draft.rotary.cos",
            (context_length, self.head_dim),
            "float16",
            DFlashRopeTable(config, context_length, "cos"),
        )
        self.sin_table = DerivedConstant(
            "draft.rotary.sin",
            (context_length, self.head_dim),
            "float16",
            DFlashRopeTable(config, context_length, "sin"),
        )

    @component
    def forward(
        self,
        x_conv: Tensor,
        coefficients: Tensor,
        residual: Tensor,
        ports: CachePorts[Tensor],
        shared: DFlashBlockSharedPorts[Tensor],
    ) -> Tensor:
        rows = self.block_size
        heads, kv, dim = self.num_heads, self.num_kv_heads, self.head_dim
        att = self.self_attn
        query = att.q_norm(reshape(att.q_proj(x_conv), (1, rows, heads, dim)))
        query = transpose(query, (0, 2, 1, 3))
        key = att.k_norm(reshape(att.k_proj(x_conv), (1, rows, kv, dim)))
        key = transpose(key, (0, 2, 1, 3))
        value = transpose(reshape(att.v_proj(x_conv), (1, rows, kv, dim)), (0, 2, 1, 3))
        cos = reshape(DynamicSlice(rows, 0)(self.cos_table.value(), shared.valid), (1, 1, rows, dim))
        sin = reshape(DynamicSlice(rows, 0)(self.sin_table.value(), shared.valid), (1, 1, rows, dim))
        query = self.rope(query, cos, sin)
        key = self.rope(key, cos, sin)
        key = self.cache_k(key, ports.key, valid_length=shared.valid, current_length=shared.current)
        value = self.cache_v(value, ports.value, valid_length=shared.valid, current_length=shared.current)
        context = self.attention(query, key, value, mask=shared.mask)
        context = reshape(transpose(context, (0, 2, 1, 3)), (1, rows, heads * dim))
        attn_out = att.o_proj(context)
        attn_conv = _conv(
            attn_out,
            coefficients,
            self.attention_conv.base_kernel.value(),
            self.config,
            side=1,
            scale=RESIDUAL_STREAM_SCALE,
        )
        return add(attn_conv, residual)


class DFlashPostAttn(nn.Module):
    """Post-attention norm, MLP conv coefficients and side-0 convolution."""

    def __init__(self, config: DFlashConfig, *, block_size: int, bits: int) -> None:
        self.config = config
        self.post_attention_layernorm = nn.RMSNorm(config.hidden_size, eps=_residual_eps(config))
        self.mlp_conv = DFlashConv(config, bits=bits)

    @component
    def forward(self, residual: Tensor) -> tuple[Tensor, Tensor]:
        x = self.post_attention_layernorm(residual)
        coefficients = self.mlp_conv.coefficients(x)
        x_conv = self.mlp_conv.apply(x, coefficients, side=0)
        return x_conv, coefficients


class DFlashMLPPhase(nn.Module):
    """MLP and its side-1 output convolution."""

    def __init__(self, config: DFlashConfig, *, block_size: int, bits: int) -> None:
        self.config = config
        self.mlp = DFlashMLP(config, bits=bits)
        self.mlp_conv = ConvBaseKernel(config)

    @component
    def forward(self, x_conv: Tensor, coefficients: Tensor) -> Tensor:
        mlp_out = self.mlp.forward(x_conv)
        return _conv(
            mlp_out,
            coefficients,
            self.mlp_conv.base_kernel.value(),
            self.config,
            side=1,
            scale=RESIDUAL_STREAM_SCALE,
        )


class DFlashHead(nn.Module):
    """Final norm + lm_head/selector over the 7 predicted rows (row 0 is the anchor)."""

    def __init__(self, config: DFlashConfig, *, head_bits: int) -> None:
        self.config = config
        self.norm = nn.RMSNorm(config.hidden_size, eps=_residual_eps(config))
        self.lm_head = nn.Linear(
            config.hidden_size,
            config.vocab_size,
            bias=False,
            precision=QuantizationPolicy(weights=WeightQuantization(head_bits)),
        )
        self.selector = nn.Linear(
            config.hidden_size,
            config.selector_rank,
            bias=False,
            precision=QuantizationPolicy(weights=WeightQuantization(head_bits)),
        )
        self.topk = TopK(
            config.selector_top_k,
            dim=-1,
            largest=True,
            sorted=True,
            algorithm="xh2_vp",
        )
        self.set_checkpoint_bindings(
            {
                "norm.weight": CheckpointBinding("dflash.norm.weight", absolute=True),
                "lm_head.weight": CheckpointBinding("output.weight", absolute=True),
                "selector.weight": CheckpointBinding(
                    "dflash.candidate_selector.hidden_projection.weight", absolute=True
                ),
            }
        )

    @component(checkpoint="")
    def forward(self, mlp_done: Tensor, residual: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        hidden = self.norm(add(mlp_done, residual))
        hidden = slice_tensor(hidden, 1, 1, self.config.block_size)
        values, indices = self.topk(self.lm_head(hidden))
        return values, indices, self.selector(hidden)


class DFlashBlockModel(nn.Module):
    def __init__(
        self,
        config: DFlashConfig,
        *,
        block_size: int,
        context_length: int,
        cache_capacity: int,
        attention_bits: int,
        ffn_bits: int,
        head_bits: int,
        attention_qkvp_bits: int,
        conv_bits: int = 4,
    ) -> None:
        n = config.num_hidden_layers
        self.seed = DFlashSeed()
        self.prep = nn.ModuleList(
            (DFlashPrep(config, block_size=block_size, bits=conv_bits) for _ in range(n)),
            checkpoint="dflash.layers",
        )
        self.attend = nn.ModuleList(
            (
                DFlashAttend(
                    config,
                    block_size=block_size,
                    context_length=context_length,
                    cache_capacity=cache_capacity,
                    bits=attention_bits,
                    qkvp_bits=attention_qkvp_bits,
                )
                for _ in range(n)
            ),
            checkpoint="dflash.layers",
        )
        self.post_attn = nn.ModuleList(
            (DFlashPostAttn(config, block_size=block_size, bits=conv_bits) for _ in range(n)),
            checkpoint="dflash.layers",
        )
        self.mlp_phase = nn.ModuleList(
            (DFlashMLPPhase(config, block_size=block_size, bits=ffn_bits) for _ in range(n)),
            checkpoint="dflash.layers",
        )
        self.draft_head = DFlashHead(config, head_bits=head_bits)

    @program
    def forward(
        self,
        embeds: Tensor,
        caches: tuple[CachePorts[Tensor], ...],
        shared: DFlashBlockSharedPorts[Tensor],
    ) -> dict[str, Tensor]:
        mlp_done, residual = self.seed(embeds)
        for index in range(len(self.attend)):
            x_conv, coefficients, residual = self.prep[index](mlp_done, residual)
            residual = self.attend[index](x_conv, coefficients, residual, caches[index], shared)
            x2, coeffs2 = self.post_attn[index](residual)
            mlp_done = self.mlp_phase[index](x2, coeffs2)
        values, indices, proj = self.draft_head(mlp_done, residual)
        return {"topk_values": values, "topk_ids": indices, "proj": proj}


@dataclass(frozen=True)
class DFlashCtxGraph:
    config: DFlashConfig
    sequence_length: int
    context_length: int
    cache_capacity: int
    precision: QuantPrecision

    @property
    def component(self) -> str:
        return f"ctx{self.sequence_length}"

    def features_spec(self):
        import tiiny_ir as tir

        return tir.TensorSpec((1, self.sequence_length, self.config.num_context_features * self.config.hidden_size))

    def cache_spec(self):
        import tiiny_ir as tir

        return tir.TensorSpec((1, self.config.num_key_value_heads, self.cache_capacity, self.config.head_dim))

    def layer_ports(self):
        return kv_cache_ports(self.cache_spec().shape, cache_hmfp=False)

    def shared_ports(self):
        return shared_length_ports()

    @cached_property
    def model(self) -> DFlashCtxModel:
        return DFlashCtxModel(
            self.config,
            sequence_length=self.sequence_length,
            context_length=self.context_length,
            cache_capacity=self.cache_capacity,
            bits=self.precision.ffn_weights,
        )

    @cached_property
    def definition(self):
        return define(
            self.model,
            self.features_spec(),
            tuple(self.layer_ports() for _ in range(self.config.num_hidden_layers)),
            self.shared_ports(),
        )


@dataclass(frozen=True)
class DFlashBlockGraph:
    config: DFlashConfig
    block_size: int
    context_length: int
    cache_capacity: int
    precision: QuantPrecision

    @property
    def component(self) -> str:
        return f"block{self.block_size}"

    def embeds_spec(self):
        import tiiny_ir as tir

        return tir.TensorSpec((1, self.block_size, self.config.hidden_size))

    def cache_spec(self):
        import tiiny_ir as tir

        return tir.TensorSpec((1, self.config.num_key_value_heads, self.cache_capacity, self.config.head_dim))

    def layer_ports(self):
        return kv_cache_ports(self.cache_spec().shape, cache_hmfp=False)

    def shared_ports(self):
        import tiiny_ir as tir

        out_len = ((self.config.sliding_window + self.block_size - 1 + 15) // 16) * 16
        lengths = shared_length_ports()
        return DFlashBlockSharedPorts(
            valid=lengths.valid,
            current=lengths.current,
            mask=tir.TensorSpec((1, 1, self.block_size, out_len)),
        )

    @cached_property
    def model(self) -> DFlashBlockModel:
        return DFlashBlockModel(
            self.config,
            block_size=self.block_size,
            context_length=self.context_length,
            cache_capacity=self.cache_capacity,
            attention_bits=self.precision.attention_weights,
            ffn_bits=self.precision.ffn_weights,
            head_bits=self.precision.head_weights,
            attention_qkvp_bits=self.precision.attention_qkvp,
        )

    @cached_property
    def definition(self):
        return define(
            self.model,
            self.embeds_spec(),
            tuple(self.layer_ports() for _ in range(self.config.num_hidden_layers)),
            self.shared_ports(),
        )
