"""tiiny_craft declarations for the Nanbeige decoder and output-head graphs.

Parameters are typed slots resolved through ``tir.ConstantBinding``; building
MLIR never reads checkpoint payloads. SSFP mantissa/scale operands are produced
offline from the sibling ``*.weight`` tensor before package export.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Generic, TypeVar

from tiiny_craft import (
    CheckpointBinding,
    DerivedConstant,
    DynamicSlice,
    FlashAttention,
    QuantizationPolicy,
    Tensor,
    WeightQuantization,
    add,
    argmax,
    component,
    concat,
    gather,
    mul,
    nn,
    program,
    reshape,
    silu,
    sub,
    transpose,
)


T = TypeVar("T")


@dataclass(frozen=True)
class CachePorts(Generic[T]):
    key: T
    value: T


@dataclass(frozen=True)
class SharedPorts(Generic[T]):
    valid: T
    current: T


def _normalized_rope_scaling(hf: dict) -> dict | None:
    scaling = hf.get("rope_scaling")
    if not isinstance(scaling, dict):
        return scaling
    normalized = {key: value for key, value in scaling.items() if key != "rope_theta"}
    max_positions = int(hf.get("max_position_embeddings", 0))
    if normalized.get("original_max_position_embeddings") == max_positions:
        normalized.pop("original_max_position_embeddings", None)
    if normalized.get("rope_type", "default") == "default":
        return None
    return normalized


@dataclass(frozen=True)
class NanbeigeCraftConfig:
    """Fields that determine the Nanbeige decoder graph structure."""

    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_loops: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    vocab_size: int
    max_position_embeddings: int
    rope_theta: float
    tie_word_embeddings: bool
    hidden_act: str
    attention_bias: bool
    skip_loop_final_norm: bool
    rope_scaling: dict | None

    @property
    def logical_layers(self) -> int:
        return self.num_hidden_layers * self.num_loops

    @classmethod
    def from_model_dir(cls, model_dir: str | Path) -> NanbeigeCraftConfig:
        path = Path(model_dir) / "config.json"
        try:
            hf = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"{model_dir}: invalid or unsupported config: {exc}") from exc
        if hf.get("model_type") != "nanbeige":
            raise ValueError(f"{model_dir}: expected model_type 'nanbeige', got {hf.get('model_type')!r}")
        return cls.from_hf_config(hf)

    @classmethod
    def from_hf_config(cls, hf: dict) -> NanbeigeCraftConfig:
        heads = int(hf["num_attention_heads"])
        hidden = int(hf["hidden_size"])
        rope_parameters = hf.get("rope_parameters") or {}
        return cls(
            hidden_size=hidden,
            intermediate_size=int(hf["intermediate_size"]),
            num_hidden_layers=int(hf["num_hidden_layers"]),
            num_loops=int(hf.get("num_loops", 1)),
            num_attention_heads=heads,
            num_key_value_heads=int(hf.get("num_key_value_heads", heads)),
            head_dim=int(hf.get("head_dim") or hidden // heads),
            rms_norm_eps=float(hf["rms_norm_eps"]),
            vocab_size=int(hf["vocab_size"]),
            max_position_embeddings=int(hf.get("max_position_embeddings", 0)),
            rope_theta=float(rope_parameters.get("rope_theta", hf.get("rope_theta", 10000.0))),
            tie_word_embeddings=bool(hf.get("tie_word_embeddings", False)),
            hidden_act=str(hf.get("hidden_act", "silu")),
            attention_bias=bool(hf.get("attention_bias", False)),
            skip_loop_final_norm=bool(hf.get("skip_loop_final_norm", False)),
            rope_scaling=_normalized_rope_scaling(hf),
        )

    def validate(self, *, context_length: int, sequence_lengths: tuple[int, ...]) -> None:
        """Reject structures the current craft graph does not describe."""
        problems: list[str] = []
        if self.hidden_act != "silu":
            problems.append(f"hidden_act={self.hidden_act!r}; craft currently describes SiLU FFNs")
        if self.attention_bias:
            problems.append("attention_bias=True is not described by the craft graph")
        if self.skip_loop_final_norm:
            problems.append("skip_loop_final_norm=True is not described by the craft graph")
        if self.rope_scaling is not None and not isinstance(self.rope_scaling, dict):
            problems.append(f"rope_scaling must be an object or null, got {self.rope_scaling!r}")
        elif isinstance(self.rope_scaling, dict) and "dynamic" in str(self.rope_scaling.get("rope_type", "")):
            problems.append("dynamic rope_scaling requires a static cos/sin table")
        if self.num_hidden_layers < 1:
            problems.append("num_hidden_layers must be positive")
        if self.num_loops < 1:
            problems.append("num_loops must be positive")
        if self.num_key_value_heads < 1 or self.num_attention_heads % self.num_key_value_heads:
            problems.append("num_attention_heads must be a positive multiple of num_key_value_heads")
        if self.head_dim < 2 or self.head_dim % 2:
            problems.append("head_dim must be an even positive integer for half-rotation RoPE")
        if not math.isfinite(self.rms_norm_eps) or self.rms_norm_eps <= 0:
            problems.append("rms_norm_eps must be finite and positive")
        query_size = self.num_attention_heads * self.head_dim
        key_value_size = self.num_key_value_heads * self.head_dim
        for name, size, multiple in (
            ("hidden_size", self.hidden_size, 64),
            ("intermediate_size", self.intermediate_size, 64),
            ("q_proj input", self.hidden_size, 64),
            ("q_proj output", query_size, 32),
            ("k_proj/v_proj output", key_value_size, 32),
            ("o_proj input", query_size, 64),
            ("gate_proj/up_proj output", self.intermediate_size, 32),
            ("down_proj input", self.intermediate_size, 64),
            ("lm_head output (vocab_size)", self.vocab_size, 32),
        ):
            if size % multiple:
                problems.append(f"{name}={size} must be a multiple of {multiple} for SSFP packing")
        if context_length < 2 or context_length % 64:
            problems.append("context_length must be a positive multiple of 64")
        if not sequence_lengths:
            problems.append("at least one input sequence length is required")
        for length in sequence_lengths:
            if length < 1 or length > context_length:
                problems.append(f"input sequence length {length} must be in [1, {context_length}]")
        if problems:
            raise ValueError("unsupported Nanbeige craft export: " + "; ".join(problems))


class NanbeigeAttention(nn.Module):
    def __init__(
        self,
        *,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        sequence_length: int,
        context_length: int,
        bits: int,
        qkvp_bits: int,
        cos_table: DerivedConstant,
        sin_table: DerivedConstant,
    ) -> None:
        self.sequence_length = sequence_length
        self.context_length = context_length
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.cos_table = cos_table
        self.sin_table = sin_table
        policy = QuantizationPolicy(weights=WeightQuantization(bits))
        self.q_proj = nn.Linear(hidden_size, num_attention_heads * head_dim, precision=policy, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_key_value_heads * head_dim, precision=policy, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_key_value_heads * head_dim, precision=policy, bias=False)
        self.o_proj = nn.Linear(num_attention_heads * head_dim, hidden_size, precision=policy, bias=False)
        self.rope = nn.RoPE()
        self.cache = nn.KVCache(axis=2, need_align=True, write_back=True)
        self.attention = FlashAttention(
            num_heads=num_attention_heads,
            num_kv_heads=num_key_value_heads,
            is_causal=True,
            q_bits=qkvp_bits,
            k_bits=qkvp_bits,
            v_bits=qkvp_bits,
            p_bits=qkvp_bits,
        )

    def forward(
        self,
        hidden: Tensor,
        ports: CachePorts[Tensor],
        shared: SharedPorts[Tensor],
    ) -> Tensor:
        sequence = self.sequence_length
        heads, kv_heads, head_dim = self.num_attention_heads, self.num_key_value_heads, self.head_dim
        query = reshape(self.q_proj(hidden), (1, sequence, heads, head_dim))
        key = reshape(self.k_proj(hidden), (1, sequence, kv_heads, head_dim))
        value = reshape(self.v_proj(hidden), (1, sequence, kv_heads, head_dim))
        query = transpose(query, (0, 2, 1, 3))
        key = transpose(key, (0, 2, 1, 3))
        value = transpose(value, (0, 2, 1, 3))
        cos_table = self.cos_table.value()
        sin_table = self.sin_table.value()
        cos = reshape(DynamicSlice(sequence, 0)(cos_table, shared.valid), (1, 1, sequence, head_dim))
        sin = reshape(DynamicSlice(sequence, 0)(sin_table, shared.valid), (1, 1, sequence, head_dim))
        query = self.rope(query, cos, sin)
        key = self.rope(key, cos, sin)
        key = self.cache(key, ports.key, valid_length=shared.valid, current_length=shared.current)
        value = self.cache(value, ports.value, valid_length=shared.valid, current_length=shared.current)
        context = self.attention(query, key, value, past_seq_length=shared.valid, current_input_length=shared.current)
        context = reshape(transpose(context, (0, 2, 1, 3)), (1, sequence, heads * head_dim))
        return self.o_proj(context)


class NanbeigeMLP(nn.Module):
    def __init__(self, *, hidden_size: int, intermediate_size: int, bits: int) -> None:
        policy = QuantizationPolicy(weights=WeightQuantization(bits))
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, precision=policy, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, precision=policy, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, precision=policy, bias=False)

    def forward(self, hidden: Tensor) -> Tensor:
        return self.down_proj(mul(silu(self.gate_proj(hidden)), self.up_proj(hidden)))


class NanbeigeDecoderLayer(nn.Model):
    """One decoder block reused across both loop passes through the device schedule."""

    def __init__(
        self,
        config: NanbeigeCraftConfig,
        *,
        sequence_length: int,
        context_length: int,
        attention_bits: int,
        ffn_bits: int,
        attention_qkvp_bits: int,
        last_token: bool = False,
        loop_norm: bool = False,
    ) -> None:
        from tiiny_export.exporters.llm.nanbeige.craft.weights import RopeTable

        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = NanbeigeAttention(
            hidden_size=config.hidden_size,
            num_attention_heads=config.num_attention_heads,
            num_key_value_heads=config.num_key_value_heads,
            head_dim=config.head_dim,
            sequence_length=sequence_length,
            context_length=context_length,
            bits=attention_bits,
            qkvp_bits=attention_qkvp_bits,
            cos_table=DerivedConstant(
                "model.rotary.cos",
                (context_length, config.head_dim),
                "float16",
                RopeTable(config, context_length, "cos"),
            ),
            sin_table=DerivedConstant(
                "model.rotary.sin",
                (context_length, config.head_dim),
                "float16",
                RopeTable(config, context_length, "sin"),
            ),
        )
        self.post_attention_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = NanbeigeMLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            bits=ffn_bits,
        )
        self.last_token = last_token
        self.loop_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps) if loop_norm else None
        if loop_norm:
            # The loop-exit RMSNorm shares the final norm weights (model.norm.weight).
            self.set_checkpoint_bindings({"loop_norm.weight": CheckpointBinding("model.norm.weight", absolute=True)})

    @component
    def forward(
        self,
        hidden: Tensor,
        ports: CachePorts[Tensor],
        shared: SharedPorts[Tensor],
    ) -> Tensor:
        attended = add(hidden, self.self_attn.forward(self.input_layernorm(hidden), ports, shared))
        if self.last_token:
            attended = gather(attended, sub(shared.current, 1), dim=1)
        hidden = add(attended, self.mlp.forward(self.post_attention_layernorm(attended)))
        if self.loop_norm is not None:
            hidden = self.loop_norm(hidden)
        return hidden


class NanbeigeHead(nn.Model):
    """Final RMSNorm and LM head, one stage with a single constants row."""

    def __init__(self, config: NanbeigeCraftConfig, *, bits: int, argmax_output: bool = False) -> None:
        self.argmax_output = bool(argmax_output)
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(
            config.hidden_size,
            config.vocab_size,
            bias=False,
            precision=QuantizationPolicy(weights=WeightQuantization(bits)),
        )
        self.set_checkpoint_bindings(
            {
                "norm.weight": CheckpointBinding("model.norm.weight", absolute=True),
                "lm_head.weight": CheckpointBinding(
                    "model.embed_tokens.weight" if config.tie_word_embeddings else "lm_head.weight", absolute=True
                ),
            }
        )

    @component(checkpoint="")
    def forward(self, hidden: Tensor) -> Tensor:
        logits = self.lm_head(self.norm(hidden))
        if self.argmax_output:
            return argmax(logits, dim=-1, keepdim=True)
        return logits


class NanbeigeTapConcat(nn.Model):
    """Concatenate the five tapped hidden states into the draft feature tensor."""

    @component(checkpoint="")
    def forward(self, t0: Tensor, t1: Tensor, t2: Tensor, t3: Tensor, t4: Tensor) -> Tensor:
        return concat((t0, t1, t2, t3, t4), dim=-1)


class NanbeigeModel(nn.Module):
    """Declare the physical layers once per loop pass; both passes bind the same checkpoint tensors."""

    def __init__(
        self,
        config: NanbeigeCraftConfig,
        *,
        sequence_length: int,
        context_length: int,
        attention_bits: int,
        ffn_bits: int,
        head_bits: int,
        attention_qkvp_bits: int,
        last_token: bool = True,
        taps: tuple[int, ...] = (),
        argmax_output: bool = False,
    ) -> None:
        def build_layer(index: int, *, last_token: bool = False, loop_norm: bool = False) -> NanbeigeDecoderLayer:
            return NanbeigeDecoderLayer(
                config,
                sequence_length=sequence_length,
                context_length=context_length,
                attention_bits=attention_bits,
                ffn_bits=ffn_bits,
                attention_qkvp_bits=attention_qkvp_bits,
                last_token=last_token,
                loop_norm=loop_norm,
            )

        last_index = config.num_hidden_layers - 1
        self.taps = tuple(taps)
        if any(index < 0 or index >= config.logical_layers for index in self.taps):
            raise ValueError(f"tap layers {self.taps} out of range for {config.logical_layers} logical layers")
        if self.taps and len(self.taps) != 5:
            raise ValueError("Nanbeige exposes five DFlash taps")
        self.loop0 = nn.ModuleList(
            (build_layer(index, loop_norm=index == last_index) for index in range(config.num_hidden_layers)),
            checkpoint="model.layers",
        )
        self.loop1 = nn.ModuleList(
            (
                build_layer(index, last_token=last_token and index == last_index)
                for index in range(config.num_hidden_layers)
            ),
            checkpoint="model.layers",
        )
        self.head = NanbeigeHead(config, bits=head_bits, argmax_output=argmax_output)
        self.tap_concat = NanbeigeTapConcat()

    @program
    def forward(
        self,
        hidden: Tensor,
        caches: tuple[CachePorts[Tensor], ...],
        shared: SharedPorts[Tensor],
    ) -> Tensor | dict[str, Tensor]:
        per_loop = len(self.loop0)
        captured: list[Tensor] = []
        for index, layer in enumerate(self.loop0):
            hidden = layer(hidden, caches[index], shared)
            if index in self.taps:
                captured.append(hidden)
        for index, layer in enumerate(self.loop1):
            hidden = layer(hidden, caches[per_loop + index], shared)
            if per_loop + index in self.taps:
                captured.append(hidden)
        head_output = self.head(hidden)
        if not self.taps:
            return head_output
        return {
            "argmax" if self.head.argmax_output else "logits": head_output,
            "features": self.tap_concat(captured[0], captured[1], captured[2], captured[3], captured[4]),
        }
