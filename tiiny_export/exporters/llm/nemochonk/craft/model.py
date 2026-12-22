"""Native Craft modules for NemoChonk decoder components."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, TypeVar

import numpy as np

from tiiny_craft import (
    HMFP,
    CheckpointBinding,
    DynamicSlice,
    FlashAttention,
    Gather,
    GDRRecurrentScan,
    KVCache,
    Normalization,
    OneHot,
    RoPE,
    SSFPExpertWeights,
    Tensor,
    TensorTransform,
    TopK,
    add,
    cast,
    concat,
    constant,
    div,
    gelu,
    greater,
    less_equal,
    matmul,
    mul,
    nn,
    relu,
    reshape,
    sigmoid,
    silu,
    softplus,
    sub,
    tanh,
    transpose,
)
from tiiny_craft.ops.indexing import GatherElements
from tiiny_craft.ops.reduction import reduce_sum
from tiiny_craft.ops.tensor import Slice


T = TypeVar("T")


@dataclass(frozen=True)
class GDPCachePorts(Generic[T]):
    conv: T
    state: T


def _clamped_relu2(value: Tensor, clamp_scale: float) -> Tensor:
    clamped = mul(clamp_scale, tanh(mul(1.0 / clamp_scale, value)))
    activated = relu(clamped)
    return mul(activated, activated)


class NemoChonkExpert(nn.Module):
    """One non-gated latent expert with tanh-clamped squared-ReLU activation."""

    def __init__(
        self,
        layer_idx: int,
        expert_idx: int,
        *,
        latent_size: int = 768,
        intermediate_size: int = 4096,
        clamp_scale: float = 16.0,
        bits: int = 4,
        prefix: str | None = None,
    ) -> None:
        self.clamp_scale = clamp_scale
        self.w1 = nn.SSFPLinear(latent_size, intermediate_size, bits=bits, bias=False)
        self.w2 = nn.SSFPLinear(intermediate_size, latent_size, bits=bits, bias=False)
        prefix = prefix or f"layers.{layer_idx}.experts.{expert_idx}"
        self.set_checkpoint_bindings(
            {
                "w1.weight": CheckpointBinding(f"{prefix}.w1.weight", absolute=True),
                "w2.weight": CheckpointBinding(f"{prefix}.w2.weight", absolute=True),
            }
        )

    def forward(self, hidden: Tensor) -> Tensor:
        return self.w2(_clamped_relu2(self.w1(hidden), self.clamp_scale))


class NemoChonkSharedExpert(nn.Module):
    """Non-gated shared expert with clamped squared-ReLU activation."""

    def __init__(self, layer_idx: int, *, bits: int = 4, clamp_scale: float = 16.0, prefix: str | None = None) -> None:
        self.clamp_scale = clamp_scale
        prefix = prefix or f"layers.{layer_idx}.shared_experts"
        self.w1 = nn.SSFPLinear(3072, 4096, bits=8, bias=False)
        self.w2 = nn.SSFPLinear(4096, 3072, bits=8, bias=False)
        self.set_checkpoint_bindings(
            {
                "w1.weight": CheckpointBinding(f"{prefix}.w1.weight", absolute=True),
                "w2.weight": CheckpointBinding(f"{prefix}.w2.weight", absolute=True),
            }
        )

    def forward(self, hidden: Tensor) -> Tensor:
        return self.w2(_clamped_relu2(self.w1(hidden), self.clamp_scale))


def _moe_clamped_relu2_table(clamp_scale: float = 16.0) -> np.ndarray:
    cuts = np.array(
        [
            -65504.0,
            -1000.0,
            0.0,
            0.125,
            0.5,
            2.0,
            8.0,
            24.0,
            56.0,
            128.0,
            65504.0,
        ],
        dtype=np.float32,
    )
    samples = np.concatenate(
        [np.linspace(a, b, 33, dtype=np.float32)[:-1] for a, b in zip(cuts[1:9], cuts[2:10])] + [cuts[[9, 10, 0]]]
    )
    clamped = clamp_scale * np.tanh(samples / clamp_scale)
    values = np.maximum(clamped, 0.0) ** 2
    scales = (np.array([1] + [32] * 8 + [1], dtype=np.float32) / np.diff(cuts)).astype(np.float16)
    return np.concatenate((values.astype(np.float16), scales, cuts.astype(np.float16)))


class NemoChonkRouteWeights(nn.Module):
    """Normalize the selected router probabilities and apply the routed scale."""

    def __init__(self, routed_scale: float = 3.16) -> None:
        self.routed_scale = routed_scale
        self.gather = GatherElements(dim=-1)

    def forward(self, scores: Tensor, indices: Tensor) -> Tensor:
        gathered = self.gather(scores, indices)
        denom = reduce_sum(gathered, dim=-1, keepdim=True)
        return mul(div(gathered, denom), self.routed_scale)


class NemoChonkNativeMoE(nn.MoE):
    """Native routed-expert block for a resident subset of the 512 experts."""

    def __init__(self, *, prefix: str, expert_ids: tuple[int, ...], bits: int = 4, top_k: int = 10) -> None:
        super().__init__(
            768,
            4096,
            len(expert_ids),
            top_k,
            gated=False,
            bias=False,
            bits=bits,
            activation_type="relu2",
            normalize_routing_weights=False,
            topk_outside=False,
        )
        self._activation_table = _moe_clamped_relu2_table(16.0)
        expert_prefix = prefix if prefix.endswith(".experts") else f"{prefix}.experts"
        self.set_checkpoint_bindings(
            {
                "up.weight": CheckpointBinding(
                    tuple(f"{expert_prefix}.{expert}.w1.weight" for expert in expert_ids),
                    transforms=(TensorTransform.stack(),),
                    absolute=True,
                ),
                "down.weight": CheckpointBinding(
                    tuple(f"{expert_prefix}.{expert}.w2.weight" for expert in expert_ids),
                    transforms=(TensorTransform.stack(),),
                    absolute=True,
                ),
            }
        )

    def forward(self, hidden: Tensor, probabilities: Tensor) -> Tensor:
        parameters = SSFPExpertWeights(self.up.operands(), self.down.operands(), None)
        return self._operator(
            hidden,
            probabilities,
            parameters,
            activation_table=constant(self._activation_table),
        )


class NemoChonkRoutedMoE(nn.Module):
    """In-graph routing normalization plus native MoE over all resident experts."""

    def __init__(
        self,
        *,
        prefix: str,
        num_experts: int = 512,
        bits: int = 4,
        top_k: int = 10,
        routed_scale: float = 3.16,
        sequence_length: int = 1,
    ) -> None:
        self.num_experts = num_experts
        self.routed_scale = routed_scale
        self.top_k = top_k
        self.sequence_length = sequence_length
        self.experts = NemoChonkNativeMoE(
            prefix=prefix,
            expert_ids=tuple(range(num_experts)),
            bits=bits,
            top_k=top_k,
        )
        self.gather = GatherElements(dim=-1)
        self.one_hot = OneHot(num_classes=self.num_experts, axis=-1, dtype="float16")

    def _probabilities(self, scores: Tensor, indices: Tensor) -> Tensor:
        gathered = self.gather(scores, indices)
        denom = reduce_sum(gathered, dim=-1, keepdim=True)
        weights = mul(div(gathered, denom), self.routed_scale)
        # OneHot broadcast is broken when a leading dimension exceeds 1 on XH2;
        # flatten to a single leading batch row before expanding classes.
        flat_indices = reshape(indices, (1, self.sequence_length * self.top_k))
        mask = self.one_hot(flat_indices)
        flat_weights = reshape(weights, (1, self.sequence_length * self.top_k, 1))
        weighted = reshape(mul(mask, flat_weights), (1, self.sequence_length, self.top_k, self.num_experts))
        return reduce_sum(weighted, dim=2)

    def forward(self, latent: Tensor, scores: Tensor, indices: Tensor) -> Tensor:
        probabilities = self._probabilities(scores, indices)
        return mul(self.experts(latent, probabilities), 2.0)


class NemoChonkRouter(nn.Module):
    """Sigmoid score-space router with per-expert load-balancing bias."""

    def __init__(self, layer_idx: int, *, top_k: int = 10, prefix: str | None = None) -> None:
        self.top_k = top_k
        # Source router is FP32; compiler-default HMFP8 flips top-k boundaries.
        self.gate = nn.Linear(3072, 512, precision=HMFP(16, 16), bias=False)
        self.router_biases = nn.Parameter((512,))
        self.bias_shape = (1, 1, 512)
        prefix = prefix or f"layers.{layer_idx}"
        self.set_checkpoint_bindings(
            {
                "gate.weight": CheckpointBinding(f"{prefix}.gate.weight", absolute=True),
                "router_biases": CheckpointBinding(f"{prefix}.router_biases", absolute=True),
            }
        )

    def forward(self, hidden: Tensor) -> tuple[Tensor, Tensor]:
        scores = sigmoid(self.gate(hidden))
        keys = add(scores, reshape(self.router_biases.value(), self.bias_shape))
        indices = TopK(self.top_k, dim=-1, largest=True, sorted=True, algorithm="stable")(keys)[1]
        return scores, indices


class NemoChonkMoEProbe(nn.Module):
    """One routed expert plus shared expert and router over native MoE paths."""

    def __init__(self, layer_idx: int, *, bits: int = 4, prefix: str | None = None) -> None:
        self.shortcut_norm = nn.RMSNorm(3072, eps=1e-5)
        self.routed_down = nn.SSFPLinear(3072, 768, bits=8, bias=False)
        self.routed_norm = nn.RMSNorm(768, eps=1e-5)
        self.routed_up = nn.SSFPLinear(768, 3072, bits=8, bias=False)
        prefix = prefix or f"layers.{layer_idx}"
        self.expert0 = NemoChonkExpert(layer_idx, 0, bits=bits, prefix=f"{prefix}.experts.0")
        self.shared = NemoChonkSharedExpert(layer_idx, bits=bits, prefix=f"{prefix}.shared_experts")
        self.router = NemoChonkRouter(layer_idx, prefix=prefix)
        self.set_checkpoint_bindings(
            {
                "shortcut_norm.weight": CheckpointBinding(f"{prefix}.shortcut_moe_pre_norm.weight", absolute=True),
                "routed_down.weight": CheckpointBinding(f"{prefix}.routed_expert_down_proj.weight", absolute=True),
                "routed_norm.weight": CheckpointBinding(f"{prefix}.routed_expert_norm.weight", absolute=True),
                "routed_up.weight": CheckpointBinding(f"{prefix}.routed_expert_up_proj.weight", absolute=True),
            }
        )

    def forward(self, shortcut_residual: Tensor, ffn_normed: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        shortcut = self.shortcut_norm(shortcut_residual)
        scores, indices = self.router(shortcut)
        routed = self.routed_up(self.routed_norm(self.expert0(self.routed_down(shortcut))))
        shared = self.shared(ffn_normed)
        return routed, shared, scores, indices


class NemoChonkResidualReader(nn.Module):
    """Read a single hidden vector from three wide-residual streams."""

    def __init__(self, *, sequence_length: int, read_logit_key: str) -> None:
        self.sequence_length = sequence_length
        self.read_logit = nn.Parameter((3,))
        self.set_checkpoint_bindings({"read_logit": CheckpointBinding(read_logit_key, absolute=True)})

    def read(self, streams: Tensor) -> Tensor:
        residuals = reshape(streams, (1, self.sequence_length, 3, 3072))
        logit = add(self.read_logit.value(), 0.0)
        factors = reshape(sigmoid(logit), (1, 1, 3, 1))
        return reduce_sum(mul(residuals, factors), dim=2)

    def forward(self, streams: Tensor) -> Tensor:
        return self.read(streams)


class NemoChonkResidualConnection(NemoChonkResidualReader):
    """Read and write three wide-residual streams with learned retention."""

    def __init__(self, *, sequence_length: int, prefix: str, max_forget: float = 0.1) -> None:
        super().__init__(
            sequence_length=sequence_length,
            read_logit_key=f"{prefix}.reader.read_logit",
        )
        self.max_forget = max_forget
        self.write_logit = nn.Parameter((3,))
        self.retention_logit = nn.Parameter((3,))
        self.set_checkpoint_bindings(
            {
                "read_logit": CheckpointBinding(f"{prefix}.reader.read_logit", absolute=True),
                "write_logit": CheckpointBinding(f"{prefix}.writer.write_logit", absolute=True),
                "retention_logit": CheckpointBinding(f"{prefix}.writer.discount.retention_logit", absolute=True),
            }
        )

    def write(self, streams: Tensor, update: Tensor) -> Tensor:
        residuals = reshape(streams, (1, self.sequence_length, 3, 3072))
        write_logit = add(self.write_logit.value(), 0.0)
        write = reshape(mul(2.0, sigmoid(write_logit)), (1, 1, 3, 1))
        retention = add(
            1.0,
            mul(-self.max_forget, sigmoid(mul(-1.0, self.retention_logit.value()))),
        )
        retention = reshape(retention, (1, 1, 3, 1))
        projected = mul(reshape(update, (1, self.sequence_length, 1, 3072)), write)
        return reshape(add(mul(residuals, retention), projected), (1, self.sequence_length, 9216))


class NemoChonkResidualWriter(nn.Module):
    """Wide-residual write only (keeps read-logit weight out of write-only graphs)."""

    def __init__(self, *, sequence_length: int, prefix: str, max_forget: float = 0.1) -> None:
        self.sequence_length = sequence_length
        self.max_forget = max_forget
        self.write_logit = nn.Parameter((3,))
        self.retention_logit = nn.Parameter((3,))
        self.set_checkpoint_bindings(
            {
                "write_logit": CheckpointBinding(f"{prefix}.writer.write_logit", absolute=True),
                "retention_logit": CheckpointBinding(f"{prefix}.writer.discount.retention_logit", absolute=True),
            }
        )

    def write(self, streams: Tensor, update: Tensor) -> Tensor:
        residuals = reshape(streams, (1, self.sequence_length, 3, 3072))
        write = reshape(mul(2.0, sigmoid(add(self.write_logit.value(), 0.0))), (1, 1, 3, 1))
        retention = reshape(
            add(1.0, mul(-self.max_forget, sigmoid(mul(-1.0, self.retention_logit.value())))),
            (1, 1, 3, 1),
        )
        projected = mul(reshape(update, (1, self.sequence_length, 1, 3072)), write)
        return reshape(add(mul(residuals, retention), projected), (1, self.sequence_length, 9216))


class NemoChonkDenseFFN(nn.Module):
    """Non-gated clamped squared-ReLU dense FFN."""

    def __init__(self, *, prefix: str, bits: int = 4, clamp_scale: float = 16.0) -> None:
        self.clamp_scale = clamp_scale
        self.w1 = nn.SSFPLinear(3072, 12288, bits=8, bias=False)
        self.w2 = nn.SSFPLinear(12288, 3072, bits=8, bias=False)
        self.set_checkpoint_bindings(
            {
                "w1.weight": CheckpointBinding(f"{prefix}.w1.weight", absolute=True),
                "w2.weight": CheckpointBinding(f"{prefix}.w2.weight", absolute=True),
            }
        )

    def forward(self, hidden: Tensor) -> Tensor:
        return self.w2(_clamped_relu2(self.w1(hidden), self.clamp_scale))


class NemoChonkHead(nn.Module):
    """Final wide-residual readout, RMSNorm, and untied LM head."""

    def __init__(self, *, bits: int = 4, sequence_length: int = 1) -> None:
        self.readout = NemoChonkResidualReader(
            sequence_length=sequence_length,
            read_logit_key="wide_residual_readout.read_logit",
        )
        self.norm = nn.RMSNorm(3072, eps=1e-5)
        self.lm_head = nn.SSFPLinear(3072, 262144, bits=8, bias=False)
        self.set_checkpoint_bindings(
            {
                "norm.weight": CheckpointBinding("norm.weight", absolute=True),
                "lm_head.weight": CheckpointBinding("output.weight", absolute=True),
            }
        )

    def forward(self, streams: Tensor) -> Tensor:
        return self.lm_head(self.norm(self.readout.read(streams)))


TAIL_INPUT_LEN = 9216 + 768 + 3072 + 448 + 10 + 768
TAIL_OUTPUT_LEN = 9216 + 768 + 3072 + 512 + 10


class NemoChonkTailInputDecoder(nn.Module):
    """Unpack the single per-token activation buffer for tail graphs."""

    def __init__(self, *, resident: int = 448) -> None:
        self.resident = resident

    def forward(
        self, packed: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        streams = reshape(Slice(0, 0, 9216)(packed), (1, 1, 9216))
        latent = reshape(Slice(0, 9216, 9984)(packed), (1, 1, 768))
        shared = reshape(Slice(0, 9984, 13056)(packed), (1, 1, 3072))
        probabilities = reshape(Slice(0, 13056, 13056 + self.resident)(packed), (1, 1, self.resident))
        selected = cast(reshape(Slice(0, 13504, 13514)(packed), (1, 1, 10)), "int32")
        overflow = reshape(Slice(0, 13514, 14282)(packed), (1, 1, 768))
        return streams, latent, shared, probabilities, selected, overflow


class NemoChonkTailOutputPacker(nn.Module):
    """Pack routed-tail outputs into one FP16 transfer buffer."""

    def forward(
        self,
        streams: Tensor,
        latent: Tensor,
        shared: Tensor,
        scores: Tensor,
        indices: Tensor,
    ) -> Tensor:
        return concat(
            (
                reshape(streams, (9216,)),
                reshape(latent, (768,)),
                reshape(shared, (3072,)),
                reshape(scores, (512,)),
                cast(reshape(indices, (10,)), "float16"),
            ),
            0,
        )


class NemoChonkArgmax(nn.Module):
    """Greedy top-1 token index from the LM head logits."""

    def __init__(self) -> None:
        self.topk = TopK(1, dim=-1, largest=True, sorted=True, algorithm="xh2_vp")

    def forward(self, logits: Tensor) -> Tensor:
        _, indices = self.topk(logits)
        return indices


class NemoChonkDenseBlockProbe(nn.Module):
    """Block 0 composition: GDP + dense FFN over three wide-residual streams."""

    def __init__(self, *, bits: int = 4, sequence_length: int = 1) -> None:
        self.sequence_length = sequence_length
        self.input_norm = nn.RMSNorm(3072, eps=1e-5)
        self.attention_connection = NemoChonkResidualConnection(
            sequence_length=sequence_length, prefix="layers.0.attention_connection"
        )
        self.mixer = NemoChonkGDPAttention(0, bits=bits)
        self.ffn_norm = nn.RMSNorm(3072, eps=1e-5)
        self.ffn_connection = NemoChonkResidualConnection(
            sequence_length=sequence_length, prefix="layers.1.ffn_connection"
        )
        self.dense_ffn = NemoChonkDenseFFN(prefix="layers.1.ffn.ffn", bits=bits)
        self.set_checkpoint_bindings(
            {
                "input_norm.weight": CheckpointBinding("layers.0.attention_norm.weight", absolute=True),
                "ffn_norm.weight": CheckpointBinding("layers.1.ffn_norm.weight", absolute=True),
            }
        )

    def forward(
        self,
        streams: Tensor,
        current: Tensor,
        ports: GDPCachePorts[Tensor],
    ) -> tuple[Tensor, Tensor, Tensor]:
        mixer_in = self.input_norm(self.attention_connection.read(streams))
        mixer_out, conv, state = self.mixer(mixer_in, current, ports)
        after_attn = self.attention_connection.write(streams, mixer_out)
        ffn_in = self.ffn_norm(self.ffn_connection.read(after_attn))
        ffn_out = self.dense_ffn(ffn_in)
        return self.ffn_connection.write(after_attn, ffn_out), conv, state


class NemoChonkDSAMoEBlockProbe(nn.Module):
    """Block 3 composition: DSA + latent MoE over three wide-residual streams."""

    def __init__(
        self,
        *,
        bits: int = 4,
        sequence_length: int = 1,
        context_length: int = 1024,
        top_k: int = 512,
    ) -> None:
        self.sequence_length = sequence_length
        self.input_norm = nn.RMSNorm(3072, eps=1e-5)
        self.attention_connection = NemoChonkResidualConnection(
            sequence_length=sequence_length, prefix="layers.5.attention_connection"
        )
        self.mixer = NemoChonkDSAAttention(5, bits=bits, context_length=context_length, top_k=top_k)
        self.ffn_norm = nn.RMSNorm(3072, eps=1e-5)
        self.ffn_connection = NemoChonkResidualConnection(
            sequence_length=sequence_length, prefix="layers.5.ffn_connection"
        )
        self.shortcut_reader = NemoChonkResidualReader(
            sequence_length=sequence_length, read_logit_key="layers.5.shortcut_moe_reader.read_logit"
        )
        self.moe = NemoChonkMoEProbe(5, bits=bits, prefix="layers.5")
        self.set_checkpoint_bindings(
            {
                "input_norm.weight": CheckpointBinding("layers.5.attention_norm.weight", absolute=True),
                "ffn_norm.weight": CheckpointBinding("layers.5.ffn_norm.weight", absolute=True),
            }
        )

    def forward(
        self,
        streams: Tensor,
        key_cache: Tensor,
        value_cache: Tensor,
        indexer_key_cache: Tensor,
        score_mask: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        mixer_in = self.input_norm(self.attention_connection.read(streams))
        attention = self.mixer(mixer_in, key_cache, value_cache, indexer_key_cache, score_mask)
        after_attn = self.attention_connection.write(streams, attention[0])
        ffn_in = self.ffn_norm(self.ffn_connection.read(after_attn))
        shortcut_in = self.shortcut_reader.read(streams)
        routed, shared, router_scores, router_indices = self.moe(shortcut_in, ffn_in)
        after_ffn = self.ffn_connection.write(after_attn, add(routed, shared))
        return (
            after_ffn,
            attention[1],
            attention[2],
            attention[3],
            attention[4],
            router_scores,
            router_indices,
        )


class NemoChonkMTPFront(nn.Module):
    """MTP input projection after the embedding and target-hidden norms."""

    def __init__(self, *, bits: int = 4) -> None:
        self.norm_e = nn.RMSNorm(3072, eps=1e-5)
        self.norm_h = nn.RMSNorm(3072, eps=1e-5)
        self.proj = nn.SSFPLinear(6144, 3072, bits=8, bias=False)
        self.set_checkpoint_bindings(
            {
                "norm_e.weight": CheckpointBinding("mtp_norm_e.weight", absolute=True),
                "norm_h.weight": CheckpointBinding("mtp_norm_h.weight", absolute=True),
                "proj.weight": CheckpointBinding("mtp_linear.weight", absolute=True),
            }
        )

    def forward(self, inputs_embeds: Tensor, target_hidden: Tensor) -> Tensor:
        combined = concat((self.norm_e(inputs_embeds), self.norm_h(target_hidden)), 2)
        return self.proj(combined)


class NemoChonkMTPProbe(nn.Module):
    """Single-layer MTP draft path over target hidden states and embeddings."""

    def __init__(self, *, bits: int = 4, context_length: int = 1024, top_k: int = 512) -> None:
        self.front = NemoChonkMTPFront(bits=bits)
        self.attention_norm = nn.RMSNorm(3072, eps=1e-5)
        self.attention = NemoChonkDSAAttention(
            0,
            bits=bits,
            context_length=context_length,
            top_k=top_k,
            prefix="mtp_layers.0.attention",
        )
        self.ffn_norm = nn.RMSNorm(3072, eps=1e-5)
        self.moe = NemoChonkMoEProbe(0, bits=bits, prefix="mtp_layers.0")
        self.final_norm = nn.RMSNorm(3072, eps=1e-5)
        self.set_checkpoint_bindings(
            {
                "attention_norm.weight": CheckpointBinding("mtp_layers.0.attention_norm.weight", absolute=True),
                "ffn_norm.weight": CheckpointBinding("mtp_layers.0.ffn_norm.weight", absolute=True),
                "final_norm.weight": CheckpointBinding("mtp_norm.weight", absolute=True),
            }
        )

    def forward(
        self,
        inputs_embeds: Tensor,
        target_hidden: Tensor,
        key_cache: Tensor,
        value_cache: Tensor,
        indexer_key_cache: Tensor,
        score_mask: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        projected = self.front(inputs_embeds, target_hidden)
        attention = self.attention(
            self.attention_norm(projected),
            key_cache,
            value_cache,
            indexer_key_cache,
            score_mask,
        )
        attended = attention[0]
        residual = add(projected, attended)
        ffn_normed = self.ffn_norm(residual)
        routed, shared, router_scores, router_indices = self.moe(projected, ffn_normed)
        draft = add(residual, add(routed, shared))
        return (
            self.final_norm(draft),
            attention[1],
            attention[2],
            attention[3],
            attention[4],
            router_scores,
            router_indices,
        )


def _interleaved_to_half_rotate_proj(heads: int, head_dim: int, in_dim: int) -> tuple[TensorTransform, ...]:
    return (
        TensorTransform("reshape", (heads, head_dim // 2, 2, in_dim)),
        TensorTransform.transpose(0, 2, 1, 3),
        TensorTransform("reshape", (heads * head_dim, in_dim)),
    )


class NemoChonkVisionPatchEmbed(nn.Module):
    """Pack-patched image projection and pre-norm (patches are runtime-padded to 640)."""

    def __init__(self, *, bits: int = 8) -> None:
        self.proj = nn.SSFPLinear(640, 2048, bits=8, bias=False)
        self.ln_pre = nn.RMSNorm(2048, eps=1e-5)
        self.set_checkpoint_bindings(
            {
                "proj.weight": CheckpointBinding(
                    "vision_encoder.patch_conv.weight",
                    transforms=(
                        TensorTransform("reshape", (2048, 588)),
                        TensorTransform.pad(axis=1, before=0, after=52),
                    ),
                    absolute=True,
                ),
                "ln_pre.weight": CheckpointBinding("vision_encoder.ln_pre.weight", absolute=True),
            }
        )

    def forward(self, patches: Tensor) -> Tensor:
        return self.ln_pre(self.proj(patches))


class NemoChonkVisionAttention(nn.Module):
    """Bidirectional 16-head vision self-attention with interleaved 2D RoPE."""

    def __init__(self, layer_idx: int, *, bits: int = 8, patches: int = 512) -> None:
        self.heads = 16
        self.head_dim = 128
        self.width = self.heads * self.head_dim
        self.patches = patches
        prefix = f"vision_encoder.transformer.layers.{layer_idx}"
        self.wq = nn.SSFPLinear(2048, self.width, bits=8, bias=False)
        self.wk = nn.SSFPLinear(2048, self.width, bits=8, bias=False)
        self.wv = nn.SSFPLinear(2048, self.width, bits=8, bias=False)
        self.wo = nn.SSFPLinear(self.width, 2048, bits=8, bias=False)
        self.rope = RoPE()
        self.attention = FlashAttention(num_heads=self.heads, num_kv_heads=self.heads, is_causal=False)
        interleaved_proj = _interleaved_to_half_rotate_proj(self.heads, self.head_dim, 2048)
        self.set_checkpoint_bindings(
            {
                "wq.weight": CheckpointBinding(
                    f"{prefix}.attention.wq.weight", transforms=interleaved_proj, absolute=True
                ),
                "wk.weight": CheckpointBinding(
                    f"{prefix}.attention.wk.weight", transforms=interleaved_proj, absolute=True
                ),
                "wv.weight": CheckpointBinding(f"{prefix}.attention.wv.weight", absolute=True),
                "wo.weight": CheckpointBinding(f"{prefix}.attention.wo.weight", absolute=True),
            }
        )

    def forward(self, hidden: Tensor, rope_cos: Tensor, rope_sin: Tensor) -> Tensor:
        query = reshape(self.wq(hidden), (1, self.patches, self.heads, self.head_dim))
        key = reshape(self.wk(hidden), (1, self.patches, self.heads, self.head_dim))
        value = reshape(self.wv(hidden), (1, self.patches, self.heads, self.head_dim))
        query = self.rope(query, rope_cos, rope_sin)
        key = self.rope(key, rope_cos, rope_sin)
        query = transpose(query, (0, 2, 1, 3))
        key = transpose(key, (0, 2, 1, 3))
        value = transpose(value, (0, 2, 1, 3))
        attended = self.attention(query, key, value)
        attended = transpose(attended, (0, 2, 1, 3))
        return self.wo(reshape(attended, (1, self.patches, self.width)))


class NemoChonkVisionBlock(nn.Module):
    """One Pixtral vision transformer block."""

    def __init__(self, layer_idx: int, *, bits: int = 8, patches: int = 512) -> None:
        self.patches = patches
        prefix = f"vision_encoder.transformer.layers.{layer_idx}"
        self.attention_norm = nn.RMSNorm(2048, eps=1e-5)
        self.attention = NemoChonkVisionAttention(layer_idx, bits=bits, patches=patches)
        self.ffn_norm = nn.RMSNorm(2048, eps=1e-5)
        self.w1 = nn.SSFPLinear(2048, 6144, bits=8, bias=False)
        self.w3 = nn.SSFPLinear(2048, 6144, bits=8, bias=False)
        self.w2 = nn.SSFPLinear(6144, 2048, bits=8, bias=False)
        self.set_checkpoint_bindings(
            {
                "attention_norm.weight": CheckpointBinding(f"{prefix}.attention_norm.weight", absolute=True),
                "ffn_norm.weight": CheckpointBinding(f"{prefix}.ffn_norm.weight", absolute=True),
                "w1.weight": CheckpointBinding(f"{prefix}.feed_forward.w1.weight", absolute=True),
                "w3.weight": CheckpointBinding(f"{prefix}.feed_forward.w3.weight", absolute=True),
                "w2.weight": CheckpointBinding(f"{prefix}.feed_forward.w2.weight", absolute=True),
            }
        )

    def forward(self, hidden: Tensor, rope_cos: Tensor, rope_sin: Tensor) -> Tensor:
        attended = add(
            hidden,
            self.attention(self.attention_norm(hidden), rope_cos, rope_sin),
        )
        normed = self.ffn_norm(attended)
        gated = mul(silu(self.w1(normed)), self.w3(normed))
        return add(attended, self.w2(gated))


class NemoChonkVisionPost(nn.Module):
    """Pre-projector RMSNorm, 2x2 patch merger, and tanh-GELU text adapter."""

    def __init__(self, *, patches: int = 512, bits: int = 8) -> None:
        self.patches = patches
        self.merged_tokens = patches // 4
        self.pre_norm = nn.RMSNorm(2048, eps=1e-5)
        self.merging_layer = nn.SSFPLinear(8192, 2048, bits=8, bias=False)
        self.w_in = nn.SSFPLinear(2048, 3072, bits=8, bias=False)
        self.w_out = nn.SSFPLinear(3072, 3072, bits=8, bias=False)
        self.merge_gather = Gather(dim=1)
        self.set_checkpoint_bindings(
            {
                "pre_norm.weight": CheckpointBinding("pre_mm_projector_norm.weight", absolute=True),
                "merging_layer.weight": CheckpointBinding("patch_merger.merging_layer.weight", absolute=True),
                "w_in.weight": CheckpointBinding("vision_language_adapter.w_in.weight", absolute=True),
                "w_out.weight": CheckpointBinding("vision_language_adapter.w_out.weight", absolute=True),
            }
        )

    def forward(self, vision_features: Tensor, merge_indices: Tensor) -> tuple[Tensor, Tensor]:
        normed = self.pre_norm(vision_features)
        gathered = self.merge_gather(normed, merge_indices)
        merged = reshape(
            transpose(reshape(gathered, (1, self.merged_tokens, 4, 2048)), (0, 1, 3, 2)),
            (1, self.merged_tokens, 8192),
        )
        merged = self.merging_layer(merged)
        adapted = self.w_out(gelu(self.w_in(merged), approximate=True))
        return normed, adapted


class NemoChonkDepthwiseConvTail(nn.Module):
    """Apply the checkpoint's four-tap depthwise convolution over cached inputs."""

    def __init__(self, layer_idx: int, channels: int, sequence_length: int) -> None:
        self.channels = channels
        self.sequence_length = sequence_length
        self.weight = nn.Parameter((channels, 1, 4))
        self.weight_slices = tuple(Slice(2, index, index + 1) for index in range(4))
        prefix = f"layers.{layer_idx}.attention"
        self.set_checkpoint_bindings(
            {
                "weight": CheckpointBinding(
                    (
                        f"{prefix}.q_conv1d.weight",
                        f"{prefix}.k_conv1d.weight",
                        f"{prefix}.v_conv1d.weight",
                    ),
                    transforms=(
                        TensorTransform("concat", (0,)),
                        TensorTransform("reshape", (channels, 1, 4)),
                    ),
                    absolute=True,
                )
            }
        )

    def forward(self, hidden: Tensor) -> Tensor:
        weight = self.weight.value()
        output = mul(
            Slice(2, 1, 1 + self.sequence_length)(hidden),
            reshape(self.weight_slices[0](weight), (1, self.channels, 1)),
        )
        for index in range(1, 4):
            output = add(
                output,
                mul(
                    Slice(2, 1 + index, 1 + index + self.sequence_length)(hidden),
                    reshape(self.weight_slices[index](weight), (1, self.channels, 1)),
                ),
            )
        return output


class NemoChonkGroupedRMSNorm(nn.Module):
    """Apply one grouped RMS norm per value head with the packed checkpoint weight."""

    def __init__(self, prefix: str, head_dim: int, heads: int, *, eps: float) -> None:
        self.norms = nn.ModuleList([nn.RMSNorm(head_dim, eps=eps) for _ in range(heads)])
        self.head_slices = tuple(Slice(2, index, index + 1) for index in range(heads))
        self.set_checkpoint_bindings(
            {
                f"norms.{index}.weight": CheckpointBinding(
                    f"{prefix}.weight",
                    transforms=(TensorTransform("narrow", (0, index * head_dim, head_dim)),),
                    absolute=True,
                )
                for index in range(heads)
            }
        )

    def forward(self, hidden: Tensor) -> Tensor:
        return concat(
            tuple(norm(self.head_slices[index](hidden)) for index, norm in enumerate(self.norms)),
            2,
        )


class NemoChonkGDPAttention(nn.Module):
    """One-token Gated DeltaProduct update with three Householder steps."""

    def __init__(self, layer_idx: int, *, bits: int = 4, prefix: str | None = None) -> None:
        self.heads = 24
        self.key_dim = 128
        self.value_dim = 64
        self.num_householder = 3
        self.query_scale = self.key_dim ** -0.5
        self.q_width = self.heads * self.key_dim
        self.k_width = self.heads * self.num_householder * self.key_dim
        self.v_width = self.heads * self.num_householder * self.value_dim
        self.conv_width = self.q_width + self.k_width + self.v_width
        self.output_width = self.heads * self.value_dim
        prefix = prefix or f"layers.{layer_idx}.attention"

        self.wq = nn.SSFPLinear(3072, self.q_width, bits=8, bias=False)
        self.wk = nn.SSFPLinear(3072, self.k_width, bits=8, bias=False)
        self.wv = nn.SSFPLinear(3072, self.v_width, bits=8, bias=False)
        self.wo_gate = nn.SSFPLinear(3072, self.output_width, bits=8, bias=False)
        self.wo = nn.SSFPLinear(self.output_width, 3072, bits=8, bias=False)
        self.w_decay = nn.Linear(3072, self.heads, bias=False, precision=HMFP(16, 16))
        self.w_beta = nn.Linear(3072, self.heads * self.num_householder, bias=False, precision=HMFP(16, 16))
        self.conv1d = NemoChonkDepthwiseConvTail(layer_idx, self.conv_width, sequence_length=1)
        self.neg_exp_A = nn.Parameter((self.heads,))
        self.dt_bias = nn.Parameter((self.heads,))
        self.o_norm = NemoChonkGroupedRMSNorm(f"{prefix}.o_norm", self.value_dim, self.heads, eps=1e-5)
        self.norm_l2 = Normalization(p=2, dim=-1, eps=5e-5)
        self.conv_cache_slice = DynamicSlice(valid_length=4, axes=2)
        self.recurrent_scan = GDRRecurrentScan()
        self.q_slice = Slice(2, 0, self.q_width)
        self.k_slice = Slice(2, self.q_width, self.q_width + self.k_width)
        self.v_slice = Slice(2, self.q_width + self.k_width, self.conv_width)
        self.update_slices = tuple(Slice(3, index, index + 1) for index in range(self.num_householder))
        self.beta_slices = tuple(Slice(3, index, index + 1) for index in range(self.num_householder))
        self.set_checkpoint_bindings(
            {
                "wq.weight": CheckpointBinding(f"{prefix}.wq.weight", absolute=True),
                "wk.weight": CheckpointBinding(f"{prefix}.wk.weight", absolute=True),
                "wv.weight": CheckpointBinding(f"{prefix}.wv.weight", absolute=True),
                "wo_gate.weight": CheckpointBinding(f"{prefix}.wo_gate.weight", absolute=True),
                "wo.weight": CheckpointBinding(f"{prefix}.wo.weight", absolute=True),
                "w_decay.weight": CheckpointBinding(f"{prefix}.w_decay.weight", absolute=True),
                "w_beta.weight": CheckpointBinding(f"{prefix}.w_beta.weight", absolute=True),
                "neg_exp_A": CheckpointBinding(
                    f"{prefix}.decay.A_log",
                    transforms=(TensorTransform.exp(),),
                    absolute=True,
                ),
                "dt_bias": CheckpointBinding(f"{prefix}.decay.dt_bias", absolute=True),
            }
        )

    def forward(
        self,
        hidden: Tensor,
        current: Tensor,
        ports: GDPCachePorts[Tensor],
    ) -> tuple[Tensor, Tensor, Tensor]:
        qkv = concat((self.wq(hidden), self.wk(hidden), self.wv(hidden)), 2)
        gate = reshape(self.wo_gate(hidden), (1, 1, self.heads, self.value_dim))
        decay = self.w_decay(hidden)
        beta = reshape(self.w_beta(hidden), (1, 1, self.heads, self.num_householder))

        mixed = transpose(qkv, (0, 2, 1))
        cache_input = concat((ports.conv, mixed), 2)
        convolved = silu(self.conv1d(cache_input))
        conv_out = self.conv_cache_slice(cache_input, current)
        mixed = transpose(convolved, (0, 2, 1))

        query = reshape(self.q_slice(mixed), (1, 1, self.heads, self.key_dim))
        key = reshape(self.k_slice(mixed), (1, 1, self.heads, self.num_householder, self.key_dim))
        value = reshape(self.v_slice(mixed), (1, 1, self.heads, self.num_householder, self.value_dim))
        query = mul(transpose(self.norm_l2(query), (0, 2, 1, 3)), self.query_scale)
        key = self.norm_l2(key)

        log_decay = mul(
            -1.0,
            mul(self.neg_exp_A.value(), softplus(add(decay, self.dt_bias.value()))),
        )
        log_decay = reshape(log_decay, (1, self.heads, 1))
        state = ports.state
        for index in range(self.num_householder):
            update_key = reshape(self.update_slices[index](key), (1, self.heads, 1, self.key_dim))
            update_value = reshape(self.update_slices[index](value), (1, self.heads, 1, self.value_dim))
            update_beta = reshape(self.beta_slices[index](beta), (1, self.heads, 1))
            update_beta = sigmoid(update_beta)
            step_decay = log_decay if index == 0 else mul(log_decay, 0.0)
            state = self.recurrent_scan(query, update_key, update_value, step_decay, update_beta, state)

        core = reduce_sum(mul(state, reshape(query, (1, self.heads, self.key_dim, 1))), dim=2, keepdim=True)
        core = mul(transpose(core, (0, 2, 1, 3)), silu(gate))
        core = self.o_norm(core)
        output = self.wo(reshape(core, (1, 1, self.output_width)))
        return output, conv_out, state


class NemoChonkIndexer(nn.Module):
    """DSA lightning indexer: 4 heads, 128 dimensions, ReLU-weighted scores."""

    def __init__(
        self,
        layer_idx: int,
        *,
        bits: int = 8,
        context_length: int = 256,
        top_k: int = 64,
        prefix: str | None = None,
    ) -> None:
        self.heads = 4
        self.head_dim = 128
        self.context_length = context_length
        self.top_k = top_k
        self.weights_scale = 1.0 / (self.head_dim * self.heads) ** 0.5
        prefix = prefix or f"layers.{layer_idx}.attention.indexer"
        self.q_input_norm = nn.LayerNorm(3072, eps=1e-6)
        self.wq_b = nn.SSFPLinear(3072, self.heads * self.head_dim, bits=8, bias=False)
        self.wk = nn.Linear(3072, self.head_dim, precision=HMFP(16, 16), bias=False)
        self.weights_proj = nn.Linear(3072, self.heads, precision=HMFP(16, 16), bias=False)
        self.k_norm = nn.LayerNorm(self.head_dim, eps=1e-6)
        self.set_checkpoint_bindings(
            {
                "q_input_norm.weight": CheckpointBinding(f"{prefix}.q_input_norm.weight", absolute=True),
                "q_input_norm.bias": CheckpointBinding(f"{prefix}.q_input_norm.bias", absolute=True),
                "wq_b.weight": CheckpointBinding(f"{prefix}.wq_b.weight", absolute=True),
                "wk.weight": CheckpointBinding(f"{prefix}.wk.weight", absolute=True),
                "weights_proj.weight": CheckpointBinding(f"{prefix}.weights_proj.weight", absolute=True),
                "k_norm.weight": CheckpointBinding(f"{prefix}.k_norm.weight", absolute=True),
                "k_norm.bias": CheckpointBinding(f"{prefix}.k_norm.bias", absolute=True),
            }
        )

    def forward(
        self,
        hidden: Tensor,
        key_cache: Tensor,
        score_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        query = reshape(
            self.wq_b(self.q_input_norm.forward(hidden)),
            (self.heads, self.head_dim),
        )
        key = self.k_norm.forward(self.wk(hidden))
        weights = reshape(self.weights_proj(hidden), (self.heads, 1))
        keys = transpose(reshape(key_cache, (self.context_length, self.head_dim)), (1, 0))
        scores = matmul(query, keys)
        scores = relu(scores)
        scores = mul(scores, weights)
        scores = reshape(reduce_sum(scores, dim=0), (1, 1, self.context_length))
        scores = mul(scores, self.weights_scale)
        scores = add(scores, score_mask)
        selected = TopK(self.top_k, dim=-1, largest=True, sorted=True, algorithm="stable")(scores)[1]
        return selected, key


class NemoChonkDSAAttention(nn.Module):
    """NoPE sparse MQA: 16 query heads over 1 KV head with DSA indexer selection."""

    def __init__(
        self,
        layer_idx: int,
        *,
        bits: int = 4,
        context_length: int = 256,
        top_k: int = 64,
        prefix: str | None = None,
    ) -> None:
        self.heads = 16
        self.head_dim = 256
        self.width = self.heads * self.head_dim
        self.context_length = context_length
        self.top_k = top_k
        prefix = prefix or f"layers.{layer_idx}.attention"
        self.wq = nn.SSFPLinear(3072, self.width, bits=8, bias=False)
        self.wk = nn.SSFPLinear(3072, self.head_dim, bits=8, bias=False)
        self.wv = nn.SSFPLinear(3072, self.head_dim, bits=8, bias=False)
        self.wo = nn.SSFPLinear(self.width, 3072, bits=8, bias=False)
        self.indexer = NemoChonkIndexer(
            layer_idx, context_length=context_length, top_k=top_k, prefix=f"{prefix}.indexer"
        )
        self.gather = Gather(dim=1)
        self.mask_gather = Gather(dim=0)
        self.attention = FlashAttention(num_heads=self.heads, num_kv_heads=1, is_causal=False)
        self.set_checkpoint_bindings(
            {
                "wq.weight": CheckpointBinding(f"{prefix}.wq.weight", absolute=True),
                "wk.weight": CheckpointBinding(f"{prefix}.wk.weight", absolute=True),
                "wv.weight": CheckpointBinding(f"{prefix}.wv.weight", absolute=True),
                "wo.weight": CheckpointBinding(f"{prefix}.wo.weight", absolute=True),
            }
        )

    def forward(
        self,
        hidden: Tensor,
        key_cache: Tensor,
        value_cache: Tensor,
        indexer_key_cache: Tensor,
        score_mask: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        key = self.wk(hidden)
        value = self.wv(hidden)
        selected, indexer_key = self.indexer(hidden, indexer_key_cache, score_mask)
        flat_indices = reshape(selected, (self.top_k,))
        selected_key = reshape(self.gather(key_cache, flat_indices), (1, 1, self.top_k, self.head_dim))
        selected_value = reshape(self.gather(value_cache, flat_indices), (1, 1, self.top_k, self.head_dim))
        selected_mask = reshape(
            self.mask_gather(reshape(score_mask, (self.context_length,)), flat_indices),
            (1, 1, 1, self.top_k),
        )
        query = reshape(self.wq(hidden), (1, 1, self.heads, self.head_dim))
        query = transpose(query, (0, 2, 1, 3))
        attended = self.attention(query, selected_key, selected_value, mask=selected_mask)
        attended = transpose(attended, (0, 2, 1, 3))
        output = self.wo(reshape(attended, (1, 1, self.width)))
        return output, selected, key, value, indexer_key


class NemoChonkDenseDSAAttention(nn.Module):
    """Dense causal MQA over the full 1024-token context (top-k covers all slots)."""

    def __init__(
        self,
        layer_idx: int,
        *,
        bits: int = 4,
        context_length: int = 1024,
        prefix: str | None = None,
    ) -> None:
        self.heads = 16
        self.head_dim = 256
        self.width = self.heads * self.head_dim
        self.context_length = context_length
        prefix = prefix or f"layers.{layer_idx}.attention"
        self.wq = nn.SSFPLinear(3072, self.width, bits=8, bias=False)
        self.wk = nn.SSFPLinear(3072, self.head_dim, bits=8, bias=False)
        self.wv = nn.SSFPLinear(3072, self.head_dim, bits=8, bias=False)
        self.wo = nn.SSFPLinear(self.width, 3072, bits=8, bias=False)
        self.cache = KVCache(axis=2, need_align=True, write_back=True)
        self.attention = FlashAttention(num_heads=self.heads, num_kv_heads=1, is_causal=True)
        self.set_checkpoint_bindings(
            {
                "wq.weight": CheckpointBinding(f"{prefix}.wq.weight", absolute=True),
                "wk.weight": CheckpointBinding(f"{prefix}.wk.weight", absolute=True),
                "wv.weight": CheckpointBinding(f"{prefix}.wv.weight", absolute=True),
                "wo.weight": CheckpointBinding(f"{prefix}.wo.weight", absolute=True),
            }
        )

    def forward(
        self,
        hidden: Tensor,
        key_cache: Tensor,
        value_cache: Tensor,
        past_len: Tensor,
    ) -> Tensor:
        key = reshape(self.wk(hidden), (1, 1, 1, self.head_dim))
        value = reshape(self.wv(hidden), (1, 1, 1, self.head_dim))
        current = constant(np.array([1], dtype=np.int32))
        keys = self.cache(key, key_cache, valid_length=past_len, current_length=current)
        values = self.cache(value, value_cache, valid_length=past_len, current_length=current)
        query = reshape(self.wq(hidden), (1, 1, self.heads, self.head_dim))
        query = transpose(query, (0, 2, 1, 3))
        attended = self.attention(query, keys, values, past_seq_length=past_len, current_input_length=current)
        attended = transpose(attended, (0, 2, 1, 3))
        return self.wo(reshape(attended, (1, 1, self.width)))


class NemoChonkIndexerKey(nn.Module):
    """Minimal indexer-key projection used by dense DSA paths to populate caches."""

    def __init__(self, *, prefix: str) -> None:
        self.head_dim = 128
        self.wk = nn.Linear(3072, self.head_dim, precision=HMFP(16, 16), bias=False)
        self.k_norm = nn.LayerNorm(self.head_dim, eps=1e-6)
        self.set_checkpoint_bindings(
            {
                "wk.weight": CheckpointBinding(f"{prefix}.wk.weight", absolute=True),
                "k_norm.weight": CheckpointBinding(f"{prefix}.k_norm.weight", absolute=True),
                "k_norm.bias": CheckpointBinding(f"{prefix}.k_norm.bias", absolute=True),
            }
        )

    def forward(self, hidden: Tensor) -> Tensor:
        return self.k_norm(self.wk(hidden))


class NemoChonkDenseDSAAttentionFull(nn.Module):
    """Dense dynamic-length DSA attention over full 256K-shaped FP16 caches.

    Used while the valid context fits within top_k (<=2048). Appends K/V and
    indexer keys in place so the same caches can switch seamlessly to sparse
    selection above 2048.
    """

    def __init__(
        self,
        layer_idx: int,
        *,
        bits: int = 4,
        context_length: int = 262144,
        sequence_length: int = 1,
        return_selected: bool = False,
        prefix: str | None = None,
    ) -> None:
        self.sequence_length = int(sequence_length)
        self.return_selected = bool(return_selected)
        self.heads = 16
        self.head_dim = 256
        self.width = self.heads * self.head_dim
        self.context_length = int(context_length)
        prefix = prefix or f"layers.{layer_idx}.attention"
        self.wq = nn.SSFPLinear(3072, self.width, bits=8, bias=False)
        self.wk = nn.SSFPLinear(3072, self.head_dim, bits=8, bias=False)
        self.wv = nn.SSFPLinear(3072, self.head_dim, bits=8, bias=False)
        self.wo = nn.SSFPLinear(self.width, 3072, bits=8, bias=False)
        self.indexer_key = NemoChonkIndexerKey(prefix=f"{prefix}.indexer")
        self.k_cache = KVCache(axis=2, need_align=True, write_back=True)
        self.v_cache = KVCache(axis=2, need_align=True, write_back=True)
        self.i_cache = KVCache(axis=2, need_align=True, write_back=True)
        self.attention = FlashAttention(num_heads=self.heads, num_kv_heads=1, is_causal=True)
        self.set_checkpoint_bindings(
            {
                "wq.weight": CheckpointBinding(f"{prefix}.wq.weight", absolute=True),
                "wk.weight": CheckpointBinding(f"{prefix}.wk.weight", absolute=True),
                "wv.weight": CheckpointBinding(f"{prefix}.wv.weight", absolute=True),
                "wo.weight": CheckpointBinding(f"{prefix}.wo.weight", absolute=True),
            }
        )

    def forward(
        self,
        hidden: Tensor,
        key_cache: Tensor,
        value_cache: Tensor,
        indexer_key_cache: Tensor,
        past_len: Tensor,
        current_len: Tensor,
    ) -> Tensor:
        s = self.sequence_length
        key = reshape(self.wk(hidden), (1, 1, s, self.head_dim))
        value = reshape(self.wv(hidden), (1, 1, s, self.head_dim))
        keys = self.k_cache(key, key_cache, valid_length=past_len, current_length=current_len)
        values = self.v_cache(value, value_cache, valid_length=past_len, current_length=current_len)
        ikey = reshape(self.indexer_key(hidden), (1, 1, s, self.indexer_key.head_dim))
        ikeys = self.i_cache(ikey, indexer_key_cache, valid_length=past_len, current_length=current_len)
        query = transpose(reshape(self.wq(hidden), (1, s, self.heads, self.head_dim)), (0, 2, 1, 3))
        attended = self.attention(query, keys, values, past_seq_length=past_len, current_input_length=current_len)
        attended = transpose(attended, (0, 2, 1, 3))
        return self.wo(reshape(attended, (1, s, self.width))), Slice(2, 0, 1)(ikeys)


class NemoChonkDenseDSAAttentionVerifyFull(nn.Module):
    """Dense verify DSA with sequential per-row cache append for exactness."""

    def __init__(
        self,
        layer_idx: int,
        *,
        bits: int = 4,
        context_length: int = 262144,
        sequence_length: int = 4,
        prefix: str | None = None,
    ) -> None:
        self.sequence_length = int(sequence_length)
        self.heads = 16
        self.head_dim = 256
        self.width = self.heads * self.head_dim
        self.context_length = int(context_length)
        prefix = prefix or f"layers.{layer_idx}.attention"
        self.wq = nn.SSFPLinear(3072, self.width, bits=8, bias=False)
        self.wk = nn.SSFPLinear(3072, self.head_dim, bits=8, bias=False)
        self.wv = nn.SSFPLinear(3072, self.head_dim, bits=8, bias=False)
        self.wo = nn.SSFPLinear(self.width, 3072, bits=8, bias=False)
        self.indexer_key = NemoChonkIndexerKey(prefix=f"{prefix}.indexer")
        self.k_cache = KVCache(axis=2, need_align=True, write_back=True)
        self.v_cache = KVCache(axis=2, need_align=True, write_back=True)
        self.i_cache = KVCache(axis=2, need_align=True, write_back=True)
        self.attention = FlashAttention(num_heads=self.heads, num_kv_heads=1, is_causal=True)
        self.set_checkpoint_bindings(
            {
                "wq.weight": CheckpointBinding(f"{prefix}.wq.weight", absolute=True),
                "wk.weight": CheckpointBinding(f"{prefix}.wk.weight", absolute=True),
                "wv.weight": CheckpointBinding(f"{prefix}.wv.weight", absolute=True),
                "wo.weight": CheckpointBinding(f"{prefix}.wo.weight", absolute=True),
            }
        )

    def forward(
        self,
        hidden: Tensor,
        key_cache: Tensor,
        value_cache: Tensor,
        indexer_key_cache: Tensor,
        past_len: Tensor,
        current_len: Tensor,
    ) -> tuple[Tensor, Tensor]:
        s = self.sequence_length
        one = constant(np.array([1], dtype=np.int32))
        key_all = reshape(self.wk(hidden), (1, 1, s, self.head_dim))
        value_all = reshape(self.wv(hidden), (1, 1, s, self.head_dim))
        ikey_all = reshape(self.indexer_key(hidden), (1, 1, s, self.indexer_key.head_dim))
        query_all = transpose(reshape(self.wq(hidden), (1, s, self.heads, self.head_dim)), (0, 2, 1, 3))
        rows = []
        for row in range(s):
            limit = add(reshape(past_len, (1,)), constant(np.array([row], dtype=np.int32)))
            # Verify always supplies current_len == sequence length; derive the
            # per-row append count from it so the graph port stays live and
            # matches the compiled block ABI across stages.
            count = sub(current_len, constant(np.array([s - 1 - row], dtype=np.int32)))
            key_prefix = Slice(2, 0, row + 1)(key_all)
            value_prefix = Slice(2, 0, row + 1)(value_all)
            keys = self.k_cache(key_prefix, key_cache, valid_length=past_len, current_length=count)
            values = self.v_cache(value_prefix, value_cache, valid_length=past_len, current_length=count)
            query = Slice(2, row, row + 1)(query_all)
            attended = self.attention(query, keys, values, past_seq_length=limit, current_input_length=one)
            attended = transpose(attended, (0, 2, 1, 3))
            rows.append(reshape(attended, (1, 1, self.width)))
        all_count = constant(np.array([s], dtype=np.int32))
        ikeys = self.i_cache(ikey_all, indexer_key_cache, valid_length=past_len, current_length=all_count)
        output = self.wo(concat(tuple(rows), 1))
        return output, Slice(2, 0, 1)(ikeys)


class NemoChonkDenseDSAAttentionDecodeFull(NemoChonkDenseDSAAttentionFull):
    def forward(
        self,
        hidden: Tensor,
        key_cache: Tensor,
        value_cache: Tensor,
        indexer_key_cache: Tensor,
        past_len: Tensor,
    ) -> Tensor:
        return super().forward(
            hidden,
            key_cache,
            value_cache,
            indexer_key_cache,
            past_len,
            constant(np.array([self.sequence_length], dtype=np.int32)),
        )


class NemoChonkSparseDSAAttention(nn.Module):
    """Sparse DSA MQA over full 262144 context with FP16 K/V + indexer caches.

    Appends the current chunk to persistent device caches in-place (KVCache
    write-back) and selects top_k past/current positions per row using the
    source lightning-indexer formula. Supports s=1 decode and small batched
    verify/prefill query chunks.
    """

    def __init__(
        self,
        layer_idx: int,
        *,
        bits: int = 4,
        context_length: int = 262144,
        top_k: int = 2048,
        sequence_length: int = 1,
        return_selected: bool = False,
        scan_length: int | None = None,
        prefix: str | None = None,
    ) -> None:
        self.sequence_length = int(sequence_length)
        self.return_selected = bool(return_selected)
        self.heads = 16
        self.head_dim = 256
        self.width = self.heads * self.head_dim
        self.context_length = int(context_length)
        self.top_k = int(top_k)
        self.scan_length = int(context_length) if scan_length is None else int(scan_length)
        if not 1 <= self.top_k <= self.scan_length <= self.context_length:
            raise ValueError("DSA scan_length must satisfy top_k <= scan_length <= context_length")
        prefix = prefix or f"layers.{layer_idx}.attention"
        self.wq = nn.SSFPLinear(3072, self.width, bits=8, bias=False)
        self.wk = nn.SSFPLinear(3072, self.head_dim, bits=8, bias=False)
        self.wv = nn.SSFPLinear(3072, self.head_dim, bits=8, bias=False)
        self.wo = nn.SSFPLinear(self.width, 3072, bits=8, bias=False)
        self.indexer = NemoChonkIndexer(
            layer_idx, context_length=self.context_length, top_k=self.top_k, prefix=f"{prefix}.indexer"
        )
        self.k_cache = KVCache(axis=2, need_align=True, write_back=True)
        self.v_cache = KVCache(axis=2, need_align=True, write_back=True)
        self.i_cache = KVCache(axis=2, need_align=True, write_back=True)
        self.gather = Gather(dim=0)
        self.mask_gather = GatherElements(dim=-1)
        self.attention = FlashAttention(num_heads=self.heads, num_kv_heads=1, is_causal=False)
        self.set_checkpoint_bindings(
            {
                "wq.weight": CheckpointBinding(f"{prefix}.wq.weight", absolute=True),
                "wk.weight": CheckpointBinding(f"{prefix}.wk.weight", absolute=True),
                "wv.weight": CheckpointBinding(f"{prefix}.wv.weight", absolute=True),
                "wo.weight": CheckpointBinding(f"{prefix}.wo.weight", absolute=True),
            }
        )

    def forward_pre(
        self,
        hidden: Tensor,
        key_cache: Tensor,
        value_cache: Tensor,
        indexer_key_cache: Tensor,
        past_len: Tensor,
        current_len: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Compute sparse-indexer TopK and query layout for host mask building."""
        s = self.sequence_length
        key = reshape(self.wk(hidden), (1, 1, s, self.head_dim))
        value = reshape(self.wv(hidden), (1, 1, s, self.head_dim))
        self.k_cache(key, key_cache, valid_length=past_len, current_length=current_len)
        self.v_cache(value, value_cache, valid_length=past_len, current_length=current_len)
        indexer_key = self.indexer.k_norm(self.indexer.wk(hidden))
        self.i_cache(
            reshape(indexer_key, (1, 1, s, self.indexer.head_dim)),
            indexer_key_cache,
            valid_length=past_len,
            current_length=current_len,
        )
        scan_indexer_keys = indexer_key_cache
        if self.scan_length < self.context_length:
            scan_indexer_keys = Slice(2, 0, self.scan_length)(indexer_key_cache)
        query_flat = self.indexer.wq_b(self.indexer.q_input_norm(hidden))
        indexer_query = reshape(query_flat, (s * self.indexer.heads, 128))
        cache_keys = transpose(reshape(scan_indexer_keys, (self.scan_length, self.indexer.head_dim)), (1, 0))
        scores = matmul(indexer_query, cache_keys)
        scores = relu(scores)
        scores = reshape(scores, (s, self.indexer.heads, self.scan_length))
        weights = reshape(self.indexer.weights_proj(hidden), (s, self.indexer.heads, 1))
        scores = mul(scores, weights)
        scores = reshape(reduce_sum(scores, dim=1), (1, s, self.scan_length))
        scores = mul(scores, self.indexer.weights_scale)
        positions = reshape(constant(np.arange(self.scan_length, dtype=np.int32)), (1, 1, self.scan_length))
        one = constant(np.array([1.0], dtype=np.float16).reshape(1, 1, 1))
        mscale = constant(np.array([65504.0], dtype=np.float16).reshape(1, 1, 1))
        masks = []
        for row in range(s):
            limit = add(reshape(past_len, (1, 1, 1)), constant(np.array([row], dtype=np.int32).reshape(1, 1, 1)))
            valid = cast(less_equal(positions, limit), "float16")
            masks.append(mul(sub(valid, one), mscale))
        score_mask = concat(tuple(masks), 1) if s > 1 else masks[0]
        scores = add(scores, score_mask)
        selected = TopK(self.top_k, dim=-1, largest=True, sorted=True, algorithm="xh2_vp")(scores)[1]
        query = reshape(self.wq(hidden), (s, self.heads, self.head_dim))
        query = reshape(transpose(query, (1, 0, 2)), (1, self.heads, s, self.head_dim))
        return query, selected

    def forward_post(
        self,
        query: Tensor,
        selection_mask: Tensor,
        key_cache: Tensor,
        value_cache: Tensor,
    ) -> Tensor:
        """Dense masked attention over the scanned cache using the host-built mask."""
        keys = key_cache
        values = value_cache
        if self.scan_length < self.context_length:
            keys = Slice(2, 0, self.scan_length)(key_cache)
            values = Slice(2, 0, self.scan_length)(value_cache)
        attended = self.attention(query, keys, values, mask=selection_mask)
        attended = transpose(attended, (0, 2, 1, 3))
        return self.wo(reshape(attended, (1, self.sequence_length, self.width)))

    def forward(
        self,
        hidden: Tensor,
        key_cache: Tensor,
        value_cache: Tensor,
        indexer_key_cache: Tensor,
        past_len: Tensor,
        current_len: Tensor,
    ) -> Tensor | tuple[Tensor, Tensor]:
        s = self.sequence_length
        key = reshape(self.wk(hidden), (1, 1, s, self.head_dim))
        value = reshape(self.wv(hidden), (1, 1, s, self.head_dim))
        keys = self.k_cache(key, key_cache, valid_length=past_len, current_length=current_len)
        values = self.v_cache(value, value_cache, valid_length=past_len, current_length=current_len)
        indexer_key = self.indexer.k_norm(self.indexer.wk(hidden))
        indexer_keys = self.i_cache(
            reshape(indexer_key, (1, 1, s, self.indexer.head_dim)),
            indexer_key_cache,
            valid_length=past_len,
            current_length=current_len,
        )

        query = reshape(self.indexer.wq_b(self.indexer.q_input_norm(hidden)), (s * self.indexer.heads, 128))
        scan_keys = indexer_keys
        scan_kv_keys = keys
        scan_kv_values = values
        if self.scan_length < self.context_length:
            scan_keys = Slice(2, 0, self.scan_length)(indexer_keys)
            scan_kv_keys = Slice(2, 0, self.scan_length)(keys)
            scan_kv_values = Slice(2, 0, self.scan_length)(values)
        cache_keys = transpose(reshape(scan_keys, (self.scan_length, self.indexer.head_dim)), (1, 0))
        scores = matmul(query, cache_keys)
        scores = relu(scores)
        scores = reshape(scores, (s, self.indexer.heads, self.scan_length))
        weights = reshape(self.indexer.weights_proj(hidden), (s, self.indexer.heads, 1))
        scores = mul(scores, weights)
        scores = reshape(reduce_sum(scores, dim=1), (1, s, self.scan_length))
        scores = mul(scores, self.indexer.weights_scale)

        positions = reshape(constant(np.arange(self.scan_length, dtype=np.int32)), (1, 1, self.scan_length))
        one = constant(np.array([1.0], dtype=np.float16).reshape(1, 1, 1))
        mscale = constant(np.array([65504.0], dtype=np.float16).reshape(1, 1, 1))
        masks = []
        for row in range(s):
            limit = add(reshape(past_len, (1, 1, 1)), constant(np.array([row], dtype=np.int32).reshape(1, 1, 1)))
            valid = cast(less_equal(positions, limit), "float16")
            masks.append(mul(sub(valid, one), mscale))
        score_mask = concat(tuple(masks), 1) if s > 1 else masks[0]
        scores = add(scores, score_mask)
        selected = TopK(self.top_k, dim=-1, largest=True, sorted=True, algorithm="xh2_vp")(scores)[1]

        flat_indices = reshape(selected, (s * self.top_k,))
        selected_key = reshape(
            self.gather(reshape(scan_kv_keys, (self.scan_length, self.head_dim)), flat_indices),
            (s, 1, self.top_k, self.head_dim),
        )
        selected_value = reshape(
            self.gather(reshape(scan_kv_values, (self.scan_length, self.head_dim)), flat_indices),
            (s, 1, self.top_k, self.head_dim),
        )
        selected_mask_flat = self.mask_gather(score_mask, selected)
        selected_mask = reshape(selected_mask_flat, (s, 1, 1, self.top_k))
        # Zero invalid selected K/V rows so G32E8 shared exponents cannot leak
        # masked future/unwritten cache entries into valid rows.
        valid_factor = reshape(
            cast(
                greater(
                    selected_mask_flat,
                    constant(np.array([-1.0], dtype=np.float16).reshape(1, 1, 1)),
                ),
                "float16",
            ),
            (s, 1, self.top_k, 1),
        )
        selected_key = mul(selected_key, valid_factor)
        selected_value = mul(selected_value, valid_factor)
        query = reshape(self.wq(hidden), (s, self.heads, 1, self.head_dim))
        attended = self.attention(query, selected_key, selected_value, mask=selected_mask)
        output = self.wo(reshape(attended, (1, s, self.width)))
        if self.return_selected:
            return output, selected
        return output, constant(np.zeros((1, 1, 1, 128), dtype=np.float16))


class NemoChonkSparseDSAAttentionPre(nn.Module):
    """Sparse DSA pre-attention projections, indexer TopK and cache updates."""

    def __init__(
        self,
        layer_idx: int,
        *,
        bits: int = 4,
        context_length: int = 262144,
        top_k: int = 2048,
        sequence_length: int = 1,
        scan_length: int | None = None,
        prefix: str | None = None,
    ) -> None:
        self.sequence_length = int(sequence_length)
        self.heads = 16
        self.head_dim = 256
        self.width = self.heads * self.head_dim
        self.context_length = int(context_length)
        self.top_k = int(top_k)
        self.scan_length = int(context_length) if scan_length is None else int(scan_length)
        prefix = prefix or f"layers.{layer_idx}.attention"
        self.wq = nn.SSFPLinear(3072, self.width, bits=8, bias=False)
        self.wk = nn.SSFPLinear(3072, self.head_dim, bits=8, bias=False)
        self.wv = nn.SSFPLinear(3072, self.head_dim, bits=8, bias=False)
        self.indexer = NemoChonkIndexer(
            layer_idx, context_length=self.context_length, top_k=self.top_k, prefix=f"{prefix}.indexer"
        )
        self.k_cache = KVCache(axis=2, need_align=True, write_back=True)
        self.v_cache = KVCache(axis=2, need_align=True, write_back=True)
        self.i_cache = KVCache(axis=2, need_align=True, write_back=True)
        self.set_checkpoint_bindings(
            {
                "wq.weight": CheckpointBinding(f"{prefix}.wq.weight", absolute=True),
                "wk.weight": CheckpointBinding(f"{prefix}.wk.weight", absolute=True),
                "wv.weight": CheckpointBinding(f"{prefix}.wv.weight", absolute=True),
            }
        )

    def forward(
        self,
        hidden: Tensor,
        key_cache: Tensor,
        value_cache: Tensor,
        indexer_key_cache: Tensor,
        past_len: Tensor,
        current_len: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        s = self.sequence_length
        key = reshape(self.wk(hidden), (1, 1, s, self.head_dim))
        value = reshape(self.wv(hidden), (1, 1, s, self.head_dim))
        keys = self.k_cache(key, key_cache, valid_length=past_len, current_length=current_len)
        values = self.v_cache(value, value_cache, valid_length=past_len, current_length=current_len)
        indexer_key = self.indexer.k_norm(self.indexer.wk(hidden))
        indexer_keys = self.i_cache(
            reshape(indexer_key, (1, 1, s, self.indexer.head_dim)),
            indexer_key_cache,
            valid_length=past_len,
            current_length=current_len,
        )
        scan_indexer_keys = Slice(2, 0, self.scan_length)(indexer_keys)
        indexer_query = reshape(
            self.indexer.wq_b(self.indexer.q_input_norm(hidden)), (s * self.indexer.heads, 128)
        )
        cache_keys = transpose(reshape(scan_indexer_keys, (self.scan_length, self.indexer.head_dim)), (1, 0))
        scores = matmul(indexer_query, cache_keys)
        scores = relu(scores)
        scores = reshape(scores, (s, self.indexer.heads, self.scan_length))
        weights = reshape(self.indexer.weights_proj(hidden), (s, self.indexer.heads, 1))
        scores = mul(scores, weights)
        scores = reshape(reduce_sum(scores, dim=1), (1, s, self.scan_length))
        scores = mul(scores, self.indexer.weights_scale)
        positions = reshape(constant(np.arange(self.scan_length, dtype=np.int32)), (1, 1, self.scan_length))
        one = constant(np.array([1.0], dtype=np.float16).reshape(1, 1, 1))
        mscale = constant(np.array([65504.0], dtype=np.float16).reshape(1, 1, 1))
        masks = []
        for row in range(s):
            limit = add(reshape(past_len, (1, 1, 1)), constant(np.array([row], dtype=np.int32).reshape(1, 1, 1)))
            valid = cast(less_equal(positions, limit), "float16")
            masks.append(mul(sub(valid, one), mscale))
        score_mask = concat(tuple(masks), 1) if s > 1 else masks[0]
        scores = add(scores, score_mask)
        selected = TopK(self.top_k, dim=-1, largest=True, sorted=True, algorithm="xh2_vp")(scores)[1]
        query = reshape(self.wq(hidden), (s, self.heads, self.head_dim))
        query = reshape(transpose(query, (1, 0, 2)), (1, self.heads, s, self.head_dim))
        # A slice covering the full scan window prevents layout narrowing of
        # the in-place KVCache input below the writable append positions.
        key_anchor = Slice(2, 0, self.scan_length)(keys)
        value_anchor = Slice(2, 0, self.scan_length)(values)
        return query, selected, key_anchor, value_anchor


class NemoChonkSparseDSAAttentionPost(nn.Module):
    """Sparse DSA masked dense attention and output projection."""

    def __init__(
        self,
        layer_idx: int,
        *,
        bits: int = 4,
        context_length: int = 262144,
        sequence_length: int = 1,
        scan_length: int | None = None,
        prefix: str | None = None,
    ) -> None:
        self.sequence_length = int(sequence_length)
        self.heads = 16
        self.head_dim = 256
        self.width = self.heads * self.head_dim
        self.context_length = int(context_length)
        self.scan_length = int(context_length) if scan_length is None else int(scan_length)
        prefix = prefix or f"layers.{layer_idx}.attention"
        self.wo = nn.SSFPLinear(self.width, 3072, bits=8, bias=False)
        self.attention = FlashAttention(num_heads=self.heads, num_kv_heads=1, is_causal=False)
        self.set_checkpoint_bindings(
            {"wo.weight": CheckpointBinding(f"{prefix}.wo.weight", absolute=True)}
        )

    def forward(
        self,
        query: Tensor,
        selection_mask: Tensor,
        key_cache: Tensor,
        value_cache: Tensor,
    ) -> Tensor:
        keys = key_cache
        values = value_cache
        if self.scan_length < self.context_length:
            keys = Slice(2, 0, self.scan_length)(key_cache)
            values = Slice(2, 0, self.scan_length)(value_cache)
        attended = self.attention(query, keys, values, mask=selection_mask)
        attended = transpose(attended, (0, 2, 1, 3))
        return self.wo(reshape(attended, (1, self.sequence_length, self.width)))


class NemoChonkSparseDSAAttentionDecode(NemoChonkSparseDSAAttention):
    def forward(
        self,
        hidden: Tensor,
        key_cache: Tensor,
        value_cache: Tensor,
        indexer_key_cache: Tensor,
        past_len: Tensor,
    ) -> Tensor:
        return super().forward(
            hidden,
            key_cache,
            value_cache,
            indexer_key_cache,
            past_len,
            constant(np.array([self.sequence_length], dtype=np.int32)),
        )


# ---------------------------------------------------------------------------
# Full-model block modules (s1 decode path; bucketed prefill can reuse the same
# declarations with sequence_length > 1 once accepted by runtime).


class NemoChonkMoEPre(nn.Module):
    """Attention + wide-residual FFN read + router + latent down projection + shared expert."""

    def __init__(
        self,
        *,
        attention_kind: str,
        attn_prefix: str,
        ffn_prefix: str,
        sequence_length: int = 1,
        context_length: int = 1024,
        top_k: int = 512,
        bits: int = 4,
        layer_idx: int = 0,
        dsa_sparse: bool = False,
        dsa_scan_length: int | None = None,
        decode_attention: bool = False,
    ) -> None:
        self.sequence_length = sequence_length
        self.attention_kind = attention_kind
        self.decode_attention = bool(decode_attention)
        self.input_norm = nn.RMSNorm(3072, eps=1e-5)
        self.attention_connection = NemoChonkResidualConnection(
            sequence_length=sequence_length, prefix=f"{attn_prefix}.attention_connection"
        )
        if attention_kind == "gdp":
            self.mixer = NemoChonkGDPAttention(layer_idx, bits=bits, prefix=f"{attn_prefix}.attention")
        elif attention_kind == "dsa":
            if self.decode_attention:
                if dsa_sparse:
                    self.mixer = NemoChonkSparseDSAAttentionDecode(
                        layer_idx,
                        bits=bits,
                        context_length=context_length,
                        top_k=top_k,
                        sequence_length=sequence_length,
                        scan_length=dsa_scan_length,
                        prefix=f"{attn_prefix}.attention",
                    )
                else:
                    self.mixer = NemoChonkDenseDSAAttentionDecodeFull(
                        layer_idx,
                        bits=bits,
                        context_length=context_length,
                        sequence_length=sequence_length,
                        prefix=f"{attn_prefix}.attention",
                    )
            elif dsa_sparse:
                self.mixer = NemoChonkSparseDSAAttention(
                    layer_idx,
                    bits=bits,
                    context_length=context_length,
                    top_k=top_k,
                    sequence_length=sequence_length,
                    scan_length=dsa_scan_length,
                    prefix=f"{attn_prefix}.attention",
                )
            else:
                self.mixer = NemoChonkDenseDSAAttentionFull(
                    layer_idx,
                    bits=bits,
                    context_length=context_length,
                    sequence_length=sequence_length,
                    prefix=f"{attn_prefix}.attention",
                )
        else:
            raise ValueError(f"unknown attention kind {attention_kind!r}")
        self.ffn_norm = nn.RMSNorm(3072, eps=1e-5)
        self.ffn_connection = NemoChonkResidualReader(
            sequence_length=sequence_length, read_logit_key=f"{ffn_prefix}.ffn_connection.reader.read_logit"
        )
        self.shortcut_reader = NemoChonkResidualReader(
            sequence_length=sequence_length,
            read_logit_key=f"{ffn_prefix}.shortcut_moe_reader.read_logit",
        )
        self.shortcut_norm = nn.RMSNorm(3072, eps=1e-5)
        self.routed_down = nn.SSFPLinear(3072, 768, bits=8, bias=False)
        self.router = NemoChonkRouter(0, top_k=10, prefix=ffn_prefix)
        self.shared = NemoChonkSharedExpert(0, bits=bits, prefix=f"{ffn_prefix}.shared_experts")
        self.set_checkpoint_bindings(
            {
                "input_norm.weight": CheckpointBinding(f"{attn_prefix}.attention_norm.weight", absolute=True),
                "ffn_norm.weight": CheckpointBinding(f"{ffn_prefix}.ffn_norm.weight", absolute=True),
                "shortcut_norm.weight": CheckpointBinding(f"{ffn_prefix}.shortcut_moe_pre_norm.weight", absolute=True),
                "routed_down.weight": CheckpointBinding(
                    f"{ffn_prefix}.routed_expert_down_proj.weight", absolute=True
                ),
            }
        )

    def forward_gdp(
        self,
        streams: Tensor,
        current: Tensor,
        conv: Tensor,
        state: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        mixer_in = self.input_norm(self.attention_connection.read(streams))
        mixer_out, conv_out, state_out = self.mixer(mixer_in, current, GDPCachePorts(conv=conv, state=state))
        after_attn = self.attention_connection.write(streams, mixer_out)
        ffn_in = self.ffn_norm(self.ffn_connection.read(after_attn))
        shortcut = self.shortcut_norm(self.shortcut_reader.read(streams))
        scores, indices = self.router(shortcut)
        latent = self.routed_down(shortcut)
        shared = self.shared(ffn_in)
        return after_attn, latent, shared, scores, indices, conv_out, state_out

    def forward_dsa(
        self,
        streams: Tensor,
        key_cache: Tensor,
        value_cache: Tensor,
        indexer_key_cache: Tensor,
        past_len: Tensor,
        current_len: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        mixer_in = self.input_norm(self.attention_connection.read(streams))
        if self.decode_attention:
            attention, cache_sample = self.mixer(
                mixer_in, key_cache, value_cache, indexer_key_cache, past_len
            )
        else:
            attention, cache_sample = self.mixer(
                mixer_in, key_cache, value_cache, indexer_key_cache, past_len, current_len
            )
        after_attn = self.attention_connection.write(streams, attention)
        ffn_in = self.ffn_norm(self.ffn_connection.read(after_attn))
        shortcut = self.shortcut_norm(self.shortcut_reader.read(streams))
        scores, indices = self.router(shortcut)
        latent = self.routed_down(shortcut)
        shared = self.shared(ffn_in)
        return after_attn, latent, shared, scores, indices, cache_sample


class NemoChonkMoEPost(nn.Module):
    """Routed latent up projection and wide-residual FFN write."""

    def __init__(
        self,
        *,
        ffn_prefix: str,
        sequence_length: int = 1,
        bits: int = 4,
        latent_scale: float = 1.0,
    ) -> None:
        self.ffn_connection = NemoChonkResidualWriter(
            sequence_length=sequence_length, prefix=f"{ffn_prefix}.ffn_connection"
        )
        self.latent_scale = latent_scale
        self.routed_norm = nn.RMSNorm(768, eps=1e-5)
        self.routed_up = nn.SSFPLinear(768, 3072, bits=8, bias=False)
        self.set_checkpoint_bindings(
            {
                "routed_norm.weight": CheckpointBinding(f"{ffn_prefix}.routed_expert_norm.weight", absolute=True),
                "routed_up.weight": CheckpointBinding(f"{ffn_prefix}.routed_expert_up_proj.weight", absolute=True),
            }
        )

    def forward(self, streams: Tensor, latent: Tensor, shared: Tensor) -> Tensor:
        latent = mul(latent, self.latent_scale)
        return self.ffn_connection.write(streams, add(self.routed_up(self.routed_norm(latent)), shared))


class NemoChonkDenseBlock(nn.Module):
    """GDP attention plus dense clamped-ReLU2 FFN over three wide-residual streams."""

    def __init__(
        self,
        *,
        attn_prefix: str,
        ffn_prefix: str,
        sequence_length: int = 1,
        bits: int = 4,
        layer_idx: int = 0,
    ) -> None:
        self.sequence_length = sequence_length
        self.input_norm = nn.RMSNorm(3072, eps=1e-5)
        self.attention_connection = NemoChonkResidualConnection(
            sequence_length=sequence_length, prefix=f"{attn_prefix}.attention_connection"
        )
        self.mixer = NemoChonkGDPAttention(layer_idx, bits=bits, prefix=f"{attn_prefix}.attention")
        self.ffn_norm = nn.RMSNorm(3072, eps=1e-5)
        self.ffn_connection = NemoChonkResidualConnection(
            sequence_length=sequence_length, prefix=f"{ffn_prefix}.ffn_connection"
        )
        self.dense_ffn = NemoChonkDenseFFN(prefix=f"{ffn_prefix}.ffn.ffn", bits=bits)
        self.set_checkpoint_bindings(
            {
                "input_norm.weight": CheckpointBinding(f"{attn_prefix}.attention_norm.weight", absolute=True),
                "ffn_norm.weight": CheckpointBinding(f"{ffn_prefix}.ffn_norm.weight", absolute=True),
            }
        )

    def forward(
        self,
        streams: Tensor,
        current: Tensor,
        conv: Tensor,
        state: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        mixer_in = self.input_norm(self.attention_connection.read(streams))
        mixer_out, conv_out, state_out = self.mixer(mixer_in, current, GDPCachePorts(conv=conv, state=state))
        after_attn = self.attention_connection.write(streams, mixer_out)
        ffn_out = self.dense_ffn(self.ffn_norm(self.ffn_connection.read(after_attn)))
        return self.ffn_connection.write(after_attn, ffn_out), conv_out, state_out


class NemoChonkAttentionOnlyBlock(nn.Module):
    """GDP attention without an FFN sublayer."""

    def __init__(
        self,
        *,
        attn_prefix: str,
        sequence_length: int = 1,
        bits: int = 4,
        layer_idx: int = 0,
    ) -> None:
        self.input_norm = nn.RMSNorm(3072, eps=1e-5)
        self.attention_connection = NemoChonkResidualConnection(
            sequence_length=sequence_length, prefix=f"{attn_prefix}.attention_connection"
        )
        self.mixer = NemoChonkGDPAttention(layer_idx, bits=bits, prefix=f"{attn_prefix}.attention")
        self.set_checkpoint_bindings(
            {"input_norm.weight": CheckpointBinding(f"{attn_prefix}.attention_norm.weight", absolute=True)}
        )

    def forward(self, streams: Tensor, current: Tensor, conv: Tensor, state: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        mixer_in = self.input_norm(self.attention_connection.read(streams))
        mixer_out, conv_out, state_out = self.mixer(mixer_in, current, GDPCachePorts(conv=conv, state=state))
        return self.attention_connection.write(streams, mixer_out), conv_out, state_out


class NemoChonkResidentMoEGraph(nn.Module):
    """Native resident routed experts over the first `resident` experts of one layer."""

    def __init__(self, *, prefix: str, bits: int = 4, resident: int = 480) -> None:
        self.experts = NemoChonkNativeMoE(
            prefix=prefix,
            expert_ids=tuple(range(resident)),
            bits=bits,
            top_k=10,
        )

    def forward(self, latent_norm: Tensor, probabilities: Tensor) -> Tensor:
        # HMCC's MoE-loop pass crashes when a MoeBlockOp is the direct returned
        # root of a block. A real consuming multiply keeps the loop nested; 2.0
        # is undone exactly in the runtime.
        return mul(self.experts(latent_norm, probabilities), 2.0)


class NemoChonkResidentMoEPost(nn.Module):
    """Resident routed experts plus MoE post residual for a tail overflow block."""

    def __init__(
        self, *, ffn_prefix: str, bits: int = 4, resident: int = 448, sequence_length: int = 1
    ) -> None:
        self.experts = NemoChonkNativeMoE(
            prefix=ffn_prefix,
            expert_ids=tuple(range(resident)),
            bits=bits,
            top_k=10,
        )
        self.post = NemoChonkMoEPost(ffn_prefix=ffn_prefix, bits=bits, sequence_length=sequence_length)

    def forward(
        self,
        streams: Tensor,
        latent: Tensor,
        probabilities: Tensor,
        overflow: Tensor,
        shared: Tensor,
    ) -> Tensor:
        resident = self.experts(latent, probabilities)
        return self.post(streams, add(resident, overflow), shared)


class NemoChonkMTPPre(nn.Module):
    """MTP input projection, DSA attention, shortcut MoE read and shared expert."""

    def __init__(self, *, bits: int = 4, context_length: int = 1024, top_k: int = 1024) -> None:
        prefix = "mtp_layers.0"
        self.front = NemoChonkMTPFront(bits=bits)
        self.attention_norm = nn.RMSNorm(3072, eps=1e-5)
        self.attention = NemoChonkDSAAttention(
            0,
            bits=bits,
            context_length=context_length,
            top_k=top_k,
            prefix=f"{prefix}.attention",
        )
        self.ffn_norm = nn.RMSNorm(3072, eps=1e-5)
        self.shortcut_norm = nn.RMSNorm(3072, eps=1e-5)
        self.routed_down = nn.SSFPLinear(3072, 768, bits=8, bias=False)
        self.router = NemoChonkRouter(0, top_k=10, prefix=prefix)
        self.shared = NemoChonkSharedExpert(0, bits=bits, prefix=f"{prefix}.shared_experts")
        self.set_checkpoint_bindings(
            {
                "attention_norm.weight": CheckpointBinding(f"{prefix}.attention_norm.weight", absolute=True),
                "ffn_norm.weight": CheckpointBinding(f"{prefix}.ffn_norm.weight", absolute=True),
                "shortcut_norm.weight": CheckpointBinding(f"{prefix}.shortcut_moe_pre_norm.weight", absolute=True),
                "routed_down.weight": CheckpointBinding(f"{prefix}.routed_expert_down_proj.weight", absolute=True),
            }
        )

    def forward(
        self,
        inputs_embeds: Tensor,
        target_hidden: Tensor,
        key_cache: Tensor,
        value_cache: Tensor,
        indexer_key_cache: Tensor,
        score_mask: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        projected = self.front(inputs_embeds, target_hidden)
        attention = self.attention(
            self.attention_norm(projected),
            key_cache,
            value_cache,
            indexer_key_cache,
            score_mask,
        )
        residual = add(projected, attention[0])
        ffn_in = self.ffn_norm(residual)
        shortcut = self.shortcut_norm(projected)
        scores, indices = self.router(shortcut)
        latent = self.routed_down(shortcut)
        shared = self.shared(ffn_in)
        return (
            residual,
            latent,
            shared,
            scores,
            indices,
            attention[1],
            attention[2],
            attention[3],
            attention[4],
        )


class NemoChonkMTPPreDense(nn.Module):
    """Single-call MTP draft pre-step using in-place dense causal DSA caches."""

    def __init__(self, *, bits: int = 4, context_length: int = 1024) -> None:
        prefix = "mtp_layers.0"
        self.front = NemoChonkMTPFront(bits=bits)
        self.attention_norm = nn.RMSNorm(3072, eps=1e-5)
        self.attention = NemoChonkDenseDSAAttention(
            0,
            bits=bits,
            context_length=context_length,
            prefix=f"{prefix}.attention",
        )
        self.ffn_norm = nn.RMSNorm(3072, eps=1e-5)
        self.shortcut_norm = nn.RMSNorm(3072, eps=1e-5)
        self.routed_down = nn.SSFPLinear(3072, 768, bits=8, bias=False)
        self.router = NemoChonkRouter(0, top_k=10, prefix=prefix)
        self.shared = NemoChonkSharedExpert(0, bits=bits, prefix=f"{prefix}.shared_experts")
        self.set_checkpoint_bindings(
            {
                "attention_norm.weight": CheckpointBinding(f"{prefix}.attention_norm.weight", absolute=True),
                "ffn_norm.weight": CheckpointBinding(f"{prefix}.ffn_norm.weight", absolute=True),
                "shortcut_norm.weight": CheckpointBinding(f"{prefix}.shortcut_moe_pre_norm.weight", absolute=True),
                "routed_down.weight": CheckpointBinding(f"{prefix}.routed_expert_down_proj.weight", absolute=True),
            }
        )

    def forward(
        self,
        inputs_embeds: Tensor,
        target_hidden: Tensor,
        key_cache: Tensor,
        value_cache: Tensor,
        past_len: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        projected = self.front(inputs_embeds, target_hidden)
        attention = self.attention(
            self.attention_norm(projected),
            key_cache,
            value_cache,
            past_len,
        )
        residual = add(projected, attention)
        ffn_in = self.ffn_norm(residual)
        shortcut = self.shortcut_norm(projected)
        scores, indices = self.router(shortcut)
        latent = self.routed_down(shortcut)
        shared = self.shared(ffn_in)
        return residual, latent, shared, scores, indices


class NemoChonkMTPPost(nn.Module):
    """MTP routed up projection, shared addition, final norm and LM head."""

    def __init__(self, *, bits: int = 4) -> None:
        self.routed_norm = nn.RMSNorm(768, eps=1e-5)
        self.routed_up = nn.SSFPLinear(768, 3072, bits=8, bias=False)
        self.final_norm = nn.RMSNorm(3072, eps=1e-5)
        self.lm_head = nn.SSFPLinear(3072, 262144, bits=8, bias=False)
        self.set_checkpoint_bindings(
            {
                "routed_norm.weight": CheckpointBinding("mtp_layers.0.routed_expert_norm.weight", absolute=True),
                "routed_up.weight": CheckpointBinding("mtp_layers.0.routed_expert_up_proj.weight", absolute=True),
                "final_norm.weight": CheckpointBinding("mtp_norm.weight", absolute=True),
                "lm_head.weight": CheckpointBinding("output.weight", absolute=True),
            }
        )

    def forward(self, residual: Tensor, latent: Tensor, shared: Tensor) -> tuple[Tensor, Tensor]:
        draft = add(residual, add(self.routed_up(self.routed_norm(latent)), shared))
        hidden = self.final_norm(draft)
        return hidden, self.lm_head(hidden)


class NemoChonkMTPPostHidden(nn.Module):
    """MTP routed up projection and final norm, without the LM head."""

    def __init__(self, *, bits: int = 4) -> None:
        self.routed_norm = nn.RMSNorm(768, eps=1e-5)
        self.routed_up = nn.SSFPLinear(768, 3072, bits=8, bias=False)
        self.final_norm = nn.RMSNorm(3072, eps=1e-5)
        self.set_checkpoint_bindings(
            {
                "routed_norm.weight": CheckpointBinding("mtp_layers.0.routed_expert_norm.weight", absolute=True),
                "routed_up.weight": CheckpointBinding("mtp_layers.0.routed_expert_up_proj.weight", absolute=True),
                "final_norm.weight": CheckpointBinding("mtp_norm.weight", absolute=True),
            }
        )

    def forward(self, residual: Tensor, latent: Tensor, shared: Tensor) -> Tensor:
        draft = add(residual, add(self.routed_up(self.routed_norm(latent)), shared))
        return self.final_norm(draft)


class NemoChonkGDPMoEPre(NemoChonkMoEPre):
    def forward(
        self, streams: Tensor, current: Tensor, conv: Tensor, state: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        return self.forward_gdp(streams, current, conv, state)


class NemoChonkDSAMoEPre(NemoChonkMoEPre):
    def forward(
        self,
        streams: Tensor,
        key_cache: Tensor,
        value_cache: Tensor,
        indexer_key_cache: Tensor,
        past_len: Tensor,
        current_len: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        return self.forward_dsa(streams, key_cache, value_cache, indexer_key_cache, past_len, current_len)


class NemoChonkDSAMoEDecodePre(NemoChonkMoEPre):
    def __init__(
        self,
        *,
        context_length: int = 262144,
        top_k: int = 2048,
        dsa_sparse: bool = False,
        dsa_scan_length: int | None = None,
        **kwargs,
    ) -> None:
        kwargs.pop("attention_kind", None)
        super().__init__(
            attention_kind="dsa",
            context_length=context_length,
            top_k=top_k,
            dsa_sparse=dsa_sparse,
            dsa_scan_length=dsa_scan_length,
            decode_attention=True,
            **kwargs,
        )

    def forward(
        self,
        streams: Tensor,
        key_cache: Tensor,
        value_cache: Tensor,
        indexer_key_cache: Tensor,
        past_len: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        return self.forward_dsa(
            streams,
            key_cache,
            value_cache,
            indexer_key_cache,
            past_len,
            constant(np.array([self.sequence_length], dtype=np.int32)),
        )


class NemoChonkReadout(nn.Module):
    """Wide-residual readout and final RMSNorm, without the LM head."""

    def __init__(self, *, sequence_length: int = 1) -> None:
        self.readout = NemoChonkResidualReader(
            sequence_length=sequence_length,
            read_logit_key="wide_residual_readout.read_logit",
        )
        self.norm = nn.RMSNorm(3072, eps=1e-5)
        self.set_checkpoint_bindings({"norm.weight": CheckpointBinding("norm.weight", absolute=True)})

    def forward(self, streams: Tensor) -> Tensor:
        return self.norm(self.readout.read(streams))
