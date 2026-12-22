"""Chunked prefill modules and graphs for NemoChonk."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import tiiny_ir as tir

from tiiny_craft import (
    CheckpointBinding,
    DynamicSlice,
    GDRBlockTriInverse,
    GDRChunkScan,
    Tensor,
    add,
    concat,
    exp,
    less,
    matmul,
    mul,
    nn,
    reshape,
    sigmoid,
    silu,
    softplus,
    sub,
    transpose,
    where,
)
from tiiny_craft.ops.tensor import Slice
from tiiny_export.exporters.common.craft.graph import GraphBuilder

from ..layout import BLOCKS, DFLASH_TAP_BLOCKS, PREFILL_SEQUENCE_LENGTH
from .model import (
    NemoChonkAttentionOnlyBlock,
    NemoChonkDenseBlock,
    NemoChonkDenseDSAAttention,
    NemoChonkDenseDSAAttentionFull,
    NemoChonkDepthwiseConvTail,
    NemoChonkGDPAttention,
    NemoChonkHead,
    NemoChonkMoEPost,
    NemoChonkMoEPre,
    NemoChonkResidualReader,
    NemoChonkResidualWriter,
    NemoChonkRouter,
    NemoChonkRouteWeights,
    NemoChonkSharedExpert,
    NemoChonkSparseDSAAttention,
    NemoChonkSparseDSAAttentionPost,
    NemoChonkSparseDSAAttentionPre,
)


@dataclass(frozen=True)
class _ArrayConstant:
    value: np.ndarray

    def build(self) -> np.ndarray:
        return self.value


def register_prefill_constants(registry, *, eye_rows: int) -> None:
    """Register the GDR chunk-scan lookup constants on a graph registry."""
    tri = np.tril(np.ones((64, 64), dtype=np.float16))
    registry.register_constant(
        "nemochonk.gdn.tri_incl", shape=(64, 64), dtype="float16", builder=_ArrayConstant(tri)
    )
    registry.register_constant(
        "nemochonk.gdn.tri_strict",
        shape=(64, 64),
        dtype="float16",
        builder=_ArrayConstant(np.tril(np.ones((64, 64), dtype=np.float16), -1)),
    )
    registry.register_constant(
        "nemochonk.gdn.cumsum",
        shape=(64, 64),
        dtype="float16",
        builder=_ArrayConstant(tri.T.copy()),
    )
    eye = np.tile(np.eye(8, dtype=np.float16), (eye_rows, 1, 1))
    registry.register_constant(
        f"nemochonk.gdn.eye8_{eye_rows}", shape=eye.shape, dtype="float16", builder=_ArrayConstant(eye)
    )


class NemoChonkGDPAttentionPrefill(NemoChonkGDPAttention):
    """Chunk prefill GDP attention using GDRChunkScan over expanded Householder steps."""

    def __init__(self, layer_idx: int, *, sequence_length: int, bits: int = 4, prefix: str | None = None) -> None:
        super().__init__(layer_idx, bits=bits, prefix=prefix)
        if sequence_length % 64:
            raise ValueError("prefill sequence length must be a multiple of 64")
        self.sequence_length = sequence_length
        self.conv1d = NemoChonkDepthwiseConvTail(layer_idx, self.conv_width, sequence_length=sequence_length)
        self.num_chunks = (3 * sequence_length) // 64
        self.chunk_scan = GDRChunkScan(
            num_chunks=self.num_chunks + 2,
            num_heads=self.heads,
            k_head_dim=self.key_dim,
            v_head_dim=self.value_dim,
            chunk_size=64,
        )
        self.chunk_inverse = GDRBlockTriInverse(chunk_size=64, block_size=8)

    def forward(
        self,
        hidden: Tensor,
        conv: Tensor,
        state: Tensor,
        linear_mask: Tensor,
        valid_len: Tensor,
        probe: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        s = self.sequence_length
        h = self.heads
        dk = self.key_dim
        dv = self.value_dim
        nh = self.num_householder
        qkv = concat((self.wq(hidden), self.wk(hidden), self.wv(hidden)), 2)
        gate = reshape(self.wo_gate(hidden), (1, s, h, dv))
        decay = self.w_decay(hidden)
        beta = reshape(self.w_beta(hidden), (1, s, h, nh))

        mixed = transpose(qkv, (0, 2, 1))
        cache_input = concat((conv, mixed), 2)
        convolved = mul(silu(self.conv1d(cache_input)), reshape(linear_mask, (1, 1, s)))
        conv_out = DynamicSlice(valid_length=4, axes=2)(cache_input, valid_len)
        mixed = transpose(convolved, (0, 2, 1))

        query = reshape(self.q_slice(mixed), (1, s, h, dk))
        key = reshape(self.k_slice(mixed), (1, s, h, nh, dk))
        value = reshape(self.v_slice(mixed), (1, s, h, nh, dv))
        query = mul(self.norm_l2(query), self.query_scale)
        key = self.norm_l2(key)

        log_decay = mul(-1.0, mul(self.neg_exp_A.value(), softplus(add(decay, self.dt_bias.value()))))
        # NemoChonk layer 0 head 5 has A_log=7.84375 (exp(A_log)~2549), so its per-token
        # log-decay reaches ~-13k and a 64-step FP16 cumsum overflows. Values below
        # -20 are already in the exp LUT zero region; affine-compress only that dead
        # zone so intervals that don't cross it keep exact gate sums. The reference
        # (vLLM GDP) accumulates these gates in FP32 and produces the same exp values.
        dead = less(log_decay, -20.0)
        compressed = add(-20.0, mul(sub(log_decay, -20.0), 1.0 / 65536.0))
        log_decay = where(dead, compressed, log_decay)
        log_decay = mul(transpose(log_decay, (0, 2, 1)), reshape(linear_mask, (1, 1, s)))
        mask4 = reshape(linear_mask, (1, s, 1, 1))
        beta = mul(sigmoid(beta), mask4)

        q_h = reshape(transpose(query, (0, 2, 1, 3)), (1, h, s, 1, dk))
        zq = mul(q_h, 0.0)
        q_seq = reshape(concat((zq, zq, q_h), 3), (1, h, 3 * s, dk))
        k_seq = reshape(transpose(key, (0, 2, 1, 3, 4)), (1, h, 3 * s, dk))
        v_seq = reshape(transpose(value, (0, 2, 1, 3, 4)), (1, h, 3 * s, dv))
        b_seq = reshape(transpose(beta, (0, 2, 1, 3)), (1, h, 3 * s))
        g4 = reshape(log_decay, (1, h, s, 1))
        g_seq = reshape(concat((g4, mul(g4, 0.0), mul(g4, 0.0)), 3), (1, h, 3 * s))

        n = self.num_chunks
        q_c = reshape(q_seq, (1, h, n, 64, dk))
        k_c = reshape(k_seq, (1, h, n, 64, dk))
        v_c = reshape(v_seq, (1, h, n, 64, dv))
        b_c = reshape(b_seq, (1, h, n, 64, 1))
        g_c = reshape(g_seq, (1, h, n, 64))

        tri_incl = tir.constant("nemochonk.gdn.tri_incl", tir.TensorSpec((64, 64)))
        tri_strict = tir.constant("nemochonk.gdn.tri_strict", tir.TensorSpec((64, 64)))
        cumsum_const = tir.constant("nemochonk.gdn.cumsum", tir.TensorSpec((64, 64)))

        g_cum = matmul(g_c, cumsum_const)
        gi = reshape(g_cum, (1, h, n, 64, 1))
        gj = reshape(g_cum, (1, h, n, 1, 64))
        decay = mul(exp(mul(sub(gi, gj), tri_incl)), tri_incl)

        k_beta = mul(k_c, b_c)
        v_beta = mul(v_c, b_c)
        attn = mul(matmul(k_beta, transpose(k_c, (0, 1, 2, 4, 3))), decay)
        attn = mul(mul(attn, tri_strict), -1.0)
        eye_rows = h * n * 8
        eye = tir.constant(
            f"nemochonk.gdn.eye8_{eye_rows}", tir.TensorSpec((eye_rows, 8, 8))
        )
        attn_inv = self.chunk_inverse(attn, eye)
        v_new = matmul(attn_inv, v_beta)
        k_cum = matmul(attn_inv, mul(k_beta, reshape(exp(g_cum), (1, h, n, 64, 1))))
        zero_k = mul(probe, 0.0)
        v_first = Slice(2, 0, 1)(v_c)
        zero_v = concat((mul(v_first, 0.0), mul(v_first, 0.0)), 2)
        decay_first = Slice(2, 0, 1)(decay)
        zero_decay = concat((mul(decay_first, 0.0), mul(decay_first, 0.0)), 2)
        g_first = Slice(2, 0, 1)(g_c)
        zero_g = concat((mul(g_first, 0.0), mul(g_first, 0.0)), 2)
        q_total = concat((q_c, probe), 2)
        k_total = concat((k_c, zero_k), 2)
        v_total = concat((v_new, zero_v), 2)
        k_cum_total = concat((k_cum, zero_k), 2)
        decay_total = concat((decay, zero_decay), 2)
        g_total = concat((g_cum, zero_g), 2)
        core_total = self.chunk_scan(
            q_total, k_total, v_total, k_cum_total, decay_total, tri_incl, g_total, state
        )
        core = reshape(Slice(2, 0, n)(core_total), (1, h, s, nh, dv))
        state_out = reshape(Slice(2, n, n + 2)(core_total), (1, h, dk, dv))
        core = reshape(Slice(3, nh - 1, nh)(core), (1, h, s, dv))
        core = transpose(core, (0, 2, 1, 3))
        core = self.o_norm(mul(core, silu(gate)))
        output = self.wo(reshape(core, (1, s, self.output_width)))
        output = mul(output, reshape(linear_mask, (1, s, 1)))
        return output, conv_out, state_out


class NemoChonkDenseDSAAttentionPrefill(NemoChonkDenseDSAAttention):
    """Chunked dynamic-causal DSA attention sharing the decode weights."""

    def __init__(
        self,
        layer_idx: int,
        *,
        sequence_length: int,
        bits: int = 4,
        context_length: int = 1024,
        prefix: str | None = None,
    ) -> None:
        super().__init__(layer_idx, bits=bits, context_length=context_length, prefix=prefix)
        self.sequence_length = sequence_length

    def forward(
        self, hidden: Tensor, key_cache: Tensor, value_cache: Tensor, past_len: Tensor, current_len: Tensor
    ) -> Tensor:
        s = self.sequence_length
        key = reshape(self.wk(hidden), (1, 1, s, self.head_dim))
        value = reshape(self.wv(hidden), (1, 1, s, self.head_dim))
        keys = self.cache(key, key_cache, valid_length=past_len, current_length=current_len)
        values = self.cache(value, value_cache, valid_length=past_len, current_length=current_len)
        query = transpose(reshape(self.wq(hidden), (1, s, self.heads, self.head_dim)), (0, 2, 1, 3))
        attended = self.attention(
            query, keys, values, past_seq_length=past_len, current_input_length=current_len
        )
        attended = transpose(attended, (0, 2, 1, 3))
        return self.wo(reshape(attended, (1, s, self.width)))


class NemoChonkDenseBlockPrefill(NemoChonkDenseBlock):
    def __init__(self, *, attn_prefix: str, ffn_prefix: str, sequence_length: int, bits: int = 4, layer_idx: int = 0):
        super().__init__(
            attn_prefix=attn_prefix,
            ffn_prefix=ffn_prefix,
            sequence_length=sequence_length,
            bits=bits,
            layer_idx=layer_idx,
        )
        self.mixer = NemoChonkGDPAttentionPrefill(
            layer_idx, sequence_length=sequence_length, bits=bits, prefix=f"{attn_prefix}.attention"
        )

    def forward(
        self,
        streams: Tensor,
        conv: Tensor,
        state: Tensor,
        linear_mask: Tensor,
        valid_len: Tensor,
        probe: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        mixer_in = self.input_norm(self.attention_connection.read(streams))
        mixer_out, conv_out, state_out = self.mixer(mixer_in, conv, state, linear_mask, valid_len, probe)
        after_attn = self.attention_connection.write(streams, mixer_out)
        ffn_out = self.dense_ffn(self.ffn_norm(self.ffn_connection.read(after_attn)))
        return self.ffn_connection.write(after_attn, ffn_out), conv_out, state_out


class NemoChonkAttentionOnlyBlockPrefill(NemoChonkAttentionOnlyBlock):
    def __init__(self, *, attn_prefix: str, sequence_length: int, bits: int = 4, layer_idx: int = 0):
        super().__init__(attn_prefix=attn_prefix, sequence_length=sequence_length, bits=bits, layer_idx=layer_idx)
        self.mixer = NemoChonkGDPAttentionPrefill(
            layer_idx, sequence_length=sequence_length, bits=bits, prefix=f"{attn_prefix}.attention"
        )

    def forward(
        self,
        streams: Tensor,
        conv: Tensor,
        state: Tensor,
        linear_mask: Tensor,
        valid_len: Tensor,
        probe: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        mixer_in = self.input_norm(self.attention_connection.read(streams))
        mixer_out, conv_out, state_out = self.mixer(mixer_in, conv, state, linear_mask, valid_len, probe)
        return self.attention_connection.write(streams, mixer_out), conv_out, state_out


class NemoChonkGDPMoEPrePrefill(NemoChonkMoEPre):
    def __init__(self, *, attn_prefix: str, ffn_prefix: str, sequence_length: int, bits: int = 4, layer_idx: int = 0):
        super().__init__(
            attention_kind="gdp",
            attn_prefix=attn_prefix,
            ffn_prefix=ffn_prefix,
            sequence_length=sequence_length,
            bits=bits,
            layer_idx=layer_idx,
        )
        self.mixer = NemoChonkGDPAttentionPrefill(
            layer_idx, sequence_length=sequence_length, bits=bits, prefix=f"{attn_prefix}.attention"
        )

    def forward(
        self,
        streams: Tensor,
        conv: Tensor,
        state: Tensor,
        linear_mask: Tensor,
        valid_len: Tensor,
        probe: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        mixer_in = self.input_norm(self.attention_connection.read(streams))
        mixer_out, conv_out, state_out = self.mixer(mixer_in, conv, state, linear_mask, valid_len, probe)
        after_attn = self.attention_connection.write(streams, mixer_out)
        ffn_in = self.ffn_norm(self.ffn_connection.read(after_attn))
        shortcut = self.shortcut_norm(self.shortcut_reader.read(streams))
        scores, indices = self.router(shortcut)
        latent = self.routed_down(shortcut)
        shared = self.shared(ffn_in)
        return after_attn, latent, shared, scores, indices, conv_out, state_out


class NemoChonkDSAMoEPrePrefill(NemoChonkMoEPre):
    def __init__(
        self,
        *,
        attn_prefix: str,
        ffn_prefix: str,
        sequence_length: int,
        context_length: int = 262144,
        top_k: int = 2048,
        bits: int = 4,
        layer_idx: int = 0,
        dsa_sparse: bool = False,
        scan_length: int | None = None,
    ):
        super().__init__(
            attention_kind="dsa",
            attn_prefix=attn_prefix,
            ffn_prefix=ffn_prefix,
            sequence_length=sequence_length,
            context_length=context_length,
            top_k=top_k,
            bits=bits,
            layer_idx=layer_idx,
            dsa_sparse=dsa_sparse,
            dsa_scan_length=scan_length,
        )
        if dsa_sparse:
            self.mixer = NemoChonkSparseDSAAttention(
                layer_idx,
                bits=bits,
                context_length=context_length,
                top_k=top_k,
                sequence_length=sequence_length,
                scan_length=scan_length,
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

    def forward(
        self,
        streams: Tensor,
        key_cache: Tensor,
        value_cache: Tensor,
        indexer_key_cache: Tensor,
        past_len: Tensor,
        current_len: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        mixer_in = self.input_norm(self.attention_connection.read(streams))
        mixer_out, cache_sample = self.mixer(
            mixer_in, key_cache, value_cache, indexer_key_cache, past_len, current_len
        )
        after_attn = self.attention_connection.write(streams, mixer_out)
        ffn_in = self.ffn_norm(self.ffn_connection.read(after_attn))
        shortcut = self.shortcut_norm(self.shortcut_reader.read(streams))
        scores, indices = self.router(shortcut)
        latent = self.routed_down(shortcut)
        shared = self.shared(ffn_in)
        return after_attn, latent, shared, scores, indices, cache_sample


class NemoChonkDSAMoEPrePrefillTap(NemoChonkDSAMoEPrePrefill):
    """Prefill block that also exposes its pre-attention hidden as a DFlash tap."""

    def forward(
        self,
        streams: Tensor,
        key_cache: Tensor,
        value_cache: Tensor,
        indexer_key_cache: Tensor,
        past_len: Tensor,
        current_len: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        mixer_in = self.input_norm(self.attention_connection.read(streams))
        mixer_out, cache_sample = self.mixer(
            mixer_in, key_cache, value_cache, indexer_key_cache, past_len, current_len
        )
        after_attn = self.attention_connection.write(streams, mixer_out)
        ffn_in = self.ffn_norm(self.ffn_connection.read(after_attn))
        shortcut = self.shortcut_norm(self.shortcut_reader.read(streams))
        scores, indices = self.router(shortcut)
        latent = self.routed_down(shortcut)
        shared = self.shared(ffn_in)
        return mixer_in, after_attn, latent, shared, scores, indices, cache_sample


class NemoChonkDSAMoEPrePrefillMaskPre(nn.Module):
    """Sparse DSA pre-attention half exposing query and TopK selection indices."""

    def __init__(
        self,
        *,
        attn_prefix: str,
        ffn_prefix: str,
        sequence_length: int,
        context_length: int = 262144,
        top_k: int = 2048,
        bits: int = 4,
        layer_idx: int = 0,
        dsa_sparse: bool = True,
        scan_length: int | None = None,
    ) -> None:
        del ffn_prefix, dsa_sparse
        self.input_norm = nn.RMSNorm(3072, eps=1e-5)
        self.attention_connection = NemoChonkResidualReader(
            sequence_length=sequence_length,
            read_logit_key=f"{attn_prefix}.attention_connection.reader.read_logit",
        )
        self.mixer = NemoChonkSparseDSAAttentionPre(
            layer_idx,
            bits=bits,
            context_length=context_length,
            top_k=top_k,
            sequence_length=sequence_length,
            scan_length=scan_length,
            prefix=f"{attn_prefix}.attention",
        )
        self.set_checkpoint_bindings(
            {"input_norm.weight": CheckpointBinding(f"{attn_prefix}.attention_norm.weight", absolute=True)}
        )

    def forward(
        self,
        streams: Tensor,
        key_cache: Tensor,
        value_cache: Tensor,
        indexer_key_cache: Tensor,
        past_len: Tensor,
        current_len: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        mixer_in = self.input_norm(self.attention_connection.read(streams))
        return self.mixer(mixer_in, key_cache, value_cache, indexer_key_cache, past_len, current_len)


class NemoChonkDSAMoEPrePrefillMaskPost(nn.Module):
    """Sparse DSA attention half taking a host-built selection mask."""

    def __init__(
        self,
        *,
        attn_prefix: str,
        ffn_prefix: str,
        sequence_length: int,
        context_length: int = 262144,
        top_k: int = 2048,
        bits: int = 4,
        layer_idx: int = 0,
        dsa_sparse: bool = True,
        scan_length: int | None = None,
    ) -> None:
        del top_k, dsa_sparse
        self.attention_connection = NemoChonkResidualWriter(
            sequence_length=sequence_length, prefix=f"{attn_prefix}.attention_connection"
        )
        self.mixer = NemoChonkSparseDSAAttentionPost(
            layer_idx,
            bits=bits,
            context_length=context_length,
            sequence_length=sequence_length,
            scan_length=scan_length,
            prefix=f"{attn_prefix}.attention",
        )
        self.ffn_norm = nn.RMSNorm(3072, eps=1e-5)
        self.ffn_connection = NemoChonkResidualReader(
            sequence_length=sequence_length,
            read_logit_key=f"{ffn_prefix}.ffn_connection.reader.read_logit",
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
                "ffn_norm.weight": CheckpointBinding(f"{ffn_prefix}.ffn_norm.weight", absolute=True),
                "shortcut_norm.weight": CheckpointBinding(
                    f"{ffn_prefix}.shortcut_moe_pre_norm.weight", absolute=True
                ),
                "routed_down.weight": CheckpointBinding(
                    f"{ffn_prefix}.routed_expert_down_proj.weight", absolute=True
                ),
            }
        )

    def forward(
        self,
        streams: Tensor,
        query: Tensor,
        selection_mask: Tensor,
        key_cache: Tensor,
        value_cache: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        mixer_out = self.mixer(query, selection_mask, key_cache, value_cache)
        after_attn = self.attention_connection.write(streams, mixer_out)
        ffn_in = self.ffn_norm(self.ffn_connection.read(after_attn))
        shortcut = self.shortcut_norm(self.shortcut_reader.read(streams))
        scores, indices = self.router(shortcut)
        latent = self.routed_down(shortcut)
        shared = self.shared(ffn_in)
        return after_attn, latent, shared, scores, indices


class NemoChonkPostStage(nn.Module):
    def __init__(self, *, ffn_prefix: str, sequence_length: int, bits: int) -> None:
        self.post = NemoChonkMoEPost(
            ffn_prefix=ffn_prefix, sequence_length=sequence_length, bits=bits
        )

    def forward(self, streams: Tensor, latent: Tensor, shared: Tensor) -> Tensor:
        return self.post(streams, latent, shared)


class NemoChonkHeadPrefill(NemoChonkHead):
    def __init__(self, *, sequence_length: int, bits: int = 4) -> None:
        super().__init__(bits=bits, sequence_length=sequence_length)
        self.current_slice = DynamicSlice(valid_length=1, axes=1)

    def forward(self, streams: Tensor, current_len: Tensor) -> tuple[Tensor, Tensor]:
        hidden = self.readout.read(streams)
        normed = self.norm(hidden)
        one = tir.constant("nemochonk.one_i32", tir.TensorSpec((1,), "int32"))
        last = self.current_slice(normed, sub(current_len, one))
        return self.lm_head(last), normed


def _prefill_inputs(
    *,
    dsa_blocks: tuple[int, ...] = (),
    gdp_blocks: tuple[int, ...] = (),
    context_length: int = 1024,
    sequence_length: int = PREFILL_SEQUENCE_LENGTH,
    extra: dict[str, tir.TensorSpec] | None = None,
) -> dict[str, tir.TensorSpec]:
    inputs: dict[str, tir.TensorSpec] = {
        "streams": tir.TensorSpec((1, sequence_length, 9216)),
        "current_len": tir.TensorSpec((1,), "int32"),
        "linear_mask": tir.TensorSpec((1, sequence_length)),
    }
    if dsa_blocks:
        inputs["past_len"] = tir.TensorSpec((1,), "int32")
    if gdp_blocks:
        inputs["probe"] = tir.TensorSpec((1, 24, 2, 64, 128))
    for index in gdp_blocks:
        inputs[f"conv_{index}"] = tir.TensorSpec((1, 16896, 4))
        # GDRChunkScan writes its final state back into this buffer destructively;
        # save_state outputs are the single source of prefill state.
        inputs[f"state_{index}"] = tir.TensorSpec((1, 24, 128, 64))
    for index in dsa_blocks:
        inputs[f"key_cache_{index}"] = tir.TensorSpec((1, 1, context_length, 256))
        inputs[f"value_cache_{index}"] = tir.TensorSpec((1, 1, context_length, 256))
        inputs[f"indexer_key_cache_{index}"] = tir.TensorSpec((1, 1, context_length, 128))
    if extra:
        inputs.update(extra)
    return inputs


def _finish_prefill_graph(
    builder,
    graph,
    name: str,
    inputs: dict[str, tir.TensorSpec],
    outputs: dict[str, tir.TensorSpec],
    values: dict,
    *,
    sequence_length: int = PREFILL_SEQUENCE_LENGTH,
):
    register_prefill_constants(
        builder.bindings.registry,
        eye_rows=24 * (3 * sequence_length // 64) * 8,
    )
    builder.bindings.registry.register_constant(
        "nemochonk.one_i32", shape=(1,), dtype="int32", builder=_ArrayConstant(np.array([1], dtype=np.int32))
    )
    return builder.finish(name, "llm", graph.build({key: values[key] for key in outputs}), inputs, outputs)


def _add_prefill_saved_outputs(outputs, out_values, vals, *, context_length: int = 1024, caches=()):
    for index in caches:
        outputs[f"save_key_cache_{index}"] = tir.TensorSpec((1, 1, context_length, 256))
        out_values[f"save_key_cache_{index}"] = vals[f"key_cache_{index}"]
        outputs[f"save_value_cache_{index}"] = tir.TensorSpec((1, 1, context_length, 256))
        out_values[f"save_value_cache_{index}"] = vals[f"value_cache_{index}"]


def build_prefix_prefill_graph(
    *,
    bits: int = 4,
    context_length: int = 262144,
    sequence_length: int = PREFILL_SEQUENCE_LENGTH,
    sparse: bool = False,
    scan_length: int | None = None,
    name: str,
):
    from .model import NemoChonkRoutedMoE

    s = sequence_length
    gdp_blocks = tuple(index for index in range(33) if BLOCKS[index].attention == "gdp")
    dsa_blocks = tuple(index for index in range(33) if BLOCKS[index].attention == "dsa")
    inputs = _prefill_inputs(
        gdp_blocks=gdp_blocks,
        dsa_blocks=dsa_blocks,
        context_length=context_length,
        sequence_length=s,
    )
    inputs["streams"] = tir.TensorSpec((1, s, 9216))
    inputs["linear_mask"] = tir.TensorSpec((1, s))
    builder = GraphBuilder(bits, apply_port_names=True)
    graph = tir.GraphBuilder(inputs)
    vals = dict(zip(inputs, graph.inputs, strict=True))
    outputs: dict[str, tir.TensorSpec] = {"streams": tir.TensorSpec((1, s, 9216))}
    for index in gdp_blocks:
        outputs[f"conv_{index}"] = tir.TensorSpec((1, 16896, 4))
        outputs[f"save_state_{index}"] = tir.TensorSpec((1, 24, 128, 64))
    out_values: dict[str, Tensor] = {}
    streams = vals["streams"]
    cache_samples: dict[str, tir.Tensor] = {}
    for index in range(33):
        block = BLOCKS[index]
        bkey = f"b{index:02d}"
        if block.ffn_kind == "moe":
            if block.attention == "gdp":
                pre_stage = builder.stage(
                    NemoChonkGDPMoEPrePrefill(
                        attn_prefix=block.attn_prefix,
                        ffn_prefix=block.ffn_prefix or "",
                        sequence_length=s,
                        bits=bits,
                        layer_idx=int(block.attn_prefix.split(".")[-1]),
                    ),
                    prefix=f"{bkey}.pre",
                )
                after, latent, shared, scores, indices, conv_out, state_out = graph.call(
                    pre_stage,
                    streams,
                    vals[f"conv_{index}"],
                    vals[f"state_{index}"],
                    vals["linear_mask"],
                    vals["current_len"],
                    vals["probe"],
                    outputs=7,
                )
                out_values[f"conv_{index}"] = conv_out
                out_values[f"save_state_{index}"] = state_out
            else:
                tap_slot = DFLASH_TAP_BLOCKS.index(index) if index in DFLASH_TAP_BLOCKS else None
                pre_cls = NemoChonkDSAMoEPrePrefillTap if tap_slot is not None else NemoChonkDSAMoEPrePrefill
                pre_stage = builder.stage(
                    pre_cls(
                        attn_prefix=block.attn_prefix,
                        ffn_prefix=block.ffn_prefix or "",
                        sequence_length=s,
                        context_length=context_length,
                        top_k=2048,
                        bits=bits,
                        layer_idx=int(block.attn_prefix.split(".")[-1]),
                        dsa_sparse=sparse,
                        scan_length=scan_length,
                    ),
                    prefix=f"{bkey}.pre",
                )
                pre_out = graph.call(
                    pre_stage,
                    streams,
                    vals[f"key_cache_{index}"],
                    vals[f"value_cache_{index}"],
                    vals[f"indexer_key_cache_{index}"],
                    vals["past_len"],
                    vals["current_len"],
                    outputs=7 if tap_slot is not None else 6,
                )
                if tap_slot is not None:
                    tap_value, after, latent, shared, scores, indices, cache_sample = pre_out
                    out_values[f"tap_{tap_slot}"] = tap_value
                    outputs[f"tap_{tap_slot}"] = tir.TensorSpec((1, s, 3072))
                else:
                    after, latent, shared, scores, indices, cache_sample = pre_out
                cache_samples[f"cache_sample_{index}"] = cache_sample
            route_stage = builder.stage(
                NemoChonkRoutedMoE(
                    prefix=block.ffn_prefix or "",
                    num_experts=512,
                    bits=bits,
                    top_k=10,
                    sequence_length=s,
                ),
                prefix=f"{bkey}.route",
            )
            routed = graph.call(route_stage, latent, scores, indices)
            post_stage = builder.stage(
                NemoChonkMoEPost(
                    ffn_prefix=block.ffn_prefix or "",
                    sequence_length=s,
                    bits=bits,
                    latent_scale=0.5,
                ),
                prefix=f"{bkey}.post",
            )
            streams = graph.call(post_stage, after, routed, shared)
        elif block.ffn_kind == "dense":
            stage = builder.stage(
                NemoChonkDenseBlockPrefill(
                    attn_prefix=block.attn_prefix,
                    ffn_prefix=block.ffn_prefix or "",
                    sequence_length=s,
                    bits=bits,
                    layer_idx=int(block.attn_prefix.split(".")[-1]),
                ),
                prefix=f"{bkey}.block",
            )
            streams, conv_out, state_out = graph.call(
                stage,
                streams,
                vals[f"conv_{index}"],
                vals[f"state_{index}"],
                vals["linear_mask"],
                vals["current_len"],
                vals["probe"],
                outputs=3,
            )
            out_values[f"conv_{index}"] = conv_out
            out_values[f"save_state_{index}"] = state_out
        else:
            stage = builder.stage(
                NemoChonkAttentionOnlyBlockPrefill(
                    attn_prefix=block.attn_prefix,
                    sequence_length=s,
                    bits=bits,
                    layer_idx=int(block.attn_prefix.split(".")[-1]),
                ),
                prefix=f"{bkey}.block",
            )
            streams, conv_out, state_out = graph.call(
                stage,
                streams,
                vals[f"conv_{index}"],
                vals[f"state_{index}"],
                vals["linear_mask"],
                vals["current_len"],
                vals["probe"],
                outputs=3,
            )
            out_values[f"conv_{index}"] = conv_out
            out_values[f"save_state_{index}"] = state_out
    out_values["streams"] = streams
    for name, value in cache_samples.items():
        outputs[name] = tir.TensorSpec((1, 1, 1, 128))
        out_values[name] = value
    return _finish_prefill_graph(builder, graph, name, inputs, outputs, out_values, sequence_length=s)


def _prefill_pre_outputs(s: int) -> dict[str, tir.TensorSpec]:
    return {
        "streams": tir.TensorSpec((1, s, 9216)),
        "latent": tir.TensorSpec((1, s, 768)),
        "shared": tir.TensorSpec((1, s, 3072)),
        "indices": tir.TensorSpec((1, s, 10), "int32"),
        "weights": tir.TensorSpec((1, s, 10)),
        "conv": tir.TensorSpec((1, 16896, 4)),
    }


def _add_prefill_pre(
    graph: tir.GraphBuilder,
    builder,
    vals: dict,
    streams: Tensor,
    block,
    *,
    index: int,
    sequence_length: int,
    bits: int,
    context_length: int,
    sparse: bool = False,
    scan_length: int | None = None,
):
    s = sequence_length
    if block.attention == "gdp":
        stage = builder.stage(
            NemoChonkGDPMoEPrePrefill(
                attn_prefix=block.attn_prefix,
                ffn_prefix=block.ffn_prefix or "",
                sequence_length=s,
                bits=bits,
                layer_idx=int(block.attn_prefix.split(".")[-1]),
            ),
            prefix=f"b{index:02d}.pre",
        )
        conv_in = vals["conv"] if "conv" in vals else vals[f"conv_{index}"]
        state_in = vals["state"] if "state" in vals else vals[f"state_{index}"]
        after, latent, shared, scores, indices, conv_out, state_out = graph.call(
            stage,
            streams,
            conv_in,
            state_in,
            vals["linear_mask"],
            vals["current_len"],
            vals["probe"],
            outputs=7,
        )
        route = builder.stage(NemoChonkRouteWeights(), prefix=f"b{index:02d}.route")
        weights = graph.call(route, scores, indices)
        return after, latent, shared, indices, weights, conv_out, state_out, None
    stage = builder.stage(
        NemoChonkDSAMoEPrePrefill(
            attn_prefix=block.attn_prefix,
            ffn_prefix=block.ffn_prefix or "",
            sequence_length=s,
            context_length=context_length,
            top_k=2048,
            bits=bits,
            layer_idx=int(block.attn_prefix.split(".")[-1]),
            dsa_sparse=sparse,
            scan_length=scan_length,
        ),
        prefix=f"b{index:02d}.pre",
    )
    key_cache_in = vals["key_cache"] if "key_cache" in vals else vals[f"key_cache_{index}"]
    value_cache_in = vals["value_cache"] if "value_cache" in vals else vals[f"value_cache_{index}"]
    indexer_in = (
        vals["indexer_key_cache"] if "indexer_key_cache" in vals else vals[f"indexer_key_cache_{index}"]
    )
    after, latent, shared, scores, indices, cache_sample = graph.call(
        stage,
        streams,
        key_cache_in,
        value_cache_in,
        indexer_in,
        vals["past_len"],
        vals["current_len"],
        outputs=6,
    )
    route = builder.stage(NemoChonkRouteWeights(), prefix=f"b{index:02d}.route")
    weights = graph.call(route, scores, indices)
    return after, latent, shared, indices, weights, None, None, cache_sample


def prefix_mask_split_blocks(segment: int) -> tuple[tuple[int, ...], int | None, int | None]:
    """Return normal blocks, post-DSA block and pre-DSA block for a split segment."""
    dsa = tuple(index for index in range(33) if BLOCKS[index].attention == "dsa")
    if not 0 <= segment <= len(dsa):
        raise ValueError(f"bad prefix mask segment {segment}")
    post = dsa[segment - 1] if segment > 0 else None
    pre = dsa[segment] if segment < len(dsa) else None
    start = 0 if segment == 0 else post + 1
    end = pre if pre is not None else 33
    return tuple(range(start, end)), post, pre


def build_prefix_prefill_mask_split_graph(
    *,
    segment: int,
    bits: int = 4,
    context_length: int = 262144,
    sequence_length: int = PREFILL_SEQUENCE_LENGTH,
    scan_length: int = 4096,
    name: str,
):
    from .model import NemoChonkRoutedMoE

    s = sequence_length
    top_k = 2048
    normal, post_index, pre_index = prefix_mask_split_blocks(segment)
    gdp_blocks = tuple(index for index in normal if BLOCKS[index].attention == "gdp")
    inputs = _prefill_inputs(
        gdp_blocks=gdp_blocks,
        context_length=context_length,
        sequence_length=s,
        extra={"probe": tir.TensorSpec((1, 24, 2, 64, 128))},
    )
    inputs["streams"] = tir.TensorSpec((1, s, 9216))
    inputs["linear_mask"] = tir.TensorSpec((1, s))
    inputs["past_len"] = tir.TensorSpec((1,), "int32")
    dsa_indices = tuple(index for index in (post_index, pre_index) if index is not None)
    for index in dsa_indices:
        inputs[f"key_cache_{index}"] = tir.TensorSpec((1, 1, context_length, 256))
        inputs[f"value_cache_{index}"] = tir.TensorSpec((1, 1, context_length, 256))
    if pre_index is not None:
        inputs[f"indexer_key_cache_{pre_index}"] = tir.TensorSpec((1, 1, context_length, 128))
    if post_index is not None:
        inputs[f"query_{post_index}"] = tir.TensorSpec((1, 16, s, 256))
        inputs[f"selection_mask_{post_index}"] = tir.TensorSpec((1, 1, s, scan_length))
    builder = GraphBuilder(bits, apply_port_names=True)
    graph = tir.GraphBuilder(inputs)
    vals = dict(zip(inputs, graph.inputs, strict=True))
    outputs: dict[str, tir.TensorSpec] = {"streams": tir.TensorSpec((1, s, 9216))}
    for index in gdp_blocks:
        outputs[f"conv_{index}"] = tir.TensorSpec((1, 16896, 4))
        outputs[f"save_state_{index}"] = tir.TensorSpec((1, 24, 128, 64))
    out_values: dict[str, Tensor] = {}
    streams = vals["streams"]
    if post_index is not None:
        block = BLOCKS[post_index]
        bkey = f"b{post_index:02d}"
        pre_stage = builder.stage(
            NemoChonkDSAMoEPrePrefillMaskPost(
                attn_prefix=block.attn_prefix,
                ffn_prefix=block.ffn_prefix or "",
                sequence_length=s,
                context_length=context_length,
                top_k=top_k,
                bits=bits,
                layer_idx=int(block.attn_prefix.split(".")[-1]),
                dsa_sparse=True,
                scan_length=scan_length,
            ),
            prefix=f"{bkey}.pre",
        )
        after, latent, shared, scores, indices = graph.call(
            pre_stage,
            streams,
            vals[f"query_{post_index}"],
            vals[f"selection_mask_{post_index}"],
            vals[f"key_cache_{post_index}"],
            vals[f"value_cache_{post_index}"],
            outputs=5,
        )
        route_stage = builder.stage(
            NemoChonkRoutedMoE(
                prefix=block.ffn_prefix or "",
                num_experts=512,
                bits=bits,
                top_k=10,
                sequence_length=s,
            ),
            prefix=f"{bkey}.route",
        )
        routed = graph.call(route_stage, latent, scores, indices)
        post_stage = builder.stage(
            NemoChonkMoEPost(
                ffn_prefix=block.ffn_prefix or "",
                sequence_length=s,
                bits=bits,
                latent_scale=0.5,
            ),
            prefix=f"{bkey}.post",
        )
        streams = graph.call(post_stage, after, routed, shared)
    for index in normal:
        block = BLOCKS[index]
        bkey = f"b{index:02d}"
        if block.ffn_kind == "moe":
            if block.attention == "gdp":
                pre_stage = builder.stage(
                    NemoChonkGDPMoEPrePrefill(
                        attn_prefix=block.attn_prefix,
                        ffn_prefix=block.ffn_prefix or "",
                        sequence_length=s,
                        bits=bits,
                        layer_idx=int(block.attn_prefix.split(".")[-1]),
                    ),
                    prefix=f"{bkey}.pre",
                )
                after, latent, shared, scores, indices, conv_out, state_out = graph.call(
                    pre_stage,
                    streams,
                    vals[f"conv_{index}"],
                    vals[f"state_{index}"],
                    vals["linear_mask"],
                    vals["current_len"],
                    vals["probe"],
                    outputs=7,
                )
                out_values[f"conv_{index}"] = conv_out
                out_values[f"save_state_{index}"] = state_out
            else:
                pre_stage = builder.stage(
                    NemoChonkDSAMoEPrePrefill(
                        attn_prefix=block.attn_prefix,
                        ffn_prefix=block.ffn_prefix or "",
                        sequence_length=s,
                        context_length=context_length,
                        top_k=top_k,
                        bits=bits,
                        layer_idx=int(block.attn_prefix.split(".")[-1]),
                        dsa_sparse=False,
                    ),
                    prefix=f"{bkey}.pre",
                )
                after, latent, shared, scores, indices, _ = graph.call(
                    pre_stage,
                    streams,
                    vals[f"key_cache_{index}"],
                    vals[f"value_cache_{index}"],
                    vals[f"indexer_key_cache_{index}"],
                    vals["past_len"],
                    vals["current_len"],
                    outputs=6,
                )
            route_stage = builder.stage(
                NemoChonkRoutedMoE(
                    prefix=block.ffn_prefix or "",
                    num_experts=512,
                    bits=bits,
                    top_k=10,
                    sequence_length=s,
                ),
                prefix=f"{bkey}.route",
            )
            routed = graph.call(route_stage, latent, scores, indices)
            post_stage = builder.stage(
                NemoChonkMoEPost(
                    ffn_prefix=block.ffn_prefix or "",
                    sequence_length=s,
                    bits=bits,
                    latent_scale=0.5,
                ),
                prefix=f"{bkey}.post",
            )
            streams = graph.call(post_stage, after, routed, shared)
        elif block.ffn_kind == "dense":
            stage = builder.stage(
                NemoChonkDenseBlockPrefill(
                    attn_prefix=block.attn_prefix,
                    ffn_prefix=block.ffn_prefix or "",
                    sequence_length=s,
                    bits=bits,
                    layer_idx=int(block.attn_prefix.split(".")[-1]),
                ),
                prefix=f"{bkey}.block",
            )
            streams, conv_out, state_out = graph.call(
                stage,
                streams,
                vals[f"conv_{index}"],
                vals[f"state_{index}"],
                vals["linear_mask"],
                vals["current_len"],
                vals["probe"],
                outputs=3,
            )
            out_values[f"conv_{index}"] = conv_out
            out_values[f"save_state_{index}"] = state_out
        else:
            stage = builder.stage(
                NemoChonkAttentionOnlyBlockPrefill(
                    attn_prefix=block.attn_prefix,
                    sequence_length=s,
                    bits=bits,
                    layer_idx=int(block.attn_prefix.split(".")[-1]),
                ),
                prefix=f"{bkey}.block",
            )
            streams, conv_out, state_out = graph.call(
                stage,
                streams,
                vals[f"conv_{index}"],
                vals[f"state_{index}"],
                vals["linear_mask"],
                vals["current_len"],
                vals["probe"],
                outputs=3,
            )
            out_values[f"conv_{index}"] = conv_out
            out_values[f"save_state_{index}"] = state_out
    if pre_index is not None:
        block = BLOCKS[pre_index]
        bkey = f"b{pre_index:02d}"
        pre_stage = builder.stage(
            NemoChonkDSAMoEPrePrefillMaskPre(
                attn_prefix=block.attn_prefix,
                ffn_prefix=block.ffn_prefix or "",
                sequence_length=s,
                context_length=context_length,
                top_k=top_k,
                bits=bits,
                layer_idx=int(block.attn_prefix.split(".")[-1]),
                dsa_sparse=True,
                scan_length=scan_length,
            ),
            prefix=f"{bkey}.pre",
        )
        query, selected, key_anchor, value_anchor = graph.call(
            pre_stage,
            streams,
            vals[f"key_cache_{pre_index}"],
            vals[f"value_cache_{pre_index}"],
            vals[f"indexer_key_cache_{pre_index}"],
            vals["past_len"],
            vals["current_len"],
            outputs=4,
        )
        outputs[f"query_{pre_index}"] = tir.TensorSpec((1, 16, s, 256))
        outputs[f"selected_{pre_index}"] = tir.TensorSpec((1, s, top_k), "int32")
        outputs[f"key_anchor_{pre_index}"] = tir.TensorSpec((1, 1, scan_length, 256))
        outputs[f"value_anchor_{pre_index}"] = tir.TensorSpec((1, 1, scan_length, 256))
        out_values[f"query_{pre_index}"] = query
        out_values[f"selected_{pre_index}"] = selected
        out_values[f"key_anchor_{pre_index}"] = key_anchor
        out_values[f"value_anchor_{pre_index}"] = value_anchor
    out_values["streams"] = streams
    return _finish_prefill_graph(builder, graph, name, inputs, outputs, out_values, sequence_length=s)


def build_tail_mask_pre4k_graph(
    *,
    bits: int = 4,
    context_length: int = 262144,
    sequence_length: int = PREFILL_SEQUENCE_LENGTH,
    scan_length: int = 4096,
    name: str,
):
    s = sequence_length
    top_k = 2048
    b34, b35, b36 = BLOCKS[34], BLOCKS[35], BLOCKS[36]
    inputs = _prefill_inputs(
        sequence_length=s,
        gdp_blocks=(35,),
        dsa_blocks=(36,),
        context_length=context_length,
        extra={
            "streams": tir.TensorSpec((1, s, 9216)),
            "latent": tir.TensorSpec((1, s, 768)),
            "shared": tir.TensorSpec((1, s, 3072)),
        },
    )
    builder = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)
    vals = dict(zip(inputs, graph.inputs, strict=True))
    post34 = builder.stage(
        NemoChonkPostStage(ffn_prefix=b34.ffn_prefix or "", sequence_length=s, bits=bits),
        prefix="b34",
    )
    streams = graph.call(post34, vals["streams"], vals["latent"], vals["shared"])
    block35 = builder.stage(
        NemoChonkAttentionOnlyBlockPrefill(
            attn_prefix=b35.attn_prefix,
            sequence_length=s,
            bits=bits,
            layer_idx=int(b35.attn_prefix.split(".")[-1]),
        ),
        prefix="b35.block",
    )
    streams, conv35, state35 = graph.call(
        block35,
        streams,
        vals["conv_35"],
        vals["state_35"],
        vals["linear_mask"],
        vals["current_len"],
        vals["probe"],
        outputs=3,
    )
    pre36 = builder.stage(
        NemoChonkDSAMoEPrePrefillMaskPre(
            attn_prefix=b36.attn_prefix,
            ffn_prefix=b36.ffn_prefix or "",
            sequence_length=s,
            context_length=context_length,
            top_k=top_k,
            bits=bits,
            layer_idx=int(b36.attn_prefix.split(".")[-1]),
            dsa_sparse=True,
            scan_length=scan_length,
        ),
        prefix="b36.pre",
    )
    query, selected, key_anchor, value_anchor = graph.call(
        pre36,
        streams,
        vals["key_cache_36"],
        vals["value_cache_36"],
        vals["indexer_key_cache_36"],
        vals["past_len"],
        vals["current_len"],
        outputs=4,
    )
    outputs = {
        "streams": tir.TensorSpec((1, s, 9216)),
        "conv_35": tir.TensorSpec((1, 16896, 4)),
        "save_state_35": tir.TensorSpec((1, 24, 128, 64)),
        "query_36": tir.TensorSpec((1, 16, s, 256)),
        "selected_36": tir.TensorSpec((1, s, top_k), "int32"),
        "key_anchor_36": tir.TensorSpec((1, 1, scan_length, 256)),
        "value_anchor_36": tir.TensorSpec((1, 1, scan_length, 256)),
    }
    out_values = {
        "streams": streams,
        "conv_35": conv35,
        "save_state_35": state35,
        "query_36": query,
        "selected_36": selected,
        "key_anchor_36": key_anchor,
        "value_anchor_36": value_anchor,
    }
    return _finish_prefill_graph(builder, graph, name, inputs, outputs, out_values, sequence_length=s)


def build_tail_mask_post4k_graph(
    *,
    bits: int = 4,
    context_length: int = 262144,
    sequence_length: int = PREFILL_SEQUENCE_LENGTH,
    scan_length: int = 4096,
    name: str,
):
    s = sequence_length
    top_k = 2048
    b36 = BLOCKS[36]
    inputs = {
        "streams": tir.TensorSpec((1, s, 9216)),
        "query_36": tir.TensorSpec((1, 16, s, 256)),
        "selection_mask_36": tir.TensorSpec((1, 1, s, scan_length)),
        "key_cache_36": tir.TensorSpec((1, 1, context_length, 256)),
        "value_cache_36": tir.TensorSpec((1, 1, context_length, 256)),
    }
    builder = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)
    vals = dict(zip(inputs, graph.inputs, strict=True))
    post36 = builder.stage(
        NemoChonkDSAMoEPrePrefillMaskPost(
            attn_prefix=b36.attn_prefix,
            ffn_prefix=b36.ffn_prefix or "",
            sequence_length=s,
            context_length=context_length,
            top_k=top_k,
            bits=bits,
            layer_idx=int(b36.attn_prefix.split(".")[-1]),
            dsa_sparse=True,
            scan_length=scan_length,
        ),
        prefix="b36.pre",
    )
    after, latent, shared, scores, indices = graph.call(
        post36,
        vals["streams"],
        vals["query_36"],
        vals["selection_mask_36"],
        vals["key_cache_36"],
        vals["value_cache_36"],
        outputs=5,
    )
    route = builder.stage(NemoChonkRouteWeights(), prefix="b36.route")
    weights = graph.call(route, scores, indices)
    outputs = {
        "streams": tir.TensorSpec((1, s, 9216)),
        "latent": tir.TensorSpec((1, s, 768)),
        "shared": tir.TensorSpec((1, s, 3072)),
        "indices": tir.TensorSpec((1, s, 10), "int32"),
        "weights": tir.TensorSpec((1, s, 10)),
    }
    out_values = {
        "streams": after,
        "latent": latent,
        "shared": shared,
        "indices": indices,
        "weights": weights,
    }
    return _finish_prefill_graph(builder, graph, name, inputs, outputs, out_values, sequence_length=s)


def build_tail_prefill_graph(
    key: str,
    *,
    bits: int = 4,
    context_length: int = 262144,
    resident: int = 448,
    sparse: bool = False,
    sequence_length: int = PREFILL_SEQUENCE_LENGTH,
    scan_length: int | None = None,
    name: str,
):
    s = sequence_length
    builder = GraphBuilder(bits)

    def make_graph(inputs):
        graph = tir.GraphBuilder(inputs)
        return graph, dict(zip(inputs, graph.inputs, strict=True))

    if key == "pt33_pre":
        block = BLOCKS[33]
        inputs = _prefill_inputs(sequence_length=s, gdp_blocks=(33,), context_length=context_length)
        graph, vals = make_graph(inputs)
        after, latent, shared, indices, weights, conv_out, state_out, _cache_sample = _add_prefill_pre(
            graph, builder, vals, vals["streams"], block,
            index=33, sequence_length=s, bits=bits, context_length=context_length, sparse=sparse,
            scan_length=scan_length,
        )
        outputs = _prefill_pre_outputs(s)
        out_values = {
            "streams": after,
            "latent": latent,
            "shared": shared,
            "indices": indices,
            "weights": weights,
            "conv": conv_out,
        }
        _add_prefill_saved_outputs(outputs, out_values, vals, context_length=context_length)
        outputs["save_state_33"] = tir.TensorSpec((1, 24, 128, 64))
        out_values["save_state_33"] = state_out
        return _finish_prefill_graph(builder, graph, name, inputs, outputs, out_values, sequence_length=s)
    if key == "pt33_post_34_pre":
        block = BLOCKS[34]
        inputs = _prefill_inputs(sequence_length=s, gdp_blocks=(34,), context_length=context_length, extra={
            "streams": tir.TensorSpec((1, s, 9216)),
            "latent": tir.TensorSpec((1, s, 768)),
            "shared": tir.TensorSpec((1, s, 3072)),
        })
        graph, vals = make_graph(inputs)
        post = builder.stage(
            NemoChonkPostStage(ffn_prefix=BLOCKS[33].ffn_prefix or "", sequence_length=s, bits=bits),
            prefix="b33",
        )
        streams = graph.call(post, vals["streams"], vals["latent"], vals["shared"])
        after, latent, shared, indices, weights, conv_out, state_out, _cache_sample = _add_prefill_pre(
            graph, builder, vals, streams, block,
            index=34, sequence_length=s, bits=bits, context_length=context_length, sparse=sparse,
            scan_length=scan_length,
        )
        outputs = _prefill_pre_outputs(s)
        out_values = {
            "streams": after,
            "latent": latent,
            "shared": shared,
            "indices": indices,
            "weights": weights,
            "conv": conv_out,
        }
        _add_prefill_saved_outputs(outputs, out_values, vals, context_length=context_length)
        outputs["save_state_34"] = tir.TensorSpec((1, 24, 128, 64))
        out_values["save_state_34"] = state_out
        return _finish_prefill_graph(builder, graph, name, inputs, outputs, out_values, sequence_length=s)
    if key == "pt34_post_35_36_pre":
        b34, b35, b36 = BLOCKS[34], BLOCKS[35], BLOCKS[36]
        inputs = _prefill_inputs(
            sequence_length=s,
            gdp_blocks=(35,),
            dsa_blocks=(36,),
            context_length=context_length,
            extra={
            "streams": tir.TensorSpec((1, s, 9216)),
            "latent": tir.TensorSpec((1, s, 768)),
            "shared": tir.TensorSpec((1, s, 3072)),
        })
        graph, vals = make_graph(inputs)
        post = builder.stage(
            NemoChonkPostStage(ffn_prefix=b34.ffn_prefix or "", sequence_length=s, bits=bits),
            prefix="b34",
        )
        streams = graph.call(post, vals["streams"], vals["latent"], vals["shared"])
        block35 = builder.stage(
            NemoChonkAttentionOnlyBlockPrefill(
                attn_prefix=b35.attn_prefix, sequence_length=s, bits=bits, layer_idx=int(b35.attn_prefix.split(".")[-1])
            ),
            prefix="b35.block",
        )
        streams, conv35_out, state35_out = graph.call(
            block35, streams, vals["conv_35"], vals["state_35"],
            vals["linear_mask"], vals["current_len"], vals["probe"], outputs=3,
        )
        stage36 = builder.stage(
            NemoChonkDSAMoEPrePrefill(
                attn_prefix=b36.attn_prefix,
                ffn_prefix=b36.ffn_prefix or "",
                sequence_length=s,
                context_length=context_length,
                top_k=2048,
                bits=bits,
                layer_idx=int(b36.attn_prefix.split(".")[-1]),
                dsa_sparse=sparse,
                scan_length=scan_length,
            ),
            prefix="b36.pre",
        )
        after, latent, shared, scores, indices, cache_sample36 = graph.call(
            stage36,
            streams,
            vals["key_cache_36"],
            vals["value_cache_36"],
            vals["indexer_key_cache_36"],
            vals["past_len"],
            vals["current_len"],
            outputs=6,
        )
        route36 = builder.stage(NemoChonkRouteWeights(), prefix="b36.route")
        weights = graph.call(route36, scores, indices)
        outputs = _prefill_pre_outputs(s)
        outputs["conv"] = tir.TensorSpec((1, 16896, 4))
        outputs["cache_sample"] = tir.TensorSpec((1, 1, 1, 128))
        out_values = {
            "streams": after,
            "latent": latent,
            "shared": shared,
            "indices": indices,
            "weights": weights,
            "conv": conv35_out,
            "cache_sample": cache_sample36,
        }
        outputs["save_state_35"] = tir.TensorSpec((1, 24, 128, 64))
        out_values["save_state_35"] = state35_out
        return _finish_prefill_graph(builder, graph, name, inputs, outputs, out_values, sequence_length=s)
    if key == "pt36_post_37_pre":
        block = BLOCKS[37]
        inputs = _prefill_inputs(sequence_length=s, gdp_blocks=(37,), context_length=context_length, extra={
            "streams": tir.TensorSpec((1, s, 9216)),
            "latent": tir.TensorSpec((1, s, 768)),
            "shared": tir.TensorSpec((1, s, 3072)),
        })
        graph, vals = make_graph(inputs)
        post = builder.stage(
            NemoChonkPostStage(ffn_prefix=BLOCKS[36].ffn_prefix or "", sequence_length=s, bits=bits),
            prefix="b36",
        )
        streams = graph.call(post, vals["streams"], vals["latent"], vals["shared"])
        after, latent, shared, indices, weights, conv_out, state_out, _cache_sample = _add_prefill_pre(
            graph, builder, vals, streams, block,
            index=37, sequence_length=s, bits=bits, context_length=context_length, sparse=sparse,
            scan_length=scan_length,
        )
        outputs = _prefill_pre_outputs(s)
        out_values = {
            "streams": after,
            "latent": latent,
            "shared": shared,
            "indices": indices,
            "weights": weights,
            "conv": conv_out,
        }
        _add_prefill_saved_outputs(outputs, out_values, vals, context_length=context_length)
        outputs["save_state_37"] = tir.TensorSpec((1, 24, 128, 64))
        out_values["save_state_37"] = state_out
        return _finish_prefill_graph(builder, graph, name, inputs, outputs, out_values, sequence_length=s)
    if key == "pt37_post_38_39_head":
        b38, b39 = BLOCKS[38], BLOCKS[39]
        inputs = _prefill_inputs(sequence_length=s, gdp_blocks=(38, 39), context_length=context_length, extra={
            "streams": tir.TensorSpec((1, s, 9216)),
            "latent": tir.TensorSpec((1, s, 768)),
            "shared": tir.TensorSpec((1, s, 3072)),
        })
        graph, vals = make_graph(inputs)
        post = builder.stage(
            NemoChonkPostStage(ffn_prefix=BLOCKS[37].ffn_prefix or "", sequence_length=s, bits=bits),
            prefix="b37",
        )
        streams = graph.call(post, vals["streams"], vals["latent"], vals["shared"])
        dense38 = builder.stage(
            NemoChonkDenseBlockPrefill(
                attn_prefix=b38.attn_prefix,
                ffn_prefix=b38.ffn_prefix or "",
                sequence_length=s,
                bits=bits,
                layer_idx=int(b38.attn_prefix.split(".")[-1]),
            ),
            prefix="b38.block",
        )
        streams, conv38_out, state38_out = graph.call(
            dense38, streams, vals["conv_38"], vals["state_38"],
            vals["linear_mask"], vals["current_len"], vals["probe"], outputs=3,
        )
        dense39 = builder.stage(
            NemoChonkDenseBlockPrefill(
                attn_prefix=b39.attn_prefix,
                ffn_prefix=b39.ffn_prefix or "",
                sequence_length=s,
                bits=bits,
                layer_idx=int(b39.attn_prefix.split(".")[-1]),
            ),
            prefix="b39.block",
        )
        streams, conv39_out, state39_out = graph.call(
            dense39, streams, vals["conv_39"], vals["state_39"],
            vals["linear_mask"], vals["current_len"], vals["probe"], outputs=3,
        )
        head = builder.stage(NemoChonkHeadPrefill(sequence_length=s, bits=bits), prefix="head")
        logits, hidden = graph.call(head, streams, vals["current_len"], outputs=2)
        from .model import NemoChonkArgmax

        argmax_stage = builder.stage(NemoChonkArgmax(), prefix="argmax")
        argmax = graph.call(argmax_stage, logits)
        outputs = {
            "logits": tir.TensorSpec((1, 1, 262144)),
            "argmax": tir.TensorSpec((1, 1, 1), "int32"),
            "hidden": tir.TensorSpec((1, s, 3072)),
            "conv_38": tir.TensorSpec((1, 16896, 4)),
            "conv_39": tir.TensorSpec((1, 16896, 4)),
        }
        out_values = {
            "logits": logits,
            "argmax": argmax,
            "hidden": hidden,
            "conv_38": conv38_out,
            "conv_39": conv39_out,
        }
        _add_prefill_saved_outputs(outputs, out_values, vals, context_length=context_length)
        outputs["save_state_38"] = tir.TensorSpec((1, 24, 128, 64))
        out_values["save_state_38"] = state38_out
        outputs["save_state_39"] = tir.TensorSpec((1, 24, 128, 64))
        out_values["save_state_39"] = state39_out
        return _finish_prefill_graph(builder, graph, name, inputs, outputs, out_values, sequence_length=s)
    raise KeyError(key)
