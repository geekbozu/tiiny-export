"""Small-bucket target verification graphs for MTP speculative decoding.

The target verification bucket uses read-only GDP recurrent/conv states and
returns new states explicitly, so a partial accept can rerun the accepted
prefix from the original state without host snapshots. DSA caches remain
persistent in-place buffers; slots beyond the accepted prefix are ignored.
"""

from __future__ import annotations

import numpy as np
import tiiny_ir as tir

from tiiny_craft import (
    CheckpointBinding,
    DynamicSlice,
    OneHot,
    Tensor,
    add,
    cast,
    concat,
    div,
    less_equal,
    mul,
    nn,
    reduce_sum,
    reshape,
    sigmoid,
    silu,
    softplus,
    transpose,
)
from tiiny_craft.ops.indexing import GatherElements
from tiiny_craft.ops.tensor import Slice
from tiiny_export.exporters.common.craft.graph import GraphBuilder

from ..layout import BLOCKS, DFLASH_TAP_BLOCKS, VERIFY_SEQUENCE_LENGTH
from .model import (
    NemoChonkArgmax,
    NemoChonkAttentionOnlyBlock,
    NemoChonkDenseBlock,
    NemoChonkDenseDSAAttention,
    NemoChonkDenseDSAAttentionVerifyFull,
    NemoChonkDepthwiseConvTail,
    NemoChonkGDPAttention,
    NemoChonkMoEPost,
    NemoChonkMoEPre,
    NemoChonkMTPFront,
    NemoChonkNativeMoE,
    NemoChonkResidualReader,
    NemoChonkRouteWeights,
    NemoChonkSparseDSAAttention,
)
from .prefill import (
    NemoChonkDenseDSAAttentionPrefill,
    NemoChonkPostStage,
    _ArrayConstant,
)


class NemoChonkDenseDSAAttentionVerify(NemoChonkDenseDSAAttention):
    """Verify-bucket DSA attention with per-row causal value cache masking.

    Batch causal attention is affected on XH2 by G32E8 shared exponents along the
    token/value axis: future draft values in a 64-token pack group change the
    quantized values of earlier rows even when masked by attention. Masking each
    row's future cache slots to zero and issuing FlashAttention at the sequential
    decode query length gives each row the exact cache state and query geometry
    that single-token decode sees.
    """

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
        self,
        hidden: Tensor,
        key_cache: Tensor,
        value_cache: Tensor,
        past_len: Tensor,
        current_len: Tensor,
        one: Tensor,
        slot_index: Tensor,
    ) -> Tensor:
        s = self.sequence_length
        keys_in = []
        values_in = []
        queries = []
        for row in range(s):
            hidden_row = Slice(1, row, row + 1)(hidden)
            keys_in.append(reshape(self.wk(hidden_row), (1, 1, 1, self.head_dim)))
            values_in.append(reshape(self.wv(hidden_row), (1, 1, 1, self.head_dim)))
            queries.append(
                transpose(reshape(self.wq(hidden_row), (1, 1, self.heads, self.head_dim)), (0, 2, 1, 3)
                )
            )
        keys = self.cache(concat(tuple(keys_in), 2), key_cache, valid_length=past_len, current_length=current_len)
        values = self.cache(
            concat(tuple(values_in), 2), value_cache, valid_length=past_len, current_length=current_len
        )
        rows = []
        for row in range(s):
            limit = add(past_len, row)
            mask = cast(less_equal(slot_index, limit), "float16")
            attended = self.attention(
                queries[row],
                mul(keys, mask),
                mul(values, mask),
                past_seq_length=limit,
                current_input_length=one,
            )
            rows.append(self.wo(reshape(transpose(attended, (0, 2, 1, 3)), (1, 1, self.width))))
        return concat(tuple(rows), 1)


class NemoChonkDSAMoEPreVerify(NemoChonkMoEPre):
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
    ) -> None:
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
            self.mixer = NemoChonkDenseDSAAttentionVerifyFull(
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


class NemoChonkDSAMoEPreVerifyTap(NemoChonkDSAMoEPreVerify):
    """Verify block that also exposes its pre-attention hidden as a DFlash tap."""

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


class NemoChonkMoEMul(nn.Module):
    """Single MoeBlock invocation with the required consuming mul for HMCC."""

    def __init__(self, *, prefix: str, expert_ids: tuple[int, ...], bits: int = 4, top_k: int = 10) -> None:
        self.moe = NemoChonkNativeMoE(prefix=prefix, expert_ids=expert_ids, bits=bits, top_k=top_k)

    def forward(self, hidden: Tensor, probabilities: Tensor) -> Tensor:
        return mul(self.moe(hidden, probabilities), 2.0)

class NemoChonkRouteProbabilities(nn.Module):
    """Dense per-token top-k routing probabilities (row-clean on XH2)."""

    def __init__(
        self, *, num_experts: int = 512, top_k: int = 10, routed_scale: float = 3.16, sequence_length: int = 4
    ) -> None:
        self.num_experts = num_experts
        self.top_k = top_k
        self.routed_scale = routed_scale
        self.sequence_length = sequence_length
        self.gather = GatherElements(dim=-1)
        self.one_hot = OneHot(num_classes=num_experts, axis=-1, dtype="float16")

    def forward(self, scores: Tensor, indices: Tensor) -> Tensor:
        gathered = self.gather(scores, indices)
        denom = reduce_sum(gathered, dim=-1, keepdim=True)
        weights = mul(div(gathered, denom), self.routed_scale)
        flat_indices = reshape(indices, (1, self.sequence_length * self.top_k))
        mask = self.one_hot(flat_indices)
        flat_weights = reshape(weights, (1, self.sequence_length * self.top_k, 1))
        weighted = reshape(mul(mask, flat_weights), (1, self.sequence_length, self.top_k, self.num_experts))
        return reduce_sum(weighted, dim=2)


class NemoChonkGDPAttentionVerify(NemoChonkGDPAttention):
    """Batch non-recurrent GDP work across verify rows; scan stays per row."""

    def __init__(self, layer_idx: int, *, sequence_length: int, bits: int = 4, prefix: str | None = None) -> None:
        super().__init__(layer_idx, bits=bits, prefix=prefix)
        self.sequence_length = sequence_length
        self.conv1d = NemoChonkDepthwiseConvTail(layer_idx, self.conv_width, sequence_length=sequence_length)
        self.token_slices = tuple(Slice(1, index, index + 1) for index in range(sequence_length))

    def forward(
        self, hidden: Tensor, conv: Tensor, state: Tensor, linear_mask: Tensor, valid_len: Tensor
    ) -> tuple[Tensor, ...]:
        s = self.sequence_length
        h = self.heads
        dk = self.key_dim
        dv = self.value_dim
        nh = self.num_householder
        qkv = concat((self.wq(hidden), self.wk(hidden), self.wv(hidden)), 2)
        mixed = transpose(qkv, (0, 2, 1))
        cache_input = concat((conv, mixed), 2)
        conv_out = DynamicSlice(valid_length=4, axes=2)(cache_input, valid_len)
        convolved = mul(silu(self.conv1d(cache_input)), reshape(linear_mask, (1, 1, s)))
        mixed = transpose(convolved, (0, 2, 1))
        q_all = transpose(
            mul(self.norm_l2(reshape(self.q_slice(mixed), (1, s, h, dk))), self.query_scale),
            (0, 2, 1, 3),
        )
        k_all = self.norm_l2(reshape(self.k_slice(mixed), (1, s, h, nh, dk)))
        v_all = reshape(self.v_slice(mixed), (1, s, h, nh, dv))
        beta_rows = []
        log_decay_rows = []
        neg_exp_a = self.neg_exp_A.value()
        dt_bias = self.dt_bias.value()
        for row, token_slice in enumerate(self.token_slices):
            hidden_row = token_slice(hidden)
            mask_row = Slice(1, row, row + 1)(linear_mask)
            beta_rows.append(
                mul(
                    sigmoid(reshape(self.w_beta(hidden_row), (1, 1, h, nh))),
                    reshape(mask_row, (1, 1, 1, 1)),
                )
            )
            # Match single-token decode geometry: batched small HMFP projections
            # select a different compiler layout and drift by one FP16 ULP.
            decay_row = self.w_decay(hidden_row)
            log_decay_row = mul(
                mul(-1.0, mul(neg_exp_a, softplus(add(decay_row, dt_bias)))),
                reshape(mask_row, (1, 1, 1)),
            )
            log_decay_rows.append(reshape(log_decay_row, (1, h, 1)))
        gate_all = reshape(self.wo_gate(hidden), (1, s, h, dv))

        cores = []
        conv_states = []
        state_states = []
        current_state = state
        for token_index, token_slice in enumerate(self.token_slices):
            del token_slice
            q_t = Slice(2, token_index, token_index + 1)(q_all)
            k_t = Slice(1, token_index, token_index + 1)(k_all)
            v_t = Slice(1, token_index, token_index + 1)(v_all)
            beta_t = beta_rows[token_index]
            log_decay_t = log_decay_rows[token_index]
            for index in range(nh):
                update_key = reshape(Slice(3, index, index + 1)(k_t), (1, h, 1, dk))
                update_value = reshape(Slice(3, index, index + 1)(v_t), (1, h, 1, dv))
                update_beta = reshape(Slice(3, index, index + 1)(beta_t), (1, h, 1))
                step_decay = log_decay_t if index == 0 else mul(log_decay_t, 0.0)
                current_state = self.recurrent_scan(
                    q_t, update_key, update_value, step_decay, update_beta, current_state
                )
            core = reduce_sum(mul(current_state, reshape(q_t, (1, h, dk, 1))), dim=2, keepdim=True)
            cores.append(transpose(core, (0, 2, 1, 3)))
            conv_states.append(Slice(2, token_index + 1, token_index + 5)(cache_input))
            state_states.append(current_state)
        core_all = concat(tuple(cores), dim=1)
        core_all = mul(core_all, silu(gate_all))
        core_all = self.o_norm(core_all)
        output = self.wo(reshape(core_all, (1, s, self.output_width)))
        return (
            output,
            conv_out,
            current_state,
            *(item for index in range(s - 1) for item in (conv_states[index], state_states[index])),
        )

class NemoChonkDenseBlockVerify(NemoChonkDenseBlock):
    def __init__(self, *, attn_prefix: str, ffn_prefix: str, sequence_length: int, bits: int = 4, layer_idx: int = 0):
        super().__init__(
            attn_prefix=attn_prefix,
            ffn_prefix=ffn_prefix,
            sequence_length=sequence_length,
            bits=bits,
            layer_idx=layer_idx,
        )
        self.mixer = NemoChonkGDPAttentionVerify(
            layer_idx, sequence_length=sequence_length, bits=bits, prefix=f"{attn_prefix}.attention"
        )

    def forward(
        self, streams: Tensor, conv: Tensor, state: Tensor, linear_mask: Tensor, valid_len: Tensor
    ) -> tuple[Tensor, ...]:
        mixer_in = self.input_norm(self.attention_connection.read(streams))
        mixer = self.mixer(mixer_in, conv, state, linear_mask, valid_len)
        after_attn = self.attention_connection.write(streams, mixer[0])
        ffn_out = self.dense_ffn(self.ffn_norm(self.ffn_connection.read(after_attn)))
        return (self.ffn_connection.write(after_attn, ffn_out), *mixer[1:])


class NemoChonkAttentionOnlyBlockVerify(NemoChonkAttentionOnlyBlock):
    def __init__(self, *, attn_prefix: str, sequence_length: int, bits: int = 4, layer_idx: int = 0):
        super().__init__(attn_prefix=attn_prefix, sequence_length=sequence_length, bits=bits, layer_idx=layer_idx)
        self.mixer = NemoChonkGDPAttentionVerify(
            layer_idx, sequence_length=sequence_length, bits=bits, prefix=f"{attn_prefix}.attention"
        )

    def forward(
        self, streams: Tensor, conv: Tensor, state: Tensor, linear_mask: Tensor, valid_len: Tensor
    ) -> tuple[Tensor, ...]:
        mixer_in = self.input_norm(self.attention_connection.read(streams))
        mixer = self.mixer(mixer_in, conv, state, linear_mask, valid_len)
        return (self.attention_connection.write(streams, mixer[0]), *mixer[1:])


class NemoChonkGDPMoEPreVerify(NemoChonkMoEPre):
    def __init__(self, *, attn_prefix: str, ffn_prefix: str, sequence_length: int, bits: int = 4, layer_idx: int = 0):
        super().__init__(
            attention_kind="gdp",
            attn_prefix=attn_prefix,
            ffn_prefix=ffn_prefix,
            sequence_length=sequence_length,
            bits=bits,
            layer_idx=layer_idx,
        )
        self.mixer = NemoChonkGDPAttentionVerify(
            layer_idx, sequence_length=sequence_length, bits=bits, prefix=f"{attn_prefix}.attention"
        )

    def forward(
        self, streams: Tensor, conv: Tensor, state: Tensor, linear_mask: Tensor, valid_len: Tensor
    ) -> tuple[Tensor, ...]:
        mixer_in = self.input_norm(self.attention_connection.read(streams))
        mixer = self.mixer(mixer_in, conv, state, linear_mask, valid_len)
        after_attn = self.attention_connection.write(streams, mixer[0])
        ffn_in = self.ffn_norm(self.ffn_connection.read(after_attn))
        shortcut = self.shortcut_norm(self.shortcut_reader.read(streams))
        scores, indices = self.router(shortcut)
        latent = self.routed_down(shortcut)
        shared = self.shared(ffn_in)
        return (after_attn, latent, shared, scores, indices, *mixer[1:])


class NemoChonkHeadVerify(nn.Module):
    """Normed wide-residual readout; LM head and argmax run per row in the graph."""

    def __init__(self, *, sequence_length: int, bits: int = 4) -> None:
        del bits
        self.sequence_length = sequence_length
        self.readout = NemoChonkResidualReader(
            sequence_length=sequence_length,
            read_logit_key="wide_residual_readout.read_logit",
        )
        self.norm = nn.RMSNorm(3072, eps=1e-5)
        self.set_checkpoint_bindings(
            {"norm.weight": CheckpointBinding("norm.weight", absolute=True)}
        )

    def forward(self, streams: Tensor) -> Tensor:
        return self.norm(self.readout.read(streams))


class NemoChonkLMHeadVerify(nn.Module):
    """Untied LM head shared by the per-row verify argmax calls."""

    def __init__(self, *, bits: int = 4) -> None:
        self.lm_head = nn.SSFPLinear(3072, 262144, bits=8, bias=False)
        self.set_checkpoint_bindings(
            {"lm_head.weight": CheckpointBinding("output.weight", absolute=True)}
        )

    def forward(self, hidden: Tensor) -> Tensor:
        return self.lm_head(hidden)


class NemoChonkHiddenRow(nn.Module):
    def __init__(self, *, row: int) -> None:
        self.row = row

    def forward(self, hidden: Tensor) -> Tensor:
        return Slice(1, self.row, self.row + 1)(hidden)


def _verify_inputs(*, s: int, context_length: int = 1024, gdp_blocks=(), dsa_blocks=(), extra=None):
    inputs = {
        "streams": tir.TensorSpec((1, s, 9216)),
        "current_len": tir.TensorSpec((1,), "int32"),
        "linear_mask": tir.TensorSpec((1, s)),
    }
    if dsa_blocks:
        inputs["past_len"] = tir.TensorSpec((1,), "int32")
    for index in gdp_blocks:
        inputs[f"conv_{index}"] = tir.TensorSpec((1, 16896, 4))
        inputs[f"state_{index}"] = tir.TensorSpec((1, 24, 128, 64))
    for index in dsa_blocks:
        inputs[f"key_cache_{index}"] = tir.TensorSpec((1, 1, context_length, 256))
        inputs[f"value_cache_{index}"] = tir.TensorSpec((1, 1, context_length, 256))
        inputs[f"indexer_key_cache_{index}"] = tir.TensorSpec((1, 1, context_length, 128))
    if extra:
        inputs.update(extra)
    return inputs


def _register_constants(builder, context_length: int = 1024):
    registry = builder.bindings.registry
    registry.register_constant(
        "nemochonk.one_i32", shape=(1,), dtype="int32", builder=_ArrayConstant(np.array([1], dtype=np.int32))
    )


def _add_gdp_output_specs(outputs: dict[str, tir.TensorSpec], index: int, s: int) -> None:
    outputs[f"out_conv_{index}"] = tir.TensorSpec((1, 16896, 4))
    outputs[f"out_state_{index}"] = tir.TensorSpec((1, 24, 128, 64))
    for k in range(s - 1):
        outputs[f"out_conv{k}_{index}"] = tir.TensorSpec((1, 16896, 4))
        outputs[f"out_state{k}_{index}"] = tir.TensorSpec((1, 24, 128, 64))


def _add_gdp_output_values(
    out_values: dict[str, Tensor], results: tuple[Tensor, ...], index: int, s: int
) -> None:
    # results = [final conv, final state, token0 conv/state, token1 conv/state, ...]
    out_values[f"out_conv_{index}"] = results[0]
    out_values[f"out_state_{index}"] = results[1]
    for k in range(s - 1):
        out_values[f"out_conv{k}_{index}"] = results[2 + 2 * k]
        out_values[f"out_state{k}_{index}"] = results[3 + 2 * k]


def _concat_rows_module(row_count: int) -> nn.Module:
    names = tuple(f"row{index}" for index in range(row_count))
    parameters = ", ".join(f"{name}: Tensor" for name in names)
    arguments = ", ".join(names)
    namespace = {"Tensor": Tensor, "concat": concat}
    exec(
        f"def forward(self, {parameters}) -> Tensor:\n    return concat(({arguments}), 1)\n",
        namespace,
    )
    return type(f"NemoChonkConcatRows{row_count}", (nn.Module,), {"forward": namespace["forward"]})()


def build_prefix_verify_graph(
    *,
    bits: int = 4,
    context_length: int = 262144,
    sequence_length: int = VERIFY_SEQUENCE_LENGTH,
    block_start: int = 0,
    block_count: int = 33,
    sparse: bool = False,
    scan_length: int | None = None,
    name: str,
):
    s = sequence_length
    indices = tuple(range(block_start, block_start + block_count))
    gdp_blocks = tuple(index for index in indices if BLOCKS[index].attention == "gdp")
    dsa_blocks = tuple(index for index in indices if BLOCKS[index].attention == "dsa")
    inputs = _verify_inputs(s=s, context_length=context_length, gdp_blocks=gdp_blocks, dsa_blocks=dsa_blocks)
    builder = GraphBuilder(bits, apply_port_names=True)
    graph = tir.GraphBuilder(inputs)
    vals = dict(zip(inputs, graph.inputs, strict=True))
    outputs = {"streams": tir.TensorSpec((1, s, 9216))}
    for index in gdp_blocks:
        _add_gdp_output_specs(outputs, index, s)
    out_values = {}
    streams = vals["streams"]
    cache_samples: dict[str, tir.Tensor] = {}
    for index in indices:
        block = BLOCKS[index]
        bkey = f"b{index:02d}"
        if block.ffn_kind == "moe":
            if block.attention == "gdp":
                pre_stage = builder.stage(
                    NemoChonkGDPMoEPreVerify(
                        attn_prefix=block.attn_prefix,
                        ffn_prefix=block.ffn_prefix or "",
                        sequence_length=s,
                        bits=bits,
                        layer_idx=int(block.attn_prefix.split(".")[-1]),
                    ),
                    prefix=f"{bkey}.pre",
                )
                result = graph.call(
                    pre_stage,
                    streams,
                    vals[f"conv_{index}"],
                    vals[f"state_{index}"],
                    vals["linear_mask"],
                    vals["current_len"],
                    outputs=5 + 2 * s,
                )
                after, latent, shared, scores, indices = result[:5]
                _add_gdp_output_values(out_values, result[5:], index, s)
            else:
                tap_slot = DFLASH_TAP_BLOCKS.index(index) if index in DFLASH_TAP_BLOCKS else None
                pre_cls = NemoChonkDSAMoEPreVerifyTap if tap_slot is not None else NemoChonkDSAMoEPreVerify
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
            prob_stage = builder.stage(
                NemoChonkRouteProbabilities(num_experts=512, top_k=10, sequence_length=s),
                prefix=f"{bkey}.route",
            )
            probabilities = graph.call(prob_stage, scores, indices)
            moe_stage = builder.stage(
                NemoChonkMoEMul(prefix=block.ffn_prefix or "", expert_ids=tuple(range(512)), bits=bits, top_k=10),
                prefix=f"{bkey}.moe",
            )
            routed = graph.call(moe_stage, latent, probabilities)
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
                NemoChonkDenseBlockVerify(
                    attn_prefix=block.attn_prefix,
                    ffn_prefix=block.ffn_prefix or "",
                    sequence_length=s,
                    bits=bits,
                    layer_idx=int(block.attn_prefix.split(".")[-1]),
                ),
                prefix=f"{bkey}.block",
            )
            result = graph.call(
                stage, streams, vals[f"conv_{index}"], vals[f"state_{index}"],
                vals["linear_mask"], vals["current_len"], outputs=1 + 2 * s,
            )
            streams = result[0]
            _add_gdp_output_values(out_values, result[1:], index, s)
        else:
            stage = builder.stage(
                NemoChonkAttentionOnlyBlockVerify(
                    attn_prefix=block.attn_prefix,
                    sequence_length=s,
                    bits=bits,
                    layer_idx=int(block.attn_prefix.split(".")[-1]),
                ),
                prefix=f"{bkey}.block",
            )
            result = graph.call(
                stage, streams, vals[f"conv_{index}"], vals[f"state_{index}"],
                vals["linear_mask"], vals["current_len"], outputs=1 + 2 * s,
            )
            streams = result[0]
            _add_gdp_output_values(out_values, result[1:], index, s)
    out_values["streams"] = streams
    for name, value in cache_samples.items():
        outputs[name] = tir.TensorSpec((1, 1, 1, 128))
        out_values[name] = value
    _register_constants(builder, context_length)
    return builder.finish(name, "llm", graph.build({k: out_values[k] for k in outputs}), inputs, outputs)


def _verify_pre_outputs(s: int):
    return {
        "streams": tir.TensorSpec((1, s, 9216)),
        "latent": tir.TensorSpec((1, s, 768)),
        "shared": tir.TensorSpec((1, s, 3072)),
        "indices": tir.TensorSpec((1, s, 10), "int32"),
        "weights": tir.TensorSpec((1, s, 10)),
    }


def _add_verify_pre(
    graph,
    builder,
    vals,
    streams,
    block,
    *,
    index,
    s,
    bits,
    context_length,
    sparse: bool = False,
    scan_length: int | None = None,
):
    if block.attention == "gdp":
        stage = builder.stage(
            NemoChonkGDPMoEPreVerify(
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
        result = graph.call(
            stage, streams, conv_in, state_in, vals["linear_mask"], vals["current_len"], outputs=5 + 2 * s
        )
        route = builder.stage(NemoChonkRouteWeights(), prefix=f"b{index:02d}.route")
        weights = graph.call(route, result[3], result[4])
        return result[0], result[1], result[2], result[4], weights, tuple(result[5:]), None
    stage = builder.stage(
        NemoChonkDSAMoEPreVerify(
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
    key_in = vals["key_cache"] if "key_cache" in vals else vals[f"key_cache_{index}"]
    value_in = vals["value_cache"] if "value_cache" in vals else vals[f"value_cache_{index}"]
    indexer_in = (
        vals["indexer_key_cache"] if "indexer_key_cache" in vals else vals[f"indexer_key_cache_{index}"]
    )
    after, latent, shared, scores, indices, cache_sample = graph.call(
        stage, streams, key_in, value_in, indexer_in, vals["past_len"], vals["current_len"], outputs=6
    )
    route = builder.stage(NemoChonkRouteWeights(), prefix=f"b{index:02d}.route")
    weights = graph.call(route, scores, indices)
    return after, latent, shared, indices, weights, (), cache_sample


def build_tail_verify_graph(
    key: str,
    *,
    bits: int = 4,
    context_length: int = 262144,
    resident: int = 448,
    sequence_length: int = VERIFY_SEQUENCE_LENGTH,
    sparse: bool = False,
    scan_length: int | None = None,
    name: str,
):
    s = sequence_length
    builder = GraphBuilder(bits)

    def make(inputs):
        graph = tir.GraphBuilder(inputs)
        return graph, dict(zip(inputs, graph.inputs, strict=True))

    def finish(graph, inputs, outputs, values):
        _register_constants(builder, context_length)
        return builder.finish(name, "llm", graph.build({k: values[k] for k in outputs}), inputs, outputs)

    if key == "vt33_pre":
        inputs = _verify_inputs(s=s, context_length=context_length, gdp_blocks=(33,))
        graph, vals = make(inputs)
        after, latent, shared, indices, weights, state_tail, _cache_sample = _add_verify_pre(
            graph, builder, vals, vals["streams"], BLOCKS[33],
            index=33, s=s, bits=bits, context_length=context_length, sparse=sparse,
            scan_length=scan_length,
        )
        outputs = _verify_pre_outputs(s)
        _add_gdp_output_specs(outputs, 33, s)
        values = {"streams": after, "latent": latent, "shared": shared, "indices": indices, "weights": weights}
        _add_gdp_output_values(values, state_tail, 33, s)
        return finish(graph, inputs, outputs, values)
    if key == "vt33_post_34_pre":
        inputs = _verify_inputs(s=s, context_length=context_length, gdp_blocks=(34,), extra={
            "streams": tir.TensorSpec((1, s, 9216)),
            "latent": tir.TensorSpec((1, s, 768)),
            "shared": tir.TensorSpec((1, s, 3072)),
        })
        graph, vals = make(inputs)
        post = builder.stage(
            NemoChonkPostStage(ffn_prefix=BLOCKS[33].ffn_prefix or "", sequence_length=s, bits=bits),
            prefix="b33",
        )
        streams = graph.call(post, vals["streams"], vals["latent"], vals["shared"])
        after, latent, shared, indices, weights, state_tail, _cache_sample = _add_verify_pre(
            graph, builder, vals, streams, BLOCKS[34],
            index=34, s=s, bits=bits, context_length=context_length, sparse=sparse,
            scan_length=scan_length,
        )
        outputs = _verify_pre_outputs(s)
        _add_gdp_output_specs(outputs, 34, s)
        values = {"streams": after, "latent": latent, "shared": shared, "indices": indices, "weights": weights}
        _add_gdp_output_values(values, state_tail, 34, s)
        return finish(graph, inputs, outputs, values)
    if key == "vt34_post_35_36_pre":
        b35, b36 = BLOCKS[35], BLOCKS[36]
        inputs = _verify_inputs(s=s, context_length=context_length, gdp_blocks=(35,), dsa_blocks=(36,), extra={
            "streams": tir.TensorSpec((1, s, 9216)),
            "latent": tir.TensorSpec((1, s, 768)),
            "shared": tir.TensorSpec((1, s, 3072)),
        })
        graph, vals = make(inputs)
        post = builder.stage(
            NemoChonkPostStage(ffn_prefix=BLOCKS[34].ffn_prefix or "", sequence_length=s, bits=bits),
            prefix="b34",
        )
        streams = graph.call(post, vals["streams"], vals["latent"], vals["shared"])
        block35 = builder.stage(
            NemoChonkAttentionOnlyBlockVerify(
                attn_prefix=b35.attn_prefix, sequence_length=s, bits=bits,
                layer_idx=int(b35.attn_prefix.split(".")[-1]),
            ),
            prefix="b35.block",
        )
        result35 = graph.call(
            block35, streams, vals["conv_35"], vals["state_35"],
            vals["linear_mask"], vals["current_len"], outputs=1 + 2 * s,
        )
        streams = result35[0]
        state_tail35 = tuple(result35[1:])
        stage36 = builder.stage(
            NemoChonkDSAMoEPreVerify(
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
        outputs = _verify_pre_outputs(s)
        outputs["cache_sample"] = tir.TensorSpec((1, 1, 1, 128))
        _add_gdp_output_specs(outputs, 35, s)
        values = {
            "streams": after,
            "latent": latent,
            "shared": shared,
            "indices": indices,
            "weights": weights,
            "cache_sample": cache_sample36,
        }
        _add_gdp_output_values(values, state_tail35, 35, s)
        return finish(graph, inputs, outputs, values)
    if key == "vt36_post_37_pre":
        inputs = _verify_inputs(s=s, context_length=context_length, gdp_blocks=(37,), extra={
            "streams": tir.TensorSpec((1, s, 9216)),
            "latent": tir.TensorSpec((1, s, 768)),
            "shared": tir.TensorSpec((1, s, 3072)),
        })
        graph, vals = make(inputs)
        post = builder.stage(
            NemoChonkPostStage(ffn_prefix=BLOCKS[36].ffn_prefix or "", sequence_length=s, bits=bits),
            prefix="b36",
        )
        streams = graph.call(post, vals["streams"], vals["latent"], vals["shared"])
        after, latent, shared, indices, weights, state_tail, _cache_sample = _add_verify_pre(
            graph, builder, vals, streams, BLOCKS[37],
            index=37, s=s, bits=bits, context_length=context_length, sparse=sparse,
            scan_length=scan_length,
        )
        outputs = _verify_pre_outputs(s)
        _add_gdp_output_specs(outputs, 37, s)
        values = {"streams": after, "latent": latent, "shared": shared, "indices": indices, "weights": weights}
        _add_gdp_output_values(values, state_tail, 37, s)
        return finish(graph, inputs, outputs, values)
    if key == "vt37_post_38_39_head":
        b38, b39 = BLOCKS[38], BLOCKS[39]
        inputs = _verify_inputs(s=s, context_length=context_length, gdp_blocks=(38, 39), extra={
            "streams": tir.TensorSpec((1, s, 9216)),
            "latent": tir.TensorSpec((1, s, 768)),
            "shared": tir.TensorSpec((1, s, 3072)),
        })
        graph, vals = make(inputs)
        post = builder.stage(
            NemoChonkPostStage(ffn_prefix=BLOCKS[37].ffn_prefix or "", sequence_length=s, bits=bits),
            prefix="b37",
        )
        streams = graph.call(post, vals["streams"], vals["latent"], vals["shared"])
        block38 = builder.stage(
            NemoChonkDenseBlockVerify(
                attn_prefix=b38.attn_prefix, ffn_prefix=b38.ffn_prefix or "",
                sequence_length=s, bits=bits, layer_idx=int(b38.attn_prefix.split(".")[-1]),
            ),
            prefix="b38.block",
        )
        result38 = graph.call(
            block38, streams, vals["conv_38"], vals["state_38"],
            vals["linear_mask"], vals["current_len"], outputs=1 + 2 * s,
        )
        streams = result38[0]
        state_tail38 = tuple(result38[1:])
        block39 = builder.stage(
            NemoChonkDenseBlockVerify(
                attn_prefix=b39.attn_prefix, ffn_prefix=b39.ffn_prefix or "",
                sequence_length=s, bits=bits, layer_idx=int(b39.attn_prefix.split(".")[-1]),
            ),
            prefix="b39.block",
        )
        result39 = graph.call(
            block39, streams, vals["conv_39"], vals["state_39"],
            vals["linear_mask"], vals["current_len"], outputs=1 + 2 * s,
        )
        streams = result39[0]
        state_tail39 = tuple(result39[1:])
        head = builder.stage(NemoChonkHeadVerify(sequence_length=s, bits=bits), prefix="head")
        hidden = graph.call(head, streams)
        lm_head = builder.stage(NemoChonkLMHeadVerify(bits=bits), prefix="head.lm")
        argmax_stage = builder.stage(NemoChonkArgmax(), prefix="argmax")
        logits = graph.call(lm_head, hidden)
        argmax_rows = []
        for row in range(s):
            row_stage = builder.stage(NemoChonkHiddenRow(row=row), prefix=f"head.row{row}")
            logits_row = graph.call(row_stage, logits)
            argmax_rows.append(graph.call(argmax_stage, logits_row))
        argmax = graph.call(builder.stage(_concat_rows_module(s), prefix="argmax.cat"), *argmax_rows)
        outputs = {
            "argmax": tir.TensorSpec((1, s, 1), "int32"),
            "hidden": tir.TensorSpec((1, s, 3072)),
        }
        _add_gdp_output_specs(outputs, 38, s)
        _add_gdp_output_specs(outputs, 39, s)
        values = {"argmax": argmax, "hidden": hidden}
        _add_gdp_output_values(values, state_tail38, 38, s)
        _add_gdp_output_values(values, state_tail39, 39, s)
        return finish(graph, inputs, outputs, values)
    raise KeyError(key)


class NemoChonkMTPPrime(nn.Module):
    """Batched MTP prompt priming: front projection and dense causal attention."""

    def __init__(self, *, bits: int = 4, context_length: int = 1024, sequence_length: int = 128) -> None:
        self.front = NemoChonkMTPFront(bits=bits)
        self.attention_norm = nn.RMSNorm(3072, eps=1e-5)
        self.attention = NemoChonkDenseDSAAttentionPrefill(
            0,
            bits=bits,
            sequence_length=sequence_length,
            context_length=context_length,
            prefix="mtp_layers.0.attention",
        )
        self.set_checkpoint_bindings(
            {"attention_norm.weight": CheckpointBinding("mtp_layers.0.attention_norm.weight", absolute=True)}
        )

    def forward(
        self,
        inputs_embeds: Tensor,
        target_hidden: Tensor,
        key_cache: Tensor,
        value_cache: Tensor,
        past_len: Tensor,
        current_len: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        projected = self.front(inputs_embeds, target_hidden)
        output = self.attention(
            self.attention_norm(projected),
            key_cache,
            value_cache,
            past_len,
            current_len,
        )
        return output, key_cache, value_cache


def build_mtp_prime_graph(
    *, bits: int = 4, context_length: int = 1024, sequence_length: int = 128, name: str
):
    s = sequence_length
    inputs = {
        "inputs_embeds": tir.TensorSpec((1, s, 3072)),
        "target_hidden": tir.TensorSpec((1, s, 3072)),
        "key_cache": tir.TensorSpec((1, 1, context_length, 256)),
        "value_cache": tir.TensorSpec((1, 1, context_length, 256)),
        "past_len": tir.TensorSpec((1,), "int32"),
        "current_len": tir.TensorSpec((1,), "int32"),
    }
    builder = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)
    vals = dict(zip(inputs, graph.inputs, strict=True))
    stage = builder.stage(
        NemoChonkMTPPrime(bits=bits, context_length=context_length, sequence_length=s),
        prefix="mtp",
    )
    output, save_key, save_value = graph.call(
        stage,
        vals["inputs_embeds"],
        vals["target_hidden"],
        vals["key_cache"],
        vals["value_cache"],
        vals["past_len"],
        vals["current_len"],
        outputs=3,
    )
    outputs = {
        "output": tir.TensorSpec((1, s, 3072)),
        "save_key_cache": tir.TensorSpec((1, 1, context_length, 256)),
        "save_value_cache": tir.TensorSpec((1, 1, context_length, 256)),
    }
    values = {"output": output, "save_key_cache": save_key, "save_value_cache": save_value}
    _register_constants(builder, context_length)
    return builder.finish(name, "llm", graph.build({k: values[k] for k in outputs}), inputs, outputs)
