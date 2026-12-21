"""Explicit Craft graph boundaries for NemoChonk."""

from __future__ import annotations

import tiiny_ir as tir

from tiiny_export.exporters.common.craft.graph import ComponentGraph, GraphBuilder
from tiiny_export.exporters.llm.nemochonk.craft.model import (
    GDPCachePorts,
    NemoChonkDenseBlockProbe,
    NemoChonkDenseDSAAttention,
    NemoChonkDenseDSAAttentionFull,
    NemoChonkDenseDSAAttentionVerifyFull,
    NemoChonkDSAAttention,
    NemoChonkDSAMoEBlockProbe,
    NemoChonkExpert,
    NemoChonkGDPAttention,
    NemoChonkHead,
    NemoChonkMoEProbe,
    NemoChonkMTPProbe,
    NemoChonkSparseDSAAttention,
    NemoChonkVisionBlock,
    NemoChonkVisionPatchEmbed,
    NemoChonkVisionPost,
)


def build_expert_graph(
    expert: NemoChonkExpert,
    *,
    sequence_length: int = 1,
    bits: int = 4,
    name: str | None = None,
) -> ComponentGraph:
    """Build a single-expert probe with the production checkpoint binding contract."""
    if sequence_length < 1:
        raise ValueError("expert sequence length must be positive")
    inputs = {"hidden": tir.TensorSpec((1, sequence_length, 768))}
    builder = GraphBuilder(bits)
    stage = builder.stage(expert, prefix=name or "")
    graph = tir.GraphBuilder(inputs)
    output = graph.call(stage, *graph.inputs)
    outputs = {"output": tir.TensorSpec((1, sequence_length, 768))}
    graph_name = name or f"expert_{sequence_length}"
    return builder.finish(graph_name, "llm", graph.build({"output": output}), inputs, outputs)


def build_gdp_decode_graph(*, layer_idx: int = 0, bits: int = 4, name: str | None = None) -> ComponentGraph:
    """Build one real-shape GDP decode step with explicit convolution and FP16 recurrent state."""
    inputs = {
        "hidden": tir.TensorSpec((1, 1, 3072)),
        "current": tir.TensorSpec((1,), "int32"),
    }
    ports = GDPCachePorts(
        conv=tir.TensorSpec((1, 16896, 4)),
        state=tir.TensorSpec((1, 24, 128, 64)),
    )
    builder = GraphBuilder(bits)
    stage = builder.stage(NemoChonkGDPAttention(layer_idx, bits=bits), layer_ports=ports, prefix=name or "")
    graph = tir.GraphBuilder(inputs)
    hidden, current = graph.inputs
    output, conv, state = graph.call(stage, hidden, current, outputs=3)
    outputs = {
        "output": tir.TensorSpec((1, 1, 3072)),
        "conv": tir.TensorSpec((1, 16896, 4)),
        "state": tir.TensorSpec((1, 24, 128, 64)),
    }
    graph_name = name or f"gdp_decode_{layer_idx}"
    program = graph.build({"output": output, "conv": conv, "state": state})
    return builder.finish(graph_name, "llm", program, inputs, outputs)


def build_dsa_decode_graph(
    *,
    layer_idx: int = 5,
    bits: int = 4,
    context_length: int = 1024,
    top_k: int = 512,
    name: str | None = None,
) -> ComponentGraph:
    """Build one DSA sparse-MQA decode step over projected cache inputs."""
    if not 1 <= top_k <= context_length:
        raise ValueError("DSA probe top_k must be in [1, context_length]")
    inputs = {
        "hidden": tir.TensorSpec((1, 1, 3072)),
        "key_cache": tir.TensorSpec((1, context_length, 256)),
        "value_cache": tir.TensorSpec((1, context_length, 256)),
        "indexer_key_cache": tir.TensorSpec((1, context_length, 128)),
        "score_mask": tir.TensorSpec((1, 1, context_length)),
    }
    builder = GraphBuilder(bits)
    stage = builder.stage(
        NemoChonkDSAAttention(layer_idx, bits=bits, context_length=context_length, top_k=top_k),
        prefix=name or "",
    )
    graph = tir.GraphBuilder(inputs)
    hidden, key_cache, value_cache, indexer_key_cache, score_mask = graph.inputs
    output, selected, key, value, indexer_key = graph.call(
        stage,
        hidden,
        key_cache,
        value_cache,
        indexer_key_cache,
        score_mask,
        outputs=5,
    )
    outputs = {
        "output": tir.TensorSpec((1, 1, 3072)),
        "selected": tir.TensorSpec((1, 1, top_k), "int32"),
        "key": tir.TensorSpec((1, 1, 256)),
        "value": tir.TensorSpec((1, 1, 256)),
        "indexer_key": tir.TensorSpec((1, 1, 128)),
    }
    graph_name = name or f"dsa_decode_{layer_idx}"
    return builder.finish(
        graph_name,
        "llm",
        graph.build(
            {
                "output": output,
                "selected": selected,
                "key": key,
                "value": value,
                "indexer_key": indexer_key,
            }
        ),
        inputs,
        outputs,
    )


def build_moe_probe_graph(
    *,
    layer_idx: int = 5,
    bits: int = 4,
    sequence_length: int = 1,
    name: str | None = None,
) -> ComponentGraph:
    """Build a MoE probe: router, shared expert, and one latent routed expert."""
    if sequence_length < 1:
        raise ValueError("MoE probe sequence length must be positive")
    inputs = {
        "shortcut_residual": tir.TensorSpec((1, sequence_length, 3072)),
        "ffn_normed": tir.TensorSpec((1, sequence_length, 3072)),
    }
    builder = GraphBuilder(bits)
    stage = builder.stage(NemoChonkMoEProbe(layer_idx, bits=bits), prefix=name or "")
    graph = tir.GraphBuilder(inputs)
    shortcut_residual, ffn_normed = graph.inputs
    routed, shared, scores, indices = graph.call(stage, shortcut_residual, ffn_normed, outputs=4)
    outputs = {
        "routed": tir.TensorSpec((1, sequence_length, 3072)),
        "shared": tir.TensorSpec((1, sequence_length, 3072)),
        "router_scores": tir.TensorSpec((1, sequence_length, 512)),
        "topk_indices": tir.TensorSpec((1, sequence_length, 10), "int32"),
    }
    graph_name = name or f"moe_{layer_idx}_probe"
    return builder.finish(
        graph_name,
        "llm",
        graph.build(
            {
                "routed": routed,
                "shared": shared,
                "router_scores": scores,
                "topk_indices": indices,
            }
        ),
        inputs,
        outputs,
    )


def build_vision_patch_embed_graph(*, bits: int = 8, patches: int = 512, name: str | None = None) -> ComponentGraph:
    if patches < 1:
        raise ValueError("vision patches must be positive")
    inputs = {"patches": tir.TensorSpec((1, patches, 640))}
    builder = GraphBuilder(bits, apply_port_names=True)
    stage = builder.stage(NemoChonkVisionPatchEmbed(bits=bits), prefix=name or "")
    graph = tir.GraphBuilder(inputs)
    hidden = graph.call(stage, *graph.inputs)
    outputs = {"hidden": tir.TensorSpec((1, patches, 2048))}
    graph_name = name or f"vision_patch_embed_{patches}"
    return builder.finish(graph_name, "vision_encoder", graph.build({"hidden": hidden}), inputs, outputs)


def build_vision_block_probe_graph(
    *, layer_idx: int = 0, bits: int = 8, patches: int = 512, name: str | None = None
) -> ComponentGraph:
    if patches < 512 or patches % 64:
        raise ValueError("vision block probe requires patches >= 512 and a multiple of 64")
    inputs = {
        "hidden": tir.TensorSpec((1, patches, 2048)),
        "rope_cos": tir.TensorSpec((1, patches, 1, 128)),
        "rope_sin": tir.TensorSpec((1, patches, 1, 128)),
    }
    builder = GraphBuilder(bits)
    stage = builder.stage(NemoChonkVisionBlock(layer_idx, bits=bits, patches=patches), prefix=name or "")
    graph = tir.GraphBuilder(inputs)
    hidden, rope_cos, rope_sin = graph.inputs
    output = graph.call(stage, hidden, rope_cos, rope_sin)
    outputs = {"output": tir.TensorSpec((1, patches, 2048))}
    graph_name = name or f"vision_block_{layer_idx}_{patches}"
    return builder.finish(graph_name, "vision_encoder", graph.build({"output": output}), inputs, outputs)


def build_vision_post_graph(*, bits: int = 8, patches: int = 512, name: str | None = None) -> ComponentGraph:
    if patches < 4 or patches % 4:
        raise ValueError("vision post probe requires a patch count divisible by four")
    merged = patches // 4
    inputs = {
        "vision_features": tir.TensorSpec((1, patches, 2048)),
        "merge_indices": tir.TensorSpec((merged, 4), "int32"),
    }
    builder = GraphBuilder(bits)
    stage = builder.stage(NemoChonkVisionPost(patches=patches, bits=bits), prefix=name or "")
    graph = tir.GraphBuilder(inputs)
    features, indices = graph.inputs
    normed, adapted = graph.call(stage, features, indices, outputs=2)
    outputs = {
        "normed_features": tir.TensorSpec((1, patches, 2048)),
        "image_embeds": tir.TensorSpec((1, merged, 3072)),
    }
    graph_name = name or f"vision_post_{patches}"
    return builder.finish(
        graph_name,
        "vision_encoder",
        graph.build({"normed_features": normed, "image_embeds": adapted}),
        inputs,
        outputs,
    )


def build_mtp_probe_graph(
    *,
    bits: int = 4,
    context_length: int = 1024,
    top_k: int = 512,
    name: str | None = None,
) -> ComponentGraph:
    """Build the single-layer MTP draft probe with DSA and shortcut MoE."""
    if not 1 <= top_k <= context_length:
        raise ValueError("MTP probe top_k must be in [1, context_length]")
    inputs = {
        "inputs_embeds": tir.TensorSpec((1, 1, 3072)),
        "target_hidden": tir.TensorSpec((1, 1, 3072)),
        "key_cache": tir.TensorSpec((1, context_length, 256)),
        "value_cache": tir.TensorSpec((1, context_length, 256)),
        "indexer_key_cache": tir.TensorSpec((1, context_length, 128)),
        "score_mask": tir.TensorSpec((1, 1, context_length)),
    }
    builder = GraphBuilder(bits)
    stage = builder.stage(NemoChonkMTPProbe(bits=bits, context_length=context_length, top_k=top_k), prefix=name or "")
    graph = tir.GraphBuilder(inputs)
    (
        inputs_embeds,
        target_hidden,
        key_cache,
        value_cache,
        indexer_key_cache,
        score_mask,
    ) = graph.inputs
    (
        draft,
        selected,
        key,
        value,
        indexer_key,
        router_scores,
        router_indices,
    ) = graph.call(
        stage,
        inputs_embeds,
        target_hidden,
        key_cache,
        value_cache,
        indexer_key_cache,
        score_mask,
        outputs=7,
    )
    outputs = {
        "draft": tir.TensorSpec((1, 1, 3072)),
        "selected": tir.TensorSpec((1, 1, top_k), "int32"),
        "key": tir.TensorSpec((1, 1, 256)),
        "value": tir.TensorSpec((1, 1, 256)),
        "indexer_key": tir.TensorSpec((1, 1, 128)),
        "router_scores": tir.TensorSpec((1, 1, 512)),
        "router_indices": tir.TensorSpec((1, 1, 10), "int32"),
    }
    graph_name = name or "mtp_probe"
    return builder.finish(
        graph_name,
        "llm",
        graph.build(
            {
                "draft": draft,
                "selected": selected,
                "key": key,
                "value": value,
                "indexer_key": indexer_key,
                "router_scores": router_scores,
                "router_indices": router_indices,
            }
        ),
        inputs,
        outputs,
    )


def build_dense_block_probe_graph(
    *, bits: int = 4, sequence_length: int = 1, name: str | None = None
) -> ComponentGraph:
    if sequence_length < 1:
        raise ValueError("dense block sequence length must be positive")
    inputs = {
        "streams": tir.TensorSpec((1, sequence_length, 9216)),
        "current": tir.TensorSpec((1,), "int32"),
    }
    ports = GDPCachePorts(
        conv=tir.TensorSpec((1, 16896, 4)),
        state=tir.TensorSpec((1, 24, 128, 64)),
    )
    builder = GraphBuilder(bits)
    stage = builder.stage(
        NemoChonkDenseBlockProbe(bits=bits, sequence_length=sequence_length),
        prefix=name or "",
        layer_ports=ports,
    )
    graph = tir.GraphBuilder(inputs)
    streams, current = graph.inputs
    output_streams, conv, state = graph.call(stage, streams, current, outputs=3)
    outputs = {
        "streams": tir.TensorSpec((1, sequence_length, 9216)),
        "conv": tir.TensorSpec((1, 16896, 4)),
        "state": tir.TensorSpec((1, 24, 128, 64)),
    }
    graph_name = name or f"block_dense_{sequence_length}"
    return builder.finish(
        graph_name,
        "llm",
        graph.build({"streams": output_streams, "conv": conv, "state": state}),
        inputs,
        outputs,
    )


def build_dsa_moe_block_probe_graph(
    *,
    bits: int = 4,
    context_length: int = 1024,
    top_k: int = 512,
    name: str | None = None,
) -> ComponentGraph:
    if not 1 <= top_k <= context_length:
        raise ValueError("DSA MoE block top_k must be in [1, context_length]")
    inputs = {
        "streams": tir.TensorSpec((1, 1, 9216)),
        "key_cache": tir.TensorSpec((1, context_length, 256)),
        "value_cache": tir.TensorSpec((1, context_length, 256)),
        "indexer_key_cache": tir.TensorSpec((1, context_length, 128)),
        "score_mask": tir.TensorSpec((1, 1, context_length)),
    }
    builder = GraphBuilder(bits)
    stage = builder.stage(
        NemoChonkDSAMoEBlockProbe(bits=bits, context_length=context_length, top_k=top_k),
        prefix=name or "",
    )
    graph = tir.GraphBuilder(inputs)
    streams, key_cache, value_cache, indexer_key_cache, score_mask = graph.inputs
    (
        output_streams,
        selected,
        key,
        value,
        indexer_key,
        router_scores,
        router_indices,
    ) = graph.call(
        stage,
        streams,
        key_cache,
        value_cache,
        indexer_key_cache,
        score_mask,
        outputs=7,
    )
    outputs = {
        "streams": tir.TensorSpec((1, 1, 9216)),
        "selected": tir.TensorSpec((1, 1, top_k), "int32"),
        "key": tir.TensorSpec((1, 1, 256)),
        "value": tir.TensorSpec((1, 1, 256)),
        "indexer_key": tir.TensorSpec((1, 1, 128)),
        "router_scores": tir.TensorSpec((1, 1, 512)),
        "router_indices": tir.TensorSpec((1, 1, 10), "int32"),
    }
    graph_name = name or "block_dsa_moe"
    return builder.finish(
        graph_name,
        "llm",
        graph.build(
            {
                "streams": output_streams,
                "selected": selected,
                "key": key,
                "value": value,
                "indexer_key": indexer_key,
                "router_scores": router_scores,
                "router_indices": router_indices,
            }
        ),
        inputs,
        outputs,
    )


def build_head_probe_graph(*, bits: int = 4, name: str | None = None) -> ComponentGraph:
    inputs = {"streams": tir.TensorSpec((1, 1, 9216))}
    builder = GraphBuilder(bits)
    stage = builder.stage(NemoChonkHead(bits=bits), prefix=name or "")
    graph = tir.GraphBuilder(inputs)
    logits = graph.call(stage, *graph.inputs)
    outputs = {"logits": tir.TensorSpec((1, 1, 262144))}
    graph_name = name or "head_probe"
    return builder.finish(graph_name, "llm", graph.build({"logits": logits}), inputs, outputs)


# ---------------------------------------------------------------------------
# Full-model graph declarations


def _named_graph(builder, name, component, graph, outputs, inputs):
    return builder.finish(name, component, graph.build(outputs), inputs, outputs)


def build_dense_block_graph(
    spec,
    *,
    bits: int = 4,
    context_length: int = 1024,
    name: str,
) -> ComponentGraph:
    from .model import NemoChonkDenseBlock

    inputs = {
        "streams": tir.TensorSpec((1, 1, 9216)),
        "current": tir.TensorSpec((1,), "int32"),
        "conv": tir.TensorSpec((1, 16896, 4)),
        "state": tir.TensorSpec((1, 24, 128, 64)),
    }
    builder = GraphBuilder(bits)
    layer_idx = int(spec.attn_prefix.split(".")[-1])
    stage = builder.stage(
        NemoChonkDenseBlock(
            attn_prefix=spec.attn_prefix,
            ffn_prefix=spec.ffn_prefix,
            bits=bits,
            layer_idx=layer_idx,
        ),
        prefix=name or "",
    )
    graph = tir.GraphBuilder(inputs)
    streams, current, conv, state = graph.inputs
    out_streams, conv_out, state_out = graph.call(stage, streams, current, conv, state, outputs=3)
    return _named_graph(
        builder,
        name,
        "llm",
        graph,
        {"streams": out_streams, "conv": conv_out, "state": state_out},
        inputs,
    )


def build_attention_only_block_graph(spec, *, bits: int = 4, name: str) -> ComponentGraph:
    from .model import NemoChonkAttentionOnlyBlock

    inputs = {
        "streams": tir.TensorSpec((1, 1, 9216)),
        "current": tir.TensorSpec((1,), "int32"),
        "conv": tir.TensorSpec((1, 16896, 4)),
        "state": tir.TensorSpec((1, 24, 128, 64)),
    }
    builder = GraphBuilder(bits)
    layer_idx = int(spec.attn_prefix.split(".")[-1])
    stage = builder.stage(
        NemoChonkAttentionOnlyBlock(attn_prefix=spec.attn_prefix, bits=bits, layer_idx=layer_idx),
        prefix=name or "",
    )
    graph = tir.GraphBuilder(inputs)
    streams, current, conv, state = graph.inputs
    out_streams, conv_out, state_out = graph.call(stage, streams, current, conv, state, outputs=3)
    return _named_graph(
        builder,
        name,
        "llm",
        graph,
        {"streams": out_streams, "conv": conv_out, "state": state_out},
        inputs,
    )


def build_moe_pre_graph(
    spec,
    *,
    bits: int = 4,
    context_length: int = 1024,
    top_k: int | None = None,
    name: str,
) -> ComponentGraph:
    from .model import NemoChonkDSAMoEPre, NemoChonkGDPMoEPre

    top_k = context_length if top_k is None else top_k
    layer_idx = int(spec.attn_prefix.split(".")[-1])
    builder = GraphBuilder(bits)
    if spec.attention == "gdp":
        inputs = {
            "streams": tir.TensorSpec((1, 1, 9216)),
            "current": tir.TensorSpec((1,), "int32"),
            "conv": tir.TensorSpec((1, 16896, 4)),
            "state": tir.TensorSpec((1, 24, 128, 64)),
        }
        stage = builder.stage(
            NemoChonkGDPMoEPre(
                attention_kind="gdp",
                attn_prefix=spec.attn_prefix,
                ffn_prefix=spec.ffn_prefix,
                bits=bits,
                layer_idx=layer_idx,
            ),
            prefix=name or "",
        )
        graph = tir.GraphBuilder(inputs)
        streams, current, conv, state = graph.inputs
        after_attn, latent, shared, scores, indices, conv_out, state_out = graph.call(
            stage, streams, current, conv, state, outputs=7
        )
        {
            "streams": tir.TensorSpec((1, 1, 9216)),
            "latent": tir.TensorSpec((1, 1, 768)),
            "shared": tir.TensorSpec((1, 1, 3072)),
            "router_scores": tir.TensorSpec((1, 1, 512)),
            "router_indices": tir.TensorSpec((1, 1, 10), "int32"),
            "conv": tir.TensorSpec((1, 16896, 4)),
            "state": tir.TensorSpec((1, 24, 128, 64)),
        }
        return _named_graph(
            builder,
            name,
            "llm",
            graph,
            {
                "streams": after_attn,
                "latent": latent,
                "shared": shared,
                "router_scores": scores,
                "router_indices": indices,
                "conv": conv_out,
                "state": state_out,
            },
            inputs,
        )
    inputs = {
        "streams": tir.TensorSpec((1, 1, 9216)),
        "key_cache": tir.TensorSpec((1, 1, context_length, 256)),
        "value_cache": tir.TensorSpec((1, 1, context_length, 256)),
        "past_len": tir.TensorSpec((1,), "int32"),
    }
    stage = builder.stage(
        NemoChonkDSAMoEPre(
            attention_kind="dsa",
            attn_prefix=spec.attn_prefix,
            ffn_prefix=spec.ffn_prefix,
            bits=bits,
            layer_idx=layer_idx,
            context_length=context_length,
            top_k=top_k,
        ),
        prefix=name or "",
    )
    graph = tir.GraphBuilder(inputs)
    streams, key_cache, value_cache, past_len = graph.inputs
    after_attn, latent, shared, scores, indices = graph.call(
        stage,
        streams,
        key_cache,
        value_cache,
        past_len,
        outputs=5,
    )
    return _named_graph(
        builder,
        name,
        "llm",
        graph,
        {
            "streams": after_attn,
            "latent": latent,
            "shared": shared,
            "router_scores": scores,
            "router_indices": indices,
        },
        inputs,
    )


def build_resident_moe_graph(
    *, prefix: str, bits: int = 4, component: str = "llm", name: str, resident: int = 448
) -> ComponentGraph:
    from .model import NemoChonkResidentMoEGraph

    inputs = {
        "latent": tir.TensorSpec((1, 1, 768)),
        "probabilities": tir.TensorSpec((1, 1, resident)),
    }
    builder = GraphBuilder(bits)
    stage = builder.stage(NemoChonkResidentMoEGraph(prefix=prefix, bits=bits, resident=resident), prefix=name or "")
    graph = tir.GraphBuilder(inputs)
    latent, probabilities = graph.inputs
    output = graph.call(stage, latent, probabilities)
    return _named_graph(builder, name, component, graph, {"latent": output}, inputs)


def build_moe_post_graph(
    *, ffn_prefix: str, bits: int = 4, component: str = "llm", name: str
) -> ComponentGraph:
    from .model import NemoChonkMoEPost

    inputs = {
        "streams": tir.TensorSpec((1, 1, 9216)),
        "latent": tir.TensorSpec((1, 1, 768)),
        "shared": tir.TensorSpec((1, 1, 3072)),
    }
    builder = GraphBuilder(bits)
    stage = builder.stage(NemoChonkMoEPost(ffn_prefix=ffn_prefix, bits=bits), prefix=name or "")
    graph = tir.GraphBuilder(inputs)
    streams, latent, shared = graph.inputs
    output = graph.call(stage, streams, latent, shared)
    return _named_graph(builder, name, component, graph, {"streams": output}, inputs)


def build_vision_block_graph(
    *, layer_idx: int, bits: int = 8, patches: int = 512, name: str
) -> ComponentGraph:
    from .model import NemoChonkVisionBlock

    if patches < 512 or patches % 64:
        raise ValueError("vision block requires patches >= 512 and a multiple of 64")
    inputs = {
        "hidden": tir.TensorSpec((1, patches, 2048)),
        "rope_cos": tir.TensorSpec((1, patches, 1, 128)),
        "rope_sin": tir.TensorSpec((1, patches, 1, 128)),
    }
    builder = GraphBuilder(bits)
    stage = builder.stage(NemoChonkVisionBlock(layer_idx, bits=bits, patches=patches), prefix=name or "")
    graph = tir.GraphBuilder(inputs)
    hidden, rope_cos, rope_sin = graph.inputs
    output = graph.call(stage, hidden, rope_cos, rope_sin)
    return _named_graph(builder, name, "vision_encoder", graph, {"output": output}, inputs)


def build_mtp_pre_graph(
    *,
    bits: int = 4,
    context_length: int = 1024,
    top_k: int = 1024,
    name: str,
) -> ComponentGraph:
    from .model import NemoChonkMTPPreDense

    del top_k
    inputs = {
        "inputs_embeds": tir.TensorSpec((1, 1, 3072)),
        "target_hidden": tir.TensorSpec((1, 1, 3072)),
        "key_cache": tir.TensorSpec((1, 1, context_length, 256)),
        "value_cache": tir.TensorSpec((1, 1, context_length, 256)),
        "past_len": tir.TensorSpec((1,), "int32"),
    }
    builder = GraphBuilder(bits)
    stage = builder.stage(
        NemoChonkMTPPreDense(bits=bits, context_length=context_length),
        prefix=name or "",
    )
    graph = tir.GraphBuilder(inputs)
    (inputs_embeds, target_hidden, key_cache, value_cache, past_len) = graph.inputs
    residual, latent, shared, scores, indices = graph.call(
        stage,
        inputs_embeds,
        target_hidden,
        key_cache,
        value_cache,
        past_len,
        outputs=5,
    )
    return _named_graph(
        builder,
        name,
        "llm",
        graph,
        {
            "residual": residual,
            "latent": latent,
            "shared": shared,
            "router_scores": scores,
            "router_indices": indices,
        },
        inputs,
    )


def build_mtp_post_graph(*, bits: int = 4, name: str) -> ComponentGraph:
    from .model import NemoChonkMTPPost

    inputs = {
        "residual": tir.TensorSpec((1, 1, 3072)),
        "latent": tir.TensorSpec((1, 1, 768)),
        "shared": tir.TensorSpec((1, 1, 3072)),
    }
    builder = GraphBuilder(bits)
    stage = builder.stage(NemoChonkMTPPost(bits=bits), prefix=name or "")
    graph = tir.GraphBuilder(inputs)
    residual, latent, shared = graph.inputs
    draft_hidden, logits = graph.call(stage, residual, latent, shared, outputs=2)
    return _named_graph(
        builder, name, "llm", graph,
        {"draft_hidden": draft_hidden, "logits": logits}, inputs
    )



def build_mtp_post_argmax_graph(*, bits: int = 4, name: str) -> ComponentGraph:
    from .model import NemoChonkArgmax, NemoChonkMTPPost

    inputs = {
        "residual": tir.TensorSpec((1, 1, 3072)),
        "latent": tir.TensorSpec((1, 1, 768)),
        "shared": tir.TensorSpec((1, 1, 3072)),
    }
    builder = GraphBuilder(bits)
    stage = builder.stage(NemoChonkMTPPost(bits=bits), prefix=name or "")
    graph = tir.GraphBuilder(inputs)
    residual, latent, shared = graph.inputs
    hidden, logits = graph.call(stage, residual, latent, shared, outputs=2)
    argmax_stage = builder.stage(NemoChonkArgmax(), prefix="argmax")
    argmax = graph.call(argmax_stage, logits)
    return _named_graph(
        builder, name, "llm", graph,
        {"draft_hidden": hidden, "argmax": argmax}, inputs
    )


def build_mtp_post_hidden_graph(*, bits: int = 4, name: str) -> ComponentGraph:
    from .model import NemoChonkMTPPostHidden

    inputs = {
        "residual": tir.TensorSpec((1, 1, 3072)),
        "latent": tir.TensorSpec((1, 1, 768)),
        "shared": tir.TensorSpec((1, 1, 3072)),
    }
    builder = GraphBuilder(bits)
    stage = builder.stage(NemoChonkMTPPostHidden(bits=bits), prefix=name or "")
    graph = tir.GraphBuilder(inputs)
    residual, latent, shared = graph.inputs
    hidden = graph.call(stage, residual, latent, shared)
    return _named_graph(builder, name, "llm", graph, {"draft_hidden": hidden}, inputs)


def build_readout_graph(*, name: str) -> ComponentGraph:
    from .model import NemoChonkReadout

    inputs = {"streams": tir.TensorSpec((1, 1, 9216))}
    builder = GraphBuilder(4)
    stage = builder.stage(NemoChonkReadout(), prefix=name or "")
    graph = tir.GraphBuilder(inputs)
    hidden = graph.call(stage, *graph.inputs)
    return _named_graph(builder, name, "llm", graph, {"hidden": hidden}, inputs)

def build_sparse_dsa_prod_probe_graph(
    *,
    layer_idx: int = 5,
    bits: int = 4,
    context_length: int = 262144,
    top_k: int = 2048,
    sequence_length: int = 1,
    name: str | None = None,
) -> ComponentGraph:
    """Production-path sparse DSA probe with in-place K/V/indexer cache append."""
    from tiiny_craft import KVCache  # noqa: F401

    s = int(sequence_length)
    if s < 1:
        raise ValueError("sequence length must be positive")
    inputs = {
        "hidden": tir.TensorSpec((1, s, 3072)),
        "key_cache": tir.TensorSpec((1, 1, context_length, 256)),
        "value_cache": tir.TensorSpec((1, 1, context_length, 256)),
        "indexer_key_cache": tir.TensorSpec((1, 1, context_length, 128)),
        "past_len": tir.TensorSpec((1,), "int32"),
        "current_len": tir.TensorSpec((1,), "int32"),
    }
    builder = GraphBuilder(bits)
    stage = builder.stage(
        NemoChonkSparseDSAAttention(
            layer_idx,
            bits=bits,
            context_length=context_length,
            top_k=top_k,
            sequence_length=s,
            return_selected=True,
        ),
        prefix=name or "",
    )
    graph = tir.GraphBuilder(inputs)
    hidden, kc, vc, ic, past_len, current_len = graph.inputs
    output, selected = graph.call(stage, hidden, kc, vc, ic, past_len, current_len, outputs=2)
    outputs = {
        "output": tir.TensorSpec((1, s, 3072)),
        "selected": tir.TensorSpec((1, s, top_k), "int32"),
    }
    graph_name = name or f"sparse_dsa_prod_{layer_idx}_s{s}"
    return builder.finish(graph_name, "llm", graph.build({"output": output, "selected": selected}), inputs, outputs)

def build_dense_dsa_prod_probe_graph(
    *,
    layer_idx: int = 5,
    bits: int = 4,
    context_length: int = 262144,
    sequence_length: int = 1,
    name: str | None = None,
) -> ComponentGraph:
    """Dense dynamic-length DSA probe over full 262K cache shapes."""
    s = int(sequence_length)
    inputs = {
        "hidden": tir.TensorSpec((1, s, 3072)),
        "key_cache": tir.TensorSpec((1, 1, context_length, 256)),
        "value_cache": tir.TensorSpec((1, 1, context_length, 256)),
        "past_len": tir.TensorSpec((1,), "int32"),
        "current_len": tir.TensorSpec((1,), "int32"),
    }
    builder = GraphBuilder(bits)
    stage = builder.stage(
        NemoChonkDenseDSAAttention(layer_idx, bits=bits, context_length=context_length),
        prefix=name or "",
    )
    graph = tir.GraphBuilder(inputs)
    hidden, kc, vc, past_len, current_len = graph.inputs
    output = graph.call(stage, hidden, kc, vc, past_len)
    outputs = {"output": tir.TensorSpec((1, s, 3072))}
    graph_name = name or f"dense_dsa_prod_{layer_idx}_s{s}"
    return builder.finish(graph_name, "llm", graph.build({"output": output}), inputs, outputs)

def build_dense_dsa_full_probe_graph(
    *,
    layer_idx: int = 5,
    bits: int = 4,
    context_length: int = 262144,
    sequence_length: int = 1,
    verify: bool = False,
    name: str | None = None,
) -> ComponentGraph:
    s = int(sequence_length)
    inputs = {
        "hidden": tir.TensorSpec((1, s, 3072)),
        "key_cache": tir.TensorSpec((1, 1, context_length, 256)),
        "value_cache": tir.TensorSpec((1, 1, context_length, 256)),
        "indexer_key_cache": tir.TensorSpec((1, 1, context_length, 128)),
        "past_len": tir.TensorSpec((1,), "int32"),
        "current_len": tir.TensorSpec((1,), "int32"),
    }
    builder = GraphBuilder(bits)
    cls = NemoChonkDenseDSAAttentionVerifyFull if verify else NemoChonkDenseDSAAttentionFull
    stage = builder.stage(
        cls(layer_idx, bits=bits, context_length=context_length, sequence_length=s),
        prefix=name or "",
    )
    graph = tir.GraphBuilder(inputs)
    hidden, kc, vc, ic, past_len, current_len = graph.inputs
    output, cache_sample = graph.call(stage, hidden, kc, vc, ic, past_len, current_len, outputs=2)
    outputs = {
        "output": tir.TensorSpec((1, s, 3072)),
        "cache_sample": tir.TensorSpec((1, 1, 1, 128)),
    }
    graph_name = name or f"dense_dsa_full_{layer_idx}_s{s}"
    return builder.finish(
        graph_name, "llm", graph.build({"output": output, "cache_sample": cache_sample}), inputs, outputs
    )
