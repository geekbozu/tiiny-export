"""Fused full-resident prefix graphs for NemoChonk decode."""

from __future__ import annotations

import tiiny_ir as tir

from tiiny_export.exporters.common.craft.graph import ComponentGraph, GraphBuilder
from tiiny_export.exporters.llm.nemochonk.craft.layout import (
    BLOCKS,
    PREFIX_BLOCKS,
    PREFIX_CHUNK_KEY,
)


FULL_MOE_EXPERTS = 512
OVERFLOW_MOE_BLOCKS = (33, 34, 36, 37)


def chunk_keys() -> list[str]:
    return [PREFIX_CHUNK_KEY]


def chunk_blocks() -> dict[str, tuple[int, ...]]:
    return {PREFIX_CHUNK_KEY: PREFIX_BLOCKS}


def build_fused_chunk_graph(
    block_indices: tuple[int, ...],
    *,
    bits: int = 4,
    context_length: int = 262144,
    sparse: bool = False,
    scan_length: int | None = None,
    name: str,
) -> ComponentGraph:
    from .model import (
        NemoChonkAttentionOnlyBlock,
        NemoChonkDenseBlock,
        NemoChonkDSAMoEDecodePre,
        NemoChonkGDPMoEPre,
        NemoChonkMoEPost,
        NemoChonkRoutedMoE,
    )

    inputs: dict[str, tir.TensorSpec] = {
        "streams": tir.TensorSpec((1, 1, 9216)),
        "current": tir.TensorSpec((1,), "int32"),
    }
    dsa_blocks: list[int] = []
    for index in block_indices:
        block = BLOCKS[index]
        if block.attention == "gdp":
            inputs[f"conv_{index}"] = tir.TensorSpec((1, 16896, 4))
            inputs[f"state_{index}"] = tir.TensorSpec((1, 24, 128, 64))
        else:
            dsa_blocks.append(index)
            inputs[f"key_cache_{index}"] = tir.TensorSpec((1, 1, context_length, 256))
            inputs[f"value_cache_{index}"] = tir.TensorSpec((1, 1, context_length, 256))
            inputs[f"indexer_key_cache_{index}"] = tir.TensorSpec((1, 1, context_length, 128))
    if dsa_blocks:
        inputs["past_len"] = tir.TensorSpec((1,), "int32")

    builder = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)
    values = dict(zip(inputs, graph.inputs, strict=True))
    streams = values["streams"]
    current = values["current"]
    past_len = values.get("past_len")
    output_values: dict[str, tir.Tensor] = {}
    outputs: dict[str, tir.TensorSpec] = {"streams": tir.TensorSpec((1, 1, 9216))}
    cache_samples: dict[str, tir.Tensor] = {}

    for index in block_indices:
        block = BLOCKS[index]
        bkey = f"b{index:02d}"
        if block.ffn_kind == "moe":
            if block.attention == "gdp":
                stage = builder.stage(
                    NemoChonkGDPMoEPre(
                        attention_kind="gdp",
                        attn_prefix=block.attn_prefix,
                        ffn_prefix=block.ffn_prefix or "",
                        bits=bits,
                        layer_idx=int(block.attn_prefix.split(".")[-1]),
                    ),
                    prefix=f"{bkey}.pre",
                )
                after, latent, shared, scores, indices, conv_out, state_out = graph.call(
                    stage,
                    streams,
                    current,
                    values[f"conv_{index}"],
                    values[f"state_{index}"],
                    outputs=7,
                )
                outputs[f"conv_{index}"] = tir.TensorSpec((1, 16896, 4))
                outputs[f"state_{index}"] = tir.TensorSpec((1, 24, 128, 64))
                output_values[f"conv_{index}"] = conv_out
                output_values[f"state_{index}"] = state_out
            else:
                stage = builder.stage(
                    NemoChonkDSAMoEDecodePre(
                        attention_kind="dsa",
                        attn_prefix=block.attn_prefix,
                        ffn_prefix=block.ffn_prefix or "",
                        bits=bits,
                        layer_idx=int(block.attn_prefix.split(".")[-1]),
                        context_length=context_length,
                        top_k=2048,
                        dsa_sparse=sparse,
                        dsa_scan_length=scan_length,
                    ),
                    prefix=f"{bkey}.pre",
                )
                after, latent, shared, scores, indices, cache_sample = graph.call(
                    stage,
                    streams,
                    values[f"key_cache_{index}"],
                    values[f"value_cache_{index}"],
                    values[f"indexer_key_cache_{index}"],
                    past_len,
                    outputs=6,
                )
                cache_samples[f"cache_sample_{index}"] = cache_sample
            route_stage = builder.stage(
                NemoChonkRoutedMoE(
                    prefix=block.ffn_prefix or "",
                    num_experts=FULL_MOE_EXPERTS,
                    bits=bits,
                    top_k=10,
                ),
                prefix=f"{bkey}.route",
            )
            routed = graph.call(route_stage, latent, scores, indices)
            post_stage = builder.stage(
                NemoChonkMoEPost(
                    ffn_prefix=block.ffn_prefix or "",
                    bits=bits,
                    latent_scale=0.5,
                ),
                prefix=f"{bkey}.post",
            )
            streams = graph.call(post_stage, after, routed, shared)
        elif block.ffn_kind == "dense":
            stage = builder.stage(
                NemoChonkDenseBlock(
                    attn_prefix=block.attn_prefix,
                    ffn_prefix=block.ffn_prefix or "",
                    bits=bits,
                    layer_idx=int(block.attn_prefix.split(".")[-1]),
                ),
                prefix=f"{bkey}.block",
            )
            streams, conv_out, state_out = graph.call(
                stage,
                streams,
                current,
                values[f"conv_{index}"],
                values[f"state_{index}"],
                outputs=3,
            )
            outputs[f"conv_{index}"] = tir.TensorSpec((1, 16896, 4))
            outputs[f"state_{index}"] = tir.TensorSpec((1, 24, 128, 64))
            output_values[f"conv_{index}"] = conv_out
            output_values[f"state_{index}"] = state_out
        else:
            stage = builder.stage(
                NemoChonkAttentionOnlyBlock(
                    attn_prefix=block.attn_prefix,
                    bits=bits,
                    layer_idx=int(block.attn_prefix.split(".")[-1]),
                ),
                prefix=f"{bkey}.block",
            )
            streams, conv_out, state_out = graph.call(
                stage,
                streams,
                current,
                values[f"conv_{index}"],
                values[f"state_{index}"],
                outputs=3,
            )
            outputs[f"conv_{index}"] = tir.TensorSpec((1, 16896, 4))
            outputs[f"state_{index}"] = tir.TensorSpec((1, 24, 128, 64))
            output_values[f"conv_{index}"] = conv_out
            output_values[f"state_{index}"] = state_out

    output_values["streams"] = streams
    for name, value in cache_samples.items():
        outputs[name] = tir.TensorSpec((1, 1, 1, 128))
        output_values[name] = value
    program = graph.build({key: output_values[key] for key in outputs})
    return builder.finish(name, "llm", program, inputs, outputs)


def build_pre33_packed_graph(
    *, bits: int = 4, name: str
) -> ComponentGraph:
    from .model import NemoChonkGDPMoEPre, NemoChonkRouteWeights

    block = BLOCKS[33]
    inputs = {
        "streams": tir.TensorSpec((1, 1, 9216)),
        "current": tir.TensorSpec((1,), "int32"),
        "conv": tir.TensorSpec((1, 16896, 4)),
        "state": tir.TensorSpec((1, 24, 128, 64)),
    }
    builder = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)
    vals = dict(zip(inputs, graph.inputs, strict=True))
    pre = builder.stage(
        NemoChonkGDPMoEPre(
            attention_kind="gdp",
            attn_prefix=block.attn_prefix,
            ffn_prefix=block.ffn_prefix or "",
            bits=bits,
            layer_idx=int(block.attn_prefix.split(".")[-1]),
        ),
        prefix=name,
    )
    after, latent, shared, scores, indices, conv_out, state_out = graph.call(
        pre, vals["streams"], vals["current"], vals["conv"], vals["state"], outputs=7
    )
    route = builder.stage(NemoChonkRouteWeights(), prefix="tail.route")
    weights = graph.call(route, scores, indices)
    outputs = {
        "streams": tir.TensorSpec((1, 1, 9216)),
        "latent": tir.TensorSpec((1, 1, 768)),
        "shared": tir.TensorSpec((1, 1, 3072)),
        "indices": tir.TensorSpec((1, 1, 10), "int32"),
        "weights": tir.TensorSpec((1, 1, 10)),
        "conv": tir.TensorSpec((1, 16896, 4)),
        "state": tir.TensorSpec((1, 24, 128, 64)),
    }
    return builder.finish(
        name,
        "llm",
        graph.build(
            {
                "streams": after,
                "latent": latent,
                "shared": shared,
                "indices": indices,
                "weights": weights,
                "conv": conv_out,
                "state": state_out,
            }
        ),
        inputs,
        outputs,
    )


def build_tail_fused_graph(
    key: str,
    *,
    bits: int = 4,
    context_length: int = 262144,
    resident: int = 448,
    sparse: bool = False,
    scan_length: int | None = None,
    name: str,
) -> ComponentGraph:
    del resident
    from .model import (
        NemoChonkArgmax,
        NemoChonkAttentionOnlyBlock,
        NemoChonkDenseBlock,
        NemoChonkDSAMoEDecodePre,
        NemoChonkGDPMoEPre,
        NemoChonkHead,
        NemoChonkMoEPost,
        NemoChonkReadout,
        NemoChonkRouteWeights,
    )

    builder = GraphBuilder(bits)

    def stage_inputs(extra: dict[str, tir.TensorSpec]):
        inputs = {
            "streams": tir.TensorSpec((1, 1, 9216)),
            "shared": tir.TensorSpec((1, 1, 3072)),
            "latent": tir.TensorSpec((1, 1, 768)),
            "current": tir.TensorSpec((1,), "int32"),
            **extra,
        }
        graph = tir.GraphBuilder(inputs)
        return inputs, graph, dict(zip(inputs, graph.inputs, strict=True))

    def route_weight(graph, scores, indices, label):
        route = builder.stage(NemoChonkRouteWeights(), prefix=label)
        return graph.call(route, scores, indices)

    if key == "t01":
        b33, b34 = BLOCKS[33], BLOCKS[34]
        inputs, graph, vals = stage_inputs(
            {
                "conv_34": tir.TensorSpec((1, 16896, 4)),
                "state_34": tir.TensorSpec((1, 24, 128, 64)),
            }
        )
        post33 = builder.stage(
            NemoChonkMoEPost(ffn_prefix=b33.ffn_prefix or "", bits=bits, sequence_length=1),
            prefix="b33",
        )
        streams = graph.call(post33, vals["streams"], vals["latent"], vals["shared"])
        pre34 = builder.stage(
            NemoChonkGDPMoEPre(
                attention_kind="gdp",
                attn_prefix=b34.attn_prefix,
                ffn_prefix=b34.ffn_prefix or "",
                bits=bits,
                layer_idx=int(b34.attn_prefix.split(".")[-1]),
            ),
            prefix="b34.pre",
        )
        after, out_latent, out_shared, scores, indices, conv_out, state_out = graph.call(
            pre34, streams, vals["current"], vals["conv_34"], vals["state_34"], outputs=7
        )
        weights = route_weight(graph, scores, indices, "b34.route")
        outputs = {
            "streams": tir.TensorSpec((1, 1, 9216)),
            "latent": tir.TensorSpec((1, 1, 768)),
            "shared": tir.TensorSpec((1, 1, 3072)),
            "indices": tir.TensorSpec((1, 1, 10), "int32"),
            "weights": tir.TensorSpec((1, 1, 10)),
            "conv_34": tir.TensorSpec((1, 16896, 4)),
            "state_34": tir.TensorSpec((1, 24, 128, 64)),
        }
        return builder.finish(
            name,
            "llm",
            graph.build(
                {
                    "streams": after,
                    "latent": out_latent,
                    "shared": out_shared,
                    "indices": indices,
                    "weights": weights,
                    "conv_34": conv_out,
                    "state_34": state_out,
                }
            ),
            inputs,
            outputs,
        )
    if key == "t02":
        b34, b35, b36 = BLOCKS[34], BLOCKS[35], BLOCKS[36]
        inputs, graph, vals = stage_inputs(
            {
                "conv_35": tir.TensorSpec((1, 16896, 4)),
                "state_35": tir.TensorSpec((1, 24, 128, 64)),
                "key_cache_36": tir.TensorSpec((1, 1, context_length, 256)),
                "value_cache_36": tir.TensorSpec((1, 1, context_length, 256)),
                "indexer_key_cache_36": tir.TensorSpec((1, 1, context_length, 128)),
                "past_len": tir.TensorSpec((1,), "int32"),
            }
        )
        post34 = builder.stage(
            NemoChonkMoEPost(ffn_prefix=b34.ffn_prefix or "", bits=bits, sequence_length=1),
            prefix="b34",
        )
        streams = graph.call(post34, vals["streams"], vals["latent"], vals["shared"])
        block35 = builder.stage(
            NemoChonkAttentionOnlyBlock(
                attn_prefix=b35.attn_prefix, bits=bits, layer_idx=int(b35.attn_prefix.split(".")[-1])
            ),
            prefix="b35.block",
        )
        streams, conv35_out, state35_out = graph.call(
            block35, streams, vals["current"], vals["conv_35"], vals["state_35"], outputs=3
        )
        pre36 = builder.stage(
            NemoChonkDSAMoEDecodePre(
                attention_kind="dsa",
                attn_prefix=b36.attn_prefix,
                ffn_prefix=b36.ffn_prefix or "",
                bits=bits,
                layer_idx=int(b36.attn_prefix.split(".")[-1]),
                context_length=context_length,
                top_k=2048,
                dsa_sparse=sparse,
                dsa_scan_length=scan_length,
            ),
            prefix="b36.pre",
        )
        after, out_latent, out_shared, scores, indices, cache_sample = graph.call(
            pre36,
            streams,
            vals["key_cache_36"],
            vals["value_cache_36"],
            vals["indexer_key_cache_36"],
            vals["past_len"],
            outputs=6,
        )
        weights = route_weight(graph, scores, indices, "b36.route")
        outputs = {
            "streams": tir.TensorSpec((1, 1, 9216)),
            "latent": tir.TensorSpec((1, 1, 768)),
            "shared": tir.TensorSpec((1, 1, 3072)),
            "indices": tir.TensorSpec((1, 1, 10), "int32"),
            "weights": tir.TensorSpec((1, 1, 10)),
            "conv_35": tir.TensorSpec((1, 16896, 4)),
            "state_35": tir.TensorSpec((1, 24, 128, 64)),
            "cache_sample": tir.TensorSpec((1, 1, 1, 128)),
        }
        return builder.finish(
            name,
            "llm",
            graph.build(
                {
                    "streams": after,
                    "latent": out_latent,
                    "shared": out_shared,
                    "indices": indices,
                    "weights": weights,
                    "conv_35": conv35_out,
                    "state_35": state35_out,
                    "cache_sample": cache_sample,
                }
            ),
            inputs,
            outputs,
        )
    if key == "t03":
        b36, b37 = BLOCKS[36], BLOCKS[37]
        inputs, graph, vals = stage_inputs(
            {
                "conv_37": tir.TensorSpec((1, 16896, 4)),
                "state_37": tir.TensorSpec((1, 24, 128, 64)),
            }
        )
        post36 = builder.stage(
            NemoChonkMoEPost(ffn_prefix=b36.ffn_prefix or "", bits=bits, sequence_length=1),
            prefix="b36",
        )
        streams = graph.call(post36, vals["streams"], vals["latent"], vals["shared"])
        pre37 = builder.stage(
            NemoChonkGDPMoEPre(
                attention_kind="gdp",
                attn_prefix=b37.attn_prefix,
                ffn_prefix=b37.ffn_prefix or "",
                bits=bits,
                layer_idx=int(b37.attn_prefix.split(".")[-1]),
            ),
            prefix="b37.pre",
        )
        after, out_latent, out_shared, scores, indices, conv_out, state_out = graph.call(
            pre37, streams, vals["current"], vals["conv_37"], vals["state_37"], outputs=7
        )
        weights = route_weight(graph, scores, indices, "b37.route")
        outputs = {
            "streams": tir.TensorSpec((1, 1, 9216)),
            "latent": tir.TensorSpec((1, 1, 768)),
            "shared": tir.TensorSpec((1, 1, 3072)),
            "indices": tir.TensorSpec((1, 1, 10), "int32"),
            "weights": tir.TensorSpec((1, 1, 10)),
            "conv_37": tir.TensorSpec((1, 16896, 4)),
            "state_37": tir.TensorSpec((1, 24, 128, 64)),
        }
        return builder.finish(
            name,
            "llm",
            graph.build(
                {
                    "streams": after,
                    "latent": out_latent,
                    "shared": out_shared,
                    "indices": indices,
                    "weights": weights,
                    "conv_37": conv_out,
                    "state_37": state_out,
                }
            ),
            inputs,
            outputs,
        )
    if key == "t04":
        b37, b38, b39 = BLOCKS[37], BLOCKS[38], BLOCKS[39]
        inputs, graph, vals = stage_inputs(
            {
                "conv_38": tir.TensorSpec((1, 16896, 4)),
                "state_38": tir.TensorSpec((1, 24, 128, 64)),
                "conv_39": tir.TensorSpec((1, 16896, 4)),
                "state_39": tir.TensorSpec((1, 24, 128, 64)),
            }
        )
        post37 = builder.stage(
            NemoChonkMoEPost(ffn_prefix=b37.ffn_prefix or "", bits=bits, sequence_length=1),
            prefix="b37",
        )
        streams = graph.call(post37, vals["streams"], vals["latent"], vals["shared"])
        dense38 = builder.stage(
            NemoChonkDenseBlock(
                attn_prefix=b38.attn_prefix,
                ffn_prefix=b38.ffn_prefix or "",
                bits=bits,
                layer_idx=int(b38.attn_prefix.split(".")[-1]),
            ),
            prefix="b38.block",
        )
        streams, conv38_out, state38_out = graph.call(
            dense38, streams, vals["current"], vals["conv_38"], vals["state_38"], outputs=3
        )
        dense39 = builder.stage(
            NemoChonkDenseBlock(
                attn_prefix=b39.attn_prefix,
                ffn_prefix=b39.ffn_prefix or "",
                bits=bits,
                layer_idx=int(b39.attn_prefix.split(".")[-1]),
            ),
            prefix="b39.block",
        )
        streams, conv39_out, state39_out = graph.call(
            dense39, streams, vals["current"], vals["conv_39"], vals["state_39"], outputs=3
        )
        head = builder.stage(NemoChonkHead(bits=bits), prefix="head")
        logits = graph.call(head, streams)
        argmax_stage = builder.stage(NemoChonkArgmax(), prefix="argmax")
        argmax = graph.call(argmax_stage, logits)
        readout = builder.stage(NemoChonkReadout(), prefix="readout")
        hidden = graph.call(readout, streams)
        outputs = {
            "logits": tir.TensorSpec((1, 1, 262144)),
            "hidden": tir.TensorSpec((1, 1, 3072)),
            "argmax": tir.TensorSpec((1, 1, 1), "int32"),
            "conv_38": tir.TensorSpec((1, 16896, 4)),
            "state_38": tir.TensorSpec((1, 24, 128, 64)),
            "conv_39": tir.TensorSpec((1, 16896, 4)),
            "state_39": tir.TensorSpec((1, 24, 128, 64)),
        }
        return builder.finish(
            name,
            "llm",
            graph.build(
                {
                    "logits": logits,
                    "hidden": hidden,
                    "argmax": argmax,
                    "conv_38": conv38_out,
                    "state_38": state38_out,
                    "conv_39": conv39_out,
                    "state_39": state39_out,
                }
            ),
            inputs,
            outputs,
        )
    raise KeyError(key)
