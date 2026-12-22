"""Native full-package Craft pipeline for NemoChonk (text, vision, MTP)."""

from __future__ import annotations

from functools import cached_property
from pathlib import Path
from typing import Any

import tiiny_ir as tir

from tiiny_export.exporters.common.craft import (
    CraftGraphSpec,
    LookupAsset,
    QuantPrecision,
    default_llm_build_options,
    format_graph_name,
    materialize_lookup_assets,
)
from tiiny_export.exporters.common.craft.pipeline import CraftExportPipeline, GraphEntry
from tiiny_export.exporters.llm.nemochonk.craft import graph as graph_builders
from tiiny_export.exporters.llm.nemochonk.craft.dflash import DFlashBlockGraph, DFlashConfig, DFlashCtxGraph
from tiiny_export.exporters.llm.nemochonk.craft.fused import (
    build_fused_chunk_graph,
    build_pre33_packed_graph,
    build_tail_fused_graph,
    chunk_blocks,
)
from tiiny_export.exporters.llm.nemochonk.craft.prefill import (
    PREFILL_SEQUENCE_LENGTH,
    build_prefix_prefill_graph,
    build_tail_prefill_graph,
)
from tiiny_export.exporters.llm.nemochonk.craft.verify import (
    build_mtp_prime_graph,
    build_prefix_verify_graph,
    build_tail_verify_graph,
)
from tiiny_export.exporters.llm.nemochonk.craft.weights import NemoChonkWeightResolver
from tiiny_export.exporters.llm.nemochonk.layout import (
    DFLASH_BLOCK_SIZE,
    DFLASH_CACHE_CAPACITY,
    DFLASH_KEYS,
    MTP_PRIME_SEQUENCE_LENGTH,
    PREFILL_LARGE_KEYS,
    PREFILL_LARGE_SEQUENCE_LENGTH,
    PREFIX_BLOCKS,
    PREFIX_PREFILL_KEY,
    PREFIX_VERIFY_CHUNK_SPANS,
    TAIL_FUSED_KEYS,
    TAIL_PREFILL_KEYS,
    VERIFY_GRAPH_KEY_INFO,
    VERIFY_SEQUENCE_LENGTH,
    graph_keys,
    sparse_scan_info,
)


class NemoChonkFullCraftPipeline(CraftExportPipeline):
    """Declare every full-package graph and materialize text+vision+MTP weights."""

    def __init__(
        self,
        *,
        model_dir: str | Path,
        model_name: str,
        context_length: int = 262144,
        bits: int = 4,
        vision_patches: int = 512,
        expert_resident: int = 0,
        dflash_model_dir: str | None = None,
    ) -> None:
        super().__init__(model_dir=model_dir, model_name=model_name)
        self.context_length = int(context_length)
        self.bits = int(bits)
        self.vision_patches = int(vision_patches)
        self.expert_resident = int(expert_resident)
        self.dflash_model_dir = dflash_model_dir or None
        if self.bits not in (4, 8):
            raise ValueError("bits must be 4 or 8")
        if self.vision_patches < 512 or self.vision_patches % 64:
            raise ValueError("vision patch count must be >= 512 and a multiple of 64")
        if self.expert_resident < 0 or self.expert_resident > 512:
            raise ValueError("resident expert count must be in [0, 512]")
        from .moe_sharding import install_deterministic_moe_sharding

        install_deterministic_moe_sharding()

    def worker_kwargs(self) -> dict[str, Any]:
        return {
            "model_dir": str(self.model_dir),
            "model_name": self.model_name,
            "context_length": self.context_length,
            "bits": self.bits,
            "vision_patches": self.vision_patches,
            "expert_resident": self.expert_resident,
            "dflash_model_dir": self.dflash_model_dir,
        }

    @cached_property
    def dflash_config(self) -> DFlashConfig | None:
        if not self.dflash_model_dir:
            return None
        config = DFlashConfig.from_model_dir(self.dflash_model_dir)
        config.validate(context_length=self.context_length, block_size=DFLASH_BLOCK_SIZE)
        if config.sliding_window <= 0:
            raise ValueError("DFlash sliding_window must be positive")
        return config

    def create_resolver(self, weight_group, registry, params_cache_dir):
        del weight_group
        extra = (self.dflash_model_dir,) if self.dflash_model_dir else ()
        return NemoChonkWeightResolver(
            self.model_dir, registry, cache_size=0, cache_dir=params_cache_dir, extra_dirs=extra
        )

    def compile_options(self) -> tir.BuildOptions:
        return default_llm_build_options(num_layers=1, cache_hmfp=False, jobs=4)

    def _resident_for_key(self, key: str) -> int:
        del key
        return self.expert_resident

    def _component_and_weight(self, key: str) -> tuple[str, str]:
        return ("vision_encoder", "vision_encoder") if key.startswith("v_") else ("llm", "llm")

    def _build_key(self, key: str) -> CraftGraphSpec:
        component, weight_group = self._component_and_weight(key)
        name = format_graph_name(self.model_name, component, key)
        base_key, scan_length = sparse_scan_info(key)
        if key in DFLASH_KEYS:
            dcfg = self.dflash_config
            if dcfg is None:
                raise RuntimeError(f"{key} requested without dflash_model_dir")
            precision = QuantPrecision(
                attention_weights=self.bits,
                ffn_weights=self.bits,
                head_weights=8,
                attention_qkvp=8,
            )
            if key.startswith("dctx"):
                length = int(key.removeprefix("dctx"))
                graph = DFlashCtxGraph(dcfg, length, self.context_length, DFLASH_CACHE_CAPACITY, precision)
            else:
                graph = DFlashBlockGraph(
                    dcfg, DFLASH_BLOCK_SIZE, self.context_length, DFLASH_CACHE_CAPACITY, precision
                )
            definition = graph.definition
            return CraftGraphSpec(
                component="llm",
                bucket=key,
                name=name,
                weight_group="llm",
                program=definition.program,
                registry=definition.weight_registry,
                compile_options=default_llm_build_options(
                    num_layers=dcfg.num_hidden_layers, cache_hmfp=False, jobs=4
                ),
            )
        if key == "head":
            graph = graph_builders.build_head_probe_graph(bits=self.bits, name=name)
        elif key == "readout":
            graph = graph_builders.build_readout_graph(name=name)
        elif key == "mtp_pre":
            graph = graph_builders.build_mtp_pre_graph(
                bits=self.bits,
                context_length=self.context_length,
                top_k=self.context_length,
                name=name,
            )
        elif key == "mtp_moe":
            graph = graph_builders.build_resident_moe_graph(
                prefix="mtp_layers.0",
                bits=self.bits,
                component="llm",
                name=name,
                resident=self.expert_resident,
            )
        elif key == "mtp_post":
            graph = graph_builders.build_mtp_post_graph(bits=self.bits, name=name)
        elif key == "mtp_post_hidden":
            graph = graph_builders.build_mtp_post_hidden_graph(bits=self.bits, name=name)
        elif key == "mtp_post_argmax":
            graph = graph_builders.build_mtp_post_argmax_graph(bits=self.bits, name=name)
        elif key == "mtp_prime":
            graph = build_mtp_prime_graph(
                bits=self.bits,
                context_length=self.context_length,
                sequence_length=MTP_PRIME_SEQUENCE_LENGTH,
                name=name,
            )
        elif key == "v_patch":
            graph = graph_builders.build_vision_patch_embed_graph(
                bits=8 if self.bits == 8 else 8,
                patches=self.vision_patches,
                name=name,
            )
        elif key == "v_post":
            graph = graph_builders.build_vision_post_graph(
                bits=8,
                patches=self.vision_patches,
                name=name,
            )
        elif key.startswith("v_b"):
            layer_idx = int(key.removeprefix("v_b"))
            graph = graph_builders.build_vision_block_graph(
                layer_idx=layer_idx,
                bits=8,
                patches=self.vision_patches,
                name=name,
            )
        elif key in chunk_blocks() or base_key == "cpre_sparse":
            graph = build_fused_chunk_graph(
                PREFIX_BLOCKS,
                bits=self.bits,
                context_length=self.context_length,
                sparse=base_key == "cpre_sparse",
                scan_length=scan_length,
                name=name,
            )
        elif key in TAIL_FUSED_KEYS or base_key == "t02_sparse":
            fused_key = "t02" if base_key == "t02_sparse" else key
            graph = build_tail_fused_graph(
                fused_key,
                bits=self.bits,
                context_length=self.context_length,
                resident=self._resident_for_key(fused_key),
                sparse=base_key == "t02_sparse",
                scan_length=scan_length,
                name=name,
            )
        elif key == "b33_pre":
            graph = build_pre33_packed_graph(bits=self.bits, name=name)
        elif key in (PREFIX_PREFILL_KEY, "ppre_512") or base_key == "ppre_sparse":
            graph = build_prefix_prefill_graph(
                bits=self.bits,
                context_length=self.context_length,
                sequence_length=(
                    PREFILL_LARGE_SEQUENCE_LENGTH if key.endswith("_512") else PREFILL_SEQUENCE_LENGTH
                ),
                sparse=base_key == "ppre_sparse",
                scan_length=scan_length,
                name=name,
            )
        elif (
            key in (*TAIL_PREFILL_KEYS, *PREFILL_LARGE_KEYS[1:])
            or base_key == "pt34_post_35_36_pre_sparse"
        ):
            large = key.endswith("_512")
            sparse_tail = base_key == "pt34_post_35_36_pre_sparse"
            tail_key = (
                "pt34_post_35_36_pre"
                if sparse_tail
                else (key.removesuffix("_512") if large else key)
            )
            graph = build_tail_prefill_graph(
                tail_key,
                bits=self.bits,
                context_length=self.context_length,
                resident=self._resident_for_key(tail_key),
                sparse=sparse_tail,
                sequence_length=(
                    PREFILL_LARGE_SEQUENCE_LENGTH if large else PREFILL_SEQUENCE_LENGTH
                ),
                scan_length=scan_length,
                name=name,
            )
        elif key in VERIFY_GRAPH_KEY_INFO or base_key in ("vpre_sparse", "vt34_post_35_36_pre_sparse"):
            if key in VERIFY_GRAPH_KEY_INFO:
                verify_logical, verify_depth = VERIFY_GRAPH_KEY_INFO[key]
            else:
                verify_logical, verify_depth = base_key, VERIFY_SEQUENCE_LENGTH
            if verify_logical in PREFIX_VERIFY_CHUNK_SPANS or verify_logical == "vpre_sparse":
                block_start, block_count = PREFIX_VERIFY_CHUNK_SPANS.get(
                    verify_logical, (0, len(PREFIX_BLOCKS))
                )
                graph = build_prefix_verify_graph(
                    bits=self.bits,
                    context_length=self.context_length,
                    sequence_length=verify_depth,
                    block_start=block_start,
                    block_count=block_count,
                    sparse=verify_logical == "vpre_sparse",
                    scan_length=scan_length,
                    name=name,
                )
            else:
                sparse_tail = verify_logical == "vt34_post_35_36_pre_sparse"
                tail_logical = "vt34_post_35_36_pre" if sparse_tail else verify_logical
                graph = build_tail_verify_graph(
                    tail_logical,
                    bits=self.bits,
                    context_length=self.context_length,
                    resident=self._resident_for_key(tail_logical),
                    sequence_length=verify_depth,
                    sparse=sparse_tail,
                    scan_length=scan_length,
                    name=name,
                )
        else:
            raise ValueError(f"unknown NemoChonk graph key {key!r}")
        return CraftGraphSpec(
            component=graph.component,
            bucket=key,
            name=name,
            weight_group=weight_group,
            program=graph.program,
            registry=graph.registry,
            compile_options=self.compile_options(),
            inputs=graph.inputs,
            outputs=graph.outputs,
        )

    def _keys(self) -> dict[str, list[str]]:
        return graph_keys(dflash=self.dflash_model_dir is not None)

    def graph_entries(self) -> tuple[GraphEntry, ...]:
        keys = self._keys()
        names: list[str] = [*keys["llm"], *keys["mtp"], *keys["vision_encoder"]]
        return tuple(GraphEntry(self._name_for_key(key), lambda key=key: self._build_key(key)) for key in names)

    def _name_for_key(self, key: str) -> str:
        component, _ = self._component_and_weight(key)
        return format_graph_name(self.model_name, component, key)

    def build_graph(self, graph_name: str) -> CraftGraphSpec | None:
        keys = self._keys()
        for key in (*keys["llm"], *keys["mtp"], *keys["vision_encoder"]):
            if self._name_for_key(key) == graph_name:
                return self._build_key(key)
        return None

    def lookup_assets(self) -> dict[str, LookupAsset]:
        return {
            "token_embedding.safetensors": LookupAsset(
                source="tok_embeddings.weight", shape=(262144, 3072)
            )
        }

    def materialize_assets(self, weight_group: str, resolver, bundle_root):
        if weight_group != "llm":
            return {}
        written = materialize_lookup_assets(resolver, self.lookup_assets(), bundle_root)
        import os

        if os.environ.get("NEMOCHONK_CPU_EXPERT_FORMAT", "mxfp4") == "mxfp4":
            from .mxfp4_asset import materialize_mxfp4_asset

            written.update(materialize_mxfp4_asset(resolver, bundle_root, resident=self.expert_resident))
        else:
            from .int8_asset import materialize_int8_asset

            written.update(materialize_int8_asset(resolver, bundle_root, resident=self.expert_resident))
        return {"llm": written}


def export_full_bundle(
    *,
    model_dir: str,
    model_name: str,
    output_dir: str,
    cache_dir: str,
    context_length: int = 262144,
    bits: int = 4,
    vision_patches: int = 512,
    expert_resident: int = 0,
    dflash_model_dir: str | None = None,
    debug_dir: str | None = None,
    max_concurrent: int | None = None,
):
    pipeline = NemoChonkFullCraftPipeline(
        model_dir=model_dir,
        model_name=model_name,
        context_length=context_length,
        bits=bits,
        vision_patches=vision_patches,
        expert_resident=expert_resident,
        dflash_model_dir=dflash_model_dir,
    )
    return pipeline.export_bundle(
        output_dir=output_dir,
        cache_dir=cache_dir,
        debug_dir=debug_dir,
        max_concurrent=max_concurrent,
    )
