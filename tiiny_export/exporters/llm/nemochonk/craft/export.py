"""Native Craft compilation pipeline for NemoChonk block probes."""

from __future__ import annotations

from pathlib import Path

import tiiny_ir as tir

from tiiny_export.exporters.common.craft import (
    CraftGraphSpec,
    default_llm_build_options,
    format_graph_name,
)
from tiiny_export.exporters.common.craft.pipeline import CraftExportPipeline, GraphEntry
from tiiny_export.exporters.llm.nemochonk.craft.graph import (
    build_dense_block_probe_graph,
    build_dense_dsa_full_probe_graph,
    build_dense_dsa_prod_probe_graph,
    build_dsa_decode_graph,
    build_dsa_moe_block_probe_graph,
    build_expert_graph,
    build_gdp_decode_graph,
    build_head_probe_graph,
    build_moe_probe_graph,
    build_mtp_probe_graph,
    build_sparse_dsa_prod_probe_graph,
    build_vision_block_probe_graph,
    build_vision_patch_embed_graph,
    build_vision_post_graph,
)
from tiiny_export.exporters.llm.nemochonk.craft.model import NemoChonkExpert
from tiiny_export.exporters.llm.nemochonk.craft.weights import NemoChonkWeightResolver


class NemoChonkCraftPipeline(CraftExportPipeline):
    """Compile NemoChonk graphs with consolidated-checkpoint weight resolution."""

    def __init__(
        self,
        *,
        model_dir: str | Path,
        model_name: str,
        sequence_length: int = 1,
        layer_idx: int = 5,
        expert_idx: int = 0,
        int8: bool = False,
        probe: str = "expert",
        context_length: int = 1024,
        top_k: int = 512,
    ) -> None:
        super().__init__(model_dir=model_dir, model_name=model_name)
        if probe not in (
            "expert",
            "gdp_decode",
            "dsa_decode",
            "sparse_dsa",
            "dense_dsa",
            "dense_dsa_full",
            "dense_verify_dsa",
            "moe",
            "mtp",
            "block_dense",
            "block_dsa_moe",
            "head",
            "vision_patch_embed",
            "vision_block",
            "vision_post",
        ):
            raise ValueError(f"unsupported NemoChonk probe {probe!r}")
        if probe in ("gdp_decode", "dsa_decode", "mtp", "block_dsa_moe", "head") and sequence_length != 1:
            raise ValueError(f"{probe} probe requires sequence_length=1")
        self.sequence_length = sequence_length
        self.layer_idx = layer_idx
        self.expert_idx = expert_idx
        self.bits = 8 if int8 else 4
        self.probe = probe
        self.context_length = int(context_length)
        self.top_k = int(top_k)

    def worker_kwargs(self) -> dict:
        return {
            **super().worker_kwargs(),
            "sequence_length": self.sequence_length,
            "layer_idx": self.layer_idx,
            "expert_idx": self.expert_idx,
            "int8": self.bits == 8,
            "probe": self.probe,
            "context_length": self.context_length,
            "top_k": self.top_k,
        }

    def create_resolver(self, weight_group, registry, params_cache_dir):
        del weight_group
        return NemoChonkWeightResolver(self.model_dir, registry, cache_dir=params_cache_dir)

    def compile_options(self) -> tir.BuildOptions:
        return default_llm_build_options(num_layers=1, cache_hmfp=False, jobs=4)

    def _graph_name(self) -> str:
        if self.probe == "expert":
            token = f"expert{self.layer_idx}e{self.expert_idx}_s{self.sequence_length}"
        elif self.probe == "gdp_decode":
            token = f"gdp{self.layer_idx}_decode"
        elif self.probe == "dsa_decode":
            token = f"dsa{self.layer_idx}_decode"
        elif self.probe == "sparse_dsa":
            token = f"sparse_dsa{self.layer_idx}_s{self.sequence_length}"
        elif self.probe == "dense_dsa":
            token = f"dense_dsa{self.layer_idx}_s{self.sequence_length}"
        elif self.probe == "dense_dsa_full":
            token = f"dense_dsa_full{self.layer_idx}_s{self.sequence_length}"
        elif self.probe == "dense_verify_dsa":
            token = f"dense_verify_dsa{self.layer_idx}_s{self.sequence_length}"
        elif self.probe == "moe":
            token = f"moe{self.layer_idx}_s{self.sequence_length}"
        elif self.probe == "mtp":
            token = "mtp_probe"
        elif self.probe == "block_dense":
            token = f"block_dense_s{self.sequence_length}"
        elif self.probe == "block_dsa_moe":
            token = "block_dsa_moe"
        elif self.probe == "head":
            token = "head_probe"
        elif self.probe == "vision_patch_embed":
            token = f"vision_patch_embed_{self.sequence_length}"
        elif self.probe == "vision_block":
            token = f"vision_block{self.layer_idx}_{self.sequence_length}"
        elif self.probe == "vision_post":
            token = f"vision_post_{self.sequence_length}"
        else:
            token = f"expert{self.layer_idx}e{self.expert_idx}_s{self.sequence_length}"
        component = "vision_encoder" if self.probe.startswith("vision_") else "llm"
        return format_graph_name(self.model_name, component, token)

    def graph_entries(self) -> tuple[GraphEntry, ...]:
        return (GraphEntry(self._graph_name(), self._build_graph_spec),)

    def _build_graph_spec(self) -> CraftGraphSpec:
        if self.probe == "gdp_decode":
            graph = build_gdp_decode_graph(layer_idx=self.layer_idx, bits=self.bits, name=self._graph_name())
        elif self.probe == "dsa_decode":
            graph = build_dsa_decode_graph(
                layer_idx=self.layer_idx,
                bits=self.bits,
                context_length=self.context_length,
                top_k=self.top_k,
                name=self._graph_name(),
            )
        elif self.probe == "sparse_dsa":
            graph = build_sparse_dsa_prod_probe_graph(
                layer_idx=self.layer_idx,
                bits=self.bits,
                context_length=self.context_length,
                top_k=self.top_k,
                sequence_length=self.sequence_length,
                name=self._graph_name(),
            )
        elif self.probe == "dense_dsa":
            graph = build_dense_dsa_prod_probe_graph(
                layer_idx=self.layer_idx,
                bits=self.bits,
                context_length=self.context_length,
                sequence_length=self.sequence_length,
                name=self._graph_name(),
            )
        elif self.probe in ("dense_dsa_full", "dense_verify_dsa"):
            graph = build_dense_dsa_full_probe_graph(
                layer_idx=self.layer_idx,
                bits=self.bits,
                context_length=self.context_length,
                sequence_length=self.sequence_length,
                verify=self.probe == "dense_verify_dsa",
                name=self._graph_name(),
            )
        elif self.probe == "moe":
            graph = build_moe_probe_graph(
                layer_idx=self.layer_idx,
                bits=self.bits,
                sequence_length=self.sequence_length,
                name=self._graph_name(),
            )
        elif self.probe == "mtp":
            graph = build_mtp_probe_graph(
                bits=self.bits,
                context_length=self.context_length,
                top_k=self.top_k,
                name=self._graph_name(),
            )
        elif self.probe == "block_dense":
            graph = build_dense_block_probe_graph(
                bits=self.bits, sequence_length=self.sequence_length, name=self._graph_name()
            )
        elif self.probe == "block_dsa_moe":
            graph = build_dsa_moe_block_probe_graph(bits=self.bits, name=self._graph_name())
        elif self.probe == "head":
            graph = build_head_probe_graph(bits=self.bits, name=self._graph_name())
        elif self.probe == "vision_patch_embed":
            graph = build_vision_patch_embed_graph(
                bits=self.bits,
                patches=self.sequence_length,
                name=self._graph_name(),
            )
        elif self.probe == "vision_block":
            graph = build_vision_block_probe_graph(
                layer_idx=self.layer_idx,
                bits=self.bits,
                patches=self.sequence_length,
                name=self._graph_name(),
            )
        elif self.probe == "vision_post":
            graph = build_vision_post_graph(
                bits=self.bits,
                patches=self.sequence_length,
                name=self._graph_name(),
            )
        else:
            graph = build_expert_graph(
                NemoChonkExpert(self.layer_idx, self.expert_idx, bits=self.bits),
                sequence_length=self.sequence_length,
                bits=self.bits,
                name=self._graph_name(),
            )
        return CraftGraphSpec(
            component=graph.component,
            bucket=self.sequence_length,
            name=graph.name,
            weight_group=graph.component,
            program=graph.program,
            registry=graph.registry,
            compile_options=self.compile_options(),
            inputs=graph.inputs,
            outputs=graph.outputs,
        )


def export_craft_bundle(
    *,
    model_dir: str,
    model_name: str,
    output_dir: str,
    cache_dir: str,
    sequence_length: int = 1,
    layer_idx: int = 5,
    expert_idx: int = 0,
    int8: bool = False,
    probe: str = "expert",
    context_length: int = 1024,
    top_k: int = 512,
    debug_dir: str | None = None,
):
    """Compile and materialize one NemoChonk block probe bundle."""
    pipeline = NemoChonkCraftPipeline(
        model_dir=model_dir,
        model_name=model_name,
        sequence_length=sequence_length,
        layer_idx=layer_idx,
        expert_idx=expert_idx,
        int8=int8,
        probe=probe,
        context_length=context_length,
        top_k=top_k,
    )
    return pipeline.export_bundle(output_dir=output_dir, cache_dir=cache_dir, debug_dir=debug_dir, max_concurrent=1)
