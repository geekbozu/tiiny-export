"""Nanbeige native Craft pipeline: target LLM graphs plus DFlash2 draft graphs."""

from __future__ import annotations

from functools import cached_property
from typing import Any

import tiiny_ir as tir

from tiiny_export.exporters.common.craft import (
    CraftExportPipeline,
    CraftGraphSpec,
    default_llm_build_options,
    format_graph_name,
    materialize_lookup_assets,
    run_pipeline_debug_cli,
    token_embedding_asset,
)

from .dflash import DFlashBlockGraph, DFlashConfig, DFlashCtxGraph
from .graph import NanbeigeGraph, NanbeigePrecision
from .large_ctx import install as install_large_ctx_guard
from .model import NanbeigeCraftConfig
from .weights import _make_weight_resolver


class NanbeigeCraftPipeline(CraftExportPipeline):
    """Declare target prefill/verify/decode graphs and (optionally) DFlash draft graphs."""

    def __init__(
        self,
        *,
        model_dir: str,
        model_name: str,
        context_length: int,
        input_sequence_lengths: tuple[int, ...] = (256, 8, 1),
        int8: bool = False,
        quant_groups: dict[str, Any] | None = None,
        cache_hmfp: bool = True,
        expected_num_layers: int | None = None,
        verify_length: int = 8,
        dflash_model_dir: str | None = None,
        dflash_taps: tuple[int, ...] = (1, 10, 22, 32, 40),
        dflash_ctx_lengths: tuple[int, ...] = (256, 8),
        dflash_block_size: int = 8,
    ) -> None:
        install_large_ctx_guard()
        super().__init__(model_dir=model_dir, model_name=model_name)
        self.context_length = int(context_length)
        self.input_sequence_lengths = tuple(int(length) for length in input_sequence_lengths)
        if not self.input_sequence_lengths or len(set(self.input_sequence_lengths)) != len(self.input_sequence_lengths):
            raise ValueError("require nonempty distinct sequence-length buckets")
        self.int8 = bool(int8)
        self.quant_groups = quant_groups
        self.cache_hmfp = bool(cache_hmfp)
        self.expected_num_layers = expected_num_layers
        self.verify_length = int(verify_length)
        self.dflash_model_dir = dflash_model_dir
        self.dflash_taps = tuple(int(v) for v in dflash_taps)
        self.dflash_ctx_lengths = tuple(int(v) for v in dflash_ctx_lengths)
        self.dflash_block_size = int(dflash_block_size)

    def worker_kwargs(self) -> dict[str, Any]:
        return {
            "model_dir": str(self.model_dir),
            "model_name": self.model_name,
            "context_length": self.context_length,
            "input_sequence_lengths": list(self.input_sequence_lengths),
            "int8": self.int8,
            "quant_groups": self.quant_groups,
            "cache_hmfp": self.cache_hmfp,
            "expected_num_layers": self.expected_num_layers,
            "verify_length": self.verify_length,
            "dflash_model_dir": self.dflash_model_dir,
            "dflash_taps": list(self.dflash_taps),
            "dflash_ctx_lengths": list(self.dflash_ctx_lengths),
            "dflash_block_size": self.dflash_block_size,
        }

    @cached_property
    def config(self) -> NanbeigeCraftConfig:
        cfg = NanbeigeCraftConfig.from_model_dir(self.model_dir)
        cfg.validate(context_length=self.context_length, sequence_lengths=self.input_sequence_lengths)
        if self.expected_num_layers is not None and cfg.logical_layers != self.expected_num_layers:
            raise ValueError(
                f"checkpoint has {cfg.logical_layers} logical layers "
                f"({cfg.num_hidden_layers} x {cfg.num_loops} loops), expected {self.expected_num_layers}"
            )
        return cfg

    @cached_property
    def precision(self) -> NanbeigePrecision:
        return NanbeigePrecision.from_quant(
            int8=self.int8, quant_groups=self.quant_groups, cache_hmfp=self.cache_hmfp
        )

    @cached_property
    def dflash_config(self) -> DFlashConfig | None:
        if not self.dflash_model_dir:
            return None
        cfg = DFlashConfig.from_model_dir(self.dflash_model_dir)
        cfg.validate(context_length=self.context_length, block_size=self.dflash_block_size)
        return cfg

    def create_resolver(self, weight_group: str, registry, params_cache_dir):
        del weight_group
        resolver_cls = _make_weight_resolver()
        extra = [self.dflash_model_dir] if self.dflash_model_dir else []
        return resolver_cls(self.model_dir, registry, cache_dir=params_cache_dir, extra_dirs=extra)

    def _compile_options(self, num_layers: int, *, cache_hmfp: bool) -> tir.BuildOptions:
        return default_llm_build_options(num_layers=num_layers, cache_hmfp=cache_hmfp)

    def _entries(self) -> list[tuple[str, Any]]:
        entries: list[tuple[str, Any]] = []
        dflash = self.dflash_config is not None
        taps = self.dflash_taps if dflash else ()
        for length in self.input_sequence_lengths:
            verify = length == self.verify_length
            decode = length == 1
            graph_taps = () if decode else taps
            name = format_graph_name(self.model_name, "llm", f"ctx{self.context_length}_s{length}")

            def build_target(length=length, verify=verify, graph_taps=graph_taps):
                graph = NanbeigeGraph(
                    self.config, length, self.context_length, self.precision, verify=verify, taps=graph_taps
                )
                return CraftGraphSpec(
                    component="llm",
                    bucket=length,
                    name=format_graph_name(self.model_name, "llm", f"ctx{self.context_length}_s{length}"),
                    weight_group="llm",
                    program=graph.definition.program,
                    registry=graph.definition.weight_registry,
                    compile_options=self._compile_options(self.config.logical_layers, cache_hmfp=self.cache_hmfp),
                )

            entries.append((name, build_target))
            if dflash and verify:
                greedy_name = format_graph_name(
                    self.model_name, "llm", f"ctx{self.context_length}_s{length}_greedy"
                )

                def build_greedy(length=length, graph_taps=graph_taps):
                    graph = NanbeigeGraph(
                        self.config,
                        length,
                        self.context_length,
                        self.precision,
                        verify=True,
                        taps=graph_taps,
                        argmax=True,
                    )
                    return CraftGraphSpec(
                        component="llm",
                        bucket=f"greedy{length}",
                        name=format_graph_name(
                            self.model_name, "llm", f"ctx{self.context_length}_s{length}_greedy"
                        ),
                        weight_group="llm",
                        program=graph.definition.program,
                        registry=graph.definition.weight_registry,
                        compile_options=self._compile_options(self.config.logical_layers, cache_hmfp=self.cache_hmfp),
                    )

                entries.append((greedy_name, build_greedy))
        if dflash:
            dcfg = self.dflash_config
            for length in self.dflash_ctx_lengths:
                name = format_graph_name(self.model_name, "dflash", f"ctx{length}")

                def build_ctx(length=length):
                    graph = DFlashCtxGraph(dcfg, length, self.context_length, self.precision)
                    return CraftGraphSpec(
                        component="dflash",
                        bucket=f"ctx{length}",
                        name=format_graph_name(self.model_name, "dflash", f"ctx{length}"),
                        weight_group="llm",
                        program=graph.definition.program,
                        registry=graph.definition.weight_registry,
                        compile_options=self._compile_options(dcfg.num_hidden_layers, cache_hmfp=True),
                    )

                entries.append((name, build_ctx))
            block_name = format_graph_name(self.model_name, "dflash", f"block{self.dflash_block_size}")

            def build_block():
                graph = DFlashBlockGraph(dcfg, self.dflash_block_size, self.context_length, self.precision)
                return CraftGraphSpec(
                    component="dflash",
                    bucket=f"block{self.dflash_block_size}",
                    name=format_graph_name(self.model_name, "dflash", f"block{self.dflash_block_size}"),
                    weight_group="llm",
                    program=graph.definition.program,
                    registry=graph.definition.weight_registry,
                    compile_options=self._compile_options(dcfg.num_hidden_layers, cache_hmfp=True),
                )

            entries.append((block_name, build_block))
        return entries

    def build_graphs(self) -> list[CraftGraphSpec]:
        return [build() for _, build in self._entries()]

    def build_graph(self, graph_name: str) -> CraftGraphSpec | None:
        for name, build in self._entries():
            if name == graph_name:
                return build()
        return None

    def lookup_assets(self):
        return token_embedding_asset(vocab_size=self.config.vocab_size, hidden_size=self.config.hidden_size)

    def materialize_assets(self, weight_group: str, resolver, bundle_root):
        del weight_group
        lookups = self.lookup_assets()
        if not lookups:
            return {}
        written = materialize_lookup_assets(resolver, lookups, bundle_root)
        return {"llm": written}


def export_craft_bundle(
    *,
    model_dir: str,
    model_name: str,
    output_dir: str,
    cache_dir: str,
    context_length: int,
    input_sequence_lengths: tuple[int, ...] = (256, 8, 1),
    int8: bool = False,
    quant_groups: dict[str, Any] | None = None,
    cache_hmfp: bool = True,
    expected_num_layers: int | None = None,
    verify_length: int = 8,
    dflash_model_dir: str | None = None,
    dflash_taps: tuple[int, ...] = (1, 10, 22, 32, 40),
    dflash_ctx_lengths: tuple[int, ...] = (256, 8),
    dflash_block_size: int = 8,
    debug_dir: str | None = None,
):
    """Build and materialize Nanbeige's CraftBundle; the main pipeline owns publication."""
    pipeline = NanbeigeCraftPipeline(
        model_dir=model_dir,
        model_name=model_name,
        context_length=context_length,
        input_sequence_lengths=input_sequence_lengths,
        int8=int8,
        quant_groups=quant_groups,
        cache_hmfp=cache_hmfp,
        expected_num_layers=expected_num_layers,
        verify_length=verify_length,
        dflash_model_dir=dflash_model_dir,
        dflash_taps=dflash_taps,
        dflash_ctx_lengths=dflash_ctx_lengths,
        dflash_block_size=dflash_block_size,
    )
    return pipeline.export_bundle(output_dir=output_dir, cache_dir=cache_dir, debug_dir=debug_dir)


def main(argv: list[str] | None = None):
    return run_pipeline_debug_cli(NanbeigeCraftPipeline, argv=argv)


if __name__ == "__main__":
    main()
