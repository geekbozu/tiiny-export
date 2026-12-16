"""SDK-free declarations for the native Nanbeige LLM and optional DFlash draft."""

from __future__ import annotations

from collections.abc import Callable

from tiiny_export.exporters.common.component_spec import BucketSpec, ComponentSpec, CraftBuildGroup

from ..specs import NanbeigeConfig


def build_component_specs(cfg: NanbeigeConfig, *, dflash: bool = False) -> list[ComponentSpec]:
    llm_buckets = [BucketSpec(key=length) for length in cfg.input_sequence_lengths]
    if dflash:
        llm_buckets.append(BucketSpec(key=f"greedy{cfg.dflash_block_size}"))
    specs = [
        ComponentSpec(
            name="llm",
            kind="craft",
            export_fn=None,
            buckets=tuple(llm_buckets),
        ),
    ]
    if dflash:
        dflash_buckets = [*(f"ctx{length}" for length in cfg.dflash_ctx_lengths), f"block{cfg.dflash_block_size}"]
        specs.append(
            ComponentSpec(
                name="dflash",
                kind="craft",
                export_fn=None,
                buckets=tuple(BucketSpec(key=key) for key in dflash_buckets),
            )
        )
    return specs


def build_groups(
    cfg: NanbeigeConfig,
    *,
    export_fn: Callable,
    int8: bool = False,
    quant_groups: dict | None = None,
    dflash_model_dir: str | None = None,
) -> list[CraftBuildGroup]:
    components = ("llm", "dflash") if dflash_model_dir else ("llm",)
    params = dict(
        context_length=cfg.context_length,
        input_sequence_lengths=cfg.input_sequence_lengths,
        cache_hmfp=True,
        expected_num_layers=cfg.llm_layers,
        int8=int8,
        quant_groups=quant_groups,
        verify_length=cfg.dflash_block_size,
        dflash_model_dir=dflash_model_dir,
        dflash_taps=cfg.dflash_taps,
        dflash_ctx_lengths=cfg.dflash_ctx_lengths,
        dflash_block_size=cfg.dflash_block_size,
    )
    return [
        CraftBuildGroup(
            name="llm",
            components=components,
            export_fn=export_fn,
            params=params,
            checkpoint_configs=("config.json",),
        )
    ]
