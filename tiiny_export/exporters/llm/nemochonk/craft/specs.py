"""SDK-free full-package component and build-group declarations."""

from __future__ import annotations

from collections.abc import Callable

from tiiny_export.exporters.common.component_spec import BucketSpec, ComponentSpec, CraftBuildGroup
from tiiny_export.exporters.llm.nemochonk.craft.layout import graph_keys
from tiiny_export.exporters.llm.nemochonk.specs import NemoChonkConfig


def build_component_specs(cfg: NemoChonkConfig, *, dflash: bool = False) -> list[ComponentSpec]:
    keys = graph_keys(dflash=dflash)
    return [
        ComponentSpec(
            name="llm",
            kind="craft",
            export_fn=None,
            buckets=tuple(BucketSpec(key=key) for key in (*keys["llm"], *keys["mtp"])),
        ),
        ComponentSpec(
            name="vision_encoder",
            kind="craft",
            export_fn=None,
            buckets=tuple(BucketSpec(key=key) for key in keys["vision_encoder"]),
        ),
    ]


def build_groups(
    cfg: NemoChonkConfig,
    *,
    export_fn: Callable,
    int8: bool = False,
    dflash_model_dir: str | None = None,
) -> list[CraftBuildGroup]:
    return [
        CraftBuildGroup(
            name="nemochonk",
            components=("llm", "vision_encoder"),
            export_fn=export_fn,
            params={
                "context_length": cfg.context_length,
                "bits": 8 if int8 else 4,
                "vision_patches": cfg.vision_patches,
                "expert_resident": cfg.expert_resident,
                "dflash_model_dir": dflash_model_dir,
            },
            checkpoint_configs=(),
        )
    ]
