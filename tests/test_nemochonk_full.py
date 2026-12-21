"""Full-package NemoChonk graph declarations (no checkpoint reads)."""

from __future__ import annotations

import pytest

from tiiny_craft.weights.registry import BindingRegistry
from tiiny_export.exporters.llm.nemochonk.craft.full_export import NemoChonkFullCraftPipeline
from tiiny_export.exporters.llm.nemochonk.craft.specs import build_component_specs
from tiiny_export.exporters.llm.nemochonk.layout import graph_keys
from tiiny_export.exporters.llm.nemochonk.specs import MODELS


def test_full_declarations_cover_text_vision_and_mtp() -> None:
    cfg = MODELS["nemochonk_nano_95b_a7b"]
    specs = build_component_specs(cfg)
    keys = graph_keys()
    by_name = {spec.name: spec for spec in specs}
    assert {bucket.key for bucket in by_name["llm"].buckets} == set((*keys["llm"], *keys["mtp"]))
    assert {bucket.key for bucket in by_name["vision_encoder"].buckets} == set(keys["vision_encoder"])
    assert cfg.expert_resident < 512
    assert keys["llm"] == [
        "cpre",
        "cpre_sparse",
        "b33_pre",
        "t01",
        "t02",
        "t03",
        "t04",
        "t02_sparse",
        "ppre",
        "ppre_sparse",
        "pt33_pre",
        "pt33_post_34_pre",
        "pt34_post_35_36_pre",
        "pt36_post_37_pre",
        "pt37_post_38_39_head",
        "ppre_512",
        "pt33_pre_512",
        "pt33_post_34_pre_512",
        "pt34_post_35_36_pre_512",
        "pt36_post_37_pre_512",
        "pt37_post_38_39_head_512",
        "pt34_post_35_36_pre_sparse",
        "vpre_0",
        "vpre_1",
        "vpre_2",
        "vpre_3",
        "vpre_4",
        "vpre_sparse",
        "vt33_pre",
        "vt33_post_34_pre",
        "vt34_post_35_36_pre",
        "vt36_post_37_pre",
        "vt37_post_38_39_head",
        "vt34_post_35_36_pre_sparse",
        "cpre_sparse_4k",
        "cpre_sparse_16k",
        "cpre_sparse_64k",
        "t02_sparse_4k",
        "t02_sparse_16k",
        "t02_sparse_64k",
        "ppre_sparse_4k",
        "ppre_sparse_16k",
        "ppre_sparse_64k",
        "pt34_post_35_36_pre_sparse_4k",
        "pt34_post_35_36_pre_sparse_16k",
        "pt34_post_35_36_pre_sparse_64k",
        "vpre_sparse_4k",
        "vpre_sparse_16k",
        "vpre_sparse_64k",
        "vt34_post_35_36_pre_sparse_4k",
        "vt34_post_35_36_pre_sparse_16k",
        "vt34_post_35_36_pre_sparse_64k",
    ]
    assert len(keys["mtp"]) == 5
    assert len(keys["vision_encoder"]) == 32


def test_full_graph_bindings_merge_per_component() -> None:
    pipeline = NemoChonkFullCraftPipeline(model_dir="/nonexistent", model_name="nemochonk", context_length=262144)
    keys = graph_keys()
    for component, members in (
        ("llm", (*keys["llm"], *keys["mtp"])),
        ("vision_encoder", keys["vision_encoder"]),
    ):
        registries = [pipeline.build_graph(pipeline._name_for_key(key)).registry for key in members]
        merged = BindingRegistry.merge(registries)
        assert len(merged.catalog()) > 0


def test_runtime_layout_matches_exporter_layout() -> None:
    pytest.importorskip("tiiny_example")
    from tiiny_example.llm.nemochonk.layout import BLOCKS as runtime_blocks

    from tiiny_export.exporters.llm.nemochonk.layout import BLOCKS as exporter_blocks

    expected = tuple(
        (block.index, block.attention, block.attn_prefix, block.ffn_kind, block.ffn_prefix)
        for block in exporter_blocks
    )
    assert runtime_blocks == expected
