"""Validate ComponentSpec, CraftBuildGroup, and default quantization across all model types."""

from __future__ import annotations

import importlib
from pathlib import Path

from tiiny_export.exporters import registry
from tiiny_export.exporters.common.craft.build import craft_build_groups


KNOWN_SDK_INIT_BLOCKED: set[str] = set()

# Baseline quantization_options(int8=False/True) for image_gen models (R6 lock).
BASELINE_IMAGE_GEN_QUANT = {
    "image_gen.anima": {
        "w4": {
            "text_encoder": {"bits": 4, "attention_bits": 4, "ffn_bits": 4},
            "transformer": {"bits": 4, "attention_bits": 4, "ffn_bits": 4},
            "vae": {"bits": 4},
        },
        "w8": {
            "text_encoder": {"bits": 8, "attention_bits": 8, "ffn_bits": 8},
            "transformer": {"bits": 8, "attention_bits": 8, "ffn_bits": 8},
            "vae": {"bits": 8},
        },
    },
    "image_gen.ernie_image": {
        "w4": {
            "text_encoder": {"bits": 4, "attention_bits": 4, "ffn_bits": 4},
            "transformer": {"bits": 4, "attention_bits": 4, "ffn_bits": 4},
            "vae": {"bits": 4},
        },
        "w8": {
            "text_encoder": {"bits": 8, "attention_bits": 8, "ffn_bits": 8},
            "transformer": {"bits": 8, "attention_bits": 8, "ffn_bits": 8},
            "vae": {"bits": 8},
        },
    },
    "image_gen.flux": {
        "w4": {
            "text_encoder": {"bits": 4, "attention_bits": 4, "ffn_bits": 4},
            "transformer": {"bits": 4, "attention_bits": 4, "ffn_bits": 4},
            "vae": {"bits": 4},
            "vae_encoder": {"bits": 4},
        },
        "w8": {
            "text_encoder": {"bits": 8, "attention_bits": 8, "ffn_bits": 8},
            "transformer": {"bits": 8, "attention_bits": 8, "ffn_bits": 8},
            "vae": {"bits": 8},
            "vae_encoder": {"bits": 8},
        },
    },
    "image_gen.flux3_klein": {
        "w4": {
            "text_encoder": {"bits": 4, "attention_bits": 4, "ffn_bits": 4},
            "transformer_image_stream": {"bits": 4, "attention_bits": 4, "ffn_bits": 4},
            "transformer_reference_stream": {"bits": 4, "attention_bits": 4, "ffn_bits": 4},
            "transformer_text_stream": {"bits": 4, "attention_bits": 4, "ffn_bits": 4},
            "transformer_joint": {"bits": 4, "attention_bits": 4, "ffn_bits": 4},
            "transformer_output": {"bits": 4},
            "vae_decoder": {"bits": 4},
            "vae_encoder": {"bits": 4},
        },
        "w8": {
            "text_encoder": {"bits": 8, "attention_bits": 8, "ffn_bits": 8},
            "transformer_image_stream": {"bits": 8, "attention_bits": 8, "ffn_bits": 8},
            "transformer_reference_stream": {"bits": 8, "attention_bits": 8, "ffn_bits": 8},
            "transformer_text_stream": {"bits": 8, "attention_bits": 8, "ffn_bits": 8},
            "transformer_joint": {"bits": 8, "attention_bits": 8, "ffn_bits": 8},
            "transformer_output": {"bits": 8},
            "vae_decoder": {"bits": 8},
            "vae_encoder": {"bits": 8},
        },
    },
    "image_gen.hidream_o1_image": {
        "w4": {
            "text_prefill": {"bits": 4, "attention_bits": 4, "ffn_bits": 4},
            "denoiser": {"bits": 4, "attention_bits": 4, "ffn_bits": 4},
            "reference_text_prefill": {"bits": 4, "attention_bits": 4, "ffn_bits": 4},
            "reference_denoiser": {"bits": 4, "attention_bits": 4, "ffn_bits": 4},
            "vision": {"bits": 4, "attention_bits": 4, "ffn_bits": 4},
        },
        "w8": {
            "text_prefill": {"bits": 8, "attention_bits": 8, "ffn_bits": 8},
            "denoiser": {"bits": 8, "attention_bits": 8, "ffn_bits": 8},
            "reference_text_prefill": {"bits": 8, "attention_bits": 8, "ffn_bits": 8},
            "reference_denoiser": {"bits": 8, "attention_bits": 8, "ffn_bits": 8},
            "vision": {"bits": 8, "attention_bits": 8, "ffn_bits": 8},
        },
    },
    "image_gen.krea2": {
        "w4": {
            "text_encoder": {"bits": 4, "attention_bits": 4, "ffn_bits": 4},
            "transformer": {"bits": 4, "attention_bits": 4, "ffn_bits": 4},
            "vae": {"bits": 4},
        },
        "w8": {
            "text_encoder": {"bits": 8, "attention_bits": 8, "ffn_bits": 8},
            "transformer": {"bits": 8, "attention_bits": 8, "ffn_bits": 8},
            "vae": {"bits": 8},
        },
    },
    "image_gen.minimax_h3_image": {
        "w4": {
            "vision_encoder": {"bits": 4, "attention_bits": 4, "ffn_bits": 4},
            "text_encoder": {"bits": 8, "attention_bits": 8, "ffn_bits": 8, "refiner_bits": 8},
            "image_projection": {"bits": 4},
            "denoiser": {"bits": 4, "attention_bits": 4, "ffn_bits": 4, "sensitive_bits": 8},
            "vae_encode": {"bits": 4},
            "vae_decode": {"bits": 4},
        },
        "w8": {
            "vision_encoder": {"bits": 8, "attention_bits": 8, "ffn_bits": 8},
            "text_encoder": {"bits": 8, "attention_bits": 8, "ffn_bits": 8, "refiner_bits": 8},
            "image_projection": {"bits": 8},
            "denoiser": {"bits": 8, "attention_bits": 8, "ffn_bits": 8, "sensitive_bits": 8},
            "vae_encode": {"bits": 8},
            "vae_decode": {"bits": 8},
        },
    },
    "image_gen.moss_image": {
        "w4": {
            "text_encoder": {"bits": 4, "attention_bits": 4, "ffn_bits": 4},
            "transformer": {"bits": 4, "attention_bits": 4, "ffn_bits": 4},
            "vae": {"bits": 4},
        },
        "w8": {
            "text_encoder": {"bits": 8, "attention_bits": 8, "ffn_bits": 8},
            "transformer": {"bits": 8, "attention_bits": 8, "ffn_bits": 8},
            "vae": {"bits": 8},
        },
    },
    "image_gen.qwenimage21": {
        "w4": {
            "text_encoder": {"bits": 4, "attention_bits": 4, "ffn_bits": 4},
            "vision": {"bits": 4, "attention_bits": 4, "ffn_bits": 4},
            "transformer": {"bits": 4, "attention_bits": 4, "ffn_bits": 4},
            "vae": {"bits": 4},
        },
        "w8": {
            "text_encoder": {"bits": 8, "attention_bits": 8, "ffn_bits": 8},
            "vision": {"bits": 8, "attention_bits": 8, "ffn_bits": 8},
            "transformer": {"bits": 8, "attention_bits": 8, "ffn_bits": 8},
            "vae": {"bits": 8},
        },
    },
    "image_gen.sensenova": {
        "w4": {
            "text_prefill": {"bits": 4, "attention_bits": 4, "ffn_bits": 4},
            "text_decode": {"bits": 4, "attention_bits": 4, "ffn_bits": 4},
            "image_condition_prefill": {"bits": 4, "attention_bits": 4, "ffn_bits": 4},
            "image_llm_core": {"bits": 4, "attention_bits": 4, "ffn_bits": 4},
            "denoiser": {"bits": 4, "attention_bits": 4, "ffn_bits": 4},
        },
        "w8": {
            "text_prefill": {"bits": 8, "attention_bits": 8, "ffn_bits": 8},
            "text_decode": {"bits": 8, "attention_bits": 8, "ffn_bits": 8},
            "image_condition_prefill": {"bits": 8, "attention_bits": 8, "ffn_bits": 8},
            "image_llm_core": {"bits": 8, "attention_bits": 8, "ffn_bits": 8},
            "denoiser": {"bits": 8, "attention_bits": 8, "ffn_bits": 8},
        },
    },
    "image_gen.stable_diffusion_3_5": {
        "w4": {
            "clip_l": {"bits": 4, "attention_bits": 4, "ffn_bits": 4},
            "clip_g": {"bits": 4, "attention_bits": 4, "ffn_bits": 4},
            "t5": {"bits": 4, "attention_bits": 4, "ffn_bits": 4},
            "transformer": {"bits": 4, "attention_bits": 4, "ffn_bits": 4},
            "vae": {"bits": 4},
        },
        "w8": {
            "clip_l": {"bits": 8, "attention_bits": 8, "ffn_bits": 8},
            "clip_g": {"bits": 8, "attention_bits": 8, "ffn_bits": 8},
            "t5": {"bits": 8, "attention_bits": 8, "ffn_bits": 8},
            "transformer": {"bits": 8, "attention_bits": 8, "ffn_bits": 8},
            "vae": {"bits": 8},
        },
    },
    "image_gen.z_image_turbo": {
        "w4": {
            "text_encoder": {"bits": 4, "attention_bits": 4, "ffn_bits": 4},
            "transformer": {"bits": 4, "attention_bits": 4, "ffn_bits": 4},
            "vae": {"bits": 4},
        },
        "w8": {
            "text_encoder": {"bits": 8, "attention_bits": 8, "ffn_bits": 8},
            "transformer": {"bits": 8, "attention_bits": 8, "ffn_bits": 8},
            "vae": {"bits": 8},
        },
    },
}


def test_all_model_types_specs_and_groups(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(registry, "check_transformers_lib_version", lambda **kw: True)
    model_types = registry.list_model_types()
    assert len(model_types) == 64

    for model_type in model_types:
        if model_type in KNOWN_SDK_INIT_BLOCKED:
            continue
        exporter = registry.create_exporter(
            model_type,
            project_root=str(tmp_path),
            work_dir="work",
            output_dir="out",
            model_dir=str(tmp_path),
        )
        specs = exporter._build_component_specs()
        groups = craft_build_groups(exporter)
        craft_specs = {s.name for s in specs if s.enabled and s.kind == "craft"}
        owned = [comp for g in groups.values() for comp in g.components]
        assert len(owned) == len(set(owned)), f"{model_type}: duplicate ownership in {owned}"
        assert set(owned) == craft_specs, f"{model_type}: group coverage mismatch {set(owned)} vs {craft_specs}"


def test_image_gen_default_quantization_locked() -> None:
    exporters_dir = Path(__file__).resolve().parent.parent / "tiiny_export" / "exporters"
    for model_dir in sorted((exporters_dir / "image_gen").iterdir()):
        if not model_dir.is_dir() or model_dir.name.startswith("__"):
            continue
        key = f"image_gen.{model_dir.name}"
        mod = importlib.import_module(f"tiiny_export.exporters.image_gen.{model_dir.name}.craft.specs")
        actual = {
            "w4": mod.quantization_options(int8=False),
            "w8": mod.quantization_options(int8=True),
        }
        assert actual == BASELINE_IMAGE_GEN_QUANT[key], f"{key} quantization_options drifted!"
