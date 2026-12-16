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
    assert len(model_types) == 83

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


BASELINE_TTS_DEFAULT_QUANT = {
    "tts.cosyvoice3": {
        "language": {"bits": 8, "act_bits": 16, "attention_bits": 8, "ffn_bits": 8, "head_bits": 8},
        "flow": {"bits": 8, "act_bits": 8, "attention_bits": 8, "ffn_bits": 8, "head_bits": 8},
        "hift": {"bits": 8, "act_bits": 16},
    },
    "tts.omnivoice": {
        "denoiser": {"bits": 8, "act_bits": 8, "attention_bits": 8, "ffn_bits": 8, "head_bits": 8},
        "codec_head": {"bits": 8, "act_bits": 16},
        "codec_tail": {"bits": 8, "act_bits": 16},
    },
    "tts.qwen3_tts": {
        "talker": {"bits": 8, "act_bits": 16, "attention_bits": 8, "ffn_bits": 8, "head_bits": 8},
        "codec_predictor": {"bits": 8, "act_bits": 16, "attention_bits": 8, "ffn_bits": 8, "head_bits": 8},
        "tokenizer_decoder": {"bits": 8, "act_bits": 16, "attention_bits": 8, "ffn_bits": 8, "head_bits": 8},
        "tokenizer_encoder": {"bits": 8, "act_bits": 16, "attention_bits": 8, "ffn_bits": 8, "head_bits": 8},
        "tokenizer_decoder_postprocessor": {"bits": 8, "act_bits": 16},
    },
    "tts.vibevoice": {
        "language_model": {"bits": 8, "act_bits": 16, "attention_bits": 8, "ffn_bits": 8, "head_bits": 8},
        "diffusion_sampler": {"bits": 8, "act_bits": 16},
        "acoustic_connector": {"bits": 8, "act_bits": 16},
        "acoustic_tokenizer.encoder": {"bits": 8, "act_bits": 16},
        "speech_feedback": {"bits": 8, "act_bits": 16},
        "acoustic_tokenizer.decoder": {"bits": 8, "act_bits": 16},
    },
    "tts.vibevoice.realtime": {
        "text_model": {"bits": 8, "act_bits": 16, "attention_bits": 8, "ffn_bits": 8, "head_bits": 8},
        "tts_model": {"bits": 8, "act_bits": 16, "attention_bits": 8, "ffn_bits": 8, "head_bits": 8},
        "diffusion_sampler": {"bits": 8, "act_bits": 16},
        "acoustic_connector": {"bits": 8, "act_bits": 16},
        "acoustic_decoder": {"bits": 8, "act_bits": 16},
    },
    "tts.voxcpm2": {
        "text_llm_base_lm": {"bits": 8, "act_bits": 16, "attention_bits": 8, "ffn_bits": 8, "head_bits": 8},
        "text_llm_residual_lm": {"bits": 8, "act_bits": 16, "attention_bits": 8, "ffn_bits": 8, "head_bits": 8},
        "feat_encoder": {"bits": 8, "act_bits": 16, "attention_bits": 8, "ffn_bits": 8, "head_bits": 8},
        "dit": {"bits": 8, "act_bits": 16, "attention_bits": 8, "ffn_bits": 8, "head_bits": 8},
        "audio_vae_encoder": {"bits": 8, "act_bits": 16},
        "audio_vae_decoder": {"bits": 8, "act_bits": 16},
    },
}


def test_tts_default_quantization_locked() -> None:
    for key, expected in BASELINE_TTS_DEFAULT_QUANT.items():
        mod = importlib.import_module(f"tiiny_export.exporters.{key}.craft.specs")
        assert mod.quantization_options() == expected, f"{key} default quantization_options drifted!"


def test_tts_quantization_overrides_and_cli(monkeypatch, tmp_path: Path) -> None:
    import pytest

    from tiiny_export.cli import build_parser
    from tiiny_export.core.quantization import parse_quant_groups

    args = build_parser().parse_args(
        ["--model-type", "cosyvoice3_0.5b_rl", "--weight-bits", "6", "--act-bits", "8", "list-stages"]
    )
    assert args.weight_bits == 6
    assert args.act_bits == 8

    cosy_specs = importlib.import_module("tiiny_export.exporters.tts.cosyvoice3.craft.specs")
    groups = parse_quant_groups("language=5,attention=7,ffn=4")
    opts = cosy_specs.quantization_options(quant_groups=groups)
    assert opts["language"] == {"bits": 5, "act_bits": 16, "attention_bits": 7, "ffn_bits": 4, "head_bits": 5}
    assert opts["flow"] == {"bits": 8, "act_bits": 8, "attention_bits": 7, "ffn_bits": 4, "head_bits": 8}
    assert opts["hift"] == {"bits": 8, "act_bits": 16}

    monkeypatch.setattr(registry, "check_transformers_lib_version", lambda **kw: True)
    with pytest.raises(ValueError, match="weight-bits"):
        registry.create_exporter(
            "qwen3_0.6b",
            project_root=str(tmp_path),
            work_dir="work",
            output_dir="out",
            weight_bits=6,
        )
    with pytest.raises(ValueError, match="act-bits"):
        registry.create_exporter(
            "qwen3_0.6b",
            project_root=str(tmp_path),
            work_dir="work",
            output_dir="out",
            act_bits=16,
        )


BASELINE_ASR_DEFAULT_QUANT: dict[str, dict[str, dict[str, int]]] = {
    "asr.qwen3_asr": {
        "encoder": {"bits": 8, "act_bits": 8, "attention_bits": 8, "ffn_bits": 8, "head_bits": 8},
        "llm": {"bits": 8, "act_bits": 8, "attention_bits": 8, "ffn_bits": 8, "head_bits": 8},
    },
    "asr.whisper_large_v3_turbo": {
        "encoder": {"bits": 8, "act_bits": 8, "attention_bits": 8, "ffn_bits": 8, "head_bits": 8},
        "decoder": {"bits": 8, "act_bits": 8, "attention_bits": 8, "ffn_bits": 8, "head_bits": 8},
    },
    "asr.funasr_nano": {
        "audio_encoder": {"bits": 8, "act_bits": 8, "attention_bits": 8, "ffn_bits": 8, "head_bits": 8},
        "llm": {"bits": 8, "act_bits": 8, "attention_bits": 8, "ffn_bits": 8, "head_bits": 8},
    },
    "asr.parakeet_tdt": {
        "encoder": {"bits": 8, "act_bits": 8},
        "decoder_joint": {"bits": 8, "act_bits": 8},
    },
    "asr.moss_transcribe_diarize": {
        "encoder_transformer": {"bits": 8, "act_bits": 8, "attention_bits": 8, "ffn_bits": 8, "head_bits": 8},
        "llm": {"bits": 8, "act_bits": 8, "attention_bits": 8, "ffn_bits": 8, "head_bits": 8},
    },
    "asr.nemotron3_5_transcribe": {
        "asr_encoder": {"bits": 8, "act_bits": 8, "attention_bits": 8, "ffn_bits": 8, "head_bits": 8},
        "diar_encoder": {"bits": 8, "act_bits": 8, "attention_bits": 8, "ffn_bits": 8, "head_bits": 8},
        "diar_streaming": {"bits": 8, "act_bits": 8, "attention_bits": 8, "ffn_bits": 8, "head_bits": 8},
        "fusion": {"bits": 8, "act_bits": 8},
        "timestamp_head": {"bits": 8, "act_bits": 8, "attention_bits": 8, "ffn_bits": 8, "head_bits": 8},
        "llm": {"bits": 8, "act_bits": 8, "attention_bits": 8, "ffn_bits": 8, "head_bits": 8, "moe_bits": 4},
    },
}


def test_asr_default_quantization_locked() -> None:
    for key, expected in BASELINE_ASR_DEFAULT_QUANT.items():
        mod = importlib.import_module(f"tiiny_export.exporters.{key}.craft.specs")
        assert mod.quantization_options() == expected, f"{key} default quantization_options drifted!"


def test_asr_quantization_overrides_and_cli(monkeypatch, tmp_path: Path) -> None:
    from tiiny_export.cli import _create_exporter, build_parser
    from tiiny_export.core.quantization import parse_quant_groups

    args = build_parser().parse_args(
        ["--model-type", "qwen3_asr_0.6b", "--weight-bits", "6", "--act-bits", "16", "list-stages"]
    )
    assert args.weight_bits == 6
    assert args.act_bits == 16

    monkeypatch.setattr(registry, "check_transformers_lib_version", lambda **kw: True)
    for model_type in (
        "qwen3_asr_0.6b",
        "qwen3_asr_1.7b",
        "qwen3_forcedaligner_0.6b",
        "whisper_large_v3_turbo",
        "funasr_nano",
        "funasr_nano_mlt",
        "parakeet_tdt_0.6b_v3",
        "moss_transcribe_diarize",
        "nemotron3_5_transcribe_30b_a4b",
    ):
        default_args = build_parser().parse_args(
            [
                "--model-type",
                model_type,
                "--project-root",
                str(tmp_path),
                "--work-dir",
                str(tmp_path / "work"),
                "--output-dir",
                str(tmp_path / "out"),
                "list-stages",
            ]
        )
        exporter = _create_exporter(default_args)
        assert exporter.weight_bits is None, f"{model_type} default CLI should keep weight_bits=None"
        assert exporter.act_bits is None, f"{model_type} default CLI should keep act_bits=None"
        groups = exporter._build_craft_groups()
        assert groups, f"{model_type} produced no CraftBuildGroup entries"
        specs = exporter._build_component_specs()
        assert specs, f"{model_type} produced no ComponentSpec entries"

    nemo_specs = importlib.import_module("tiiny_export.exporters.asr.nemotron3_5_transcribe.craft.specs")
    groups = parse_quant_groups("attention=6,moe=8,fusion=5")
    opts = nemo_specs.quantization_options(quant_groups=groups)
    assert opts["fusion"] == {"bits": 5, "act_bits": 8}
    assert opts["llm"] == {
        "bits": 8,
        "act_bits": 8,
        "attention_bits": 6,
        "ffn_bits": 8,
        "head_bits": 8,
        "moe_bits": 8,
    }
