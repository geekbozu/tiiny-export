"""Model-type → exporter module registry.

Each exporter module lives inside ``exporters/<model>/exporter.py`` and
exposes a ``create_exporter(model_type, **kwargs)`` factory plus a ``MODELS``
dict that lists the supported model-type keys.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any

from tiiny_export.exporters.base_exporter import BaseExporter
from tiiny_export.exporters.common import check_transformers_lib_version


@dataclass(frozen=True)
class ExporterSpec:
    module_path: str
    transformers_require_min: str | None = None
    transformers_require_max: str | None = None
    exporter_kwargs: frozenset[str] = frozenset()

    def check_transformers_version(self) -> None:
        if self.transformers_require_min is None and self.transformers_require_max is None:
            return
        check_transformers_lib_version(
            require_min=self.transformers_require_min,
            require_max=self.transformers_require_max,
        )


# Lightweight model_type → exporter spec registry. Modules are still lazy-imported.
_EXPORTER_SPECS: dict[str, ExporterSpec] = {
    # ── LLM (component-function pattern) ──────────────────────────
    "nemotron3_nano_4b": ExporterSpec(
        "tiiny_export.exporters.llm.nemotron_h.exporter",
        transformers_require_min="5.0.0",
    ),
    "qwen3_0.6b": ExporterSpec(
        "tiiny_export.exporters.llm.qwen3.exporter",
        transformers_require_min="4.57.6",
    ),
    "qwen3_4b": ExporterSpec(
        "tiiny_export.exporters.llm.qwen3.exporter",
        transformers_require_min="4.57.6",
    ),
    "qwen3_8b": ExporterSpec(
        "tiiny_export.exporters.llm.qwen3.exporter",
        transformers_require_min="4.57.6",
    ),
    "qwen3_30b_a3b": ExporterSpec(
        "tiiny_export.exporters.llm.qwen3_moe.exporter",
        transformers_require_min="5.0.0",
    ),
    "qwen3_5_0.8b": ExporterSpec(
        "tiiny_export.exporters.llm.qwen3_5.exporter",
        transformers_require_min="5.0.0",
    ),
    "qwen3_5_2b": ExporterSpec(
        "tiiny_export.exporters.llm.qwen3_5.exporter",
        transformers_require_min="5.0.0",
    ),
    "qwen3_5_4b": ExporterSpec(
        "tiiny_export.exporters.llm.qwen3_5.exporter",
        transformers_require_min="5.0.0",
    ),
    "qwen3_5_9b": ExporterSpec(
        "tiiny_export.exporters.llm.qwen3_5.exporter",
        transformers_require_min="5.0.0",
    ),
    "qwen3_5_27b": ExporterSpec(
        "tiiny_export.exporters.llm.qwen3_5.exporter",
        transformers_require_min="5.0.0",
    ),
    "qwen3_5_35b_a3b": ExporterSpec(
        "tiiny_export.exporters.llm.qwen3_5_moe.exporter",
        transformers_require_min="5.0.0",
    ),
    "qwen3_6_35b_a3b": ExporterSpec(
        "tiiny_export.exporters.llm.qwen3_5_moe.exporter",
        transformers_require_min="5.0.0",
    ),
    "nanbeige4_3_3b": ExporterSpec(
        "tiiny_export.exporters.llm.nanbeige.exporter",
        exporter_kwargs=frozenset({"tokenizer_dir", "extra_path", "context_length"}),
    ),
    "llama_3_1_8b": ExporterSpec("tiiny_export.exporters.llm.llama.exporter"),
    "llama_3_2_1b": ExporterSpec("tiiny_export.exporters.llm.llama.exporter"),
    "llama_3_2_3b": ExporterSpec("tiiny_export.exporters.llm.llama.exporter"),
    "minicpm5_1b": ExporterSpec("tiiny_export.exporters.llm.llama.exporter"),
    "ministral_3_3b": ExporterSpec(
        "tiiny_export.exporters.llm.ministral3.exporter",
        transformers_require_min="5.0.0",
    ),
    "ministral_3_8b": ExporterSpec(
        "tiiny_export.exporters.llm.ministral3.exporter",
        transformers_require_min="5.0.0",
    ),
    "gpt_oss_20b": ExporterSpec(
        "tiiny_export.exporters.llm.gpt_oss.exporter",
        transformers_require_min="4.57.6",
    ),
    "gemma4_26b_a4b": ExporterSpec(
        "tiiny_export.exporters.llm.gemma4.exporter",
        transformers_require_min="5.16.1",
    ),
    "gemma4_31b": ExporterSpec(
        "tiiny_export.exporters.llm.gemma4.exporter",
        transformers_require_min="5.16.1",
    ),
    "gemma4_12b": ExporterSpec(
        "tiiny_export.exporters.llm.gemma4.exporter",
        transformers_require_min="5.16.1",
    ),
    "gemma4_e2b": ExporterSpec(
        "tiiny_export.exporters.llm.gemma4_e.exporter",
        transformers_require_min="5.16.1",
    ),
    "gemma4_e4b": ExporterSpec(
        "tiiny_export.exporters.llm.gemma4_e.exporter",
        transformers_require_min="5.16.1",
    ),
    # ── VLM (vision + text_llm + vision_llm) ──────────────────────
    "qwen3_vl_4b": ExporterSpec(
        "tiiny_export.exporters.llm.qwen3_vl.exporter",
        transformers_require_min="5.0.0",
    ),
    "qwen3_vl_8b": ExporterSpec(
        "tiiny_export.exporters.llm.qwen3_vl.exporter",
        transformers_require_min="5.0.0",
    ),
    "qwen3_vl_30b_a3b": ExporterSpec(
        "tiiny_export.exporters.llm.qwen3_moe_vl.exporter",
        transformers_require_min="5.16.1",
    ),
    "minicpmv4_5": ExporterSpec(
        "tiiny_export.exporters.llm.minicpmv4_5.exporter",
        transformers_require_min="5.0.0",
    ),
    "minicpmv4_6": ExporterSpec(
        "tiiny_export.exporters.llm.minicpmv4_6.exporter",
        transformers_require_min="5.7.0",
    ),
    # ── OCR (vision + image_llm) ──────────────────────────────────
    "minicpm_ocr": ExporterSpec(
        "tiiny_export.exporters.ocr.minicpm_ocr.exporter",
        transformers_require_min="5.21.0",
    ),
    "firered_ocr": ExporterSpec(
        "tiiny_export.exporters.ocr.firered_ocr.exporter",
        transformers_require_min="4.57.6",
    ),
    "pp_ocrv6_medium_rec": ExporterSpec(
        "tiiny_export.exporters.ocr.pp_ocrv6.exporter",
    ),
    "unlimited_ocr": ExporterSpec(
        "tiiny_export.exporters.ocr.unlimited_ocr.exporter",
    ),
    "unlimited_svg": ExporterSpec(
        "tiiny_export.exporters.ocr.unlimited_svg.exporter",
    ),
    # ── Embedding (text/image) ─────────────────────────────────────
    "qwen3_embedding_0.6b": ExporterSpec(
        "tiiny_export.exporters.embedding.qwen3_embedding.exporter",
    ),
    "qwen3_embedding_4b": ExporterSpec(
        "tiiny_export.exporters.embedding.qwen3_embedding.exporter",
    ),
    "qwen3_embedding_8b": ExporterSpec(
        "tiiny_export.exporters.embedding.qwen3_embedding.exporter",
    ),
    "nemotron_3_embedding_1b": ExporterSpec(
        "tiiny_export.exporters.embedding.nemotron_3_embedding.exporter",
        transformers_require_min="5.5.0",
    ),
    "nemotron_3_embedding_8b": ExporterSpec(
        "tiiny_export.exporters.embedding.nemotron_3_embedding.exporter",
        transformers_require_min="5.5.0",
    ),
    "qwen3_reranker_0.6b": ExporterSpec(
        "tiiny_export.exporters.embedding.qwen3_reranker.exporter",
    ),
    "qwen3_reranker_4b": ExporterSpec(
        "tiiny_export.exporters.embedding.qwen3_reranker.exporter",
    ),
    "qwen3_reranker_8b": ExporterSpec(
        "tiiny_export.exporters.embedding.qwen3_reranker.exporter",
    ),
    "qwen3_vl_reranker_8b": ExporterSpec(
        "tiiny_export.exporters.embedding.qwen3_vl_reranker.exporter",
        transformers_require_min="5.0.0",
    ),
    "qwen3_vl_reranker_2b": ExporterSpec(
        "tiiny_export.exporters.embedding.qwen3_vl_reranker.exporter",
        transformers_require_min="5.0.0",
    ),
    "qwen3_vl_embedding_8b": ExporterSpec(
        "tiiny_export.exporters.embedding.qwen3_vl_embedding.exporter",
        transformers_require_min="5.0.0",
    ),
    "qwen3_vl_embedding_2b": ExporterSpec(
        "tiiny_export.exporters.embedding.qwen3_vl_embedding.exporter",
        transformers_require_min="5.0.0",
    ),
    # ------------------------------------------------------------------
    # Image Generation
    # ------------------------------------------------------------------
    "moss_image_base": ExporterSpec(
        "tiiny_export.exporters.image_gen.moss_image.exporter",
        transformers_require_min="5.12.1",
    ),
    "moss_image_sft": ExporterSpec(
        "tiiny_export.exporters.image_gen.moss_image.exporter",
        transformers_require_min="5.12.1",
    ),
    "minimax_h3_image": ExporterSpec(
        "tiiny_export.exporters.image_gen.minimax_h3_image.exporter",
        transformers_require_min="5.16.1",
    ),
    "flux.2_klein_4b": ExporterSpec("tiiny_export.exporters.image_gen.flux.exporter"),
    "flux.2_klein_9b": ExporterSpec("tiiny_export.exporters.image_gen.flux.exporter"),
    "flux.3_image_klein": ExporterSpec(
        "tiiny_export.exporters.image_gen.flux3_klein.exporter",
        transformers_require_min="4.57.0",
    ),
    "z_image": ExporterSpec("tiiny_export.exporters.image_gen.z_image_turbo.exporter"),
    "z_image_turbo": ExporterSpec("tiiny_export.exporters.image_gen.z_image_turbo.exporter"),
    "hidream_o1_image_dev": ExporterSpec(
        "tiiny_export.exporters.image_gen.hidream_o1_image.exporter",
        transformers_require_min="4.57.0",
    ),
    "sensenova_u1_8b_mot_infographic": ExporterSpec(
        "tiiny_export.exporters.image_gen.sensenova.exporter",
        transformers_require_min="4.57.0",
    ),
    "sensenova_u1_5_8b_mot_sft": ExporterSpec(
        "tiiny_export.exporters.image_gen.sensenova.exporter",
        transformers_require_min="4.57.0",
    ),
    "krea2_turbo": ExporterSpec("tiiny_export.exporters.image_gen.krea2.exporter"),
    "anima": ExporterSpec("tiiny_export.exporters.image_gen.anima.exporter"),
    "ernie_image_turbo": ExporterSpec("tiiny_export.exporters.image_gen.ernie_image.exporter"),
    "stable_diffusion_3_5_large": ExporterSpec("tiiny_export.exporters.image_gen.stable_diffusion_3_5.exporter"),
    "stable_diffusion_3_5_large_turbo": ExporterSpec("tiiny_export.exporters.image_gen.stable_diffusion_3_5.exporter"),
    "qwen_image_2.1": ExporterSpec(
        "tiiny_export.exporters.image_gen.qwenimage21.exporter",
        # The towers are Qwen3-VL and the text tower's pre-norm output contract is written against 5.x's
        # capture_outputs behaviour.
        transformers_require_min="5.0.0",
    ),
    # ── TTS ────────────────────────────────────────────────────────
    "omnivoice": ExporterSpec(
        "tiiny_export.exporters.tts.omnivoice.exporter",
        exporter_kwargs=("weight_bits", "act_bits"),
        transformers_require_min="5.3.0",
        transformers_require_max="5.3.0",
    ),
    "vibevoice_1.5b": ExporterSpec(
        "tiiny_export.exporters.tts.vibevoice.exporter",
        exporter_kwargs=("weight_bits", "act_bits"),
        transformers_require_min="5.5.0",
    ),
    "vibevoice_realtime_0.5b": ExporterSpec(
        "tiiny_export.exporters.tts.vibevoice.realtime.exporter",
        exporter_kwargs=("weight_bits", "act_bits"),
        transformers_require_min="4.57.6",
    ),
    "qwen3_tts_0.6b_base": ExporterSpec(
        "tiiny_export.exporters.tts.qwen3_tts.exporter",
        exporter_kwargs=("tokenizer_dir", "weight_bits", "act_bits"),
        transformers_require_min="4.57.6",
        transformers_require_max="4.57.6",
    ),
    "qwen3_tts_1.7b_base": ExporterSpec(
        "tiiny_export.exporters.tts.qwen3_tts.exporter",
        exporter_kwargs=("tokenizer_dir", "weight_bits", "act_bits"),
        transformers_require_min="4.57.6",
        transformers_require_max="4.57.6",
    ),
    "qwen3_tts_1.7b_voice_design": ExporterSpec(
        "tiiny_export.exporters.tts.qwen3_tts.exporter",
        exporter_kwargs=("tokenizer_dir", "weight_bits", "act_bits"),
        transformers_require_min="4.57.6",
        transformers_require_max="4.57.6",
    ),
    "qwen3_tts_0.6b_custom_voice": ExporterSpec(
        "tiiny_export.exporters.tts.qwen3_tts.exporter",
        exporter_kwargs=("tokenizer_dir", "weight_bits", "act_bits"),
        transformers_require_min="4.57.6",
        transformers_require_max="4.57.6",
    ),
    "qwen3_tts_1.7b_custom_voice": ExporterSpec(
        "tiiny_export.exporters.tts.qwen3_tts.exporter",
        exporter_kwargs=("tokenizer_dir", "weight_bits", "act_bits"),
        transformers_require_min="4.57.6",
        transformers_require_max="4.57.6",
    ),
    "voxcpm2": ExporterSpec(
        "tiiny_export.exporters.tts.voxcpm2.exporter",
        exporter_kwargs=("weight_bits", "act_bits"),
    ),
    "cosyvoice3_0.5b_rl": ExporterSpec(
        "tiiny_export.exporters.tts.cosyvoice3.exporter",
        exporter_kwargs=("weight_bits", "act_bits"),
        transformers_require_min="4.57.6",
    ),
    # ── ASR ────────────────────────────────────────────────────────
    "qwen3_asr_0.6b": ExporterSpec(
        "tiiny_export.exporters.asr.qwen3_asr.exporter",
        exporter_kwargs=("weight_bits", "act_bits"),
    ),
    "qwen3_asr_1.7b": ExporterSpec(
        "tiiny_export.exporters.asr.qwen3_asr.exporter",
        exporter_kwargs=("weight_bits", "act_bits"),
    ),
    "qwen3_forcedaligner_0.6b": ExporterSpec(
        "tiiny_export.exporters.asr.qwen3_asr.exporter",
        exporter_kwargs=("weight_bits", "act_bits"),
    ),
    "whisper_large_v3_turbo": ExporterSpec(
        "tiiny_export.exporters.asr.whisper_large_v3_turbo.exporter",
        transformers_require_min="4.57.0",
        exporter_kwargs=("weight_bits", "act_bits"),
    ),
    "funasr_nano": ExporterSpec(
        "tiiny_export.exporters.asr.funasr_nano.exporter",
        exporter_kwargs=("weight_bits", "act_bits"),
    ),
    "funasr_nano_mlt": ExporterSpec(
        "tiiny_export.exporters.asr.funasr_nano.exporter",
        exporter_kwargs=("weight_bits", "act_bits"),
    ),
    "parakeet_tdt_0.6b_v3": ExporterSpec(
        "tiiny_export.exporters.asr.parakeet_tdt.exporter",
        exporter_kwargs=("weight_bits", "act_bits"),
    ),
    "moss_transcribe_diarize": ExporterSpec(
        "tiiny_export.exporters.asr.moss_transcribe_diarize.exporter",
        exporter_kwargs=("weight_bits", "act_bits"),
    ),
    "nemotron3_5_transcribe_30b_a4b": ExporterSpec(
        "tiiny_export.exporters.asr.nemotron3_5_transcribe.exporter",
        exporter_kwargs=("weight_bits", "act_bits"),
    ),
}


def list_model_types() -> list[str]:
    return sorted(_EXPORTER_SPECS.keys())


def create_exporter(
    model_type: str,
    *,
    project_root: str,
    work_dir: str,
    output_dir: str,
    model_dir: str | None = None,
    output_name: str | None = None,
    int8: bool = False,
    weight_bits: int | None = None,
    act_bits: int | None = None,
    quant_groups: dict[str, Any] | None = None,
    max_concurrent: int = 0,
    exporter_kwargs: dict[str, Any] | None = None,
) -> BaseExporter:
    if type(max_concurrent) is not int or max_concurrent < 0:
        raise ValueError("max_concurrent must be a nonnegative integer (0 = unlimited)")
    if int8 and weight_bits is not None and weight_bits != 8:
        raise ValueError("int8=True cannot be combined with weight_bits != 8")
    if weight_bits is None and int8:
        weight_bits = 8
    spec = _EXPORTER_SPECS.get(model_type)
    if spec is None:
        available = ", ".join(list_model_types())
        raise ValueError(f"Unknown model type: {model_type}. Available: {available}")

    if weight_bits is not None and weight_bits not in (4, 8) and "weight_bits" not in spec.exporter_kwargs:
        raise ValueError(f"{model_type} does not yet support --weight-bits {weight_bits}; use 4 or 8")
    if act_bits is not None and "act_bits" not in spec.exporter_kwargs:
        raise ValueError(f"{model_type} does not yet support --act-bits {act_bits}")
    if (exporter_kwargs or {}).get("context_length") is not None and "context_length" not in spec.exporter_kwargs:
        raise ValueError(f"{model_type} does not support --context-length")

    spec.check_transformers_version()

    mod = importlib.import_module(spec.module_path)
    allowed_exporter_kwargs = {
        key: value for key, value in (exporter_kwargs or {}).items() if key in spec.exporter_kwargs
    }
    if "weight_bits" in spec.exporter_kwargs:
        allowed_exporter_kwargs["weight_bits"] = weight_bits
    if "act_bits" in spec.exporter_kwargs:
        allowed_exporter_kwargs["act_bits"] = act_bits
    exporter = mod.create_exporter(
        model_type,
        project_root=project_root,
        work_dir=work_dir,
        output_dir=output_dir,
        model_dir=model_dir,
        int8=bool(int8 or weight_bits == 8),
        quant_groups=quant_groups,
        **allowed_exporter_kwargs,
    )
    if output_name is not None:
        exporter.set_output_name(output_name)

    exporter.max_concurrent = max_concurrent

    return exporter
