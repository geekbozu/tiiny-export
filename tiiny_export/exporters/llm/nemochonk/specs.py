"""Export specifications for NemoChonk-Nano-95B-A7B."""

from __future__ import annotations

from dataclasses import dataclass

from tiiny_export.exporters.common.text_exporter import TextLLMExporterConfig


@dataclass(frozen=True)
class NemoChonkConfig(TextLLMExporterConfig):
    vision_patches: int = 512
    expert_resident: int = 0
    vision_layers: int = 30


MODELS: dict[str, NemoChonkConfig] = {
    "nemochonk_nano_95b_a7b": NemoChonkConfig(
        model_dir="mistralai/NemoChonk-Nano-95B-A7B-Preview",
        context_length=262144,
        input_sequence_lengths=(1,),
        llm_layers=40,
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
        vision_patches=512,
        expert_resident=0,
        vision_layers=30,
    ),
}
