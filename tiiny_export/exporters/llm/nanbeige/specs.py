"""Export specifications for Nanbeige 4.3 (+ optional DFlash2 draft)."""

from __future__ import annotations

from dataclasses import dataclass

from tiiny_export.exporters.common.text_exporter import TextLLMExporterConfig


@dataclass(frozen=True)
class NanbeigeConfig(TextLLMExporterConfig):
    # Logical decoder-layer outputs (0-based among the 44 looped layers) fed to the
    # DFlash draft context projection; order matches target_layer_ids in the draft config.
    dflash_taps: tuple[int, ...] = (1, 10, 22, 32, 40)
    dflash_block_size: int = 8
    dflash_ctx_lengths: tuple[int, ...] = (256, 64, 8)


CONTEXT_LENGTHS: tuple[int, ...] = (32768, 65536, 131072, 262144)


MODELS: dict[str, NanbeigeConfig] = {
    "nanbeige4_3_3b": NanbeigeConfig(
        model_dir="Nanbeige/Nanbeige4.3-3B",
        context_length=262144,
        input_sequence_lengths=(256, 64, 8, 1),
        llm_layers=44,
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
    ),
}
