"""Runtime config builder for the NemoChonk text+vision+MTP package."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from tiiny_export.exporters.common.component_spec import ArtifactRegistry
from tiiny_export.exporters.llm.nemochonk.int8_asset import int8_record_samples
from tiiny_export.exporters.llm.nemochonk.layout import (
    DFLASH_BLOCK_SIZE,
    DFLASH_CTX_LENGTHS,
    DFLASH_TARGET_ARCH_LAYERS,
    INT8_EXPERT_RECORD_BYTES,
    MAX_CONTEXT_LENGTH,
    MTP_PRIME_SEQUENCE_LENGTH,
    MXFP4_EXPERT_RECORD_BYTES,
    OVERFLOW_MOE_BLOCKS,
    PREFILL_SEQUENCE_LENGTH,
    PREFIX_VERIFY_CHUNK_KEYS,
    VERIFY_DEPTH_GRAPH_KEYS,
    VERIFY_SEQUENCE_LENGTH,
    VERIFY_SEQUENCE_LENGTHS,
    VISION_LAYERS,
    fused_chunk_map,
    graph_keys,
    int8_expert_specs,
)
from tiiny_export.exporters.llm.nemochonk.specs import NemoChonkConfig


class NemoChonkConfigBuilder:
    def __init__(
        self,
        *,
        model_name: str,
        model_dir: str | Path,
        output_dir: str | Path,
        cfg: NemoChonkConfig,
        dflash_model_dir: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.model_dir = Path(model_dir)
        self.output_dir = Path(output_dir)
        self.cfg = cfg
        self.dflash_model_dir = dflash_model_dir

    def _rel(self, path: str) -> str:
        return os.path.relpath(path, self.output_dir) if os.path.isabs(path) else path

    @staticmethod
    def _int8_bases(specs) -> list[int]:
        bases = []
        base = 0
        for _, _, count in specs:
            bases.append(base)
            base += count
        return bases

    def _graphs(self, registry: ArtifactRegistry, component: str, keys: list[str]) -> dict[str, dict[str, str]]:
        out: dict[str, dict[str, str]] = {}
        for key in keys:
            hmm = registry.get_hmm(component, key)
            ports = registry.get_craft_port(component, key)
            if hmm is None or ports is None:
                raise RuntimeError(f"Missing Craft graph or ports for {component}[{key}]")
            out[key] = {"hmm": self._rel(hmm), "ports": self._rel(ports)}
        return out

    def build(self, registry: ArtifactRegistry) -> dict[str, Any]:
        keys = graph_keys(dflash=self.dflash_model_dir is not None)
        llm_keys = [*keys["llm"], *keys["mtp"]]
        weight_manifests = {
            component: self._rel(path)
            for component, path in registry.get_weight_manifests(("llm", "vision_encoder")).items()
        }
        int8_specs = int8_expert_specs(self.cfg.expert_resident)
        expert_format = os.environ.get("NEMOCHONK_CPU_EXPERT_FORMAT", "mxfp4")
        if expert_format == "mxfp4":
            asset_path = "overflow_mxfp4.bin"
            record_bytes = MXFP4_EXPERT_RECORD_BYTES
        else:
            asset_path = "overflow_int8.bin"
            record_bytes = INT8_EXPERT_RECORD_BYTES
        int8_asset = {
            "path": asset_path,
            "record_bytes": record_bytes,
            "prefixes": [
                {"prefix": prefix, "first": first, "count": count, "base_record": base}
                for (prefix, first, count), base in zip(int8_specs, self._int8_bases(int8_specs), strict=True)
            ],
        }
        if expert_format == "mxfp4":
            int8_asset["format"] = "mxfp4"
        overflow_path = self.output_dir / int8_asset["path"]
        if overflow_path.is_file():
            int8_asset["record_samples"] = int8_record_samples(
                overflow_path, int8_specs, record_bytes=record_bytes
            )
        return {
            "model_name": self.model_name,
            "tokenizer_dir": self.model_name,
            "context_length": self.cfg.context_length,
            "max_context_length": MAX_CONTEXT_LENGTH,
            "dsa_top_k": 2048,
            "dsa_dense_limit": 2048,
            "dsa_scan_buckets": [4096, 16384, 65536],
            "expert_bits": 4,
            "non_expert_bits": 8,
            "dsa_cache_dtype": "float16",
            "prefill_sequence_length": PREFILL_SEQUENCE_LENGTH,
            "prefill_large_sequence_length": 512,
            "prefill_buckets": [PREFILL_SEQUENCE_LENGTH, 512],
            "verify_sequence_length": VERIFY_SEQUENCE_LENGTH,
            "verify_lengths": list(VERIFY_SEQUENCE_LENGTHS),
            "verify_graphs": {
                str(depth): mapping for depth, mapping in VERIFY_DEPTH_GRAPH_KEYS.items()
            },
            "verify_prefix_chunks": list(PREFIX_VERIFY_CHUNK_KEYS),
            "mtp_prime_sequence_length": MTP_PRIME_SEQUENCE_LENGTH,
            "embedding_path": self.cfg.embeddings["token_embedding.safetensors"],
            "backend": "craft",
            "weight_manifests": weight_manifests,
            "llm_graphs": self._graphs(registry, "llm", llm_keys),
            "llm_chunks": {key: list(blocks) for key, blocks in fused_chunk_map().items()},
            "overflow_moe_blocks": list(OVERFLOW_MOE_BLOCKS),
            "vision_graphs": self._graphs(registry, "vision_encoder", keys["vision_encoder"]),
            "vision": {
                "patches": self.cfg.vision_patches,
                "layers": VISION_LAYERS,
                "patch_size": 14,
                "hidden_size": 2048,
                "image_token_id": 10,
                "image_break_token_id": 12,
                "image_end_token_id": 13,
                "merge_size": 2,
            },
            "mtp": {"depth": 3, "resident_experts": self.cfg.expert_resident},
            "int8_experts": int8_asset,
            "expert_resident": self.cfg.expert_resident,
            **({"dflash": self._dflash_config()} if self.dflash_model_dir else {}),
        }

    def _dflash_config(self) -> dict[str, Any]:
        from .dflash_config import DFlashConfig

        dcfg = DFlashConfig.from_model_dir(self.dflash_model_dir)
        return {
            "block_size": DFLASH_BLOCK_SIZE,
            "mask_token_id": dcfg.mask_token_id,
            "num_layers": dcfg.num_hidden_layers,
            "hidden_size": dcfg.hidden_size,
            "selector_top_k": dcfg.selector_top_k,
            "selector_rank": dcfg.selector_rank,
            "target_layer_ids": list(DFLASH_TARGET_ARCH_LAYERS),
            "taps": list(DFLASH_TARGET_ARCH_LAYERS),
            "ctx_lengths": list(DFLASH_CTX_LENGTHS),
            "ctx_graphs": {str(length): f"dctx{length}" for length in DFLASH_CTX_LENGTHS},
            "block_graph": f"dblock{DFLASH_BLOCK_SIZE}",
            "sliding_window": dcfg.sliding_window,
            "codebooks_path": "selector_codebooks.safetensors",
            "mask_embedding_path": "mask_embedding.safetensors",
        }
