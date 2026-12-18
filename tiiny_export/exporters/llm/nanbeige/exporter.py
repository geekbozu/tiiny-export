"""Component-pipeline exporter for Nanbeige 4.3 (+ optional DFlash2 draft)."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

from tiiny_export.core.gguf_checkpoint import (
    is_gguf_path,
    prepare_dflash_gguf_checkpoint,
    prepare_gguf_checkpoint,
)
from tiiny_export.exporters.base_exporter import BaseExporter
from tiiny_export.exporters.common.component_spec import ArtifactRegistry, ComponentSpec
from tiiny_export.exporters.common.text_exporter import BaseTextLLMExporter
from tiiny_export.exporters.llm.nanbeige.specs import CONTEXT_LENGTHS, MODELS


class NanbeigeExporter(BaseTextLLMExporter):
    def __init__(
        self,
        model_type: str,
        *,
        project_root: str,
        work_dir: str,
        output_dir: str,
        model_dir: str | None = None,
        int8: bool = False,
        quant_groups: dict | None = None,
        tokenizer_dir: str | None = None,
        extra_path: str | None = None,
        context_length: int | None = None,
    ) -> None:
        if context_length is not None and context_length not in CONTEXT_LENGTHS:
            choices = ", ".join(f"{value // 1024}K" for value in CONTEXT_LENGTHS)
            raise ValueError(f"context_length must be one of {choices}, got {context_length}")
        config = MODELS[model_type]
        if context_length is not None:
            config = replace(config, context_length=int(context_length))
        checkpoint_root = Path(project_root) / work_dir / "gguf_checkpoints"
        resolved_model_dir = model_dir or config.model_dir
        gguf_path = None
        if is_gguf_path(resolved_model_dir):
            gguf_path = resolved_model_dir
            resolved_model_dir = prepare_gguf_checkpoint(
                gguf_path,
                checkpoint_root=checkpoint_root,
                tokenizer_dir=tokenizer_dir,
            )
        self.dflash_model_dir: str | None = None
        if extra_path:
            if is_gguf_path(extra_path):
                self.dflash_model_dir = prepare_dflash_gguf_checkpoint(extra_path, checkpoint_root=checkpoint_root)
            else:
                draft_dir = Path(extra_path).expanduser().resolve()
                if not (draft_dir / "config.json").is_file():
                    raise FileNotFoundError(f"{draft_dir}: DFlash draft dir needs config.json and safetensors")
                self.dflash_model_dir = str(draft_dir)
        super().__init__(
            model_type,
            config=config,
            project_root=project_root,
            work_dir=work_dir,
            output_dir=output_dir,
            model_dir=resolved_model_dir,
            int8=int8,
            quant_groups=quant_groups,
        )
        if gguf_path is not None:
            # Name the package after the GGUF file, not the converted checkpoint directory.
            self.model_name = Path(gguf_path).stem
            self.output_name = self._validate_output_name(self.model_name)
            self._reset_output_paths()
        if context_length is not None:
            self.output_name = self._validate_output_name(f"{self.model_name}-ctx{context_length // 1024}k")
            self._reset_output_paths()

    def _build_component_specs(self) -> list[ComponentSpec]:
        from .craft.specs import build_component_specs

        return build_component_specs(self.config, dflash=self.dflash_model_dir is not None)

    def _build_craft_groups(self):
        from .craft.specs import build_groups

        return build_groups(
            self.config,
            export_fn=self._export_craft_component,
            int8=self.int8,
            quant_groups=self.quant_groups,
            dflash_model_dir=self.dflash_model_dir,
        )

    def _export_craft_component(self, **params):
        from .craft.export import export_craft_bundle

        return export_craft_bundle(**params)

    def _build_model_post_steps(self):
        steps = super()._build_model_post_steps()
        if self.dflash_model_dir is not None:
            steps.append(self._copy_dflash_codebooks)
        return steps

    def _copy_dflash_codebooks(self) -> None:
        import torch
        from safetensors import safe_open
        from safetensors.torch import save_file

        draft_dir = Path(self.dflash_model_dir)
        source = draft_dir / "model.safetensors"
        with safe_open(str(source), framework="pt", device="cpu") as handle:
            predecessor = handle.get_tensor("candidate_selector.predecessor_codebook").to(torch.float16).contiguous()
            successor = handle.get_tensor("candidate_selector.successor_codebook").to(torch.float16).contiguous()
        target = os.path.join(self.hmm_target_dir, "selector_codebooks.safetensors")
        save_file({"predecessor": predecessor, "successor": successor}, target)

    def _build_config(self, registry: ArtifactRegistry) -> dict:
        if len(self.config.input_sequence_lengths) < 2:
            raise RuntimeError("Nanbeige config requires at least prefill and decode sequence lengths")
        prefill_len = max(self.config.input_sequence_lengths)
        decode_len = min(self.config.input_sequence_lengths)
        config = {
            "model_name": self.model_name,
            "tokenizer_dir": self.model_name,
            "context_length": self.config.context_length,
            "prefill_length": prefill_len,
            "num_layers": self.config.llm_layers,
            "input_sequence_lengths": list(self.config.input_sequence_lengths),
            "prefill_path": self._hmm_path(registry, prefill_len),
            "decode_path": self._hmm_path(registry, decode_len),
            "embedding_path": self.config.embeddings["token_embedding.safetensors"],
        }
        components = ["llm"]
        if self.dflash_model_dir is not None:
            components.append("dflash")
        weight_manifests = self._weight_manifests(registry, tuple(components))
        if not weight_manifests or registry.get_craft_component("llm") is None:
            raise RuntimeError("Missing compiled Craft component: llm")
        config["weight_manifests"] = weight_manifests
        config["backend"] = "craft"
        for mode, length in (("prefill", prefill_len), ("decode", decode_len)):
            port_path = registry.get_craft_port("llm", length)
            if port_path is None:
                raise RuntimeError(f"Missing Craft {mode} port metadata for llm[{length}]")
            config[f"{mode}_ports_path"] = self._relative_path(port_path)
        prefill_lengths = [
            length
            for length in self.config.input_sequence_lengths
            if length > 1 and (self.dflash_model_dir is None or length != self.config.dflash_block_size)
        ]
        if len(prefill_lengths) > 1:
            prefill_paths = {}
            prefill_ports = {}
            for length in sorted(prefill_lengths):
                hmm = registry.get_hmm("llm", length)
                ports = registry.get_craft_port("llm", length)
                if hmm is None or ports is None:
                    raise RuntimeError(f"Missing Craft prefill bucket {length}")
                prefill_paths[str(length)] = self._relative_path(hmm)
                prefill_ports[str(length)] = self._relative_path(ports)
            config["prefill_paths"] = prefill_paths
            config["prefill_ports_paths"] = prefill_ports
        if self.dflash_model_dir is not None:
            block_size = self.config.dflash_block_size
            verify_path = registry.get_hmm("llm", block_size)
            verify_ports = registry.get_craft_port("llm", block_size)
            if verify_path is None or verify_ports is None:
                raise RuntimeError(f"Missing verify bucket {block_size} for llm")
            config["verify_path"] = self._relative_path(verify_path)
            config["verify_ports_path"] = self._relative_path(verify_ports)
            greedy_hmm = registry.get_hmm("llm", f"greedy{block_size}")
            greedy_ports = registry.get_craft_port("llm", f"greedy{block_size}")
            if greedy_hmm is not None and greedy_ports is not None:
                config["verify_greedy_path"] = self._relative_path(greedy_hmm)
                config["verify_greedy_ports_path"] = self._relative_path(greedy_ports)
            block_hmm = registry.get_hmm("dflash", f"block{block_size}")
            block_ports = registry.get_craft_port("dflash", f"block{block_size}")
            if block_hmm is None or block_ports is None:
                raise RuntimeError("Missing dflash block graph")
            ctx_paths: dict[str, str] = {}
            ctx_ports: dict[str, str] = {}
            for length in self.config.dflash_ctx_lengths:
                key = f"ctx{length}"
                hmm = registry.get_hmm("dflash", key)
                ports = registry.get_craft_port("dflash", key)
                if hmm is None or ports is None:
                    raise RuntimeError(f"Missing dflash {key} graph")
                ctx_paths[str(length)] = self._relative_path(hmm)
                ctx_ports[str(length)] = self._relative_path(ports)
            from .craft.dflash import DFlashConfig

            dcfg = DFlashConfig.from_model_dir(self.dflash_model_dir)
            config["dflash"] = {
                "block_size": block_size,
                "mask_token_id": dcfg.mask_token_id,
                "num_layers": dcfg.num_hidden_layers,
                "selector_top_k": dcfg.selector_top_k,
                "selector_rank": dcfg.selector_rank,
                "target_layer_ids": list(dcfg.target_layer_ids),
                "taps": list(self.config.dflash_taps),
                "block_path": self._relative_path(block_hmm),
                "block_ports_path": self._relative_path(block_ports),
                "ctx_paths": ctx_paths,
                "ctx_ports_paths": ctx_ports,
                "codebooks_path": "selector_codebooks.safetensors",
            }
        return config


def create_exporter(model_type: str, **kwargs) -> BaseExporter:
    return NanbeigeExporter(model_type, **kwargs)
