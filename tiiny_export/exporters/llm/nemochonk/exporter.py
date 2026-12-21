"""Component-pipeline exporter for NemoChonk (text + vision + MTP)."""

from __future__ import annotations

import os
from pathlib import Path

from tiiny_export.exporters.common.component_spec import ArtifactRegistry
from tiiny_export.exporters.common.text_exporter import BaseTextLLMExporter
from tiiny_export.exporters.llm.nemochonk.config_builder import NemoChonkConfigBuilder
from tiiny_export.exporters.llm.nemochonk.specs import MODELS


class NemoChonkExporter(BaseTextLLMExporter):
    pipeline_kind = "VLM"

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
    ) -> None:
        del quant_groups
        super().__init__(
            model_type,
            config=MODELS[model_type],
            project_root=project_root,
            work_dir=work_dir,
            output_dir=output_dir,
            model_dir=model_dir,
            int8=int8,
        )
        draft_env = os.environ.get("NEMOCHONK_DFLASH_MODEL_DIR")
        self.dflash_model_dir = str(Path(draft_env).expanduser().resolve()) if draft_env else None

    def _build_component_specs(self):
        from .craft.specs import build_component_specs

        return build_component_specs(self.config, dflash=self.dflash_model_dir is not None)

    def _build_craft_groups(self):
        from .craft.specs import build_groups

        return build_groups(
            self.config,
            export_fn=self._export_craft_component,
            int8=self.int8,
            dflash_model_dir=self.dflash_model_dir,
        )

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
        save_file(
            {"predecessor": predecessor, "successor": successor},
            os.path.join(self.hmm_target_dir, "selector_codebooks.safetensors"),
        )
        mask_source = draft_dir / "mask_embedding.safetensors"
        if mask_source.is_file():
            import shutil

            shutil.copy2(mask_source, os.path.join(self.hmm_target_dir, "mask_embedding.safetensors"))

    def _export_craft_component(self, **params):
        from .craft.full_export import export_full_bundle

        return export_full_bundle(**params)

    def _build_config(self, registry: ArtifactRegistry) -> dict:
        return NemoChonkConfigBuilder(
            model_name=self.model_name,
            model_dir=self.model_dir,
            output_dir=self.hmm_target_dir,
            cfg=self.config,
            dflash_model_dir=self.dflash_model_dir,
        ).build(registry)


def create_exporter(model_type: str, **kwargs) -> NemoChonkExporter:
    return NemoChonkExporter(model_type, **kwargs)
