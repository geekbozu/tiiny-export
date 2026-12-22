"""Component-pipeline exporter for NemoChonk (text + vision)."""

from __future__ import annotations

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

    def _build_component_specs(self):
        from .craft.specs import build_component_specs

        return build_component_specs(self.config)

    def _build_craft_groups(self):
        from .craft.specs import build_groups

        return build_groups(
            self.config,
            export_fn=self._export_craft_component,
            int8=self.int8,
        )

    def _export_craft_component(self, **params):
        from .craft.full_export import export_full_bundle

        return export_full_bundle(**params)

    def _build_config(self, registry: ArtifactRegistry) -> dict:
        return NemoChonkConfigBuilder(
            model_name=self.model_name,
            model_dir=self.model_dir,
            output_dir=self.hmm_target_dir,
            cfg=self.config,
        ).build(registry)


def create_exporter(model_type: str, **kwargs) -> NemoChonkExporter:
    return NemoChonkExporter(model_type, **kwargs)
