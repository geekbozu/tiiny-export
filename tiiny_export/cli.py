from __future__ import annotations

import argparse
import logging
import os
from typing import Any

from tiiny_export.core.display import set_ui_mode
from tiiny_export.core.logging_utils import setup_logging
from tiiny_export.core.quantization import SUPPORTED_ACT_BITS, SUPPORTED_WEIGHT_BITS, parse_quant_groups
from tiiny_export.exporters.registry import create_exporter, list_model_types


def _parse_csv(value: str | None) -> set[str] | None:
    if value is None:
        return None
    items = {item.strip() for item in value.split(",") if item.strip()}
    return items or None


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model-type", required=True, choices=list_model_types(), help="Model type to export")
    parser.add_argument("--model-dir", default=None, help="Path to model directory (overrides config default)")
    parser.add_argument(
        "--context-length",
        type=int,
        default=None,
        help="Override model context length (model-specific; Nanbeige: 32768, 65536, 131072, 262144)",
    )
    parser.add_argument("--project-root", default=os.getcwd())
    parser.add_argument("--work-dir", default="work_dirs")
    parser.add_argument("--output-dir", default="output")
    parser.add_argument(
        "--output-name",
        default=None,
        help="Package directory name under output-dir (defaults to model directory name)",
    )
    parser.add_argument(
        "--max-concurrent",
        type=int,
        default=0,
        help="Max number of concurrent compile tasks (0 = unlimited)",
    )
    parser.add_argument(
        "--int8",
        action="store_true",
        help="Alias for --weight-bits 8 (use INT8 weight quantisation where supported)",
    )
    parser.add_argument(
        "--weight-bits",
        type=int,
        choices=SUPPORTED_WEIGHT_BITS,
        default=None,
        help="Override default SSFP weight bit-width (4-8); omit to use each model's verified default",
    )
    parser.add_argument(
        "--act-bits",
        type=int,
        choices=SUPPORTED_ACT_BITS,
        default=None,
        help="Override default activation bit-width (8 or 16); omit to use each model's verified default",
    )
    parser.add_argument(
        "--ui",
        choices=("auto", "rich", "plain"),
        default="auto",
        help="Terminal UI mode: auto (Rich dashboard on TTY, plain otherwise), rich, or plain",
    )
    parser.add_argument(
        "--quant-groups",
        type=parse_quant_groups,
        default=None,
        help="Per-group quant overrides, e.g. attention=8,ffn=4,moe=4.",
    )
    parser.add_argument("--extra-path", default=None, help="Directory providing model-specific external assets")
    parser.add_argument("--codec-dir", default=None, help="Directory providing model-specific codec assets")
    parser.add_argument("--vae-dir", default=None, help="Directory providing a separate VAE/decoder checkpoint")
    parser.add_argument("--tokenizer-dir", default=None, help="Directory providing model-specific tokenizer assets")
    parser.add_argument(
        "--preprocess-dir",
        default=None,
        help="Directory providing preprocessing checkpoints",
    )
    parser.add_argument("--whisper-model-dir", default=None, help="Local whisper-base checkpoint")


def _add_run_args(parser: argparse.ArgumentParser, *, allow_skip_stages: bool = True) -> None:
    parser.add_argument("--skip-postprocess", action="store_true", help="Skip package/config post-processing")
    parser.add_argument("--stages", type=str, default=None, help="Comma-separated stage names to include")
    if allow_skip_stages:
        parser.add_argument(
            "--skip-stages",
            type=str,
            default=None,
            help="Comma-separated stage names to exclude",
        )
    parser.add_argument(
        "--reuse-artifacts",
        action="store_true",
        help="Load existing artifacts.json before running stages",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export models to Craft HMM artifacts and runtime packages")
    _add_common_args(parser)

    subparsers = parser.add_subparsers(dest="command")

    export_parser = subparsers.add_parser("export", help="Run export stages and package a complete runtime config")
    _add_run_args(export_parser)

    stage_parser = subparsers.add_parser("stage", help="Run only selected stages and update artifacts.json")
    stage_parser.add_argument("stage_names", help="Comma-separated stage names to run")
    _add_run_args(stage_parser, allow_skip_stages=False)
    stage_parser.add_argument(
        "--package",
        action="store_true",
        help="Run package post-processing after selected stages",
    )

    package_parser = subparsers.add_parser("package", help="Build runtime package/config from artifacts.json")
    package_parser.add_argument(
        "--skip-postprocess",
        action="store_true",
        help="Load artifacts.json but skip post-processing",
    )

    subparsers.add_parser("list-stages", help="List exporter stages and exit")

    # Backward-tolerant top-level run flags. If no subcommand is provided, the
    # command behaves like `export`.
    _add_run_args(parser)
    return parser


def _is_explicit_local_path(value: str) -> bool:
    return os.path.isabs(os.path.expanduser(value)) or value.startswith(("./", "../", "~"))


def _resolve_project_root(value: str) -> str:
    return os.path.abspath(os.path.expanduser(value))


def _resolve_project_local_path(value: str, project_root: str) -> str:
    expanded = os.path.expanduser(value)
    if os.path.isabs(expanded):
        return os.path.abspath(expanded)
    return os.path.abspath(os.path.join(project_root, expanded))


def _resolve_local_or_repo_arg(value: str | None, project_root: str) -> str | None:
    if value is None:
        return None
    if _is_explicit_local_path(value):
        return _resolve_project_local_path(value, project_root)
    local_candidate = _resolve_project_local_path(value, project_root)
    if os.path.exists(local_candidate):
        return local_candidate
    return value


def _resolve_output_dir_arg(value: str, project_root: str) -> str:
    if _is_explicit_local_path(value):
        return _resolve_project_local_path(value, project_root)
    return value


def _build_exporter_kwargs(args: argparse.Namespace, project_root: str) -> dict[str, Any]:
    exporter_kwargs: dict[str, Any] = {}
    if getattr(args, "context_length", None) is not None:
        exporter_kwargs["context_length"] = args.context_length
    if args.extra_path is not None:
        exporter_kwargs["extra_path"] = _resolve_project_local_path(args.extra_path, project_root)
    if args.codec_dir is not None:
        exporter_kwargs["codec_dir"] = _resolve_project_local_path(args.codec_dir, project_root)
    if args.vae_dir is not None:
        exporter_kwargs["vae_dir"] = _resolve_local_or_repo_arg(args.vae_dir, project_root)
    if args.tokenizer_dir is not None:
        exporter_kwargs["tokenizer_dir"] = _resolve_project_local_path(args.tokenizer_dir, project_root)
    if args.preprocess_dir is not None:
        exporter_kwargs["preprocess_dir"] = _resolve_project_local_path(args.preprocess_dir, project_root)
    if args.whisper_model_dir is not None:
        exporter_kwargs["whisper_model_dir"] = _resolve_project_local_path(args.whisper_model_dir, project_root)
    return exporter_kwargs


def _create_exporter(args: argparse.Namespace):
    project_root = _resolve_project_root(args.project_root)
    model_dir = _resolve_local_or_repo_arg(args.model_dir, project_root)
    work_dir = _resolve_project_local_path(args.work_dir, project_root)
    output_dir = _resolve_output_dir_arg(args.output_dir, project_root)
    if args.int8 and args.weight_bits is not None and args.weight_bits != 8:
        raise ValueError("--int8 cannot be combined with --weight-bits != 8")
    weight_bits = 8 if args.int8 else args.weight_bits
    return create_exporter(
        args.model_type,
        project_root=project_root,
        work_dir=work_dir,
        output_dir=output_dir,
        model_dir=model_dir,
        output_name=args.output_name,
        int8=bool(args.int8 or args.weight_bits == 8),
        weight_bits=weight_bits,
        act_bits=args.act_bits,
        quant_groups=args.quant_groups,
        max_concurrent=args.max_concurrent,
        exporter_kwargs=_build_exporter_kwargs(args, project_root),
    )


def _list_stages(exporter) -> None:
    for stage in exporter._build_stages():
        print(stage.name)


def main() -> None:
    setup_logging(logging.INFO)
    args = build_parser().parse_args()
    set_ui_mode(args.ui)
    command = args.command or "export"
    exporter = _create_exporter(args)

    if command == "list-stages":
        _list_stages(exporter)
        return

    if command == "package":
        exporter.run_export_pipeline(
            skip_postprocess=args.skip_postprocess,
            package_only=True,
            load_manifest=True,
            require_manifest=True,
            require_complete_config=True,
        )
        return

    if command == "stage":
        include_stages = _parse_csv(args.stage_names)
        if args.stages:
            extra = _parse_csv(args.stages) or set()
            include_stages = (include_stages or set()) | extra
        exporter.run_export_pipeline(
            skip_postprocess=not args.package or args.skip_postprocess,
            include_stages=include_stages,
            load_manifest=True,
            reuse_artifacts=args.reuse_artifacts,
            require_manifest=False,
            require_complete_config=args.package,
        )
        return

    include_stages = _parse_csv(args.stages)
    skip_stages = _parse_csv(args.skip_stages)
    exporter.run_export_pipeline(
        skip_postprocess=args.skip_postprocess,
        skip_stages=skip_stages,
        include_stages=include_stages,
        load_manifest=args.reuse_artifacts,
        reuse_artifacts=args.reuse_artifacts,
        require_manifest=False,
        require_complete_config=not args.skip_postprocess,
    )


if __name__ == "__main__":
    main()
