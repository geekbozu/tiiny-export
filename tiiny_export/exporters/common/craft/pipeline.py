"""Deterministic Craft export, compilation, and bundle materialization pipeline.

Models keep their own graph construction, quantization policies, and special
weight resolvers, while inheriting one uniform lifecycle:

    declare graphs -> validate/merge bindings -> emit IR (on demand)
      -> compile graphs (serial or parallel) -> validate weight slots
      -> materialize shared weight packages & lookup assets -> CraftBundle
"""

from __future__ import annotations

import importlib
import os
import pickle
import re
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from tiiny_export.core.diagnostics import current_run, phase, run_context
from tiiny_export.core.display import fmt_elapsed
from tiiny_export.core.io import write_json
from tiiny_export.exporters.common.component_spec import CraftBundle
from tiiny_export.exporters.common.craft.artifacts import (
    LookupAsset,
    add_sdk_package,
    materialize_lookup_assets,
)
from tiiny_export.exporters.common.craft.inspect import emit_program_artifacts, record_compilation
from tiiny_export.exporters.common.craft.pack_cache import transform_output_cache
from tiiny_export.exporters.common.craft.scheduler import (
    compute_worker_jobs,
    graph_block_signatures,
    run_craft_tasks,
)


if TYPE_CHECKING:
    import tiiny_ir as tir

    from tiiny_craft.weights.registry import BindingRegistry
    from tiiny_export.exporters.common.craft.weights import CraftCompileSamples, CraftWeightResolver


EmitIRMode = Literal["auto", "always", "never"]


def validate_safe_name(name: str, *, label: str = "model_name") -> str:
    """Validate a directory-safe artifact identifier."""
    if not name or Path(name).name != name or name in (".", "..") or "\\" in name:
        raise ValueError(f"{label} must be a directory-safe name, got {name!r}")
    return name


def slugify_token(value: str | int) -> str:
    """Normalize a bucket or artifact token into a clean lowercase identifier."""
    text = str(value).strip().lower()
    text = text.replace(":", "x")
    text = re.sub(r"[^a-z0-9_]+", "_", text).strip("_")
    if not text:
        raise ValueError(f"cannot normalize empty artifact token: {value!r}")
    return text


def format_graph_name(model_name: str, component: str, bucket_slug: str | None = None) -> str:
    """Build a canonical self-describing graph stem: <model>_<component>[_<bucket>]."""
    parts = [slugify_token(model_name), slugify_token(component)]
    if bucket_slug:
        parts.append(slugify_token(bucket_slug))
    return "_".join(parts)


def default_cpp_v2_build_options(*, flash_attention: int = 0, jobs: int = 8) -> tir.BuildOptions:
    """Return the standard XH2 cpp-v2 ``tir.BuildOptions`` shared by Craft video/model graphs."""
    import tiiny_ir as tir

    return tir.BuildOptions(
        ncore=2,
        opt_level=2,
        subgraph_level=0,
        intrinsic_mode=True,
        jobs=jobs,
        codegen_backend="cpp-v2",
        flash_attention=flash_attention,
    )


def with_named_ports(
    program: tir.Program,
    inputs: Sequence[str],
    outputs: Sequence[str],
    *,
    scratch: str = "sdk_scratch",
) -> tir.Program:
    """Attach explicit ``tir.PortNaming`` to a dataflow ``tir.Program``."""
    import tiiny_ir as tir

    return replace(
        program,
        dataflow=replace(
            program.dataflow,
            port_names=tir.PortNaming(inputs=tuple(inputs), outputs=tuple(outputs), scratch=scratch),
        ),
    )


@dataclass(frozen=True)
class CraftCacheLayout:
    """Canonical cache directory layout under <work-dir>/<model>/cache/craft/."""

    root: Path

    @classmethod
    def from_dir(cls, cache_dir: str | Path) -> CraftCacheLayout:
        return cls(Path(cache_dir).resolve())

    @property
    def sdk(self) -> Path:
        return self.root / "sdk"

    def compile_samples(self, weight_group: str) -> Path:
        return self.root / "compile_samples" / slugify_token(weight_group)

    def quantized_params(self, weight_group: str) -> Path:
        return self.root / "quantized_params" / slugify_token(weight_group)

    def baked_params(self, weight_group: str) -> Path:
        return self.root / "baked_params" / slugify_token(weight_group)


@dataclass(frozen=True)
class CraftGraphSpec:
    """One declarative graph bucket owned by a CraftExportPipeline."""

    component: str
    bucket: str | int
    name: str
    weight_group: str
    program: tir.Program
    registry: BindingRegistry
    compile_options: tir.BuildOptions
    block_names: Mapping[str, str] | None = None
    inputs: Mapping[str, tir.TensorSpec] | None = None
    outputs: Mapping[str, tir.TensorSpec] | None = None

    @cached_property
    def plan(self) -> tir.ExecutionPlan:
        import tiiny_ir as tir

        return tir.capture_program(self.program)

    @cached_property
    def debug_plan(self) -> tir.ExecutionPlan:
        import tiiny_ir as tir

        from tiiny_craft.ir.debug import readable_ir

        # Semantic debug locations must never enter compiler cache identities.
        with readable_ir():
            return tir.capture_program(self.program)


def _resolve_debug_dir(*, cache: CraftCacheLayout, model_name: str, debug_dir: str | Path | None) -> Path:
    if debug_dir is not None:
        return Path(debug_dir).resolve()
    run = current_run()
    if run is not None:
        return (run.component_directory or run.directory / "components" / slugify_token(model_name)) / "ir"
    return cache.root / "debug" / slugify_token(model_name) / "ir"


def _worker_log(tag: str, message: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] [{tag}] {message}", flush=True)


def _fmt_bytes(num_bytes: int) -> str:
    value = float(max(0, num_bytes))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024.0 or unit == "TB":
            return f"{int(value)} {unit}" if unit == "B" else f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{num_bytes} B"


def _compile_report_summary(compiled: Any) -> str | None:
    report = getattr(compiled, "report", None)
    blocks = getattr(report, "blocks", ()) if report is not None else ()
    parts: list[str] = []
    if blocks:
        hits = sum(1 for block in blocks if getattr(block, "cache_hit", False))
        parts.append(f"blocks {hits}/{len(blocks)} cached")
    schedule_hit = getattr(compiled, "schedule_hit", None)
    if isinstance(schedule_hit, bool):
        parts.append("schedule hit" if schedule_hit else "schedule miss")
    return ", ".join(parts) if parts else None


def _has_external_stages(program: Any) -> bool:
    import tiiny_ir as tir

    external_type = getattr(tir, "ExternalStage", None)
    if external_type is None:
        return False
    return any(isinstance(stage, external_type) for stage in getattr(program, "following", ()))


def _prepare_graph_spec(
    spec: CraftGraphSpec,
    *,
    resolver: CraftWeightResolver,
    samples: CraftCompileSamples,
    sdk_cache_dir: Path,
    graph_debug_dir: Path,
    emit_ir: EmitIRMode = "auto",
    transform_compiled=None,
) -> tir.CompiledGraph:
    """Compile one graph with on-demand readable IR emission and weight-slot audit."""
    import tiiny_ir as tir

    if emit_ir not in ("auto", "always", "never"):
        raise ValueError(f"unsupported emit_ir mode: {emit_ir!r}")
    total_t0 = time.monotonic()
    opts = spec.compile_options
    opt_bits = [
        f"component={spec.component}",
        f"bucket={spec.bucket}",
    ]
    if hasattr(opts, "opt_level"):
        opt_bits.append(f"O{opts.opt_level}")
    if hasattr(opts, "ncore"):
        opt_bits.append(f"ncore={opts.ncore}")
    if hasattr(opts, "jobs"):
        opt_bits.append(f"jobs={opts.jobs}")
    _worker_log("craft:compile", f"start {spec.name} ({', '.join(opt_bits)})")

    graph_debug_dir.mkdir(parents=True, exist_ok=True)
    index_path = graph_debug_dir / "index.json"
    document: dict[str, Any] | None = None
    has_external = _has_external_stages(spec.program)

    if has_external:
        prepare_target: Any = spec.program
        _worker_log("craft:compile", f"external stages detected; skipping plan capture/debug IR for {spec.name}")
    else:
        t0 = time.monotonic()
        plan = spec.plan
        prepare_target = plan
        block_count = len(getattr(getattr(plan, "lowered", None), "blocks", ()) or ())
        _worker_log(
            "craft:compile",
            f"captured plan ({block_count} block(s)) in {fmt_elapsed(time.monotonic() - t0)}",
        )
        if emit_ir == "always" or (emit_ir == "auto" and not index_path.is_file()):
            t0 = time.monotonic()
            with spec.debug_plan.reuse():
                document = emit_program_artifacts(spec.program, graph_debug_dir, block_names=spec.block_names)
            _worker_log("craft:compile", f"emitted debug IR in {fmt_elapsed(time.monotonic() - t0)}")

    _worker_log("craft:compile", f"preparing {spec.name} ...")
    t0 = time.monotonic()
    compiled = tir.prepare(
        prepare_target,
        options=spec.compile_options,
        cache_dir=sdk_cache_dir,
        name=spec.name,
        compile_weights=samples,
        diagnostics_dir=graph_debug_dir / "compiled",
    )
    prep_elapsed = time.monotonic() - t0
    summary = _compile_report_summary(compiled)
    summary_suffix = f" ({summary})" if summary else ""
    _worker_log("craft:compile", f"prepared {spec.name} in {fmt_elapsed(prep_elapsed)}{summary_suffix}")
    if resolver.reads:
        raise RuntimeError(f"{spec.name}: compilation must not read checkpoint payloads")

    t0 = time.monotonic()
    audit = resolver.validate_compiled_weights(compiled, registry=spec.registry)
    if transform_compiled is not None:
        compiled = transform_compiled(spec, compiled, graph_debug_dir)
    if has_external:
        if emit_ir != "never":
            document = {"version": 1, "purpose": "debug_only", "external_stages": True}
    elif emit_ir == "auto" and document is None:
        had_miss = compiled.report is not None and (
            not compiled.schedule_hit or any(not block.cache_hit for block in compiled.report.blocks)
        )
        if had_miss:
            with spec.debug_plan.reuse():
                document = emit_program_artifacts(spec.program, graph_debug_dir, block_names=spec.block_names)

    if document is not None:
        document["build_options"] = asdict(spec.compile_options)
        document["weight_binding_audit"] = audit
        record_compilation(graph_debug_dir, document, compiled)
    slot_count = audit.get("slot_count") if isinstance(audit, Mapping) else None
    slot_info = f" ({slot_count} weight slots)" if slot_count is not None else ""
    _worker_log("craft:compile", f"validated bindings{slot_info} in {fmt_elapsed(time.monotonic() - t0)}")
    _worker_log("craft:compile", f"done {spec.name} (total {fmt_elapsed(time.monotonic() - total_t0)})")
    return compiled


def _load_pipeline_class(qualname: str) -> type[CraftExportPipeline]:
    module_name, class_name = qualname.split(":", 1)
    cls = getattr(importlib.import_module(module_name), class_name)
    if not isinstance(cls, type) or not issubclass(cls, CraftExportPipeline):
        raise TypeError(f"{qualname} is not a CraftExportPipeline subclass")
    return cls


@dataclass(frozen=True)
class _CompiledGraphTransfer:
    compiled: Any
    binding_names: tuple[str, ...]
    binding_rows: tuple[tuple[Any, ...], ...]


def _transfer_compiled_graph(compiled: Any) -> Any:
    """Keep logical bindings while omitting dynamically generated slot classes from pickle."""
    bindings = getattr(compiled, "_bindings", None)
    if bindings is None:
        return compiled
    return _CompiledGraphTransfer(replace(compiled, _bindings=None), bindings.names, bindings.rows)


def _restore_compiled_graph(compiled: Any, spec: CraftGraphSpec) -> Any:
    if not isinstance(compiled, _CompiledGraphTransfer):
        return compiled
    bindings = replace(spec.program.constants, names=compiled.binding_names, rows=compiled.binding_rows)
    return replace(compiled.compiled, _bindings=bindings)


def _materialize_bundle_worker(
    *,
    pipeline_class: str,
    pipeline_kwargs: dict[str, Any],
    cache_dir: str,
    compiled_path: str,
    output_dir: str,
    bundle_kwargs: dict[str, Any],
    jobs: int,
) -> CraftBundle:
    if type(jobs) is not int or jobs < 1:
        raise ValueError("materialization jobs must be a positive integer")
    # Parallelism inside materialize_bundle runs across independent weights in a
    # ThreadPoolExecutor; pin inner BLAS/OpenMP/Torch threads to 1 to prevent
    # N*N thread oversubscription and keep CPU baking bit-deterministic.
    inner_threads = 1 if jobs > 1 else jobs
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(inner_threads)
    pipeline = _load_pipeline_class(pipeline_class)(**pipeline_kwargs)
    cache = CraftCacheLayout.from_dir(cache_dir)
    specs, resolvers = pipeline._prepare_specs_and_resolvers(cache=cache)
    import torch

    torch.set_num_threads(inner_threads)
    with Path(compiled_path).open("rb") as stream:
        transferred = pickle.load(stream)
    compiled = tuple(_restore_compiled_graph(graph, spec) for graph, spec in zip(transferred, specs, strict=True))
    return pipeline.materialize_bundle(
        specs=specs, compiled=compiled, resolvers=resolvers, output_dir=output_dir, jobs=jobs, **bundle_kwargs
    )


@dataclass
class DeferredCraftSubmission:
    """Captured CraftExportPipeline build ready for cross-group async compilation."""

    pipeline: CraftExportPipeline
    specs: tuple[CraftGraphSpec, ...]
    resolvers: dict[str, Any]
    cache_dir: Path
    ir_root: Path
    output_dir: Path
    emit_ir: EmitIRMode
    bundle_kwargs: dict[str, Any]


class _DeferredCraftBuild(BaseException):
    """Internal control-flow sentinel returning a deferred Craft build to run_craft_group."""

    def __init__(self, submission: DeferredCraftSubmission) -> None:
        super().__init__("deferred craft build")
        self.submission = submission


_defer_craft_capture: ContextVar[bool] = ContextVar("tiiny_export_defer_craft_capture", default=False)


@contextmanager
def defer_craft_bundle_capture():
    """Cause CraftExportPipeline.export_bundle to capture specs and defer compilation."""
    token = _defer_craft_capture.set(True)
    try:
        yield
    finally:
        _defer_craft_capture.reset(token)


def _compile_graph_worker(
    *,
    pipeline_class: str,
    pipeline_kwargs: dict[str, Any],
    graph_name: str,
    cache_dir: str,
    debug_dir: str,
    emit_ir: EmitIRMode,
    jobs_override: int | None = None,
) -> Any:
    """Generic fresh-interpreter worker for compiling one named CraftGraphSpec."""
    from tiiny_export.exporters.common.craft.weights import CraftCompileSamples

    cls = _load_pipeline_class(pipeline_class)
    pipeline = cls(**pipeline_kwargs)
    cache = CraftCacheLayout.from_dir(cache_dir)
    spec = pipeline.build_graph(graph_name)
    if spec is None:
        raise KeyError(f"worker could not find declared graph {graph_name!r}")
    if jobs_override is not None and hasattr(spec.compile_options, "jobs"):
        spec = replace(spec, compile_options=replace(spec.compile_options, jobs=jobs_override))
    namespace = pipeline.cache_namespace(spec.weight_group)
    resolver = pipeline.create_resolver(spec.weight_group, spec.registry, cache.quantized_params(namespace))
    samples = CraftCompileSamples(resolver, cache.compile_samples(namespace))
    compiled = _prepare_graph_spec(
        spec,
        resolver=resolver,
        samples=samples,
        sdk_cache_dir=cache.sdk,
        graph_debug_dir=Path(debug_dir) / spec.name,
        emit_ir=emit_ir,
        transform_compiled=pipeline.transform_compiled_graph,
    )
    return _transfer_compiled_graph(compiled)


@dataclass(frozen=True)
class GraphEntry:
    """Declarative lazy graph entry mapping one canonical graph name to its builder."""

    name: str
    build: Callable[[], CraftGraphSpec]


class CraftExportPipeline:
    """Template-method base class for deterministic Craft export and compilation.

    Subclasses own only model-specific declarations:
      - ``build_graphs()`` (required)
      - ``create_resolver(...)`` (optional; defaults to CraftWeightResolver)
      - ``cache_namespace(...)`` (optional; shares internal caches across weight groups)
      - ``materialize_assets(...)`` (optional; defaults to no extra assets)
      - ``post_compile_check(...)`` (optional)
      - ``worker_kwargs()`` (must return JSON-serializable kwargs to reconstruct
        this pipeline inside parallel compile workers)
    """

    def __init__(self, *, model_dir: str | Path, model_name: str) -> None:
        self.model_dir = Path(model_dir).resolve()
        self.model_name = validate_safe_name(model_name)

    def worker_kwargs(self) -> dict[str, Any]:
        """Return JSON-serializable __init__ kwargs for parallel worker reconstruction."""
        return {"model_dir": str(self.model_dir), "model_name": self.model_name}

    def graph_entries(self) -> Sequence[GraphEntry] | None:
        """Optional declarative graph catalog; when implemented, drives both build_graphs() and build_graph()."""
        return None

    def build_graphs(self) -> list[CraftGraphSpec]:
        """Declare every graph bucket without reading checkpoint tensor payloads."""
        entries = self.graph_entries()
        if entries is not None:
            return [entry.build() for entry in entries]
        raise NotImplementedError

    def build_graph(self, graph_name: str) -> CraftGraphSpec | None:
        """Build one named graph bucket; avoids constructing sibling buckets in workers."""
        entries = self.graph_entries()
        if entries is not None:
            for entry in entries:
                if entry.name == graph_name:
                    return entry.build()
            return None
        return next((item for item in self.build_graphs() if item.name == graph_name), None)

    def cache_namespace(self, weight_group: str) -> str:
        """Choose internal sample/parameter storage independently of deployment weight groups."""
        return weight_group

    def create_resolver(
        self,
        weight_group: str,
        registry: BindingRegistry,
        params_cache_dir: Path,
    ) -> CraftWeightResolver:
        from tiiny_export.exporters.common.craft.weights import CraftWeightResolver

        del weight_group
        return CraftWeightResolver(self.model_dir, registry, cache_dir=params_cache_dir)

    def materialize_assets(
        self,
        weight_group: str,
        resolver: CraftWeightResolver,
        bundle_root: Path,
    ) -> dict[str, dict[str, str]]:
        del weight_group, resolver, bundle_root
        return {}

    def transform_compiled_graph(
        self,
        spec: CraftGraphSpec,
        compiled: tir.CompiledGraph,
        graph_debug_dir: Path,
    ) -> tir.CompiledGraph:
        del spec, graph_debug_dir
        return compiled

    def post_compile_check(
        self,
        weight_group: str,
        specs: tuple[CraftGraphSpec, ...],
        compiled: tuple[tir.CompiledGraph, ...],
    ) -> None:
        del weight_group, specs, compiled

    # -- deterministic common path ------------------------------------------

    @staticmethod
    def _validate_specs(specs: Sequence[CraftGraphSpec]) -> tuple[CraftGraphSpec, ...]:
        items = tuple(specs)
        if not items:
            raise ValueError("CraftExportPipeline.build_graphs() returned no graphs")
        names = [spec.name for spec in items]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate Craft graph names: {names}")
        buckets = [(spec.component, spec.bucket) for spec in items]
        if len(set(buckets)) != len(buckets):
            raise ValueError(f"duplicate Craft (component, bucket) declarations: {buckets}")
        return items

    @staticmethod
    def _group_specs(specs: Sequence[CraftGraphSpec]) -> dict[str, tuple[CraftGraphSpec, ...]]:
        grouped: dict[str, list[CraftGraphSpec]] = {}
        for spec in specs:
            grouped.setdefault(spec.weight_group, []).append(spec)
        return {group: tuple(members) for group, members in grouped.items()}

    def export_mlir(self, output_dir: str | Path) -> dict[str, Any]:
        """Emit verified MLIR and readable views for every graph without reading weights."""
        root = Path(output_dir).resolve()
        ir_root = root / "ir"
        ir_root.mkdir(parents=True, exist_ok=True)
        with phase("export", "build_graphs"):
            specs = self._validate_specs(self.build_graphs())
        records: list[dict[str, Any]] = []
        for spec in specs:
            graph_dir = ir_root / spec.name
            with phase("export", spec.name, artifact_directory=graph_dir), spec.debug_plan.reuse():
                emit_program_artifacts(spec.program, graph_dir, block_names=spec.block_names)
            record: dict[str, Any] = {
                "name": spec.name,
                "component": spec.component,
                "bucket": spec.bucket,
                "weight_group": spec.weight_group,
                "index": f"{spec.name}/index.json",
            }
            if spec.inputs is not None:
                record["inputs"] = {k: {"shape": list(v.shape), "dtype": v.dtype} for k, v in spec.inputs.items()}
            if spec.outputs is not None:
                record["outputs"] = {k: {"shape": list(v.shape), "dtype": v.dtype} for k, v in spec.outputs.items()}
            records.append(record)
        document = {
            "version": 1,
            "purpose": "debug_only",
            "model_name": self.model_name,
            "graphs": records,
        }
        write_json(ir_root / "index.json", document)
        return document

    def _prepare_specs_and_resolvers(
        self,
        *,
        cache: CraftCacheLayout,
    ) -> tuple[tuple[CraftGraphSpec, ...], dict[str, CraftWeightResolver]]:
        from tiiny_craft.weights.registry import BindingRegistry

        with phase("export", "build_graphs"):
            specs = self._validate_specs(self.build_graphs())
        groups = self._group_specs(specs)
        resolvers: dict[str, CraftWeightResolver] = {}
        for weight_group, members in groups.items():
            merged = BindingRegistry.merge(spec.registry for spec in members)
            resolvers[weight_group] = self.create_resolver(
                weight_group, merged, cache.quantized_params(self.cache_namespace(weight_group))
            )
        return specs, resolvers

    def compile(
        self,
        *,
        cache_dir: str | Path,
        debug_dir: str | Path | None = None,
        max_concurrent: int | None = None,
        emit_ir: EmitIRMode = "auto",
    ) -> tuple[tuple[CraftGraphSpec, ...], tuple[tir.CompiledGraph, ...], dict[str, CraftWeightResolver]]:
        """Validate bindings across all graphs, compile every bucket, and return resolvers per weight group."""
        from tiiny_export.exporters.common.craft.weights import CraftCompileSamples

        cache = CraftCacheLayout.from_dir(cache_dir)
        ir_root = _resolve_debug_dir(cache=cache, model_name=self.model_name, debug_dir=debug_dir)
        specs, resolvers = self._prepare_specs_and_resolvers(cache=cache)
        groups = self._group_specs(specs)

        run = current_run()
        limit = (run.max_concurrent if run is not None else 1) if max_concurrent is None else max_concurrent
        if type(limit) is not int or limit < 0:
            raise ValueError("max_concurrent must be a nonnegative integer (0 = unlimited)")

        if limit == 1 or len(specs) < 2:
            samples_by_group = {
                group: CraftCompileSamples(resolver, cache.compile_samples(self.cache_namespace(group)))
                for group, resolver in resolvers.items()
            }
            compiled_list: list[tir.CompiledGraph] = []
            for spec in specs:
                graph_dir = ir_root / spec.name
                with phase("compile", spec.name, artifact_directory=graph_dir):
                    compiled_list.append(
                        _prepare_graph_spec(
                            spec,
                            resolver=resolvers[spec.weight_group],
                            samples=samples_by_group[spec.weight_group],
                            sdk_cache_dir=cache.sdk,
                            graph_debug_dir=graph_dir,
                            emit_ir=emit_ir,
                            transform_compiled=self.transform_compiled_graph,
                        )
                    )
            compiled = tuple(compiled_list)
        else:
            cls = type(self)
            qualname = f"{cls.__module__}:{cls.__qualname__}"
            init_kwargs = self.worker_kwargs()
            worker_budget = len(specs) if limit == 0 else min(limit, len(specs))
            block_sigs = {spec.name: graph_block_signatures(spec) for spec in specs}
            tasks = []
            for spec in specs:
                default_jobs = getattr(spec.compile_options, "jobs", 8)
                jobs_override = compute_worker_jobs(default_jobs, worker_budget)
                worker_kwargs: dict[str, Any] = {
                    "pipeline_class": qualname,
                    "pipeline_kwargs": init_kwargs,
                    "graph_name": spec.name,
                    "cache_dir": str(cache.root),
                    "debug_dir": str(ir_root),
                    "emit_ir": emit_ir,
                }
                if jobs_override != default_jobs:
                    worker_kwargs["jobs_override"] = jobs_override
                tasks.append(
                    {
                        "name": spec.name,
                        "artifact_directory": str(ir_root / spec.name),
                        "kwargs": worker_kwargs,
                    }
                )
            compiled = tuple(
                run_craft_tasks(
                    f"{__name__}:_compile_graph_worker",
                    tasks,
                    max_concurrent=limit,
                    block_sigs_by_name=block_sigs,
                )
            )
            compiled = tuple(_restore_compiled_graph(graph, spec) for graph, spec in zip(compiled, specs, strict=True))

        compiled_by_name = {spec.name: graph for spec, graph in zip(specs, compiled, strict=True)}
        for weight_group, members in groups.items():
            self.post_compile_check(
                weight_group,
                members,
                tuple(compiled_by_name[spec.name] for spec in members),
            )
        return specs, compiled, resolvers

    def materialize_bundle(
        self,
        *,
        specs: tuple[CraftGraphSpec, ...],
        compiled: tuple[tir.CompiledGraph, ...],
        resolvers: dict[str, CraftWeightResolver],
        output_dir: str | Path,
        jobs: int | None = None,
    ) -> CraftBundle:
        """Run post-compile checks and materialize shared weight packages into a fresh CraftBundle."""
        import tiiny_ir as tir

        total_t0 = time.monotonic()
        root = Path(output_dir).resolve()
        if root.exists():
            raise FileExistsError(root)
        groups = self._group_specs(specs)
        jobs_info = f", jobs={jobs}" if jobs is not None else ""
        _worker_log(
            "craft:pack",
            f"start {self.model_name} ({len(specs)} graph(s), {len(groups)} weight group(s){jobs_info})",
        )
        compiled_by_name = {spec.name: graph for spec, graph in zip(specs, compiled, strict=True)}
        for weight_group, members in groups.items():
            self.post_compile_check(
                weight_group,
                members,
                tuple(compiled_by_name[spec.name] for spec in members),
            )

        bundle = CraftBundle(str(root), {}, {})
        single_group = len(groups) == 1

        for weight_group, members in groups.items():
            package_dir = root if single_group else root / weight_group
            group_compiled = tuple(compiled_by_name[spec.name] for spec in members)
            resolver = resolvers[weight_group]
            reads_before = sum(resolver.reads.values()) if hasattr(resolver, "reads") else 0
            _worker_log("craft:pack", f"packing {weight_group} ({len(members)} graph(s)) ...")
            t0 = time.monotonic()
            batch_ctx = resolver.batch_fingerprints() if hasattr(resolver, "batch_fingerprints") else nullcontext()
            with phase("package", weight_group, artifact_directory=package_dir), batch_ctx:
                if jobs is not None and jobs > 1 and hasattr(resolver, "prefetch_quantized"):
                    req_keys = {
                        src.checkpoint_key
                        for graph in group_compiled
                        for req in getattr(graph, "weight_requirements", ())
                        for src in req.sources
                    }
                    t_pre = time.monotonic()
                    warmed = resolver.prefetch_quantized(req_keys, jobs=jobs)
                    if warmed:
                        _worker_log(
                            "craft:pack",
                            f"prepared {warmed} quantized weight(s) for {weight_group} "
                            f"in {fmt_elapsed(time.monotonic() - t_pre)}",
                        )
                with transform_output_cache(resolver, jobs=jobs):
                    package = tir.export_package(
                        group_compiled, resolver, package_dir, **({"jobs": jobs} if jobs is not None else {})
                    )
            pack_elapsed = time.monotonic() - t0
            reads_delta = (sum(resolver.reads.values()) - reads_before) if hasattr(resolver, "reads") else 0
            bin_size = package.weights.stat().st_size if package.weights.is_file() else 0
            _worker_log(
                "craft:pack",
                f"packed {weight_group}: {len(members)} hmm(s), weights.bin {_fmt_bytes(bin_size)}, "
                f"{reads_delta} checkpoint read(s) in {fmt_elapsed(pack_elapsed)}",
            )
            component_graphs: dict[str, dict[Any, str]] = {}
            for spec, graph in zip(members, group_compiled, strict=True):
                component_graphs.setdefault(spec.component, {})[spec.bucket] = graph.name
            add_sdk_package(bundle, package, weight_group, component_graphs)
            t_assets = time.monotonic()
            extra_assets = self.materialize_assets(weight_group, resolver, root)
            asset_count = sum(len(v) for v in extra_assets.values())
            if asset_count:
                _worker_log(
                    "craft:pack",
                    f"materialized {asset_count} runtime asset(s) for {weight_group} "
                    f"in {fmt_elapsed(time.monotonic() - t_assets)}",
                )
            for component_name, assets in extra_assets.items():
                if component_name not in bundle.components:
                    raise KeyError(f"materialize_assets referenced unknown component {component_name!r}")
                bundle.components[component_name].assets.update(assets)

        _worker_log("craft:pack", f"done {self.model_name} (total {fmt_elapsed(time.monotonic() - total_t0)})")
        return bundle

    def export_bundle(
        self,
        *,
        output_dir: str | Path,
        cache_dir: str | Path,
        debug_dir: str | Path | None = None,
        max_concurrent: int | None = None,
        emit_ir: EmitIRMode = "auto",
    ) -> CraftBundle:
        """Compile all buckets and materialize shared weight packages into a fresh CraftBundle."""
        root = Path(output_dir).resolve()
        if root.exists():
            raise FileExistsError(root)
        bundle_kwargs: dict[str, Any] = {}
        if _defer_craft_capture.get():
            cache = CraftCacheLayout.from_dir(cache_dir)
            ir_root = _resolve_debug_dir(cache=cache, model_name=self.model_name, debug_dir=debug_dir)
            specs, resolvers = self._prepare_specs_and_resolvers(cache=cache)
            raise _DeferredCraftBuild(
                DeferredCraftSubmission(
                    pipeline=self,
                    specs=specs,
                    resolvers=resolvers,
                    cache_dir=cache.root,
                    ir_root=ir_root,
                    output_dir=root,
                    emit_ir=emit_ir,
                    bundle_kwargs=bundle_kwargs,
                )
            )
        specs, compiled, resolvers = self.compile(
            cache_dir=cache_dir,
            debug_dir=debug_dir,
            max_concurrent=max_concurrent,
            emit_ir=emit_ir,
        )
        return self.materialize_bundle(
            specs=specs,
            compiled=compiled,
            resolvers=resolvers,
            output_dir=root,
            **bundle_kwargs,
        )


class TextCraftPipeline(CraftExportPipeline):
    """Thin specialization for single-component Text/VLM LLM Craft exporters."""

    component_name: str = "llm"

    def __init__(
        self,
        *,
        model_dir: str | Path,
        model_name: str,
        context_length: int,
        input_sequence_lengths: Sequence[int] = (256, 1),
        int8: bool = False,
        quant_groups: dict[str, Any] | None = None,
        cache_hmfp: bool = True,
        expected_num_layers: int | None = None,
    ) -> None:
        super().__init__(model_dir=model_dir, model_name=model_name)
        lengths = tuple(int(length) for length in input_sequence_lengths)
        if not lengths or len(set(lengths)) != len(lengths):
            raise ValueError("require nonempty distinct sequence-length buckets")
        self.context_length = int(context_length)
        self.input_sequence_lengths = lengths
        self.int8 = bool(int8)
        self.quant_groups = quant_groups
        self.cache_hmfp = bool(cache_hmfp)
        self.expected_num_layers = expected_num_layers

    def worker_kwargs(self) -> dict[str, Any]:
        return {
            **super().worker_kwargs(),
            "context_length": self.context_length,
            "input_sequence_lengths": list(self.input_sequence_lengths),
            "int8": self.int8,
            "quant_groups": self.quant_groups,
            "cache_hmfp": self.cache_hmfp,
            "expected_num_layers": self.expected_num_layers,
        }

    def graph_name(self, sequence_length: int) -> str:
        return format_graph_name(
            self.model_name,
            self.component_name,
            f"ctx{self.context_length}_s{sequence_length}",
        )

    def build_graph_for_length(self, sequence_length: int) -> CraftGraphSpec | None:
        """Optional single-bucket hook; implement this to skip sibling buckets in parallel workers."""
        del sequence_length
        return None

    def build_graphs(self) -> list[CraftGraphSpec]:
        specs: list[CraftGraphSpec] = []
        for length in self.input_sequence_lengths:
            spec = self.build_graph_for_length(length)
            if spec is None:
                raise NotImplementedError("implement build_graph_for_length() or build_graphs()")
            specs.append(spec)
        return specs

    def build_graph(self, graph_name: str) -> CraftGraphSpec | None:
        for length in self.input_sequence_lengths:
            if self.graph_name(length) == graph_name:
                spec = self.build_graph_for_length(length)
                if spec is not None:
                    return spec
                break
        return super().build_graph(graph_name)

    def lookup_assets(self) -> dict[str, LookupAsset]:
        """Return runtime row-lookup safetensors assets (e.g. token_embedding.safetensors)."""
        return {}

    def materialize_assets(
        self,
        weight_group: str,
        resolver: CraftWeightResolver,
        bundle_root: Path,
    ) -> dict[str, dict[str, str]]:
        del weight_group
        lookups = self.lookup_assets()
        if not lookups:
            return {}
        written = materialize_lookup_assets(resolver, lookups, bundle_root)
        return {self.component_name: written}


def run_pipeline_debug_cli(
    pipeline_factory,
    *,
    argv: list[str] | None = None,
    sequence_lengths: tuple[int, ...] = (256, 1),
    context_length: int | None = 65536,
    supports_cache_hmfp: bool = True,
):
    """Standardized debug CLI (mlir / compile) for CraftExportPipeline subclasses."""
    import argparse

    from tiiny_export.core.quantization import parse_quant_groups

    parser = argparse.ArgumentParser(
        description="Inspect or compile native Craft graphs; use tiiny-export for runtime packages"
    )
    parser.add_argument("action", choices=("mlir", "compile"))
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-name")
    parser.add_argument("--cache-dir")
    parser.add_argument("--input-sequence-lengths", type=int, nargs="+", default=sequence_lengths)
    if context_length is not None:
        parser.add_argument("--context-length", type=int, default=context_length)
    parser.add_argument("--int8", action="store_true")
    parser.add_argument("--quant-groups", type=parse_quant_groups)
    if supports_cache_hmfp:
        parser.add_argument("--cache-hmfp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--emit-ir", choices=("auto", "always", "never"), default="auto")
    parser.add_argument("--max-concurrent", type=int, default=1)
    args = vars(parser.parse_args(argv))
    action = args.pop("action")
    limit = args.pop("max_concurrent")
    emit_ir = args.pop("emit_ir")
    output_dir = Path(args.pop("output_dir"))
    cache_dir = args.pop("cache_dir") or str(output_dir / "cache")
    if limit < 0:
        parser.error("--max-concurrent must be nonnegative")
    args["model_name"] = args["model_name"] or Path(args["model_dir"]).resolve().name
    args["input_sequence_lengths"] = tuple(args["input_sequence_lengths"])
    if len(set(args["input_sequence_lengths"])) != len(args["input_sequence_lengths"]):
        parser.error("duplicate sequence-length buckets")

    pipeline = pipeline_factory(**args)
    with run_context(output_dir, {"action": action, "cache_dir": cache_dir, **args}, max_concurrent=limit):
        if action == "mlir":
            return pipeline.export_mlir(output_dir)
        _, compiled, _ = pipeline.compile(
            cache_dir=cache_dir,
            debug_dir=output_dir / "ir",
            max_concurrent=limit,
            emit_ir=emit_ir,
        )
        summary = {"graphs": [{"name": graph.name, "report": graph.report} for graph in compiled]}
        write_json(output_dir / "compile.json", summary)
        return compiled
