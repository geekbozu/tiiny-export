"""Run a NemoChonk text+vision+MTP Craft package on Tiiny Pocket."""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import time
from collections import OrderedDict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file

from tiiny_example.common.logging import get_logger
from tiiny_example.common.runtime.resources import SessionOwner
from tiiny_example.common.sampling import (
    SamplingParams,
    filtered_probs,
    make_rng,
    penalize_logits,
    sample_probs,
)
from tiiny_example.common.tokenizers.tokenizer_utils import build_tokenizer_from_dir
from tiiny_example.llm.nemochonk.checkpoint import dequantize_mxfp4
from tiiny_example.llm.nemochonk.layout import BLOCKS


logger = get_logger(__name__)


class NemoChonkModel(SessionOwner):
    """Inference wrapper around the per-block native Craft graphs."""

    def __init__(self, model_dir: str | Path, weight_manager: Any | None = None) -> None:
        os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
        os.environ.setdefault("GOMP_SPINCOUNT", "0")
        load_start = time.perf_counter()
        with self.loading_sessions(weight_manager):
            self._load_package(Path(model_dir).expanduser().resolve(), load_start)

    def close(self) -> None:
        self._wait_context_snapshots()
        executor = self._snapshot_executor
        self._snapshot_executor = None
        if executor is not None:
            executor.shutdown(wait=True)
        super().close()

    def _load_package(self, root: Path, load_start: float) -> None:
        self.model_dir = root
        self.config = config = json.loads((root / "config.json").read_text(encoding="utf-8"))
        self.context_length = int(config["context_length"])
        self.max_context_length = int(config.get("max_context_length", self.context_length))
        self.prefill_length = int(config.get("prefill_sequence_length", 0))
        self.verify_length = int(config.get("verify_sequence_length", 0))
        self.dsa_top_k = int(config.get("dsa_top_k", 2048))
        self.dsa_dense_limit = int(config.get("dsa_dense_limit", self.dsa_top_k))
        self.dsa_scan_buckets = tuple(int(x) for x in config.get("dsa_scan_buckets", (4096, 16384, 65536)))
        self._disable_prefix_cache = os.environ.get("NEMOCHONK_CONTEXT_CACHE", "1") == "0"
        self.mtp_prime_length = int(config.get("mtp_prime_sequence_length", 0))
        self.resident = int(config.get("expert_resident", 64))
        self.resident_by_prefix: dict[str, int] = {}
        for item in (config.get("int8_experts") or {}).get("prefixes", ()):
            self.resident_by_prefix[str(item["prefix"])] = int(item["first"])
        self.routed_scale = 3.16
        self.clamp_scale = 16.0
        self.patches = int(config["vision"]["patches"])
        self.vision_layers = int(config["vision"]["layers"])
        self.image_token_id = int(config["vision"]["image_token_id"])
        self.image_break_token_id = int(config["vision"]["image_break_token_id"])
        self.image_end_token_id = int(config["vision"]["image_end_token_id"])
        self.eos_ids = {2}

        self.embedding_weight = load_file(str(root / config["embedding_path"]))["weight"].to(torch.float16).contiguous()
        self._embedding_resident = False
        self._overflow_resident = False
        self.llm_graphs = config["llm_graphs"]
        self.verify_prefix_chunks = tuple(str(key) for key in config.get("verify_prefix_chunks", ()))
        self.verify_base_length = int(self.verify_length)
        self.verify_lengths = tuple(
            int(x)
            for x in config.get(
                "verify_lengths",
                (self.verify_base_length,) if self.verify_base_length else (),
            )
        )
        self.max_verify_length = max(self.verify_lengths) if self.verify_lengths else self.verify_length
        self.verify_graphs = {
            int(depth): {str(logical): str(actual) for logical, actual in mapping.items()}
            for depth, mapping in (config.get("verify_graphs") or {}).items()
        }
        self._verify_depth = self.verify_base_length
        dflash = config.get("dflash") or {}
        self.dflash_config = dflash if isinstance(dflash, dict) else {}
        self.dflash_available = bool(
            self.dflash_config
            and "dblock8" in self.llm_graphs
            and "dctx512" in self.llm_graphs
            and "dctx64" in self.llm_graphs
        )
        self.prefill_available = bool(
            self.prefill_length
            and self.prefill_length % 32 == 0
            and "ppre" in self.llm_graphs
            and all(
                key in self.llm_graphs
                for key in (
                    "pt33_pre",
                    "pt33_post_34_pre",
                    "pt34_post_35_36_pre",
                    "pt36_post_37_pre",
                    "pt37_post_38_39_head",
                )
            )
        )
        self._verify_keys = (
            *(self.verify_prefix_chunks or ("vpre",)),
            "vt33_pre",
            "vt33_post_34_pre",
            "vt34_post_35_36_pre",
            "vt36_post_37_pre",
            "vt37_post_38_39_head",
        )
        self.verify_available = bool(
            self.verify_length > 0 and all(key in self.llm_graphs for key in self._verify_keys)
        )
        self.mtp_prime_available = bool(
            self.mtp_prime_length > 0 and "mtp_prime" in self.llm_graphs
        )
        self.vision_graphs = config["vision_graphs"]
        self.fused_chunks = {k: tuple(int(i) for i in v) for k, v in config.get("llm_chunks", {}).items()}
        self.fused = bool(self.fused_chunks)
        self.overflow_moe_blocks = {int(i) for i in config.get("overflow_moe_blocks", ())}
        self._session_cache: dict[str, Any] = {}
        self._run_cache: dict[str, Any] = {}
        self._shared_current: Any | None = None
        self._shared_past_len: Any | None = None
        self._prefill_sessions: dict[str, Any] = {}
        self._prefill_run_cache: dict[str, Any] = {}
        self._prefill_aliases: set[tuple[str, str]] = set()
        self._prefill_saved: dict[tuple[str, str], np.ndarray] = {}
        self._prefill_probe: np.ndarray | None = None
        self._prefix_cache: OrderedDict[bytes, dict[str, Any]] = OrderedDict()
        self._prefix_cache_bytes = 0
        self._prefix_cache_limit = max(
            64 * 1024 * 1024,
            int(float(os.environ.get("NEMOCHONK_CONTEXT_CACHE_GB", "8.0")) * (1 << 30)),
        )
        self._snapshot_executor: ThreadPoolExecutor | None = None
        self._pending_snapshots: list[tuple[Any, bytes]] = []
        self._image_cache: OrderedDict[bytes, torch.Tensor] = OrderedDict()
        self._image_cache_bytes = 0
        self._image_cache_limit = int(
            float(os.environ.get("NEMOCHONK_IMAGE_CACHE_MB", "256")) * (1 << 20)
        )
        self._prefill_dsa_active = self.context_length
        self._prefill_dirty = False
        self._zero_buffers: dict[tuple, np.ndarray] = {}
        self._cpu_executor: ThreadPoolExecutor | None = None
        self._mtp_sessions: dict[str, Any] = {}
        self._mtp_prime_bound = False
        self._verify_sessions: dict[str, Any] = {}
        self._verify_control_owner: Any | None = None
        self._verify_swaps: dict[str, list[tuple[str, tuple[str, ...]]]] = {}
        self._verify_current_swaps: dict[tuple[str, str], str] = {}
        self._dflash_sessions: dict[str, Any] = {}
        self._dflash_ctx_len = 0
        self._dflash_mask_embedding: np.ndarray | None = None
        self._dflash_predecessor: np.ndarray | None = None
        self._dflash_successor: np.ndarray | None = None
        self._prefill_taps: torch.Tensor | None = None
        self._spec_plain_bound = False

        tokenizer_dir = root / config["tokenizer_dir"]
        try:
            self.tokenizer = build_tokenizer_from_dir(tokenizer_dir)
        except Exception as exc:  # noqa: BLE001 - package can still run by token IDs
            logger.warning("Tokenizer unavailable (%s); pass input_ids directly", exc)
            self.tokenizer = None

        overflow_path = root / config.get("overflow", {}).get("asset_path", "overflow_experts.safetensors")
        self._overflow_path = overflow_path
        self._overflow_handle = (
            safe_open(str(overflow_path), framework="pt", device="cpu") if overflow_path.is_file() else None
        )
        self._overflow_cache: OrderedDict[tuple[str, int], tuple[torch.Tensor, torch.Tensor]] = OrderedDict()
        self._overflow_cache_limit = 2048
        self._int8 = self._load_int8_asset(root, config)
        self._overflow_out = torch.empty((1, 1, 768), dtype=torch.float16)
        if self._int8 is not None:
            self._int8["out_fp16"] = self._overflow_out.numpy()
        torch.set_num_threads(min(4, max(1, torch.get_num_threads())))
        self._vision_cache: dict[str, Any] = {}
        self._vision_weights_installed = False
        self._vision_weight_package: Any | None = None
        self._llm_weight_package: Any | None = None
        self._llm_weights_installed = False
        self._caches: dict[str, Any] = {}
        self._chunk_info: dict[str, dict[str, Any]] = {}
        self._chunk_order = list(self.fused_chunks)
        for chunk_key, blocks in self.fused_chunks.items():
            gdp = [i for i in blocks if BLOCKS[i][1] == "gdp"]
            dsa = [i for i in blocks if BLOCKS[i][1] == "dsa"]
            self._chunk_info[chunk_key] = {"blocks": blocks, "gdp": gdp, "dsa": dsa}
        self._graph_kind: dict[str, str] = {}
        if self.fused:
            for chunk_key in self._chunk_order:
                self._graph_kind[chunk_key] = "chunk"
            start = max(i for blocks in self.fused_chunks.values() for i in blocks) + 1
            for block in BLOCKS[start:]:
                block_idx, block_attention, _, ffn_kind, _ = block
                block_key = f"b{block_idx:02d}"
                if block_attention == "gdp":
                    self._graph_kind[block_key] = "gdp"
                    if ffn_kind == "moe":
                        self._graph_kind[f"{block_key}_pre"] = "gdp"
                elif ffn_kind == "moe":
                    self._graph_kind[f"{block_key}_pre"] = "dsa"
        else:
            for block_idx, block_attention, _, ffn_kind, _ in BLOCKS:
                block_key = f"b{block_idx:02d}"
                if block_attention == "gdp":
                    self._graph_kind[block_key] = "gdp"
                    if ffn_kind == "moe":
                        self._graph_kind[f"{block_key}_pre"] = "gdp"
                elif ffn_kind == "moe":
                    self._graph_kind[f"{block_key}_pre"] = "dsa"
        self.suffix_fused = "s01" in self.llm_graphs
        if self.suffix_fused:
            for skey, gdp, dsa in (
                ("s01", [34], []),
                ("s02", [35], [36]),
                ("s03", [37], []),
                ("s04", [38, 39], []),
            ):
                self._chunk_info[skey] = {"blocks": (), "gdp": gdp, "dsa": dsa}
                self._graph_kind[skey] = "chunk"
        self.tail_fused = "t01" in self.llm_graphs
        if self.tail_fused:
            for tkey, gdp, dsa in (
                ("t01", [34], []),
                ("t02", [35], [36]),
                ("t03", [37], []),
                ("t04", [38, 39], []),
            ):
                self._chunk_info[tkey] = {"blocks": (), "gdp": gdp, "dsa": dsa}
                self._graph_kind[tkey] = "chunk"
            for key in self.llm_graphs:
                if key == "t02_sparse" or key.startswith("t02_sparse_"):
                    self._chunk_info[key] = {"blocks": (), "gdp": [35], "dsa": [36]}
                    self._graph_kind[key] = "chunk"
        if "cpre" in self._chunk_info:
            for key in self.llm_graphs:
                if key == "cpre_sparse" or key.startswith("cpre_sparse_"):
                    self._chunk_info[key] = dict(self._chunk_info["cpre"])
                    self._graph_kind[key] = "chunk"
        self._cache_owners: set[tuple[str, str]] = set()
        self._sparse_decode_ready: set[str] = set()
        self._sparse_decode_key: dict[str, str] = {}
        self._prefill_started_keys: set[str] = set()
        self._mtp_caches: dict[str, Any] = {}
        self._reset_caches()
        self._init_cpu_executor()
        logger.info("Loaded NemoChonk package from %s in %.2fs", root, time.perf_counter() - load_start)

    @staticmethod
    def _pin_cpu_executor() -> None:
        try:
            os.sched_setaffinity(0, {11})
        except OSError:
            pass

    def _init_cpu_executor(self) -> None:
        if not self._int8 or self._int8.get("multi_fn") is None:
            return
        try:
            # Warm the native pool on this thread so its affinity is the 8th big core.
            self._cpu_moe_weighted_impl(
                "layers.59",
                torch.zeros((1, 1, 768), dtype=torch.float16),
                torch.zeros((1, 1, 1), dtype=torch.long),
                torch.ones((1, 1, 1), dtype=torch.float32),
                1,
            )
        except Exception:
            pass
        if os.environ.get("NEMOCHONK_PREFILL_OVERLAP", "1") == "0":
            return
        self._cpu_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="nemochonk-cpu-moe",
            initializer=self._pin_cpu_executor,
        )

    def _load_int8_asset(self, root: Path, config: dict[str, Any]) -> dict[str, Any] | None:
        spec = config.get("int8_experts")
        if not spec:
            return None
        path = root / spec["path"]
        if not path.is_file():
            return None
        prefixes = {
            str(item["prefix"]): (int(item["first"]), int(item["count"]), int(item["base_record"]))
            for item in spec["prefixes"]
        }
        record_bytes = int(spec["record_bytes"])
        overflow_format = str(spec.get("format", "int8"))
        tail_records = max(
            (base + count for first, count, base in prefixes.values() if first > 0),
            default=0,
        )
        total_records = max(base + count for _, count, base in prefixes.values())
        mm = np.memmap(str(path), dtype=np.uint8, mode="r")
        array = None
        try:
            if total_records * record_bytes == path.stat().st_size and total_records:
                array = np.fromfile(str(path), dtype=np.uint8, count=total_records * record_bytes)
                tail_records = total_records
            elif tail_records:
                array = np.fromfile(str(path), dtype=np.uint8, count=tail_records * record_bytes)
        except MemoryError:
            array = None
        samples = spec.get("record_samples") or ()
        if samples:
            if array is None:
                raise RuntimeError(f"{path}: cannot verify record samples without a loaded overflow asset")
            for sample in samples:
                offset = int(sample["record"]) * record_bytes
                if offset + record_bytes > array.size:
                    raise RuntimeError(f"{path}: record sample {sample['record']} is out of range")
                digest = hashlib.sha256(array[offset : offset + record_bytes].tobytes()).hexdigest()
                if digest != sample["sha256"]:
                    raise RuntimeError(
                        f"{path}: overflow int8 asset mismatch for {sample['prefix']} record {sample['record']}"
                    )
        override = os.environ.get("NEMOCHONK_OVERFLOW_LIB")
        if overflow_format == "mxfp4":
            if override:
                lib_path = Path(override)
            else:
                lib_path = Path(__file__).with_name("liboverflow_mxfp4.so")
            if not lib_path.is_file():
                return None
            library = ctypes.CDLL(str(lib_path))
            fn = None
            bfn = None
            multi_fn = library.nemochonk_mxfp4_multi_forward
        else:
            if override:
                lib_path = Path(override)
                unified_path = lib_path if lib_path.is_file() else None
            else:
                unified_path = Path(__file__).with_name("liboverflow_unified.so")
                lib_path = unified_path if unified_path.is_file() else Path(__file__).with_name("liboverflow.so")
            if not lib_path.is_file():
                return None
            library = ctypes.CDLL(str(lib_path))
            fn = library.nemochonk_expert_forward
            fn.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ]
            fn.restype = None
            if unified_path.is_file():
                batch_library = library
            else:
                batch_lib_path = Path(__file__).with_name("liboverflow_batch.so")
                batch_library = ctypes.CDLL(str(batch_lib_path)) if batch_lib_path.is_file() else library
            bfn = batch_library.nemochonk_expert_batch_forward
            bfn.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
            ]
            bfn.restype = None
            multi_fn = getattr(library, "nemochonk_experts_multi_forward", None)
        if multi_fn is not None:
            multi_fn.argtypes = [
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            multi_fn.restype = None
        self._cpu_moe_x = np.empty((512, 768), dtype=np.float32)
        self._cpu_moe_out = np.empty((512, 768), dtype=np.float32)
        return {
            "mm": mm,
            "tail": array,
            "base": int(array.ctypes.data) if array is not None else int(mm.ctypes.data),
            "tail_records": tail_records if array is not None else 0,
            "full_base": int(mm.ctypes.data),
            "record_bytes": record_bytes,
            "prefixes": prefixes,
            "fn": fn,
            "batch_fn": bfn,
            "multi_fn": multi_fn,
            "act": np.empty(4096, dtype=np.float32),
            "xi": np.empty(768, dtype=np.int8),
            "ai": np.empty(4096, dtype=np.int8),
            "out": np.empty(768, dtype=np.float32),
        }

    def _install_weight_component(self, component: str):
        import tiiny_runtime

        manifest = Path(self.config["weight_manifests"][component])
        if not manifest.is_absolute():
            manifest = self.model_dir / manifest
        package = tiiny_runtime.WeightPackage(str(manifest))
        package.install(self.weight_manager)
        # Weight install streams tens of GB through host page cache; drop the
        # clean pages so anonymous embedding/overflow tables are not swapped.
        try:
            fd = os.open(str(manifest.parent / "weights.bin"), os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        except OSError:
            pass
        return package

    def _close_llm_sessions(self) -> None:
        self._wait_context_snapshots()
        for session in list(self._session_cache.values()) + list(self._mtp_sessions.values()):
            session.close()
        for session in list(self._prefill_sessions.values()) + list(self._verify_sessions.values()):
            session.close()
        for session in list(self._dflash_sessions.values()):
            session.close()
        self._session_cache = {}
        self._run_cache = {}
        self._shared_current = None
        self._shared_past_len = None
        self._cache_owners = set()
        self._sparse_decode_ready = set()
        self._sparse_decode_key = {}
        self._prefill_started_keys = set()
        self._mtp_sessions = {}
        self._mtp_prime_bound = False
        self._verify_sessions = {}
        self._verify_swaps = {}
        self._dflash_sessions = {}
        self._prefill_sessions = {}
        self._prefill_run_cache = {}
        self._prefill_aliases = set()
        self._prefill_saved = {}
        self._prefill_dirty = False

    def _uninstall_llm_weights(self) -> None:
        if not self._llm_weights_installed:
            return
        self._close_llm_sessions()
        self._prefix_cache = OrderedDict()
        self._prefix_cache_bytes = 0
        if self._llm_weight_package is not None:
            self._llm_weight_package.uninstall(self.weight_manager)
            self._llm_weight_package.close()
        self._llm_weight_package = None
        self._llm_weights_installed = False

    def _ensure_llm_weights(self) -> None:
        if self._llm_weights_installed:
            if self._vision_weights_installed:
                self._uninstall_vision_weights()
            return
        self._uninstall_vision_weights()
        self._llm_weight_package = self._install_weight_component("llm")
        if not self._embedding_resident:
            self.embedding_weight = self.embedding_weight.clone()
            self._embedding_resident = True
        if not self._overflow_resident and self._int8 is not None and self._int8.get("tail") is not None:
            self._int8["tail"][::4096].sum(dtype=np.uint64)
            self._overflow_resident = True
        self._llm_weights_installed = True

    def _uninstall_vision_weights(self) -> None:
        for session in list(self._vision_cache.values()):
            session.close()
        self._vision_cache = {}
        if self._vision_weight_package is not None:
            owned = getattr(self, "_vision_owned_hashes", None)
            if owned is None:
                self._vision_weight_package.uninstall(self.weight_manager)
            elif owned:
                self._vision_weight_package.uninstall(self.weight_manager, owned)
            self._vision_weight_package.close()
        self._vision_weight_package = None
        self._vision_owned_hashes = None
        self._vision_weights_installed = False

    def _ensure_vision_weights(self) -> None:
        if self._vision_weights_installed:
            return
        if self._llm_weights_installed and self._llm_weight_package is not None:
            # LLM weights fit alongside the 1.6 GiB vision package once decode
            # KV/scratch sessions are closed; avoid reloading 44 GiB per image.
            # Only install hashes unique to vision; shared hashes already exist
            # in the weight manager and must remain owned by the LLM package.
            self._close_llm_sessions()
            import tiiny_runtime

            package = tiiny_runtime.WeightPackage(
                str(self.model_dir / self.config["weight_manifests"]["vision_encoder"])
            )
            llm_hashes = set(self._llm_weight_package.hashes)
            owned = [int(h) for h in package.hashes if int(h) not in llm_hashes]
            package.install(self.weight_manager, owned)
            self._vision_owned_hashes = owned
        else:
            self._uninstall_llm_weights()
            package = self._install_weight_component("vision_encoder")
            self._vision_owned_hashes = None
        self._vision_weight_package = package
        self._vision_weights_installed = True

    # ------------------------------------------------------------------
    # session plumbing

    def _open(
        self,
        key: str,
        graph_map: dict[str, dict[str, str]],
        cache: dict[str, Any],
        *,
        dummy_all_caches: bool = False,
        graph_key: str | None = None,
    ):
        session = cache.get(key)
        if session is None:
            info = graph_map[graph_key or key]
            ports_path = self.model_dir / info["ports"]
            dummy_inputs: tuple[str, ...] = ()
            if dummy_all_caches:
                metadata = json.loads((self.model_dir / info["ports"]).read_text(encoding="utf-8"))
                names = {
                    name
                    for name in metadata.get("inputs", ())
                    if name.startswith(("key_cache", "value_cache", "indexer_key_cache"))
                }
                try:
                    from tiiny_example.common.runtime.ports import PortMap

                    port_map = PortMap(metadata)
                    names.update(phys for _, phys, _ in port_map.cache_ports)
                except Exception:
                    pass
                dummy_inputs = tuple(sorted(names))
            session = self.open_session(
                self.model_dir / info["hmm"],
                ports_path=ports_path,
                dummy_inputs=dummy_inputs,
            )
            cache[key] = session
        return session

    @staticmethod
    def _cache_owner_for(name: str, key: str) -> str | None:
        if name in ("key_cache", "value_cache", "indexer_key_cache") and key.startswith("mtp"):
            return "mtp_pre"
        if name.startswith(("key_cache_", "value_cache_", "indexer_key_cache_")):
            index = name.rsplit("_", 1)[-1]
            return "t02" if index == "36" else "cpre"
        return None

    def _bind_shared_caches(self, key: str, session) -> None:
        names = session.logical_input_names if hasattr(session, "logical_input_names") else session.input_names
        for name in names:
            owner = self._cache_owner_for(name, key)
            if owner is None or owner not in self.llm_graphs:
                continue
            if key == owner:
                if (owner, name) not in self._cache_owners:
                    session.zero_input(name)
                    self._cache_owners.add((owner, name))
                session._bound_inputs.add(name)
                continue
            owner_session = self._llm(owner)
            src = owner_session.model.get_dev_input(owner_session.port_map.resolve_input(name))
            session.set_runtime_input(name, src)

    def _llm(self, key: str):
        session = self._session_cache.get(key)
        if session is None:
            session = self._open(
                key,
                self.llm_graphs,
                self._session_cache,
                dummy_all_caches=key not in ("cpre", "t02"),
            )
            kind = self._graph_kind.get(key)
            if kind == "gdp":
                session.configure_state({"conv": "conv", "state": "state"})
                session._bound_inputs.update(session._state_pairs)
                session.zero_input("conv")
                session.zero_input("state")
            elif kind == "dsa":
                pass
            elif kind == "chunk":
                info = self._chunk_info[key]
                state_names = [n for i in info["gdp"] for n in (f"conv_{i}", f"state_{i}")]
                session.configure_state({n: n for n in state_names})
                session._bound_inputs.update(session._state_pairs)
                for name in state_names:
                    session.zero_input(name)
            if session.has_input("current"):
                dev = session.model
                phys = session.port_map.resolve_input("current")
                if self._shared_current is None:
                    dev.set_input(phys, np.array([1], dtype=np.int32))
                    self._shared_current = dev.get_dev_input(phys)
                else:
                    dev.set_dev_input(phys, self._shared_current)
            if session.has_input("past_len"):
                dev = session.model
                phys = session.port_map.resolve_input("past_len")
                if self._shared_past_len is None:
                    dev.set_input(phys, np.zeros((1,), dtype=np.int32))
                    self._shared_past_len = dev.get_dev_input(phys)
                else:
                    dev.set_dev_input(phys, self._shared_past_len)
            self._bind_shared_caches(key, session)
        return session

    def _mtp(self, key: str):
        session = self._mtp_sessions.get(key)
        if session is None:
            session = self._open(
                key, self.llm_graphs, self._mtp_sessions, dummy_all_caches=key != "mtp_pre"
            )
            if key == "mtp_pre":
                for cache_name in ("key_cache", "value_cache"):
                    session.zero_input(cache_name)
                    session._bound_inputs.add(cache_name)
        return session

    def _vision(self, key: str):
        graph_map = {"v": self.vision_graphs}
        return self._open(key, graph_map["v"], self._vision_cache)

    def _run(self, key: str, inputs: dict[str, torch.Tensor], outputs: tuple[str, ...] | None = None):
        entry = self._run_cache.get(key)
        if entry is None:
            session = self._llm(key)
            port_map = session.port_map
            entry = (session, session.model, port_map.input_map, port_map.output_map)
            self._run_cache[key] = entry
        session, model, in_map, out_map = entry
        for name, value in inputs.items():
            if name == "current" or (name == "past_len" and key not in ("cpre", "cpre_sparse")):
                continue
            if isinstance(value, torch.Tensor):
                array = value.detach().numpy()
                if not array.flags.c_contiguous:
                    array = np.ascontiguousarray(array)
            else:
                array = value
            model.set_input(in_map.get(name, name), array)
        start = time.perf_counter()
        session.run()
        session.sync()
        session.kernel_seconds = time.perf_counter() - start
        names = outputs or tuple(out_map)
        return {
            name: torch.from_numpy(model.get_output(out_map[name]).numpy())
            for name in names
        }

    def _sparse_scan_tag(self, context_end: int) -> str:
        for tag, limit in zip(("_4k", "_16k", "_64k"), self.dsa_scan_buckets, strict=True):
            if context_end <= limit:
                return tag
        return ""

    def _sparse_graph_key(self, base: str, context_end: int) -> str:
        key = f"{base}{self._sparse_scan_tag(context_end)}"
        return key if key in self.llm_graphs else base

    def _activate_sparse_decode(self, sparse_key: str, dense_key: str) -> None:
        if sparse_key in self._sparse_decode_ready:
            return
        self._sparse_decode_ready.add(sparse_key)
        sparse = self._llm(sparse_key)
        source_key = self._sparse_decode_key.get(dense_key, dense_key)
        source = self._llm(source_key)
        names = sparse.logical_input_names if hasattr(sparse, "logical_input_names") else sparse.input_names
        for name in names:
            if name.startswith(("conv_", "state_")) or name in ("conv", "state"):
                sparse.set_runtime_input(
                    name, source.model.get_dev_input(source.port_map.resolve_input(name))
                )
        self._sparse_decode_key[dense_key] = sparse_key

    def _tail_run(
        self,
        key: str,
        aliases: dict[str, tuple[str, str]],
        inputs: dict[str, torch.Tensor],
        outputs: tuple[str, ...],
    ) -> dict[str, torch.Tensor]:
        entry = self._run_cache.get(key)
        if entry is None:
            session = self._llm(key)
            port_map = session.port_map
            entry = (session, session.model, port_map.input_map, port_map.output_map)
            self._run_cache[key] = entry
        session, model, in_map, out_map = entry
        for input_name, (source_key, source_output) in aliases.items():
            source = self._llm(source_key)
            model.set_dev_input(
                in_map.get(input_name, input_name),
                source.model.get_dev_output(source.port_map.resolve_output(source_output)),
            )
        for name, value in inputs.items():
            if name == "current" or (name == "past_len" and key not in ("cpre", "cpre_sparse")):
                continue
            if isinstance(value, torch.Tensor):
                array = value.detach().numpy()
                if not array.flags.c_contiguous:
                    array = np.ascontiguousarray(array)
            else:
                array = value
            model.set_input(in_map.get(name, name), array)
        start = time.perf_counter()
        session.run()
        session.sync()
        session.kernel_seconds = time.perf_counter() - start
        return {
            name: torch.from_numpy(model.get_output(out_map[name]).numpy())
            for name in outputs
        }

    def _run_mtp(self, key: str, inputs: dict[str, torch.Tensor], outputs: tuple[str, ...]):
        session = self._mtp(key)
        result = session.run_named(inputs, outputs=outputs)
        return {name: result[name] for name in outputs}

    def _reset_caches(self) -> None:
        self._wait_context_snapshots()
        if self._spec_plain_bound:
            # Plain decode sessions alias verify state buffers after a DFlash
            # fallback; close both sets before freeing either allocation.
            self._close_decode_sessions()
            self._spec_plain_bound = False
        else:
            self._close_verify_sessions()
        self._caches = {f"b{block_idx:02d}": {} for block_idx, _, _, _, _ in BLOCKS}
        for key, session in self._session_cache.items():
            kind = self._graph_kind.get(key)
            if kind == "gdp":
                session.zero_input("conv")
                session.zero_input("state")
            elif kind == "dsa":
                pass
            elif kind == "chunk":
                info = self._chunk_info[key]
                for i in info["gdp"]:
                    session.zero_input(f"conv_{i}")
                    session.zero_input(f"state_{i}")
        for owner in ("cpre", "t02"):
            session = self._session_cache.get(owner)
            if session is None:
                continue
            names = session.logical_input_names if hasattr(session, "logical_input_names") else session.input_names
            for name in names:
                if self._cache_owner_for(name, owner) == owner and name.startswith(
                    ("key_cache_", "value_cache_", "indexer_key_cache_")
                ):
                    session.zero_input(name)
        if "dctx512" in self._dflash_sessions:
            self._dflash_sessions["dctx512"].reset_caches()
        self._dflash_ctx_len = 0
        self._prefill_taps = None
        self._mtp_caches = {}
        self.position = 0
        self.dsa_position = 0
        self.mtp_position = 0
        self._current_tensor = torch.tensor([1], dtype=torch.int32)
        self._past_len_tensor = torch.zeros((1,), dtype=torch.int32)

    # ------------------------------------------------------------------
    # chunked prefill

    _PREFILL_TRANSIENT_INPUTS = {
        "streams",
        "current_len",
        "linear_mask",
        "past_len",
        "latent",
        "shared",
        "probabilities",
        "selected_experts",
    }

    def _zero_buffer(self, session, name: str) -> None:
        shape = tuple(session.input_shape(name))
        dtype = session.input_dtype(name)
        key = (shape, str(dtype))
        array = self._zero_buffers.get(key)
        if array is None:
            array = np.zeros(shape, dtype=torch.empty((), dtype=dtype).numpy().dtype)
            self._zero_buffers[key] = array
        session.model.set_input(name, array)

    _PREFILL_PAIRS = {
        "pt33_pre": {"conv_33": "conv", "state_33": "save_state_33"},
        "pt33_post_34_pre": {"conv_34": "conv", "state_34": "save_state_34"},
        "pt34_post_35_36_pre": {"conv_35": "conv", "state_35": "save_state_35"},
        "pt36_post_37_pre": {"conv_37": "conv", "state_37": "save_state_37"},
        "pt37_post_38_39_head": {
            "conv_38": "conv_38",
            "conv_39": "conv_39",
            "state_38": "save_state_38",
            "state_39": "save_state_39",
        },
    }

    @staticmethod
    def _prefill_base_key(key: str) -> str:
        for tag in ("_4k", "_16k", "_64k"):
            key = key.removesuffix(tag)
        return key.removesuffix("_sparse").removesuffix("_512")

    def _prefill_pairs(self, key: str) -> dict[str, str]:
        base_key = self._prefill_base_key(key)
        if base_key == "ppre":
            pairs = {}
            for i in range(33):
                if BLOCKS[i][1] == "gdp":
                    pairs[f"conv_{i}"] = f"conv_{i}"
                    pairs[f"state_{i}"] = f"save_state_{i}"
            return pairs
        return dict(self._PREFILL_PAIRS.get(base_key, {}))

    def _prefill_persistent_names(self, session, pairs: dict[str, str]) -> list[str]:
        names: list[str] = []
        for name in session.input_names:
            if name in self._PREFILL_TRANSIENT_INPUTS:
                continue
            if name in pairs or name.startswith("state_"):
                names.append(name)
            elif name in ("conv", "state"):
                names.append(name)
        return names

    def _close_decode_sessions(self, *, preserve_shared_caches: bool = False) -> None:
        keep = {"cpre", "t02"} if preserve_shared_caches else set()
        for key, session in list(self._session_cache.items()):
            if key in keep:
                continue
            session.close()
            self._session_cache.pop(key, None)
            self._run_cache.pop(key, None)
        closed = [key for key in self._sparse_decode_ready if key not in keep and key not in self._session_cache]
        for key in closed:
            self._sparse_decode_ready.discard(key)
        self._sparse_decode_key.clear()
        if not preserve_shared_caches:
            # Prefill/verify sessions alias the owner cache device buffers; they
            # must close before the owners so those cache allocations are freed.
            self._close_verify_sessions()
            for session in list(self._prefill_sessions.values()):
                session.close()
            self._prefill_sessions = {}
            self._prefill_run_cache = {}
            self._prefill_aliases = set()
            self._prefill_started_keys.clear()
            self._session_cache = {}
            self._run_cache = {}
            self._shared_current = None
            self._shared_past_len = None
            self._cache_owners = set()
            self._sparse_decode_ready = set()

    def _close_prefill_sessions(self) -> None:
        for session in list(self._prefill_sessions.values()):
            session.close()
        self._prefill_sessions = {}
        self._prefill_run_cache = {}
        self._prefill_aliases = set()
        self._prefill_started_keys.clear()

    def _prefill_open_session(self, key: str):
        is_new = key not in self._prefill_sessions
        session = self._open(
            key, self.llm_graphs, self._prefill_sessions, dummy_all_caches=True
        )
        pairs = self._prefill_pairs(key)
        if is_new and pairs:
            session.configure_state(pairs)
            session._bound_inputs.update(pairs)
        if "probe" in session.input_names and (is_new or "probe" not in session._bound_inputs):
            if self._prefill_probe is None:
                self._prefill_probe = np.tile(np.eye(128, dtype=np.float16), (24, 1, 1)).reshape(
                    1, 24, 2, 64, 128
                ).copy()
            session.model.set_input(session.port_map.resolve_input("probe"), self._prefill_probe)
            session._bound_inputs.add("probe")
        persistent = self._prefill_persistent_names(session, pairs)
        base_key = self._prefill_base_key(key)
        first_run = key not in self._prefill_started_keys
        if pairs and first_run:
            saved_pairs = {
                name: self._prefill_saved[(base_key, name)]
                for name in pairs
                if (base_key, name) in self._prefill_saved
            }
            if saved_pairs:
                # Switching scan bucket opens a fresh session: seed its
                # device recurrent pair buffers from the previous chunk.
                session.reset_state()
                for name, saved in saved_pairs.items():
                    session.model.set_input(
                        session.port_map.resolve_input(name), np.ascontiguousarray(saved)
                    )
            else:
                # Recurrent conv/state pairs rotate in device buffers between
                # chunks; only the first chunk of a request needs zeroed state.
                session.reset_state()
        self._prefill_started_keys.add(key)
        for name in persistent:
            if name in pairs:
                session._bound_inputs.add(name)
                continue
            saved = self._prefill_saved.get((base_key, name))
            if saved is not None:
                session.model.set_input(session.port_map.resolve_input(name), np.ascontiguousarray(saved))
            else:
                self._zero_buffer(session, name)
            session._bound_inputs.add(name)
        self._bind_shared_caches(key, session)
        return session, pairs, persistent

    def _prefill_save_states(self, key: str, session, pairs: dict[str, str], persistent: list[str]) -> None:
        base_key = self._prefill_base_key(key)
        for name in persistent:
            if name in pairs:
                output_name = pairs[name]
            elif name.startswith("state_"):
                output_name = f"save_{name}"
            elif name.startswith("key_cache_"):
                output_name = f"save_{name}"
            elif name.startswith("value_cache_"):
                output_name = f"save_{name}"
            else:
                output_name = f"save_{name}"
            tensor = session.output(output_name)
            self._prefill_saved[(base_key, name)] = np.array(tensor.detach().numpy(), copy=True)

    def _prefill_start(self, key: str, inputs: dict[str, torch.Tensor], aliases=None):
        session, pairs, persistent = self._prefill_open_session(key)
        for name, value in inputs.items():
            if isinstance(value, torch.Tensor):
                array = value.detach().numpy()
                if not array.flags.c_contiguous:
                    array = np.ascontiguousarray(array)
            else:
                array = value
            session.model.set_input(session.port_map.resolve_input(name), array)
        if aliases:
            for input_name, (source_session, source_output) in aliases.items():
                dst_phys = session.port_map.resolve_input(input_name)
                src_phys = source_session.port_map.resolve_output(source_output)
                session.model.set_dev_input(dst_phys, source_session.model.get_dev_output(src_phys))
        return key, session, pairs, persistent

    def _prefill_finish(self, handle, outputs: tuple[str, ...]) -> dict[str, torch.Tensor]:
        key, session, pairs, persistent = handle
        session.run()
        session.sync()
        self._prefill_save_states(key, session, pairs, persistent)
        return {
            name: torch.from_numpy(session.output(name).detach().numpy())
            for name in outputs
        }

    @staticmethod
    def _prefill_close(handle) -> None:
        # Prefill sessions are persistent and reused across chunks/requests;
        # they are closed when LLM weights are unloaded.
        return None

    def _run_prefill(
        self, key: str, inputs: dict[str, torch.Tensor], outputs: tuple[str, ...]
    ) -> dict[str, torch.Tensor]:
        handle = self._prefill_start(key, inputs)
        try:
            return self._prefill_finish(handle, outputs)
        finally:
            self._prefill_close(handle)

    def _prefill_moe_inputs_batch(
        self,
        prefix: str,
        latent: torch.Tensor,
        scores: torch.Tensor,
        indices: torch.Tensor,
        valid_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        s = latent.shape[1]
        resident = self._resident_for(prefix)
        routing = np.zeros((1, s, resident), dtype=np.float16)
        overflow = np.zeros((1, s, 768), dtype=np.float16)
        if valid_len <= 0:
            return torch.from_numpy(routing), torch.from_numpy(overflow)
        latent_np = latent.detach().numpy()
        scores_np = scores.detach().numpy()
        indices_np = indices.detach().numpy()
        selected = indices_np[0, :valid_len].astype(np.int64, copy=False)
        score_values = scores_np[0, :valid_len]
        gathered = np.take_along_axis(score_values, selected, axis=1).astype(np.float32)
        denom = np.maximum(gathered.sum(axis=1, keepdims=True), 1e-12)
        weights = gathered / denom * np.float32(self.routed_scale)
        resident_mask = selected < resident
        overflow_mask = ~resident_mask
        rows_r, cols_r = np.nonzero(resident_mask)
        routing[0, rows_r, selected[rows_r, cols_r]] = weights[rows_r, cols_r]
        if overflow_mask.any():
            ov_rows, ov_slots = np.nonzero(overflow_mask)
            ov_ids = selected[ov_rows, ov_slots]
            ov_weights = weights[ov_rows, ov_slots]
            int8 = self._int8
            if int8 is not None and prefix in int8["prefixes"]:
                overflow_rows = np.zeros((valid_len, 768), dtype=np.float32)
                rows1, cols1, rows2, cols2 = 4096, 768, 768, 4096
                bfn = int8["batch_fn"]
                batch_x = np.empty((512, cols1), dtype=np.float32)
                batch_out = np.empty((512, rows2), dtype=np.float32)
                uniq, inverse = np.unique(ov_ids, return_inverse=True)
                order = np.argsort(inverse, kind="stable")
                boundaries = np.searchsorted(inverse[order], np.arange(len(uniq) + 1))
                for group_index, global_id in enumerate(uniq.tolist()):
                    positions = order[boundaries[group_index] : boundaries[group_index + 1]]
                    for offset in range(0, len(positions), 512):
                        piece = positions[offset : offset + 512]
                        m = len(piece)
                        tokens = ov_rows[piece]
                        group_weights = ov_weights[piece]
                        np.copyto(batch_x[:m], latent_np[0, tokens], casting="unsafe")
                        outbuf = batch_out[:m]
                        rec = self._int8_record(prefix, global_id)
                        bfn(
                            rec,
                            rec + 6291456,
                            rows1,
                            cols1,
                            rec + 3145728,
                            rec + 6291456 + 16384,
                            rows2,
                            cols2,
                            batch_x.ctypes.data,
                            m,
                            outbuf.ctypes.data,
                        )
                        overflow_rows[tokens] += outbuf * group_weights[:, None]
                overflow[0, :valid_len] = overflow_rows.astype(np.float16)
            else:
                for row, global_id, weight in zip(ov_rows, ov_ids, ov_weights, strict=True):
                    expert = self._overflow_expert(prefix, int(global_id), latent_np[0, int(row)])
                    overflow[0, int(row)] += (
                        expert.detach().numpy().reshape(768).astype(np.float32) * float(weight)
                    ).astype(np.float16)
        return torch.from_numpy(routing), torch.from_numpy(overflow)

    def _prefill_chunks(self, total: int) -> list[int]:
        s = self.prefill_length
        if total <= s:
            return [total]
        chunks: list[int] = []
        remaining = total
        while remaining > s:
            size = s
            if remaining - size in (1, 2, 3):
                size = remaining - 4
            chunks.append(size)
            remaining -= size
        chunks.append(remaining)
        return chunks

    def _prefill_prefix_chunk(
        self,
        entry: tuple[int, int, bool, str],
        token_embeds: list[torch.Tensor],
        past: int,
        dsa_past: int,
        capture_dflash: bool,
    ) -> dict[str, Any]:
        bucket_len, chunk_len, dense_chunk, sparse_tag = entry
        large_bucket = bucket_len == 512 and dense_chunk
        streams = torch.zeros((1, bucket_len, 3072), dtype=torch.float16)
        if chunk_len == bucket_len:
            chunk_embeds = torch.stack(token_embeds[past : past + chunk_len], dim=1).reshape(
                1, bucket_len, 3072
            )
            streams.copy_(chunk_embeds)
        else:
            chunk_embeds = torch.cat(
                [e.reshape(1, 1, 3072) for e in token_embeds[past : past + chunk_len]], dim=1
            )
            streams[:, :chunk_len] = chunk_embeds
        streams = streams.repeat(1, 1, 3)
        linear_mask = np.zeros((1, bucket_len), dtype=np.float16)
        linear_mask[0, :chunk_len] = 1.0
        current_len = torch.tensor([chunk_len], dtype=torch.int32)
        past_len = torch.tensor([dsa_past], dtype=torch.int32)
        ppre_key = (
            "ppre_512"
            if large_bucket
            else ("ppre" if dense_chunk else f"ppre_sparse{sparse_tag}")
        )
        ppre_outputs = ("streams", "tap_0", "tap_1", "tap_2", "tap_3") if capture_dflash else ("streams",)
        ppre_result = self._run_prefill(
            ppre_key,
            {
                "streams": streams,
                "current_len": current_len,
                "linear_mask": linear_mask,
                "past_len": past_len,
            },
            ppre_outputs,
        )
        chunk_taps = (
            [ppre_result[f"tap_{i}"][:, :chunk_len].to(torch.float16) for i in range(4)]
            if capture_dflash
            else []
        )
        return {
            "streams": ppre_result["streams"],
            "taps": chunk_taps,
            "chunk_len": chunk_len,
            "bucket_len": bucket_len,
        }

    def _prefill_group_pipeline(
        self,
        plan,
        starts,
        lo: int,
        hi: int,
        token_embeds: list[torch.Tensor],
        *,
        greedy: bool,
        total: int,
        dsa_base: int,
        past_base: int,
        plan_keys=None,
        close_prefill_key=None,
    ) -> tuple[list[torch.Tensor], torch.Tensor | None, torch.Tensor | None]:
        n = hi - lo
        executor = self._cpu_executor
        assert executor is not None
        chunk_lens = [plan[lo + k][1] for k in range(n)]
        masks = []
        cur_lens = []
        past_lens = []
        suffixes = []
        post_keys = []
        for k in range(n):
            idx = lo + k
            bucket_len, _, dense_chunk, sparse_tag = plan[idx]
            clen = chunk_lens[k]
            suffix = "_512" if (bucket_len == 512 and dense_chunk) else ""
            suffixes.append(suffix)
            post_keys.append(
                f"pt34_post_35_36_pre{suffix}"
                if dense_chunk
                else f"pt34_post_35_36_pre_sparse{sparse_tag}"
            )
            mask = np.zeros((1, bucket_len), dtype=np.float16)
            mask[0, :clen] = 1.0
            masks.append(mask)
            cur_lens.append(torch.tensor([clen], dtype=torch.int32))
            past_lens.append(torch.tensor([dsa_base + (starts[idx] - past_base)], dtype=torch.int32))

        ppre_keys = []
        k33 = []
        k34 = []
        k36 = post_keys
        k37 = []
        khead = []
        for k in range(n):
            idx = lo + k
            bucket_len, _, dense_chunk, sparse_tag = plan[idx]
            suffix = suffixes[k]
            if bucket_len == 512 and dense_chunk:
                ppre_keys.append("ppre_512")
            elif dense_chunk:
                ppre_keys.append("ppre")
            else:
                ppre_keys.append(f"ppre_sparse{sparse_tag}")
            k33.append(f"pt33_pre{suffix}")
            k34.append(f"pt33_post_34_pre{suffix}")
            k37.append(f"pt36_post_37_pre{suffix}")
            khead.append(f"pt37_post_38_39_head{suffix}")

        prefix_data: list[dict[str, Any] | None] = [None] * n
        s33 = [None] * n
        sh33 = [None] * n
        s34 = [None] * n
        sh34 = [None] * n
        s36 = [None] * n
        sh36 = [None] * n
        s37 = [None] * n
        sh37 = [None] * n
        c33 = [None] * n
        c34 = [None] * n
        c36 = [None] * n
        c37 = [None] * n
        f33 = [None] * n
        f34 = [None] * n
        f36 = [None] * n
        f37 = [None] * n
        pending: dict[Any, tuple[str, int]] = {}
        hidden_by_k: dict[int, torch.Tensor] = {}
        group_logits = None
        full_logits = None
        pnext = t33 = t34 = t36 = t37 = thead = 0
        boundaries = []
        if plan_keys is not None:
            prev = plan_keys(plan[lo])
            for k in range(1, n):
                cur = plan_keys(plan[lo + k])
                if cur != prev:
                    boundaries.append(k)
                    prev = cur
        closed_boundary = 0

        def maybe_close(old_key: str, next_keys: list[str], frontier: int):
            if close_prefill_key is not None and frontier < n and next_keys[frontier] != old_key:
                close_prefill_key(old_key)

        def submit(stage: str, k: int, prefix_name: str, latent, indices, weights):
            fut = executor.submit(
                self._cpu_moe_weighted_impl,
                prefix_name,
                latent.clone(),
                indices.clone(),
                weights.clone(),
                chunk_lens[k],
            )
            pending[fut] = (stage, k)
            if stage == "c33":
                f33[k] = fut
            elif stage == "c34":
                f34[k] = fut
            elif stage == "c36":
                f36[k] = fut
            else:
                f37[k] = fut

        def drain():
            for fut in [f for f in pending if f.done()]:
                stage, k = pending.pop(fut)
                value = fut.result()
                if stage == "c33":
                    c33[k] = value
                    f33[k] = None
                elif stage == "c34":
                    c34[k] = value
                    f34[k] = None
                elif stage == "c36":
                    c36[k] = value
                    f36[k] = None
                else:
                    c37[k] = value
                    f37[k] = None

        while pnext < n or t33 < n or t34 < n or t36 < n or t37 < n or thead < n:
            drain()
            if plan_keys is not None and close_prefill_key is not None and boundaries:
                for boundary in boundaries:
                    if boundary > closed_boundary and thead >= boundary:
                        needed_keys = set()
                        for j in range(boundary, n):
                            needed_keys.update(plan_keys(plan[lo + j]))
                        for stale_key in set(self._prefill_sessions) - needed_keys:
                            close_prefill_key(stale_key)
                        closed_boundary = boundary
            if t33 < n and prefix_data[t33] is not None:
                k = t33
                idx = lo + k
                h = self._prefill_start(
                    k33[k],
                    {
                        "streams": prefix_data[k]["streams"],
                        "current_len": cur_lens[k],
                        "linear_mask": masks[k],
                    },
                )
                out = self._prefill_finish(h, ("latent", "indices", "weights"))
                s33[k] = h[1].output("streams").clone()
                sh33[k] = h[1].output("shared").clone()
                self._prefill_close(h)
                prefix_data[k] = None
                submit("c33", k, BLOCKS[33][4] or "", out["latent"], out["indices"], out["weights"])
                maybe_close(k33[k], k33, k + 1)
                t33 += 1
            elif t34 < n and c33[t34] is not None:
                k = t34
                h = self._prefill_start(
                    k34[k],
                    {
                        "streams": s33[k],
                        "shared": sh33[k],
                        "latent": c33[k],
                        "current_len": cur_lens[k],
                        "linear_mask": masks[k],
                    },
                )
                out = self._prefill_finish(h, ("latent", "indices", "weights"))
                s34[k] = h[1].output("streams").clone()
                sh34[k] = h[1].output("shared").clone()
                self._prefill_close(h)
                s33[k] = sh33[k] = c33[k] = None
                submit("c34", k, BLOCKS[34][4] or "", out["latent"], out["indices"], out["weights"])
                maybe_close(k34[k], k34, k + 1)
                t34 += 1
            elif t36 < n and c34[t36] is not None:
                k = t36
                h = self._prefill_start(
                    k36[k],
                    {
                        "streams": s34[k],
                        "shared": sh34[k],
                        "latent": c34[k],
                        "current_len": cur_lens[k],
                        "linear_mask": masks[k],
                        "past_len": past_lens[k],
                    },
                )
                out = self._prefill_finish(h, ("latent", "indices", "weights"))
                s36[k] = h[1].output("streams").clone()
                sh36[k] = h[1].output("shared").clone()
                self._prefill_close(h)
                s34[k] = sh34[k] = c34[k] = None
                submit("c36", k, BLOCKS[36][4] or "", out["latent"], out["indices"], out["weights"])
                maybe_close(k36[k], k36, k + 1)
                t36 += 1
            elif t37 < n and c36[t37] is not None:
                k = t37
                h = self._prefill_start(
                    k37[k],
                    {
                        "streams": s36[k],
                        "shared": sh36[k],
                        "latent": c36[k],
                        "current_len": cur_lens[k],
                        "linear_mask": masks[k],
                    },
                )
                out = self._prefill_finish(h, ("latent", "indices", "weights"))
                s37[k] = h[1].output("streams").clone()
                sh37[k] = h[1].output("shared").clone()
                self._prefill_close(h)
                s36[k] = sh36[k] = c36[k] = None
                submit("c37", k, BLOCKS[37][4] or "", out["latent"], out["indices"], out["weights"])
                maybe_close(k37[k], k37, k + 1)
                t37 += 1
            elif thead < n and c37[thead] is not None:
                k = thead
                idx = lo + k
                last_chunk = starts[idx] + chunk_lens[k] == total
                final_requested = ("argmax", "logits", "hidden") if (last_chunk and greedy) else ("logits", "hidden")
                h = self._prefill_start(
                    khead[k],
                    {
                        "streams": s37[k],
                        "shared": sh37[k],
                        "latent": c37[k],
                        "current_len": cur_lens[k],
                        "linear_mask": masks[k],
                    },
                )
                final = self._prefill_finish(h, final_requested)
                self._prefill_close(h)
                s37[k] = sh37[k] = c37[k] = None
                hidden_by_k[k] = final["hidden"][:, : chunk_lens[k]].clone()
                if last_chunk:
                    full_logits = final["logits"]
                    group_logits = final["argmax"] if "argmax" in final else final["logits"]
                maybe_close(khead[k], khead, k + 1)
                thead += 1
            elif pnext < n:
                k = pnext
                idx = lo + k
                boundary = (
                    k > 0
                    and plan_keys is not None
                    and plan_keys(plan[idx]) != plan_keys(plan[idx - 1])
                )
                if boundary and (t33 < k or t34 < k or t36 < k or t37 < k or thead < k):
                    # Let the previous scan-bucket group drain before freeing
                    # its sessions; the next bucket may need much larger
                    # contiguous NPU scratch.
                    if pending:
                        wait(list(pending), return_when=FIRST_COMPLETED)
                    continue
                if boundary:
                    # Free every transient prefill session at a bucket switch;
                    # saved recurrent states are restored on demand and the
                    # coalesced scratch pool can satisfy large scan graphs.
                    self._close_prefill_sessions()
                prefix_data[k] = self._prefill_prefix_chunk(
                    plan[idx], token_embeds, starts[idx], starts[idx], False
                )
                prefix_data[k]["streams"] = prefix_data[k]["streams"].clone()
                maybe_close(ppre_keys[k], ppre_keys, k + 1)
                pnext += 1
            elif pending:
                wait(list(pending), return_when=FIRST_COMPLETED)
            else:
                break
        return [hidden_by_k[k] for k in range(n)], group_logits, full_logits

    def _prefill_prompt(
        self,
        token_embeds: list[torch.Tensor],
        *,
        need_all_hidden: bool = False,
        greedy: bool = False,
        token_ids: list[int] | None = None,
        handoff: bool = True,
        capture_dflash: bool = False,
        cache_salt: bytes = b"",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        s = self.prefill_length
        self._prefill_taps = None
        dflash_parts: list[torch.Tensor] = []
        total = len(token_embeds)
        self._ensure_llm_weights()
        # Allocate persistent KV/indexer caches before any transient prefill
        # scratch sessions so large scratch blocks stay contiguous after them.
        for owner_key in ("cpre", "t02"):
            if owner_key in self.llm_graphs:
                self._llm(owner_key)
        # Keep the shared-cache owner sessions open across requests; _reset_caches
        # zeroes their caches/states before each prefill.
        self._close_decode_sessions(preserve_shared_caches=True)
        self._prefill_saved.clear()
        self._prefill_started_keys.clear()
        past = 0
        dsa_past = 0
        hidden_parts: list[torch.Tensor] = []
        logits: torch.Tensor | None = None
        cache_entry = (
            self._prefix_cache_lookup(token_ids, cache_salt) if token_ids is not None else None
        )
        if cache_entry is not None:
            past = int(cache_entry["length"])
            dsa_past = int(cache_entry["dsa_past"])
            self._prefill_saved = dict(cache_entry["saved"])
            self._restore_prefix_kv(cache_entry)
            hidden_parts.append(torch.from_numpy(cache_entry["hidden"]))
            if past == total:
                self.position = total
                self.dsa_position = dsa_past
                if handoff:
                    self._handoff_prefill()
                cached_logits = torch.from_numpy(cache_entry["logits"])
                hidden = torch.from_numpy(cache_entry["hidden"]) if need_all_hidden else torch.from_numpy(
                    cache_entry["hidden"][:, -1:]
                )
                if greedy:
                    argmax = torch.tensor([[int(cache_entry["argmax"])]], dtype=torch.int32)
                    return argmax, hidden
                return cached_logits, hidden
        plan: list[tuple[int, int, bool]] = []
        cursor = past
        while cursor < total:
            left = total - cursor
            dense_left = min(left, max(0, self.dsa_dense_limit - cursor))
            if dense_left > 0:
                if dense_left >= 192 and "ppre_512" in self.llm_graphs:
                    size = min(512, dense_left)
                    plan.append((512, size, True, ""))
                else:
                    size = min(s, dense_left)
                    plan.append((s, size, True, ""))
            else:
                size = min(s, left)
                plan.append((s, size, False, self._sparse_scan_tag(cursor + size)))
            cursor += size
        starts: list[int] = []
        cursor = past
        for entry in plan:
            starts.append(cursor)
            cursor += entry[1]
        def close_prefill_key(prefill_key: str) -> None:
            stale_session = self._prefill_sessions.pop(prefill_key, None)
            if stale_session is not None:
                stale_session.close()
            self._prefill_run_cache.pop(prefill_key, None)
            self._prefill_started_keys.discard(prefill_key)

        def plan_keys(entry: tuple[int, int, bool, str]) -> set[str]:
            bucket_len, _, dense_chunk, sparse_tag = entry
            large_bucket = bucket_len == 512 and dense_chunk
            suffix = "_512" if large_bucket else ""
            if large_bucket:
                ppre_key = "ppre_512"
            elif dense_chunk:
                ppre_key = "ppre"
            else:
                ppre_key = f"ppre_sparse{sparse_tag}"
            post3536_key = (
                f"pt34_post_35_36_pre{suffix}"
                if dense_chunk
                else f"pt34_post_35_36_pre_sparse{sparse_tag}"
            )
            return {
                ppre_key,
                f"pt33_pre{suffix}",
                f"pt33_post_34_pre{suffix}",
                post3536_key,
                f"pt36_post_37_pre{suffix}",
                f"pt37_post_38_39_head{suffix}",
            }

        prefix_data: dict[int, dict[str, Any]] = {}
        next_prefix = 1
        plan_iter = plan
        if (
            self._cpu_executor is not None
            and not capture_dflash
            and os.environ.get("NEMOCHONK_PREFILL_TAIL_PIPELINE", "1") != "0"
        ):
            past_base = past
            dsa_base = dsa_past
            needed_keys: set[str] = set()
            for entry in plan:
                needed_keys.update(plan_keys(entry))
            for stale_key in set(self._prefill_sessions) - needed_keys:
                close_prefill_key(stale_key)
            hidden_g, logits_g, cache_logits = self._prefill_group_pipeline(
                plan,
                starts,
                0,
                len(plan),
                token_embeds,
                greedy=greedy,
                total=total,
                dsa_base=dsa_base,
                past_base=past_base,
                plan_keys=plan_keys,
                close_prefill_key=close_prefill_key,
            )
            hidden_parts.extend(hidden_g)
            past = total
            dsa_past = dsa_base + (total - past_base)
            logits = logits_g
            if token_ids is not None:
                self._prefix_cache_store(
                    token_ids,
                    past,
                    dsa_past,
                    hidden_parts,
                    cache_logits,
                    salt=cache_salt,
                    kv=None,
                    kv_future=(
                        self._submit_kv_snapshot(past) if not self._disable_prefix_cache else None
                    ),
                )
            plan_iter = []
        for chunk_index, (bucket_len, chunk_len, dense_chunk, sparse_tag) in enumerate(plan_iter):
            large_bucket = bucket_len == 512 and dense_chunk
            suffix = "_512" if large_bucket else ""
            needed_keys: set[str] = set()
            for entry in plan[chunk_index:]:
                needed_keys.update(plan_keys(entry))
            for stale_key in set(self._prefill_sessions) - needed_keys:
                close_prefill_key(stale_key)
            if chunk_index not in prefix_data:
                prefix_data[chunk_index] = self._prefill_prefix_chunk(
                    plan[chunk_index], token_embeds, starts[chunk_index], starts[chunk_index], capture_dflash
                )
            prefix_entry = prefix_data.pop(chunk_index)
            streams = prefix_entry["streams"]
            chunk_taps = prefix_entry["taps"]
            linear_mask = np.zeros((1, bucket_len), dtype=np.float16)
            linear_mask[0, :chunk_len] = 1.0
            current_len = torch.tensor([chunk_len], dtype=torch.int32)
            past_len = torch.tensor([dsa_past], dtype=torch.int32)
            next_prefix = max(next_prefix, chunk_index + 1)

            def cpu_call(prefix_name: str, latent_in: torch.Tensor, indices: torch.Tensor, weights_in: torch.Tensor):
                nonlocal next_prefix
                executor = self._cpu_executor
                if executor is None:
                    return self._cpu_moe_weighted_impl(
                        prefix_name, latent_in, indices, weights_in, chunk_len
                    )
                future = executor.submit(
                    self._cpu_moe_weighted_impl, prefix_name, latent_in, indices, weights_in, chunk_len
                )
                if (
                    next_prefix < len(plan)
                    and next_prefix not in prefix_data
                    and plan_keys(plan[next_prefix]) == plan_keys(plan[chunk_index])
                ):
                    prefix_data[next_prefix] = self._prefill_prefix_chunk(
                        plan[next_prefix],
                        token_embeds,
                        starts[next_prefix],
                        starts[next_prefix],
                        capture_dflash,
                    )
                    next_prefix += 1
                return future.result()

            def handoff_outputs(handle):
                streams_h = handle[1].output("streams")
                shared_h = handle[1].output("shared")
                self._prefill_close(handle)
                return streams_h, shared_h

            h_pre = self._prefill_start(
                f"pt33_pre{suffix}",
                {"streams": streams, "current_len": current_len, "linear_mask": linear_mask},
            )
            pre33 = self._prefill_finish(h_pre, ("latent", "indices", "weights"))
            latent = cpu_call(
                BLOCKS[33][4] or "", pre33["latent"], pre33["indices"], pre33["weights"]
            )
            streams_h, shared_h = handoff_outputs(h_pre)
            h_post34 = self._prefill_start(
                f"pt33_post_34_pre{suffix}",
                {
                    "streams": streams_h,
                    "shared": shared_h,
                    "latent": latent,
                    "current_len": current_len,
                    "linear_mask": linear_mask,
                },
            )
            next34 = self._prefill_finish(h_post34, ("latent", "indices", "weights"))
            h_pre = h_post34
            latent = cpu_call(
                BLOCKS[34][4] or "", next34["latent"], next34["indices"], next34["weights"]
            )
            streams_h, shared_h = handoff_outputs(h_pre)
            post3536_key = (
                f"pt34_post_35_36_pre{suffix}"
                if dense_chunk
                else f"pt34_post_35_36_pre_sparse{sparse_tag}"
            )
            h_post36 = self._prefill_start(
                post3536_key,
                {
                    "streams": streams_h,
                    "shared": shared_h,
                    "latent": latent,
                    "current_len": current_len,
                    "linear_mask": linear_mask,
                    "past_len": past_len,
                },
            )
            next36 = self._prefill_finish(h_post36, ("latent", "indices", "weights"))
            h_pre = h_post36
            latent = cpu_call(
                BLOCKS[36][4] or "", next36["latent"], next36["indices"], next36["weights"]
            )
            streams_h, shared_h = handoff_outputs(h_pre)
            h_post37 = self._prefill_start(
                f"pt36_post_37_pre{suffix}",
                {
                    "streams": streams_h,
                    "shared": shared_h,
                    "latent": latent,
                    "current_len": current_len,
                    "linear_mask": linear_mask,
                },
            )
            next37 = self._prefill_finish(h_post37, ("latent", "indices", "weights"))
            h_pre = h_post37
            latent = cpu_call(
                BLOCKS[37][4] or "", next37["latent"], next37["indices"], next37["weights"]
            )
            streams_h, shared_h = handoff_outputs(h_pre)
            last_chunk = past + chunk_len == total
            final_requested = ("argmax", "logits", "hidden") if (last_chunk and greedy) else ("logits", "hidden")
            h_head = self._prefill_start(
                f"pt37_post_38_39_head{suffix}",
                {
                    "streams": streams_h,
                    "shared": shared_h,
                    "latent": latent,
                    "current_len": current_len,
                    "linear_mask": linear_mask,
                },
            )
            try:
                final = self._prefill_finish(h_head, final_requested)
            finally:
                self._prefill_close(h_head)
            hidden_chunk = final["hidden"][:, :chunk_len]
            hidden_parts.append(hidden_chunk)
            if capture_dflash:
                dflash_parts.append(self._combine_taps(chunk_taps, hidden_chunk))
            if "argmax" in final:
                logits = final["argmax"]
            elif last_chunk:
                logits = final["logits"]
            past += chunk_len
            dsa_past += chunk_len
            if token_ids is not None and past == total:
                self._prefix_cache_store(
                    token_ids,
                    past,
                    dsa_past,
                    hidden_parts,
                    final["logits"],
                    salt=cache_salt,
                    kv=None,
                    kv_future=(
                        self._submit_kv_snapshot(past) if not self._disable_prefix_cache else None
                    ),
                )
        self.position = total
        self.dsa_position = dsa_past
        if dsa_past > self.dsa_dense_limit:
            # Sparse prefill scratch is large enough that keeping it resident
            # starves the sparse decode graphs on the 47 GiB package pool.
            for _, prefill_session in self._prefill_sessions.items():
                prefill_session.close()
            self._prefill_sessions = {}
            self._prefill_run_cache = {}
            self._prefill_aliases = set()
            self._prefill_started_keys.clear()
        if handoff:
            self._handoff_prefill()
        hidden = torch.cat(hidden_parts, dim=1) if need_all_hidden else hidden_parts[-1][:, -1:]
        if capture_dflash:
            self._prefill_taps = torch.cat(dflash_parts, dim=1)
        assert logits is not None
        return logits, hidden

    @staticmethod
    def _prefix_digest(token_ids: list[int], salt: bytes = b"") -> bytes:
        h = hashlib.blake2b(digest_size=16)
        if salt:
            h.update(salt)
        h.update(np.asarray(token_ids, dtype=np.int32).tobytes())
        return h.digest()

    @staticmethod
    def _pin_snapshot_thread() -> None:
        try:
            os.sched_setaffinity(0, {1})
        except OSError:
            pass

    def _submit_kv_snapshot(self, length: int):
        if self._snapshot_executor is None:
            self._snapshot_executor = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="nemo-ctx-snapshot",
                initializer=self._pin_snapshot_thread,
            )
        return self._snapshot_executor.submit(self._snapshot_prefix_kv, length)

    def _attach_snapshot(self, digest: bytes, future, kv: dict[str, np.ndarray]) -> None:
        entry = self._prefix_cache.get(digest)
        if entry is None or entry.get("kv_future") is not future:
            return
        old_size = int(entry.get("bytes", 0))
        entry["kv"] = kv
        entry.pop("kv_future", None)
        new_size = sum(getattr(v, "nbytes", 0) for v in entry["saved"].values())
        new_size += sum(v.nbytes for v in kv.values())
        new_size += entry["hidden"].nbytes + entry["logits"].nbytes
        entry["bytes"] = new_size
        self._prefix_cache_bytes += new_size - old_size
        while self._prefix_cache and self._prefix_cache_bytes > self._prefix_cache_limit:
            _, evicted = self._prefix_cache.popitem(last=False)
            self._prefix_cache_bytes -= int(evicted.get("bytes", 0))

    def _drop_prefix_entry(self, digest: bytes) -> None:
        entry = self._prefix_cache.pop(digest, None)
        if entry is not None:
            self._prefix_cache_bytes = max(0, self._prefix_cache_bytes - int(entry.get("bytes", 0)))

    def _complete_snapshot_entry(self, digest: bytes, entry: dict[str, Any]) -> None:
        future = entry.get("kv_future")
        if future is None:
            return
        self._pending_snapshots = [
            (pending, d) for pending, d in self._pending_snapshots if pending is not future
        ]
        try:
            kv = future.result()
        except Exception as exc:  # noqa: BLE001 - cache is best effort
            logger.warning("context snapshot failed: %s", exc)
            self._drop_prefix_entry(digest)
            return
        self._attach_snapshot(digest, future, kv)

    def _wait_context_snapshots(self) -> None:
        pending = list(self._pending_snapshots)
        self._pending_snapshots = []
        for future, digest in pending:
            try:
                kv = future.result()
            except Exception as exc:  # noqa: BLE001 - cache is best effort
                logger.warning("context snapshot failed: %s", exc)
                self._drop_prefix_entry(digest)
                continue
            self._attach_snapshot(digest, future, kv)

    def _snapshot_prefix_kv(self, length: int) -> dict[str, np.ndarray]:
        snapshots: dict[str, np.ndarray] = {}
        for owner in ("cpre", "t02"):
            if owner not in self.llm_graphs:
                continue
            session = self._llm(owner)
            names = (
                session.logical_input_names
                if hasattr(session, "logical_input_names")
                else session.input_names
            )
            for name in names:
                if not name.startswith(("key_cache_", "value_cache_", "indexer_key_cache_")):
                    continue
                phys = session.port_map.resolve_input(name)
                snapshot = session.model.get_dev_input(phys).slice_numpy(2, 0, length)
                snapshots[name] = np.ascontiguousarray(snapshot)
        return snapshots

    def _restore_prefix_kv(self, entry: dict[str, Any]) -> None:
        snapshots = entry.get("kv")
        if not snapshots:
            return
        for name, snapshot in snapshots.items():
            owner = self._cache_owner_for(name, "") or "cpre"
            session = self._llm(owner)
            phys = session.port_map.resolve_input(name)
            session.model.set_input_slice(phys, 2, 0, np.ascontiguousarray(snapshot))

    def _prefix_cache_lookup(self, token_ids: list[int], salt: bytes = b"") -> dict[str, Any] | None:
        if self._disable_prefix_cache or not self._prefix_cache:
            return None
        lengths = sorted({int(entry["length"]) for entry in self._prefix_cache.values()}, reverse=True)
        for length in lengths:
            if length > len(token_ids):
                continue
            remaining = len(token_ids) - length
            if 0 < remaining < 4:
                continue
            digest = self._prefix_digest(token_ids[:length], salt)
            entry = self._prefix_cache.get(digest)
            if entry is not None and int(entry["length"]) == length and (
                entry.get("kv") or entry.get("kv_future")
            ):
                self._prefix_cache.move_to_end(digest)
                self._complete_snapshot_entry(digest, entry)
                if self._prefix_cache.get(digest) is not entry or not entry.get("kv"):
                    continue
                return entry
        return None

    def _prefix_cache_store(
        self,
        token_ids: list[int],
        length: int,
        dsa_past: int,
        hidden_parts: list[torch.Tensor],
        logits: torch.Tensor,
        *,
        salt: bytes = b"",
        kv: dict[str, np.ndarray] | None = None,
        kv_future: Any | None = None,
    ) -> None:
        if self._disable_prefix_cache:
            return
        digest = self._prefix_digest(token_ids[:length], salt)
        hidden = np.ascontiguousarray(hidden_parts[-1][:, -1:].detach().numpy())
        logits_np = logits.detach().numpy().astype(np.float16, copy=True)
        if logits_np.ndim >= 2 and logits_np.shape[1] > 1:
            logits_np = np.ascontiguousarray(logits_np[:, -1:, ...])
        argmax = int(np.argmax(logits_np.reshape(-1).astype(np.float32)))
        kv = kv or {}
        entry = {
            "length": length,
            "dsa_past": dsa_past,
            "saved": dict(self._prefill_saved),
            "kv": kv,
            "hidden": hidden,
            "logits": logits_np,
            "argmax": argmax,
        }
        if kv_future is not None:
            entry["kv_future"] = kv_future
            self._pending_snapshots.append((kv_future, digest))
        size = sum(getattr(v, "nbytes", 0) for v in entry["saved"].values())
        size += sum(v.nbytes for v in kv.values())
        if kv_future is not None:
            size += length * 10240
        size += hidden.nbytes + logits_np.nbytes
        if digest in self._prefix_cache:
            self._prefix_cache_bytes -= int(self._prefix_cache[digest].get("bytes", 0))
            del self._prefix_cache[digest]
        entry["bytes"] = size
        self._prefix_cache[digest] = entry
        self._prefix_cache_bytes += size
        while self._prefix_cache and self._prefix_cache_bytes > self._prefix_cache_limit:
            _, evicted = self._prefix_cache.popitem(last=False)
            self._prefix_cache_bytes -= int(evicted.get("bytes", 0))

    def _handoff_prefill(self) -> None:
        saved = self._prefill_saved

        def restore(session, mapping: dict[str, tuple[str, str]]) -> None:
            for input_name, (source_key, source_name) in mapping.items():
                array = saved.get((source_key, source_name))
                if array is None:
                    continue
                session.set_input(input_name, torch.from_numpy(np.ascontiguousarray(array)))

        cpre = self._llm("cpre")
        cpre_map: dict[str, tuple[str, str]] = {}
        for i in range(33):
            if BLOCKS[i][1] == "gdp":
                cpre_map[f"conv_{i}"] = ("ppre", f"conv_{i}")
                cpre_map[f"state_{i}"] = ("ppre", f"state_{i}")
        restore(cpre, cpre_map)
        restore(self._llm("b33_pre"), {
            "conv": ("pt33_pre", "conv_33"),
            "state": ("pt33_pre", "state_33"),
        })
        restore(self._llm("t01"), {
            "conv_34": ("pt33_post_34_pre", "conv_34"),
            "state_34": ("pt33_post_34_pre", "state_34"),
        })
        restore(self._llm("t02"), {
            "conv_35": ("pt34_post_35_36_pre", "conv_35"),
            "state_35": ("pt34_post_35_36_pre", "state_35"),
        })
        restore(self._llm("t03"), {
            "conv_37": ("pt36_post_37_pre", "conv_37"),
            "state_37": ("pt36_post_37_pre", "state_37"),
        })
        restore(self._llm("t04"), {
            "conv_38": ("pt37_post_38_39_head", "conv_38"),
            "state_38": ("pt37_post_38_39_head", "state_38"),
            "conv_39": ("pt37_post_38_39_head", "conv_39"),
            "state_39": ("pt37_post_38_39_head", "state_39"),
        })

    def _reset_decode_dsa_caches(self) -> None:
        for key in ("cpre", "t02"):
            session = self._session_cache.get(key)
            if session is None:
                continue
            info = self._chunk_info.get(key, {})
            for index in info.get("dsa", ()):  # type: ignore[union-attr]
                session.zero_input(f"key_cache_{index}")
                session.zero_input(f"value_cache_{index}")

    def _reset_mtp_window(self) -> None:
        session = self._mtp_sessions.get("mtp_pre")
        if session is not None:
            session.zero_input("key_cache")
            session.zero_input("value_cache")
        self.mtp_position = 0

    # ------------------------------------------------------------------
    # CPU overflow experts

    def _overflow_weight(self, prefix: str, expert: int) -> tuple[torch.Tensor, torch.Tensor]:
        key = (prefix, expert)
        pair = self._overflow_cache.get(key)
        if pair is None:
            if self._overflow_handle is None:
                raise FileNotFoundError(f"Missing overflow expert asset: {self._overflow_path}")
            weights: list[torch.Tensor] = []
            for proj in ("w1", "w2"):
                base = f"{prefix}.experts.{expert}.{proj}"
                packed = self._overflow_handle.get_tensor(f"{base}.weight").numpy()
                scales = self._overflow_handle.get_tensor(f"{base}.weight_scale").numpy()
                decoded = dequantize_mxfp4(packed, scales, out_dtype=np.float32)
                weights.append(torch.from_numpy(decoded).to(torch.bfloat16).contiguous())
            pair = (weights[0], weights[1])
            self._overflow_cache[key] = pair
            if len(self._overflow_cache) > self._overflow_cache_limit:
                self._overflow_cache.popitem(last=False)
        return pair

    def _int8_record(self, prefix: str, expert: int) -> int:
        int8 = self._int8
        if int8 is None or prefix not in int8["prefixes"]:
            raise RuntimeError(f"missing int8 expert asset for {prefix}")
        first, count, base_record = int8["prefixes"][prefix]
        if not first <= expert < first + count:
            raise KeyError(f"int8 expert {expert} not in [{first}, {first + count}) for {prefix}")
        record = base_record + expert - first
        if record < int8["tail_records"]:
            return int8["base"] + record * int8["record_bytes"]
        return int8["full_base"] + record * int8["record_bytes"]

    def _int8_expert(self, prefix: str, expert: int, latent: torch.Tensor) -> torch.Tensor:
        int8 = self._int8
        rec = self._int8_record(prefix, expert)
        latent_np = latent.detach().numpy() if isinstance(latent, torch.Tensor) else np.asarray(latent)
        x = np.ascontiguousarray(latent_np.reshape(1, 768), dtype=np.float32)
        if int8.get("fn") is None:
            recs = np.array([rec], dtype=np.uint64)
            row_ids = np.zeros(1, dtype=np.int32)
            offsets = np.array([0, 1], dtype=np.int32)
            mweights = np.ones(1, dtype=np.float32)
            outbuf = np.zeros((1, 768), dtype=np.float32)
            int8["multi_fn"](
                1, recs.ctypes.data, row_ids.ctypes.data, offsets.ctypes.data,
                mweights.ctypes.data, x.ctypes.data, outbuf.ctypes.data,
            )
            np.copyto(int8["out_fp16"].reshape(768), outbuf[0], casting="unsafe")
            return self._overflow_out
        x = x.reshape(768)
        act, xi, ai, out = int8["act"], int8["xi"], int8["ai"], int8["out"]
        int8["fn"](
            rec,
            rec + 6291456,
            4096,
            768,
            rec + 3145728,
            rec + 6291456 + 16384,
            768,
            4096,
            x.ctypes.data,
            act.ctypes.data,
            xi.ctypes.data,
            ai.ctypes.data,
            out.ctypes.data,
        )
        np.copyto(int8["out_fp16"].reshape(768), out, casting="unsafe")
        return self._overflow_out

    def _int8_experts_weighted(
        self,
        prefix: str,
        latent: torch.Tensor | np.ndarray,
        selected: list[int],
        weights: list[float],
    ) -> torch.Tensor:
        int8 = self._int8
        latent_np = latent.detach().numpy() if isinstance(latent, torch.Tensor) else np.asarray(latent)
        x = np.ascontiguousarray(latent_np.reshape(1, 768), dtype=np.float32)
        if int8.get("fn") is None:
            n = len(selected)
            if n:
                recs = np.array(
                    [self._int8_record(prefix, int(global_id)) for global_id in selected], dtype=np.uint64
                )
                row_ids = np.zeros(n, dtype=np.int32)
                offsets = np.arange(n + 1, dtype=np.int32)
                mweights = np.ones(n, dtype=np.float32)
                outbuf = np.zeros((n, 768), dtype=np.float32)
                int8["multi_fn"](
                    n, recs.ctypes.data, row_ids.ctypes.data, offsets.ctypes.data,
                    mweights.ctypes.data, x.ctypes.data, outbuf.ctypes.data,
                )
                acc = (outbuf * np.asarray(weights, dtype=np.float32)[:, None]).sum(axis=0)
            else:
                acc = np.zeros(768, dtype=np.float32)
            np.copyto(int8["out_fp16"].reshape(768), acc, casting="unsafe")
            return self._overflow_out
        x = x.reshape(768)
        act, xi, ai, out = int8["act"], int8["xi"], int8["ai"], int8["out"]
        acc = np.zeros(768, dtype=np.float32)
        for global_id, weight in zip(selected, weights, strict=True):
            rec = self._int8_record(prefix, int(global_id))
            int8["fn"](
                rec,
                rec + 6291456,
                4096,
                768,
                rec + 3145728,
                rec + 6291456 + 16384,
                768,
                4096,
                x.ctypes.data,
                act.ctypes.data,
                xi.ctypes.data,
                ai.ctypes.data,
                out.ctypes.data,
            )
            acc += out * np.float32(weight)
        np.copyto(int8["out_fp16"].reshape(768), acc, casting="unsafe")
        return self._overflow_out

    def _cpu_moe_multi(
        self,
        prefix: str,
        latent_np: np.ndarray,
        selected: np.ndarray,
        row_ids: np.ndarray,
        weight_values: np.ndarray,
        valid_len: int,
        int8: dict,
    ) -> torch.Tensor:
        if int8.get("fn") is None and selected.size <= 32:
            # Small verify batches: one assignment per task runs the n=1 fast
            # path and balances better across cores than n=2/3 expert groups.
            order = np.lexsort((selected, row_ids))
            acc = np.zeros((valid_len, 768), dtype=np.float32)
            if selected.size:
                recs = np.array(
                    [self._int8_record(prefix, int(expert)) for expert in selected[order]],
                    dtype=np.uint64,
                )
                offsets = np.arange(selected.size + 1, dtype=np.int32)
                mweights = np.ones(selected.size, dtype=np.float32)
                outbuf = np.empty((selected.size, 768), dtype=np.float32)
                latent_f32 = np.ascontiguousarray(latent_np[0, :valid_len], dtype=np.float32)
                row_group = row_ids[order].astype(np.int32, copy=False)
                weight_group = weight_values[order].astype(np.float32, copy=False)
                int8["multi_fn"](
                    selected.size,
                    recs.ctypes.data,
                    row_group.ctypes.data,
                    offsets.ctypes.data,
                    mweights.ctypes.data,
                    latent_f32.ctypes.data,
                    outbuf.ctypes.data,
                )
                for slot in range(selected.size):
                    acc[row_group[slot]] += outbuf[slot] * weight_group[slot]
            out = np.zeros((1, latent_np.shape[1], 768), dtype=np.float16)
            np.clip(acc, -65504.0, 65504.0, out=acc)
            np.copyto(out[0, :valid_len], acc, casting="unsafe")
            return torch.from_numpy(out)
        order = np.argsort(selected, kind="stable")
        sorted_ids = selected[order]
        bounds = np.flatnonzero(np.r_[True, sorted_ids[1:] != sorted_ids[:-1], True])
        ntasks = len(bounds) - 1
        acc = np.zeros((valid_len, 768), dtype=np.float32)
        if ntasks:
            recs = np.empty(ntasks, dtype=np.uint64)
            offsets = np.empty(ntasks + 1, dtype=np.int32)
            row_group = np.empty(selected.size, dtype=np.int32)
            weight_group = np.empty(selected.size, dtype=np.float32)
            offsets[0] = 0
            for task in range(ntasks):
                start, stop = int(bounds[task]), int(bounds[task + 1])
                recs[task] = np.uint64(self._int8_record(prefix, int(sorted_ids[start])))
                positions = order[start:stop]
                row_group[start:stop] = row_ids[positions]
                weight_group[start:stop] = weight_values[positions]
                offsets[task + 1] = stop
            outbuf = self.__dict__.get("_cpu_moe_multi_out")
            if outbuf is None or outbuf.shape[0] < selected.size:
                outbuf = np.empty((max(512, selected.size), 768), dtype=np.float32)
                self._cpu_moe_multi_out = outbuf
            latent_f32 = np.ascontiguousarray(latent_np[0, :valid_len], dtype=np.float32)
            int8["multi_fn"](
                ntasks,
                recs.ctypes.data,
                row_group.ctypes.data,
                offsets.ctypes.data,
                weight_group.ctypes.data,
                latent_f32.ctypes.data,
                outbuf.ctypes.data,
            )
            out_view = outbuf[: selected.size]
            for slot in range(selected.size):
                acc[row_group[slot]] += out_view[slot] * weight_group[slot]
        out = np.zeros((1, latent_np.shape[1], 768), dtype=np.float16)
        np.clip(acc, -65504.0, 65504.0, out=acc)
        np.copyto(out[0, :valid_len], acc, casting="unsafe")
        return torch.from_numpy(out)

    def _cpu_moe_weighted(
        self,
        prefix: str,
        latent: torch.Tensor,
        indices: torch.Tensor,
        weights: torch.Tensor,
        valid_len: int,
    ) -> torch.Tensor:
        return self._cpu_moe_weighted_impl(prefix, latent, indices, weights, valid_len)

    def _cpu_moe_weighted_impl(
        self,
        prefix: str,
        latent: torch.Tensor,
        indices: torch.Tensor,
        weights: torch.Tensor,
        valid_len: int,
    ) -> torch.Tensor:
        int8 = self._int8
        if int8 is None:
            raise RuntimeError("missing int8 expert asset")
        latent_np = latent.detach().numpy()
        idx_np = indices.detach().numpy()
        w_np = weights.detach().numpy()
        top_k = idx_np.shape[-1]
        selected = idx_np[0, :valid_len].reshape(-1).astype(np.int64, copy=False)
        row_ids = np.repeat(np.arange(valid_len, dtype=np.int64), top_k)
        weight_values = w_np[0, :valid_len].reshape(-1).astype(np.float32, copy=False)
        if int8.get("multi_fn") is not None and os.environ.get("NEMOCHONK_CPU_FORCE_OLD") != "1":
            return self._cpu_moe_multi(
                prefix,
                latent_np,
                selected,
                row_ids,
                weight_values,
                valid_len,
                int8,
            )
        acc = np.zeros((valid_len, 768), dtype=np.float32)
        if selected.size:
            order = np.argsort(selected, kind="stable")
            sorted_ids = selected[order]
            bounds = np.flatnonzero(np.r_[True, sorted_ids[1:] != sorted_ids[:-1], True])
            xbuf = self._cpu_moe_x
            obuf = self._cpu_moe_out
            for b in range(len(bounds) - 1):
                global_id = int(sorted_ids[bounds[b]])
                positions = order[bounds[b] : bounds[b + 1]]
                rec = self._int8_record(prefix, global_id)
                for start in range(0, positions.size, 512):
                    pos = positions[start : start + 512]
                    m = int(pos.size)
                    rows = row_ids[pos]
                    np.copyto(xbuf[:m], latent_np[0, rows], casting="unsafe")
                    if m == 1:
                        int8["fn"](
                            rec,
                            rec + 6291456,
                            4096,
                            768,
                            rec + 3145728,
                            rec + 6291456 + 16384,
                            768,
                            4096,
                            xbuf.ctypes.data,
                            int8["act"].ctypes.data,
                            int8["xi"].ctypes.data,
                            int8["ai"].ctypes.data,
                            obuf.ctypes.data,
                        )
                    else:
                        int8["batch_fn"](
                            rec,
                            rec + 6291456,
                            4096,
                            768,
                            rec + 3145728,
                            rec + 6291456 + 16384,
                            768,
                            4096,
                            xbuf.ctypes.data,
                            m,
                            obuf.ctypes.data,
                        )
                    acc[rows] += obuf[:m] * weight_values[pos, None]
        out = np.zeros((1, latent_np.shape[1], 768), dtype=np.float16)
        # Match XH2 SSFP4 SATURATE semantics instead of overflowing to inf on cast.
        np.clip(acc, -65504.0, 65504.0, out=acc)
        np.copyto(out[0, :valid_len], acc, casting="unsafe")
        return torch.from_numpy(out)

    def _overflow_expert(self, prefix: str, expert: int, latent: torch.Tensor | np.ndarray) -> torch.Tensor:
        if self._int8 is not None and prefix in self._int8["prefixes"]:
            return self._int8_expert(prefix, expert, latent)
        if not isinstance(latent, torch.Tensor):
            latent = torch.from_numpy(np.asarray(latent))
        w1, w2 = self._overflow_weight(prefix, expert)
        x = latent.reshape(768).to(torch.bfloat16)
        projected = torch.mv(w1, x)
        clamped = 16.0 * torch.tanh(projected / 16.0)
        activated = torch.relu(clamped).square()
        out = torch.mv(w2, activated)
        return out.to(torch.float16).reshape(1, 1, 768)

    @staticmethod
    def _unpack_tail(packed: torch.Tensor | np.ndarray) -> dict[str, np.ndarray]:
        arr = (
            packed.detach().numpy().reshape(-1)
            if isinstance(packed, torch.Tensor)
            else np.asarray(packed).reshape(-1)
        )
        return {
            "streams": arr[0:9216].reshape(1, 1, 9216),
            "latent": arr[9216:9984].reshape(1, 1, 768),
            "shared": arr[9984:13056].reshape(1, 1, 3072),
            "router_scores": arr[13056:13568].reshape(1, 1, 512),
            "router_indices": arr[13568:13578].astype(np.int32).reshape(1, 1, 10),
        }

    @staticmethod
    def _packed_tail(streams, latent, shared, probabilities, selected_experts, overflow) -> np.ndarray:
        def flat(value, dtype=np.float16):
            arr = value.detach().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)
            return arr.reshape(-1).astype(dtype, copy=False)

        packed = np.zeros((14282,), dtype=np.float16)
        packed[0:9216] = flat(streams)
        packed[9216:9984] = flat(latent)
        packed[9984:13056] = flat(shared)
        flat_probabilities = flat(probabilities)
        packed[13056 : 13056 + flat_probabilities.size] = flat_probabilities
        packed[13504:13514] = flat(selected_experts, np.int32).astype(np.float16)
        packed[13514:14282] = flat(overflow)
        return packed

    def _resident_for(self, prefix: str) -> int:
        return self.resident_by_prefix.get(prefix, self.resident)

    def _moe_inputs(
        self,
        prefix: str,
        latent: torch.Tensor | np.ndarray,
        scores: torch.Tensor | np.ndarray,
        indices: torch.Tensor | np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        resident = self._resident_for(prefix)
        selected_np = indices.detach().numpy() if isinstance(indices, torch.Tensor) else np.asarray(indices)
        selected = selected_np.reshape(-1).astype(np.int64, copy=False)
        score_np = scores.detach().numpy() if isinstance(scores, torch.Tensor) else np.asarray(scores)
        score_values = score_np.reshape(-1)
        values = score_values[selected].astype(np.float32)
        weights = values / max(float(values.sum()), 1e-12) * self.routed_scale
        routing = np.zeros((1, 1, resident), dtype=np.float16)
        mapped = [0] * 10
        used: set[int] = set()
        overflow: list[tuple[int, float]] = []
        for slot in range(10):
            global_id = int(selected[slot])
            weight = float(weights[slot])
            if global_id < resident:
                routing[0, 0, global_id] = weight
                mapped[slot] = global_id
                used.add(global_id)
            else:
                overflow.append((global_id, weight))
        free_iter = (idx for idx in range(resident - 1, -1, -1) if idx not in used)
        for slot in range(10):
            if int(selected[slot]) >= resident:
                mapped[slot] = next(free_iter)
        mapped_tensor = torch.from_numpy(np.asarray(mapped, dtype=np.int32).reshape(1, 1, 10))
        overflow_total = torch.zeros((1, 1, 768), dtype=torch.float16)
        # shortcut: CPU int8 overflow runs synchronously after the resident NPU graph; overlap when API is async.
        for global_id, weight in overflow:
            overflow_total = overflow_total + self._overflow_expert(prefix, global_id, latent) * weight
        return torch.from_numpy(routing), mapped_tensor, overflow_total

    def _moe_latent(
        self,
        *,
        prefix: str,
        moe_key: str,
        latent: torch.Tensor,
        scores: torch.Tensor,
        indices: torch.Tensor,
    ) -> torch.Tensor:
        routing, mapped_tensor, overflow_total = self._moe_inputs(prefix, latent, scores, indices)
        session = self._llm(moe_key)
        for name, value in {
            "latent": latent,
            "probabilities": routing,
            "selected_experts": mapped_tensor,
        }.items():
            session.set_input(name, value)
        session.run()
        session.sync()
        session._pending_inputs.clear()
        resident = session.output("latent").to(torch.float16) * 0.5
        return resident + overflow_total

    def _run_moe(
        self,
        *,
        prefix: str,
        graph_key: str,
        moe_key: str,
        post_key: str,
        streams: torch.Tensor,
        latent: torch.Tensor,
        shared: torch.Tensor,
        scores: torch.Tensor,
        indices: torch.Tensor,
    ) -> torch.Tensor:
        del graph_key
        total = self._moe_latent(
            prefix=prefix, moe_key=moe_key, latent=latent, scores=scores, indices=indices
        )
        return self._run(post_key, {"streams": streams, "latent": total, "shared": shared}, ("streams",))["streams"]

    def _run_stateful(
        self,
        key: str,
        inputs: dict[str, torch.Tensor],
        outputs: tuple[str, ...],
    ) -> dict[str, torch.Tensor]:
        result = self._run(key, inputs, outputs)
        info = self._chunk_info.get(key)
        if info and info["dsa"] and self.dsa_position < self.context_length - 1:
            session = self._llm(key)
            for i in info["dsa"]:
                if f"key_{i}" in result:
                    session.set_input_slice(f"key_cache_{i}", 1, self.dsa_position, result[f"key_{i}"])
                    session.set_input_slice(f"value_cache_{i}", 1, self.dsa_position, result[f"value_{i}"])
        return result

    # ------------------------------------------------------------------
    # text

    def _embed(self, token_ids: torch.Tensor) -> torch.Tensor:
        embeds = F.embedding(token_ids.to(torch.long).reshape(1, -1), self.embedding_weight)
        return embeds.repeat(1, 1, 3)

    def _mask(self, position: int) -> torch.Tensor:
        mask = torch.full((1, 1, self.context_length), -65504.0, dtype=torch.float16)
        if position > 0:
            mask[:, :, : min(position, self.context_length)] = 0.0
        return mask

    def _dsa_mask(self, position: int) -> torch.Tensor:
        mask = torch.full((1, 1, self.context_length), -65504.0, dtype=torch.float16)
        if position > 0:
            mask[:, :, :position] = 0.0
        mask[:, :, -1] = 0.0
        return mask

    def _step(
        self, token_id: int, *, greedy: bool = False, need_hidden: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        token = torch.tensor([[int(token_id)]], dtype=torch.long)
        return self._step_embeds(
            self.embedding_weight[token].reshape(1, 1, 3072), greedy=greedy, need_hidden=need_hidden
        )

    def _step_embeds(
        self, embeds: torch.Tensor, *, greedy: bool = False, need_hidden: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run one target step from an explicit [1,1,3072] token embedding."""
        return self._step_streams(
            embeds.to(torch.float16).repeat(1, 1, 3), greedy=greedy, need_hidden=need_hidden
        )

    def _run_chunk(
        self, key: str, streams: torch.Tensor, current: torch.Tensor, past_len: torch.Tensor
    ) -> torch.Tensor:
        info = self._chunk_info[key]
        inputs = {"streams": streams, "current": current}
        if info["dsa"]:
            inputs["past_len"] = past_len
        run_key = key
        if key == "cpre" and self.dsa_position + 1 > self.dsa_dense_limit:
            sparse_key = self._sparse_graph_key("cpre_sparse", self.dsa_position + 1)
            if sparse_key in self.llm_graphs:
                self._activate_sparse_decode(sparse_key, "cpre")
                # Tagged sparse decode keys skip past_len in _run, so publish the
                # shared past_len buffer through the untagged cpre owner (whose
                # physical input port aliases it).
                owner = self._llm("cpre")
                owner.model.set_input(
                    owner.port_map.resolve_input("past_len"),
                    np.ascontiguousarray(past_len.detach().numpy()),
                )
                run_key = sparse_key
        return self._run_stateful(run_key, inputs, ("streams",))["streams"]

    def _step_streams(
        self, streams: torch.Tensor, *, greedy: bool = False, need_hidden: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.position >= self.max_context_length:
            raise ValueError(f"context length {self.max_context_length} exceeded")
        self._ensure_llm_weights()
        current = self._current_tensor
        if self.fused:
            past_len = self._past_len_tensor
            past_len[0] = self.dsa_position
            for key in self._chunk_order:
                streams = self._run_chunk(key, streams, current, past_len)
            if self.tail_fused:
                pre33 = self._run(
                    "b33_pre",
                    {"streams": streams, "current": current},
                    ("latent", "indices", "weights"),
                )
                latent = self._cpu_moe_weighted(
                    BLOCKS[33][4] or "", pre33["latent"], pre33["indices"], pre33["weights"], 1
                )
                t01 = self._tail_run(
                    "t01",
                    {"streams": ("b33_pre", "streams"), "shared": ("b33_pre", "shared")},
                    {"latent": latent, "current": current},
                    ("latent", "indices", "weights"),
                )
                latent = self._cpu_moe_weighted(
                    BLOCKS[34][4] or "", t01["latent"], t01["indices"], t01["weights"], 1
                )
                t02_key = "t02"
                if self.dsa_position + 1 > self.dsa_dense_limit:
                    sparse_t02 = self._sparse_graph_key("t02_sparse", self.dsa_position + 1)
                    if sparse_t02 in self.llm_graphs:
                        t02_key = sparse_t02
                        self._activate_sparse_decode(t02_key, "t02")
                t02 = self._tail_run(
                    t02_key,
                    {"streams": ("t01", "streams"), "shared": ("t01", "shared")},
                    {"latent": latent, "current": current},
                    ("latent", "indices", "weights"),
                )
                latent = self._cpu_moe_weighted(
                    BLOCKS[36][4] or "", t02["latent"], t02["indices"], t02["weights"], 1
                )
                t03 = self._tail_run(
                    "t03",
                    {"streams": (t02_key, "streams"), "shared": (t02_key, "shared")},
                    {"latent": latent, "current": current},
                    ("latent", "indices", "weights"),
                )
                latent = self._cpu_moe_weighted(
                    BLOCKS[37][4] or "", t03["latent"], t03["indices"], t03["weights"], 1
                )
                outputs = ("argmax",) if greedy else ("logits",)
                if need_hidden:
                    outputs = outputs + ("hidden",)
                final = self._tail_run(
                    "t04",
                    {"streams": ("t03", "streams"), "shared": ("t03", "shared")},
                    {"latent": latent, "current": current},
                    outputs,
                )
                self.position += 1
                self.dsa_position += 1
                first = final["argmax"] if greedy else final["logits"]
                return first, final.get("hidden")
            if self.suffix_fused:
                mask = self._dsa_mask(self.position)
                block33 = BLOCKS[33]
                pre33 = self._run(
                    "b33_pre",
                    {"streams": streams, "current": current},
                    ("streams", "latent", "shared", "router_scores", "router_indices"),
                )
                total = self._moe_latent(
                    prefix=block33[4] or "",
                    moe_key="b33_moe",
                    latent=pre33["latent"],
                    scores=pre33["router_scores"],
                    indices=pre33["router_indices"],
                )
                s01 = self._run_stateful(
                    "s01",
                    {
                        "streams": pre33["streams"],
                        "latent": total,
                        "shared": pre33["shared"],
                        "current": current,
                    },
                    ("streams", "latent", "shared", "router_scores", "router_indices"),
                )
                total = self._moe_latent(
                    prefix=BLOCKS[34][4] or "",
                    moe_key="b34_moe",
                    latent=s01["latent"],
                    scores=s01["router_scores"],
                    indices=s01["router_indices"],
                )
                s02 = self._run_stateful(
                    "s02",
                    {
                        "streams": s01["streams"],
                        "latent": total,
                        "shared": s01["shared"],
                        "current": current,
                        "score_mask": mask,
                    },
                    (
                        "streams",
                        "latent",
                        "shared",
                        "router_scores",
                        "router_indices",
                        "key_36",
                        "value_36",
                    ),
                )
                total = self._moe_latent(
                    prefix=BLOCKS[36][4] or "",
                    moe_key="b36_moe",
                    latent=s02["latent"],
                    scores=s02["router_scores"],
                    indices=s02["router_indices"],
                )
                s03 = self._run_stateful(
                    "s03",
                    {
                        "streams": s02["streams"],
                        "latent": total,
                        "shared": s02["shared"],
                        "current": current,
                    },
                    ("streams", "latent", "shared", "router_scores", "router_indices"),
                )
                total = self._moe_latent(
                    prefix=BLOCKS[37][4] or "",
                    moe_key="b37_moe",
                    latent=s03["latent"],
                    scores=s03["router_scores"],
                    indices=s03["router_indices"],
                )
                final = self._run_stateful(
                    "s04",
                    {
                        "streams": s03["streams"],
                        "latent": total,
                        "shared": s03["shared"],
                        "current": current,
                    },
                    ("logits", "hidden"),
                )
                self.position += 1
                self.dsa_position += 1
                return final["logits"], final["hidden"]
            start = max(i for blocks in self.fused_chunks.values() for i in blocks) + 1
            mask = self._dsa_mask(self.position)
            for block in BLOCKS[start:]:
                block_idx, block_attention, _, ffn_kind, ffn_prefix = block
                block_key = f"b{block_idx:02d}"
                if ffn_kind == "moe":
                    if block_attention == "dsa":
                        pre = self._run(
                            f"{block_key}_pre",
                            {"streams": streams, "score_mask": mask},
                            ("streams", "latent", "shared", "router_scores", "router_indices", "key", "value"),
                        )
                        if self.position < self.context_length - 1:
                            session = self._llm(f"{block_key}_pre")
                            session.set_input_slice("key_cache", 1, self.position, pre["key"])
                            session.set_input_slice("value_cache", 1, self.position, pre["value"])
                    else:
                        pre = self._run(
                            f"{block_key}_pre",
                            {"streams": streams, "current": current},
                            ("streams", "latent", "shared", "router_scores", "router_indices"),
                        )
                    streams = self._run_moe(
                        prefix=ffn_prefix or "",
                        graph_key=block_key,
                        moe_key=f"{block_key}_moe",
                        post_key=f"{block_key}_post",
                        streams=pre["streams"],
                        latent=pre["latent"],
                        shared=pre["shared"],
                        scores=pre["router_scores"],
                        indices=pre["router_indices"],
                    )
                else:
                    out = self._run(block_key, {"streams": streams, "current": current}, ("streams",))
                    streams = out["streams"]
            self.position += 1
            self.dsa_position += 1
            logits = self._run("head", {"streams": streams}, ("logits",))["logits"]
            hidden = self._run("readout", {"streams": streams}, ("hidden",))["hidden"]
            return logits, hidden
        for block_idx, block_attention, _, ffn_kind, ffn_prefix in BLOCKS:
            block_key = f"b{block_idx:02d}"
            if block_attention == "gdp":
                if ffn_kind in ("none", "dense"):
                    out = self._run(block_key, {"streams": streams, "current": current}, ("streams",))
                    streams = out["streams"]
                else:
                    pre = self._run(
                        f"{block_key}_pre",
                        {"streams": streams, "current": current},
                        ("streams", "latent", "shared", "router_scores", "router_indices"),
                    )
                    streams = self._run_moe(
                        prefix=ffn_prefix or "",
                        graph_key=block_key,
                        moe_key=f"{block_key}_moe",
                        post_key=f"{block_key}_post",
                        streams=pre["streams"],
                        latent=pre["latent"],
                        shared=pre["shared"],
                        scores=pre["router_scores"],
                        indices=pre["router_indices"],
                    )
            else:
                pre = self._run(
                    f"{block_key}_pre",
                    {"streams": streams, "score_mask": self._dsa_mask(self.position)},
                    (
                        "streams",
                        "latent",
                        "shared",
                        "router_scores",
                        "router_indices",
                        "key",
                        "value",
                    ),
                )
                if self.position < self.context_length - 1:
                    session = self._llm(f"{block_key}_pre")
                    session.set_input_slice("key_cache", 1, self.position, pre["key"])
                    session.set_input_slice("value_cache", 1, self.position, pre["value"])
                streams = self._run_moe(
                    prefix=ffn_prefix or "",
                    graph_key=block_key,
                    moe_key=f"{block_key}_moe",
                    post_key=f"{block_key}_post",
                    streams=pre["streams"],
                    latent=pre["latent"],
                    shared=pre["shared"],
                    scores=pre["router_scores"],
                    indices=pre["router_indices"],
                )
        self.position += 1
        self.dsa_position += 1
        logits = self._run("head", {"streams": streams}, ("logits",))["logits"]
        hidden = self._run("readout", {"streams": streams}, ("hidden",))["hidden"]
        return logits, hidden

    @torch.inference_mode()
    def generate_text(
        self,
        prompt: str | None = None,
        *,
        input_ids: list[int] | torch.Tensor | None = None,
        max_new_tokens: int = 16384,
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> tuple[str, dict[str, Any]]:
        if prompt is None and input_ids is None:
            raise ValueError("pass prompt or input_ids")
        if input_ids is None:
            if self.tokenizer is None:
                raise RuntimeError("tokenizer unavailable; pass input_ids")
            ids = self.tokenizer.encode(prompt, add_special_tokens=True)
        elif isinstance(input_ids, torch.Tensor):
            ids = input_ids.reshape(-1).tolist()
        else:
            ids = list(input_ids)
        if not ids or len(ids) >= self.max_context_length:
            raise ValueError("prompt length must be in [1, max_context_length)")

        self._ensure_llm_weights()
        self._reset_caches()
        argmax_mode = temperature <= 0 and self.tail_fused
        start = time.perf_counter()
        logits = None
        token_embeds = [self.embedding_weight[int(token)].reshape(1, 1, 3072) for token in ids]
        if self.prefill_available and len(token_embeds) >= 4:
            logits, _ = self._prefill_prompt(
                token_embeds, need_all_hidden=False, greedy=argmax_mode, token_ids=ids
            )
        else:
            for token in ids:
                logits, _ = self._step(int(token), greedy=argmax_mode, need_hidden=False)
        prefill_time = time.perf_counter() - start
        generated: list[int] = []
        generator = torch.Generator().manual_seed(int(seed)) if seed is not None else None
        decode_start = time.perf_counter()
        for step in range(max_new_tokens):
            if argmax_mode:
                token = int(logits.item())
            else:
                row = logits.reshape(-1, logits.shape[-1])[-1]
                if temperature <= 0:
                    token = int(np.argmax(row.numpy().astype(np.float32)))
                else:
                    scores = row.float()
                    probs = torch.softmax(scores / temperature, dim=-1)
                    token = int(torch.multinomial(probs, 1, generator=generator).item())
            if token in self.eos_ids:
                break
            generated.append(token)
            if step + 1 == max_new_tokens:
                break
            logits, _ = self._step(token, greedy=argmax_mode, need_hidden=False)
        decode_seconds = time.perf_counter() - decode_start
        if self.tokenizer is not None:
            raw = self.tokenizer.decode(generated, skip_special_tokens=False)
            if "[/THINK]" in raw:
                raw = raw.split("[/THINK]", 1)[1]
            text = raw.replace("[THINK]", "").strip()
        else:
            text = " ".join(str(token) for token in generated)
        stats = {
            "prompt_tokens": len(ids),
            "generated_tokens": len(generated),
            "prefill_seconds": prefill_time,
            "decode_seconds": decode_seconds,
            "prefill_tps": len(ids) / prefill_time if prefill_time > 0 else 0.0,
            "decode_tps": len(generated) / decode_seconds if decode_seconds > 0 else 0.0,
        }
        return text, stats

    # ------------------------------------------------------------------
    # vision

    def _preprocess_image(self, image: Image.Image) -> torch.Tensor:
        """Resize to the fixed 512-patch (16x32) vision graph grid and pack patches."""
        grid_h, grid_w = 16, 32
        width = grid_w * 14
        height = grid_h * 14
        if image.width > image.height:
            size = (width, height)
        else:
            size = (height, width)
            grid_h, grid_w = grid_w, grid_h
        resized = image.convert("RGB").resize(size, Image.Resampling.BICUBIC)
        pixels = np.asarray(resized, dtype=np.float32) / 255.0
        mean = np.array((0.48145466, 0.4578275, 0.40821073), dtype=np.float32)
        std = np.array((0.26862954, 0.26130258, 0.27577711), dtype=np.float32)
        array = torch.from_numpy((pixels - mean) / std).permute(2, 0, 1)
        patches = array.reshape(3, grid_h, 14, grid_w, 14).permute(1, 3, 0, 2, 4).reshape(grid_h * grid_w, 3 * 14 * 14)
        return F.pad(patches, (0, 640 - patches.shape[-1])).unsqueeze(0).to(torch.float16)

    def _image_cache_key(self, image: Image.Image) -> bytes:
        rgb = image if image.mode == "RGB" else image.convert("RGB")
        h = hashlib.blake2b(digest_size=16)
        h.update(f"{rgb.size[0]}x{rgb.size[1]}:{self.patches}:{self.vision_layers}".encode())
        h.update(rgb.tobytes())
        return h.digest()

    def encode_image(self, image: Image.Image) -> torch.Tensor:
        key = self._image_cache_key(image)
        cached = self._image_cache.get(key)
        if cached is not None:
            self._image_cache.move_to_end(key)
            return cached.clone()
        self._ensure_vision_weights()
        try:
            embeds = self._encode_image(image)
        finally:
            self._uninstall_vision_weights()
        cached = embeds.detach().to(torch.float16).cpu().clone()
        if cached.numel() * cached.element_size() <= self._image_cache_limit:
            if key in self._image_cache:
                self._image_cache_bytes -= self._image_cache[key].numel() * self._image_cache[key].element_size()
            self._image_cache[key] = cached
            self._image_cache_bytes += cached.numel() * cached.element_size()
            while self._image_cache and self._image_cache_bytes > self._image_cache_limit:
                _, evicted = self._image_cache.popitem(last=False)
                self._image_cache_bytes -= evicted.numel() * evicted.element_size()
        return embeds

    def _encode_image(self, image: Image.Image) -> torch.Tensor:
        if self.patches != 512:
            raise ValueError("runtime image encoder is implemented for 512 patches")
        patches = self._preprocess_image(image)
        hidden = self._vision_run("v_patch", {"patches": patches}, ("hidden",))["hidden"]
        grid_h, grid_w = (16, 32) if image.width >= image.height else (32, 16)
        # rope uses actual resized grid dimensions
        if image.width > image.height:
            grid_h, grid_w = 16, 32
        else:
            grid_h, grid_w = 32, 16
        freqs = 1.0 / (10000.0 ** (torch.arange(0, 128, 2, dtype=torch.float32) / 128))
        rows = torch.arange(grid_h, dtype=torch.float32).repeat_interleave(grid_w)
        cols = torch.arange(grid_w, dtype=torch.float32).repeat(grid_h)
        phase = torch.cat((rows[:, None] * freqs[::2][None, :], cols[:, None] * freqs[1::2][None, :]), dim=-1)
        cos = torch.cos(phase).to(torch.float16)
        sin = torch.sin(phase).to(torch.float16)
        rope_cos = torch.cat((cos, cos), dim=-1).reshape(1, 512, 1, 128)
        rope_sin = torch.cat((sin, sin), dim=-1).reshape(1, 512, 1, 128)
        for layer in range(self.vision_layers):
            hidden = self._vision_run(
                f"v_b{layer:02d}",
                {"hidden": hidden, "rope_cos": rope_cos, "rope_sin": rope_sin},
                ("output",),
            )["output"]
        indices = []
        for row in range(grid_h // 2):
            for col in range(grid_w // 2):
                for dr in range(2):
                    for dc in range(2):
                        indices.append((row * 2 + dr) * grid_w + col * 2 + dc)
        merge_indices = torch.tensor(indices, dtype=torch.int32).reshape(-1, 4)
        post = self._vision_run(
            "v_post", {"vision_features": hidden, "merge_indices": merge_indices}, ("normed_features", "image_embeds")
        )
        return post["image_embeds"]

    def _vision_run(self, key: str, inputs: dict[str, torch.Tensor], outputs: tuple[str, ...]):
        session = self._vision(key)
        named = {name: value.detach().cpu().contiguous() for name, value in inputs.items()}
        result = session.run_named(named, outputs=outputs)
        return {name: result[name] for name in outputs}


    # ------------------------------------------------------------------
    # Small-bucket target verification for MTP speculative decoding

    _VERIFY_TAIL_SWAPS = {
        "vt33_pre": (33,),
        "vt33_post_34_pre": (34,),
        "vt34_post_35_36_pre": (35,),
        "vt36_post_37_pre": (37,),
        "vt37_post_38_39_head": (38, 39),
    }
    _VERIFY_PREFILL_SAVED = {
        33: ("pt33_pre", "conv_33", "state_33"),
        34: ("pt33_post_34_pre", "conv_34", "state_34"),
        35: ("pt34_post_35_36_pre", "conv_35", "state_35"),
        37: ("pt36_post_37_pre", "conv_37", "state_37"),
        38: ("pt37_post_38_39_head", "conv_38", "state_38"),
        39: ("pt37_post_38_39_head", "conv_39", "state_39"),
    }

    def _close_mtp_sessions(self) -> None:
        for session in list(self._mtp_sessions.values()):
            session.close()
        self._mtp_sessions = {}
        self._mtp_prime_bound = False

    def _close_verify_sessions(self) -> None:
        for session in list(self._verify_sessions.values()):
            session.close()
        self._verify_sessions = {}
        self._verify_control_owner = None
        self._verify_swaps = {}
        self._verify_current_swaps = {}

    def _verify_ladder_enabled(self) -> bool:
        return len(self.verify_lengths) > 1 and os.environ.get("NEMOCHONK_DFLASH_DEPTH_LADDER", "0") != "0"

    def _verify_initial_depth(self, *, dflash: bool = False) -> int:
        lengths = self.verify_lengths or (self.verify_length,)
        override = os.environ.get("NEMOCHONK_DFLASH_VERIFY_LENGTH")
        if override:
            depth = int(override)
            if depth in lengths:
                return depth
        if dflash and self._verify_ladder_enabled():
            return min(lengths)
        return self.verify_base_length if self.verify_base_length in lengths else lengths[0]

    def _verify_graph_key(self, key: str) -> str:
        mapping = self.verify_graphs.get(self._verify_depth)
        if mapping and key in mapping:
            return mapping[key]
        return key

    def _verify_session(self, key: str):
        session = self._verify_sessions.get(key)
        if session is None:
            session = self._open(
                key,
                self.llm_graphs,
                self._verify_sessions,
                dummy_all_caches=True,
                graph_key=self._verify_graph_key(key),
            )
            self._bind_shared_caches(key, session)
            owner = self._verify_control_owner
            if owner is None:
                self._verify_control_owner = session
                for name in ("current_len", "linear_mask", "past_len"):
                    if session.has_input(name):
                        session.zero_input(name)
            else:
                for name in ("current_len", "linear_mask", "past_len"):
                    if session.has_input(name) and owner.has_input(name):
                        session.set_runtime_input(
                            name,
                            owner.model.get_dev_input(owner.port_map.resolve_input(name)),
                        )
        return session

    @staticmethod
    def _vset(session, name: str, value) -> None:
        if isinstance(value, torch.Tensor):
            array = value.detach().cpu().numpy()
        else:
            array = np.asarray(value)
        if not array.flags.c_contiguous:
            array = np.ascontiguousarray(array)
        session.model.set_input(session.port_map.resolve_input(name), array)

    @staticmethod
    def _valias(dst, dst_name: str, src, src_out: str) -> None:
        dst.model.set_dev_input(
            dst.port_map.resolve_input(dst_name),
            src.model.get_dev_output(src.port_map.resolve_output(src_out)),
        )

    @staticmethod
    def _vrun(session) -> None:
        session.run()
        session.sync()

    @staticmethod
    def _vout(session, name: str) -> torch.Tensor:
        return session.output(name).detach()

    def _verify_prefix_keys(self) -> tuple[str, ...]:
        if getattr(self, "_verify_sparse_active", False):
            return (self._verify_variant_key("vpre"),)
        return self.verify_prefix_chunks or ("vpre",)

    def _verify_prefix_entries(self) -> list[tuple[str, Any]]:
        return [(key, self._verify_sessions[key]) for key in self._verify_prefix_keys()]

    @staticmethod
    def _logical_inputs(session) -> tuple[str, ...]:
        return session.logical_input_names if hasattr(session, "logical_input_names") else tuple(session.input_names)

    def _verify_write_state_inputs(self, overrides: dict[tuple[str, str], np.ndarray] | None = None) -> None:
        sessions = self._verify_sessions
        overrides = overrides or {}
        for vpre_key, vpre in self._verify_prefix_entries():
            for name in self._logical_inputs(vpre):
                if not name.startswith(("conv_", "state_")):
                    continue
                index = int(name.split("_", 1)[1])
                if index >= 33 or BLOCKS[index][1] != "gdp":
                    continue
                value = overrides.get((vpre_key, name))
                if value is None:
                    value = self._prefill_saved.get(("ppre", name))
                if value is not None:
                    self._vset(vpre, name, np.ascontiguousarray(value))
                else:
                    vpre.zero_input(name)
        for index, (source_key, conv_name, state_name) in self._VERIFY_PREFILL_SAVED.items():
            base_key = next(key for key, values in self._VERIFY_TAIL_SWAPS.items() if index in values)
            session_key = self._verify_variant_key(base_key)
            session = sessions[session_key]
            for target, source in ((f"conv_{index}", conv_name), (f"state_{index}", state_name)):
                value = overrides.get((session_key, target))
                if value is None:
                    value = self._prefill_saved.get((source_key, source))
                if value is not None:
                    self._vset(session, target, np.ascontiguousarray(value))
                else:
                    session.zero_input(target)

    def _verify_variant_key(self, base_key: str) -> str:
        if getattr(self, "_verify_sparse_active", False) and base_key in (
            "vpre",
            "vt34_post_35_36_pre",
        ):
            return f"{base_key}_sparse{getattr(self, '_verify_sparse_tag', '')}"
        return base_key

    def _verify_init_swaps(self) -> None:
        self._verify_swaps = {}
        self._verify_current_swaps = {}

        def state_output_names(index: int) -> tuple[str, ...]:
            s = self.verify_length
            return (
                *(f"out_conv{k}_{index}" for k in range(s - 1)),
                f"out_conv_{index}",
            ), (
                *(f"out_state{k}_{index}" for k in range(s - 1)),
                f"out_state_{index}",
            )

        def add_pairs(indices) -> list[tuple[str, tuple[str, ...]]]:
            pairs = []
            for index in indices:
                conv_names, state_names = state_output_names(index)
                pairs.append((f"conv_{index}", conv_names))
                pairs.append((f"state_{index}", state_names))
            return pairs

        for vpre_key, vpre in self._verify_prefix_entries():
            indices = sorted(
                {
                    int(name.split("_", 1)[1])
                    for name in self._logical_inputs(vpre)
                    if name.startswith(("conv_", "state_")) and int(name.split("_", 1)[1]) < 33
                }
            )
            self._verify_swaps[vpre_key] = add_pairs(indices)
        for key, indices in self._VERIFY_TAIL_SWAPS.items():
            self._verify_swaps[self._verify_variant_key(key)] = add_pairs(indices)

    def _verify_reset_dsa(self) -> None:
        if not self._verify_sessions:
            return
        for _, vpre in self._verify_prefix_entries():
            for name in self._logical_inputs(vpre):
                if name.startswith(("key_cache_", "value_cache_")):
                    vpre.zero_input(name)
        session = self._verify_sessions["vt34_post_35_36_pre"]
        session.zero_input("key_cache_36")
        session.zero_input("value_cache_36")

    def _verify_swap_states(self, accepted: int) -> None:
        if not 1 <= accepted <= self.verify_length:
            raise ValueError(f"accepted must be in [1, {self.verify_length}], got {accepted}")
        for key, pairs in self._verify_swaps.items():
            session = self._verify_sessions[key]
            model = session.model
            # Every swapped session runs in _verify_execute before this swap, so
            # each selected output buffer holds a freshly computed prefix state.
            for input_name, output_names in pairs:
                selected = output_names[accepted - 1]
                phys_in = session.port_map.resolve_input(input_name)
                phys_out = session.port_map.resolve_output(selected)
                old = model.get_dev_input(phys_in)
                new = model.get_dev_output(phys_out)
                model.set_dev_input(phys_in, new)
                model.set_dev_output(phys_out, old)
                self._verify_current_swaps[(key, input_name)] = selected

    def _verify_snapshot_states(self) -> dict[tuple[str, str], np.ndarray]:
        states: dict[tuple[str, str], np.ndarray] = {}
        for (key, input_name), output_name in self._verify_current_swaps.items():
            session = self._verify_sessions.get(key)
            if session is None:
                continue
            model = session.model
            phys_in = session.port_map.resolve_input(input_name)
            phys_out = session.port_map.resolve_output(output_name)
            current = model.get_dev_input(phys_in)
            other = model.get_dev_output(phys_out)
            model.set_dev_input(phys_in, other)
            model.set_dev_output(phys_out, current)
            try:
                states[(key, input_name)] = session.output(output_name).detach().cpu().numpy().copy()
            finally:
                model.set_dev_input(phys_in, current)
                model.set_dev_output(phys_out, other)
        return states

    def _verify_switch_depth(self, depth: int) -> None:
        depth = int(depth)
        if depth == self._verify_depth:
            return
        if depth not in self.verify_lengths:
            raise ValueError(f"verify depth {depth} not in {self.verify_lengths}")
        if getattr(self, "_verify_sparse_active", False):
            raise RuntimeError("cannot switch verify depth while sparse verify is active")
        states = self._verify_snapshot_states()
        self._close_verify_sessions()
        self._verify_depth = depth
        self.verify_length = depth
        for key in self._verify_keys:
            self._verify_session(key)
        self._verify_init_swaps()
        for (key, input_name), array in states.items():
            session = self._verify_sessions.get(key)
            if session is not None and session.has_input(input_name):
                session.set_input(input_name, torch.from_numpy(np.ascontiguousarray(array)))

    def _verify_activate_sparse(self, tag: str) -> None:
        if getattr(self, "_verify_sparse_active", False):
            if tag != getattr(self, "_verify_sparse_tag", ""):
                self._verify_switch_sparse(tag)
            return
        self._verify_sparse_active = True
        self._verify_sparse_tag = tag
        self._verify_switch_sparse(tag, initial=True)

    def _verify_switch_sparse(self, tag: str, *, initial: bool = False) -> None:
        if initial:
            old_prefix_keys = self.verify_prefix_chunks or ("vpre",)
            old_tail_key = "vt34_post_35_36_pre"
        else:
            old_prefix_keys = (self._verify_variant_key("vpre"),)
            old_tail_key = self._verify_variant_key("vt34_post_35_36_pre")
        self._verify_sparse_tag = tag
        new_prefix_key = f"vpre_sparse{tag}"
        new_tail_key = f"vt34_post_35_36_pre_sparse{tag}"
        sources = [self._verify_sessions[key] for key in old_prefix_keys if key in self._verify_sessions]
        sparse_prefix = self._verify_session(new_prefix_key)
        for name in self._logical_inputs(sparse_prefix):
            if not (name.startswith(("conv_", "state_")) or name in ("conv", "state")):
                continue
            for source in sources:
                if source.has_input(name):
                    sparse_prefix.set_runtime_input(
                        name, source.model.get_dev_input(source.port_map.resolve_input(name))
                    )
                    break
        sparse_tail = self._verify_session(new_tail_key)
        source_tail = self._verify_sessions[old_tail_key]
        for name in self._logical_inputs(sparse_tail):
            if name.startswith(("conv_", "state_")) or name in ("conv", "state"):
                sparse_tail.set_runtime_input(
                    name, source_tail.model.get_dev_input(source_tail.port_map.resolve_input(name))
                )
        self._verify_init_swaps()

    def _verify_execute(
        self, tokens: list[int], valid_len: int, dsa_past: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        s = self.verify_length
        sessions = self._verify_sessions
        streams = np.zeros((1, s, 9216), dtype=np.float16)
        for row, token in enumerate(tokens[:valid_len]):
            emb = self.embedding_weight[int(token)].detach().numpy().astype(np.float16, copy=False)
            streams[0, row, :3072] = emb
            streams[0, row, 3072:6144] = emb
            streams[0, row, 6144:] = emb
        linear_mask = np.zeros((1, s), dtype=np.float16)
        linear_mask[0, :valid_len] = 1.0
        # Verify attention derives per-row append counts from current_len == s;
        # rows past valid_len stay masked and are ignored by the row selector.
        current_len = np.array([s], dtype=np.int32)
        past_len = np.array([dsa_past], dtype=np.int32)

        control_owner = self._verify_control_owner
        if control_owner is not None:
            self._vset(control_owner, "current_len", current_len)
            self._vset(control_owner, "linear_mask", linear_mask)
            if control_owner.has_input("past_len"):
                self._vset(control_owner, "past_len", past_len)

        prefix_entries = self._verify_prefix_entries()
        first_key, first = prefix_entries[0]
        self._vset(first, "streams", streams)
        self._vrun(first)
        vpre = first
        for key, session in prefix_entries[1:]:
            self._valias(session, "streams", vpre, "streams")
            self._vrun(session)
            vpre = session
        capture_taps = bool(self.dflash_available and any(session.has_output("tap_0") for _, session in prefix_entries))
        tap_tensors = []
        if capture_taps:
            for index in range(4):
                for _, session in prefix_entries:
                    if session.has_output(f"tap_{index}"):
                        tap_tensors.append(self._vout(session, f"tap_{index}").to(torch.float16))
                        break

        def route_from(pre_session, block_index: int) -> torch.Tensor:
            latent = self._vout(pre_session, "latent")
            indices = self._vout(pre_session, "indices")
            weights = self._vout(pre_session, "weights")
            prefix = BLOCKS[block_index][4] or ""
            return self._cpu_moe_weighted(prefix, latent, indices, weights, valid_len)

        vt33_pre = sessions["vt33_pre"]
        self._valias(vt33_pre, "streams", vpre, "streams")
        self._vrun(vt33_pre)
        combined = route_from(vt33_pre, 33)

        vt33_post = sessions["vt33_post_34_pre"]
        self._valias(vt33_post, "streams", vt33_pre, "streams")
        self._valias(vt33_post, "shared", vt33_pre, "shared")
        self._vset(vt33_post, "latent", combined)
        self._vrun(vt33_post)
        combined = route_from(vt33_post, 34)

        vt34_post = sessions[self._verify_variant_key("vt34_post_35_36_pre")]
        self._valias(vt34_post, "streams", vt33_post, "streams")
        self._valias(vt34_post, "shared", vt33_post, "shared")
        self._vset(vt34_post, "latent", combined)
        self._vrun(vt34_post)
        combined = route_from(vt34_post, 36)

        vt36_post = sessions["vt36_post_37_pre"]
        self._valias(vt36_post, "streams", vt34_post, "streams")
        self._valias(vt36_post, "shared", vt34_post, "shared")
        self._vset(vt36_post, "latent", combined)
        self._vrun(vt36_post)
        combined = route_from(vt36_post, 37)

        head = sessions["vt37_post_38_39_head"]
        self._valias(head, "streams", vt36_post, "streams")
        self._valias(head, "shared", vt36_post, "shared")
        self._vset(head, "latent", combined)
        self._vrun(head)
        argmax = self._vout(head, "argmax")
        hidden = self._vout(head, "hidden")
        features = self._combine_taps(tap_tensors, hidden) if capture_taps else None
        return argmax, hidden, features

    # ------------------------------------------------------------------
    # DFlash2 draft path

    def _dflash_ensure_sessions(self) -> None:
        if self._dflash_sessions:
            return
        if not self.dflash_available:
            raise RuntimeError("DFlash draft graphs are not present in this package")
        dflash = self.dflash_config
        owner = self._open("dctx512", self.llm_graphs, self._dflash_sessions, dummy_all_caches=False)
        ctx64 = self._open("dctx64", self.llm_graphs, self._dflash_sessions, dummy_all_caches=True)
        block = self._open("dblock8", self.llm_graphs, self._dflash_sessions, dummy_all_caches=True)
        owner.bind_shared_caches(ctx64)
        owner.bind_shared_caches(block)
        if self._dflash_mask_embedding is None:
            mask_file = self.model_dir / dflash["mask_embedding_path"]
            with safe_open(str(mask_file), framework="pt", device="cpu") as handle:
                key = next(iter(handle.keys()))
                self._dflash_mask_embedding = handle.get_tensor(key).to(torch.float16).numpy().reshape(3072)
        if self._dflash_predecessor is None:
            codebooks = load_file(str(self.model_dir / dflash["codebooks_path"]))
            self._dflash_predecessor = codebooks["predecessor"].to(torch.float16).numpy()
            self._dflash_successor = codebooks["successor"].to(torch.float16).numpy()

    @staticmethod
    def _dflash_set(session, name: str, array: np.ndarray) -> None:
        array = np.ascontiguousarray(array)
        shared = session.port_map.shared_input_map.get(name)
        if shared:
            for physical in shared:
                session.model.set_input(physical, array)
        else:
            session.model.set_input(session.port_map.resolve_input(name), array)

    @staticmethod
    def _dflash_run(session) -> None:
        session.run()
        session.sync()

    def _dflash_mask(self, ctx_len: int) -> np.ndarray:
        block = int(self.dflash_config["block_size"])
        window = int(self.dflash_config["sliding_window"])
        out_len = ((window + block - 1 + 15) // 16) * 16
        mask = np.full((1, 1, block, out_len), -65504.0, dtype=np.float16)
        count = min(int(ctx_len), window - 1)
        for row in range(block):
            mask[0, 0, row, count : count + block] = 0.0
            start = max(0, count + row - window + 1)
            mask[0, 0, row, start:count] = 0.0
        return mask

    def _dflash_ctx_run(self, features: np.ndarray, valid: int, current: int) -> None:
        self._dflash_ensure_sessions()
        bucket = 512 if current > 64 else 64
        key = f"dctx{bucket}"
        session = self._dflash_sessions[key]
        padded = np.zeros((1, bucket, features.shape[-1]), dtype=np.float16)
        padded[0, :current] = features[0, :current]
        self._dflash_set(session, "features", padded)
        self._dflash_set(session, "valid", np.array([valid], dtype=np.int32))
        self._dflash_set(session, "current", np.array([current], dtype=np.int32))
        self._dflash_run(session)

    def _dflash_prefill_context(self, features: torch.Tensor) -> None:
        self._dflash_ensure_sessions()
        self._dflash_sessions["dctx512"].reset_caches()
        np_features = features.detach().to(torch.float16).cpu().numpy()
        total = int(np_features.shape[1])
        offset = 0
        while offset < total:
            remaining = total - offset
            if remaining >= 192:
                n = min(512, remaining)
            else:
                n = min(64, remaining)
            self._dflash_ctx_run(np_features[:, offset : offset + n], offset, n)
            offset += n
        self._dflash_ctx_len = total

    def _dflash_append_context(self, features: np.ndarray, valid: int) -> None:
        current = int(features.shape[1])
        if current <= 0:
            return
        self._dflash_ctx_run(features, valid, current)
        self._dflash_ctx_len = valid + current

    def _dflash_propose(self, anchor: int, count: int) -> list[int]:
        self._dflash_ensure_sessions()
        block = int(self.dflash_config["block_size"])
        session = self._dflash_sessions["dblock8"]
        embeds = np.empty((1, block, 3072), dtype=np.float16)
        embeds[0, 0] = self.embedding_weight[int(anchor)].detach().cpu().numpy().reshape(3072)
        embeds[0, 1:] = self._dflash_mask_embedding
        ctx_len = self._dflash_ctx_len
        self._dflash_set(session, "embeds", embeds)
        self._dflash_set(session, "valid", np.array([ctx_len], dtype=np.int32))
        self._dflash_set(session, "current", np.array([block], dtype=np.int32))
        self._dflash_set(session, "mask", self._dflash_mask(ctx_len))
        self._dflash_run(session)
        logical = session.logical_output_names
        proj = session.model.get_output(session.port_map.resolve_output("proj")).numpy()
        proj = proj.reshape(-1, 256)[:count]
        if "topk_values" in logical:
            top_k = int(self.dflash_config["selector_top_k"])
            vals = (
                session.model.get_output(session.port_map.resolve_output("topk_values"))
                .numpy()
                .reshape(-1, top_k)[:count]
                .astype(np.float32)
            )
            ids = (
                session.model.get_output(session.port_map.resolve_output("topk_ids"))
                .numpy()
                .reshape(-1, top_k)[:count]
            )
        else:
            logits = session.model.get_output(session.port_map.resolve_output("logits")).numpy()
            logits = logits.reshape(-1, 262144)[:count]
            top = torch.topk(
                torch.from_numpy(logits.astype(np.float32)),
                int(self.dflash_config["selector_top_k"]),
                dim=-1,
                sorted=False,
            )
            vals = top.values.numpy().astype(np.float32)
            ids = top.indices.numpy().astype(np.int64)
        prev = int(anchor)
        proposed: list[int] = []
        pred = self._dflash_predecessor
        succ = self._dflash_successor
        for row in range(count):
            pred_vec = pred[prev].astype(np.float32) * proj[row].astype(np.float32)
            succ_rows = succ[ids[row]].astype(np.float32)
            scores = succ_rows @ pred_vec + vals[row]
            choice = int(np.argmax(scores))
            prev = int(ids[row][choice])
            proposed.append(prev)
        return proposed

    def _dflash_init(self, features: torch.Tensor) -> None:
        self._dflash_prefill_context(features)

    @staticmethod
    def _combine_taps(taps: list[torch.Tensor], hidden: torch.Tensor) -> torch.Tensor:
        return torch.cat((*taps, hidden.to(torch.float16)), dim=-1)

    def _spec_init(
        self,
        ids: list[int],
        token_embeds: list[torch.Tensor],
        hidden_all: torch.Tensor,
        prompt_logits: torch.Tensor,
        greedy: bool,
        dflash_features: torch.Tensor | None = None,
    ) -> None:
        self._close_verify_sessions()
        self._close_decode_sessions(preserve_shared_caches=True)
        self._close_prefill_sessions()
        self._verify_sparse_active = False
        self._verify_sparse_tag = ""
        self._verify_depth = self._verify_initial_depth(dflash=dflash_features is not None)
        self.verify_length = self._verify_depth
        for key in self._verify_keys:
            self._verify_session(key)
        self._verify_init_swaps()
        self._verify_write_state_inputs()
        self._spec_last_hidden = hidden_all[:, -1:].to(torch.float16).contiguous()
        if greedy:
            self._spec_pending = int(prompt_logits.item())
        else:
            self._spec_pending = int(torch.argmax(prompt_logits.reshape(-1)).item())
        self._spec_dsa_position = int(self.dsa_position)
        if self._spec_dsa_position + self.verify_length > self.dsa_dense_limit:
            self._verify_activate_sparse(
                self._sparse_scan_tag(self._spec_dsa_position + self.verify_length)
            )
        if dflash_features is not None:
            self._dflash_init(dflash_features)
            return
        # Prime the MTP cache with the recent prompt context. The last prompt
        # token is left for the first draft step.
        self._reset_mtp_window()
        limit = max(0, self.context_length - self.verify_length)
        prime_count = min(len(ids) - 1, limit)
        start = len(ids) - 1 - prime_count
        if self.mtp_prime_available and prime_count > 64:
            self._mtp_prime_prompt(token_embeds, hidden_all, start, prime_count)
        else:
            for offset in range(prime_count):
                index = start + offset
                self._mtp_pre_step(
                    token_embeds[index + 1].reshape(1, 1, 3072).to(torch.float16),
                    hidden_all[:, index : index + 1].contiguous(),
                    offset,
                )
        self.mtp_position = prime_count
        zeros = {
            "residual": torch.zeros((1, 1, 3072), dtype=torch.float16),
            "latent": torch.zeros((1, 1, 768), dtype=torch.float16),
            "shared": torch.zeros((1, 1, 3072), dtype=torch.float16),
        }
        if "mtp_post_hidden" in self.llm_graphs:
            self._run_mtp("mtp_post_hidden", zeros, ("draft_hidden",))
        if "mtp_post_argmax" in self.llm_graphs:
            self._run_mtp("mtp_post_argmax", zeros, ("draft_hidden", "argmax"))

    def _mtp_prime_session(self):
        pre = self._mtp("mtp_pre")
        session = self._mtp("mtp_prime")
        if not self._mtp_prime_bound:
            for name in ("key_cache", "value_cache"):
                session.model.set_dev_input(
                    session.port_map.resolve_input(name),
                    pre.model.get_dev_input(pre.port_map.resolve_input(name)),
                )
            self._mtp_prime_bound = True
        return session

    def _mtp_prime_prompt(
        self,
        token_embeds: list[torch.Tensor],
        hidden_all: torch.Tensor,
        start: int,
        count: int,
    ) -> None:
        session = self._mtp_prime_session()
        s = self.mtp_prime_length
        hidden_np = hidden_all.detach().numpy()
        for offset in range(0, count, s):
            n = min(s, count - offset)
            embeds = np.zeros((1, s, 3072), dtype=np.float16)
            target = np.zeros((1, s, 3072), dtype=np.float16)
            for row in range(n):
                index = start + offset + row
                # MTP transition at position p pairs the embedding of the next
                # token (p+1) with the target hidden of token p (vLLM MTP layout).
                embeds[0, row] = token_embeds[index + 1].reshape(3072).detach().numpy()
                target[0, row] = hidden_np[0, index]
            model = session.model
            model.set_input(
                session.port_map.resolve_input("inputs_embeds"),
                np.ascontiguousarray(embeds),
            )
            model.set_input(
                session.port_map.resolve_input("target_hidden"),
                np.ascontiguousarray(target),
            )
            model.set_input(
                session.port_map.resolve_input("past_len"),
                np.array([offset], dtype=np.int32),
            )
            model.set_input(
                session.port_map.resolve_input("current_len"),
                np.array([n], dtype=np.int32),
            )
            session.run()
            session.sync()

    def _spec_verify_batch(
        self, tokens: list[int]
    ) -> tuple[int, int, torch.Tensor, torch.Tensor | None]:
        s = self.verify_length
        valid_len = len(tokens)
        if not 1 <= valid_len <= s:
            raise ValueError(f"verify batch length {valid_len} outside [1, {s}]")
        if self._spec_dsa_position + s > self.max_context_length:
            raise ValueError(f"context length {self.max_context_length} exceeded")
        end = self._spec_dsa_position + s
        if end > self.dsa_dense_limit:
            if s != self.verify_base_length and not getattr(self, "_verify_sparse_active", False):
                self._verify_switch_depth(self.verify_base_length)
                s = self.verify_length
            self._verify_activate_sparse(self._sparse_scan_tag(self._spec_dsa_position + self.verify_length))
        dsa_past = self._spec_dsa_position
        argmax, hidden, features = self._verify_execute(tokens, valid_len, dsa_past)
        accepted = 1
        argmax_flat = argmax.reshape(-1).to(torch.int32).tolist()
        for index in range(1, valid_len):
            if int(tokens[index]) == int(argmax_flat[index - 1]):
                accepted += 1
            else:
                break
        pending = int(argmax_flat[accepted - 1])
        hidden_used = hidden[:, :accepted].to(torch.float16).contiguous()
        self._verify_swap_states(accepted)
        self._spec_dsa_position = dsa_past + accepted
        return accepted, pending, hidden_used, features

    def _spec_switch_to_plain(self) -> None:
        """Bind fused decode state buffers to the current verify states."""
        cpre = self._llm("cpre")
        entries = self._verify_prefix_entries()
        for name in self._logical_inputs(cpre):
            if not name.startswith(("conv_", "state_")):
                continue
            for _, session in entries:
                if session.has_input(name):
                    cpre.set_runtime_input(
                        name,
                        session.model.get_dev_input(session.port_map.resolve_input(name)),
                    )
                    break
            else:
                raise RuntimeError(f"verify prefix is missing state {name}")
        tail_sources = {
            "b33_pre": (
                ("conv", "vt33_pre", "conv_33"),
                ("state", "vt33_pre", "state_33"),
            ),
            "t01": (
                ("conv_34", "vt33_post_34_pre", "conv_34"),
                ("state_34", "vt33_post_34_pre", "state_34"),
            ),
            "t02": (
                ("conv_35", self._verify_variant_key("vt34_post_35_36_pre"), "conv_35"),
                ("state_35", self._verify_variant_key("vt34_post_35_36_pre"), "state_35"),
            ),
            "t03": (
                ("conv_37", "vt36_post_37_pre", "conv_37"),
                ("state_37", "vt36_post_37_pre", "state_37"),
            ),
            "t04": (
                ("conv_38", "vt37_post_38_39_head", "conv_38"),
                ("state_38", "vt37_post_38_39_head", "state_38"),
                ("conv_39", "vt37_post_38_39_head", "conv_39"),
                ("state_39", "vt37_post_38_39_head", "state_39"),
            ),
        }
        for dst_key, mappings in tail_sources.items():
            dst = self._llm(dst_key)
            for dst_name, src_key, src_name in mappings:
                src = self._verify_sessions[src_key]
                dst.set_runtime_input(
                    dst_name,
                    src.model.get_dev_input(src.port_map.resolve_input(src_name)),
                )
        self.position = self._spec_dsa_position
        self.dsa_position = self._spec_dsa_position
        self._spec_plain_bound = True

    # ------------------------------------------------------------------
    # MTP draft path (native single-layer SparseMQA + latent MoE)

    def _mtp_pre_step(self, embedding: torch.Tensor, target_hidden: torch.Tensor, past_len: int):
        session = self._mtp("mtp_pre")
        model = session.model
        in_map = session.port_map.input_map
        model.set_input(in_map["inputs_embeds"], embedding.detach().numpy())
        model.set_input(in_map["target_hidden"], target_hidden.detach().numpy())
        model.set_input(in_map["past_len"], np.array([past_len], dtype=np.int32))
        session.run()
        session.sync()
        return session

    def _mtp_prime(self, input_token_id: int, target_hidden: torch.Tensor) -> None:
        if self.mtp_position >= self.context_length:
            self._reset_mtp_window()
        self._mtp_cache_prep(input_token_id, target_hidden, self.mtp_position)
        self.mtp_position += 1

    def _mtp_cache_prep(
        self,
        input_token_id: int,
        target_hidden: torch.Tensor,
        position: int,
        embedding: torch.Tensor | None = None,
    ) -> None:
        embeds = (
            embedding.reshape(1, 1, 3072).to(torch.float16)
            if embedding is not None
            else self.embedding_weight[int(input_token_id)].reshape(1, 1, 3072)
        )
        self._mtp_pre_step(embeds, target_hidden, position)

    def _mtp_draft_step(
        self,
        input_token_id: int,
        target_hidden: torch.Tensor,
        position: int,
        *,
        include_logits: bool = True,
        argmax_only: bool = False,
        with_hidden: bool = False,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        embeds = self.embedding_weight[int(input_token_id)].reshape(1, 1, 3072)
        session = self._mtp_pre_step(embeds, target_hidden, position)
        out_map = session.port_map.output_map
        selected_np = session.model.get_output(out_map["router_indices"]).numpy().reshape(-1)
        scores_np = session.model.get_output(out_map["router_scores"]).numpy().reshape(-1)
        selected = selected_np.astype(np.int64).tolist()
        values = scores_np[selected_np].astype(np.float32)
        denom = max(float(values.sum()), 1e-12)
        weights = (values / denom * self.routed_scale).astype(np.float32).tolist()
        latent_np = session.model.get_output(out_map["latent"]).numpy()
        residual = torch.from_numpy(session.model.get_output(out_map["residual"]).numpy())
        shared = torch.from_numpy(session.model.get_output(out_map["shared"]).numpy())
        if "mtp_moe" in self.llm_graphs:
            routing = torch.zeros((1, 1, self.resident), dtype=torch.float16)
            overflow: list[tuple[int, float]] = []
            for global_id, weight in zip(selected, weights, strict=True):
                if global_id < self.resident:
                    routing[0, 0, global_id] = weight
                else:
                    overflow.append((global_id, float(weight)))
            latent = torch.from_numpy(latent_np)
            resident = self._run_mtp(
                "mtp_moe",
                {
                    "latent": latent,
                    "probabilities": routing,
                },
                ("latent",),
            )["latent"] * 0.5
            total = resident
            for global_id, weight in overflow:
                total = total + self._overflow_expert("mtp_layers.0", global_id, latent) * weight
        else:
            total = self._int8_experts_weighted("mtp_layers.0", latent_np, selected, weights)
        post_inputs = {"residual": residual, "latent": total, "shared": shared}
        if argmax_only and "mtp_post_argmax" in self.llm_graphs:
            outputs = ("draft_hidden", "argmax") if with_hidden else ("argmax",)
            post = self._run_mtp("mtp_post_argmax", post_inputs, outputs)
            return post.get("draft_hidden"), post["argmax"].to(torch.int32)
        if include_logits or "mtp_post_hidden" not in self.llm_graphs:
            post = self._run_mtp("mtp_post", post_inputs, ("draft_hidden", "logits"))
            return post["draft_hidden"], post["logits"]
        hidden = self._run_mtp("mtp_post_hidden", post_inputs, ("draft_hidden",))["draft_hidden"]
        return hidden, None

    def _mtp_step(self, input_token_id: int, target_hidden: torch.Tensor) -> torch.Tensor:
        if self.mtp_position >= self.context_length:
            self._reset_mtp_window()
        _, logits = self._mtp_draft_step(input_token_id, target_hidden, self.mtp_position)
        self.mtp_position += 1
        return logits

    def _embed_inputs(self, ids: list[int], image_embeds: torch.Tensor | None = None) -> list[torch.Tensor]:
        """Build per-token embedding tensors and splice image embeds at image token ids."""
        tokens: list[torch.Tensor] = []
        image_index = 0
        for token_id in ids:
            if token_id == self.image_token_id and image_embeds is not None and image_index < image_embeds.shape[1]:
                tokens.append(image_embeds[:, image_index : image_index + 1].reshape(1, 1, 3072).to(torch.float16))
                image_index += 1
            else:
                tokens.append(self.embedding_weight[int(token_id)].reshape(1, 1, 3072))
        if image_embeds is not None and image_index != image_embeds.shape[1]:
            raise ValueError(f"image token count mismatch: {image_index} vs {image_embeds.shape[1]}")
        return tokens

    @torch.inference_mode()
    def generate(
        self,
        prompt: str | None = None,
        *,
        input_ids: list[int] | torch.Tensor | None = None,
        image: Image.Image | None = None,
        max_new_tokens: int = 16384,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = 0,
        min_p: float = 0.005,
        repetition_penalty: float = 1.0,
        seed: int | None = None,
        use_mtp: bool = False,
        use_dflash: bool = False,
        reasoning_effort: str = "high",
        on_token: Any | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """Generate from text or text+image, optionally exercising the MTP draft graph."""
        if prompt is None and input_ids is None:
            raise ValueError("pass prompt or input_ids")
        if input_ids is None:
            if self.tokenizer is None:
                raise RuntimeError("tokenizer unavailable; pass input_ids")
            ids = _tokenize_chat(self.tokenizer, prompt, reasoning_effort=reasoning_effort)
        elif isinstance(input_ids, torch.Tensor):
            ids = input_ids.reshape(-1).tolist()
        else:
            ids = list(input_ids)
        image_embeds = self.encode_image(image) if image is not None else None
        if image_embeds is not None and ids.count(self.image_token_id) != image_embeds.shape[1]:
            image_count = int(image_embeds.shape[1])
            cols = 16 if image is not None and image.width > image.height else 8
            rows = image_count // cols
            image_tokens: list[int] = []
            for row in range(rows):
                image_tokens.extend([self.image_token_id] * cols)
                image_tokens.append(self.image_end_token_id if row + 1 == rows else self.image_break_token_id)
            cut = ids.index(3) + 1 if 3 in ids else len(ids)
            ids = ids[:cut] + image_tokens + ids[cut:]
        if not ids or len(ids) >= self.max_context_length:
            raise ValueError("prompt length must be in [1, max_context_length)")
        cache_salt = (
            hashlib.blake2b(
                image_embeds.detach().to(torch.float16).cpu().contiguous().numpy().tobytes(),
                digest_size=16,
            ).digest()
            if image_embeds is not None
            else b""
        )
        self._ensure_llm_weights()
        token_embeds = self._embed_inputs(ids, image_embeds)
        self._reset_caches()
        sampling = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            seed=seed,
            min_p=min_p,
        )
        sampling.validate()
        argmax_mode = sampling.greedy and repetition_penalty == 1.0 and self.tail_fused
        dflash_mode = bool(
            use_dflash
            and self.dflash_available
            and self.verify_available
            and sampling.greedy
            and repetition_penalty == 1.0
            and self.prefill_available
            and len(ids) >= 4
            and len(ids) + self.max_verify_length <= self.dsa_dense_limit
        )
        use_spec = bool(
            (use_mtp or dflash_mode)
            and self.verify_available
            and sampling.greedy
            and repetition_penalty == 1.0
            and self.prefill_available
            and len(token_embeds) >= 4
            and len(ids) + self.max_verify_length <= self.dsa_dense_limit
        )
        if not use_spec:
            dflash_mode = False
        start = time.perf_counter()
        logits = None
        hidden = None
        hidden_all = None
        if self.prefill_available and len(token_embeds) >= 4:
            logits, hidden_all = self._prefill_prompt(
                token_embeds,
                need_all_hidden=use_mtp or dflash_mode,
                greedy=argmax_mode,
                token_ids=ids,
                handoff=not use_spec,
                capture_dflash=dflash_mode,
                cache_salt=cache_salt,
            )
            hidden = hidden_all[:, -1:]
            if use_mtp and not use_spec:
                self._reset_mtp_window()
                self.mtp_position = 0
                for token_index in range(len(token_embeds) - 1):
                    self._mtp_prime(ids[token_index + 1], hidden_all[:, token_index : token_index + 1])
        else:
            for token_index, embeds in enumerate(token_embeds):
                logits, hidden = self._step_embeds(
                    embeds, greedy=argmax_mode, need_hidden=use_mtp or token_index + 1 == len(token_embeds)
                )
                if use_mtp and token_index + 1 < len(token_embeds):
                    self._mtp_prime(ids[token_index + 1], hidden)
        if use_spec:
            assert hidden_all is not None and logits is not None
            self._spec_init(
                ids,
                token_embeds,
                hidden_all,
                logits,
                argmax_mode,
                dflash_features=(self._prefill_taps if dflash_mode else None),
            )
        prefill_seconds = time.perf_counter() - start
        generated: list[int] = []
        mtp_proposed = 0
        mtp_matched = 0
        mtp_batches = 0
        mtp_accepted = 0
        mtp_full_accept = 0
        rng = make_rng(seed)
        decode_start = time.perf_counter()
        last_token = int(ids[-1])
        try:
            if use_spec:
                s = self.verify_length
                stop = False
                spec_accept_hist: list[int] = []
                spec_plain_fallback = bool(
                    dflash_mode
                    and argmax_mode
                    and os.environ.get("NEMOCHONK_DFLASH_FALLBACK", "1") != "0"
                )
                fallback_batches = int(os.environ.get("NEMOCHONK_DFLASH_FALLBACK_BATCHES", "6"))
                fallback_threshold = float(os.environ.get("NEMOCHONK_DFLASH_FALLBACK_THRESHOLD", "0.5"))
                fallback_checked = False
                max_drafts = min(
                    int(os.environ.get("NEMOCHONK_DFLASH_MAX_DRAFTS", str(s - 1))),
                    s - 1,
                )
                adapt_depth = os.environ.get("NEMOCHONK_DFLASH_ADAPT_DEPTH", "0") == "1"
                ladder = bool(dflash_mode and self._verify_ladder_enabled())
                ladder_hist: list[int] = []
                ladder_window = int(os.environ.get("NEMOCHONK_DFLASH_LADDER_WINDOW", "2"))
                ladder_up_gap = float(os.environ.get("NEMOCHONK_DFLASH_LADDER_UP_GAP", "0.5"))
                ladder_down_gap = float(os.environ.get("NEMOCHONK_DFLASH_LADDER_DOWN_GAP", "1.2"))
                depth_window = int(os.environ.get("NEMOCHONK_DFLASH_DEPTH_WINDOW", "2"))
                depth_low = float(os.environ.get("NEMOCHONK_DFLASH_DEPTH_LOW", "1.2"))
                depth_high = float(os.environ.get("NEMOCHONK_DFLASH_DEPTH_HIGH", "1.5"))
                current_drafts = min(1, max_drafts) if adapt_depth else max_drafts
                while len(generated) < max_new_tokens and not stop:
                    if dflash_mode and not getattr(self, "_verify_sparse_active", False):
                        if (
                            self._spec_dsa_position + self.max_verify_length > self.dsa_dense_limit
                            and self.verify_length != self.verify_base_length
                        ):
                            self._verify_switch_depth(self.verify_base_length)
                            ladder_hist.clear()
                    if ladder and not self._verify_sparse_active and len(ladder_hist) >= ladder_window:
                        recent_ladder = ladder_hist[-ladder_window:]
                        mean_ladder = sum(recent_ladder) / len(recent_ladder)
                        active_depth = self.verify_length
                        lengths = sorted(self.verify_lengths)
                        idx = lengths.index(active_depth)
                        next_depth = active_depth
                        if mean_ladder >= active_depth - ladder_up_gap and idx + 1 < len(lengths):
                            next_depth = lengths[idx + 1]
                        elif mean_ladder <= active_depth - ladder_down_gap and idx > 0:
                            next_depth = lengths[idx - 1]
                        if (
                            next_depth != active_depth
                            and self._spec_dsa_position + self.max_verify_length <= self.dsa_dense_limit
                        ):
                            self._verify_switch_depth(next_depth)
                            ladder_hist.clear()
                    s = self.verify_length
                    position = self.mtp_position
                    if position + s > self.context_length:
                        self._reset_mtp_window()
                        position = 0
                    drafts: list[int] = []
                    if dflash_mode:
                        if ladder:
                            draft_count = max(1, self.verify_length - 1)
                        else:
                            if adapt_depth and len(spec_accept_hist) >= depth_window:
                                recent_accept = spec_accept_hist[-depth_window:]
                                mean_accept = sum(recent_accept) / len(recent_accept)
                                if mean_accept >= depth_high:
                                    current_drafts = min(max_drafts, current_drafts + 1)
                                elif mean_accept <= depth_low:
                                    current_drafts = max(1, current_drafts - 1)
                            draft_count = current_drafts
                        drafts = self._dflash_propose(int(self._spec_pending), draft_count)
                        dflash_valid = self._spec_dsa_position
                    else:
                        draft_token = int(self._spec_pending)
                        target_hidden = self._spec_last_hidden
                        for offset in range(s - 1):
                            need_hidden = offset + 1 < s - 1
                            next_hidden, draft_logits = self._mtp_draft_step(
                                draft_token,
                                target_hidden,
                                position + offset,
                                argmax_only=True,
                                with_hidden=need_hidden,
                            )
                            assert draft_logits is not None
                            if draft_logits.numel() == 1:
                                draft_token = int(draft_logits.item())
                            else:
                                draft_token = int(torch.argmax(draft_logits.reshape(-1)).item())
                            drafts.append(draft_token)
                            target_hidden = next_hidden
                    batch_tokens = [self._spec_pending, *drafts]
                    accepted, pending_next, hidden_used, verify_features = self._spec_verify_batch(batch_tokens)
                    mtp_batches += 1
                    mtp_accepted += accepted
                    mtp_full_accept += int(accepted == len(batch_tokens))
                    mtp_proposed += len(drafts)
                    mtp_matched += max(0, accepted - 1)
                    spec_accept_hist.append(accepted)
                    if ladder:
                        ladder_hist.append(accepted)
                    if dflash_mode:
                        assert verify_features is not None
                        self._dflash_append_context(
                            verify_features[:, :accepted].to(torch.float16).numpy(),
                            int(dflash_valid),
                        )
                    else:
                        for index in range(accepted - 1):
                            # After accepting draft tokens, append their transitions to
                            # the MTP KV cache with the preceding target hidden.
                            self._mtp_cache_prep(
                                batch_tokens[index + 1],
                                hidden_used[:, index : index + 1].contiguous(),
                                position + 1 + index,
                            )
                    self.mtp_position = position + accepted
                    self._spec_last_hidden = hidden_used[:, accepted - 1 : accepted].contiguous()
                    self._spec_pending = pending_next
                    for token in batch_tokens[:accepted]:
                        if token in self.eos_ids:
                            stop = True
                            break
                        generated.append(token)
                        if on_token is not None:
                            on_token(token)
                        if len(generated) >= max_new_tokens:
                            stop = True
                            break
                    if (
                        spec_plain_fallback
                        and not fallback_checked
                        and len(spec_accept_hist) >= fallback_batches
                        and not stop
                        and len(generated) < max_new_tokens
                    ):
                        fallback_checked = True
                        first_match_rate = sum(1 for accepted_row in spec_accept_hist if accepted_row >= 2) / len(
                            spec_accept_hist
                        )
                        if first_match_rate <= fallback_threshold:
                            self._spec_switch_to_plain()
                            next_token = pending_next
                            while len(generated) < max_new_tokens and not stop:
                                if next_token in self.eos_ids:
                                    break
                                generated.append(next_token)
                                if on_token is not None:
                                    on_token(next_token)
                                if len(generated) >= max_new_tokens:
                                    break
                                logits_step, _ = self._step(next_token, greedy=True, need_hidden=False)
                                next_token = int(logits_step.item())
                            break
            else:
                for step in range(max_new_tokens):
                    if argmax_mode:
                        next_token = int(logits.item())
                    else:
                        row = logits.reshape(-1, logits.shape[-1])[-1].float().numpy().astype(np.float32)
                        row = penalize_logits(row, ids + generated, repetition_penalty)
                        probs = filtered_probs(row, sampling)
                        next_token = int(np.argmax(row)) if sampling.greedy else sample_probs(rng, probs)
                    if use_mtp and hidden is not None:
                        draft_logits = self._mtp_step(last_token, hidden)
                        draft_row = draft_logits.reshape(-1, draft_logits.shape[-1])[-1]
                        draft_token = int(np.argmax(draft_row.numpy().astype(np.float32)))
                        mtp_proposed += 1
                        mtp_matched += int(draft_token == next_token)
                    if next_token in self.eos_ids:
                        break
                    generated.append(next_token)
                    if on_token is not None:
                        on_token(next_token)
                    if step + 1 == max_new_tokens:
                        break
                    logits, hidden = self._step(
                        next_token, greedy=argmax_mode, need_hidden=use_mtp
                    )
                    last_token = next_token
        finally:
            if use_spec:
                self._close_mtp_sessions()
                if not self._spec_plain_bound:
                    self._close_verify_sessions()
        decode_seconds = time.perf_counter() - decode_start
        reasoning_ids: list[int] = []
        answer_ids = generated
        if 34 in generated:
            start = generated.index(34) + 1
            if 35 in generated[start:]:
                end = start + generated[start:].index(35)
                reasoning_ids = generated[start:end]
                answer_ids = generated[end + 1 :]
            else:
                reasoning_ids = generated[start:]
                answer_ids = []
        elif 35 in generated:
            end = generated.index(35)
            reasoning_ids = generated[:end]
            answer_ids = generated[end + 1 :]
        text = (
            self.tokenizer.decode(answer_ids, skip_special_tokens=True)
            if self.tokenizer is not None
            else " ".join(str(token) for token in answer_ids)
        )
        stats: dict[str, Any] = {
            "reasoning_tokens": len(reasoning_ids),
            "prompt_tokens": len(ids),
            "generated_tokens": len(generated),
            "prefill_seconds": prefill_seconds,
            "decode_seconds": decode_seconds,
            "prefill_tps": len(ids) / prefill_seconds if prefill_seconds > 0 else 0.0,
            "decode_tps": len(generated) / decode_seconds if decode_seconds > 0 else 0.0,
        }
        if use_mtp:
            stats["mtp_proposed"] = mtp_proposed
            stats["mtp_matched"] = mtp_matched
            stats["mtp_match_rate"] = mtp_matched / mtp_proposed if mtp_proposed else 0.0
            stats["mtp_batches"] = mtp_batches
            if use_spec and mtp_batches:
                stats["mtp_acceptance_length"] = mtp_accepted / mtp_batches
                stats["mtp_acceptance_rate"] = mtp_accepted / (mtp_batches * self.verify_length)
                stats["mtp_full_accept_rate"] = mtp_full_accept / mtp_batches
            stats["speculative"] = use_spec
        return text, stats



    def preprocess_messages(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_call_format: str = "xml",
        reasoning_effort: str = "high",
    ) -> torch.Tensor:
        del tool_call_format
        ids = _tokenize_messages(
            self.tokenizer, messages, tools=tools, reasoning_effort=reasoning_effort
        )
        return torch.tensor([ids], dtype=torch.long)

    @torch.inference_mode()
    def generate_messages(
        self,
        messages: list[dict[str, Any]],
        max_new_tokens: int = 16384,
        *,
        sampling: SamplingParams | None = None,
        on_token: Any | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_call_format: str = "xml",
        reasoning_effort: str = "high",
    ) -> tuple[str, dict[str, Any]]:
        params = (
            sampling
            if sampling is not None
            else SamplingParams(temperature=1.0, top_p=1.0, min_p=0.005)
        )
        params.validate()
        ids = self.preprocess_messages(
            messages,
            tools=tools,
            tool_call_format=tool_call_format,
            reasoning_effort=reasoning_effort,
        )[0].tolist()
        return self.generate(
            prompt=None,
            input_ids=ids,
            max_new_tokens=max_new_tokens,
            temperature=params.temperature,
            top_p=params.top_p,
            top_k=params.top_k,
            min_p=params.min_p,
            repetition_penalty=params.repetition_penalty,
            seed=params.seed,
            use_mtp=False,
            use_dflash=bool(self.dflash_available and os.environ.get("NEMOCHONK_USE_DFLASH", "1") != "0"),
            reasoning_effort=reasoning_effort,
            on_token=on_token,
        )


def _tokenize_messages(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    reasoning_effort: str = "high",
) -> list[int]:
    if tokenizer is None:
        raise RuntimeError("no tokenizer")
    try:
        kwargs: dict[str, Any] = {
            "add_generation_prompt": True,
            "return_tensors": "pt",
            "return_dict": True,
            "reasoning_effort": reasoning_effort,
        }
        if tools:
            kwargs["tools"] = tools
        encoded = tokenizer.apply_chat_template(messages, **kwargs)
        return [int(x) for x in encoded["input_ids"].reshape(-1).tolist()]
    except Exception:
        settings = json.dumps({"reasoning_effort": reasoning_effort})
        content_parts = [str(message.get("content", "")) for message in messages]
        if tools:
            content_parts.insert(0, "Available tools: " + json.dumps(tools, separators=(",", ":")))
        prompt = "\n".join(content_parts)
        prompt_text = f"<s>[MODEL_SETTINGS]{settings}[/MODEL_SETTINGS][INST]{prompt}[/INST]"
        return list(tokenizer.encode(prompt_text, add_special_tokens=True))


def _tokenize_chat(tokenizer, prompt: str, *, reasoning_effort: str = "high") -> list[int]:
    messages = [{"role": "user", "content": prompt}]
    return _tokenize_messages(tokenizer, messages, reasoning_effort=reasoning_effort)