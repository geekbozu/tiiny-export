"""Unified host session, PortMap, and weight-package loaders for TCIM Lite."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np


_STATE_RESULT_RE = re.compile(r"^(conv_x|conv_bc|conv|state)_(\d+)$")


def load_tcim():
    """Import the installed ``tcim_lite`` runtime (provided by ``tiiny-runtime-base``)."""
    import tcim_lite as tcim

    return tcim


def _as_contiguous_numpy(value: Any) -> np.ndarray:
    if isinstance(value, np.ndarray):
        return np.ascontiguousarray(value)
    import torch

    if isinstance(value, torch.Tensor):
        if value.device.type != "cpu":
            value = value.cpu()
        return np.ascontiguousarray(value.detach().numpy())
    return np.ascontiguousarray(np.asarray(value))


def install_weight_packages(
    config: Mapping[str, Any],
    model_dir: str | Path,
    weight_manager: Any,
    *,
    components: Sequence[str] | None = None,
    tcim: Any | None = None,
) -> list[str]:
    """Install ``weight_manifests`` and ``weight_packages`` entries from ``config``."""
    tcim = load_tcim() if tcim is None else tcim
    root = Path(model_dir).expanduser().resolve()
    manifests: dict[str, Any] = {}
    for key in ("weight_packages", "weight_manifests"):
        mapping = config.get(key)
        if isinstance(mapping, Mapping):
            manifests.update(mapping)
    if config.get("vision_weight_package_path") and "vision_encoder" not in manifests:
        manifests["vision_encoder"] = config["vision_weight_package_path"]

    installed: list[str] = []
    seen_paths: set[Path] = set()

    def _install_one(component: str, rel_path: str | Path) -> None:
        path = Path(rel_path)
        if not path.is_absolute():
            path = root / path
        path = path.resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Missing weight manifest for component {component!r}: {path}")
        if path in seen_paths:
            return
        seen_paths.add(path)
        with tcim.runtime.WeightPackage(str(path)) as package:
            package.install(weight_manager)
        installed.append(component)

    if manifests:
        selected = list(manifests.keys()) if components is None else [c for c in components if c in manifests]
        for component in selected:
            rel_path = manifests[component]
            if rel_path:
                _install_one(component, rel_path)
        return installed

    single_package = config.get("weight_package_path")
    if components is None and single_package:
        _install_one("default", single_package)

    return installed


class PortMap:
    """Logical-to-physical tensor port mapping parsed from Craft ``*.ports.json``."""

    def __init__(self, metadata: Mapping[str, Any]) -> None:
        self.metadata = dict(metadata)
        graph_inputs = list(metadata.get("graph_inputs") or ())
        graph_results = list(metadata.get("graph_results") or ())
        self.physical_inputs: tuple[str, ...] = tuple(metadata.get("inputs") or ())
        self.physical_outputs: tuple[str, ...] = tuple(metadata.get("outputs") or ())
        self.cache_layouts: dict[str, dict[str, Any]] = dict(metadata.get("cache_layouts") or ())

        if not graph_inputs and self.physical_inputs and "shape" in metadata:
            # tiiny_ir Program/Stage graphs omit graph_inputs and expose one implicit input at arg0.
            self.logical_inputs: tuple[str, ...] = ("hidden",)
            self.input_specs: dict[str, dict[str, Any]] = {
                "hidden": {"shape": list(metadata["shape"]), "dtype": "float16"}
            }
        else:
            self.logical_inputs = tuple(name for name, _ in graph_inputs)
            self.input_specs = {name: dict(spec) for name, spec in graph_inputs}

        if not graph_results and self.physical_outputs:
            self.logical_outputs: tuple[str, ...] = tuple(
                "logits" if idx == 0 else f"output_{idx}" for idx in range(len(self.physical_outputs))
            )
        else:
            self.logical_outputs = tuple(graph_results)

        if len(self.physical_inputs) < len(self.logical_inputs):
            raise ValueError("ports metadata has fewer physical inputs than graph_inputs")
        if len(self.physical_outputs) < len(self.logical_outputs):
            raise ValueError("ports metadata has fewer physical outputs than graph_results")

        self.input_map: dict[str, str] = dict(zip(self.logical_inputs, self.physical_inputs))
        self.output_map: dict[str, str] = dict(zip(self.logical_outputs, self.physical_outputs))

        cache_ports: list[tuple[str, str, dict[str, Any]]] = []
        shared_input_bindings: dict[str, list[str]] = {}
        state_out_roles = {m.group(1) for out in self.logical_outputs if (m := _STATE_RESULT_RE.match(out)) is not None}
        cursor = len(self.logical_inputs)
        top_layer_ports = metadata.get("layer_ports") or ()
        top_layer_width = metadata.get("layer_width")
        top_capacity = 0 if top_layer_width == 0 or not top_layer_ports else int(metadata.get("capacity", 0) or 0)
        groups = [
            {
                "capacity": top_capacity,
                "layer_ports": top_layer_ports,
                "shared_ports": metadata.get("shared_ports") or (),
            },
            *(metadata.get("stages") or ()),
        ]
        for group in groups:
            layer_ports = list(group.get("layer_ports") or ())
            shared_ports = list(group.get("shared_ports") or ())
            capacity = int(group.get("capacity", 0) or 0)
            for _ in range(capacity if layer_ports else 0):
                for logical_name, spec in layer_ports:
                    if cursor < len(self.physical_inputs):
                        cache_ports.append((str(logical_name), self.physical_inputs[cursor], dict(spec)))
                        cursor += 1
            for logical_name, spec in shared_ports:
                if cursor < len(self.physical_inputs):
                    phys_name = self.physical_inputs[cursor]
                    name_str = str(logical_name)
                    spec_dict = dict(spec)
                    is_state_cache = (
                        phys_name in self.cache_layouts
                        or spec_dict.get("role") is not None
                        or name_str in state_out_roles
                        or name_str.removesuffix("_state") in state_out_roles
                    )
                    if is_state_cache:
                        cache_ports.append((name_str, phys_name, spec_dict))
                    else:
                        shared_input_bindings.setdefault(name_str, []).append(phys_name)
                    cursor += 1

        self.cache_ports: tuple[tuple[str, str, dict[str, Any]], ...] = tuple(cache_ports)
        self.shared_input_map: dict[str, tuple[str, ...]] = {k: tuple(v) for k, v in shared_input_bindings.items()}
        self.shared_input_names: tuple[str, ...] = tuple(shared_input_bindings.keys())
        self.positional_inputs: tuple[str, ...] = self.logical_inputs + tuple(
            n for n in self.shared_input_names if n not in self.input_map
        )
        for name, phys_tuple in self.shared_input_map.items():
            self.input_map.setdefault(name, phys_tuple[0])
        self.scratch_ports: tuple[str, ...] = tuple(self.physical_inputs[cursor:])
        self.state_output_pairs: tuple[tuple[str, str], ...] = self._pair_state_outputs()

    def _pair_state_outputs(self) -> tuple[tuple[str, str], ...]:
        """Pair logical state results (e.g. ``conv_0``, ``state_0``) with input cache ports."""
        by_role: dict[str, list[str]] = {}
        for role, phys_name, _ in self.cache_ports:
            by_role.setdefault(role, []).append(phys_name)

        role_cursors: dict[str, int] = {}
        pairs: list[tuple[str, str]] = []
        for logical_out in self.logical_outputs:
            match = _STATE_RESULT_RE.match(logical_out)
            if match is None:
                continue
            role = match.group(1)
            candidates = by_role.get(role) or by_role.get(f"{role}_state") or ()
            idx = role_cursors.get(role, 0)
            if idx < len(candidates):
                pairs.append((candidates[idx], self.output_map[logical_out]))
                role_cursors[role] = idx + 1
        return tuple(pairs)

    @classmethod
    def from_file(cls, path: str | Path) -> "PortMap":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def resolve_input(self, name: str) -> str:
        return self.input_map.get(name, name)

    def resolve_output(self, name: str) -> str:
        return self.output_map.get(name, name)


class HmSession:
    """Convert host tensors for one TCIM graph and read its outputs back."""

    def __init__(self, model: Any):
        self.model = model
        self._input_names = [self.model.get_input_name(i) for i in range(self.model.get_num_inputs())]
        self._output_names = [self.model.get_output_name(i) for i in range(self.model.get_num_outputs())]

    @property
    def input_names(self) -> tuple[str, ...]:
        return tuple(self._input_names)

    @property
    def output_names(self) -> tuple[str, ...]:
        return tuple(self._output_names)

    def has_input(self, name: str) -> bool:
        return name in self._input_names

    def has_output(self, name: str) -> bool:
        return name in self._output_names

    def input_shape(self, name: str) -> tuple[int, ...]:
        if name in self._input_names:
            return tuple(self.model.get_input_info(name).shape)
        raise KeyError(f"Unknown HMM input {name!r}; available={self._input_names}")

    def input_dtype(self, name: str) -> np.dtype:
        if name in self._input_names:
            return np.dtype(self.model.get_input_info(name).dtype)
        raise KeyError(f"Unknown HMM input {name!r}; available={self._input_names}")

    def output_shape(self, name: str) -> tuple[int, ...]:
        if name in self._output_names:
            return tuple(self.model.get_output_info(name).shape)
        raise KeyError(f"Unknown HMM output {name!r}; available={self._output_names}")

    def output_dtype(self, name: str) -> np.dtype:
        if name in self._output_names:
            return np.dtype(self.model.get_output_info(name).dtype)
        raise KeyError(f"Unknown HMM output {name!r}; available={self._output_names}")

    def require_inputs(self, names: Sequence[str]) -> None:
        missing = [name for name in names if not self.has_input(name)]
        if missing:
            raise RuntimeError(f"HMM is missing inputs {missing}; available={self._input_names}")

    def require_outputs(self, names: Sequence[str]) -> None:
        missing = [name for name in names if not self.has_output(name)]
        if missing:
            raise RuntimeError(f"HMM is missing outputs {missing}; available={self._output_names}")

    def set_input(self, name: str, value: Any) -> None:
        self.model.set_input(name, _as_contiguous_numpy(value))

    def set_runtime_input(self, name: str, value: Any) -> None:
        """Bind a pre-allocated device input buffer."""
        if hasattr(self.model, "set_dev_input"):
            self.model.set_dev_input(name, value)
        else:
            self.model.set_input(name, value)

    def run_named(self, inputs: Mapping[str, Any]) -> dict[str, Any]:
        for name, value in inputs.items():
            self.set_input(name, value)
        self.model.run()
        self.model.sync()
        return {name: self.output(name) for name in self._output_names}

    def output(self, name: str):
        import torch

        return torch.tensor(self.model.get_output(name).numpy())

    def forward_async(self, inputs: Sequence[Any]):
        assert self.model.get_num_inputs() >= len(inputs)
        for index, input_data in enumerate(inputs):
            self.model.set_input(self.get_input_name(index), _as_contiguous_numpy(input_data))
        self.model.run()

    def sync(self):
        self.model.sync()

    def forward(self, inputs: Sequence[Any] | Mapping[str, Any]) -> list[Any]:
        if isinstance(inputs, Mapping):
            outputs = self.run_named(inputs)
            return [outputs[name] for name in self._output_names]
        self.forward_async(inputs)
        self.sync()
        return [self.get_output(i) for i in range(self.get_num_outputs())]

    def get_num_inputs(self) -> int:
        return self.model.get_num_inputs()

    def get_num_outputs(self) -> int:
        return self.model.get_num_outputs()

    def get_input_name(self, idx: int) -> str:
        return self._input_names[idx]

    def get_output_name(self, idx: int) -> str:
        return self._output_names[idx]

    def get_input_info(self, idx: int):
        return self.model.get_input_info(self.get_input_name(idx))

    def get_output_info(self, idx: int):
        return self.model.get_output_info(self.get_output_name(idx))

    def get_input_shape(self, idx: int):
        return self.get_input_info(idx).shape

    def get_output(self, idx: int):
        return self.output(self.get_output_name(idx))


class CraftSession(HmSession):
    """Named logical-port session backed by a Craft ``*.ports.json`` descriptor."""

    def __init__(self, model: Any, port_map: PortMap):
        super().__init__(model)
        self.port_map = port_map
        for phys_name in self.port_map.scratch_ports:
            info = self.model.get_input_info(phys_name)
            self.model.set_input(phys_name, np.zeros(tuple(info.shape), dtype=np.dtype(info.dtype)))
        # Shared scalar inputs (e.g. valid/current) fan out to one device input per stage.
        # Alias them to one device buffer so each update is a single copy instead of a loop over stages.
        self._shared_input_heads: dict[str, str] = {}
        if hasattr(self.model, "set_dev_input") and hasattr(self.model, "get_dev_input"):
            for name, phys_names in self.port_map.shared_input_map.items():
                if len(phys_names) <= 1:
                    continue
                head = phys_names[0]
                info = self.model.get_input_info(head)
                buf = np.zeros(tuple(info.shape), dtype=np.dtype(info.dtype))
                self.model.set_input(head, buf)
                dev = self.model.get_dev_input(head)
                for other in phys_names[1:]:
                    self.model.set_dev_input(other, dev)
                self._shared_input_heads[name] = head

    @property
    def logical_input_names(self) -> tuple[str, ...]:
        return self.port_map.logical_inputs

    @property
    def logical_output_names(self) -> tuple[str, ...]:
        return self.port_map.logical_outputs

    @property
    def cache_names(self) -> tuple[str, ...]:
        return tuple(phys for _, phys, _ in self.port_map.cache_ports)

    def has_input(self, name: str) -> bool:
        return name in self.port_map.input_map or super().has_input(name)

    def has_output(self, name: str) -> bool:
        return name in self.port_map.output_map or super().has_output(name)

    def input_shape(self, name: str) -> tuple[int, ...]:
        return super().input_shape(self.port_map.resolve_input(name))

    def input_dtype(self, name: str) -> np.dtype:
        return super().input_dtype(self.port_map.resolve_input(name))

    def output_shape(self, name: str) -> tuple[int, ...]:
        return super().output_shape(self.port_map.resolve_output(name))

    def output_dtype(self, name: str) -> np.dtype:
        return super().output_dtype(self.port_map.resolve_output(name))

    def set_input(self, name: str, value: Any) -> None:
        if name in self.port_map.shared_input_map:
            arr = _as_contiguous_numpy(value)
            head = self._shared_input_heads.get(name)
            if head is not None:
                self.model.set_input(head, arr)
                return
            for phys_name in self.port_map.shared_input_map[name]:
                self.model.set_input(phys_name, arr)
            return
        super().set_input(self.port_map.resolve_input(name), value)

    def set_runtime_input(self, name: str, value: Any) -> None:
        super().set_runtime_input(self.port_map.resolve_input(name), value)

    def output(self, name: str):
        return super().output(self.port_map.resolve_output(name))

    def run_named(self, inputs: Mapping[str, Any]) -> dict[str, Any]:
        for name, value in inputs.items():
            self.set_input(name, value)
        self.model.run()
        self.model.sync()
        return {logical: self.output(logical) for logical in self.port_map.logical_outputs}

    def forward(self, inputs: Sequence[Any] | Mapping[str, Any]) -> list[Any]:
        if isinstance(inputs, Mapping):
            outputs = self.run_named(inputs)
            return [outputs[name] for name in self.port_map.logical_outputs]
        if (self.port_map.shared_input_map or self.port_map.logical_inputs) and len(inputs) <= len(
            self.port_map.positional_inputs
        ):
            for logical_name, value in zip(self.port_map.positional_inputs, inputs):
                self.set_input(logical_name, value)
            self.model.run()
            self.model.sync()
            return [self.output(name) for name in self.port_map.logical_outputs]
        return super().forward(inputs)

    def reset_caches(self) -> None:
        """Zero all layer and shared state buffers for a clean request."""
        zero_cache: dict[tuple[tuple[int, ...], np.dtype], np.ndarray] = {}
        for _, phys_name, _ in self.port_map.cache_ports:
            info = self.model.get_input_info(phys_name)
            shape = tuple(info.shape)
            dtype = np.dtype(info.dtype)
            buf = zero_cache.get((shape, dtype))
            if buf is None:
                buf = np.zeros(shape, dtype=dtype)
                zero_cache[(shape, dtype)] = buf
            self.model.set_input(phys_name, buf)
        self._bind_state_outputs()

    def _bind_state_outputs(self) -> None:
        if not hasattr(self.model, "set_dev_output"):
            return
        for phys_in, phys_out in self.port_map.state_output_pairs:
            self.model.set_dev_output(phys_out, self.model.get_dev_input(phys_in))

    def bind_shared_caches(self, other: "CraftSession") -> None:
        """Share KV caches and rotate in-place recurrent state outputs with ``other``."""
        if len(self.port_map.cache_ports) != len(other.port_map.cache_ports):
            raise ValueError("Cannot bind Craft sessions with different cache port counts")
        self._bind_state_outputs()
        for (_, src_phys, _), (_, dst_phys, _) in zip(self.port_map.cache_ports, other.port_map.cache_ports):
            buf = self.model.get_dev_input(src_phys)
            if hasattr(other.model, "set_dev_input"):
                other.model.set_dev_input(dst_phys, buf)
            else:
                other.model.set_input(dst_phys, buf)
        if hasattr(other.model, "set_dev_output"):
            dst_map = {phys_in: phys_out for phys_in, phys_out in other.port_map.state_output_pairs}
            for (_, src_phys, _), (_, dst_phys, _) in zip(self.port_map.cache_ports, other.port_map.cache_ports):
                if dst_phys in dst_map:
                    other.model.set_dev_output(dst_map[dst_phys], self.model.get_dev_input(src_phys))


def load_session(
    hmm_path: str | Path,
    weight_manager: Any,
    *,
    ports_path: str | Path | None = None,
    dummy_inputs: Sequence[str] = (),
    dummy_all_caches: bool = False,
    tcim: Any | None = None,
) -> HmSession:
    """Load either an ONNX ``HmSession`` or a Craft ``CraftSession`` when ``ports_path`` is set."""
    tcim = load_tcim() if tcim is None else tcim
    port_map = PortMap.from_file(ports_path) if ports_path is not None else None
    selected_dummies = list(dummy_inputs)
    if dummy_all_caches and not selected_dummies and port_map is not None:
        selected_dummies = [phys for _, phys, _ in port_map.cache_ports]
    option = tcim.runtime.Option(weight_manager)
    if selected_dummies:
        option.set_dummy_tensors(selected_dummies)
    model = tcim.runtime.load(str(hmm_path), option=option)
    if port_map is not None:
        return CraftSession(model, port_map)
    return HmSession(model)
