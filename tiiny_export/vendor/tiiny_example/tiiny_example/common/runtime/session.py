from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from functools import cache
from typing import Any

import numpy as np
import torch


@cache
def _torch_dtype(dtype: str) -> torch.dtype:
    return torch.from_numpy(np.empty((), dtype=np.dtype(dtype))).dtype


class HmSession:
    """Convert host tensors for one HMM graph and read its outputs back."""

    def __init__(self, model: Any):
        self.model = model
        self.required_inputs: tuple[str, ...] | None = None
        self.check_finite = False
        self.kernel_seconds = 0.0
        self._input_specs: dict[str, tuple[tuple[int, ...], torch.dtype]] = {}
        self._state_pairs: dict[str, str] = {}
        self._last_state: dict[str, Any] = {}
        self._in_flight = False
        self._initial_outputs: dict[str, Any] = {}
        self._initial_inputs: dict[str, Any] = {}
        self._state_consumers: dict[HmSession, dict[str, str]] = {}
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

    def _input_spec(self, name: str) -> tuple[tuple[int, ...], torch.dtype]:
        if name not in self._input_specs:
            if name not in self._input_names:
                raise KeyError(f"Unknown HMM input {name!r}; available={self._input_names}")
            info = self.model.get_input_info(name)
            self._input_specs[name] = (tuple(info.shape), _torch_dtype(str(info.dtype)))
        return self._input_specs[name]

    def input_shape(self, name: str) -> tuple[int, ...]:
        return self._input_spec(name)[0]

    def input_dtype(self, name: str) -> torch.dtype:
        return self._input_spec(name)[1]

    def output_shape(self, name: str) -> tuple[int, ...]:
        if name in self._output_names:
            return tuple(self.model.get_output_info(name).shape)
        raise KeyError(f"Unknown HMM output {name!r}; available={self._output_names}")

    def output_dtype(self, name: str) -> torch.dtype:
        if name in self._output_names:
            return _torch_dtype(str(self.model.get_output_info(name).dtype))
        raise KeyError(f"Unknown HMM output {name!r}; available={self._output_names}")

    def require_inputs(self, names: Sequence[str]) -> None:
        missing = [name for name in names if not self.has_input(name)]
        if missing:
            raise RuntimeError(f"HMM is missing inputs {missing}; available={self._input_names}")

    def require_outputs(self, names: Sequence[str]) -> None:
        missing = [name for name in names if not self.has_output(name)]
        if missing:
            raise RuntimeError(f"HMM is missing outputs {missing}; available={self._output_names}")

    def _host_array(self, name: str, value: torch.Tensor, *, sliced: bool = False) -> np.ndarray:
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"{name} requires a torch.Tensor, got {type(value).__name__}")
        shape, dtype = self._input_spec(name)
        if not sliced and self.required_inputs is not None and tuple(value.shape) != shape:
            raise ValueError(f"{name} shape {tuple(value.shape)}, expected {shape}")
        value = value.detach().to(device="cpu", dtype=dtype).contiguous()
        if self.check_finite and not torch.isfinite(value).all():
            raise FloatingPointError(f"Nonfinite {name} input")
        return value.numpy()

    def set_input(self, name: str, value: torch.Tensor) -> None:
        self.model.set_input(name, self._host_array(name, value))

    def zero_input(self, name: str) -> None:
        """Zero a device input buffer directly on the NPU (fast 4 MiB kernel + fallback)."""
        self.model.zero_input(name)

    def copy_input_slice(self, name: str, axis: int, src_offset: int, dst_offset: int, length: int) -> None:
        """Copy a contiguous slice within a device input buffer on-device (NPU fast D2D copy)."""
        self.model.copy_input_slice(name, axis, src_offset, dst_offset, length)

    def set_input_slice(self, name: str, axis: int, offset: int, value: torch.Tensor) -> None:
        """Upload only a contiguous slice along ``axis`` into a device input buffer."""
        self.model.set_input_slice(name, axis, offset, self._host_array(name, value, sliced=True))

    def get_output_slice(self, name: str, axis: int, offset: int, length: int) -> torch.Tensor:
        """Download only a contiguous slice along ``axis`` from a device output buffer."""
        return torch.from_numpy(self.model.get_output_slice(name, axis, offset, length))

    def set_runtime_input(self, name: str, value: Any) -> None:
        """Bind a pre-allocated device input buffer."""
        self.model.set_dev_input(name, value)

    def run_named(
        self,
        inputs: Mapping[str, torch.Tensor],
        *,
        outputs: Sequence[str] | None = None,
    ) -> dict[str, torch.Tensor]:
        selected = self._output_names if outputs is None else outputs
        self.require_outputs(selected)
        if self.required_inputs is not None:
            missing = set(self.required_inputs) - inputs.keys()
            if missing:
                raise ValueError(f"Missing graph inputs {sorted(missing)}")
        for name, value in inputs.items():
            self.set_input(name, value)
        start = time.perf_counter()
        self.run()
        self.sync()
        self.kernel_seconds = time.perf_counter() - start
        return {name: self.output(name) for name in selected}

    def output(self, name: str) -> torch.Tensor:
        tensor = self._last_state.get(name)
        if tensor is None:
            tensor = self.model.get_output(name)
        # DeviceTensor.numpy() downloads into a fresh host allocation on each call.
        return torch.from_numpy(tensor.numpy())

    def close(self) -> None:
        if self.model is not None:
            self._last_state.clear()
            self._initial_outputs.clear()
            self._initial_inputs.clear()
            self._state_consumers.clear()
            self._state_pairs.clear()
            self.model.close()
            self.model = None

    def __enter__(self):
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def forward_async(self, inputs: Sequence[torch.Tensor]) -> None:
        if len(inputs) > self.get_num_inputs():
            raise ValueError(f"Too many inputs: {len(inputs)} for {self.input_names}")
        for index, input_data in enumerate(inputs):
            name = self.get_input_name(index)
            self.model.set_input(name, self._host_array(name, input_data))
        self.run()

    def configure_state(self, pairs: Mapping[str, str]) -> None:
        """Record recurrent ports whose next input is produced by the preceding run."""
        for name, output in pairs.items():
            src = self.model.get_input_info(name)
            dst = self.model.get_output_info(output)
            if (tuple(src.shape), src.dtype, src.mem_size, src.format) != (
                tuple(dst.shape),
                dst.dtype,
                dst.mem_size,
                dst.format,
            ):
                raise ValueError(f"Incompatible recurrent state layouts: {name}, {output}")
            self._initial_outputs[output] = self.model.get_dev_output(output)
            self._initial_inputs[name] = self.model.get_dev_input(name)
        self._state_pairs = dict(pairs)

    def reset_state(self) -> None:
        """Zero recurrent state buffers and restore initial output bindings."""
        for output, buffer in self._initial_outputs.items():
            self.model.set_dev_output(output, buffer)
        for name, buffer in self._initial_inputs.items():
            self.model.set_dev_input(name, buffer)
        self._last_state.clear()
        for name in self._state_pairs:
            self.model.zero_input(name)

    def share_caches(self, other: HmSession, names: Sequence[str]) -> None:
        self.require_inputs(names)
        other.require_inputs(names)
        self.share_inputs(other, [(name, name) for name in names])

    def share_inputs(self, other: HmSession, bindings: Sequence[tuple[str, str]]) -> None:
        # A prior decode may have rotated a prefill buffer into its output slot.
        for output, buffer in other._initial_outputs.items():
            other.model.set_dev_output(output, buffer)
        for source, target in bindings:
            other.set_runtime_input(target, self.model.get_dev_input(source))
        rotating = {src: dst for src, dst in bindings if src in self._state_pairs}
        if rotating:
            self._state_consumers[other] = rotating

    def run(self) -> None:
        self.model.run()
        self._in_flight = True

    def sync(self) -> None:
        self.model.sync()
        if not self._in_flight:
            return
        self._in_flight = False
        # The runtime forbids overlapping graph inputs and outputs. Rotate device
        # buffers after completion, before the next chunk or the first decode.
        for name, output in self._state_pairs.items():
            previous = self.model.get_dev_input(name)
            current = self.model.get_dev_output(output)
            self._last_state[output] = current
            self.model.set_dev_input(name, current)
            self.model.set_dev_output(output, previous)
            for consumer, bindings in self._state_consumers.items():
                if name in bindings and consumer.model is not None:
                    consumer.model.set_dev_input(bindings[name], current)

    def forward(
        self,
        inputs: Sequence[torch.Tensor] | Mapping[str, torch.Tensor],
        *,
        outputs: Sequence[str] | None = None,
    ) -> list[torch.Tensor]:
        selected = self._output_names if outputs is None else outputs
        if isinstance(inputs, Mapping):
            result = self.run_named(inputs, outputs=selected)
            return [result[name] for name in selected]
        self.forward_async(inputs)
        self.sync()
        return [self.output(name) for name in selected]

    def get_num_inputs(self) -> int:
        return self.model.get_num_inputs()

    def get_num_outputs(self) -> int:
        return self.model.get_num_outputs()

    def get_input_name(self, idx: int) -> str:
        return self._input_names[idx]

    def get_output_name(self, idx: int) -> str:
        return self._output_names[idx]

    def get_input_shape(self, idx: int) -> tuple[int, ...]:
        return self.input_shape(self.get_input_name(idx))

    def get_output(self, idx: int) -> torch.Tensor:
        return self.output(self.get_output_name(idx))
