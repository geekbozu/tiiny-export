"""Streaming-friendly checkpoint primitives for NemoChonk."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt


_FP4_E2M1_VALUES = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)
_TORCH_PAIR_TABLE = None


def _torch_pair_table():
    global _TORCH_PAIR_TABLE
    if _TORCH_PAIR_TABLE is None:
        import torch

        table = np.empty((256, 2), dtype=np.float32)
        for byte in range(256):
            table[byte, 0] = _FP4_E2M1_VALUES[byte & 0x0F]
            table[byte, 1] = _FP4_E2M1_VALUES[byte >> 4]
        _TORCH_PAIR_TABLE = torch.from_numpy(table)
    return _TORCH_PAIR_TABLE


def dequantize_mxfp4(
    packed: npt.ArrayLike,
    scales: npt.ArrayLike,
    *,
    out_dtype: npt.DTypeLike = np.float32,
) -> np.ndarray:
    """Decode low-nibble-first FP4 E2M1 values with one E8M0 scale per 32 values."""
    packed_array = np.asarray(packed)
    scale_array = np.asarray(scales)
    if packed_array.dtype != np.uint8 or scale_array.dtype != np.uint8:
        raise TypeError("MXFP4 packed values and E8M0 scales must both be uint8")
    if packed_array.ndim == 0 or packed_array.shape[-1] == 0 or packed_array.shape[-1] % 16:
        raise ValueError("MXFP4's packed last dimension must be a nonzero multiple of 16 bytes")

    columns = packed_array.shape[-1] * 2
    expected_scale_shape = (*packed_array.shape[:-1], columns // 32)
    if scale_array.shape != expected_scale_shape:
        raise ValueError(f"MXFP4 scale shape must be {expected_scale_shape}, got {scale_array.shape}")
    if np.any(scale_array == 255):
        raise ValueError("MXFP4 E8M0 scale 255 encodes NaN and is not a valid weight scale")
    torch_dtype = None
    dtype = np.dtype(out_dtype)
    if not np.issubdtype(dtype, np.floating):
        raise TypeError("MXFP4 output dtype must be floating point")

    import torch

    torch_dtype = torch.from_numpy(np.empty((), dtype=dtype)).dtype
    packed_t = torch.from_numpy(np.array(packed_array, dtype=np.uint8, order="C", copy=True)).long()
    values = _torch_pair_table()[packed_t].reshape(*scale_array.shape, 32)
    scale_f32 = (scale_array.astype(np.uint32) << 23).view(np.float32)
    scale_t = torch.from_numpy(np.ascontiguousarray(scale_f32)).to(torch.float32)
    result = (values * scale_t.unsqueeze(-1)).to(torch_dtype).numpy()
    return np.ascontiguousarray(result.reshape(*packed_array.shape[:-1], columns))
