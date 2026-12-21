"""Materialize the cold routed-expert tail as a self-contained runtime asset."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from tiiny_export.exporters.llm.nemochonk.craft.layout import BLOCKS, MTP_PREFIX


def _moe_prefixes() -> list[str]:
    prefixes = [block.ffn_prefix for block in BLOCKS if block.ffn_kind == "moe" and block.ffn_prefix]
    prefixes.append(MTP_PREFIX)
    return prefixes


def materialize_overflow_asset(resolver, bundle_root: str | Path, resident: int = 448) -> dict[str, str]:
    """Write raw packed MXFP4 overflow expert tensors for CPU execution."""
    root = Path(bundle_root)
    root.mkdir(parents=True, exist_ok=True)
    filename = "overflow_experts.safetensors"
    target = root / filename
    tensors: dict[str, torch.Tensor] = {}
    for prefix in _moe_prefixes():
        for expert in range(resident, 512):
            base = f"{prefix}.experts.{expert}"
            for projection in ("w1", "w2"):
                for suffix in ("weight", "weight_scale"):
                    name = f"{base}.{projection}.{suffix}"
                    array = np.ascontiguousarray(resolver._read(name, cache=False))
                    tensors[name] = torch.from_numpy(array)
    save_file(tensors, str(target))
    return {filename: filename}
