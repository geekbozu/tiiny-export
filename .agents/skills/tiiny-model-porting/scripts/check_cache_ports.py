#!/usr/bin/env python3
"""Compare cache-port ABI across two or more Craft ports JSON files.

Usage:
    python3 check_cache_ports.py <reference.ports.json> <other.ports.json> [...]

Checks cache role sets, spec shape/dtype/packing/axis, and physical cache
layouts (shape/dtype/encoding/pack_axis/strides/blocks/byte_size). Exits
nonzero and prints mismatches when prefill/decode cache ABIs disagree.

Ports JSON alone is not sufficient: compiler passes can rewrite actual HMM
physical dtypes. Also compare `readhmm --input/--output --all` across bucket
HMMs before deploying.

Stdlib only; intended for use before deploying paired bucket HMMs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


def _cache_entries(meta: dict[str, Any]) -> list[dict[str, Any]]:
    inputs = list(meta.get("inputs") or ())
    graph_inputs = list(meta.get("graph_inputs") or ())
    layouts = dict(meta.get("cache_layouts") or {})
    graph_results = list(meta.get("graph_results") or ())
    state_names = {
        name.split("_", 1)[0]
        for name in graph_results
        if name.startswith(("conv_", "conv_x", "conv_bc", "state_"))
    }
    entries: list[dict[str, Any]] = []
    cursor = len(graph_inputs)
    groups = [
        {
            "capacity": meta.get("capacity", 0) or 0,
            "layer_ports": meta.get("layer_ports") or (),
            "shared_ports": meta.get("shared_ports") or (),
        },
        *(meta.get("stages") or ()),
    ]
    for group in groups:
        layer_ports = list(group.get("layer_ports") or ())
        shared_ports = list(group.get("shared_ports") or ())
        capacity = int(group.get("capacity", 0) or 0)
        for _ in range(capacity if layer_ports else 0):
            for logical, spec in layer_ports:
                if cursor >= len(inputs):
                    raise ValueError("ports metadata has too few physical inputs")
                phys = inputs[cursor]
                cursor += 1
                entries.append(
                    {
                        "role": str(logical),
                        "physical": phys,
                        "spec": dict(spec),
                        "layout": dict(layouts.get(phys, {})),
                    }
                )
        for logical, spec in shared_ports:
            if cursor >= len(inputs):
                raise ValueError("ports metadata has too few physical inputs")
            phys = inputs[cursor]
            cursor += 1
            spec_dict = dict(spec)
            name = str(logical)
            is_cache = (
                phys in layouts
                or spec_dict.get("role") is not None
                or name in state_names
                or name.removesuffix("_state") in state_names
            )
            if is_cache:
                entries.append(
                    {
                        "role": name,
                        "physical": phys,
                        "spec": spec_dict,
                        "layout": dict(layouts.get(phys, {})),
                    }
                )
    return entries


def _canonical(entry: dict[str, Any]) -> dict[str, Any]:
    spec = entry["spec"]
    layout = entry["layout"]
    return {
        "role": entry["role"],
        "spec_shape": spec.get("shape"),
        "spec_dtype": spec.get("dtype"),
        "spec_packing": spec.get("packing"),
        "spec_role": spec.get("role"),
        "layout_shape": layout.get("shape"),
        "layout_dtype": layout.get("dtype"),
        "layout_encoding": layout.get("encoding"),
        "layout_pack_axis": layout.get("pack_axis"),
        "layout_strides": layout.get("strides"),
        "layout_blocks": layout.get("blocks"),
        "layout_byte_size": layout.get("byte_size"),
    }


def compare(reference: Path, other: Path) -> list[str]:
    ref_meta = json.loads(reference.read_text(encoding="utf-8"))
    oth_meta = json.loads(other.read_text(encoding="utf-8"))
    ref_entries = _cache_entries(ref_meta)
    oth_entries = _cache_entries(oth_meta)
    errs: list[str] = []
    if len(ref_entries) != len(oth_entries):
        errs.append(
            f"{other}: cache port count {len(oth_entries)} != {len(ref_entries)}"
        )
        return errs
    for idx, (ref, oth) in enumerate(zip(ref_entries, oth_entries, strict=True)):
        ref_c = _canonical(ref)
        oth_c = _canonical(oth)
        for key, ref_val in ref_c.items():
            oth_val = oth_c[key]
            if ref_val != oth_val:
                errs.append(
                    f"{other} cache[{idx}] ({ref['role']} vs {oth['role']}): "
                    f"{key} {oth_val!r} != {ref_val!r}"
                )
    return errs


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print(
            "usage: check_cache_ports.py <reference.ports.json> <other.ports.json> [...]",
            file=sys.stderr,
        )
        return 2
    reference = Path(argv[1])
    failures: list[str] = []
    for item in argv[2:]:
        other = Path(item)
        try:
            failures.extend(compare(reference, other))
        except Exception as exc:  # noqa: BLE001 - report malformed inputs clearly
            failures.append(f"{other}: {type(exc).__name__}: {exc}")
    if failures:
        for err in failures:
            print(f"FAIL: {err}")
        return 1
    print(f"PASS: {len(argv) - 2} port file(s) match cache ABI of {reference}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
