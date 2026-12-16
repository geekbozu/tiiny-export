"""Run one exported probe package on the XH2 device and print JSON timings.

Usage on the device:
    PYTHONPATH=$HOME/tiiny_example \
    LD_LIBRARY_PATH=$HOME/venv/lib/python3.12/site-packages/tcim_lite/lib \
    $HOME/venv/bin/python bench_probe.py /path/to/pkg [reps]
"""

from __future__ import annotations

import glob
import json
import sys
import time

import numpy as np
try:
    import tiiny_runtime as tcim
    BACKEND = "tiiny_runtime"
except ImportError:
    import tcim_lite as tcim
    BACKEND = "tcim_lite"


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: bench_probe.py <pkg_dir> [reps]")
    pkgdir = sys.argv[1].rstrip("/")
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 60

    manager = tcim.runtime.WeightManager(0)
    package = tcim.runtime.WeightPackage(pkgdir + "/weights.bin.json")
    package.install(manager)
    hmm = glob.glob(pkgdir + "/*_graph.strip.hmm")[0]
    model = tcim.runtime.load(hmm, option=tcim.runtime.Option(manager))

    inp = model.get_input_name(0)
    info = model.get_input_info(inp)
    shape = tuple(info.shape)
    dtype = np.dtype(info.dtype)
    model.set_input(inp, np.zeros(shape, dtype=dtype))

    for _ in range(3):
        model.run()
        model.sync()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        model.run()
        model.sync()
        times.append((time.perf_counter() - t0) * 1e3)
    times.sort()
    print(json.dumps({
        "backend": BACKEND,
        "pkg": pkgdir,
        "input": inp,
        "shape": list(shape),
        "dtype": str(dtype),
        "n": len(times),
        "min_ms": times[0],
        "med_ms": times[len(times) // 2],
        "mean_ms": sum(times) / len(times),
        "max_ms": times[-1],
    }))


if __name__ == "__main__":
    main()
