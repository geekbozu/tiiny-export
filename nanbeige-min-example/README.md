# Nanbeige 4.3-3B minimum XH2 bandwidth example

Minimal reproducer for the Nanbeige 4.3-3B decode bottleneck on XH2. It assumes the
`tiiny-export` repo (and the usual `/opt/venv` + `tiiny_ir` / `tiiny_craft` environment)
already exists; it contains no model weights and no copy of the repo or vendor tree.

This folder is only the bandwidth probe / reproducer, not the Nanbeige model pipeline.
The canonical model package, exporter pipeline and runtime+server entry points are
documented in `docs/models/llm/nanbeige.md` on the `nanbeige-upstream` branch (`nanbeige43-3b-256k` + DFlash2 runtime).

It builds small standalone HMM packages with the same 3072x3072 SSFP4 `PipelinedTe`
geometry as one Nanbeige projection, so the compiler/device team can reproduce the
load-engine ceiling without downloading the model.

## What it is demonstrating

Nanbeige 4.3-3B is a looped 22-physical-layer model (`num_loops=2` -> 44 logical layers),
hidden size 3072, GQA 48/8 heads x 128, vocab 166144. Its target is exported as SSFP4
(packed W4 in GM) and runs through `PipelinedTe`. The load engine expands W4 to int8
into WB/SM (`load_cmd{dequan_en=true, dequant_precision=4}`).

For one 3072x3072 linear, the device shows:

- ~0.070-0.075 ms per linear incrementally across a 2-core chain
- ~5.17 MB packed int4 source per linear -> ~65-70 GB/s source
- ~9.44 MB expanded int8 destination per linear -> ~125-150 GB/s destination
- stripping TE compute leaves ~95% of the time (compute is hidden)
- repeating the same weight address vs 4 distinct weights gives no speedup
- M=1 through M=64 on a 4-linear chain are nearly flat; compute only appears near M=256
- a custom HDPL `primitive_xh2_moe_loop_load` SM-DMA loop is slower (~61-78 GB/s)
- the literal WB/SM write port vs load-engine output queue is not distinguishable
  without hardware counters or vendor specs

For the full Nanbeige package this puts a ~26 ms/token floor on steady real prompts
(~3.6 GB packed / ~7.2 GB expanded per verify forward, ~2.25 accepted tokens/verify),
matching the measured 28-31 tok/s.

See [RESULTS.md](RESULTS.md) for the measured tables and vendor questions, and
[NANBEIGE.md](NANBEIGE.md) for the model-specific traffic math.

## Build a probe package (container)

From this directory, for example the baseline 4-linear packed-W4 chain:

```bash
PYTHONPATH=..:/opt/python /opt/venv/bin/python build_probe.py \
  --name int4 --ci 3072 --co 3072 --m 1 --ops 4
```

Useful variants:

```bash
# same graph with TE tensor_cmd and completion sync stripped (load-only)
PYTHONPATH=..:/opt/python /opt/venv/bin/python build_probe.py \
  --name load_only --ci 3072 --co 3072 --m 1 --ops 4 --load-only

# pre-expanded/W8-storage source at the same destination geometry
PYTHONPATH=..:/opt/python /opt/venv/bin/python build_probe.py \
  --name w8 --ci 3072 --co 3072 --m 1 --ops 4 --load-only --w8

# 4 ops all sharing one physical weight constant (source reuse)
PYTHONPATH=..:/opt/python /opt/venv/bin/python build_probe.py \
  --name shared --ci 3072 --co 3072 --m 1 --ops 4 --shared-weight

# incremental load-only slope: 8 ops instead of 4
PYTHONPATH=..:/opt/python /opt/venv/bin/python build_probe.py \
  --name ops8 --ci 3072 --co 3072 --m 1 --ops 8 --load-only
```

Packages and caches land in `out/<name>/` (ignored by git). Caches can be deleted after
copying `out/<name>/pkg` to the device.

## Run on the device

Copy `out/<name>/pkg` under the device work area (for example
`/data/tiiny-ops/nanbeige/probes/bw/<name>/`) and run on the device:

```bash
PYTHONPATH=$HOME/tiiny_example \
$HOME/venv/bin/python bench_probe.py \
  /data/tiiny-ops/nanbeige/probes/bw/int4/pkg 60
```

Upstream's `tiiny_runtime` needs no `LD_LIBRARY_PATH`; `bench_probe.py` auto-detects
`tiiny_runtime` and falls back to legacy `tcim_lite` (for old environments, add
`LD_LIBRARY_PATH=$HOME/venv/lib/python3.12/site-packages/tcim_lite/lib`). It prints one
JSON line with min/median/mean/max milliseconds after 3 warmup runs. Use 60 repetitions;
device clock/thermal noise is roughly 10-20%.

## Vendor questions this example supports

1. What is the XH2 load-engine output-port width into WB/SM while expanding W4 to int8,
   and what is the dequant queue depth? Our timing implies ~64 expanded B/cycle/core.
2. Can `PipelinedTe` get a native packed-int4 destination path (or a zero-point / int4
   WB operand) instead of expanding to int8 in WB/SM?
3. Why is `primitive_xh2_moe_loop_load` GM->SM DMA only ~61-78 GB/s with 16-32 KiB
   chunks in our probe? Is that scalar issue overhead or the engine limit?
4. Are there perf counters / a supported profile path that exposes per-port load-engine,
   WB write, and TE active cycles? Craft `enable_profile` / `analyze_ddr_bandwidth_usage`
   fails with `unexpected block port count` in the current wrapper.
