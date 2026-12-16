# Measured results (XH2 device, 2 cores, 3072x3072 chains)

All times are wall-clock `run()` + `sync()` from `bench_probe.py`, synthetic SSFP4
constants, 30-60 repetitions per point. Device clock/thermal noise is ~10-20%, so use
the relative comparisons and the large effects.

## 1. Load-only vs full (`ops=4`, `M=1`, distinct packed-W4 weights)

| Variant | Median | Min |
|---|---:|---:|
| Full `PipelinedTe` | 0.599 ms | 0.566 ms |
| Load-only (TE `tensor_cmd` + completion syncs stripped) | 0.571 ms | 0.482 ms |
| Full, independent rerun | 0.645 ms | 0.559 ms |

Load-only is within ~5% of full (noise). TE compute is hidden behind the load path.

## 2. Linear scaling and source reuse (load-only, `M=1`)

| Variant | Median | Incremental per linear |
|---|---:|---:|
| 4 ops, distinct weights | 0.571 ms | — |
| 8 ops, distinct weights | 0.869 ms | 0.0747 ms |
| 4 ops, shared physical weight constant | 0.642-0.724 ms | no gain vs distinct |
| 4 ops, W8 storage (`pack_low_bits=False`, 2x source, same destination) | 0.657-0.762 ms | +12-18% |

`0.0747 ms/linear` with ~5.2 MB packed source and ~9.4 MB expanded destination means
~69 GB/s packed source and ~126 GB/s expanded destination (~64 expanded B/cycle/core).
Launch/preamble intercept is ~0.27 ms. Sharing one weight constant does not make it
faster; doubling source bytes at fixed destination costs far less than 2x.

## 3. M sweep (full 4-linear chain, distinct weights)

| M | Min | Median |
|---:|---:|---:|
| 1 | 0.566 ms | 0.599 ms |
| 8 | 0.591 ms | 0.720 ms |
| 64 | 0.662 ms | 0.679 ms |
| 256 | 1.051 ms | 1.161 ms |
| 512 | 1.587 ms | 1.707 ms |

64x more tensor work from M=1 to M=64 adds only ~17% to the chain; the knee is between
M=64 and M=256. The s8 verify bucket is in the flat weight-fill region.

## 4. Custom HDPL SM DMA (`primitive_xh2_moe_loop_load`, both cores, 8 tiles)

| Chunk | Source pattern | Total copied | Median |
|---:|---|---:|---:|
| 16 KiB | 16 KiB reused | 256 MiB | 4.49 ms (~60 GB/s) |
| 16 KiB | 4 MiB streamed | 256 MiB | 4.40 ms (~61 GB/s) |
| 32 KiB | 4 MiB streamed | 256 MiB | 3.46 ms (~78 GB/s) |

Same time for reused vs streamed source. This generic DMA path is slower than the
`PipelinedTe` W4->W8 load engine (~126 GB/s expanded) and appears issue-limited; it
does not demonstrate a faster raw SM write port.

## Interpretation

The wall is the destination side of the `PipelinedTe` weight load path. Timing cannot
distinguish the literal WB/SM write port from the load engine dequant output queue or a
shared fill pipeline. Hardware counters are not exposed through Craft
(`enable_profile` / `analyze_ddr_bandwidth_usage` fails with `unexpected block port count`),
so vendor confirmation is needed for the exact port/queue width and for a native
packed-W4 destination path.
