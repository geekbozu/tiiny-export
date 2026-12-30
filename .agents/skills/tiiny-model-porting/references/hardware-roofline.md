# XH2 hardware roofline and transfer rules

## Hard numbers

- Device memory bandwidth ~**150 GB/s**
- PCIe SoC↔NPU ~**6 GB/s**
- 1 MB host↔NPU copy ≈ **0.17 ms** each way
- 8 MB logits D2H ≈ **1.3 ms** plus serialization
- 252 MB state snapshot ≈ **42 ms** per direction

## Rules

- **Keep state on device.** Every per-token host round-trip breaks the
  pipeline; `D2H → Python → H2D` costs more than a 40-layer block.
- **Write amplification is bandwidth.** Materializing selected-KV tensors, full
  recurrent state snapshots, or large row expansions burns DDR bandwidth even
  when math is tiny.
- **Packed caches/weights win.** Bulk weights SSFP4/8; KV HMFP8 g32e8
  (K axis=3, V axis=2); avoid blanket FP16/W8/W5.
- **Wide ops beat M=1 loops.** XH2 vector lanes are 64-wide; M=8 MoE emits one
  wide `xh2.tensor_cmd`, M=1 emits four loop-wrapped commands.
- **SM is 4 MiB/tile** (32 banks ×128 KiB) with 64B blocks; layout/alignment
  determines whether ops stay in fast VP/TE paths or fall to RVV tails.
- **ASIC-first verdicts.** Use XH2 resident timing and Speed-Bench c1; never
  claim tok/s from 1-layer/4-layer or host-runner projections.
- **Measurement separation:** runner wall (host copies/Python) ≠ op execution;
  report resident medians.
