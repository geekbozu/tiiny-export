# HMCC Generated C++ Command Forensics

HMCC compiles each Craft block to `output.cpp.split_cpp/*.cpp` partitions
containing device command streams. Inspect these before blaming Python, weights,
or runtime state.

## Command inventory across all partitions

```bash
for d in /tmp/cpp_1/blocks/*/output.cpp.split_cpp /tmp/cpp_8/blocks/*/output.cpp.split_cpp; do
  for c in xh2.load_cmd xh2.dma_sm2wb_cmd xh2.tensor_cmd xh2.sync_cmd; do
    printf '%s %s %s\n' "$d" "$c" "$(grep -oh "$c" "$d"/*.cpp | wc -l)"
  done
done
```

Qwen4 isolated MoE layer-0 (14 partitions) result:

| command | M=1 | M=8 | interpretation |
|---|---|---|---|
| `xh2.load_cmd` | 99 | 102 | weight traffic essentially unchanged |
| `xh2.dma_sm2wb_cmd` | 840 | 840 | identical SM→workspace DMA count |
| `xh2.tensor_cmd` | 93 | 87 | 8 narrow TE commands fuse into 1 wide |
| `xh2.sync_cmd` | 1682 | 1865 | M=8 adds cross-core syncs |

The wide `ft_in_d2_w=8` MoE command does **not** reduce weight loads; it packs
8 rows into one TE issue and adds syncs. So MoE is DDR-weight-bandwidth-bound
and hoisting weights across rows (device-loop or native batched MoE) is the
performance lever, not command fusion.

## MoE epilogue command diff

- M=1: 4 loop-wrapped `// line: 3978; xh2.tensor_cmd` with
  `cmdLogicalIter0..3 < 2`, `ft_in_d2_w=1`,
  `ft_in_d2_stride_in_bytes=0`, `ft_in_d3_h=32`,
  `ft_out_d2_stride_in_bytes=64`, `kernel_num_no_m1=8`.
- M=8: 1 wide `// line: 3982; xh2.tensor_cmd` with
  `ft_in_d2_w=8`, `ft_in_d2_stride_in_bytes=512`,
  `ft_out_d3_stride_in_bytes=64`, base `248384 -> 251904`,
  `rs0 ^ 0x920000000000`, `rs1` base via `(base << 4) | 0x607`,
  `rs2 ^ 0x8000000000000000`, `rs3 ^ 0x4000000007000`.

`declaredResourceMask` differs `0x10002` (M=1) vs `0x50002` (M=8).

## MoE metadata

`moe_activated_experts` in `MoeBlockOp`:

- M=1: `unique_experts = k (8)`, `total_routes = 8`, `num_tokens = 1`.
- M=8: `unique_experts = E (256)`, `total_routes = 64`, `num_tokens = 8`.

For `SHORT_MOE_MAX_TOKENS = 8`, both M=1 and M=8 take the `sparse_expert` path:
both IPU cores iterate experts `0..E-1`, dispatching each active expert with
`activeExpertIdx++ % 2 == coreId`, and reduce with FP16 `core_reduce`:
`partial_core0 + partial_core1`. `PipelinedTe` computes all of `Cin` in one
iteration (`cinIterationNum = 1`, `ft_in_d3_h = Cin / 64 = 32`) for both M=1 and
M=8. Re-partitioning row-0's 8 experts across cores when other rows activate
interleaved experts changes the FP16 reduction tree by 1–2 ULP on trained
weights (and can flip top-k expert selection on near-degenerate toy routers).

## Manual bitfield patching — do not attempt

Register fields are cross-coupled: `d2_w`, `d2_stride`, `ft_out_*_stride`, and
`ft_in_base_addr` overlap `rs0..rs3`. A hand-derived bitfield patch produced
garbage (`maxdiff 14807.6`). Fix the compiler IR/schedule (or ask the vendor)
instead of editing generated command words.

## Compiler flags and HMCC failure modes (ruled out on Qwen4)

| Knob / attempt | Result |
|---|---|
| `opt_level` 0–3, `cpp-v1`, `loop_layout=auto` | no parity change |
| `subgraph_level` 1/3 | no parity change; `2` segfaults Qwen4 in `--tiling-flow` |
| `enable_xh2_stable_output`, `--precision-mode=high-precision` | no parity change |
| `moe_hmfp_act_bits=16`, `bfp=g32e8/g32e8s11` | no parity change |
| `moe_device_sharding=er` | still 1 ULP; `tp` aborts |
| `normalize_routing_weights=False`, `topk_outside=True` | HMCC segfault / `did not preserve layer slots {'p1'}` |
| forced M=1 `moe_activated_experts` metadata | no parity change |
| per-row M=1 `MoeBlock` calls inside M=8 graph | 23/45 weight `transform_id`s differ |
| post-export `weights.bin.json` transform-hash patch | 1 ULP unchanged |
| `_layout_transfer` with `NativeLayout` | segfaults HMCC `--determine-layout` |
| bare `nn.MoE` graph result | segfaults HMCC `--emit-cpp` |
