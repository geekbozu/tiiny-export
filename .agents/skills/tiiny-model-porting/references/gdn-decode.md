# GDN decode block (gated delta net) — XH2 findings

Qwen4 linear-attention layers are GDN decode blocks. Reference official
`decode_1.hmm` embeds `primitive_tiiny_xh2_gdn_decode_block`; local HMCC has no
such primitive, so the local path composes `xh2.pipelined_te` (projections),
custom 4-tap conv arithmetic/LUT, L2 norm, and `xh2.gdr_recurrent_scan_state`.

## Isolated toy measurements (XH2 resident, 120-run median)

Export/run scripts: `output/proofs/gdn_decode/export_gdn_toy.py`,
`run_gdn_toy.py`; durable notes `output/proofs/gdn_decode/SCRATCH.md`.
`GDN_BITS` selects 4 or 5 (default 5); production `qwen4w5` uses W5.

| Toy | What it compiles | Median (incl launch) | Minus ~0.19 ms launch |
|---|---|---:|---:|
| `base` W5 | whole `Qwen4MoeLinearAttention` GDN decode | **0.491 ms** | **~0.30 ms** |
| `proj` W5 | fused `in_proj_qkv_z` + `out_proj` (W5) | **0.414 ms** | ~0.22 ms |
| `projsep` W5 | separate qkv + z + out_proj (W5) | 0.420 ms | ~0.23 ms |
| `linear` W5 | full `Qwen4MoeLinearDecodeLayer` (GDN+hyper+MoE) | **1.032 ms** | ~0.84 ms |
| `moe` W5 | `Qwen4MoeSparseMLP` only | **0.554 ms** | ~0.36 ms |
| `hyper` W5 | both `Qwen4MoeGatedResidual` modules | **0.400 ms** | ~0.21 ms |
| `base` W4 | whole GDN decode W4 | 0.471 ms | ~0.28 ms |
| `proj` W4 | fused qkv_z + out_proj W4 | 0.369 ms | ~0.18 ms |
| `projsep` W4 | separate qkv/z/out W4 | 0.397 ms | ~0.21 ms |
| `linear` W4 | full linear layer W4 | 0.956–0.977 ms | ~0.77–0.79 ms |

**Launch floor:** `model.run(); model.sync()` on a 4 KB graph measures **0.194
ms** (min 0.150). Always subtract this when comparing standalone operator toys;
in a full-model HMM it is paid once. Differences of ≤0.01 ms on standalone toys
are noise unless measured over many alternating runs.

**Practical bandwidth (bw_toy.py):**
- large single vector add (256 MB traffic): 5.122 ms, ~52 GB/s minus launch;
- single 16 MB add: 0.568 ms, ~45 GB/s minus launch;
- dual independent adds: no 2× concurrency win;
- W5 GDN projection weight stream: 22.53 MB / ~0.22 ms ≈ **100 GB/s**, near
  practical TE read throughput; theoretical 150 GB/s is not reached.

## Derived breakdown and implications

- W5 GDN weights/layer = 22.53 MB:
  - qkv: mantissa 10.49 MB + exponent/scale 0.79 MB
  - z: 5.24 + 0.39 MB
  - out_proj: 5.24 + 0.39 MB
- GDN projection stream dominates (0.22 ms); all non-projection work
  (b/a gates, conv, L2 norms, recurrent scan, readout, state writeback) ≈0.08 ms.
- Therefore a fully fused GDN primitive can save at most ~0.08 ms/layer
  (~2.4 ms over 30 layers) from op/barrier overhead, plus any bandwidth gain.
  Composition tweaks cannot replicate a large win because projections already
  dominate and stream near bandwidth.
- Official `decode_1` GDN uses the **same W5 weight bytes** as production Qwen4
  (`(128,32,64,20)` ×2 per qkv, etc.; trailing20 in transform means 5-bit, W4
  trailing16). Official MoE experts are W4 (`trailing16`) while production
  `qwen4w5` experts are W5; production `lm_head` is W8 while official head is
  ~W5. Those are larger active-byte differences than GDN op fusion.

## Wiring experiments (all bit-exact, none meaningfully faster)

- Fused `in_proj_qkv_z` + `out_proj`: projection-only saves ~0.006 ms W5
  (noise-level); in full GDN fused qkv_z was not faster than separate.
- Split projections into q/k/v/z or two halves: no gain (0.382–0.447 ms).
- Combining `in_proj_b/a`, window-conv cache layout, and reduced decode masks
  (keep hidden/conv/gate masks; remove redundant q/k/value/beta/out masks):
  maxabs=0 on mask=1 and mask=0, but ≤0.01 ms noise-level timing difference.
  Main path remains baseline; experiments live in `export_gdn_toy.py`/gdn3.
- Build knobs: `ncore=1` slower (0.64), `llm_opt=0` slower (0.56),
  `subgraph_level=2` neutral (0.50), `loop_layout=auto` neutral (0.50).
- All four input projections in one W5 TE (`qkv+z+b+a`, 12352 outputs): slower
  0.527 vs 0.492 ms and W5-quantized b/a changed out maxabs 0.031; rejected.
- `nn.Linear(..., precision=None)` / `xh2.linear` projection path is ~2×
  slower; keep SSFP4/W5 projections.

## GDN graph traps

- State port is plain FP16 `TensorSpec((1, 32, 128, 128))`; compiler emits
  layout transposes/copies around recurrence. Core is already ~0.08 ms total.
- Conv cache is `TensorSpec((1, 8192, 4))`; decode cache input/window must be
  coherent (`concat(cache, mixed)` then cache slice of last 4). Window-cache
  wiring is exact but not faster.
- Mask must multiply hidden/conv/gate so `linear_mask=0` preserves
  conv/state/output; removing only redundant downstream masks is exact.
- Qwen4 `_decode_forward` now uses the reduced-mask path and grouped-broadcast
  query readout (no `repeat_interleave` of query); 4-layer XH2 parity maxdiff=0,
  latency unchanged (6.96 vs 7.09 ms within noise). MiniCPM/Qwen3.5 still use
  the baseline graph. This cleanup is correctness/cleanliness, not the 13 ms gap.
- Toy wrapper binding must match checkpoint layer prefix (`linear_attn.*`);
  an extra `.layer.` child causes missing `model.safetensors` fallback.
- No local compiler primitive `gdn_decode_block` (official newer HMM
  v2.4.0 2026-12-21 vs local 2026-12-18); only `xh2.gdr_recurrent_scan_state`
  / `gdr_chunk_scan` / `pipelined_te` exist. No Python composition can fuse
  the full chain into one device primitive without a toolchain/C change.

## Recorded numbers summary (Qwen4)

- production `qwen4w5` decode 47.7 ms (20.79 tok/s); official `decode_1` 33 ms.
- W5 linear layer raw ≈0.84 ms = GDN0.30 + MoE0.36 + hyper-pair0.21
  (30 linear layers ≈25.2 ms).
- Hyper-pair reads only ~5.24 MB + two FP16 inject linears ⇒ ~0.21 ms is
  small-GEMM/latency bound across 6 small linear/TE ops, not bandwidth bound.
- Full decode reconstruction: 30 linear (~25.2) + 10 full layers incl dense
  QSA (~17.7) + W8 head (~5) ≈48 ms matches production. Official budget:
  fused GDN0.2 + W4 MoE0.3 + hyper0.21 → linear21.3; full layers ~7.1 with
  sparse QSA0.2; W5 head3.2 → ~32–33 ms. Biggest remaining gaps: QSA sparse
  attention (~10 ms), GDN fusion (~3 ms), experts W5→W4 (~2–3 ms), head
  W8→W5 (~2 ms). Pick based on measured budget, not toy micro-optimizations.
