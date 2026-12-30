# Speculative Decoding: Good Practices (Qwen4 on XH2)

Normative practices for porting or debugging speculative decoding (DFlash-2 / MTP)
onto Tiiny XH2. Ground truth is the official C/SDK-built package on device
(`model/lm/config.json`, `model/dflash/dflash_config.json`,
`model/dflash/acceptance_calibration.json`, HMMs in `model/lm/graphs/`,
`commit/`, `topk/`); raw copies of the configs are in `official_qwen4/`.
`tiiny_export` is a derivative exporter — never assume its Python graph
matches the official C/SDK schedule.

## 1. Read upstream and official artifacts in full first

Before changing a drafter, verifier, or runtime loop:

- Read the **full** source files involved (vLLM `qwen3_dflash2.py`,
  `dflash2/speculator.py`, `dflash/speculator.py`, `vllm_dflash.py`,
  `hyperconnection.py`; llama.cpp `dflash.cpp`, `dflash2.cpp`, `qwen4exp.cpp`;
  SpecForge `create_anchor_block_mask_mod`, `CandidateSelector`;
  `tiiny_example/common/openai_server.py`).
- Inspect the **official C/SDK package** on device (`lm/config.json`,
  `dflash/dflash_config.json`, `acceptance_calibration.json`) before guessing
  tap layers, bit-widths, graph sizes, or gating policy.
- Do not blame compiler lowering, weight precision, or "unbound feature source"
  until full-file source review and the staged checks below have passed.

## 2. Match the official graph schedule, not a single fused mega-graph

Official Qwen4 spec decode (`official_qwen4/config.json`) uses small, focused HMMs:

| Role | Graphs | Why |
|---|---|---|
| `draft` | `draft_8.hmm`, `draft_12.hmm` | Block-diffusion proposals (8 or 12 positions), dynamic width |
| `verify` | `verify_6.hmm`, `verify_8.hmm`, `verify_12.hmm` | Fused multi-token verification |
| `commit` | `commit/1.hmm` .. `commit/12.hmm` | **Exact variable-length partial-rejection cleanup**, one HMM per accepted length |
| `logits_topk` | `logits_topk_{1,6,8,12}.hmm` | **NPU top-k(128)**; `lm_head` + top-k never run on host CPU |
| `decode` / `prefill` | `decode_1.hmm`, `prefill_{256,512,1024}.hmm` | Canonical single-token / bucketed prefill |

`decode_1` is the target decode graph (`role: decode`, target weight bundle),
not a drafter/verifier. It also projects target hidden taps `[19,23,27,31,35]`
into the 5-layer DFlash context KV ring in place, so official `decode_1` timing
(33 ms) includes that DFlash context update. `draft_{8,12}` only reads the
primed canonical DFlash caches; `verify_*` emits per-row DFlash scratch and
`commit_k` applies accepted rows. Full graph/ABI map:
[official_qwen4/README.md](official_qwen4/README.md).

Never rewind a fixed-shape `verify_sN` by re-running it with fewer tokens (XH2
rejects the shorter `arg0`), and never load a dozen large verify HMMs at once
(device DDR is 51 GiB; each large session requests ~24 GiB). Use dedicated
small `commit_k` HMMs or shared canonical state buffers.

## 3. Match the official DFlash-2 architecture contract

Qwen4 on Tiiny uses the **RadixArk-family** DFlash-2 drafter (see
`official_qwen4/dflash/dflash_config.json`), not RedHatAI's `hc_mix` variant:

- `target_layer_ids=[19,23,27,31,35]` (`attn_input` taps), `head_dim=128`,
  `mask_token_id=248077`, `selector_top_k=16`, `ring_capacity=2048`,
  `draft_block_sizes=[8,12]`, `draft_tail_attention_mask="sliding_8_anchor"`,
  `max_commit_length=12`.
- W5 draft weights, W5 conv projections, W5 `lm_head`, `noise_embed_scale=1.0`.
- Use official `acceptance_calibration.json` (hazard EMA, dynamic draft-block
  policy, hysteresis, latency model) for gating instead of ad-hoc thresholds.

## 4. Keep heavy math on NPU; avoid host transfer/allocator traps

- **Never** compute `lm_head @ norm_h` on host CPU: 2048×248320×8 ≈ 4.1 GFLOP
  ≈ **88 ms/draft** on the device ARM CPU. Emit `logits` or `topk` from the
  Craft graph (on-device `lm_head` cut draft latency 97 ms → 50 ms; NPU top-k
  removes the 4 MB logits transfer too).
- **Never** snapshot full KV caches to host per round (20 `key`/`value` ports of
  131072 tokens ≈ 2.6 GB → 10–23 s/call). Share KV device buffers zero-copy
  and snapshot only small recurrent `conv`/`state`/`ple_conv_in` buffers.
- Prime the draft KV ring **incrementally** (only new 8-token chunks), not the
  entire prefix on every draft call.

## 5. Validate with staged reference parity, on XH2 ASIC first

1. Host FP32 reference mirroring upstream code (verify conv `d_in`/`d_out`,
   base-prefix `< anchor` mask, RoPE half-split NeOX, absolute vs `1+w` norms).
2. `craft.Session` 1-layer exactness (maxdiff 0.0).
3. Compiled HMM via `load_session`/`run_named` against the same reference
   (our W4 DFlash-2 matches official SpecForge PyTorch cos 0.9995 on all rows).
4. Real draft acceptance compared **per position to its own future canonical
   token** — never compare all 7 drafts against the single next token (that
   harness bug produced a false "2% pos2..7" and wasted days).
5. Profile on XH2 ASIC (not ISIM) and check `Wall` vs `kernel_seconds` before
   touching bit-widths or tiling.

## 6. Ship discipline

- Keep exact plain W4/HMFP8 decode untouched; speculative behind a toggle,
  disabled by default, enabled only when it beats baseline end-to-end on
  Speed-Bench with bitwise-identical output.
- Gate speculative mode on rolling acceptance; once enabled, stay in verify
  path to end of response and re-evaluate on the next dispatch.
- Record negative results and their exact root causes in
  `.agents/skills/tiiny-model-porting/references/forensics/canonical-block-unification.md`
  so the same dead ends are not re-run.
