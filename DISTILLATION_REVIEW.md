# DRAFT — Porting knowledge distillation for review

Branch `porting-skills` = `docs` HEAD + every doc/skill from the `qwen4`
worktree. Zero production code. This file lists what I distilled out
of the code-change commits (qwen4 144 / nemochonk 61 / moe-m-parity-test 2 /
nanbeige-rescue) so you can decide what gets folded into
`tiiny-model-porting` (the newest, most accurate skill) vs stays in `docs/`.

Status legend: ✅ covered somewhere authoritative · 🔶 partial / scattered · ❌ not captured.

## 1. QSA indexer + dynamic sparse attention (qwen4) — 🔶 mostly covered

Source commits: a9b7bd8…7e0a009 (QSA embed, cache math, 4-layer parity),
plus **uncommitted** `tiiny_export/exporters/common/craft/dynamic_attention.py`
+ `kv_cache.py` + `tests/test_qwen4_dynamic_sparse_wiring.py`.

Distilled rules worth promoting into `tiiny-model-porting/references/dynamic-sparse-attention.md`:

- `select_kv` contract, K-role QSA cache layout, shared FP16 index
  cache with identical prefill/decode layout (51bc6bb, b011bde).
- Indexer-cache NaN fixes: HMFP8 axis-2 + threaded group state (e955113);
  cache-role/layout mismatch lesson (4d29d2a).
- Rolling-QSA tail == grouped compressed-key reference test (7e0a009).
- New reusable module semantics: `DynamicAttention` over contiguous valid KV prefix
  (INT32[1] lengths, rank-4 BHSD, GQA-consistent shapes); exporter-side KV update with
  ring-aware packed V (`hmcc.cache_pack_axis` attribute). ❌ *this is brand-new uncommitted
  code — the API/contract exists nowhere in prose yet.*
- Cross-model transfer: nemochonk `past_len` propagation above dense limit
  (64f59b5), DSA state-position fix (03d61c5) → same "dynamic length must flow through both
  graph and runtime" family.

## 2. M=1 vs M>1 parity & weight reuse (moe-m-parity-test) — ✅ but pin it down

b091629 + repro scripts. Covered by
`xh2-compiler-forensics/references/{parity-test-protocol,worked-qwen4-moe-m-parity}.md`;
those two references should merge into `tiiny-model-porting` (see §5).

## 3. Official-HMM build-option parity (qwen4) — ✅

28bef06/ca76b20/661e675: parity matrix, raw-logits/KV-capacity knobs,
toolchain 0.2.0. Lives in `tiiny-npu-model-creation` + `docs/exporter/official_qwen4*`.
Keep `docs/exporter/official_qwen4/*.json` OUT of the skills tree (they're data; consider
moving to `work_dirs/` later — currently duplicated across docs & qwen4 branches).

## 4. Toy-operator proof workflow (qwen4, latest commits d85ebf6…90f15c5) — 🔶 split

The *workflow* is in `docs/exporter/operator_proof_workflow.md`; the *discipline rules*
(op-vs-copy measurement, device-resident timing gate, toolchain-vs-pipeline)
are in `tiiny-model-porting` SKILL body + `references/resident-measurement.md`. Suggest one
cross-link line in each direction so neither rots.

## 5. Skill consolidation proposal (the "one bigger skill") — 🔶 decision needed

Merge targets into `tiiny-model-porting` v2.0:

- `xh2-compiler-forensics/*` (patch ledger, canonical-block-unification, C++ command
  forensics, device-loop patches) → new `references/compiler-forensics.md`.
- `tiiny-npu-model-creation/SKILL.md` (+ `external-stage-pipelined-te.md`) → fold as
  `references/official-hmm-parity.md` content already there; keep creation recipe as its own section.
- Retire `.agents/skills/qwen4-npu-speculative/` (deleted in worktree on purpose): content already
  lives in `docs/exporter/speculative-decoding-practices.md` (DFlash-2 taps, anchor masks,
  upstream vLLM PR refs). Only loss: it was model-scoped (R1 violation as a skill).
- Keep the 7 base skills separate (hardware/precision/perf/debugging are cross-model).

## 6. Nemochonk/nanbeige long-context swirl — ✅ in docs/plans + ledger

SSFP4→SEFP16 mixed activations, LM-head SSFP8 rare-token logits (ab536f0 chain), CPU expert
fp16 saturation, scan-bucket boundary/session drain (b73be0b, 6d5ea03), split-mask prefill,
SMMLA nibble order, kv_tile-2048 parity drift. Already written up in
`docs/plans/2026-12-21-nemochonk-performance-ledger.md` (only reachable via
`nanbeige-rescue` for the two nanbeige plans). Nothing to distill further unless you want
the generic lessons ("mask removal changes layout parity", "tuning rollback negatives")
extracted as anti-patterns in `misdiagnosis-ledger.md`.

## 7. Still uncovered (❌) — candidates for your review

1. `penalized_topk.py` working-tree change (29 lines) — no prose anywhere; decide if it's
   a lasting rule (ties into `references/topk.md`).
2. G32E8 V-group mask coupling — committed message exists (90f15c5) but grep finds no
   stable statement of the coupling rule in skills. One paragraph wanted.
3. Uncommitted `dynamic_attention.py` / `kv_cache.py` / wiring test (§1) — distill API +
   invariants before they become folklore.
4. ~~auto_hmfp_cache dtype divergence~~ ✅ already in `tiiny-model-porting/references/build-options.md`
   + `dynamic-sparse-attention.md`; cache-update DCE / unused-slot ✅ in `misdiagnosis-ledger.md`
   and `local-first-parity.md`. Only need a pointer, not new prose.
