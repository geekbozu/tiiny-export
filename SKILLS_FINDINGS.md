# Findings — skills audit through the `tiiny-model-porting` lens

Read all 9 skills + every reference on branch `porting-skills`, against the
agentskills.io spec and the external `maci0/tiinyos-linux/docs/mistral5.md`
(NemoChonk/Mistral-5-Nano) notes. ✅ = consistent with the
source-of-truth · 🔶 = overlaps/stale · ❓ = need your call (ask at bottom).

## A. Format compliance (agentskills.io spec) — mostly good already

- Every skill dir matches `name`, frontmatter has `description` (all < 1024 chars),
references live under `references/`, scripts under `scripts/`.
`tiiny-model-porting/scripts/validate_skill.py` already checks spec basics + link
resolution — run it over everything before merging.
- Small fixes worth doing regardless:
  - `xh2-compiler-forensics` SKILL body duplicates content now in
    `tiiny-npu-model-creation` (fake-bug list) and the M-parity report → drift risk.
  - `tiiny-model-porting/references/status-and-plan.md` is a dated snapshot inside an
    evergreen skill — fine, but flag it stale-dated when merging.
  - Descriptions are trigger-quality good; keep them verbatim in the merge.

## B. What `tiiny-model-porting` v2.0 already covers well (keep as-is)

The DO/DON'T core rules + misdiagnosis ledger + local-first parity +
resident-measurement gate + op index table is exactly the "swirl captured" artifact you want.
This is the spine. Everything else should become *its* references.

## C. External Mistral-5/NemoChonk knowledge — what's NOT captured yet

From maci0's docs, cross-checked against our tree (grep confirmed gaps):

1. ❌ **Odd-vs-even T MoE sharding cliff** (their finding #1): hmcc token-shards even
   T across 2 IPU cores into slow `moe_loop`; odd T (`1,3,7`) replicates TopK and
   weight-shards — bit-exact AND 1.5–2.5× faster (T=7 distinct ≈ T=2 latency).
   This is the same cross-core-reduction story as our `xh2_moe_block_m_parity_report.md`
   but that report only warns about 1-ULP drift — nobody wrote down the *perf* rule
   ("prefer odd verify widths / adaptive {3,7} DFlash2"). Related to their one-way
   DFlash→plain fallback after acceptance ≤ 1.70.
2. ❌ **Zero-weight commit graphs**: per-segment `DynamicSlice` commit graphs
   (`weights.bin = 0 B`) replacing CPU de-tiling — 19× faster than host path.
3. ❌ **HeadSplit2 zero-extra-DDR draft head + NEON Viterbi selector** (8-big-core
   work-stealing pool, exact CandidateSelector match) — nothing in our skills about
   host-side selection correctness/exactness gates beyond tap indexing.
4. ❌ **Memory topology arithmetic** (NPU DDR vs host split for >47.9 GiB models,
   PCIe Gen4×4 ~6–7 GB/s actual, measured GEMV ceilings 127 GB/s W8A8 /
   101.5 GB/s W4A8 / 37.5 GB/s CPU MXFP4). Our `hardware-roofline.md` has XH2 facts but
   not this placement playbook — matters for the next 95B-class port.
5. ✅ Odd/even *experts* note from your online person maps onto #1 (moe_loop parity
   flip); also their KV-per-128-block INT8 + lazy DSA switch at pos≈2048 with 0 extra
   weight DDR matches our `dynamic-sparse-attention.md` (`decode_sparse_min_valid=2047`).
   Consistent — no conflict found.
5b. ⚠️ One tension: they keep dense `seg_*` super-graphs + segments for parallel export;
   our R-series/CraftBundle assumes one bundle per component. Not contradictory (segment =
   bucket naming) but worth one sentence in `model-porting-workflow.md`.

## D. Proposed target shape (the "one larger skill")

```
.agents/skills/tiiny-model-porting/     ← THE skill (agentskills format)
├── SKILL.md                keep v2.0 core rules + op index as router
└── references/
    ├── (existing 21 refs unchanged)
    ├── compiler-forensics.md      ← xh2-compiler-forensics/* merged here
    ├── npu-model-creation.md    ← tiiny-npu-model-creation SKILL folded here
    ├── moe-parity-and-token-widths.md  ← NEW: odd-T cliff, adaptive {3,7}, 1-ULP story
    └── hardware-placement.md     ← NEW: memory topology, GEMV ceilings, segment placement
```

Keep the other 7 skills separate (they're cross-model policy, not porting know-how) but
fix the duplicate fake-bug list so `tiiny-npu-model-creation` and forensics point here.
AGENTS.md router row for `tiiny-model-porting` already exists; retire
`qwen4-npu-speculative` mention (done — deleted in worktree) and note its content lives in
`docs/exporter/speculative-decoding-practices.md`.

## F. Conflict audit (older skills vs `tiiny-model-porting` v2.0)

Target hardware is settled: **Tiiny AI Pocket Lab** = 48 GB NPU appliance + 32 GB /
12-core ARM SoC, so LQ50-specific numbers (odd-T timings, GEMV ceilings, 1400 MHz caps,
47.9 GiB DDR ceiling) may stay specific — no generic-vs-specific caveat dropped.

Checked every overlapping claim across the 9 skills:

| # | Claim | Older skill says | New skill says | Verdict |
|---|---|---|---|---|
| C1 | `llm_opt` | `tiiny-npu-model-creation`: match official → `llm_opt=True`; `build-options.md`: "Qwen4 passes True regardless" | `dynamic-sparse-attention.md` / `status-and-plan.md`: sparse FP16 buckets need `llm_opt=False` + explicit cache specs (True auto-flips prefill KV to INT8 → ABI mismatch) | 🔶 Not a contradiction but reads like one. Fix: one sentence in creation skill — "official-parity build uses `llm_opt=True`; sparse FP16-cache buckets must pin `llm_opt=False` and matching CacheSpecs — see porting ref" |
| C2 | MoE M=1 vs M=8 | `tiiny-npu-model-creation` fake-bug #4: "random-input artifact…do not bisect" | `xh2_moe_block_m_parity_report.md` + forensics: real 1-ULP drift exists, flips argmax at near-ties, diverges speculative verify | 🔶 Same facts, different moral. Merge into one statement: exact on realistic states; any residual diff is cross-core FP16 reduction order — batch rows and treat ≤1 ULP as expected, don't hunt compiler bugs for it |
| C3 | Build options | forensics ruled-out knobs list ↔ creation §1 "match these" | `build-options.md` same flags (`subgraph_level=0`, `repeat_hint=6`, segfault notes) | ✅ Consistent — dedupe by pointing forensics at build-options.md |
| C4 | subgraph_level=2 segfault | stated in 3 places | consistent | ✅ (fold to one source anyway) |
| C5 | Sparse gate `valid>=2047` / `min_valid=2047` | — | consistent everywhere incl. external Mistral-5 lazy switch at pos≈2048 | ✅ aligned with maci0 docs |
| C6 | ASIC-first / never ISIM | export-debugging (old) | same rule in R8 + porting core rules | ✅ no drift |
| C7 | Graph style / RAII / cache hygiene | exporter-porting-style R7 + craft-graph-authoring | tiiny-model-porting `graph-authoring.md` + `local-first-parity.md` | ✅ complementary, no conflict — keep both, link |
| C8 | Precision defaults (W4/W8, SEFP8/A8, HMFP8 KV) | R6 + xh2-precision-tuning | precision.md | ✅ aligned |
| C9 | Fake-bug list | duplicated in creation + forensics + canonical-block-unification | misdiagnosis-ledger covers same ground | 🔶 triple maintenance → single home: `misdiagnosis-ledger.md` |
| C10 | `qwen4-npu-speculative` | deleted in worktree; AGENTS.md router has no row | its content lives in `docs/exporter/speculative-decoding-practices.md` | ✅ retire confirmed |

No hard factual conflicts found between old and new skills — the risks are duplication
drift (C1/C2/C9), not disagreement. Subset after fold: everything survives as either a
reference inside `tiiny-model-porting` or a separate policy skill; nothing
gets thrown away except the retired speculative skill (already deleted).

## E. Questions (don't guess on these)

1. Fold `xh2-compiler-forensics` + `tiiny-npu-model-creation` INTO `tiiny-model-porting`
   as two new reference files (option D), or keep them as sibling skills with deduped
   content? I recommend folding. yes fold
2. ~~odd-T specificity~~ resolved: Pocket Lab is the target, keep numbers specific.
3. Should `status-and-plan.md` / Qwen4 baselines stay in the skill, or move to
   `docs/exporter/` so the skill stays version-free? I really want these docs to be model free, models for example is fine but the model them selves is irrelevant. 
4. Branch naming/endgame: make `porting-skills` merge into `main` eventually, or keep it
   as the staging trunk until cleanup? Nothing pushed anywhere (per your rule).  doesnt matter goal is to get a skill
5. The two orphaned nanbeige files (`docs/plans/*ssfp4-port.md`, `256k-production-plan.md`)
   and `craft/layout.py` — rescue branch keeps them; fold plans into `docs/plans/` on this
   branch too? If they have objective facts that make sense we should take them but thats it. again lots of mistakes and wrong design choices have been made and are littered in these...so goal is to eventually distill this down to good practives via more practice. s
