# Graph Iteration and Batch-Causality Runbook

Use this checklist whenever a model port adds or changes a graph with
`sequence_length > 1` (prefill, verify, MTP prime, tree/draft blocks, or any
batched decoder graph). The goal is to stop graph iteration from
rediscovering known XH2 pack-format and compiler failure modes one device run
at a time.

## 1. Keep the three verification layers separate

| Layer | What it proves | What it does **not** prove |
|---|---|---|
| Source / HF / vLLM / CPU Torch reference | Graph math, shapes, masks, weight binding, token-level oracle | Does not run Craft | 
| Craft `Session` (Torch backend) | Captured graph topology, tensor shapes, ports, cache contracts, masks | Does **not** emulate XH2 SEFP8/SSFP4/G32E8 block-float quantization, packed transpose/layout, or native stateful writeback |
| XH2 ASIC via `CraftSession` / `tiiny_runtime` | Real quantization, packed layout, state writeback, causality, latency | Does not explain a failure by itself; needs an isolated op or block probe |

Passing the first two layers is necessary but not sufficient. A graph is not
"correct on device" until the XH2 layer has been checked at the smallest
affected boundary. Passing CPU tests proves there is no Python graph-shape
mistake; it does not prove native op row independence or bit-level parity.

## 2. Mandatory batch-causality gate (XH2 ASIC)

For every new or changed `sequence_length > 1` graph/bucket:

1. **Source check:** compare full-batch output and every causal prefix against
   the token-by-token source oracle on the Torch backend.
2. **Causal-invariance probe on XH2:** run the same graph with identical row 0
   (and state/cache prefix) and a deliberately different row 1/future row.
   Assert **row 0 output and row 0 prefix state are bit-identical** (`maxdiff
   == 0.0`) unless the contract explicitly permits a documented tolerance.
   Also repeat the identical input twice (expect `0.0`) and verify inputs are
   not mutated.
3. **Perturb each input role independently:** for attention test query, key,
   **value**, and lengths; for stateful GDP/GDR test `value`, `k_cumdecay`,
   decay/gate/mask, and query; for MoE test hidden, routing probabilities, and
   selected indices; for linear/TopK test row 1 of the input tensor.
4. **Negative control:** perturb row 1 itself and confirm row 1 changes
   (proves the probe is live). For attention also perturb future **keys** and
   **values** separately; a causal mask only protects against query/key
   masking, not against a shared exponent in the value cache.
5. **Prefix-state check (verify buckets):** for every accepted prefix length
   `1..s`, compare the selected `out_conv{k}`/`out_state{k}` or cache slice
   against the sequential decode oracle and against a rerun from the original
   state.
6. **Only then benchmark speed.** Do not report a speculative-decoding speedup
   from a batch verify graph that has not passed steps 1–5.

Typical probe loop (compile once into a package, run on XH2):

```python
# base and perturbed inputs must be independent clones
base = run(inputs)
repeat = run(inputs)                 # expect 0.0
perturbed = run(perturb_row1(inputs))  # row 0 must be unchanged
assert max_abs(base[0, 0] - repeat[0, 0]) == 0.0
assert max_abs(base[0, 0] - perturbed[0, 0]) == 0.0
# row 1 should change; this catches a dead probe
assert max_abs(base[0, 1] - perturbed[0, 1]) > 0.0
```

For prefill/verify attention also separately perturb future **Q**, **K**,
**V**, and `past_len`/`current_len`. For chunk-scan/SSM blocks separately
perturb future `v`, `k_cumdecay`, `g`, decay/mask, and query.

## 3. Supplied-op coupling checklist (do this before blaming a wrapper)

Probe the supplied op directly on XH2 before changing custom graph code:

| Op | Observed/expected row behavior | Required probe |
|---|---|---|
| `G32E8` packed `SSFPLinear` | Per-row activation packing on last axis; row-clean in probes | Row-1 input perturbation → row-0 diff |
| `MatMul` / `SSFPLinear` | A-row perturbation is clean, but the right operand is packed along the reduction (`K`) axis in 64-row blocks for production rank-4/wide shapes; perturbing B rows in the same 64-row K block can change earlier outputs even where A weights are zero. Small `K=64` probes can hide this by selecting a different layout. | Reproduce the production rank/shape with `K >= 1024`, sparse/zero future A weights, and perturb B rows in the same 64-K group; also test A row 1 |
| `TopK` (`stable`) on `[1,s,E]` | Per-row top-k; row-clean | Perturb scores row 1, check row 0 indices/values |
| `MoeBlock` / `nn.MoE` | Per-token routing; row-clean when consumed by `mul(...,2.0)` | Perturb hidden/probabilities row 1 |
| `FlashAttention` (dynamic causal) | **V is packed along sequence axis (`G32E8`, axis=2)**; future value rows can perturb row 0 through the shared exponent even when masked | Perturb future Q/K/V separately; compare to causal CPU reference |
| `GDRChunkScan` | **Value/k_cumdecay delta-update path can couple rows through shared exponent/tile layout** | Perturb future row in `v` and `k_cumdecay` separately |
| `GDRRecurrentScan` | Sequence length 1 per call; threaded state is row-clean if outputs are not aliased | Two calls, perturb token 2, check token-1 snapshot |
| `MaskedSoftmax` | Per-row causal softmax; used by explicit attention workaround | Row-1 score perturbation → row-0 probs |
| `KVCache` | Writes `1..current_length` rows at `valid_length`; caller must mask future/stale slots | Check stale future slots and partial accept |

If a supplied op shows coupling, classify the axis and the exact operand
before considering a workaround. Do not silently "fix" it with blanket
`ActivationQuantization(bits=16)` / `v_bits=16`: on the dynamic FlashAttention
path in this repo, `v_bits=16` compiled to bit-identical output and did not
change V-axis coupling. Record the failed precision knob in the model notes.

## 4. Known XH2 failure modes and required workarounds

### A. G32E8/G32E16 shared exponent along token axis

`G32E8` groups 32/64 packed elements under a shared exponent. Operands whose
reduction axis includes token rows (notably attention `V` packed on `axis=2`
and GDR chunk-scan delta updates) can change earlier rows when later rows
change, even when the causal mask makes their weights exactly zero.

- Do not assume CPU `torch` reference or source equivalence catches this: the
  Torch backend executes logical FP values and has no shared exponents.
- Explicit `MatMul` attention is **not** automatically row-clean: the right
  operand is also G32E8-packed along the 64-element reduction/K axis, so a
  batched `probs @ value` can couple future value rows through the shared
  exponent. Mask operations that are clean in isolation (e.g. `MaskedSoftmax`)
  do not make the following MatMul causal.
- For small verify buckets (`s <= 8`), keep `FlashAttention` but call it once
  per query row at the sequential decode geometry (`q` slice length 1,
  `past_seq_length = past_len + row`, `current_input_length = 1`) and zero all
  future cache slots for that row (`slot <= past_len + row`, both K and V)
  before the attention call. That makes the cache/value exponent block match
  single-token decode exactly. A `slot_index` graph input and `one_i32` input
  drive the mask; set them once per verify session.
- For large prefill buckets, do not rewrite the entire attention/scan stack
  into explicit per-token ops just to chase strict bit-causality. Native
  chunk/prefill ops still give coherent approximate prefill; document the
  row-coupling limitation and keep exactness on the verify/decode path.
- Report the op/axis/tensor evidence to the vendor; it is an op/compiler issue,
  not a graph-shape bug.

### B. Stateful `GDRChunkScan` writeback contract

`GDRChunkScan` declares `state_is_cache=True` and writes its final state back
into its `initial_state` graph input. Its probe-generated `save_state_*`
outputs are the single source of prefill state. Never wire a `save_state`
directly from a prefill input after a destructive writeback, and if reusing a
prefill session from outside the runtime, assume the input buffer no longer
holds the pre-run state. Add a comment on any plain-input state port that is
still consumed destructively.

### C. HMCC direct-root `MoeBlock` segfault

Returning `MoeBlock` as the direct graph output can segfault HMCC during
`--emit-cpp` (observed for all synthetic and bound expert counts). This is a
known codegen fault, not bad weights or a model bug. Every MoE graph must
consume the block with a real downstream op; production applies
`mul(..., 2.0)` inside the graph and undoes it in the runtime. If a MoE probe
segfaults at `--emit-cpp`, check for the missing consumer before debugging the
model.

### D. Masked/no-op tokens must be true no-ops

When a graph supports partial buckets (`linear_mask`, `valid_len`), every
stateful or nonlinear contribution from a masked row must be exactly no-op:
zero conv/projections, zero `beta`, and **`log_decay` masked after the
softplus**, not the pre-softplus logit. `softplus(0 + dt_bias)` is not zero
and silently decays recurrent state on padded rows. Add a partial-mask oracle
case whenever a bucket supports masking.

### E. Cache/state swap invariants

When swapping device input/output buffers for prefix-state selection, every
swapped session must execute on every call before the swap; otherwise a stale
output buffer is swapped in. Keep an explicit accepted-range guard and a
comment stating the invariant, and test every accepted prefix length.

## 5. Failure log / worked incidents

These are recurring failure classes; each one passed an inner-loop check while
still being wrong on device. Keep the probe or regression test that caught it.

### A. Batched verify / MoE row coupling
- **Symptom:** row 0 hidden changed when only a later verify row changed;
  source CPU oracle and a row-0 prefix-state swap test passed.
- **Cause:** dynamic `FlashAttention` V packed on the sequence axis can couple
  future rows through shared exponents; `GDRChunkScan` value/k_cumdecay paths
  can do the same. In one MoE implementation, sharding active experts by their
  ordinal in the token-union across rows made an earlier row's core assignment
  depend on another row's routing, changing cross-core reduction order by 1 ULP.
- **Resolution:** isolate per-row attention with future K/V masked to zero when
  exactness is required; use token-unrolled recurrent scan for verify; make
  expert sharding a function only of the global expert id (verified by M4 vs
  M1 row diffs and row-0 perturbation probes); run LM head/argmax per row when
  batched argmax can flip near ties.
- **Rule:** batch-causality probes and per-row reference comparisons are a
  mandatory gate before reporting any verify speedup.

### B. Tagged graph variants skipped a shared runtime scalar (position 0 bug)
- **Symptom:** short dense prompts worked, but any prompt crossing the dense
  limit produced generic/wrong answers. Forcing the dense path on the same
  prompt worked, and an external model oracle produced the correct answer;
  matching tokens between two local sparse paths did not expose the bug.
- **Cause:** a shared `past_len` device buffer was only updated for a base
  graph key (`cpre`), while runtime dispatch selected scan-tagged keys
  (`cpre_sparse_4k`, ...). Decode then used stale `past_len=0`, appended K/V at
  slot 0, and masked attention to position 0.
- **Resolution:** publish the control value through the owning session's
  physical input port before launching the tagged variant; unit-test that the
  owner receives the update. More generally, enumerate every graph key alias
  and state which session owns each shared device input.
- **Rule:** test *behavior* (task-level retrieval/generation) across every
  bucket/tag boundary with an external oracle and a forced-dense control, not
  just token parity against another local implementation.

### C. Scan-bucket transition memory fragmentation
- **Symptom:** allocation failed immediately over a bucket boundary with
  `MemoryFragmented`, even though pool free bytes exceeded the request.
- **Cause:** the next bucket's untagged/full-context graph requested a large
  contiguous scratch slab while previous bucket sessions and common tail
  sessions still occupied/fragmented the pool.
- **Resolution:** at every plan/scan-bucket boundary, wait for old tail/head
  stages to finish, then close all transient prefill sessions so the
  coalescing slab allocator can form the contiguous block; saved recurrent
  state is restored on demand. A quick session-open diagnostic (without full
  prefill) can prove which sessions fit and whether closing them frees the
  required span.
- **Rule:** test the first chunk *just past* each bucket boundary, not only
  round-number prompt lengths, and instrument total free vs largest contiguous
  free bytes.

### D. Test-harness traps
- **Thinking models:** generation tests must budget at least the model's
  required thinking output (often 16K). A 256-token cap leaves only reasoning
  and produces an empty/generic final answer, which looks like a retrieval or
  graph failure.
- **Prompt format:** use the model's proven prompt/chat template and probe the
  same wording at a small context first; an invented prompt can trigger loops
  unrelated to the port.
- **Peak RSS:** weight installation maps and streams the whole weight file;
  `ru_maxrss` can show 25+ GB transiently while steady-state process RSS is a
  few GB after `posix_fadvise(DONTNEED)`. Measure steady state separately, and
  remember container memory limits may count the transient page cache.
- **One device process at a time:** concurrent package installs exhaust the
  DDR pool; failed or killed runs must be confirmed dead before retrying.
- **Clone inputs/outputs and repeat runs:** verify run-to-run stability before
  blaming a numeric difference.

## 6. Acceptance test matrix (do not claim correctness or speed from toy prompts)

Before accepting a model/MTP/spec-decode change, validate with:

- **Prompt length:** 300+ tokenizer tokens (use both a repetitive fixture — e.g. repeated sentence — and non-repeating prose/agentic text). Short 48-token prompts overstate prefill/cache effects and under-sample routing/draft paths.
- **Generation length:** at least **100 output tokens** per run, greedy (`temperature=0`) and at least one sampled path if supported.
- **Comparisons on the same tokenizer/template:** plain decode vs sequential exact MTP vs batched MTP verify vs external reference. Compare exact token IDs (not just decoded text), plus per-position argmax/hidden stats around any divergence. Report per-batch acceptance (accepted tokens per draft batch / `verify_length`, distribution and full-accept rate) separately from total draft-token match rate.
- **Host prefix cache/state hygiene:** repeat at least one prompt twice to exercise prefix-cache hit/restore paths; compare cached vs fresh run token sequences.
- **Context buckets and fallback:** for long-context models, test task-level retrieval at dense, every scan bucket, and the fallback just past the last bucket; compare against an external oracle and a forced-dense local control. Verify cache-hit restore on a long prompt too.
- **Thinking budget:** set model/server generation defaults high enough for thinking output (e.g. 16K tokens) and assert the answer was not truncated at the token cap.
- **Cache edge cases:** beyond full hits, test partial-prefix continuation, LRU eviction, oversized entries, and failed/pending snapshot cleanup; cached and fresh token sequences must match exactly.
- **Bucket-transition memory:** include prompts just over each bucket boundary in the device matrix; check `pool_free` vs `max_contiguous` and ensure transient sessions drain before opening the next graph set.
- **External oracle caching:** cache every external greedy result (model id, exact messages/template, reasoning effort, max_tokens, temperature, token IDs/text, timestamp, provider/tag/pricing) under a local non-repo path or ignored work dir. Never re-pay to regenerate identical greedy requests; re-use the cache and only call paid endpoints for new prompts/parameters. Log the cache path/key in test output.
- **OpenRouter notes:** use the contributor tag (`:contributor` / `provider.sort=price`) when available and training permissions are granted; it is cheaper but may not expose `logprobs`; treat it as a greedy-text behavioral oracle only.
