# Official Qwen4 HMM parity — what we had wrong

Reference: `/data/tiiny-export/official_qwen4/` (`decode_1.hmm`,
`prefill_256.hmm`, `draft_8/12`, `verify_6/8/12`, `commit/1..12`, `topk`),
map + ABI snapshot + official config are RE artifacts held locally at
`.local-re/official_qwen4/` (gitignored; never push).

`decode_1` is the **target decode** graph (`role: decode`, target bundle), not
the drafter/verifier: it computes target 40 layers **plus** DFlash context KV
projection/write for `target_layer_ids=[19,23,27,31,35]` (5 canonical
`past_dflash_{key,value}` pairs, in-place; `kv_cache_write_batch` 22
descriptors). `draft_8/12` reads those primed caches; `verify_6/8/12` emits
DFlash verify scratch; `commit_k` applies accepted rows. Official 33 ms
decode includes the DFlash context branch; target-only vs target+DFlash must
not be compared as identical.

| Official evidence | Earlier mistake | Correct practice |
|---|---|---|
| `decode_1`/`prefill_256` same 131 inputs / 62 outputs; caches writable in-place; per full layer canonical `kcache [1,2,4096,256] int8`, `vcache [1,2,4160,256] int8` (4096+64 guard), `qsa_index_kcache [1,1,1088,128] int8`, `qsa_raw_tail_k [1,1,3,128] fp16`, `qsa_tail_rope [1,2,64] fp16` | Declared two FP16 QSA caches, wrote a row every token, kept raw+compressed caches, wired QSA only into decode | One logical compressed cache `kv_capacity/4`; rolling raw tail + tail RoPE; decode overwrites partial slot; both buckets share port set/layout |
| Official `decode_1` uses one `kv_cache_write_batch` (5 DFlash pairs = 10 caches) with capacity-aware `remuw`; `prefill_256` uses separate single-cache writes; main KV uses generic `kv_cache` | Tested KV cache as plain graph I/O and assumed `Mod64` was capacity wrap | Declare cache ports; raw valid; `CppScalar` wrap; shared ring-aware packed V; see [kv-cache-write](kv-cache-write.md) |
| Official fused QSA chain: indexer update → scan local TopK → merge TopK → sparse attention, no selected-KV tensor; `select_kv` contract `score_scale=1/sqrt(128)`, ReLU sum, 280 LUT, tail separate | Wrong q_bits/shapes, wrong score scale/tail, dense attention + indexer ran alongside | QSA must replace dense attention or fuse packed selection+attention; use MRoPE from Qwen4MoeRope |
| Official QSA layers `[3,7,11,15,19,23,27,31,35,39]`; DFlash target layers `[19,23,27,31,35]` | Assumed official weights/HMM can swap into our package | Keep own W4/SSFP8 weights; own drafter `redhat_dflash2`; use official config/ABI for shapes/schedules |
| Official PLE `per_layer_token_embd.weight [128,160003584]` + ngram hashing in C backend; zeros produce repetitive output | Attributed repetition to QSA/weights | Keep own NVMe `pread` PLE; judge QSA with own PLE active |
| Official build HMM0 `v2.4.0 2026-12-21`, `llm_opt`, `intrinsic_mode`, `ncore=2`, `subgraph_level=0`, `moe_device_sharding=ep`, `weightless_hmm` | Blamed vendor MoE M=1/M=8; 30k real states M=1 vs M=8 bitwise exact | Match options and restructure graph/device scheduling; retraction of vendor bug claim |
| Official HMM embeds closed primitives `kv_cache_write_batch`, `qsa_indexer_cache_update`, `qsa_index_scan_local_topk`, `qsa_topk_merge`, `qsa_sparse_attention`, `gdn_decode_block`; local HMCC lacks them | Assumed missing primitive = impossible, or copied Python decomposition uncritically | First inspect low-level `xh2` ops/attributes and compiler behavior; e.g. `xh2.kv_cache only_stage_one=True` removes full-cache copies, dynamic `xh2.attention` honors prefix lengths but ignores masks, `where` prefix compaction replaces slow gather. Document the gap and only add C/vendor ops after exhausting composition |
