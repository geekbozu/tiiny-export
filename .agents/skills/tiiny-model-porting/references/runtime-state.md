# Runtime state, cache sharing, and zero-copy handoff

## Device-resident APIs

- `configure_state` pairs input state with output buffer
- `set_dev_input` / `get_dev_output` alias device buffers without H2D/D2H
- `share_inputs` / `bind_shared_caches` share caches across sessions
- `DeviceTensor.subslice` gives pointer offsets for commit rows

Measured zero-copy canonical decode: **37–39 ms/tok (25.6–26.7 tok/s)** vs
host recurrent state copies 130 ms/tok (7.7 tok/s).

## Cache sharing rules

- Prefill and decode sessions must declare **identical cache role sets, shapes,
  layouts, and dtypes** before `bind_shared_caches`.
- Mismatch errors like `Incompatible device cache buffers arg35 and arg35`,
  `set_dev_input source buffer too small`, or `Incompatible cache roles` mean
  fix cache specs/layouts, never patch byte sizes.
- Share via device pointers, not host copies:
  - `bind_shared_caches(other)`
  - `set_dev_input(get_dev_output(...))`
  - `set_runtime_input(phys, device_tensor)`
- Keep request state reset explicit: zero cache ports + reset QSA/GDN/PLE tail
  state per prompt.
- Keep one shared `WeightPackage` for every weightless HMM
  (`weightless_hmm: true`, `hmir.constant_from_file`); avoid duplicate 17 GB
  bundles and device OOM/fragmentation.
- When rotating state in `sync()`, rebind `_initial_outputs`/cache consumers so
  next prefill/decode session sees current buffer.

## Traps

- Do not hold old sessions/duplicate large caches during tests; free sessions
  and check `/data` free space.
- `DynamicSlice` on cache outputs or for commit rewinds costs 40–86 ms; use
  pointer offsets for commit and in-place cache writes.
