# CppScalar (inline device scalar op)

## What it does

`tir.CppScalar(parameters, body, *, py_fn=None)` inlines a signed `int32` scalar
calculation into generated `schedule.cpp`. The generated code:

- runs on `coreId==0, tileId==0, hartLogicId==0`
- invalidates DCache for each scalar input
- runs the C++ body
- flushes the output scalar to memory
- executes `barrierForTilesInAllCores`

Use it for small control scalars that must be visible to device ops without
emitting a tensor kernel or DMA round-trip.

## Canonical use: ring cache position

```python
slot_compute = tir.CppScalar(
    ("valid",),
    f"return valid % {capacity};",
    py_fn=lambda valid: int(valid) % capacity,
)
cache_valid = builder.call(slot_compute, valid_h, outputs=1)
```

Pass `cache_valid` to cache updates while keeping raw `valid` for attention
masks, QSA visible-token counts, and positions.

## Why not an `hmir.binary` modulo tensor op?

A tensor modulo via `hmir.BinaryOp(Mod)` / Tiiny `bitwise_and` lowers to a
device binary command plus a DMA store into a scalar buffer. In the observed
XH2 cache graph the `Xh2KvCacheFast` scalar path read the previous invocation's
buffer value (stale slot). `CppScalar` emits the explicit DCache invalidate/flush
sequence and avoids that stale scalar handoff.

Do not confuse this with `KvCacheOldCacheLenType.Mod64`: that compiles to literal
`oldLength %= 64`, not `valid % capacity`.

## Performance

Measured on the FP16 cache-port toy, one `CppScalar` per forward:

- before: decode ~0.36 ms, prefill ~0.30 ms
- with CppScalar: decode **0.398 ms**, prefill **0.366 ms**
- observed delta ~**40–60 µs** per forward

That delta includes the single-hart scalar call, DCache invalidate/flush, and
all-core barrier. The cost is small once per forward but avoid placing
`CppScalar` inside per-layer or per-token hot paths; compute each distinct
capacity's wrapped position once at graph/schedule scope.

## Rules

- Operands/outputs must be `(1,)` `int32` scalar ports.
- Provide `py_fn` for Python reference execution.
- Keep raw `valid` in the graph ABI; add the scalar only as an internal graph
  value operands to stages.
- For production Qwen4, one scalar per distinct cache capacity per forward:
  main KV and QSA compressed cache share the same token ring capacity, so one
  modulo covers both.
