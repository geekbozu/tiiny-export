# External-stage kernel using the real TE pipeline

Proof that a device kernel can enter the native XH2 `pipelined_te` path
(`xh2.pipelined_te` -> `xh2.tensor_cmd` / `te_cmd`) as a hand-linked
`tir.ExternalStage` bundle, with weights supplied by the graph instead of the
weight package. This is not a toy add/copy: the kernel is the Qwen4 layer-0
`linear_attn.in_proj_a.weight` projection `2048 -> 32`, SSFP4 weights,
SEFP8 activation, FP16 output.

**Scope limit:** this proves the external device compile/link/load path and
runtime weight plumbing. It does **not** implement the missing fused official
primitives (`gdn_decode_block`, `qsa_sparse_attention`, etc.), whose code and
schedules are absent from the local toolchain/library. Those remain hand-written
raw-command kernel work.

## Verified result

- External bundle built from patched `output.cpp.split_cpp` device sources and
  recompiled locally with `hdplc++` into `block.a`.
- Ran on XH2 ASIC through `tiiny_runtime.load_session` / `run_named`.
- Output is bit-identical to the normal HMCC-built single-linear HMM on the same
  input and weight: `max_abs_diff = 0.0` (`np.array_equal == True`).
- Device latency: median `0.151 ms` (min `0.145 ms`) for the projection.
- Difference vs FP16/PyTorch reference is the normal SSFP4 quantization error
  (`max_abs 0.274`, `rel_l2 0.246`); internal HMM has the same error, so the
  external path itself is exact.

## Recipe

1. Build a weightless `@tir.block` directly using `xh2.PipelinedTeOp` with
   runtime packed weight arguments (not captured constants):
   - activation `x`: `(1,1,2048) fp16`, packed inside the block with
     `lower_activation(ActivationQuantization(bits=8), x, axis=-1)`;
   - `mantissa`: `(1,32,64,16) int8` (low-bit packed SSFP4);
   - `exp`: `(1,1024) uint8`;
   - `scale`: `(1,1024) uint16`;
   - `bias`: `(32,) fp16`;
   - output: `(1,1,32) fp16`.
   Compile it once to get `output.cpp.split_cpp`. The weight transforms are
   already baked into the packed input layouts; do not keep `hmint.weight_transform`
   on runtime operands (it is a compile-time-only ConstantTransform).
2. Patch the emitted ABI for `ExternalStage`:
   - rename kernel/model symbol to a clean unique C++ identifier;
   - drop `kernel.workspaces` (the compiler inserts a zero-size scratch slot and
     leaves a hole in `ports.json`);
   - move result memspace from `100007` to `100006` in both `Model` and kernel
     outputs, and rewrite `getMemSpaceBuffer(100007, ...)` in C++;
   - write consecutive `ports.json` = `[0,1,2,3,4,5,6]` for 5 logical inputs +
     trailing `(1,1,256)` FP16 scratch input + 1 result.
3. Recompile the device objects yourself (not the original cached `block.a`):

   ```bash
   hdplc++ -x hdpl --offload-arch=houmo-m50 -std=c++17 -O2 -DHDPL_CC \
     -DINTRINSIC_MODE -DHM_PLATFORM=2 -fhdpl-device-stdlib=hdpl \
     -fPIC -fno-vectorize -fno-slp-vectorize -ffunction-sections -fdata-sections \
     -I "$TOOLCHAIN/include/Primitive/device" -I "$TOOLCHAIN/include/Primitive" \
     -I "$RUNTIME/include" \
     -DHMCC_IMMUTABLE_CONSTANT_STORAGE -Dsdk_entry=sdk_block_body \
     --hdpl-device-only -c part.cpp -o part.device.o
   llvm-ar rcs block.a 0.device.o 1.device.o
   ```

   Do not compile/archive `main.cpp`; the schedule linker supplies the entry
   wrapper.
4. Bundle exactly `abi.json`, `model.json`, `block.a`, `ports.json`,
   `input_layouts.json`, `output_layouts.json`, `checksums.json` (and optionally
   one fixed `lut.npy`; v1 does not allow arbitrary captured weight constants).
5. Driver graph:

   ```python
   stage = tir.ExternalStage(
       directory=bundle,
       inputs=(x, mantissa, exp, scale, bias),
       output=tir.TensorSpec((1, 1, 32), "float16"),
   )
   builder = tir.GraphBuilder({"x": x, "w": mantissa, "e": exp, "s": scale, "b": bias})
   result = builder.call(stage, *(builder.input(name) for name in ("x", "w", "e", "s", "b")))
   ```

   `tir.prepare(..., ncore=2)` + `.export(out)` produces the HMM/ports. The
   packed weight bytes are passed as graph inputs from the normal quantized
   weight package (or an equivalent packed source).
6. Run with the normal runtime: `load_session(out/output.hmm, wm, ports_path=out/ports.json)`
   and `run_named({"x": ..., "w": ..., "e": ..., "s": ..., "b": ...}, outputs=("y",))`.

## Gotchas

- External kernel input count must be `len(stage.inputs) + 1`: the trailing
  contiguous FP16 `(1,1,256)` scratch port is required by the v1 external ABI.
- `model_name == kernel.name` must match `[a-zA-Z_]\w*`; `model.ncore` and
  `kernel.core_num` must match the `BuildOptions` `ncore`.
- `input_layouts.json` must end with `["NativeLayout", null]` (scratch layout
  then null result layout) and `ports.json` must be consecutive.
- Runtime-packed weight input shapes (e.g. `mantissa (1,32,64,16) int8`,
  `exp (1,1024) uint8`, `scale (1,1024) uint16`) can be dense ND external
  ports even though the original internal constants had blocked encodings; the
  emitted TE copy commands already read those raw packed bytes by address.
- This proves custom device compilation/linking and TE access. It is not yet a
  production exporter path; general production use still needs emitted-code
  generation without brittle slot patching (or direct use of
  `primitive_xh2_pipelined_te`).
