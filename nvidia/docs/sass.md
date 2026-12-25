# SASS: NVIDIA machine code

VirtualGPU runs a kernel's SASS -- the machine code the GPU itself executes --
whenever the binary carries SASS the simulated GPU can run, as the real driver
does. PTX is the fallback: it is JIT-compiled (here, interpreted) when there is
no suitable SASS, and it stays the path for programs that ship only PTX.

This replaces an earlier policy of executing PTX only. Running SASS is what
puts the simulator at the level the hardware works at: 255 physical registers
per thread and their allocation, predicate and uniform registers, convergence
barriers, the constant banks the driver fills, and the exact instruction
sequence ptxas chose -- including whatever ptxas got wrong. It is also what
lets SASS-only programs run at all.

## Sources

SASS is not documented by NVIDIA. Everything here comes from public material
and measurement, never from disassembling NVIDIA's driver or runtime:

- **Encodings**: Mesa's NAK compiler (`src/nouveau/compiler/nak`, MIT), which
  emits SASS for Volta and later and is itself checked against nvdisasm; and,
  for instructions NAK does not emit, NVIDIA's public disassembler.
- **Decode oracle**: `nvdisasm` / `cuobjdump -sass`, shipped with every CUDA
  toolkit. The decoder is checked instruction by instruction against it over a
  corpus (below), the way the AMD decoder is checked against llvm-objdump.
- **Execution oracles**: the simulator's own PTX interpreter, already checked
  against hardware, running the PTX of the same kernel -- a binary carrying
  both must produce the same results either way; and a physical RTX 3060
  (sm_86) for instruction semantics, bit for bit.

## Architecture

```
fatbin -> cubin (ELF) loader -> decoder (per-arch tables) -> SASS warp executor
            .nv.info: params, regs,          |                    |
            shared, EXIT offsets        disassembler         memory, textures,
            relocations, constants     (checked vs nvdisasm)  runtime: shared with
                                                               the PTX interpreter
```

- **Selection** (`driver_api.cpp`, `runtime_api.cpp`): a fatbin's ELF image for
  the device's architecture wins over its PTX, by the driver's rules: `sm_XY`
  SASS runs on the same major at minor Y or newer; `sm_XYa` only on XY (an
  `sm_100a` cubin is no candidate on a B300, 10.3, or a Vera Rubin, 10.7, and
  the fatbin's plain PTX, when it has some, runs there instead). Whether a
  cubin is `a` is not in `e_flags` from CUDA 13 on: it is the record with attribute 9 in
  `.nv.compat` (1 for `a`, 0 for plain and for `f`). CUDA 12.8's ptxas writes no such
  record and sets bit 3 of e_flags' byte after the architecture instead. Both are read
  (measured on cubins CUDA 12.0's, 12.8's and 13.0's tools write).
- **Loader**: kernel sections `.text.<name>`, per-kernel attributes from
  `.nv.info.<name>` (parameter layout, register count, shared memory, barrier
  count), constant sections, globals and relocations.
- **Kernel handle**: a SASS kernel is an ordinary `ptx::EntryFn` (name,
  parameter sizes, attributes) with the decoded code attached, so everything
  above the launch -- argument marshalling, occupancy, attributes -- is shared.
- **Executor**: a warp is 32 lanes; state is the architectural state: R0-R254
  (RZ), P0-P6 (PT), UR0-UR62 (URZ), UP0-UP6, the convergence barriers of
  BSSY/BSYNC, special registers, and the constant banks (c[0x0] holds the
  launch: grid and block sizes, the stack, and the parameters). Scoreboards and
  stall counts in the control bits are timing, which VirtualGPU does not model;
  every instruction completes before the next.

## Selection and fallback

A binary's fatbin is searched for an ELF image the GPU can run (above). The
SASS executor then checks every instruction of it: an image with one the
executor does not run is passed over for the fatbin's PTX when there is PTX,
so a program keeps working while the SASS path grows; with no PTX the image
runs and the kernel reports the instruction it stopped at. A binary with SASS
only for another architecture and no PTX gets `cudaErrorNoKernelImageForDevice`,
as on the hardware. So does one whose PTX is for a newer architecture than the
GPU (PTX runs on newer GPUs, never older ones): that PTX is no fallback for SASS
the executor cannot run, and the SASS runs. When several translation units
register the same host stub (a template kernel instantiated in a unit built for
sm_80 and sm_90 and in another for sm_90 alone), the module this GPU has code for
is the one used, whichever registered last (`e2e_multiarch_modules`).

| Variable | Effect |
| --- | --- |
| `VGPU_SASS=0` | PTX whenever the binary has it |
| `VGPU_SASS=1` | the SASS even where the executor lacks something (to find what) |
| `VGPU_SASS_LOG=1` | say which code each module runs, and why a fallback happened |
| `VGPU_SASS_REFUSE=<op>` | treat an op as unsupported (tests the fallback) |
| `VGPU_SASS_TRACE=<warp>` | every instruction that warp of block (0,0,0) runs, with its results; after a BSSY, BSYNC, BREAK or BMOV, the masks of barriers B0 to B5 |
| `VGPU_SASS_TRACE_KERNEL=<text>` | only in kernels whose name holds the text |
| `VGPU_SASS_TRACE_BLOCK=<x>` | block (x,0,0) instead of block (0,0,0) |
| `VGPU_KERNEL_DIGEST=<file>` | per launch, hashes (and NaN/Inf counts) of the memory its arguments reach: run once with `VGPU_SASS=0` and once without, and `diff` names the first kernel that differs |
| `VGPU_KERNEL_DIGEST_DUMP=<dir>` | with the digest, each allocation's bytes too, as `<dir>/<launch>.<address>`: `cmp -l` of two runs' files for the differing allocation names the bytes (which a hash cannot) |

## Coverage

Every generation from Turing to Blackwell runs, sm_75 through sm_120a:

| Target | Profiles | What its SASS adds, and runs here |
| --- | --- | --- |
| sm_75 | T4 | the base: integer/float ALU, memory, control, textures and surfaces, HMMA/IMMA |
| sm_80, sm_86, sm_89 | A100, A10, RTX 3060/3080 Ti, L4, L40S | LDGSTS, LDSM, REDUX, bf16/tf32/fp8/sparse MMA, sm_80's mbarriers (ATOMS.ARRIVE) |
| sm_90 | H100, H200, GH200 | clusters (UCGABAR, distributed shared memory, st.async, red.async), mbarriers (SYNCS), TMA (UTMA*, UBLK*: tile, im2col, multicast, reductions), warpgroup MMA (HGMMA/IGMMA/QGMMA/BGMMA), stmatrix, setmaxnreg, collectives, vector atomics and reductions (REDG/ATOMG `F32x2`/`F32x4`/`F16x4`/`F16x8`/`BF16x4`/`BF16x8`: PTX `atom`/`red` `.v2`/`.v4`/`.v8`) |
| sm_100, sm_103 | B200, B300 | the uniform float datapath, tcgen05 (LDTM/STTM, UTC*MMA of every kind, UTCCP, UTCSHIFT, the Tensor Memory allocator), TMA gather4/scatter4 and CTA pairs, cluster launch control |
| sm_120 | RTX 5090 | sm_120's integer and float forms, block-scaled MMA |

Instructions the executor does not run, and so leave a kernel to its PTX:
`LDGMC` (multimem: it needs a multicast object, which `cuMulticastCreate` and the
rest do not make here, and the PTX engine has no multicast memory either), TMA's
`im2col::w` modes (nor does the PTX engine: the halo walk is in the ISA's figures
only), texture fetches with a LOD bias or clamp (`TEX.LB`, `.LC` -- ptxas emits
none from PTX, whose `tex` has no such operand) and per-texel gather offsets
(`TLD4.PTP`). A `WARPSYNC.COLLECTIVE` reached from different code paths of
one warp is refused when it happens: what the hardware does with the lanes then is not in
any document, and no PTX this was tried with produced one.

What does run, besides the plain forms: texture fetches with an offset (`.AOFFI`, the
packed register after the LOD), a depth reference (`.DC`), a residency predicate and
half-precision results (`.F16.RN`, before sm_90); `SUST.P`; and a cooperative launch
(`cudaLaunchAttributeCooperative`) of clusters, every block resident, each cluster with
its own barrier and distributed shared memory; and, on sm_120f, the packed integer
`VIADD`/`VIMNMX` forms (a lane at a time: 8- and 16-bit lanes, `.SAT`, negated A,
`.RELU`; derived from ptxas output for the PTX forms, compared with a host loop,
not checked against a card). `executes()` lists the opcodes the
executor runs; a decoded opcode outside it (`F2IP`, `JMP`, `LDGMC` --
no decoder produces the first two) takes the kernel to its PTX, and the "not
implemented yet" faults at the foot of the instruction groups are unreachable for
the ones it lists.

The PTX interpreter runs all four [`mad.wide` types](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#integer-arithmetic-instructions-mad):
`.s16`, `.u16`, `.s32` and `.u32`. The addend and destination are twice as wide as the multiplicands: 32 bits for the 16-bit forms,
64 bits for the 32-bit forms. The sum wraps at the destination width.

On sm_90, sm_100 and sm_103, SASS `VHMNMX` takes the minimum or maximum of three inputs independently in each packed FP16 or BF16 half.
The final predicate selects minimum when true and maximum when false. The supported forms include `.FTZ` and `.NAN`. CUDA 13.5 `ptxas`
and `nvdisasm` identified the encoding; the arithmetic was checked in simulation, not on a card. `VHMNMX.XORSIGN` is refused by name
because its three-input sign behaviour has not been verified. A binary with PTX can fall back to that path.

Blackwell's packed fp32 (`FFMA2`, `FMUL2`, `FADD2`, sm_100 and sm_103: what ptxas emits for `fma/mul/add.{rn,rz,rm,rp}{,.ftz}.f32x2`;
sm_120 lowers the same PTX to scalar instructions) runs on SASS, with the register-pair, one-register-for-both-lanes (`.F32`), immediate and
uniform-register operand forms, the swizzles (`.F32x2.LO_HI`), `|x|`, `-x` and `.NP` (the second lane's sign opposite to the first's). Each
lane is the arithmetic of the PTX engine's `f32x2` (`vgpu/exec/f32x2.hpp`, shared by the two engines; a NaN result is the canonical
`0x7fffffff`). Forms nothing here knows the meaning of (`.FMZ`, both swizzle bits, an immediate without the `.F32` bit) are left to the PTX
engine. The encodings are derived from nvdisasm's output, in `docs/perf-design/round10-ffma2.md`; none of it has been checked on a card.

Dynamic parallelism runs on SASS as on PTX. A program using it links CUDA's
device runtime library into its cubin; the loader resolves the relocations
that brings (`R_CUDA_G64`, function descriptors: a kernel's descriptor is its
code address), and the device runtime's public entry points
(`cuda_device_runtime_api.h`, listed under "Device runtime" below) run as
builtins in place of the library's code, whose own calls into the driver
(`__cuda_syscall_*`) are left to fail, by name, if anything reaches them. Both
engines decode their calls their own way -- a PTX call slot, a register pair --
and hand them to the half they share, `include/vgpu/exec/devrt.hpp`.

### Device runtime

A kernel can call what `cuda_device_runtime_api.h` declares, under the names
CDP2 compiles to (`__cudaCDP2<Name>`, CUDA 12 and 13) or, built with
`-DCUDA_FORCE_CDP1_IF_SUPPORTED`, CDP1's (`cuda<Name>`); both engines answer
both. What each call does and returns, errors included, was measured on an
RTX 3060 with CUDA 13.0's and 12.0's toolchains (the library's own symbols
are public; no NVIDIA binary was disassembled). The measurements:

| Call | On the card |
| --- | --- |
| `<<<>>>`, `cudaLaunchDeviceV2` | `cudaGetParameterBufferV2` always hands out a buffer, whatever the configuration; the launch validates: a zero dimension, a block of more than 1024 threads or a block `z` of 65, a grid `y` of 65536, shared memory past the opt-in maximum (49153 bytes until the host raised the kernel's `cudaFuncAttributeMaxDynamicSharedMemorySize`, 101376 after) and a block past `__launch_bounds__` all return `cudaErrorInvalidConfiguration` (9) and set the thread's last error. A buffer launched twice launches twice. |
| pending launches | the grids launched and not yet complete (queued, running, or waiting for children) are bounded by `cudaLimitDevRuntimePendingLaunchCount`, never below 32 (limits 0, 1, 10, 31 and 32 all stopped at 32); the launch past it returns `cudaErrorLaunchPendingCountExceeded` (69). A chain of grids each launching the next therefore stops at the limit plus one level (2049 grids by default); there is no nesting limit of 24 (that was the synchronization depth). Launching without ever waiting is fine as long as earlier grids finish. |
| streams | 0 (the block's implicit stream), 1, 2 (per thread), 3 (`cudaStreamTailLaunch`), 4 (`cudaStreamFireAndForget`) and created streams are valid; `5` to `8`, `0x10`, `0x100`, the graph streams and `~0` are `cudaErrorInvalidValue`. The card keeps no record that a stream was destroyed: launching into one, and destroying it again, succeed. `cudaStreamCreateWithFlags` takes 0 and `cudaStreamNonBlocking` only (2, 7 are 1); `cudaStreamDestroy` of 0, per-thread or garbage is 1. |
| events | `cudaEventCreateWithFlags` takes 2, 3, 10 and 11 (no timing is required; the other values of 0 to 15 are 1); recording into a stream that is none is 1; destroying twice is 0. A garbage event handle crashed the kernel, so none is tested. `cudaEventRecordWithFlags` is declared but not in the library: nvlink fails. |
| completion order | a grid is complete when everything it launched is. A tail launch runs after the launching grid and everything else it launched: fire-and-forget grids (before or after the tail launch), grids in named streams, their children, and the tail launches of its children; tail launches run in order. Launches into the block's default stream and a named stream keep their order; an event orders a stream after another. |
| `cudaMemcpyAsync`, `cudaMemcpy2DAsync`, `cudaMemcpy3DAsync` | device to device only: kinds 3 and `cudaMemcpyDefault` work, 0, 1, 2 and anything else are `cudaErrorInvalidMemcpyDirection` (21); a stream that is none is `cudaErrorUnknown` (999); null pointers with data to move are 1; 2D pitches smaller than the width are `cudaErrorInvalidPitchValue` (12). A copy runs in its stream's order, after the grids launched before it and before those after. Host pointers (pinned, managed) with `cudaMemcpyDefault` work too. |
| `cudaMemsetAsync`, 2D and 3D | return success, in stream order, and **write zero whatever the value is** (0x5a, 0xff, 1 and -1 all gave 0; the same on CUDA 12.0's library and driver 596.36). VirtualGPU writes the value: the documented behaviour, and what a program that passes 0 sees on both. A pitch smaller than the width is 1. |
| `cudaMalloc`, `cudaFree` | the device heap, as `malloc` and `free` (`cudaLimitMallocHeapSize`: 7 MiB of an 8 MiB heap, not 8, could be had). 0 bytes is 1 and a request the heap cannot hold is `cudaErrorMemoryAllocation` (2); either leaves `*p` alone. Memory a kernel allocated is there for the next kernel. `cudaFree(nullptr)` is 0, a `malloc`'d block may be freed by it, freeing a local or global variable is a quiet 0, a pointer to nowhere crashes the kernel, and freeing a block twice does too. |
| `cudaFuncGetAttributes` | fills the first seven fields (the three sizes, `maxThreadsPerBlock`, `numRegs`, `ptxVersion`, `binaryVersion`), the same as the host's call for the kernel, and leaves the rest of the struct as it was. A function that is not a kernel crashes. |
| `cudaDeviceGetAttribute` | attributes 1 to 148 give what the host's call gives for them, except 131 (1); 0 gives success and 0; 149 and up are 1. A device that does not exist is 101, and the value is left alone. |
| `cudaDeviceGetLimit` | what the host last set (`cudaDeviceSetLimit`), all seven limits. |
| `cudaDeviceGetCacheConfig` | the host's current configuration. `cudaDeviceGetSharedMemConfig` the bank size (4 bytes). |
| `cudaRuntimeGetVersion` | 6000, from CUDA 12.0's library and 13.0's alike. |
| `cudaOccupancyMaxActiveBlocksPerMultiprocessor` (and `WithFlags`, whose flags are ignored) | the same count as the host's; a block size of 0 or less writes 0 and returns 1. `cudaOccupancyMaxPotentialBlockSize`, which the headers build from these, works in a kernel. |
| `cudaGetErrorString`, `cudaGetErrorName` | the host's text, for every code (0 to 1099 compared), `unrecognized error code` past them, as a pointer into device memory. |
| last error | each thread's own: a failed call sets it, a successful one leaves it, `cudaGetLastError` clears it, and a kernel that ends with one set does not fail its launch. |
| `cudaDeviceSynchronize` | not in CDP2's header: CUDA 12 and 13 reject a kernel that calls it. Built for CDP1 it works on a part before Hopper (the module fails to load on sm_90 and later) and waits for the grids launched by the threads of the calling block, not another block's. |
| not callable | nvcc 13.0 rejects a kernel that calls `cudaStreamCreate`, `cudaStreamCreateWithPriority`, `cudaStreamSynchronize`, `cudaStreamQuery`, `cudaEventCreate`, `cudaEventSynchronize`, `cudaEventElapsedTime`, the synchronous `cudaMemcpy` and `cudaMemset`, `cudaMallocAsync`, `cudaDeviceSetLimit`, `cudaFuncSetAttribute`, `cudaDeviceReset` and `cudaThreadSynchronize`: the device runtime's list is what the header declares. |
| `cudaGetParameterBuffer`, `cudaLaunchDevice` | the older pair works from C++: any buffer size, a null buffer for a kernel with no parameters, the same refusals as `cudaLaunchDeviceV2`. |

How VirtualGPU runs it, which differs from the card only where the card's
choice is not one a program may rely on:

- A child grid runs after its parent grid has finished, in launch order, parent
  block by parent block; its own children run (and its tail launches) before
  the next. All non-tail launches of a grid run before its tail launches. The
  count of pending launches is the card's, kept across the whole tree of
  grids; when it is full, the grids queued so far (the tail launches wait) run
  to completion at once, as the card's would finish while the parent went on,
  so a parent launching thousands of children runs. `cudaDeviceSynchronize`
  (CDP1) runs the calling block's queued grids.
- A parameter buffer is read when the launch is issued (the grid then
  runs from a copy), and a buffer can be launched once, where the card's
  launched it again.
- A copy or fill is queued with the grids, in order, and runs in its place.
  Device-side `cudaMemcpy3DAsync` takes pitched pointers only (a `cudaArray`
  is 1).
- Attributes, limits, the cache configuration and the error strings are
  asked of the library that launched the kernel (the runtime shim, or the
  driver shim for a static cudart), so a kernel sees what its host sees; a
  program that calls the device runtime from a bare engine launch gets
  `cudaErrorNotSupported` for those.

Kernel parameters past 4 KiB (CUDA 12.1 and later, up to 32764 bytes) come
with `KPARAM_INFO_V2` records and sit further into bank 0, past 0x8000, which
the 16-bit bank offsets hold as negative numbers: a bank address wraps in the
bank's 64 KiB.

The tensor map (`cuTensorMapEncodeTiled`) keeps its tile-mode fields where
NVIDIA's descriptor has them -- found with ptxas, one `tensormap.replace` field
at a time -- because SASS rewrites a map in place with plain stores.

## Numerics checked against an RTX 3060

`nvidia/tests/e2e/float_half_forms.cu` (`e2e_float_half_forms`) runs the f32, f16, f64 and tensor-core forms that ptxas lowers to
single SASS instructions with a flush, a saturation, a rounding mode, a NaN rule or a byte permute, over values that break
arithmetic, and hashes each form; both engines at every SIMD level must print exactly an RTX 3060's lines (SASS == PTX == card).
Differences it found and fixed: `.SAT` of a negative zero is +0; `FMNMX` of two NaNs is the canonical NaN; `MUFU` writes the
canonical NaN and `MUFU.TANH` does not flush subnormals; `PRMT.F4E/B4E/ECL/ECR` (selector bits 0-1, and the clamp directions);
`HADD2.F32`, `F2FP.PACK_AB` and `F2F` write 0x7fffffff / 0x7fff for a NaN and `.RELU` of -0 is +0; `DADD/DMUL/DFMA` give the first
NaN of (b, a) (fma: b, c, a), quieted, as the register holds it -- the operand modifiers `-x` and `|x|` do not touch a NaN that
is the answer; the PTX engine's `cvt.rmi.ftz` of a negative subnormal, f64 `min/max` of two NaNs (b's) and of a signed zero, and
its f64 add/mul/fma NaN choice; `VABSDIFF` (`__sad`, `__usad`) was undecoded, so every kernel with one ran on the PTX engine.
`wgmma`, `tcgen05.mma` and `mma.m8n8k4` write the canonical NaN (a NaN used to be whichever the host's scalar add handed on, which
differed between a -O2 and a ThreadSanitizer -O1 build) -- derived from the HMMA rule and the PTX documentation, no card has
`wgmma` or `tcgen05`.

The tensor core of an RTX 3060 does not sum its products one at a time: chunks of 8 (tf32: 4) exact products plus the accumulator
are aligned to the largest frame position, truncated at 2^(top - 25), added exactly and truncated to f32 (rounded to nearest to
f16 for an f16 accumulator). That is measured, 100% of 106496 results of wmma and mma.sync in f16, bf16 and tf32 with f32 and f16
accumulators, and implemented for sm_86 profiles and cubins in `include/vgpu/exec/tc_ampere.hpp` (scalar and AVX2, checked
against each other and against the card: `test_tc_ampere`, `simd_lane_forms`, `float_half_forms`). Other architectures keep the
sequential f32 sum (not measured); so do the sparse and `m8n8k4` forms.

`VGPU_TC_EXACT=0` switches the model off, on both engines: the f16, bf16 and tf32 sums of sm_86 are then the sequential f32 ones the
simulator used before (bit for bit, `simd_lane_forms.{sass,ptx}.tcseq.txt` pin them; the only other difference from the earlier release is
that PTX `wmma` truncates a tf32 operand as it is read, which is a separate fix and not switched). It is read at each launch, in the
interpreter's `refresh_modes` and in the SASS executor's constructor, through `tc86::applies` (PTX) and `tc86::exact_enabled`
(`HMMA`, the kernel's sm_86 bit and the general form). The pre-decoded tier has no `HMMA` handler, so the interpreter, which the tier
leaves it to, is the only place the switch is read. Measured against a fresh r8-a build (`tools/bench/bench.sh --ab`, 9 runs, SASS and PTX): with the switch off the
`wmma` and `mma_ptx` workloads run at 0.99x to 1.01x of r8-a (verdict "same", counters identical); with the model on, `wmma` runs at 0.28x
(SASS) and 0.23x (PTX), `mma_ptx` at 0.28x (SASS) and 1.36x (PTX: its AVX2 form beats the sequential loop). Instruction counters are the
same in both modes (`bench.sh --check-counters` passes with the switch at 0 and at 1).

Since 2026-11-15 the rule is no longer sm_86's alone, and it is chosen by the device, not by the cubin (the paragraphs above describe
how it was first measured and are kept as written). A Tesla T4, an A100, an A10G, an L4 and an L40S print the RTX 3060's lines of
both probes, so compute capability 7.5, 8.0 and 8.9 take the same rule; an H100 sums by the same rule in chunks of 16 products
(tf32: 8), cut at 2^(top - 26), and prints its own lines (`simd_lane_forms.h100.txt`, `float_half_forms.h100.txt`), which both
engines reproduce, as they do 8,388,608 of 8,388,608 results of the card's dump. Blackwell is not measured and keeps the sequential
sum (the published model is behind `VGPU_TC_EXACT=published`). Four corners of the rule in the subnormal range were wrong and are
fixed (a subnormal f32 result is cut, not rounded; a zero accumulator's chunk has an alignment floor; a subnormal accumulator's
position; +0 for a negative sum that rounds to zero); tiles that can reach them, and every f16-accumulator tile, run in the scalar
code. The model per profile, the cards, drivers and dates, and what is still unmeasured: [docs/matrix-numerics.md](../../docs/matrix-numerics.md).
`tc86::device_sum_model` is the one table (since the profiles carry the model it reads the loaded profile's
`numerics.tensor_sum`, which is where the choice is written and tagged with its evidence: [profiles.md](profiles.md), "Numerics
and provenance"; no engine compares a compute capability or an sm number for it); `e2e_simd_lane_forms` and `e2e_float_half_forms` build the probes for sm_75 (`-DNO80`),
sm_80, sm_89, sm_90, sm_100 and sm_120 and hold each profile to its card's file or to the sequential pins.

What stays different from the card: the SFU. `MUFU.RCP/RSQ/SQRT/EX2/LG2/SIN/COS/TANH` are not correctly rounded on the card (rcp,
sqrt, rsqrt and ex2 are within 1 ulp of the correctly rounded result, lg2 near 1 has an absolute error, sin and cos and tanh differ
more, `sin` of a tiny or huge argument is 0), and the simulator computes the correctly rounded function; the special values (zero,
subnormal, infinity, NaN, a negative root or logarithm) agree and are what the test hashes. Reproducing the card's tables needs a
measurement of every mantissa (2^23 per function) and a compact form to keep them: not done.

What that means for a program that calls a math function, against the published accuracy figures of the CUDA math library
(17 of 30 single-precision functions return, at the library's published worst case, a neighbour of the result the published error
implies; all 31 double-precision ones have the published error), the test set that compares a run with a card's line by line
(`tools/numerics/`), and the card run it is prepared for: [docs/numerics/math-functions.md](../../docs/numerics/math-functions.md).
The same test set holds the PTX interpreter to this executor: the interpreter forms `sin.approx` and `cos.approx` (the argument
times 1/2pi, rounded toward zero, in turns), `ex2.approx` and `lg2.approx` without `.ftz`, `rcp.approx.ftz.f64` and
`rsqrt.approx.ftz.f64` (`MUFU.RCP64H`, `MUFU.RSQ64H`: the upper word only) and `rsqrt.approx.f64` the way ptxas expands them, so
a kernel's PTX gives the bits its SASS gives (`test_ptx_approx_forms`, `e2e_numerics_mathfn`); `MUFU` itself is as it was.

## Member masks of the `*.sync` warp instructions

ptxas compiles `__ballot_sync`, `__shfl_sync`, `__match_any_sync`,
`__reduce_add_sync` and `__syncwarp` with a constant mask to the bare
instruction, which ignores the mask. A mask it cannot see through (a
lane-dependent value, a kernel argument) goes through code that checks it at
run time: `R2UR`/`REDUX.OR` and a `BRA.DIV` or `BRA.CONV` choose between the
bare instruction and, when the lanes name different masks, one `WARPSYNC` and
instruction per distinct mask, each over the lanes that named it. A thread its
own mask leaves out traps there ("an illegal instruction was encountered",
715; `__ballot_sync((1u << lane) - 1, p)`, an exclusive prefix, is the usual
way in, and is the HeCBench `bscan` benchmark). Both engines do what an RTX
3060 does, as `e2e_sass_archs`' `sync_masks` pins; the PTX engine reads the
operand to tell the constant from the register (and ptxas's constant
propagation, for a register set once from an immediate). A shuffle from a lane
that is not running it reads 0, not the lane's register. The SASS executor's
`BRA.DIV`/`BRA.CONV` take the whole group when the guard holds for some lanes
of it and not others, and `WARPSYNC` lets out one mask's lanes at a time.

## Tests

- `test_sass_decode`: every instruction in `nvidia/tests/data/sass/<arch>.txt`
  (sm_75 to sm_120a; encoding and nvdisasm's text, gathered by
  `nvidia/tools/sass-corpora.sh` from this repository's CUDA sources,
  PyTorch's CUDA code and the probes in `nvidia/tests/data/sass/probes`, which
  cover each instruction family's forms) decodes and prints back exactly as
  nvdisasm printed it.
- `e2e_sass_path`: which code a binary runs -- SASS by default, PTX as the
  fallback, the overrides -- and that both give the right answer.
- `e2e_multiarch_modules`: one template kernel registered by units built for
  different architectures, on sm_80, sm_89 and sm_90 and in both link orders.
- `e2e_dpx_intrinsics`: Hopper's DPX intrinsics (`__vimax3_s32_relu`,
  `__viaddmax_s16x2`, `__vibmin_u32` ... and the PTX `min`/`max` `.relu` forms)
  against NVIDIA's own host implementations, on SASS and PTX.
- `e2e_minmax_forms`: `min`/`max` in every PTX form against a model of the ISA (and, for the forms sm_86 has, an RTX 3060's
  answers): f32, f16, f16x2, bf16 and bf16x2 with `.ftz`, `.NaN` and `.xorsign.abs`, and sm_100's three-input f32
  `.ftz`/`.NaN`/`.abs` forms, on SASS (interpreter and tier) and PTX. It covers `HMNMX2` (f16 and bf16 pairs, which the SASS
  tier could not decode: a kernel using `__hmin2` or `min.f16` faulted), `FMNMX.XORSIGN` and the three-input PTX form
  (pantheonsim #547 and its siblings).
- `e2e_sass_archs`: 64 program entries (the `progs` list of `run_sass_archs.sh`,
  each built for one architecture or more) for each generation's SASS, sm_75 to
  sm_120, plus Hopper's (wgmma, TMA, tensor maps, stmatrix) for sm_90a and
  Blackwell's tensor core for sm_100a, each run by default -- checked to be
  running its SASS -- and on its PTX; the two must agree.
  `nvidia/tests/e2e/sass_archs.cu` keeps the forms that once ran wrong. The
  dynamic-parallelism programs among them (`dynamic_parallelism`,
  `cdp_device_api`, `cdp1_device_sync` -- built for CDP1, sm_75 to sm_89 --
  and `rdc_device_api`) are built `-rdc=true` with cudadevrt.
  `cdp_device_api` is the device runtime's check: every call above, against
  what the card returned. `e2e_device_runtime` runs it and `cdp1_device_sync`
  alone on four generations.
- Every other CUDA end-to-end test runs on SASS wherever its binary carries
  it, which is the default now.
