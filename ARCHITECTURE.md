# VirtualGPU architecture

## Where things are

| Folder | What is in it |
| --- | --- |
| `src/`, `include/` | The simulator engine shared by every GPU |
| `nvidia/`, `amd/`, `intel/` | Each vendor's libraries, GPU profiles, tests and documents |
| `turbo/` | Reserved for Turbo mode; empty today ([Simple and Turbo](docs/modes.md)) |
| `docs/` | User guides; `docs/ci/`, `docs/accuracy/`, `docs/design/`, `docs/numerics/` and `docs/perf-design/` are for contributors |
| `tests/` | Tests that belong to no single vendor |
| `tools/`, `scripts/` | Measuring and checking tools; building, installing and packaging |
| `ci/`, `.github/`, `docker/`, `packaging/` | CI helpers, workflows, the container image, pip and conda packages |

## The layer stack

The non-negotiable structural rule: **no per-SKU emulators.** One shared
engine, parameterized by data.

```
vendor frontend            libvgpucuda, libvgpucudart (CUDA driver and runtime APIs),
        |                  libamdhip64 (HIP) and the HSA runtime
architecture semantics     PTX -> AST, SASS decoder (NVIDIA); GCN/CDNA/RDNA decoder (AMD)
        |
common CPU engine          SIMT warp interpreter + virtual memory + scheduler
        |
device profile             nvidia/profiles/*.yaml, amd/profiles/*.yaml  (data, not code)
```

An H100 and an H200 differ only in their profile data. Hopper and Blackwell
differ in feature gates over the same interpreter. NVIDIA and AMD differ
in frontend + ISA, but share the execution engine and memory model (wavefront
width 64 is a parameter, not a rewrite: the interpreter takes a warp size of
8, 16, 32 or 64 and refuses any other; a launch may pick its own width with
`LaunchConfig::warp_size`).

## Fidelity levels

- **L1 Discovery** — devices exist, enumerate, report properties. (Working)
- **L2 Runtime behavior** — contexts, memory, copies, streams, events, graphs,
  errors. (Working)
- **L3 Compute** — PTX and SASS kernels (NVIDIA) and GCN/CDNA/RDNA code (AMD)
  execute functionally on CPU. (Working; every gap fails loudly)
- **L4 Ecosystem** — cuBLAS/cuBLASLt/cuDNN/cuFFT/cuRAND/cuSPARSE/cuSOLVER/NCCL/NVRTC/NPP/nvJPEG
  and the other vendor libraries are implemented and verified against hardware
  (nvidia/docs/libraries.md); PyTorch runs on top (nvidia/docs/pytorch.md,
  amd/README.md). [docs/status.md](docs/status.md) has the current state.

## Repository map

Vendor-neutral engine at the top; everything specific to one vendor under its
own folder.

```
include/vgpu/…, src/          the engine, shared by every vendor
  core/      profiles, registry, restricted-YAML, device memory, errors
  ptx/       lexer, parser, AST, and the AST builder (builder.hpp) that other frontends make kernels with
  exec/      SIMT interpreter, scheduler              (common CPU engine)
  runtime/   Device/Runtime facade (primary-context model)
  sass/      SASS decoder and engine, and its pre-decoded tier
  simd/      vector kernels for lane arithmetic
  capi/      C API (vgpu_regs.h)
  cli/       vgpu binary (shell, smi, run, test, config, ncu, ...)
tests/       unit/ framework/ kernels/ workloads/ e2e/ ...   engine tests and the pantheon workloads
scripts/     build, test, run, doctor, deps
tools/       bench.sh (interpreter throughput), bench/, verify/, probes

nvidia/                       NVIDIA GPUs and CUDA
  src/       libvgpucuda (driver API), libcudart, NVML, CUPTI, NVENC, vendor libraries
  include/   vgpu_cuda.h — clean-room driver-API subset header (public ABI)
  profiles/  one YAML per GPU; id nvidia/<name>
  third_party/  public NCCL, NVENC and NVDEC headers (cuDNN's are fetched at configure time)
  tools/     nvidia-smi, nvcc, vgpu-ptxas, profile characterization and verification
  tests/     e2e/ conformance/ c_harness/ unit/ pytorch/
  docs/      cuBLAS, CUPTI, dark API, JIT, libraries, SASS, textures, ...

amd/                          AMD GPUs and ROCm
  profiles/  one YAML per GPU (Instinct and Radeon); id amd/<name>
  tools/     rocm-smi, amd-smi, rocm_agent_enumerator, characterization
  src/       the HIP runtime, HSA, ROCm SMI and AMD SMI libraries, the GCN/CDNA/RDNA engine
```

A frontend that does not read PTX text (a SPIR-V lowering, a test) builds its kernels with
`ptx::KernelBuilder` and `ptx::ModuleBuilder` (`include/vgpu/ptx/builder.hpp`), hands the module to
`Device::load_built_module`, and launches through the same `Device::launch` as everything else. The builder and the
PTX parser share one finalisation path (`finalize_function`, `finalize_module`); the one PTX-only rewrite, mul/add
contraction, is not in the builder's. A launch picks its own warp width (`LaunchConfig::warp_size`), and may carry a
global offset and a work dimension count (`%global_offset_*`, `%work_dim`) and work-group memory arguments
(`ParamDecl::local_mem`): the inputs OpenCL and SPIR-V kernels expect.

Three AST-only operations serve such frontends (the PTX parser never makes them): `OpLibm`, the OpenCL.std host-library
math functions computed by the host C library at f16, f32 or f64 (`include/vgpu/exec/libm.hpp` states which libm
calls are made and what is deterministic: libm-accurate, not bit-exact with any GPU's math library); `OpRedux`
extended with float and integer-multiply reductions, inclusive and exclusive scans and clustered reductions over a
warp's active lanes in increasing lane order; and `OpWgCollective`, a work-group reduce, scan or broadcast built on
the same rendezvous as `bar.red` and combined in increasing linear thread id, so its result does not depend on the
warp width or the schedule. A new `Op` alternative needs an entry in the `Op` variant (`ast.hpp`), a dispatch in
`Interpreter::dispatch` (or in `step`, for an instruction that waits like a barrier), and the generic member names
`dst`, `a`, `b`, `c` so that `ptx::collect` in `regalloc.cpp` sees its registers.

C++20, CMake, **zero external dependencies** (hand-rolled restricted-YAML +
micro test framework) so a bare CI container can build it.

### Why C++ (vs Rust)

The deliverable is a C-ABI `libcuda`-compatible `.so`, any future faster
execution tier is written in the same dependency-free C++, and the audience (CUDA shops, CI images) always has a
C++ toolchain. Rust's safety was the counter-argument; we compensate with
bounds-checked accessors everywhere and dense tests. Decided 2026-09-01;
revisit only with a concrete failure mode in hand.

## Key decisions

### D1. Warp-vectorized interpretation (not thread-per-lane)

A warp is the execution unit: 32 lanes advance in lockstep; each virtual
register holds 32 lane values; predicates and activity are 32-bit masks. No OS
threads per GPU thread — a block is a vector of warp states advanced by a
scheduler loop on one CPU thread.

Divergence: a branch that splits the active mask pushes the not-taken
`(pc, mask)` onto a per-warp stack and follows the taken side; when a path
retires (`ret`), the next parked path pops. Reconvergence is min-PC: paths at
the same pc merge and the lowest pc runs next, so `bar.sync` after a divergent
region works. Full IPDOM reconvergence and irreducible control flow remain open
(docs/accuracy/gap-register.md, "Partially implemented").

The interpreter favours plain, checkable code over speed. Correctness,
determinism, and diagnosability outrank speed, and the project keeps zero
external dependencies, so faster execution comes from inside the tree: decoded
forms, lane kernels and fast paths that give the same bits as the general path.
Translating whole kernels to a faster tier, still behind the same
`exec::launch()` boundary and still dependency-free, is studied in
`docs/perf-design/`. Its first step is built for the SASS engine and on by default (`VGPU_TIER=0` turns it off): it runs the straight-line
instructions of a warp through micro-ops decided once per code section (`src/sass/tier*`), inside the interpreter's own scheduling
loop and with the interpreter as the fallback for anything it has no handler for. The rest of the study is not built.

### D2. Scheduling is an abstraction, and always will be

`exec::Scheduler::pick(runnable_warps)` chooses which warp advances at each
yield point (barrier or retirement). The default is deterministic round-robin,
so every run is bit-for-bit reproducible. `VGPU_SCHEDULER=random` (seeded by
`VGPU_SCHEDULER_SEED`) and `VGPU_SCHEDULER=adversarial` (searching legal
orders to break missing-synchronization assumptions) plug into the same
interface without touching the interpreter. This is the foundation of the
"TSan for GPUs" ambition;
nothing in the engine may assume a fixed warp order beyond what a scheduler
provides.

Blocks are spread over host threads, one block per thread at a time, and each
block keeps its own scheduler. `VGPU_THREADS` sets the count (default: every
core); `VGPU_THREADS=1` runs them sequentially in fixed order, a legal schedule
and the one the determinism contract below is stated for. The threads are a
pool made on the first launch that needs them and parked between launches
(`include/vgpu/exec/worker_pool.hpp`), not created per launch; a launch still
gets exactly as many as before, all alive together, and a one-thread launch
runs on the calling thread without touching the pool. Blocks on different
threads can share global memory, and kernels rely on it (CUB's decoupled
look-back spins on flags other blocks publish), so the engine follows the GPU
memory model rather than assuming one thread:

- An aligned scalar global load or store is a relaxed atomic on the backing
  bytes. It is never torn, and it is not a C++ data race. On x86 this is the
  same single instruction a plain copy was.
- `membar`/`fence` are host `seq_cst` fences; `ld.acquire` and `st.release`
  carry acquire and release fences. A fence is not a barrier.
- Atomics that can cross blocks take a striped lock.

The threads CI job runs the whole suite under ThreadSanitizer to hold this.

### D3. Virtual memory is sparse, monotonic, and paranoid

- Device VAs live in 16 one-TiB windows from `0x2000'0000'0000`, clear of the
  stack and shared libraries (`0x7f…`), a program and its heap (`0x55…`) and
  the engine's private windows (`0x6ff…`); a host pointer passed as a device
  pointer is diagnosed by range, and the range is bounded on both sides.
- Backing is 64 KiB chunks materialized on first write: profiles can claim
  any VRAM size regardless of host RAM. Untouched device memory reads as
  **zero, deterministically** (real GPUs: undefined — documented divergence).
- VAs are never reused, so use-after-free stays detectable process-lifetime.
- Every access is bounds-checked; overruns into alignment padding are
  classified as overruns, not unknown pointers. Diagnostics carry allocation
  base/size, kernel, PTX line, lane, and profile — they are a product
  feature, not debug leftovers.
- Documented deliberate divergences from real hardware, all in the direction
  of catching bugs: deterministic zero-fill, trapping misaligned access.

  Integer division by zero used to be one of them and no longer is. The
  reasoning was that a div-by-zero in a kernel is almost always a bug; real
  code falsified it. ggml's flash-attention passes zero for a stride the
  configuration does not use, takes a remainder from it, and discards the
  answer -- so trapping made those kernels unrunnable over arithmetic that was
  never going to matter. It now follows the hardware, deterministically: an
  all-ones quotient and a remainder of the dividend. `VGPU_STRICT=1` (or
  `--strict`) restores the error for a debugging run.

  The general lesson is the one the register analysis taught earlier: a
  divergence that catches bugs is only worth having while it does not also
  reject correct programs. Compilers emit arithmetic whose result is dead, and
  a simulator that judges every instruction as if its result mattered will
  refuse code that hardware runs. Reading an undefined register is the same
  story -- it now reads as zero, and the diagnosis moved to the point where
  such a value would become a result: an address, a branch condition, or a
  store.

Host is assumed little-endian 64-bit (static_assert-able; scalar loads use
memcpy semantics).

### D4. Profiles are data; unverified data is labeled

Profiles hold only functionally visible properties (limits, capabilities,
sizes) — no timing-model inputs such as bandwidths or cache sizes. A profile
carries `verified: false` until the hardware-characterization suite (physical
GPUs as oracles) confirms each value; 15 NVIDIA and 3 AMD profiles are
verified today ([docs/status.md](docs/status.md)). The CLI prints the caveat for the
rest, whose values come from public vendor documentation only. The restricted-YAML subset is documented in
`include/vgpu/yamlish.hpp`.

Intel Xe parts (`intel/profiles/*.yaml`, for PantheonZE's SPIR-V execution backend) are the third vendor. They
are spec-derived, never verified, and say which of their values are stand-ins the engine needs in order to run
(`placeholders:`). `load_gpu()` finds them and `available_engine_gpus()` lists them; `available_gpus()` does not,
because the register database, telemetry and monitors have nothing for them. An engine multiprocessor is an Xe
core: its shared local memory is the work-group limit (384 KiB on Crescent Island, 128 KiB on the Battlemage
parts, from the open-source compute runtime), and the register file, thread and block ceilings are derived from
the profile's `xe:` section (EUs, threads per EU, GRFs per thread, sub-group widths). A launch at a sub-group
width the profile does not list is refused.

### D5. Errors: stable codes + rich text, and no silent gaps

One exception type (`vgpu::Error`) with a stable `Err` code (tests and the C
shim switch on it) and a human message built where the context lives. Layers
*rewrap* — parse errors gain kernel names, launches gain lane/profile — the
code survives rewrapping. The C ABI maps codes onto documented `CUresult`
values (kernel-side faults → `ILLEGAL_ADDRESS`; emulator gaps →
`NOT_SUPPORTED`) and prints the full message to stderr, because a bare enum
would waste the diagnosis.

Unsupported ≠ broken: anything outside the implemented subset (PTX
instruction, API, attribute) fails loudly, naming exactly what was missing.
Silent wrong answers are the one unforgivable bug class in an emulator.

### D6. Two shims: documented runtime API over undocumented dark API

To host unmodified nvcc binaries we provide `libvgpucudart` — a drop-in
`libcudart.so.13` implementing the **documented** CUDA Runtime API plus the
documented nvcc host-registration ABI (`__cudaRegisterFatBinary`,
`__cudaRegisterFunction`, `__cudaPushCallConfiguration`, `__cudaGetKernel`,
`cudaLaunchKernel`). A chevron launch lowers onto these; our runtime pulls the
embedded PTX out of the fatbin and runs it on the SIMT engine. This is the
supported path and requires the app to link *shared* cudart.

The alternative — letting NVIDIA's *static* cudart run and satisfying it from
our `libcuda` — means implementing `cuGetExportTable`, a set of **undocumented,
version-specific, integrity-checked** vtables ("the dark API"). We implemented
enough to watch cudart bootstrap, but chose the documented runtime API as the
primary interface: it is stable, legible, and clean-room. Static-cudart hosting
was investigated and is blocked (nvidia/docs/dark-api.md); it stays future work. The rule this encodes: prefer a
documented interface we can maintain over an undocumented one we must chase.

The same rule decides where each JIT framework meets us. All three compile to
PTX, so the question is only whether a framework will hand it over:

- **Numba** assembles its PTX through `cuLinkCreate`/`cuLinkAddData`/
  `cuLinkComplete`. We implement that family by merging the PTX inputs and
  returning the merged text as the completed image: on hardware the link step
  produces a cubin, and here the "cubin" is PTX, because that is what
  `cuModuleLoadData` loads. Nothing is faked -- `cuLinkComplete` really does
  yield something the loader accepts.
- **Triton** goes one step further and runs `ptxas` itself, so what arrives is
  a cubin. `vgpu run` and `vgpu shell` point Triton at `nvidia/tools/vgpu-ptxas`,
  which writes the PTX where the cubin would go, so Triton's pipeline ends at
  PTX (`nvidia/tools/vgpu_triton.py` does the same through Triton's documented
  stage hook). The SASS engine runs real cubins too, but Triton's kernels are
  checked on the PTX path (nvidia/docs/jit.md).
- **CuPy** links the runtime statically, so it never reaches either path; it
  needs the dark API above.

Two ABI subtleties that bit us and are now guarded:
- `cudaDeviceProp` is version-specific. The shim's copy MUST match the toolkit
  that compiled the app, or field writes land at the wrong offsets and smash
  the caller's stack. The build derives the ABI header from the `nvcc` on PATH
  (not a stale system copy) and `static_assert`s the struct size.
- CUDA 12.4+/13 lowers chevrons through `__cudaGetKernel` + `__cudaLaunchKernel`
  (a `cudaKernel_t` handle), not only the classic `cudaLaunchKernel(func, …)`.
  Both entry points are provided.

### D7. Address spaces are windows, not aliases

PTX `.shared` and `.local` addresses are **offsets within their space**, not
generic addresses: `mov.u32 %r, sharedvar` yields a 32-bit offset, and `cvta`
converts to/from the generic space. VirtualGPU models this with two reserved
VA windows (`kSharedVaBase`, `kLocalVaBase`); space-tagged accesses add the
window base, `cvta.<space>` adds it, `cvta.to.<space>` subtracts it, and
generic accesses route by address range. `.global`/`.const` already alias the
flat device VA range, so those conversions are identity.

Getting this wrong is silent: an early version treated every space as an alias,
so a 32-bit `st.shared [%r]` truncated a 64-bit pointer and wrote through
address 0. Shared memory is per-block and **zero-initialized** (hardware leaves
it undefined) — another deliberate determinism divergence.

### D8. Tensor-core fragments: the hardware's layout

PTX explicitly leaves the mapping of matrix elements to `wmma` fragment
registers **unspecified**, but programs observe it: `frag.x[i]` is an ordinary
array, and tiny-cuda-nn masks an accumulator with the elements of an A fragment
(`acc.x[i] *= (a.x[i] > 0)`), as CUTLASS epilogues and hand-written kernels do.
A layout of our own broke exactly that (pantheonsim #550), so every fragment of
every shape and type holds its elements where an RTX 3060 (sm_86) puts them: the
distribution of the `mma.sync` fragments the tensor core takes, listed in
`wmma_hw_slot` (`include/vgpu/ptx/ast.hpp`), measured by loading a matrix of
element indices through `nvcuda::wmma::load_matrix_sync` and reading every
fragment element back. `nvidia/tests/e2e/wmma_fragment_layout.cu` states the
same layout a different way and passes on the card and on both engines.

Not measured: Volta (sm_70), whose layout may differ, and not modelled: the contents of the
duplicated halves of an f16 A or B fragment that a program rewrites element by
element (the duplicate is read back as the last of its slots).

### D9. Clean-room ABI discipline

`vgpu_cuda.h` is written from NVIDIA's public driver-API documentation;
numeric values (error codes, attribute ids) follow the documented ABI so real
headers/binaries agree, but no proprietary header text or code is copied.
The same policy applies to the NVML, HIP, and ROCm-SMI surfaces.

## Differential testing

The characterization suite runs identical micro-tests on physical GPUs
and their virtual profiles, diffs observable results, and turns every
divergence into a regression test + a profile fix (`nvidia/tests/conformance/`,
`nvidia/tools/`). Its reach is still partial: the verified profiles and the
vendor libraries are covered, the rest of the profiles and a conformance
database are open (TODO.md):

```
generated CUDA/PTX micro-test -> real H100 ---+
                              -> vgpu H100 ---+--> diff -> conformance DB
```

Architectural accommodations that make it work: deterministic execution
(diffs are meaningful), profile-driven behavior (fixes are data edits),
stable error codes (comparable outcomes), stats from every launch.

## Determinism contract

Same binary + same inputs + same profile + same scheduler ⇒ identical device
memory afterward, identical errors, byte-for-byte. Anything that would break
this (address randomization) must be opt-in. Host-thread parallelism is on by
default because it only changes results for kernels whose output depends on
block order -- float atomics, races -- and `VGPU_THREADS=1` turns it off.
