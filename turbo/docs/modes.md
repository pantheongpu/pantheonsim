# Modes

`vgpu-enterprise --mode simple|turbo [--license <file>] [vgpu arguments]` (also `--mode=<name>`).
There are exactly two modes. No flag means `simple`. `--mode` and `--license` (like `--machine-id` and
`--license-info`) are options of the wrapper only **before the first `vgpu` argument**. There they are
consumed and never passed on; if repeated, the last one wins. The first argument that is not one of them is
the first `vgpu` argument: it and everything after it are passed on untouched, so
`vgpu-enterprise --mode turbo run ./train --mode eval` gives `--mode eval` to the program. A `--mode` placed
after a `vgpu` argument does not choose the mode. A missing, empty or unknown value (including the old names
`accuracy` and `speed`) exits 2. Turbo needs a valid license (`docs/license.md`) and exits 3 without one.
Every process the wrapper starts has `VGPU_ENTERPRISE_MODE=simple|turbo` in its environment.

| | `simple` | `turbo` |
| --- | --- | --- |
| Bits | Identical to the open engine and to the card as far as the engine models it: same results, counters, errors and ordering. | **May differ** from simple: tensor-core sums, CPU-native arithmetic, and everything a real card computes differently. |
| License | None. The license file is not read. | Required (valid, unexpired, for this machine, allowing `turbo`). Exit 3 otherwise. |
| Engine switches | `VGPU_MEMO=1`, `VGPU_MEMO_DIR`, `VGPU_JIT=1`, `VGPU_JIT_LINK=1`, `VGPU_JIT_FUSE=1` | Simple's, plus `VGPU_TC_EXACT=0`; the engine turns CPU-native arithmetic on by itself under `VGPU_ENTERPRISE_MODE=turbo`. With a card also `VGPU_HOST_GPU=turbo` and `VGPU_HOST_GPU_HISTORY=1`, and the cache is left out (see below). |
| Says it is turbo | No output of its own. | Two stderr lines at start, unless `VGPU_QUIET` is set: who the license belongs to (`docs/license.md`), then `vgpu-enterprise: turbo mode: results may differ from simple mode (...)`. |
| Needs a card | No. | No. With an NVIDIA card (`/dev/nvidiactl`) kernels run on it; without one turbo is simple plus the tensor-core change and CPU-native arithmetic (`turbo/docs/turbo-cpu.md`). |
| Limits | The accelerators switch themselves off under diagnostics (below). | The same, and the host-GPU limits below. |

## Turbo

Turbo = every offload that may change the last bits: the real GPU if there is one, native CPU instructions otherwise or as well. There is
nothing else to set; `--mode turbo` turns it all on. The CPU path is chosen at start-up from what the CPU and operating system really offer, with a
fallback for each. Plan and bounds: `turbo/docs/turbo-cpu.md`.

What the CPU path may change: the last bits of a result. A zero stays a zero, an infinity an infinity and a NaN a NaN, with these exceptions (each has
a test; the full list with examples is in `turbo/docs/turbo-cpu.md`, "Known turbo differences"):

* A number can become an infinity in three places: a bf16 or tf32 tensor-core sum whose partial sum passes the largest f32 on the way (simple adds a
  chunk exactly and stays finite), and a packed f16 or bf16 multiply-add whose true result is just under the overflow threshold (65520 for f16).
  A product that alone is past the largest f32 is not one of them: turbo fuses it into the sum, as the card's model does.
* A subnormal can become a zero in one place: the bf16 tensor-core sum on hosts with AVX512-BF16 (`vdpbf16ps`) reads a subnormal bf16 operand as
  zero, so the term is dropped, and `subnormal x infinity` is a NaN there.
* A result of `MUFU` within a few ulp of the smallest normal number can be a zero in one mode and that number in the other, and so can `SIN` and
  `COS` within 2^-25 of a turn of a zero of the function (a value of at most 2^-22).

A NaN may carry another sign or payload. With a card, launches that run on it have the card's own arithmetic (below).

## Host threads and the same result every time

Neither mode sets `VGPU_THREADS`. Unset, a launch spreads its blocks over one host thread per CPU the process may use; `VGPU_THREADS=1`
runs the blocks one after another, in order. What that means for results (measured: `docs/performance.md`, "Host threads"; checked by
`scripts/determinism.sh` in the `workloads` workflow):

| Kernel | `simple` | `turbo`, no card |
| --- | --- | --- |
| Blocks share nothing, or only integer atomics that hand nothing back (sum, minimum, maximum, and, or, xor) | Same bits on every run and at every thread count. | Same result on every run and at every thread count. |
| Blocks meet on an atomic that hands a value back (a slot counter, an exchange, a compare-and-swap) or sums floats, read their SM number, or print | One thread: the result of blocks in order, the same every run. Several threads (the default): **one of several results, different from run to run**, as on a card, where blocks also run in no fixed order. The program has no data race, and every such result is a correct one, but it is not one fixed answer. Set `VGPU_THREADS=1` for the result of blocks in order. | Blocks in order at any thread count: the same result every run. Such a launch uses one host thread. |
| Data race between blocks (plain stores to one word; undefined in CUDA) | One thread: one fixed answer. Several: any. | The same as simple. Not covered by the rule. |

So `simple` on several threads is bit accurate for a kernel whose result does not depend on the order of its blocks, and that is what
"bit accurate" can mean for the others too only at `VGPU_THREADS=1`. The wrapper does not pin it: one thread costs the whole thread
speed-up (2.9x on 3 cores in the measurements) for every program, to fix the order for the few kernels that can see it.

Turbo's rule covers the SASS engine, which runs NVIDIA kernels by default. It does not cover the PTX interpreter (`VGPU_SASS=0`), AMD
programs, or a launch that runs on a real card (the card orders its own blocks). Those are untested for this property.

## What the public repo supports

From now on the public PantheonSim repository supports `simple` only: bit accurate, with its own opt-in
accelerators. Turbo (relaxed tensor-core sums and host-GPU offload) is supported in this private repository.
The public engine in `engine/` no longer contains turbo. Turbo's host-GPU code is kept here, in `turbo/`, and is put back onto
a copy of `engine/` when this repository is built (`turbo/docs/turbo.md`). The engine honours `VGPU_HOST_GPU=turbo` only when
`VGPU_ENTERPRISE_MODE=turbo`, which the wrapper sets after the license check; with a plain `vgpu` or in `simple` mode it
prints a message and runs simulated. That covers `VGPU_HOST_GPU=exact` as well as `turbo`: the public simulator has no host-GPU
offload at all (simple means the plain simulator only), and both modes need the licensed `turbo` mode of the wrapper. In
`--mode turbo` the wrapper's default is `VGPU_HOST_GPU=turbo` when a card is present; `VGPU_HOST_GPU=exact` set by the user wins
and runs the bit-exact offload.

## simple

Bit accurate. It also turns on the engine's accelerators that are documented to keep every bit, because
they cost the customer nothing in correctness and make repeated and long runs faster. What was checked in
`engine/docs/cli.md` and `engine/docs/performance.md`:

| Switch | Effect | Why it is in simple |
| --- | --- | --- |
| `VGPU_MEMO=1` | A launch whose kernel, grid, arguments, environment and device-memory history were seen before is not run again; its stored writes, counters and errors are applied. | The engine's own rule: a miss runs for real, anything the cache cannot describe (a profiler, race detector, trace, armed fault, unmodelled memory kinds) restarts the history so nothing false can hit; `VGPU_MEMO_VERIFY=1` re-runs every hit and aborts on a difference. |
| `VGPU_MEMO_DIR=<cache>/pantheonsim-turbo/memo` | Keeps results between runs (`<cache>` is `$XDG_CACHE_HOME`, else `~/.cache`; at most 4 GiB, least recently used removed). | Entries are keyed on content, written with a rename. Left unset (cache in memory only) when there is no `HOME` or the directory cannot be made; simple never fails for that. A cache under the old name (`<cache>/pantheonsim-enterprise/memo`) is renamed to the new place when the new one does not exist. |
| `VGPU_JIT=1`, `VGPU_JIT_LINK=1`, `VGPU_JIT_FUSE=1` | Hot stretches of SASS code are compiled to C++ in the background and cached; linking keeps execution inside generated code across branches; fusing computes float runs in host registers. | Documented as same results, counters, faults and errors as the tier; every object is checked against its checksum and instruction words before it loads. Needs a C++ compiler (without one the engine stays on its normal path; short runs lose 2 to 5 percent to compile time); fusing needs AVX2. |

Interactions, from the engine:

* The cache is off under any diagnostic that needs the real run (race detector, trace, counters tracing, armed
  fault, profiler) and the JIT is off there too; simple then behaves as the plain engine.
* The cache is also off whenever `VGPU_HOST_GPU` is set at all (engine `runtime.cpp`: the cache is attached only
  when it is unset).
* Setting any of these yourself wins: `VGPU_MEMO=0 vgpu-enterprise ...` runs without caching, `VGPU_JIT=0`
  without the JIT.

Not enabled in simple, because they change results or need a card: `VGPU_TC_EXACT=0` and `VGPU_HOST_GPU`.

### Simple clears the switches that change results

Simple is bit accurate whatever the caller's environment holds. These variables are removed from the
environment `vgpu` gets, whatever their value, and the engine's default applies:

| Variable | Why it is cleared |
| --- | --- |
| `VGPU_TC_EXACT` | `0` replaces the card's tensor-core sum model with plain f32 sums; other values pick another model. Different bits for tensor-core code. |
| `VGPU_MUFU_EXACT` | `0` turns the model of the card's approximate-math unit off (`MUFU`, the PTX `.approx` forms, `div.full.f32`). Different bits. |
| `VGPU_PTX_CONTRACT` | `0` stops fusing multiply and add in the PTX engine: each is rounded on its own. Different bits. |
| `VGPU_HOST_GPU` | The engine already refuses it outside turbo, but it prints its own message and drops the result cache. Cleared, simple is the plain simulator with its cache. |
| `VGPU_MEMO_TEST_MUTANT` | A deliberately wrong rule of the result cache, for the engine's tests. Simple turns the cache on, so it must not be reachable. |
| `VGPU_JIT_MUTANT` | Deliberately wrong generated code, for the engine's tests. Read only by an engine built for those tests; cleared all the same. |

If any was set, one stderr line names them (`vgpu-enterprise: simple mode is bit accurate: ignoring ... from
the environment`); `VGPU_QUIET` hides it. Turbo clears nothing: there a value set by the caller wins, as below.

Left alone, on purpose:

* What the engine documents as giving the same bits: `VGPU_JIT*`, `VGPU_MEMO*` (but the mutant), `VGPU_THREADS`,
  `VGPU_EXACT_THREADS`, `VGPU_SIMD`, `VGPU_TIER`, `VGPU_FASTPATH`, `VGPU_FASTCOUNT` and the caches.
* What the caller asks for by name and expects to change the run: the simulated card and its versions
  (`VGPU_GPU`, `VGPU_VRAM_MB`, ...), diagnostics and fault injection (`VGPU_SCHEDULER`, `VGPU_FAIL_*`,
  `VGPU_MAX_STEPS`, `VGPU_RACE`, ...).
* The other `VGPU_HOST_GPU_*` and `VGPU_TURBO_CPU*` variables: they only tune turbo and do nothing without it.

The list was made by reading every `getenv("VGPU_...")` in `engine/` and the engine's `docs/cli.md` and
`docs/performance.md`. It is a list, so a new result-changing switch in a later engine must be added to it
(`src/mode.cpp`).

## turbo

Simple's settings plus what may change bits. Needs the license. Always prints the notice, so a turbo result
is never mistaken for a simple one.

| Switch | Effect | Bits vs simple |
| --- | --- | --- |
| `VGPU_TC_EXACT=0` | Tensor-core sums run one product at a time in f32 instead of the sm_86 model measured on a card. 3.5 to 4.5x faster on those instructions. | **Different** for tensor-core code (random data no longer equals the card's). Identical elsewhere. |
| `VGPU_HOST_GPU=turbo`, `VGPU_HOST_GPU_HISTORY=1` | Kernels the card can run (and that are safe to send) run on the machine's real NVIDIA GPU, with the card's own arithmetic, even for a simulated profile of another architecture. | **May differ** in the last bits: approximate functions, half and tensor arithmetic, atomics, reductions. Long programs gain a lot (open-project A10G figures: FDTD-2D 92 s to 4.3 s); short programs can get slower (every process starts the real driver, 0.2 to 0.5 s). |

Choices the wrapper makes, and why:

* **The card is detected, not assumed.** `VGPU_HOST_GPU=turbo` is set only when `/dev/nvidiactl` exists
  (`VGPU_ENTERPRISE_NVIDIA_DEV` names another path, for tests). Without a card the engine would switch the mode
  off itself ("cuInit failed" or "no device 0", `host_gpu.cpp`), but only after its cache had already been
  dropped (it is dropped whenever `VGPU_HOST_GPU` is set). So without a card the wrapper leaves host-GPU out and
  keeps the cache: turbo then equals simple plus `VGPU_TC_EXACT=0` and CPU-native arithmetic, and the notice says "no NVIDIA card found".
* **With a card, the result cache is dropped** (no `VGPU_MEMO`, no `VGPU_MEMO_DIR`): the engine ignores it under
  `VGPU_HOST_GPU`, and a launch on the card has nothing to store. The JIT switches stay (simulated launches use them).
* **Only NVIDIA.** A card that is present but unusable (driver cannot start, no device 0, a profile that is not
  NVIDIA) makes the engine print `host_gpu: ...; mode off` itself and run simulated; the cache is then lost for
  that run. The notice has already said results may differ.
* **Combinations dropped by the engine, not the wrapper.** Host-GPU is refused, with the engine's message
  `host_gpu: <var> is set and needs the simulator's launches; mode off` (printed even under `VGPU_QUIET`), when
  any of these is on: `VGPU_COUNTERS`, `VGPU_COUNTERS_FILE`, `VGPU_SASS_TRACE`, `VGPU_KERNEL_DIGEST(_DUMP)`,
  `VGPU_HOSTGPU_CAPTURE`, `VGPU_TRACE`, `VGPU_MAX_STEPS`, `VGPU_FAIL_ALLOC/LAUNCH/MEMCPY`, `VGPU_RACE`,
  `VGPU_STRICT`, `VGPU_SCHEDULER` (other than `deterministic`), `VGPU_LOCKSTEP` (`vgpu run --counters`, `--trace`,
  `--race`, `--strict` set them). Turbo then runs simulated with the tensor-core change only. Counters, fault
  injection and the simulator's checks also do not apply to launches that do run on the card. For checks and
  counters use `simple`.
* **Limits of a launch on the card:** memory over `VGPU_HOST_GPU_MAX_MIB` (2048), more threads, registers or
  shared memory than the card has, kernels that call `malloc`, `free`, `assert` or launch kernels, and modules with
  `__managed__` variables stay simulated. A kernel on the card cannot be cancelled: after
  `VGPU_HOST_GPU_TIMEOUT` (600 s) the process ends with status 124.
* **Setting one yourself wins.** `VGPU_HOST_GPU=off vgpu-enterprise --mode turbo ...` keeps the tensor-core
  change and runs without the card (and without the cache: the engine drops it whenever the variable is set);
  `VGPU_TC_EXACT=1` keeps the card's tensor-core model.

Not allowed in either mode, ever:

* Changing a result silently in `simple`. A `turbo` run says so on stderr and in `VGPU_ENTERPRISE_MODE`.
* Faults being hidden. Out-of-bounds, use-after-free and unsupported-instruction errors still fail loudly in the
  simulator (launches on the card have the engine's memory-safety and launch checks).
* Timing prediction. The product has no performance model.

## Choosing a mode

* `simple` to verify numerics, debug, compare against hardware, and for any diagnostic.
* `turbo` for long runs where the card's own values (or a tensor-core sum that is not the card's model) are
  acceptable; confirm important results in `simple`.
