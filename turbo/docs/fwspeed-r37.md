# JAX, TensorFlow and CuPy at the card's speed (round 37 part G, patch 0201)

`VGPU_HOST_GPU_FWSPEED`, on only under `VGPU_HOST_GPU_FRAMEWORKS=1` (patch 0192), which stays off unless set. `VGPU_HOST_GPU_FWSPEED=0` turns all of it off, a list (`spin,zero`) names
the parts to keep. Rig: one A10G (24 GB), 8 vCPU, driver 620.70.10, simulated card `nvidia/a10g`, JAX 0.12.2 (`cuda12`), TensorFlow 2.22.1, CuPy 14.3.0 built from source, 2026-12-25/26.
Which tree each number comes from is in section 6: **the branch head has a later merge than any row or full proof.** Rows use CUDA 12.9 builds, proofs CUDA 13.0.
Everything is measured unless it is marked inferred or estimated. Programs and scripts: `scripts/r37-fwspeed/`. Data: `docs/fwspeed-r37-data/`.

## 1. Result

Medians [min, max] of 5 kept runs after 2 warm ones, in turn; each run is 7 rounds of 50 steps, and its number is the median of the last 5 rounds. "Before" and "now" have `FRAMEWORKS=1`.

| program | native, ms a step | before | now | now, A/A |
|---|---|---|---|---|
| TF MLP, training | 3.520 [3.520, 3.525] | 3.685 [3.675, 3.725] | 3.526 [3.517, 3.528] | 3.525 |
| TF convolution net, training | 6.091 [6.088, 6.103] | 6.531 [6.474, 6.617] | 6.111 [6.100, 6.119] | 6.109 |
| TF transformer, forward | 11.94 [11.94, 11.94] | 197.0 [197.0, 198.2] | 11.89 [11.88, 11.89] | 11.89 |
| CuPy: elementwise, FFT, linear algebra, sort | 6.209 [6.205, 6.222] | 41.52 [40.65, 42.05] | 7.263 [7.243, 7.311] | 7.266 |
| JAX MLP, training | 1.653 [1.652, 1.654] | 2.574 [1.946, 3.280] (with `ALL=1`) | 1.705 [1.702, 1.707] | 1.700 |
| JAX convolution net, training | 4.746 [4.745, 4.749] | 5.502 [5.428, 5.648] (with `ALL=1`) | 4.859 [4.844, 4.864] | 4.851 |
| JAX transformer, forward | 5.527 [5.522, 5.537] | 7.075 [6.324, 7.211] (with `ALL=1`) | 5.650 [5.642, 5.663] | 5.661 |

Seconds from the start of the program to its first result:

| program | native | before, first run | before, later runs | now, first run | now, later runs |
|---|---|---|---|---|---|
| TF MLP | 3.49 | 4.38 (then 50 steps at 439 ms) | 4.35 | 3.85 | 3.85 |
| TF convolution net | 4.15 | 6.39 | 6.37 | 5.12 | 5.15 |
| TF transformer | 4.43 | 8.88 | 7.15 | 4.87 | 4.82 |
| CuPy | 0.84 | 0.93 | 0.93 | 1.16 | 0.92 |
| JAX MLP | 9.44 | **1,236** (defaults, one run); 47.8 (`ALL=1`) | 47.5 (`ALL=1`) | 7.29 | 7.22 |
| JAX convolution net | 2.97 | 38.7 (`ALL=1`) | 39.0 (`ALL=1`) | 3.36 | 3.34 |
| JAX transformer | 10.16 | 37.6 (`ALL=1`) | 38.5 (`ALL=1`) | 6.18 | 6.24 |

- The JAX "before" arm has `ALL=1` because with the defaults the first run spends 20 minutes in the simulator. The one run I let finish took 1,236 s and then ran at 2.10 ms a step. My first estimate to main, over
  40 minutes, was too high.
- With `FWSPEED=0` the new tree runs as the old one (`rows.tsv`, arm `off`). Two JAX programs start sooner under turbo than natively; I did not look into why.
- The 439 ms is from an earlier set of the same rows; the rest of the table is one set, taken on the tree with r37-pr at 2cf8caec3 merged.

The short version (`--small`, 10 steps, autotuner off), one run each, ms a step:

| program | native | turbo now | exact mode, before | exact mode, now |
|---|---|---|---|---|
| TF MLP | 1.87 | 2.85 | 90.8 | 78.1 |
| TF convolution net | 1.73 | 2.77 | 303 | 297 |
| TF transformer | 1.19 | 2.02 | 59.6 | 61.5 |
| CuPy | 2.10 | 3.38 | 35.5 | 35.8 |
| JAX MLP | 0.27 | 0.64 | 169 | 166 |
| JAX convolution net | 0.34 | 0.84 | 233 | 239 |
| JAX transformer | 0.33 | 0.76 | 297 | 302 |

Exact mode gives the same bits in every array before and now. **With small arrays turbo is still 1.5 to 2.5 times slower than native:** the cost of a launch shows when the launch itself is short. This patch does not change that.

`VGPU_HOST_GPU_DEFAULTS=0` with `FRAMEWORKS=1`, one run each: TF MLP 249 ms a step, TF transformer 1,189, CuPy 223, JAX MLP 145; the TF convolution net was stopped after 400 s (`controls.tsv`).

## 2. Where the time went, by time

Costs are from leaving that one part out, all others on (two runs each, `parts.tsv`), except where a row says otherwise.

| cause | program | without the part | with it | part |
|---|---|---|---|---|
| XLA's autotuner queues a "delay kernel" that spins until the host sets a flag. Turbo waited for each launch before returning, so every one ran to its own time limit: seconds in the simulator, 117 ms on the card | JAX MLP, first result | 33.0 s | 7.2 s | `spin` |
| A program's first run starts in the simulator, launch by launch | JAX MLP, first result | 65 to 67 s | 7.2 s | `first` |
| the same | TF transformer | 23.8 ms a step, 41 to 51 s in all | 11.9, 9.9 s | `first` |
| the same | TF MLP, whole run | 30 s | 6.0 s | `first` |
| Both of the above together, defaults, before (one run) | JAX MLP, first result | 1,236 s | 7.2 s | |
| Products with `CUBLAS_OP_C`. TensorFlow's batched products ask for the adjoint, for real numbers the transpose; turbo refused them and the host computed them | TF transformer | 176 ms | 11.9 | `adjoint` |
| No CUDA toolkit on the machine: cuBLAS is only in the wheels, where turbo did not look, so the host computed every product (one run each, toolkit hidden) | TF MLP | 238 ms | 3.53 | `wheels` |
| Cholesky (`cusolverDnSpotrf`) and `eigh` (`cusolverDnXsyevd`) on the host; only their newer or batched forms were offered to the card | CuPy | 36.2 to 37.0 ms | 7.3 | `solver` |
| Every FFT call listed the offset of each element on the host first | CuPy | 12.1 to 12.2 ms | 7.3 | `plan` |
| The driver API's copies went over the host | TF transformer | 22.8 to 23.0 ms | 11.9 | `copy` |
| the same | JAX convolution net, first result | 15 to 16 s | 3.3 s | `copy` |
| the same | TF convolution net | 6.35 to 6.39 ms | 6.11 | `copy` |
| The driver API's fills went over the host | JAX convolution net, first result | 18 s | 3.3 s | `fill` |
| The autotuner reads `cuEventElapsedTime`, which held turbo's loads and copies, so it often chose slower kernels | JAX MLP | 3.2 and 6.1 ms, first result 22 s | 1.70, 7.2 s | `stamp` |
| the same | JAX transformer | 6.8 to 6.9 ms, first result 18 s | 5.65, 6.2 s | `stamp` |
| XLA's 17 GB pool is one block, copied back whole when the program ends | JAX MLP and transformer, whole run | 3.4 to 18 s more | | `zero` |
| A cuDNN call replayed in a CUDA graph waited for the card and built its plan again at every step | JAX convolution net | 5.19 to 5.25 ms | 4.85 | `graph` |

**What is left.** JAX is 2 to 3% behind native, TF's convolution net 0.3%, CuPy 17%. I did not take CuPy's last millisecond apart. No launch of any of these programs stays in the simulator now.

## 3. What the parts do, and why no result can change

**The delay kernel (`spin`).** XLA uses it to time a kernel without the launch overhead: launch the delay kernel, record an event, launch the candidates, record a second event, set the flag from the
host, and read the time between the events. Turbo now does what the driver does: the kernel really runs on the card, queued and not waited for. It is not skipped and not treated as finished: everything
launched after it is queued behind it in order and starts when the program sets the flag. So nothing can be reordered or dropped. The kernel reads and writes only its own flag word in host memory.
A launch counts as the delay kernel only when all of this holds: XLA's complete mangled name (`_ZN15stream_executor3gpu12_GLOBAL__N_111DelayKernelEPVNS_17GpuSemaphoreStateES2_`, a name in an anonymous
namespace of `stream_executor::gpu`), one block of one thread, exactly two parameters, the first a pointer into host memory the program mapped, the second at most 4 bytes, and a loop in its code.
A program's own kernel that spins on a flag, even one called `DelayKernel`, keeps the old path (case `user` of the card test: 0 taken, output as native).
While the delay kernel spins, turbo does not enter its pass-through state, which waits for the card once; that wait let one delay kernel in eight run to its limit until I found it.

**Public issue #487** (launches finish before the call returns) is the root of this cost. Fixing it for everybody would be the better design: every launch that may touch mapped host memory would be queued,
and event waits, event queries, stream synchronisation and host reads of mapped memory would all first have to wait for the card. Host reads of mapped memory cannot be seen without a page fault. That is a
change of turbo's memory rules and not a patch for one kernel, so I did not build it; the special case is safe because this kernel touches no device memory.

**Times (`stamp`).** I intercept two driver calls: `cuEventRecord` of an event that keeps time also records an event on the card, and `cuEventElapsedTime` of two such events returns the card driver's
answer for them. That is what the call means on a GPU. No host clock is changed, and the runtime API's events are as before.

**The pool (`zero`).** A 64 KiB piece is left out of a copy back of 64 MiB or more only when a kernel on the card found every byte of it zero and the simulator's copy of it is untouched or already zero.
Case `pool` of the card test reads the memory after such copies: a non-zero last byte in a piece, a piece the program set back to zero, memory unmapped and mapped again, data written and then freed.
Output equal to native's with the part on, off, and in exact mode.

**First runs (`first`).** These programs take the rule of `VGPU_HOST_GPU_TORCHFIRST` (patches 0176 and 0183) and so go through patch 0199's admission. There is no second mechanism.

**TensorFlow's reduced precision (`tf32`).** TensorFlow asks cuBLAS for TF32 products. cuBLAS computes small ones in full precision all the same (relative error 2e-7), and the simulator's host version does not
(3e-4 to 5e-4). A few small products were computed on the host while the card's library started, and training drifted from native after that. With `tf32` these products are the card library's from the
first one on (patch 0114's `VGPU_HOST_GPU_LIBS_SAME_TF32`, for these programs only): after 351 Adam steps of the MLP every parameter has native's bits.

**CuPy, `solver` and `plan`:** the card's cuSOLVER computes what the card's cuSOLVER computes natively, and the FFT call only looks at the lengths of its buffers. Values equal native's bits.

## 4. Correctness of the rows

- TF MLP: every parameter after 351 training steps has native's bits, in every run. Before `tf32` the worst array was off by 0.53 of its largest value: a few small products of the first step were computed on the host.
- TF transformer, JAX transformer, CuPy: outputs have native's bits.
- JAX MLP: runs differ from each other by up to 0.25 (largest element error over the array's largest value), native from native too. The cause is XLA's autotuner: at each start it times several kernels an operation and keeps the fastest,
  and the choices change from run to run. **With the choices of a saved run loaded, turbo has native's bits** in all six parameter arrays and the final loss, for each of five saved sets, whether native or turbo made them. Without 0201 (three sets) and with
  `FWSPEED=0` (two sets) the bits are the same ones (`jax-picks.tsv`; `aj*.sh`, `ajcmp.py`). So the error column of a plain JAX MLP row says nothing about turbo; compare with fixed choices.
- When another process holds the card's memory, launches fail on the card and run in the simulator, which rounds differently. The training loop amplifies that: one such run (266 of 9,138 launches simulated) ended 0.63 from native. Native itself ends 0.54 to 0.64
  from native when each starting weight is moved by one rounding step, and one simulated gradient is as far from native's as a moved native gradient (`jax-rounding.tsv`; `crowd*.sh`). `FWSPEED` on and off give the same bits there.
- Both convolution nets: native does not repeat itself; I did not replay them with fixed choices. TF's convolution net, final loss, 16 runs each:
  median 0.185 to 0.210 native, 0.204 to 0.228 turbo, range 0.135 to 2.31 and 0.120 to 0.71 (`tfcnn.tsv`; taken before `tf32` and `wheels`). For JAX's convolution net I have only 7 runs a side.
- With `TF_DETERMINISTIC_OPS=1`, also before `tf32`, native and turbo each repeated themselves but ended at different losses (0.178 and 0.257). **I did not repeat this with `tf32`,** so I cannot say that they agree now.
- `spin` on or off: the card test's output is the same (`spin-off` released 0 of 8 delay kernels in time, `spin-on` 8 of 8, as native).

## 5. Sorts on a simulated card of another architecture

`sorts37.py`: sort, stable sort of pairs, row sort, cumulative sum, unique and top-k against NumPy, 8 to 11 key types, 100 to 3,000,001 elements, `ALL=1`. Wrong results of checks run:

| simulated card | JAX | TensorFlow | CuPy |
|---|---|---|---|
| native A10G | 0 of 497 | 0 of 214 | 0 of 497 |
| a10g, all on the card | 0 of 497 | 0 of 214 | 0 of 497 |
| t4 | 0 of 497 | 0 of 214 | 0 of 497 |
| h100 | stops with an error (below) | 0 of 214 | 0 of 497 |

- XLA has tuned kernels of its own outside cub and thrust: `xla::gpu::internal::CubRadixSort*Kernel` and `stream_executor::cuda::BlockScanKernel`. Their host side takes its sizes from the simulated architecture.
  Patch 0199's rule (a) sees 96 of them as built apart between sm_70 and sm_80, 102 between sm_70 and sm_90 or sm_120, 66 between sm_80 and sm_90 or sm_120, 21 between sm_90 and sm_120.
- Rule (a) does not see the single-tile and segmented sorts (180 kernels, the same shape in every build) and, between sm_80 and sm_90 or sm_120, the histogram (24) and 12 pair kernels.
  In these runs that could not matter: XLA hands the driver one architecture's image, so the A10G could not run a T4's or an H100's image and the launch stayed in the simulator before the rule was asked.
- **Not proven:** a card that can run the simulated card's image but is of another architecture. Rule (a) is then the only guard for XLA's kernels, and the ones above pass it.
- TensorFlow: none of its own (about 9,700) kernels is built apart; its sorts are cub's (63 kernels refused by name). CuPy's are thrust's (136 on t4, 164 on h100). Counts: `docs/fwspeed-r37-data/census.tsv`.
- **A simulator gap, not from this patch:** JAX as h100, stable pair sorts with 1-byte signed, 2-byte and 4-byte unsigned keys end in "Failed to add kernel node to a CUDA graph: CUDA_ERROR_NOT_SUPPORTED". The tree before
  this patch does the same, and so does exact mode. Cause not found.

## 6. Proofs, and the tree each ran on

| tree | what it is | what ran on it |
|---|---|---|
| A | 0201 on `r37-pr` 2cf8caec3 (8e384bc84) | the rows of section 1, the short version, the `DEFAULTS=0` controls; "before" is 2cf8caec3. The sorts of section 5 and `tfcnn.tsv` are from earlier builds of 0201 on the same base |
| B | 0201 on `r37-pr` bdd9a2f7d (799c268af) | the proofs below against bdd9a2f7d; the part-by-part table; the card test (PASS); the PyTorch rows |
| B+ | B with `FRAMEWORKS` in both default lists (not committed) | the proofs below; the PyTorch arm `def` |
| C | 0201 on `r37-pr` 8cd1eb7a1 (22f73eab4) | unit tests 215 of 215, the card test (PASS), stand-in suites 25 of 25, 140 files against 8cd1eb7a1 (0 different, unset and `DEFAULTS=0`), rows of JAX MLP, TF MLP and CuPy, the JAX checks of section 4 |
| head | 0201 on `r37-pr` 095b45404 (b339459a8), where LAUNCHPATH, CARDMEM, ROUTE_FIRSTUSE, LIBSTAY and LIBS2_MORE_SPARSE are defaults; later commits change only this document, its data and scripts | from empty: unit tests 218 of 218, stand-in suites 28 of 28, 140 files against 095b45404 (0 different, unset and `DEFAULTS=0`), and the rows below. **Not on it: the card test, the PyTorch rows, the convolution nets and the transformers** |

| check | B, unset | B, `DEFAULTS=0` | B, `FRAMEWORKS=1` | B+, unset | B+, `DEFAULTS=0` |
|---|---|---|---|---|---|
| unit tests | 210 of 210 | | | 210 of 210 | |
| stand-in suites | 23 of 23 | | 23 of 23 | 23 of 23 | |
| 140 files against bdd9a2f7d | 0 different | 0 different | 0 different | 0 different | 0 different |

Rows on the head, ms a step, `FRAMEWORKS=1`, third run (`rows-head.tsv`); every output has native's bits and no launch ran in the simulator:

| program | native | turbo |
|---|---|---|
| JAX MLP, fixed autotuner choices | 1.655 | 1.702 |
| TF MLP | 3.522 | 3.527 |
| CuPy mix | 6.217 | 7.224 |

For the merges after B only two `#include` lines of 0201 moved: one in `host_gpu.cpp`, so that 0202 and 0208 apply after it, and one in `cublas_r26_libs.inc`, so that 0204 does.

## 7. Should `FRAMEWORKS` be a default?

**Not yet.** The proofs passed with it as a default (B+), but the rows that must show no loss for PyTorch are not complete:

| PyTorch program, tree B, ms a step | native | `FRAMEWORKS=0` | the same, A/A | `FRAMEWORKS=1` | as a default (B+) |
|---|---|---|---|---|---|
| convolution net, training | 8.449 [8.448, 8.450] | 8.999 [8.972, 9.007] | 8.996 [8.977, 9.001] | 8.923 [8.915, 8.926] | 8.920 [8.909, 8.937] |
| transformer, training | 19.79 | stopped at 900 s | stopped at 900 s | stopped at 900 s | stopped at 900 s |
| transformer, token by token | not run | not run | not run | not run | not run |
| FFT, Cholesky, sort, copies | not run | not run | not run | not run | not run |

The transformer's training was stopped at 900 s in all 12 turbo runs, **with `FRAMEWORKS=0` too, so this patch is not the cause.** One stack sample and the processor time (26 minutes in 12) say that it was computing in the
simulator, not hanging. A run that is stopped leaves no record, so every run was a first run. A single shorter run (3 rounds instead of 7) finished in 162 s: 2,921, 27 and 50 ms a step. I did not look further;
whoever owns PyTorch's first runs should.

What the switch still needs before it can be a default:

1. The three missing PyTorch rows, on a tree with LAUNCHPATH on, with the first runs shown.
2. The proofs again on the tree it is folded into.
3. A card of another architecture (T4, sm_120). All of this is one A10G simulating mostly itself.
4. JAX sorts on a card that can run the simulated card's image but is of another architecture (section 5).

Until then: built, off. JAX, TensorFlow and CuPy users should set `VGPU_HOST_GPU_FRAMEWORKS=1`, which brings all of 0201.

## 8. Not tested, and gaps found

- Several cards, other cards, the CUDA 13 wheels of JAX, training to an end, XLA's compilation cache. No CARDMEM row; one development run gave no gain over `copy` and `fill`.
- `wheels` covers cuBLAS only. Without a toolkit, cuFFT and cuSOLVER calls of JAX and TensorFlow still have no card library (inferred from the code, not run).
- CuPy's stock wheels still do not start; the change of NVIDIA's static runtime stays a held proposal and was not built.
- The simulator gap of section 5 (JAX as h100) needs an issue in the public repository. Nothing was changed there.
- **Silent fallback when another process holds the card's memory.** Every launch or a part of them fails on the card and runs in the simulator: a JAX step took seconds instead of 1.7 ms, and results get the simulator's rounding (section 4). The only sign is the count
  "failed on the card" in the last lines. A warning that names the cause is missing. It is not from 0201: `r37-pr` 7f711ff44 without it also fell back (174 launches).
