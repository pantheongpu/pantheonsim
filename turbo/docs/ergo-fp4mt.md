# The MXFP4 decode kernel on the host, threaded (round 17, part 1, patch 0030)

Branch `r17-fp4mt` (off `r15-ergo-fold`, patches 0001 to 0029), patch `turbo/patches/0030-fp4-direct.patch`, files
`turbo/files/include/vgpu/sass/fp4_direct.hpp` (finding the kernel, the launch) and `turbo/files/include/vgpu/simd/turbo_fp4_gemv.hpp` (the host function),
test `turbo/files/tests/unit/test_turbo_fp4_gemv.cpp`, programs and drivers in `scripts/r17/`. Raw data: `docs/ergo-fp4mt-data/`.
Read first: `turbo/docs/ergo-fp4.md` (patch 0023, the kernel and its table unpack), `turbo/docs/ergo-mt.md` (patch 0024, reading device memory in place and the thread pool) and
`turbo/docs/real-models.md` on `r16-real` (where the time of a real Ergo layer goes).

Why: with rounds 13 to 15 in, the routed MXFP4 experts are nearly all of a real Ergo layer in turbo (7.7 s of 8.0 s per 4-layer group at one thread, 1.15 s of 1.47 s at 16).
They run as SASS in the simulator, about 1,250 warp instructions per output row. This part runs a launch of that kernel as one host function.

**The weights here are synthetic** (pseudo-random nibbles in tensors of the real sizes): the rig cannot hold real layers. The r16 agent re-measures on real weights.

## Result in short

Routed-expert stage of a 4-layer group (`scripts/r17/fp4_layer.cu experts=256 layers=4 tokens=4`: 64 products per token, 32 different experts, 1.07 GiB of packed weights read per group),
`nvidia/b200`, turbo, seconds per group, median of 5 alternating pairs (range), steady tokens. "Before" is `r15-ergo-fold`; the control is a byte copy of it.

| host threads (vCPUs) | before | control / before | with 0030 | speed-up | of it in the products, before -> after | with 0030 at AVX2 |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| 1 (vCPU 2) | 8.303 (8.257 to 8.335) | 0.996 | **0.1416** (0.1409 to 0.1418) | **58.6x** | 8.289 -> 0.1275 (65x) | 0.2393 (34.7x) |
| 4 (0-3) | 2.399 (2.357 to 2.419) | 0.985 | **0.0587** (0.0577 to 0.0599) | **40.9x** | 2.384 -> 0.0430 (55x) | 0.0861 (27.9x) |
| 8 (0-7, one per core) | 1.274 (1.265 to 1.290) | 0.988 | **0.0382** (0.0375 to 0.0391) | **33.4x** | 1.259 -> 0.0256 (49x) | 0.0550 (23.2x) |
| 16 (0-15, 8 cores x 2) | 1.305 (1.301 to 1.308) | 0.998 | **0.0425** (0.0413 to 0.0428) | **30.7x** | 1.290 -> 0.0282 (46x) | 0.0540 (24.2x) |

* The first token of a process, which holds the two launches the simulator runs and the patch checks (one per product shape): 8.29 -> 0.407 s at one thread,
  2.33 -> 0.137 at 4, 1.23 -> 0.085 at 8, 1.28 -> 0.089 at 16.
* Same bits as before the patch and as simple mode, and the same `VGPU_COUNTERS`, at every thread count and at AVX2 (section "Same bits").
* Simple mode is untouched: 30.91 s per group at one thread before, 30.73 after (0.994); 3.577 and 3.576 at 16 threads; same checksum.
  Turbo against simple on this stage is now 218x at one thread and 84x at 16.
* What is left of the stage at 8 or 16 threads is one third not the products: 0.013 to 0.014 s per group are the stage's other kernels (`relu^2`, RMS norm, the weighted sum:
  small launches), still in the simulator.
* The products themselves read 1.07 GiB in 0.1275 s at one thread: 16.8 G weights/s, 8.4 GB/s of packed weights, which is the order of what one thread of this machine
  reads from memory at all (`turbo/docs/ergo-mt.md` measured 9 to 11 GB/s on the same CPU model). More speed at one thread is not to be had from the arithmetic.
* The second hardware thread of a core adds nothing (16 threads are 10% slower than 8), as for every other path measured on this CPU.
* **Not built: the prefill kernel** (`bench_fp4`'s `mxfp4_gemm`). Its time is unchanged (table below). `scripts/r16/ergo_real.cu` does prefill with the decode kernel, a launch per
  token and product, and those launches are taken.

`bench_fp4` (`nvidia/rtx5090`, `sm_120a`), kernel loop seconds, same method:

| program | threads | before | control / before | with 0030 | after / before |
| --- | ---: | ---: | ---: | ---: | ---: |
| `gemv full 256` (256 launches, [4096 x 8192]) | 1 | 31.526 (31.408 to 31.764) | 0.998 | 0.485 (0.479 to 0.485) | 0.0154 (65x) |
| | 4 | 8.468 (8.370 to 8.522) | 0.996 | 0.143 (0.142 to 0.145) | 0.0169 (59x) |
| | 8 | 4.412 (4.377 to 4.561) | 1.006 | 0.086 (0.086 to 0.087) | 0.0195 (51x) |
| | 16 | 4.549 (4.538 to 4.549) | 0.999 | 0.083 (0.082 to 0.085) | 0.0182 (55x) |
| `gemv full 4` (the program of `turbo/docs/ergo-fp4.md`; the first of its 4 launches is the checked one) | 1 | 0.493 (0.490 to 0.495) | 0.998 | 0.133 (0.129 to 0.137) | 0.270 |
| | 4 | 0.129 (0.128 to 0.139) | 1.000 | 0.038 (0.037 to 0.039) | 0.295 |
| | 8 | 0.072 (0.068 to 0.075) | 1.000 | 0.022 (0.022 to 0.023) | 0.306 |
| | 16 | 0.073 (0.073 to 0.074) | 0.986 | 0.023 (0.023 to 0.024) | 0.315 |
| `gemm full` (prefill kernel: not taken) | 1 | 0.195 | 1.005 | 0.195 | 1.000 |
| | 4 | 0.052 | 0.981 | 0.052 | 1.000 |
| | 8 | 0.028 | 1.000 | 0.027 | 0.964 |
| | 16 | 0.026 | 1.038 | 0.027 | 1.038 (the control's own ratio) |
| simple mode, `gemv full 4` | 1 | 1.892 | | 1.884 | 0.996 |
| simple mode, `gemm full` | 1 | 2.874 | | 2.880 | 1.002 |

A launch of the [4096 x 8192] product costs 123 ms before and 1.9 ms after at one thread (16.8 MB of weights re-read from cache-cold memory each time), 17.8 ms and 0.32 ms at 16.

## The kernel, and why the host can give its bits

`mxfp4_gemv` (`bench_fp4.cu`; `ergo_real.cu` uses the same one) gives a warp to an output row. A row has K/32 blocks of 32 weights (16 bytes of E2M1 nibbles, low nibble first) and one
scale byte per block. Lane L of the warp takes blocks L, L+32, ...; for each it sums `s = fma(w[j], x[j], s)` over the 32 weights in order, in single precision, from +0, and
then `acc = fma(s, 2^(scale-127), acc)`. Five `SHFL` and `FADD` add the 32 lane sums pairwise (L with L^16, ^8, ^4, ^2, ^1) and lane 0 stores the row.

Every one of those operations is an IEEE single-precision FMA or add whose operands the formula fixes, so a host that does the same operations in the same order gets the same
bits. `turbo_fp4_gemv.hpp` puts the same step of 16 lanes (AVX-512; 8 with AVX2) in a register: a 64-byte load is four blocks of packed weights, a dword transposition turns
16 blocks into 16 registers of "weight bytes j..j+3 of each block", the nibbles become floats by a 16-entry table permute (`vpermps`, the table in a register), the bfloat16
activations are transposed once per launch into the same layout (they are shared by all rows), and eight such groups run interleaved so that the FMA chains, which are 32 long and
serial, overlap. No sum is reordered and no product is rounded on its own. The butterfly is scalar. Software prefetch 2 KiB ahead (the best of the distances tried).

Tried on the way: letting the compiler keep the eight sums in an array (it kept them in memory, which was slower; they are named registers now); several prefetch distances
(2 KiB was best); `VGPU_TURBO_POOL_SPIN_US=500` (patch 0024's pool spinning between launches: faster at 4 and 8 threads, slower per group at 16; left at its
default).

What is not reproduced is the bit pattern of a NaN, which belongs to the simulated card. A result row that is NaN sends the launch back to the simulator.

## Finding the kernel: the simulator's own run is the proof

The kernel is user code. Nothing names it, and a pattern match on instructions cannot prove what a kernel computes. So a launch leaves the simulator only when three things hold:

1. **Shape of the launch**: six parameters (four pointers, two 32-bit integers), one-dimensional grid and block, whole warps, K a positive multiple of 32, no cluster, no dynamic
   shared memory.
2. **Screen of the code**, once per code (keyed by a 128-bit hash of the kernel's code bytes, taken at every launch): only loads, integer arithmetic, the E2M1 unpack,
   half-to-float widening, FFMA, FADD, exactly five SHFL and one store; no call, shared or local memory, atomic, float comparison or conversion to integer. This only
   makes step 3 cheap to decide; it proves nothing.
3. **The simulator has run a launch of this code with this shape** (N, K, grid, block, the low six bits of the four addresses) and the host function gave the same bits for every
   row, the launch having made exactly one 4-byte store per row. Until then a launch runs in the simulator as before and is compared afterwards. One difference and the code is
   never tried again (`fp4_shapes` runs a kernel with the same instructions that swaps two operands: it is found out at its first launch and stays in the simulator).

A later launch with the same key reads W and S where they lie (`MemoryManager::view_run`, patch 0024; a row that crosses a 64 KiB chunk boundary is joined in a small buffer),
computes rows in runs of about 128 KiB on patch 0024's thread pool, up to `VGPU_THREADS`, and stores them through `MemoryManager::store_run`, the path of a kernel's own stores.
It returns the `LaunchStats` the simulator's run of the same key returned: the kernel's control flow depends on the shape alone and its sector counts on the shape and the low
address bits, which are in the key. `VGPU_COUNTERS` output is identical with the path on and off (checked in CI).

The launch stays in the simulator when something could tell the two apart: a NaN result, an operand that is not plain device memory or overlaps the output, fault injection,
tracing, the race detector, the result cache (`VGPU_MEMO`), `VGPU_FASTPATH=0`, `VGPU_EXACT_THREADS`, a part of a launch (host-GPU sampling).

Switches: `VGPU_TURBO_FP4_DIRECT=0` off; `VGPU_TURBO_FP4_CHECK=<n>` checked launches per key before the host takes over (default 1), `all` keeps every launch in the simulator
and checks each; `VGPU_TURBO_FP4_TRACE=1` prints the counts at exit (`direct`, `checked`, `mismatched`, `counters_differ`, `unproven`, `nan_fallback`, `declined`, `screened_out`).

The patch itself is one include and four lines in `sass::launch` (`src/sass/exec.cpp`). Simple mode constructs the object and does nothing else.

## Same bits

* Unit test `test_turbo_fp4_gemv` (in the `turbo` workflow's unit-test step): the AVX-512 and AVX2 row functions against a scalar transcription of the formula, bit for bit,
  over row lengths from one block up, scale bytes 0 and 255, zeros of both signs, denormals and infinities; the threaded pass against the single-thread one; rows across
  piece boundaries; NaN detection.
* `scripts/r17/fp4_check.sh` (the `fp4-direct` job): `fp4_shapes` (20 shapes and operand placements, built for `sm_100a` and `sm_120a`), `fp4_layer` and `bench_fp4`, each in
  simple, turbo at 1 and 3 threads, turbo at AVX2, turbo with `CHECK=all` and turbo with the path off. Same checksum in all six (every output row of every launch and the guard
  words around them), the path used where expected (`fp4_check_trace.txt`), the swapped kernel rejected, the NaN shapes fallen back, the same counter lines on and off.
  Passed on the rig (`fp4_check.txt`).
* Real sizes, every launch checked: `fp4_layer experts=256 layers=4 tokens=2` with `VGPU_TURBO_FP4_CHECK=all`, at 1 and at 16 host threads: 128 launches each, `mismatched=0`,
  `counters_differ=0`, and the checksum of simple mode's run of the same arguments (`layer_checkall.t1.txt`, `.t16.txt`).
* Against arithmetic, not the simulator: `fp4_layer experts=64 check=1` compares every 16th row of every product (49,152 rows) with a double-precision host sum: all inside
  K x 2^-23 x sum of |terms|, worst 4.7e-5 of the bound (`layer_hostcheck.txt`; 126 of the 128 launches ran on the host).
* Round 13's proof (`scripts/r6prove/prove-fp4.sh`: output hash and `VGPU_COUNTERS` of the five `bench_fp4` programs in simple and turbo) on the base and on the patched
  build: no difference in any file (`proof-fp4.diff`).
* Every row of the tables above carries the output hash of all its runs: one value per program across before, control, after and AVX2.

## Setup and method

AWS c7i.4xlarge (us-west-2), Xeon Platinum 8488C, 16 vCPU = 8 cores x 2 threads, 30 GiB, kernel 7.0.0-1021-aws, nothing else running. Engine built on the rig: g++ 13.3, nvcc 13.0,
Release, `-DVGPU_LTO=OFF`. Before = `r15-ergo-fold` (`bffc61fc`), after = the same build tree plus patch 0030 and its files (incremental build), control = a byte copy of the
before libraries in another directory. `scripts/r17/fp4_ab.py`: 5 rounds, every build once per round in rotating order, `taskset` to the vCPUs in the table, `VGPU_THREADS` equal to
their number, `VGPU_QUIET=1`; the numbers are the programs' own timers around their launches and synchronise. `scripts/r17/measure.sh` is the whole run.
AVX2 was measured on this AVX-512 host with `VGPU_TURBO_CPU_LEVEL=avx2`, not on an AVX2-only CPU.

The stacked tree `r15-ergo-fold` built as it is on this rig (no fix needed).
The committed tree was also built from nothing in a fresh directory (`turbo/tools/check.sh engine`, configure, `vgpu-enterprise`, the two CUDA shims and the test):
patch 0030 applies, `test_turbo_fp4_gemv` passes and `scripts/r17/fp4_check.sh` passes. The turbo unit tests of the workflow's list were built and run on the patched
stacked tree: all passed (`test_turbo_bf16` was not built here). The rest of the engine's test suite was not built or run on this rig.

## Limits and what was not tested

* Synthetic weights. Timing does not depend on the values (no data-dependent branch), but a real model's NaN-free outputs are assumed; a NaN row costs a simulator run.
* SASS only. A PTX-only binary (what PyTorch wheels fall back to, Ollama) keeps patch 0023's path. Not built.
* Only this kernel's arithmetic. A dequantising kernel written differently (another sum order, another lane split, f16 activations, per-16 scales) fails step 2 or step 3 and
  runs as before; nothing is lost, nothing gained. Whether Ergo under PyTorch (Triton kernels) launches anything of this shape was not tested; `turbo/docs/real-models.md`'s
  layer program does.
* The prefill kernel `mxfp4_gemm` (shared-memory tiles, `wmma`): not built. Its host version would have to reproduce turbo's tensor-core sum order and needs the tensor mode in the key.
* The first launch of every key (code, N, K, grid, block, address alignment) runs in the simulator: 0.12 s at one thread for a [4096 x 8192] product. A program that never
  repeats a shape gains nothing. Allocations with another alignment of W, S, x or y modulo 64 are another key.
* Not measured: host-GPU mode together with this path (a launch the card takes never reaches it); more than one process sharing the cores; an AVX2-only or AMD host; a host that is not x86-64 (only the
  scalar function exists there; not run).
* Real Ergo layers, PyTorch, and the full fold were not run here.

## Reproduce

```
cmake -B build -DVGPU_LTO=OFF && cmake --build build -j --target vgpu-enterprise && cmake --build build/engine-build -j
scripts/r17/fp4_check.sh build/engine-build                    # same bits, needs nvcc
scripts/r17/measure.sh <root> <out-dir>                        # the tables; see the script's head for the layout of <root>
VGPU_ENTERPRISE_MODE=turbo VGPU_TURBO_FP4_TRACE=1 VGPU_GPU=nvidia/b200 VGPU_THREADS=8 ./fp4_layer experts=256 layers=4 tokens=4
```
