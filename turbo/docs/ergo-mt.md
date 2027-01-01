# Host threads and no copy for the turbo decode paths (round 15, part 1, patch 0024)

Branch `r15-mt` (off `r14-ergo-fold`), patch `turbo/patches/0024-mt-view.patch`, files `turbo/files/include/vgpu/simd/turbo_gemv_mt.hpp` and
`turbo/files/include/vgpu/runtime/turbo_view.hpp`, test `turbo/files/tests/unit/test_turbo_gemv_mt.cpp`. Drivers: `scripts/r15/mt_ab.py` (builds against each
other at several thread counts), `mt_table.py`, `mt_prove.sh` (same bits), `measure.sh` and `final.sh` (what the rig ran), `membw.cpp` (the machine's read rate).
Raw data: `docs/ergo-mt-data/`. Read first: `turbo/docs/ergo-moe.md` (patch 0021, the matrix-vector product this builds on) and `turbo/docs/ergo-fp4.md` (patch 0023).

The round asked for two things for the fast paths of round 13: run the per-token experts on several host threads (`VGPU_THREADS`), and read the weights in place
from simulated device memory instead of copying them out. **The programs here are the hand-written ones of round 13 (`moe_ergo`, `bench_fp4`), not Ergo.**

## Result in short

| path | what changed | 1 thread | 4 threads | 8 threads | 16 threads (8 cores x 2) |
| --- | --- | ---: | ---: | ---: | ---: |
| cuBLAS decode products (`moe_ergo impl=cublas`, hidden 4096, turbo), layer loop, with 0024 against without at the same thread count | patch 0024: read in place, rows on host threads | 1.06x | **3.6x** | **6.2x** | **6.8x** |
| the same, hidden 8192 | | 1.04x | 3.8x | 6.7x | 7.6x |
| MXFP4 decode GEMV (`bench_fp4 gemv`, turbo, patch 0023's path), against its own 1 thread | nothing: it already runs on the engine's host threads and loads in place | 1.00x | 3.8x | 7.0x | 6.8x |
| MXFP4 prefill GEMM (`bench_fp4 gemm`) | nothing | 1.00x | 3.7x | 7.1x | 7.3x |
| hand-written GEMV kernels (`moe_ergo impl=kernels`) | nothing | 1.00x | 3.0x | 6.2x | 7.0x |

* Same bits: the new pass gives the bits of patch 0021's copying pass at every thread count (unit test on every dispatch target; program hashes at 1, 4 and 16
  threads). Simple mode is untouched (hash, bytes copied to the host, counters, and its times).
* The copy was **not** most of what was left at one thread, as `turbo/docs/ergo-moe.md` guessed from a profile: reading in place gives 1.06x there. One thread reads memory
  at about 9 GB/s whether the bytes are copied on the way or not (the machine's one-thread read rate is 11.3 GB/s). What the copy cost was the ability to use more than
  one thread: it held the runtime's lock. Threads are where the gain is.
* The MXFP4 path of patch 0023 needed no change: its kernels are SASS (or PTX) that the engine already spreads over host threads block by block, and their loads read
  device memory where it lies. This round measured it at 1, 4, 8 and 16 threads (it had only been measured at 1) and found no lock or shared counter in the way.
  The second hardware thread of a core adds nothing to it.

## What patch 0021 did, and what was in the way

A decode product through cuBLAS (`cublasGemmEx` with n = 1, half or bfloat16 operands, `op(A) = A^T`) ran, in turbo, as a streamed pass (patch 0021): the matrix came out of
device memory with `cudaMemcpy` in row blocks of 256 KiB into a buffer, and each row was one `vdpbf16ps` (or widening FMA) pass. One host thread, and every block copy took
the runtime's API lock.

Device memory is kept in 64 KiB chunks (`engine/include/vgpu/memory.hpp`): a chunk is real bytes, or nothing at all (never written: reads zero), or one byte value (a
filled chunk). Heap chunks are carved in order from 64 MiB arenas on huge pages, so a matrix written in one copy is, in practice, contiguous host memory; nothing here
relies on that.

## The patch

1. `MemoryManager::view_run(addr, len, &pieces)` (`include/vgpu/memory.hpp`, `src/core/memory.cpp`): where the bytes of a range are, one piece per chunk: a host
   pointer, or "these many bytes of this value". It returns false, having done nothing, wherever `read()` could answer differently or fail: a trial in progress
   (`VGPU_EXACT_THREADS`), a fault armed (copies, loads, stores, stuck cells), a host mapping in reach of either end, a range that is not wholly inside one ordinary
   allocation (freed, mapped with `cuMemMap`, exported, out of range). It reports the read to the memory trace hook as `read()` does.
2. `vgpu_turbo_with_device_view_v1(src, len, use, ctx)` (`nvidia/src/runtime_api.cpp`, declared in `include/vgpu/runtime/turbo_view.hpp`): what a library shim calls.
   It waits for the work queued before it (as a `cudaMemcpy` does), takes the API lock, asks `view_run`, and calls `use` with the pieces **while it holds the lock**:
   the lock is what `cudaFree` takes, so the allocation cannot be freed under the reader. `use` may read the pieces from threads of its own; it must not call the runtime.
3. `gemv_view` (`include/vgpu/simd/turbo_gemv_mt.hpp`): the rows are handed out in runs of about 256 KiB from one counter. A row that lies inside one real piece is
   read where it is (rows that follow it in the same piece go in the same call when `lda == k`); a row that straddles two chunks, lies in a chunk without bytes, or
   starts on an odd address is first put together in a buffer of one row. With hidden 4096 and an allocation that starts on a chunk, no row straddles; with any other
   offset one row in eight does.
4. The pool (`turbo_gemv::Pool`, same header): threads that stay for the life of the process. A decode step makes thousands of products of about a millisecond, and
   starting threads for each one (what `hostpar::parallel_for` does, rightly, for calls that take far longer) would cost more than some of the products. One caller
   has the pool at a time; a second caller's product runs on its own thread, not waiting. An idle pool thread looks for the next product for 50 microseconds before it
   sleeps (measured below). Pool threads block every signal. A child of `fork()` does not use the pool.
5. `gemm_mixed` (`nvidia/src/cublas_api.cpp`, inside the block 0021 added): asks for the view first; the copying pass of 0021 stays for whatever the view declines.
   Threads: `hostpar::plan` of the shim (a share of the CPUs the process may use, never more than `VGPU_THREADS`, 1 below 2^19 elements). The activation vector and the
   result are still one small `cudaMemcpy` each.

Switches, for debugging and measurements only: `VGPU_TURBO_GEMV_VIEW=0` (the copying pass of 0021), `VGPU_TURBO_POOL_SPIN_US` (the 50 microseconds),
`VGPU_TURBO_GEMV_TRACE=1` (one line on stderr at exit: products read in place, their bytes, seconds in the pass, products that were copied).

### Why the bits are the same

A row's result is one call of the same function (`turbo_gemv::pick`) on that row's 16-bit elements and the vector; no sum crosses a row; every row is computed exactly
once. Which thread does it, how the rows are grouped into calls, and whether the row is read from the chunk or from a one-row buffer change none of the operands.
So there is nothing new for the "Known turbo differences" list: the differences from the exact path are those of patch 0021 (`turbo/docs/ergo-moe.md`), unchanged.

### What is different from the copying pass, other than time

* The matrix no longer counts as a device-to-host transfer in the telemetry byte counters (`note_transfer`), and the copies 0021 made are not seen by
  `VGPU_FAIL_MEMCPY` (injected copy failures). Both were side effects of using `cudaMemcpy` inside the shim; a card counts neither for a cuBLAS call.
* The API lock is held for the whole pass and not only for the copies. Other program threads that call the runtime wait for one product (well under a millisecond at 8 threads here)
  where they waited for its copies before.
* A program that frees or overwrites the matrix from another thread **without** going through the runtime's lock cannot exist (both take it); a kernel still running
  on another stream that writes the matrix is waited for first, as before.

## Setup

Rig `i-0xxxxxxxxxxxxxxxx` (us-west-2), c7i.4xlarge: Xeon Platinum 8488C (Sapphire Rapids: AVX-512, AVX512-BF16), 8 cores x 2 hardware threads = 16 vCPU (vCPU n and n + 8 share
a core), 30 GB, kernel in `docs/ergo-mt-data/kernel.txt`, no GPU, nothing else running. Engine built natively on the rig (g++ 13.3, CUDA 13.0.88 from NVIDIA's apt
repository with the packages of the CI toolchain image, `cmake -B build -DVGPU_LTO=OFF`). **A** = `r14-ergo-fold` at `a1144b51` (patches 0001 to 0023; this round is the first to
build that fold: it configures, builds and passes the checks below). **B** = A plus patch 0024. **control** = a byte copy of A's libraries under a path of the same
length (so the environment is the same size; a copy under a shorter path came out 2% slower at one thread in a first try, which is the size of effect an alignment can have here).

Programs: `moe_ergo` built `nvcc -O2 -arch=sm_90 -cudart shared -lcublas`, simulated GPU `nvidia/h100`, the JIT switches of `scripts/r6prove/ab.py`; `bench_fp4` built
`-arch=sm_120a` (and a PTX-only binary), `nvidia/rtx5090`, no other switch (as in `turbo/docs/ergo-fp4.md`). Turbo is `VGPU_ENTERPRISE_MODE=turbo VGPU_TC_EXACT=0`. No license wrapper.
Threads and pinning: `VGPU_THREADS=N` with `taskset`: 1 on vCPU 2; 4 on vCPUs 0-3 (four cores); 8 on vCPUs 0-7 (eight cores); 16 on all (both hardware threads of each core).
Method (`mt_ab.py`): per program and thread count 5 rounds, each round runs A, B and the control once in an order that rotates; medians; "loop" is the program's own wall
time around its layer loop or launches, "process" is the whole process.

The machine's own read rate (`membw.cpp`, a 4 GiB buffer on huge pages summed with AVX-512, best of 5): 11.3 GB/s on 1 thread, 43.8 on 4, 84.8 on 8, 94.1 on 16.

## 1. cuBLAS decode products: `moe_ergo impl=cublas` in turbo, A (0021) against B (0024)

Layer loop seconds, median of 5 (`docs/ergo-mt-data/moe_turbo.md` has the ranges, wall and CPU seconds; the widest range of any B cell on the cuBLAS rows is 2%).
4 layers, 256 experts, top-8 plus the shared expert: 27 products of 4096 x 4096 (33.5 MB each) per layer, 112 in the loop with the router's, 3.63 GB of matrix.

| shape | threads | A loop s | B loop s | B / A | speed-up | control / A | output hash, A = B = control |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| hidden 4096, bf16, grouped batched + fused router (7 calls a layer) | 1 | 0.428 | 0.404 | 0.944 | 1.06x | 1.013 | e3b099be9ea36d10 |
| | 4 | 0.429 | 0.118 | 0.275 | **3.6x** | 0.998 | same |
| | 8 | 0.426 | 0.069 | 0.161 | **6.2x** | 1.005 | same |
| | 16 | 0.427 | 0.063 | 0.147 | **6.8x** | 1.002 | same |
| hidden 4096, bf16, per-expert loop (39 `GemmEx` a layer) | 1 | 0.433 | 0.403 | 0.931 | 1.07x | 1.003 | e3b099be9ea36d10 |
| | 4 | 0.441 | 0.119 | 0.269 | 3.7x | 0.990 | same |
| | 8 | 0.445 | 0.070 | 0.158 | 6.3x | 0.975 | same |
| | 16 | 0.438 | 0.064 | 0.147 | 6.8x | 0.993 | same |
| hidden 8192, ff 4096, nmat 4, bf16, grouped + fused | 1 | 0.824 | 0.794 | 0.963 | 1.04x | 0.998 | a7aa086ef1b0fb04 |
| | 4 | 0.845 | 0.222 | 0.262 | 3.8x | 0.997 | same |
| | 8 | 0.833 | 0.125 | 0.150 | 6.7x | 1.006 | same |
| | 16 | 0.843 | 0.111 | 0.132 | **7.6x** | 0.999 | same |
| hidden 4096, fp16, per-expert loop (see the note on this row) | 1 | 0.440 | 0.370 | 0.840 | 1.19x | 0.994 | 8848b271d698b383 |
| | 4 | 0.459 | 0.111 | 0.243 | 4.1x | 0.982 | same |
| | 8 | 0.447 | 0.066 | 0.148 | 6.8x | 1.013 | same |
| | 16 | 0.456 | 0.060 | 0.132 | 7.6x | 0.976 | same |
| hand-written kernels, grouped + fused (not a cuBLAS path: a control for the patch) | 1 | 5.327 | 5.320 | 0.999 | 1.00x | 1.002 | df91a5dc7a626902 |
| | 4 | 1.762 | 1.777 | 1.008 | 0.99x | 0.997 | same |
| | 8 | 0.859 | 0.865 | 1.006 | 0.99x | 1.006 | same |
| | 16 | 0.762 | 0.750 | 0.983 | 1.02x | 0.991 | same |

Reading:

* **A does not move with threads** (0.426 to 0.445 s at every count): the copying pass was one thread, as `turbo/docs/ergo-moe.md` listed under "Limits". B at one thread is 4% to 7% faster than A
  (the control is within 1.3% of A at one thread, so that is a real but small gain), and scales: against its own one thread 3.4x at 4 threads, 5.9x at 8, 6.4x at 16 (hidden 4096);
  3.6x, 6.3x, 7.1x (hidden 8192).
* **Where B's time is** (`VGPU_TURBO_GEMV_TRACE=1`, `docs/ergo-mt-data/final/trace.txt`; hidden 4096, grouped + fused): the 112 products take 0.387 s of the 0.404 s loop at 1 thread,
  0.105 of 0.118 at 4, 0.057 of 0.069 at 8, 0.050 of 0.062 at 16. That is 9.4, 34.6, 64 and 73 GB/s of matrix, against the machine's 11.3, 43.8, 84.8 and 94.1: **the pass runs at about
  80% of what this machine can read**, at every thread count. The rest of the loop (0.012 to 0.017 s) is the program's own kernels (routing, SwiGLU, sums) in the simulator.
  So this path is now bound by memory, not by the simulator: more of it needs more memory channels or smaller weights (MXFP4 is a quarter of the bytes), not more code.
* Whole process (the program's set-up and host check, about 1.44 s, are not touched): 1.868 s in A; B 1.843, 1.554, 1.509, 1.502 s at 1, 4, 8, 16 threads.
* CPU seconds of the process: equal to A's up to 8 threads (1.84 to 1.92 against 1.87 to 1.88); 2.27 against 1.89 at 16, where the second hardware threads add 9% of speed for 20% more CPU.
* **The fp16 row is not a clean row.** `moe_ergo`'s weights are a pattern, not trained values, and its activation row shrinks from layer to layer. In fp16 it has collapsed by layer 4
  and in bf16 by layer 7: from there on the output hash is one constant value (`8848b271d698b383`, for both formats and any number of layers: `docs/ergo-mt-data/final/layers.txt`, `final2/layers_fp16.txt`), and those layers cost
  less in both builds (bf16, one thread: A 0.107 s a layer for layers 1 to 6, 0.073 after; B 0.101 and 0.054). The program checks layer 0 only, so it still prints PASS.
  The bf16 rows above (4 layers) are before the collapse; the fp16 row is partly after it, so its 1.19x at one thread is not comparable with the bf16 1.06x, and its hash proves nothing.
  A first version of this table had a "40 layers" row for the steady state (B/A 0.786, 0.232, 0.140, 0.124 at 1, 4, 8, 16 threads); it is in the raw data and is **not** claimed, for
  this reason. This is a defect of the round 13 test program, found here; it was not changed (its numbers in `turbo/docs/ergo-moe.md` are 4 layers of bf16, and the fp16 row there has the same problem).

### Smaller matrices, and the pool's wait

B, turbo, grouped + fused (`docs/ergo-mt-data/final2/small.txt`):

| shape (4 layers) | bytes of one expert matrix | threads the pass uses at 1 / 4 / 8 / 16 | loop s at 1 / 4 / 8 / 16 threads | seconds in the pass at 1 / 4 / 8 / 16 |
| --- | ---: | --- | --- | --- |
| hidden 1024, ff 512, nmat 2 | 1.0 MB | 1 / 1 / 1 / 1 | 0.0090 / 0.0105 / 0.0105 / 0.0109 | 0.0033 / 0.0031 / 0.0032 / 0.0033 |
| hidden 1280, ff 768, nmat 3 | 2.0 MB | 1 / 3 / 3 / 3 | 0.0144 / 0.0131 / 0.0137 / 0.0137 | 0.0078 / 0.0052 / 0.0053 / 0.0050 |
| hidden 2048, ff 1024, nmat 4 | 4.2 MB | 1 / 4 / 8 / 8 | 0.0295 / 0.0170 / 0.0157 / 0.0169 | 0.0218 / 0.0089 / 0.0072 / 0.0077 |
| hidden 2048, ff 2048, nmat 4 | 8.4 MB | 1 / 4 / 8 / 16 | 0.0756 / 0.0298 / 0.0241 / 0.0217 | 0.0654 / 0.0204 / 0.0139 / 0.0122 |

The rule that came out of this table: a product gets a second thread from 1.5 MB of matrix (3 x 2^18 elements), and at most one thread per half megabyte. A first build used threads from 1 MB:
on the 1 MB shape the pass was no faster on 4 to 16 threads than on one (3.2 ms against 3.3 ms for 112 products, 30 microseconds each: `final/small.txt`), so the rule was raised and the table measured again
(`final2/small.txt`, medians of 5).

The pass is never slower with threads. The **loop** of the smallest shape is 17% slower at 4 threads than at 1, and that is not this patch: its pass runs on one thread at every count, and A shows
the same (A 0.0129 s at 1 thread, 0.0150 at 4; B 0.0093 and 0.0103; five alternating pairs, `final2/small_ab.txt`). It is the engine's block pool starting threads for the program's own tiny kernels,
which is most of that loop. B is faster than A there at either count (0.72 and 0.69 of A).

How long an idle pool thread looks for the next product before it sleeps (hidden 4096, loop s, median of 3):

| wait | 4 threads | 8 threads | 16 threads |
| --- | ---: | ---: | ---: |
| 0 (sleep at once) | 0.124 | 0.082 | 0.076 |
| 20 us | 0.120 | 0.071 | 0.068 |
| 50 us (default) | 0.117 | 0.070 | 0.063 |
| 200 us | 0.117 | 0.070 | 0.065 |
| 1000 us | 0.120 | 0.075 | 0.068 |

(`docs/ergo-mt-data/final/spin.txt`.)

Sleeping at once costs 6% (4 threads) to 20% (16 threads); 20 to 200 microseconds are within 8% of each other; a millisecond is worse again (the spinning threads compete with the program's own kernels).
The default is 50.

## 2. Simple mode is untouched

`docs/ergo-mt-data/moe_simple.md`, `fp4_simple.md`: loop seconds, A / B / B over A (control over A in brackets).

| program | threads | A | B | B / A (control / A) | hash A = B |
| --- | ---: | ---: | ---: | --- | --- |
| `moe_ergo` cublas grouped + fused | 1 | 2.764 | 2.766 | 1.001 (1.001) | 40544667f1461fe0 |
| | 8 | 1.871 | 1.881 | 1.005 (1.008) | same |
| `moe_ergo` kernels grouped + fused | 1 | 5.902 | 5.863 | 0.993 (0.999) | df91a5dc7a626902 |
| | 8 | 0.946 | 0.933 | 0.987 (0.981) | same |
| `bench_fp4 gemv` | 1 | 1.963 | 1.966 | 1.002 | 150821ad226ef9fa |
| | 8 | 0.266 | 0.265 | 0.996 | same |
| `bench_fp4 gemm` | 1 | 3.006 | 3.007 | 1.000 | 1c3d01cc774b7b82 |
| | 8 | 0.399 | 0.401 | 1.005 | same |

For scale: simple mode's exact host GEMM does use threads (2.764 s to 1.871 s at 8), and turbo with 0024 at 8 threads is 27 times faster than it (0.069 s).

## 3. The MXFP4 path (patch 0023) on host threads: measured, not changed

`bench_fp4` in turbo (`docs/ergo-mt-data/fp4_turbo.md`). A and B are the same code on this path (the patch touches the cuBLAS shim and adds a function to the memory manager), so
the three builds are three samples of one thing; kernel-loop seconds, median of 5.

| program | threads | A | B | control | speed-up over 1 thread (A) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `gemv` decode, SASS, 4 launches of 4096 x 8192 (134 M weights) | 1 | 0.519 | 0.518 | 0.515 | 1.00x |
| | 4 | 0.138 | 0.138 | 0.138 | 3.76x |
| | 8 | 0.074 | 0.073 | 0.072 | **7.0x** |
| | 16 | 0.076 | 0.076 | 0.076 | 6.8x |
| `gemm` prefill, SASS | 1 | 0.205 | 0.205 | 0.206 | 1.00x |
| | 4 | 0.055 | 0.064 | 0.055 | 3.7x (B's five runs: 0.055 to 0.068; A's 0.055 to 0.074: a 60 ms program, noise) |
| | 8 | 0.029 | 0.029 | 0.029 | 7.1x |
| | 16 | 0.028 | 0.028 | 0.028 | 7.3x |
| `gemv` decode, PTX-only binary, 2 launches | 1 | 1.087 | 1.099 | 1.088 | 1.00x |
| | 4 | 0.378 | 0.371 | 0.384 | 2.9x |
| | 8 | 0.207 | 0.207 | 0.203 | 5.3x |
| | 16 | 0.166 | 0.166 | 0.165 | 6.6x |

* **It already scales**: 7.0x on 8 cores for the SASS decode kernel, the same in simple mode (7.4x). The engine's block pool runs the kernel's blocks on `VGPU_THREADS` threads
  (`docs/performance.md`, "Host threads"); patch 0023's table is read-only and shared; the kernel's loads (`h_global`, `load_batch16`) read the chunks in place, with no lock on the way.
  `perf` at 1, 8 and 16 threads shows the same profile (`fast_float` 39% to 40%, `h_global` 10%, `load_batch16` 5%: `docs/ergo-mt-data/perf_fp4_threads.txt`): no lock and no shared counter appears with threads.
* **The second hardware thread of a core gives nothing** to the SASS path (0.074 s at 8, 0.076 s at 16) and 25% to the PTX interpreter (0.207 to 0.166). The default (`VGPU_THREADS` unset)
  is one thread per vCPU, which costs the SASS path nothing in time and 1.6 times the CPU seconds (0.96 s to 1.53 s for `gemv`).
* The PTX-only binary scales worse at 4 and 8 threads (2.9x, 5.3x). That is the PTX interpreter and its memory look-ups, which are part 2 of this round (`r15-ptx`), not this patch.
* Rate, decode kernel: 134 M weights in 0.074 s is 1.8 G weights per second on 8 cores (258 M per second on one thread; `turbo/docs/ergo-fp4.md` measured 226 M on a smaller rig before patch 0019).
  As arithmetic only, not a measurement of Ergo: 55 B active weights at that rate is about 30 s per token for the MXFP4 products alone on this machine, against 213 s at one thread.

Nothing was patched for this path because nothing was found to patch: the task's "threads for the MXFP4 unpack path" was already the engine's behaviour, and this round's contribution is the numbers.

## 4. Same bits

* **Unit test** `test_turbo_gemv_mt` (4 tests, in the `turbo` workflow's "CPU turbo tests" step): `gemv_view` against `gemv_rows` bit for bit at every dispatch target (avx2, avx512, bf16), both formats,
  12 shapes (k from 1 to 4100, `lda > k`, a NaN row), 6 ways of cutting the matrix into pieces (one piece; 64 KiB chunks from an offset; on rows; three random cuts, with odd offsets, empty pieces,
  pieces without bytes, and pieces at odd addresses), at 1, 2, 3, 8 and 16 threads: 720 products per target, all identical, on the rig. Also: what the view refuses; the pool (every piece of work once,
  four callers at once); `MemoryManager::view_run` against `read()` on real, uniform and untouched chunks at 2,000 random ranges, a store seen through a view, and every decline (past the end,
  across allocations, freed, a fault armed on copies or loads, a host mapping in reach of either end, a trial).
* **`scripts/r15/mt_prove.sh`** (the 8 configurations of round 13's `moe_prove.sh`, 2 layers): simple, A against B: program hash, D2H byte hash and counters identical in 8 of 8.
  Turbo: B at 1, 4 and 16 threads gives A's program hash in 8 of 8, and A's counters. `docs/ergo-mt-data/prove.txt`; run again on the final build: `final/prove.txt`.
* **`scripts/r6prove/prove-fp4.sh`** (the five `bench_fp4` programs, simple and turbo), A against B: no difference in output or counters (`proof-fp4.diff`).
* **`scripts/r6prove/prove.sh` with `KERNELS_ONLY=1`** (the 19 `bench_turbo` kernels, simple and turbo): D2H hash and counters identical in all 76 files (`kernels19.diff`).
* **The engine's tests around the files the patch edits**, on B on the rig (`final/ctest.txt`, `final2/`): 34 of 34 pass (`final2/ctest_all.txt`, the last build).
  `turbo/tools/check.sh` (the layer still rebuilds public turbo): rc 0, "turbo layer reproduces public resolved (615 files checked)" (`final2/check.txt`).
* The main tables were measured two commits before the last: the `VGPU_TURBO_GEMV_TRACE` line and the higher threshold for small products came after them (neither changes what a 33 MB
  product does). The last build was measured again on the first shape, 5 alternating rounds (`final2/moe_turbo_confirm.md`): B loop 0.404 / 0.117 / 0.069 / 0.063 s at 1 / 4 / 8 / 16 threads,
  B / A 0.945 / 0.274 / 0.164 / 0.146, control / A 0.993 to 1.004, one hash. `mt_prove.sh` on the last build: 8 of 8 (`final2/prove.txt`); unit tests 4 of 4.

## Limits and untested

* **Only n = 1 through `cublasGemmEx`** (and what reaches it: grouped, batched). cuBLASLt (PyTorch's linear layers) and n > 1 are part 5 of this round (`r15-lt`); they can call `gemv_view` and
  `vgpu_turbo_with_device_view_v1` as they are.
* **One machine**, one CPU model, 8 cores. The pass is at about 80% of this machine's read rate, so on a machine with more memory channels per core the scaling will differ; a two-socket machine
  (NUMA placement of the chunks) was not measured. The AVX-512F and AVX2 kernels are tested for bits but were not timed.
* **Not run**: PyTorch, mini-Ergo, Ollama (Ollama's kernels are PTX and do not reach cuBLAS; PyTorch reaches cuBLASLt, not this entry). No whole model, no 64 layers, no card.
* **The pool**: its threads are never joined; a program that unloads the cuBLAS shim library with `dlclose` while they exist would crash (no known program does; not tested). A `fork()` child computes on one thread.
  With several program threads calling cuBLAS at once, one of them has the pool and the others run alone: not measured.
* **The lock is held for the pass** (see "What is different"). A program whose other threads issue kernels while one thread runs decode products waits a little differently than before; not measured.
* The view is declined for memory mapped with `cuMemMap` (PyTorch's expandable segments), for managed and host-mapped memory, and under fault injection: those take 0021's copying pass, at its speed. How often
  a real framework's weights are in such memory was not measured.
* `moe_ergo` has collapsed by layer 7 in bf16 and by layer 4 in fp16 (above). A test program with weights that keep the activations alive would let longer runs be measured; not done here.
* The `turbo` workflow was not run for this branch (no pull request, by the round's rules); its test step was run by hand on the rig.

## Reproduce

```
cmake -B build -DVGPU_LTO=OFF && cmake --build build --target vgpu-enterprise      # A: r14-ergo-fold; B: this branch (then the shim targets, as scripts/ci-build-engine.sh does)
nvcc -std=c++17 -O2 -arch=sm_90 -cudart shared scripts/bench-programs/moe_ergo.cu -o bin/moe_ergo -lcublas
python3 -I scripts/r15/mt_ab.py --pairs 5 --threads "1:2,4:0-3,8:0-7,16:0-15" --gpu nvidia/h100 --env VGPU_JIT=1,VGPU_JIT_LINK=1,VGPU_JIT_FUSE=1 \
    --prog "cublas=bin/moe_ergo impl=cublas grouped=1 fused=1 layers=4" A=A/build/engine-build/shim:turbo B=B/build/engine-build/shim:turbo control=C/build/engine-build/shim:turbo
scripts/r15/mt_prove.sh A/build/engine-build B/build/engine-build bin/moe_ergo out
VGPU_TURBO_GEMV_TRACE=1 ...                                                         # one line at exit: products read in place, bytes, seconds
```

`scripts/r15/measure.sh` and `final.sh` are the exact command lists the rig ran.
