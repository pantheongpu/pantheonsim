# Round 34 part W: CPU-side scaling of the turbo CPU path (no card)

Branch `r34-cpuscale`, off origin/r34-pr d4c8350a6. **No code change ships**: the decides found no serial part big enough to pay, and the two
fixes built for the largest candidates (patch 0143 in two forms, below) were measured slower or no faster, so they were taken out again (they
stay in the branch history: commits "HOSTPOOL v2" and "0143 VGPU_TURBO_EXACTVIEW"). What ships: the scripts (`scripts/r34-cpuscale/`), this doc
and its data (`docs/cpuscale-r34-data/`). Patch number 0143 is unused.

Rig: AWS c7i.4xlarge (Xeon Platinum 8488C, 8 cores x 2 hyperthreads = 16 vCPUs, vCPU i and i+8 one core), us-east-1, Ubuntu 24.04, g++-13,
CUDA 13.0 toolkit (no driver), torch 2.14.1, Ollama 0.21.0. The brief asked for a c7i.16xlarge at 8/16/32/64 threads; the account's vCPU quota
(32) allowed only the 4xlarge, so the counts are 1/2/4/8/16. Every number below was measured on this rig.

## How it was run

`scale.py` (ab26.py's alternation with the vCPU set part of each variant), `run.sh` (rows), `table.py`. The simulator sizes every pool from the
process's affinity (`vgpu::host_cpus`), so `taskset` alone sets the thread count: 1 = `0`, 2 = `0-1`, 4 = `0-3`, 8 = `0-7` (one per core),
16 = `0-15`. `VGPU_THREADS` was left unset (=1 would also make blocks run in order). turbo, simulated nvidia/a10g, `VGPU_MEMO=0`,
`VGPU_HOST_GPU_ROUTE_DIR=off`, no card (so no launch goes to a GPU), the 0090 defaults; `d0` = `VGPU_HOST_GPU_DEFAULTS=0` on 16 vCPUs.
Median [min-max] of 3 kept runs after 1 warm (a decides pass; the rule's 5 + 2 was not run because nothing was built to compare), the order
rotated and reversed each round, one process at a time.

Rows: mini-B (`mini_ergo.py` 1024 hidden, 12 layers, prompt 128, 32 new), mini-h2048 (`configs.sh h2048`, prompt 64, 16 new), `sgemm`
(`scripts/r34-cpuscale/sgemm.cu`: cublasSgemm 4096, small-integer inputs so the result is exact in any order), `sgemmk` (the same file, a
16x16 tiled kernel at 1024: the SASS interpreter), smollm2:135m (Ollama 0.21, `fold_oll.py`: 5 warm prefills, a 64-token decode: the
decode-heavy row).

## 1. The scaling table (`docs/cpuscale-r34-data/table.md`, x = speed-up against 1 vCPU)

| row | metric | 1 | 2 | 4 | 8 | 16 | d0 (16) |
|---|---|---|---|---|---|---|---|
| mini-B | prefill tok/s | 44.88 [44.41-44.89] | 52.95 x1.18 | 72.37 x1.61 | 83.28 [80.89-84.97] x1.86 | 78.46 x1.75 | 77.10 x1.72 |
| mini-B | decode tok/s | 10.35 [10.16-10.38] | 10.52 x1.02 | 10.59 x1.02 | 10.44 x1.01 | 10.37 x1.00 | 10.40 x1.00 |
| mini-B | process wall s | 8.448 | 7.873 x1.07 | 7.209 x1.17 | 7.053 x1.20 | 7.164 x1.18 | 7.191 x1.17 |
| mini-h2048 | prefill tok/s | 81.12 [81.10-81.50] | 84.84 x1.05 | 93.50 x1.15 | 97.57 [96.56-97.85] x1.20 | 94.11 x1.16 | 89.50 x1.10 |
| mini-h2048 | decode tok/s | 25.13 | 25.14 x1.00 | 26.07 x1.04 | 26.27 x1.05 | 26.25 x1.04 | 25.79 x1.03 |
| sgemm 4096 | s per product | 2.369 [2.341-2.379] | 1.228 x1.93 | 0.657 x3.61 | 0.406 [0.404-0.408] x5.84 | 0.373 x6.35 | 0.380 x6.23 |
| sgemmk 1024 | s per launch | 2.425 [2.413-2.457] | 1.222 x1.98 | 0.608 x3.99 | 0.310 [0.310-0.316] x7.83 | 0.314 x7.71 | 0.318 x7.62 |
| smollm2 | prefill tok/s | 69.85 [69.65-70.30] | 102.5 x1.47 | 158.1 x2.26 | 219.6 [218.8-222.2] x3.14 | 216.6 x3.10 | 212.5 x3.04 |
| smollm2 | decode tok/s | 6.04 [5.98-6.07] | 5.43 x0.90 | 8.26 x1.37 | 10.63 [10.45-10.76] x1.76 | 12.77 x2.11 | 1.405 x0.23 |
| smollm2 | first token s | 4.341 | 2.905 x1.49 | 2.057 x2.11 | 1.659 x2.62 | 1.615 x2.69 | 1.639 x2.65 |

Outputs: one hash per row at every thread count (mini-B 80f307d4, mini-h2048 94e91399, sgemm 48ecef9c, sgemmk 1000b2b0 = cublasSgemm 1024's,
smollm2 40c7c1cd), so the thread count changes no bits. d0 changes smollm2's text and decode (320c932f, 1.4 tok/s: the 0090-defaults effect
round 30 part J already saw), nothing else.

Reading: the big single products scale (cublasSgemm x5.8, the interpreter's grid x7.8 on 8 cores; hyperthreads add little or lose). The model
rows do not: mini-B prefill x1.86, mini-h2048 x1.20, decode x1.0, and the process wall of mini-B only x1.20 (2 s start-up and 3 s decode are
one thread). The second hyperthread of each core loses on every prefill row (16 below 8).

## 2. Where the serial time goes (perf, `docs/cpuscale-r34-data/perf-summary.txt`, `main8.txt`, `callers8.txt`)

Flat `perf record -F 999 -k CLOCK_MONOTONIC` of mini-B (no frame pointers), cut to the program's STAMP windows; `serial.py` buckets the window
by 20 ms and classes each bucket by threads busy; `mainprof.py` / `callers.py` (one `--call-graph dwarf` run) take the program thread alone.

* **Decode is one thread** (mini-B 3.1-3.2 s at every count, 100% of the window at <1.5 threads busy): `axpy_ld_avx512` (turbo_gemm16's
  gemm_nn with one column) 40%, the rest per-launch host work (`step_warp` of tiny grids, `plan_scatter_add`, `__tls_get_addr`, mutexes, malloc).
  Round 30's `VGPU_TURBO_NN_ROWS` (rows of the n = 1 product shared out) was re-checked here: 9.05 / 8.76 tok/s against 10.64 / 10.56 off at
  8 vCPUs, 10.71 / 10.81 against 10.42 / 10.64 at 4 (same sha): still a loss at 8 (the weights are in cache; turbo/docs/cpuamx-r30.md).
* **Prefill is a chain of short parallel operations issued by one thread.** At 8 vCPUs the program thread is on a CPU 98% of the window
  (1637 of 1677 samples), and the window is 80% "4-8 threads busy": not a serial phase but each operation's own parallel efficiency. The
  program thread's time (callers8.txt): cuBLAS exact products 37% (their own share of the blocks, the operand copies, page faults),
  kernel launches 53% (interpreter inline work, atomics kernels `global_lockfree`/`reduce_value`, module loads `pick_cubin`/`parse_cubin`),
  cudaMemcpy 5.5%. No single part is more than ~10% of the window.
* **The exact f16 GemmEx product's threads are costly.** `hostgemm::avx2::Ops<float>::block<HalfLoader>` takes 0.93 CPU-s at 1 vCPU and 4.1
  CPU-s at 8 for the same instruction count (`-e instructions:u`: 13.4 and 13.0 units): `hostpar::parallel_for` makes n - 1 new
  `std::thread`s per product (strace: 3404 clone3 in one mini-B run; 483 products), each starting cold (fresh thread_local panels, page faults,
  munmap TLB shoot-downs). A stand-alone bench of the same call (`hgbench.cpp`, m=1024 n=128 k=1024 and two other shapes, fresh operand copies
  or not) scales x4.9 to x6.2 on 8 threads, so it is the in-process churn, not the kernel.
* Memory bandwidth is not the limit on these rows (round 30 measured 73.8 GB/s on this rig type; no row reads near it).

## 3. Fixes tried (patch 0143, both removed)

Measured on mini-B (the one row with a clear candidate), A/B against base in the same session, two rounds each, same sha (80f307d4) everywhere:

| variant | prefill s at 8 vCPUs | prefill s at 16 | prefill s at 1 | decode tok/s at 8 |
|---|---|---|---|---|
| base | 1.456, 1.463, 1.477, 1.446, 1.480, 1.478 | 1.572, 1.565, 1.570, 1.568 | 2.848, 2.849 | 10.58, 10.70, 10.68, 10.51 |
| (a) HOSTPOOL v1: kept helpers on a condition variable | 2.025, 1.691 | - | - | 10.57, 10.00 |
| (a) HOSTPOOL v2: kept helpers that poll 60 us, caller polls 2 ms, unclaimed slots closed | 1.654, 1.652 | 1.538, 1.547 | - | 9.73, 10.00 |
| (b) HOSTPOOL=engine: the pieces on the engine's own launch workers (`run_parallel_raw` by dlsym) | 1.764, 1.739 | 1.576, 1.588 | - | 9.49, 10.57 |
| (c) EXACTVIEW: the exact product reads A in place (patch 0024's view) | 1.737, 1.424 | - | 3.121, 3.110 | 10.53, 10.52 |
| (c) with EXACTVIEW=0 (same build) | 1.457, 1.484 | - | 2.841, 2.847 | 10.53, 10.51 |

* (a), (b): kept threads cut the products' CPU time to round 1-thread levels (block 4.1 -> 1.2 CPU-s under perf) but the prefill got slower at
  8 vCPUs (+13% to +20%) and was equal at 16: with the engine's 8 launch workers, the kept helpers and the program thread on 8 CPUs, woken
  helpers start late and the program thread waits; fresh threads are placed on idle CPUs by the scheduler and start at once. Pinning helpers
  to CPUs would fight the engine's own workers and a customer's affinity; not tried.
* (c): reading A in place (932 products, 579 MB not copied, 0 declined) saves the copy but the per-element chunk lookup in gemm_with's
  packing (which reads each element many times) costs more: 1 vCPU 2.84 -> 3.11 s (+9.5%); 8 vCPUs noisy, no gain. The copies were a smaller
  part than the program-thread profile suggested (the page-fault and munmap samples in it are mostly thread churn, not the copies).

## 4. What would pay (not built)

* The program thread's chain: fewer, larger operations (fusing the small kernels between products) or overlapping independent launches; this
  is part T's per-launch territory (0140), not a CPU-scaling fix.
* Decode: the n = 1 product and the launches around it are one thread and in cache; only cutting per-launch host cost helps (part T).
* The exact GemmEx path at large n: a packed-once A (convert the operator to float once per product, then pack from it) would make the
  in-place read pay; worth a try only if a row shows this product dominant (on mini-B it is 15% of the program thread).
* 32/64-thread counts: need the c7i.16xlarge (quota pending). The 8 -> 16 step already loses on prefill rows, so wider counts are expected to
  lose more on these rows unless the per-operation work grows (larger models, longer prompts).

## 5. Recommendation

No new switch, no default change. On a card-less host, turbo uses the CPUs well for single large products and grids (x5.8 to x7.8 on 8 cores)
and poorly for LLM rows (x1.2 to x3.1), whose limit is the chain of small operations on the program thread. Hyperthreads: 8 vCPUs one per core
beat 16 on every prefill row here.

## Not tested

* 32 and 64 threads (quota); a second hyperthread pairing other than i / i+8.
* granite3.1-moe:1b (the second Ollama row) and llama-size models card-less.
* The rules' 5 kept + 2 warm medians: the decides pass ran 3 + 1; the fix A/Bs ran 2 rounds each (no change ships).
* 140-file proof, stub suites and check.sh with a change: nothing ships; check.sh passes on the branch (no turbo/ change against base).
