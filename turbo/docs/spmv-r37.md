# Sparse products beside native: results that stay on the card (round 37 part H)

Patch 0202, `VGPU_HOST_GPU_LIBSTAY`. Rig: AWS g5.2xlarge, A10G (sm_86), 8 vCPU, driver 620.70.10, PyTorch 2.14.1 with CUDA 13.0, 2026-12-25/26. "Native" is the same program on the real driver.
"SPARSE" is round 36's `VGPU_HOST_GPU_LIBS2_MORE_SPARSE` (patch 0186), "both" is SPARSE and LIBSTAY.

## Result

- SpMV: 0.072 ms a step, from 0.211; native 0.062 (3.4 times native before, 1.2 now). Twenty products in a chain: 0.64 ms from 4.99, native 0.48.
- The cause was not sparse, so other programs that only call libraries gain as well: transforms 0.043 ms from 0.42, convolutions 0.071 from 0.79, repeated triangular solves 3.59 from 5.02 with SPARSE alone.
- Results: with both switches every timed case has native's bytes, or differs from native about as much as a second native run does. 296 sparse checks: 174 of the 176 that native repeated in all rounds have native's bytes, with SPARSE and with both.
- A first version of the patch crashed (section "Before the driver is up"). It is fixed, and the crash has a test.
- **Both switches are proposed as defaults.** They are in both defaults lists on this branch, by the commit that reverts 8a7fba991. The proofs below ran with them
  on: on an A10G, and on an sm_120 card (section "On an sm_120 card"). Not covered: several devices.

## Where the time went

A sparse product by itself was on the card already. Around it, each call

1. waited for the card, twice;
2. copied its result back to the host, because the runtime left a result on the card only while the card already held something alone, and only a launched kernel ever made that so.
   A program that only calls libraries has none: the counters of 25 calls read `narrow_calls=0 queued=0` and 6.25 MiB back;
3. asked the kernel about every page of its operands (PAGEMAP_SCAN), to see whether the host had written them. In a profile of the chain, after 1 and 2 were fixed, this was 45% of the time.

## What the patch does

While the driver is up and the card-first admission is on (patch 0080 turns it on at the first cuSPARSE, cuFFT, cuDNN, cuSOLVER or vector call the card computes):

- a library call settles by its operands although the card holds nothing alone yet: its result stays there, and the program's next read fetches it;
- cuSPARSE calls that write no host memory are queued behind the work before them (SpMV, SpMM, sampled products, sparse to dense, solves, copies);
- an operand once pushed is shared and guarded as a launch shares it, so it is not scanned again. In the chain the page scans fell from 3,044 to 1.

Not in exact mode, a verify run, or when the runtime computes in its helper process.

## Timed rows

ms a step: the median of 5 kept runs [min, max] after 2 warm ones, a process each, the order rotated; A/A is the same variant a second time in the rotation; "defaults 0" (`VGPU_HOST_GPU_DEFAULTS=0`) is
one run. `scripts/r37-spmv/rows.sh`, `sp37.py`. Taken on the first build (main's engine, before the crash fix).

| case | native | unset | A/A | SPARSE | both | A/A | unset / both | both / native | defaults 0 | bytes against native: unset, both |
|---|---|---|---|---|---|---|---|---|---|---|
| spmv | 0.062 [0.061, 0.063] | 0.211 [0.206, 0.215] | 0.209 | 0.208 | 0.072 [0.071, 0.074] | 0.072 | 2.9 | 1.17 | 5.451 | same, same |
| spmv_f64 | 0.072 [0.072, 0.074] | 0.291 [0.284, 0.293] | 0.294 | 0.295 | 0.083 [0.083, 0.085] | 0.084 | 3.5 | 1.15 | 6.213 | same, same |
| spmv_chain | 0.480 [0.478, 0.481] | 4.989 [4.806, 5.177] | 4.880 | 4.999 | 0.644 [0.611, 0.670] | 0.666 | 7.8 | 1.34 | 69.4 | same, same |
| spmv_read | 0.122 [0.122, 0.126] | 0.245 [0.239, 0.251] | 0.242 | 0.244 | 0.191 [0.188, 0.195] | 0.191 | 1.3 | 1.57 | 5.441 | same, same |
| spmv_big | 0.329 [0.329, 0.329] | 1.186 [1.164, 1.211] | 1.165 | 1.161 | 0.348 [0.347, 0.351] | 0.347 | 3.4 | 1.06 | 117 | same, same |
| spmv_small | 0.033 [0.032, 0.034] | 0.103 [0.099, 0.105] | 0.103 | 0.104 | 0.049 [0.047, 0.049] | 0.049 | 2.1 | 1.47 | 0.212 | same, same |
| spmm | 0.190 [0.189, 0.191] | 0.237 [0.234, 0.239] | 0.238 | 0.238 | 0.213 [0.213, 0.216] | 0.214 | 1.1 | 1.12 | 16.1 | 1.0e-09, 9.7e-10 (native itself 8.8e-10) |
| cg | 1.395 [1.346, 1.405] | 3.206 [3.121, 3.255] | 3.191 | 2.798 | 2.532 [2.427, 2.577] | 2.558 | 1.3 | 1.81 | 48.2 | same, same |
| gemm_8k_d8 | 0.466 [0.463, 0.474] | 6.219 [6.104, 6.359] | 6.186 | 0.611 | 0.599 [0.590, 0.605] | 0.594 | 10.4 | 1.29 | 110 | same, same |
| gemm_read | 0.715 [0.703, 0.717] | 7.176 [7.117, 7.230] | 7.114 | 1.077 | 1.042 [1.021, 1.056] | 1.065 | 6.9 | 1.46 | 108 | same, same |
| gemm_use | 1.528 [1.521, 1.538] | 80.0 [79.8, 80.2] | 80.1 | 1.879 | 1.874 [1.865, 1.900] | 1.882 | 42.7 | 1.23 | 297 | 1.9e-09, 2.5e-09 (native itself 2.5e-09) |
| spsv | 1.110 [1.108, 1.116] | 3.125 [3.115, 3.156] | 3.098 | 1.204 | 1.165 [1.162, 1.171] | 1.167 | 2.7 | 1.05 | 3.098 | 1.6e-08, same |
| spsv_solves | 3.535 [3.533, 3.543] | 63.8 [63.5, 64.0] | 64.1 | 5.022 | 3.590 [3.586, 3.596] | 3.583 | 17.8 | 1.02 | 63.7 | 1.1e-07, same |
| spsm | 1.275 [1.271, 1.281] | 7.924 [7.894, 8.207] | 8.120 | 1.340 | 1.325 [1.315, 1.329] | 1.327 | 6.0 | 1.04 | 7.850 | 1.6e-08, same |
| torch_trisolve | 1.074 [1.072, 1.078] | 2.891 [2.830, 2.930] | 2.893 | 1.181 | 1.099 [1.093, 1.105] | 1.096 | 2.6 | 1.02 | 2.849 | 1.6e-08, same |
| csr_add | 0.640 [0.637, 0.641] | 54.1 [53.8, 66.8] | 53.9 | 0.830 | 0.788 [0.775, 0.799] | 0.789 | 68.6 | 1.23 | 91.6 | same, same |
| sampled_addmm | 0.196 [0.195, 0.198] | 32.2 [31.2, 34.0] | 32.2 | 0.293 | 0.249 [0.244, 0.251] | 0.246 | 129.3 | 1.27 | 37.7 | 7.5e-08, same |
| spmv_coo | 0.142 [0.141, 0.142] | 0.257 [0.256, 0.266] | 0.259 | 0.266 | 0.226 [0.219, 0.234] | 0.223 | 1.1 | 1.60 | 22.6 | same, same |
| spmv_csc | 0.083 [0.082, 0.085] | 10.9 [10.8, 11.2] | 10.9 | 0.136 | 0.117 [0.113, 0.119] | 0.117 | 93.2 | 1.41 | 11.1 | 8.7e-08, 7.4e-08 (native itself 7.2e-08) |
| spmm_coo | 0.297 [0.297, 0.300] | 0.389 [0.386, 0.393] | 0.389 | 0.387 | 0.350 [0.343, 0.359] | 0.348 | 1.1 | 1.18 | 64.4 | 2.1e-10, 2.1e-10 (native itself 2.1e-10) |
| to_dense | 0.330 [0.330, 0.330] | 142 [127, 145] | 143 | 0.386 | 0.343 [0.342, 0.345] | 0.343 | 414.7 | 1.04 | 137 | same, same |
| to_sparse | 0.223 [0.221, 0.227] | 32.4 [32.3, 32.9] | 32.4 | 0.401 | 0.397 [0.385, 0.403] | 0.399 | 81.6 | 1.78 | 32.4 | 1.4e+00, same |
| gcn_train | 1.722 [1.708, 1.745] | 2.784 [2.724, 2.826] | 2.768 | 2.801 | 2.605 [2.549, 2.637] | 2.566 | 1.1 | 1.51 | 350 | same, same |
| gcn2_train | 1.326 [1.320, 1.344] | 4.085 [3.995, 4.105] | 4.079 | 2.302 | 2.251 [2.212, 2.266] | 2.229 | 1.8 | 1.70 | 208 | 8.2e-09, 1.0e-08 (native itself 9.1e-09) |
| gemv | 0.056 [0.055, 0.056] | 0.120 [0.119, 0.122] | 0.120 | 0.121 | 0.076 [0.075, 0.078] | 0.076 | 1.6 | 1.36 | 4.535 | same, same |
| dot | 0.036 [0.036, 0.036] | 0.073 [0.073, 0.076] | 0.074 | 0.074 | 0.054 [0.053, 0.055] | 0.053 | 1.4 | 1.49 | 2.263 | same, same |
| fft | 0.024 [0.023, 0.024] | 0.423 [0.415, 0.436] | 0.418 | 0.417 | 0.043 [0.043, 0.043] | 0.043 | 9.8 | 1.82 | 4.483 | same, same |
| cholesky | 0.174 [0.169, 0.174] | 0.264 [0.261, 0.276] | 0.269 | 0.266 | 0.261 [0.261, 0.273] | 0.264 | 1.0 | 1.50 | 1.914 | same, same |
| conv | 0.064 [0.064, 0.065] | 0.790 [0.743, 0.867] | 0.754 | 0.772 | 0.071 [0.071, 0.072] | 0.072 | 11.1 | 1.11 | 46.9 | same, same |

`to_sparse` differs with the switches unset by order only (turbo/docs/spgemm-r36.md). Rows of LIBSTAY alone are in the data (one run each): it carries the SpMV gain without SPARSE.

On the tree handed back (355bfd44c, with LAUNCHPATH on by default), both switches 0 against both on, with an empty route directory and an empty program history for every variant (`rows-355bfd44c.tsv`):

| case | native | both 0 | A/A | both on | A/A | on / native | defaults 0 |
|---|---|---|---|---|---|---|---|
| spmv | 0.062 [0.061, 0.063] | 0.207 [0.201, 0.216] | 0.207 | 0.072 [0.071, 0.072] | 0.070 | 1.15 | 5.22 |
| spmv_chain | 0.479 [0.478, 0.481] | 4.678 [4.662, 4.849] | 4.742 | 0.613 [0.583, 0.631] | 0.580 | 1.28 | 65.36 |
| fft | 0.024 [0.024, 0.025] | 0.418 [0.402, 0.495] | 0.402 | 0.041 [0.041, 0.044] | 0.041 | 1.70 | 4.40 |
| gemv | 0.056 [0.055, 0.057] | 0.118 [0.118, 0.124] | 0.118 | 0.073 [0.073, 0.073] | 0.073 | 1.31 | 4.20 |

The same with more cases on an earlier merge (cc5e6eb2d, `rows-clean-cc5e6eb2d.tsv`): one product read every step 0.250 to 0.193 (native 0.122), `dot` 0.073 to 0.054 (0.036), convolution 0.761 to 0.072 (0.064), 20 solves
63.5 to 3.59 (3.53), conjugate gradients 3.22 to 2.52 (1.40).

What is still above native: conjugate gradients at 1.8 times (its remaining cost is not the product and was not traced), `spmv_read` at 1.6 (the program reads every result), and very small calls, where
about 10 to 20 microseconds a call are left.

## The dense product

`m @ m`, 512 x 512 float32, native 0.042 ms. The router tries plans in its first runs, so these rows have 8 warm runs before the 5 kept (`dense.tsv`). On 355bfd44c, which has part C's patch 0198 with its healing rule:

| plan | both switches 0 | A/A | both on | A/A | on / native |
|---|---|---|---|---|---|
| the router's own (it settles on "default") | 0.291 [0.290, 0.293] | 0.301 | 0.293 [0.288, 0.300] | 0.292 | 6.9 |
| card plan from the start (`VGPU_HOST_GPU_ALL=1`) | 0.296 [0.292, 0.311] | 0.295 | 0.047 [0.047, 0.049] | 0.047 | 1.12 |

Read back every step (cc5e6eb2d): 0.362 and 0.362 under the router's plan, 0.363 and 0.334 on the card plan, native 0.213. All have native's bytes.

**Take these rows from an emptied program history, not only an emptied route directory.** Two records decide the plan: the route directory (`VGPU_HOST_GPU_ROUTE_DIR`) and the program history (`VGPU_HOST_GPU_HISTORY`, by default
`~/.cache/pantheonsim/host-gpu-history`). A library-only program that ran three times on a build before patch 0198 can have a "tiny" record there, and part C measured such a program at a sixth of its speed. The healing rule now in
0198 is part C's to prove; the rows here and in the two tables above start with both empty (`one.sh` puts the history under the route directory's name). The first table's rows were taken before this was known. They used a new
directory name each, which is part of the history's key, and they agree with the rows above.

So LIBSTAY closes this gap (7 times native here; part C saw 11) when the run is on the card plan.

**An earlier version of this section said that the router cannot find that plan, because its record of a program without kernels holds no work. That was wrong.** The router prices a run by its whole wall time. These runs last about 1.1 s
and have 25 products in them, so the card plan saves 6 ms to 38 ms, less than starting the driver costs: the plans tie, and the choice falls either way. With enough products the router finds the card plan by itself
(`long-sm120.tsv`, the sm_120 card, both switches on, one process after another from an empty record):

| steps in the run | run 1 (default plan) | run 2 (card trial) | run 3 (CPU trial) | runs 4 to 10 (its choice: card) | native |
|---|---|---|---|---|---|
| 10,000 | 0.271 ms, 10.2 s in all | 0.026 ms, 1.6 s | 1.52 ms, 16.6 s | 0.026 ms, 1.5 to 1.6 s | 0.024 ms, 1.8 s |
| 100,000 | 0.255 ms, 33.5 s | 0.026 ms, 4.2 s | 1.50 ms, 152 s | 0.026 ms, 4.1 to 4.3 s | 0.024 ms, 4.4 s |

Two things remain:

- A cuBLAS or cuBLASLt product does not turn the card-first admission on (patch 0080 listens to the other libraries only), and LIBSTAY needs it, so on the "default" plan LIBSTAY does nothing for a product. To engage it there would
  change every PyTorch program with a linear layer. Not proposed here.
- **A defect, older than this patch: one library call at the wrong moment sent the rest of the program to the host.** While the driver's start thread loads the card's cuBLAS (for patch 0130's warms from a record), the library is
  "tried and not ok", which the runtime took for "refused": the call got "never in this process" and the shim asked no more. It shows in run 3 above, the trial of the CPU plan, which the router ends after a second or so and which then
  should have moved to the card, and in every run when the driver is not started ahead (`VGPU_HOST_GPU_PRESTART=0`). Patch 0216, on branch r37-libstart, `turbo/docs/libstart-r37.md`.

Before patch 0198 this product went from 0.31 to 2.2 ms from the third run on. With 0198, also as narrowed later, that is gone here too: the trials of the CPU plan (runs 3 and 5) still show 2.1 ms, later runs are at 0.30.
The card trials (runs 2 and 4) show 0.049 with LIBSTAY. With `VGPU_HOST_GPU_PRESTART=0` set by hand every run stays at 2.2 ms.
To repeat it, on a rig laid out as in `scripts/r37-spmv`:

    bash s/dense37.sh <tree> dense gemm_d        # 8 warm + 5 kept, all plans, prints every warm run
    # or one variant by hand, eight times with the same route directory name (here "try"):
    PROG=sp37.py bash s/one.sh d/try.log <tree> try gemm_d --dump d/try.pt

## Before the driver is up

The first version crashed: the dense product above segfaulted in 16 of 28 timed runs with both switches, from the fourth run on. When a run does not start the driver ahead (a recorded route
says to hold off, or `VGPU_HOST_GPU_PRESTART=0`), a library call the runtime refuses goes back to the host. A call settled by its operands passes a driver function on that way, and it was not loaded.
Until this patch memory held by the card implied a started driver. LIBSTAY settled calls without that. Now a started driver is part of the rule.

| hunt (`crash37.sh`), both switches on | first version | fixed |
|---|---|---|
| the dense product, one route directory, driver started ahead | 9 of 12 crash | 0 of 70, and 0 of 20 on 355bfd44c |
| the same, driver not started ahead | 11 of 12 | 0 of 70, and 0 of 20 on 355bfd44c |
| first call refused before the driver is loaded: cuBLAS gemm, gemv, trsm; cuBLASLt; cuFFT | all 5 crash | none, results right |
| the same for cuBLAS dot, cuSPARSE, cuSOLVER | not reached: the shim did not offer the call | not reached |

For the calls not reached, and for cuDNN (not run), the evidence is the code. Only `lib_call` (cuBLAS, cuBLASLt) and `r28libs2_call` (every other library) settle a call by its operands, and both, as well as
the rule that queues a call, ask the one function `r37ls_by_operands`. The short launch path that shares the queue rule checks for a started driver itself. The stand-in suite `libstay` has a step
that crashed the first version.

## The operand guard: what happens when the host touches a result

A result that stays on the card is out of date in the simulator's memory until somebody looks. The guard is the one launches have used since round 25, and LIBSTAY adds no other way in:

- **Any copy, fill or free**, through every `cudaMemcpy` / `cuMemcpy` form, on any stream or thread, goes through the simulator's memory manager. That asks the gate first; the gate waits for queued
  work and fetches the 64 KiB chunks concerned. A write takes the chunk back from the card, and the next call pushes it.
- **Pinned, mapped and managed memory**, which the program reads through a plain pointer with no call at all, lies outside the simulated device memory. A call with such an operand is refused for the card and
  computed on the host before it returns. Its other operands are fetched through the gate. These calls gain nothing.
- **A second thread**: the gate and the library calls take the same lock.
- A plain pointer to ordinary device memory is no case: it is not valid on the host with a real card either.

`guard37.cu` tests this. It launches no kernel, uses whole numbers so that every answer is known, and has 27 cases: 12 ways to read a result, 6 ways to write an operand between calls, the matrix changed under
its descriptor, pinned and managed operands through plain pointers, memory freed with work queued and used again, a second thread in turns, and four threads whose vectors share 64 KiB chunks.

| `guard37.sh` | runs with all 27 right |
|---|---|
| 976392d6: native, unset (both on), DEFAULTS=0, LIBSTAY, both | 10 of 10 each |
| 355bfd44c: unset, routes recorded over the runs | 10 of 10 |
| 355bfd44c: unset, driver started ahead, and not | 3 of 3 each |

In each run with the switch about 1,000 calls were settled by their operands and queued, and the 16 with pinned or managed operands were refused.

To see that the test can fail, the guard was broken on purpose in a scratch tree, two runs each. When a result left on the card is not announced to the gate, 15 of the 27 cases are wrong. When a shared operand is not guarded against
host writes, 6 are wrong. With LIBSTAY off both broken trees pass, as the paths are then not used.


Not tested: memory shared with another process, arrays bound to textures as operands, several devices.

## Proofs

**All of these ran on one tree, 355bfd44c**: this branch with both names in both defaults lists, on r37-pr 63ba63434 (LAUNCHPATH a default, 0198 with the healing rule). The branch head merges r37-pr b1c91a7e0 on top, which changes documents only.
The 140 files are compared with r37-pr 40a79acae. Script: `scripts/r37-spmv/final6.sh`.

| check | result |
|---|---|
| unit tests | 211 of 211 (`test_turbo_libstay_r37`, `test_turbo_defaults_r28`, `test_turbo_archtile_r37` among them) |
| stand-in suites | 24 of 24 (`libstay`, `archtile`) |
| 140 files, unset (both on) and `DEFAULTS=0` | 0 differ, 0 differ |
| crash hunt, guard | 0 of 40 runs crash; 16 of 16 guard runs right |
| 296 sparse checks, native's bytes, unset (both on); native repeats 178 | 174 |
| 140 library cases, native's bytes; native repeats 134 | 106 |
| timed runs that ended with an error | 0 |

Two sparse checks that native repeats in every run differ: they pass their scalars in device memory (`gemm.devscalars`, `gemm.devscalars.copy`, 4.6e-08). The second had native's bytes with SPARSE off.

The library cases gave 106 on this tree and 113 on an earlier one (976392d6). In all runs with 106 the first 17 cuBLAS products were computed on the host because the card's cuBLAS was still loading (counter `warm_calls=17`); in all with 113
it was 0. The switches do not matter: two runs with both at 0 on 59e895269 also gave 106 (`libcheck140-control.tsv`). None of the cases is sparse.

`check-ctest --subset` gives rc 0 on 355bfd44c. Not repeated after 976392d6: the guard's native and DEFAULTS=0 variants. mini-B ran on the first build only.

`test_turbo_spkeep_r36` asserted that SPARSE is off when unset. It now asserts that unset follows the defaults list and that `DEFAULTS=0` turns it off.

No regression, 355bfd44c, both switches 0 against unset:

| program | native | both 0 | A/A | unset | A/A |
|---|---|---|---|---|---|
| resnet18, torch.compile, 50 calls, ms a call | 1.139 | 1.611 [1.588, 1.621] | 1.585 | 1.603 [1.527, 1.643] | 1.596 |
| resnet18, 2,000 calls | 1.121 | 1.527 [1.501, 1.550] | 1.520 | 1.521 [1.502, 1.552] | 1.513 |
| mini-B prefill, s (first build) | 0.598 | 0.468 | 0.466 | 0.471 | 0.468 |
| mini-B decode of 32 tokens, s (first build) | 1.198 | 2.069 | 2.060 | 2.073 | 2.083 |

resnet18's outputs have native's bytes and mini-B's tokens are native's in every variant.

## On an sm_120 card

Rig: AWS g7e.2xlarge, RTX PRO 6000 Blackwell Server Edition, 8 vCPU, driver 620.70.10, PyTorch 2.14.1 with CUDA 13.0, 2026-12-26. Tree f1f1e9076 (both names in the lists, r37-pr e783139b3 merged). "Off" is both switches at 0,
"on" is unset. 2 warm and 5 kept runs, order rotated. ms a step, on the card's own profile (`rows-sm120.tsv`):

| case | native | off | A/A | on | A/A | off / on | on / native | defaults 0 |
|---|---|---|---|---|---|---|---|---|
| spmv | 0.0308 [0.0304, 0.0319] | 0.1243 [0.1235, 0.1248] | 0.1282 | 0.0332 [0.0326, 0.0334] | 0.0335 | 3.7 | 1.08 | 3.13 |
| spmv_chain | 0.2425 [0.2384, 0.245] | 2.766 [2.745, 2.784] | 2.726 | 0.3064 [0.3031, 0.3088] | 0.3054 | 9.0 | 1.26 | 40 |
| fft | 0.0161 [0.0145, 0.0164] | 0.4308 [0.4137, 0.4315] | 0.4267 | 0.0255 [0.0253, 0.0256] | 0.0255 | 16.9 | 1.58 | 2.94 |
| gemv | 0.0212 [0.021, 0.0215] | 0.0601 [0.0593, 0.061] | 0.0603 | 0.0282 [0.0273, 0.0282] | 0.0282 | 2.1 | 1.33 | 3.32 |
| cg | 0.7251 [0.7201, 0.7282] | 1.688 [1.678, 1.696] | 1.697 | 1.121 [1.119, 1.128] | 1.115 | 1.5 | 1.55 | 27.1 |
| dot | 0.0171 [0.0169, 0.0173] | 0.0318 [0.0292, 0.0323] | 0.0324 | 0.023 [0.0229, 0.0231] | 0.0229 | 1.4 | 1.35 | 1.61 |
| conv | 0.0353 [0.034, 0.0355] | 0.7496 [0.735, 0.8156] | 0.7498 | 0.0377 [0.0372, 0.0387] | 0.0382 | 19.9 | 1.07 | 26.7 |
| spmv_read | 0.0644 [0.0614, 0.065] | 0.1457 [0.141, 0.1471] | 0.1425 | 0.1245 [0.1231, 0.1277] | 0.1252 | 1.2 | 1.93 | 3.06 |
| spsv_solves | 3.081 [3.081, 3.083] | 48.89 [48.75, 49.43] | 49.21 | 3.106 [3.104, 3.107] | 3.106 | 15.7 | 1.01 | 47.9 |

On a simulated A10G on this card the same nine cases are within 4% of these (`rows-sm120-sima10g.tsv`). Every "on" row has native's bytes, on both profiles.

The dense product, 8 warm and 5 kept runs (`dense-sm120.tsv`): native 0.0247; on the card plan 0.269 off and 0.0263 on (1.06 times native). On the router's own plan it is the tie described above: of the four variants some settle on the card
and some on the CPU plan, with the switches off as well as on.

| check, tree f1f1e9076 on the sm_120 card | result |
|---|---|
| unit tests; `check-ctest --subset` | 212 of 212; rc 0 |
| stand-in suites | 24 of 24 |
| 140 files against e783139b3, unset and `DEFAULTS=0`: sm_90 programs on a simulated H100, then sm_120 programs on a simulated RTX PRO 6000 | 0 and 0 differ on the simulated H100. On the simulated RTX PRO 6000 only `heat2d` differs (2 files, 1 file): the program's own fault, below |
| crash hunt, own profile and simulated A10G (`crash-sm120.tsv`) | 0 of 80 and 0 of 40 runs failed; the early calls right for all 8 libraries |
| operand guard, 27 cases (`guard-sm120.tsv`) | 60 of 60 runs right |
| 296 sparse checks with native's bytes; native repeats 176 | off 54, on 174, on 174 |
| 140 library cases with native's bytes; native repeats 134 | off 106, on 106, on 106 |

The first run of the 140 files on this rig was void: the variable that chose the simulated A10G for the rows was still set, 48 programs had no kernel image for it and ended with an error in both trees, and "0 differ" said nothing. The result
above is from a second run without it, with no program ending in an error (`prove120.sh`).

`heat2d` fills only some rows and columns of a `malloc` buffer and computes with all of it. Built for sm_120 it gave 9 different results in 12 runs of the reference tree alone, in simple mode with `DEFAULTS=0`. When each large
`malloc` is a fresh zeroed mapping, all 48 runs (both trees, simple and turbo) give one result (`heat120.sh`, `heat2d-sm120.tsv`). Its files in the simulated H100 proof do not differ.

No regression on this card (`resnet18-sm120.md`, `mini-sm120.tsv`):

| program | native | off | A/A | on | A/A |
|---|---|---|---|---|---|
| resnet18, 50 calls, ms a call | 0.568 | 0.810 | 0.807 | 0.809 | 0.807 |
| resnet18, 2,000 calls | 0.534 | 0.759 | 0.751 | 0.742 | 0.756 |
| mini-B prefill, s | 1.743 | 0.547 | 0.545 | 0.542 | 0.541 |
| mini-B decode of 32 tokens, s | 0.661 | 0.815 | 0.818 | 0.800 | 0.811 |
| mini-h2048 prefill, s | 1.729 | 0.618 | 0.624 | 0.626 | 0.620 |
| mini-h2048 decode of 16 tokens, s | 0.209 | 0.575 | 0.584 | 0.577 | 0.584 |

resnet18 has native's bytes in every variant. The kept mini runs have native's tokens, with the switches off and on. The logits' bytes change over the first runs in both, while the router tries plans.

## The merged head

Tree 4a0eb02f6: r37-pr 07ca6ea87 (LAUNCHPATH, CARDMEM and ROUTE_FIRSTUSE defaults; patches 0203, 0205, 0206, 0211) with both names in both lists. The same sm_120 card, built from empty, against a build of 07ca6ea87 itself
(`merged37.sh`, `merged-sm120.md`, `rows-sm120-merged.tsv`). ms a step:

| case | native | 07ca6ea87 | A/A | flipped | A/A | flipped / native | defaults 0 |
|---|---|---|---|---|---|---|---|
| spmv | 0.0307 [0.0294, 0.0307] | 0.1254 [0.1231, 0.1278] | 0.1253 | 0.0336 [0.0317, 0.0338] | 0.0336 | 1.09 | 3.03 |
| spmv_chain | 0.243 [0.2419, 0.2441] | 2.782 [2.709, 2.895] | 2.745 | 0.305 [0.3024, 0.3067] | 0.3058 | 1.26 | 39.9 |
| fft | 0.0161 [0.016, 0.0163] | 0.4162 [0.4058, 0.4285] | 0.4207 | 0.0255 [0.0252, 0.0257] | 0.0255 | 1.58 | 2.93 |
| gemv | 0.0212 [0.0211, 0.0214] | 0.0603 [0.0599, 0.0667] | 0.0601 | 0.0235 [0.0232, 0.0239] | 0.0236 | 1.11 | 3.18 |
| cg | 0.7336 [0.7243, 0.7399] | 0.9857 [0.9749, 0.9904] | 0.9816 | 0.9787 [0.9777, 0.9833] | 0.9818 | 1.33 | 26.8 |
| dot | 0.017 [0.0169, 0.0171] | 0.0322 [0.0292, 0.0327] | 0.0325 | 0.0188 [0.0187, 0.019] | 0.0188 | 1.11 | 1.6 |
| conv | 0.0357 [0.0353, 0.0362] | 0.7433 [0.7185, 0.7556] | 0.7316 | 0.0376 [0.0362, 0.0389] | 0.0374 | 1.05 | 25.9 |
| spmv_read | 0.0646 [0.0636, 0.065] | 0.1432 [0.1416, 0.1458] | 0.1439 | 0.1246 [0.1222, 0.1261] | 0.1234 | 1.93 | 3.08 |
| spsv_solves | 3.082 [3.081, 3.083] | 48.86 [48.6, 49.24] | 49.22 | 3.106 [3.105, 3.108] | 3.107 | 1.01 | 48.6 |

Every flipped row has native's bytes. Conjugate gradients gain nothing any more: 07ca6ea87 already keeps that program's results on the card.

| check | result |
|---|---|
| unit tests; ctest profile; stand-in suites | 215 of 215; ok; 25 of 25 |
| 140 files against 07ca6ea87, unset and `DEFAULTS=0` | 0 and 0 differ, no program with an error |
| crash hunt; early calls | 0 of 80; right for all 8 libraries |
| operand guard: driver ahead, not ahead, recorded routes | 30 of 30 |
| sparse checks with native's bytes (both at 0, flipped, A/A); native repeats 176 | 54, 174, 174 |
| library cases with native's bytes; native repeats 134 | 106, 106, 106 |
| resnet18, 2,000 calls, ms: native, 07ca6ea87, flipped | 0.546, 0.750, 0.754 |
| mini-B decode, s | 0.662, 0.811, 0.805 |
| mini-h2048 decode, s | 0.211, 0.280, 0.282 |

The tokens are native's in every kept mini run. The first, cold run of mini-B can give another sequence: once here with the flipped tree, and once on f1f1e9076 with both switches off, the same sequence both times. So it is not these switches.

## Not covered

- Several devices; any card but the A10G and the RTX PRO 6000; CuPy and SciPy-style programs (conjugate gradients here is written in PyTorch).
- The cuFFT shim still waits before each call, so transforms are not queued behind a launch as cuSPARSE calls are.

Recommendation: both as defaults: the checks passed on the A10G and on the RTX PRO 6000. LIBSTAY carries more risk than SPARSE, because it changes every library's calls; if only one is taken, SPARSE alone keeps round 36's gains
and leaves SpMV at 3.4 times native.

## Files

`docs/spmv-r37-data/`: `rows.tsv` (first build), `rows-2cf8caec3.tsv`, `rows-final.tsv` (976392d6), `rows-clean-cc5e6eb2d.tsv`, `rows-355bfd44c.tsv` (case, variant, runs, median, min, max, against native, counters); `dense.tsv`
(cc5e6eb2d), `dense-355bfd44c.tsv`, `crash.tsv`, `guard.tsv`, `spcheck.tsv`, `libcheck140.tsv`, `libcheck140-control.tsv`, `minib.tsv`, `resnet18.md`; the files with `sm120` in their names are from the RTX PRO 6000. In files made on trees with the defaults, the variant `sp` has LIBSTAY on
as well, so it equals `st`. Scripts: `scripts/r37-spmv/`.
