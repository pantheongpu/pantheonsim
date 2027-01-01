# The fixed cost of a launch on the card (round 28 part O, patch 0071)

> **Raw logs removed (2026-12-18, round 34 cleanup).** The `*.log`, `*.out` and `*.err` files this page cites were deleted from the repository; the tables' data (`.tsv`, `.jsonl`, `.csv`, `.json`, `.md`, proof `.diff`/`.counters` files) stays. The logs remain in git history at commit `d4c8350a6` (`git show d4c8350a6:<path>`, or `git checkout d4c8350a6 -- <dir>`).

Branch `r28-launchq`, patch `turbo/patches/0071-launchq.patch`, a diff over 0067. Switch `VGPU_HOST_GPU_LAUNCHQ` (off unless `=1`).
Rig: g6.4xlarge, NVIDIA L4 (driver 620.70.10), AMD EPYC 7R13, 16 vCPUs, us-east-1. Every number below was measured there; nothing was run on
another card. Data: `docs/launchq-r28-data/`. Scripts: `scripts/r28-launchq/`.

## 1. Summary

* With `VGPU_HOST_GPU_ALL=1` a launch on the card cost 43 to 57 us of wall time in the launch path, of which the driver's own launch call was
  3.6 us. The rest was the mode's own bookkeeping: three passes over every tracked allocation (about 2,000 for mini-Ergo) on each launch that
  followed a change, and a wait after every held cuBLAS product.
* `VGPU_HOST_GPU_LAUNCHQ=1` makes the marks on the changed allocations only, skips byte sums nothing reads, and queues held products instead of
  waiting for them. Measured steady cost per launch on mini-h1024 (the slope between a 16-token and a 64-token decode): 18.4 us before,
  7.0 us after (driver launch call 3.4 us of each).
* A/B, 5 alternating rounds, A/A control within 1.4% on every row: mini-Ergo decode under `VGPU_HOST_GPU_ALL=1` is 1.46x (h1024), 1.46x (B)
  and 1.65x (h4096) faster; whole-run wall time is 4.5% to 6.6% lower. The same decode gain shows under the router in the rounds where the
  router picked the card. Programs that never use the driver (bench_fp4-gemv, fp4x-4) lose the driver's prestart on their second and later
  runs: wall time 12% and 15% lower. swa-4096 and Ollama smollm2:135m are unchanged (inside the A/A spread).
* The card's results with the switch on are bit for bit the card's results with it off on every `VGPU_HOST_GPU_ALL=1` row (logits compared).
* Simple mode and card-less turbo keep their bits: 140 files, 0 different.
* A queued launch that fails was untested (0064's sticky error path). It is now tested with the stand-in driver and works with the switch
  off and on: no code change was needed there.
* Found on the way, fixed always (not behind the switch): with no prestart (`VGPU_HOST_GPU_PRESTART=0`, or a history hold) swa_decode
  crashed in the driver's PTX compiler. The base has the crash (3 of 3 runs).
* Recommended default: keep `VGPU_HOST_GPU_LAUNCHQ` off in this patch as the round's rule asks, and turn it on at the fold. It was faster or
  equal on every row measured and changed no result. Reasons to wait are in section 7 (one card, one driver, no multi-card card run).

## 2. Decide: where a card launch spends its time

`scripts/r28-launchq/decide.sh` with `VGPU_HOST_GPU_LAUNCHQ_PROF=1` (the profile wraps the driver calls the mode makes and times each
`try_launch`). One run per row after a warm-up run, pinned to vCPUs 0-15, `VGPU_HOST_GPU_ROUTE_DIR=off`, `VGPU_MEMO=0`. Logs:
`docs/launchq-r28-data/decide/`. Times are per launch sent to the card, in us.

| row (`VGPU_HOST_GPU_ALL=1`) | launches on the card | launch path | driver launch call | wait | pushes | own bookkeeping |
|---|---|---|---|---|---|---|
| mini-h1024, 32 prefill + 16 decode | 19,401 | 43.4 | 3.6 | 0 | 0.9 | 38.7 |
| same, `VGPU_HOST_GPU_BATCH=0` | 19,401 | 48.9 | 3.7 | 5.2 | 0.9 | 38.8 |
| mini-B, 128 prefill + 8 decode | 17,438 | 46.6 | 3.7 | 0 | 2.0 | 40.7 |
| same, `VGPU_HOST_GPU_BATCH=0` | 17,438 | 53.3 | 4.0 | 5.7 | 1.9 | 41.4 |
| Ollama smollm2:135m, 64 decode tokens, `VGPU_HOST_GPU_GRAPH=0` | 38,803 | 10.6 | 2.4 | 0.6 | 0.05 | 5.8 (+1.6 write-map reads) |

Outside the launch path (the program's own synchronize calls, reads, and held products):

| row | waits | wait time | pulls | pull time | held cuBLAS products |
|---|---|---|---|---|---|
| mini-h1024 | 8,204 | 0.070 s | 3,365 (210 MiB) | 0.067 s | 3,000 |
| mini-B | 12,026 | 0.171 s | 1,769 (116 MiB) | 0.038 s | 6,927 |
| Ollama smollm2:135m with card graphs (default) | 65 | 0.131 s of a 0.211 s decode | 380 (24 MiB) | 0.007 s | 0 |

What the rows say:

* The driver's launch call is 3.6 us. The wait, when each launch is waited for, is 5 to 6 us. Pushes are small. The bookkeeping was 89% of
  the launch path on mini-Ergo.
* `perf` (dwarf call graphs) put that bookkeeping in three passes over all tracked allocations on every launch that was not "steady" (0060's
  test): the byte sums before the launch, the marks after it, and `steady_mark`. About one launch in six was not steady, because a pull, a
  product or a push had changed one allocation.
* Each held cuBLAS product (`gemm_card_held`) waited for the card before and after it and walked every allocation twice.
* Ollama's launch path is already short (10.6 us without graphs), and with card graphs the decode is 62 graph launches: its time is in the
  65 waits, which are the card computing. There is little fixed cost left for this part to cut there. The graph replay path belongs to part U.
* bench_fp4-gemv and fp4x-4 send no launch to the card and never use the driver. They still paid for its prestart: 0.54 s against 0.48 s
  (bench_fp4-gemv) and 0.45 s against 0.38 s (fp4x-4) with the card hidden or `VGPU_HOST_GPU_PRESTART=0`.
* swa-4096 uses the card through card operations (32 waits, 0.020 s) and gains from it (kernel total 0.030 s against 0.088 s on the host).
  Nothing in its 0.28 s is launch bookkeeping.

Decision: build (1) the marks on changed allocations, (2) queued held products, (3) the history rule for programs that never use the
driver, (4) the test of a queued launch's failure. Graph replay, `read_wmap` at waits and the pass-through state are part U's.

## 3. What 0071 changes

Off unless `VGPU_HOST_GPU_LAUNCHQ=1`, except the two items marked "always".

1. **Marks on the changed allocations.** After a launch whose stores are not recorded, every chunk of every allocation is the card's. The
   base marks all of them. `Residency` now carries a stamp: every change of state stamps the object and, the first time since the last mark,
   counts it (`Residency::changed_objects()`); `Residency::rebase()` starts a new count. `update_slot` notes each allocation that changed
   (`r28launchq_note`, at most 512). After a launch, if the noted list plus the allocations this launch pushed names exactly as many changed
   objects as `Residency` counted, only those are marked (`r28launchq_marks`). In every other case the full pass runs as before: no mark made
   yet, an entry created or freed since (0064's `home_epoch`), a list that overflowed, more than one runtime in the process (the count is the
   process's), a verify run, or a count that does not match. A change the list missed can therefore cost time but not correctness. The summary
   line counts both kinds and the mismatches (`listed_marks`, `full_marks`, `miscounts`).
2. **Sums skipped.** The per-launch byte sums (what the card alone holds, what a push would send) are read by the size rules, the verify run
   and the log. With `VGPU_HOST_GPU_ALL=1` (no size rules), no verify and no log, nothing reads them and they are not made.
3. **Held products queued.** `gemm_card_held` (0060, in `host_gpu_r26_all_members.inc`) pushes from 0064's noted list instead of walking
   every allocation, settles first only when a write map is due, and does not wait for the product: it is queued like a launch (0062), the
   watchdog stays armed, and the next read, write or synchronize of the program waits for it.
4. **History of a program that never used the driver.** A run that was not held, whose record has no verdict, that never waited for the
   driver and had no fault, makes its record a candidate (`r28launchq_hist`). The next run then holds the driver back, as for any candidate,
   and 0056's own rule gives the verdict from that run. `VGPU_HOST_GPU_LAUNCHQ_HIST=0` turns this item off alone.
5. **Always: the late start.** `await_start` calls `r26_thread_enter()` once the driver is up. Before, a thread that came through
   `Runtime::for_device` before the driver's namespace existed never had the namespace's C library set up, and its first call into the
   driver's PTX compiler crashed in `isspace`. This path is the one item 4 makes common, so the fix is not behind the switch.
6. **Always: the profile.** `VGPU_HOST_GPU_LAUNCHQ_PROF=1` wraps the driver entry points and prints `host_gpu_launchq_prof:` at exit.
   Without it nothing is wrapped.

Files: `turbo/patches/0071-launchq.patch` (hunks in `include/vgpu/host_gpu.hpp`, `src/runtime/host_gpu.cpp`, the stand-in driver, the
`host_gpu_multi.cu` test program and `run_host_gpu_multi_stub.sh`), new `turbo/files/include/vgpu/host_gpu_r28_launchq.hpp`,
`turbo/files/src/runtime/host_gpu_r28_launchq_members.inc`, `turbo/files/tests/unit/test_turbo_launchq_r28.cpp`; edited in place
`turbo/files/src/runtime/host_gpu_r26_all_members.inc` (`gemm_card_held`); `.github/workflows/turbo.yml` (the unit test in the target list
and the `-R` list).

## 4. Result

### 4.1 A/B

`scripts/r28-launchq/ab.sh fin <out> 5`: one warm-up round (dropped), then 5 rounds, the order of the three variants rotated each round.
`off` and `off2` are the same variant (the A/A control), `on` adds `VGPU_HOST_GPU_LAUNCHQ=1`. Same build for all three. Pinned to vCPUs 0-15,
`VGPU_MEMO=0`. Route tables: the `.all` rows run with `VGPU_HOST_GPU_ALL=1` and `VGPU_HOST_GPU_ROUTE_DIR=off`; every other row gives each
variant its own `VGPU_HOST_GPU_ROUTE_DIR=<out>/rt/<row>.<variant>`. Each variant has its own `VGPU_HOST_GPU_HISTORY` directory. Wall time is
the wrapper's start to its exit. Medians with (min-max). Data: `docs/launchq-r28-data/ab/` (`runs.txt`, `table.md`, every log).

| row | figure | off | on | off2 (A/A) | on/off | off2/off |
|---|---|---|---|---|---|---|
| bench_fp4-gemv | wall s | 0.542 (0.540-0.545) | 0.476 (0.475-0.478) | 0.540 (0.539-0.546) | 0.878 | 0.997 |
| fp4x-4 | wall s | 0.439 (0.437-0.449) | 0.374 (0.372-0.377) | 0.440 (0.436-0.442) | 0.853 | 1.003 |
| swa-4096 | wall s | 0.275 (0.270-0.281) | 0.276 (0.270-0.282) | 0.279 (0.275-0.282) | 1.003 | 1.014 |
| swa-4096 | kernel total s | 0.030 (0.030-0.030) | 0.030 (0.030-0.031) | 0.030 (0.030-0.030) | 1.003 | 1.000 |
| mini-h1024.all | wall s | 4.257 (4.209-4.270) | 3.983 (3.939-4.004) | 4.262 (4.243-4.330) | 0.936 | 1.001 |
| mini-h1024.all | prefill tok/s | 25.37 (25.32-25.64) | 25.86 (25.76-25.99) | 25.46 (25.14-25.52) | 1.019 | 1.004 |
| mini-h1024.all | decode tok/s | 19.48 (19.46-19.75) | 28.34 (27.85-28.84) | 19.45 (18.72-19.70) | 1.455 | 0.999 |
| mini-B.all | wall s | 5.270 (5.253-5.302) | 4.987 (4.945-4.998) | 5.274 (5.261-5.285) | 0.946 | 1.001 |
| mini-B.all | prefill tok/s | 94.91 (94.55-95.18) | 99.45 (99.38-99.80) | 94.41 (94.12-94.97) | 1.048 | 0.995 |
| mini-B.all | decode tok/s | 10.85 (10.70-10.99) | 15.81 (15.57-16.00) | 10.84 (10.68-10.90) | 1.457 | 0.999 |
| mini-h4096.all | wall s | 10.993 (10.886-11.010) | 10.497 (10.465-10.682) | 10.917 (10.884-11.010) | 0.955 | 0.993 |
| mini-h4096.all | prefill tok/s | 23.73 (23.54-23.86) | 24.63 (24.59-24.66) | 23.69 (23.45-23.77) | 1.038 | 0.998 |
| mini-h4096.all | decode tok/s | 16.17 (16.00-16.36) | 26.65 (26.34-26.94) | 16.34 (15.93-16.71) | 1.648 | 1.011 |
| mini-h1024.router | wall s | 3.471 (3.446-4.255) | 3.450 (3.375-4.021) | 3.465 (3.434-4.286) | 0.994 | 0.998 |
| mini-h1024.router | prefill tok/s | 36.89 (25.48-37.25) | 36.88 (25.81-37.12) | 37.00 (25.35-37.37) | 1.000 | 1.003 |
| mini-h1024.router | decode tok/s | 31.17 (19.31-32.13) | 31.41 (27.82-31.81) | 31.81 (19.36-31.99) | 1.008 | 1.021 |
| mini-B.router | wall s | 5.290 (5.233-6.157) | 4.998 (4.966-6.150) | 5.292 (5.266-6.140) | 0.945 | 1.000 |
| mini-B.router | prefill tok/s | 93.92 (55.93-95.27) | 99.20 (55.88-100.31) | 94.67 (55.96-94.94) | 1.056 | 1.008 |
| mini-B.router | decode tok/s | 10.67 (9.66-10.87) | 15.52 (9.72-16.07) | 10.70 (9.55-10.79) | 1.455 | 1.003 |
| mini-h4096.router | wall s | 10.929 (10.916-11.003) | 10.514 (10.477-11.310) | 10.976 (10.934-10.993) | 0.962 | 1.004 |
| mini-h4096.router | prefill tok/s | 23.56 (22.83-23.73) | 24.44 (22.46-24.81) | 23.52 (22.95-23.68) | 1.037 | 0.998 |
| mini-h4096.router | decode tok/s | 16.20 (12.41-16.26) | 26.38 (12.17-26.72) | 16.07 (12.62-16.24) | 1.628 | 0.992 |

Notes on the table:

* mini-h1024 is 32 prefill + 16 decode tokens, mini-B 128 + 8, mini-h4096 32 + 16. The card ran 19,401, 17,438 and 19,912 launches in the
  `.all` rows, in every run of every variant.
* The router rows have wide ranges because the router sends a whole run to the host in some rounds and to the card in others (0 or all
  launches on the card; in two `on` runs a mix, 16,612 and 8,969). That happens in `off` and `off2` too. Compare medians only, and read these
  rows as "the gain appears when the router picks the card". In mini-h1024.router the router mostly picked the host, where the switch does
  nothing.
* The host alone is still faster than the card for mini-h1024 decode: 32.9 tok/s with the card hidden (decide run) against 28.3 with the
  switch on. The switch narrows the gap; it does not close it.
* bench_fp4-gemv and fp4x-4: the gain is item 4 (no prestart on runs after the first). Round 0, the first run of each variant, is the
  dropped warm-up: the first run of a program still pays for the prestart.

Ollama smollm2:135m (Ollama 0.21.0, `library=CUDA`, simulated A10G, 31/31 layers offloaded, `OLLAMA_VULKAN=0 GGML_VK_VISIBLE_DEVICES=-1`,
`VGPU_HOST_GPU_ALL=1`, `VGPU_HOST_GPU_ROUTE_DIR=off`), `scripts/r28-launchq/oll_split.py --prof 0 --runs 5`: a fresh server per run, the
timed figure is a 64-token raw decode after a cold request and two warm-up decodes; wall is the server's start to the end of that decode.
Data: `docs/launchq-r28-data/oll/ab-graph0.jsonl`, `ab-graph1.jsonl`.

| row | figure | off | on | off2 (A/A) | on/off | off2/off |
|---|---|---|---|---|---|---|
| card graphs (default) | decode tok/s | 389.2 (385.9-390.2) | 388.4 (385.5-390.1) | 388.4 (378.8-391.6) | 0.998 | 0.998 |
| card graphs (default) | wall s | 6.04 (6.03-6.12) | 5.97 (5.89-6.04) | 6.05 (6.03-6.06) | 0.989 | 1.000 |
| `VGPU_HOST_GPU_GRAPH=0` | decode tok/s | 169.3 (167.9-171.9) | 172.8 (168.5-175.5) | 171.5 (170.1-172.1) | 1.021 | 1.013 |
| `VGPU_HOST_GPU_GRAPH=0` | wall s | 6.31 (6.13-6.33) | 6.27 (5.97-6.31) | 6.28 (6.17-6.32) | 0.993 | 0.995 |

No change outside the A/A spread, as the decide measurement predicted.

### 4.2 The launch path after the change

Same profile as section 2, one run each after a warm-up (`docs/launchq-r28-data/split-after/`). us per launch sent.

| row | switch | launch path | driver launch call | pushes | own bookkeeping | waits outside launches |
|---|---|---|---|---|---|---|
| mini-h1024 | off | 44.6 | 3.6 | 0.9 | 39.9 | 8,204 (0.070 s) |
| mini-h1024 | on | 33.2 | 3.5 | 0.9 | 28.5 | 3,358 (0.011 s) |
| mini-B | off | 47.3 | 3.7 | 2.0 | 41.5 | 12,026 (0.171 s) |
| mini-B | on | 39.7 | 3.6 | 2.0 | 33.9 | 1,726 (0.022 s) |
| mini-h4096 | off | 56.7 | 3.7 | 7.9 | 44.9 | 11,906 (0.273 s) |
| mini-h4096 | on | 45.3 | 3.7 | 7.9 | 33.5 | 3,358 (0.076 s) |

The averages still look large because these short runs are dominated by one-time work at the first launch of each kernel (the verdict and
the card image). The slope shows it: mini-h1024 with 64 decode tokens instead of 16 adds 53,808 launches and adds 0.989 s of launch-path time
with the switch off (18.4 us each) and 0.376 s with it on (7.0 us each). So about 0.5 s of the 16-token run is first-use work in both
variants. That one-time cost is not touched by this patch (single runs, not an A/B).

mini-h1024 with the switch on: 3,349 launches marked from the list, 31 with the full pass, 0 mismatches; 3,000 products queued, none
settled first.

### 4.3 Error

`scripts/r28-launchq/verify.sh` (`docs/launchq-r28-data/verify/error.txt`): the last logits of each mini-Ergo row against the same run with
the card hidden. `differ` is the count of logits whose bits differ from the host's.

| row | variant | card launches | ids same as host | NaN | logits | differ | worst abs error / largest logit | worst relative error | on = off, bit for bit |
|---|---|---|---|---|---|---|---|---|---|
| h1024 | all, off | 19,402 | yes | no | 4,096 | 2,768 | 0.0065 | 8.2 | |
| h1024 | all, on | 19,402 | yes | no | 4,096 | 2,768 | 0.0065 | 8.2 | yes |
| B | all, off | 17,439 | yes | no | 2,048 | 1,664 | 0.00098 | 2.0 | |
| B | all, on | 17,439 | yes | no | 2,048 | 1,664 | 0.00098 | 2.0 | yes |
| h4096 | all, off | 19,913 | yes | no | 4,096 | 3,443 | 0.0102 | 21.9 | |
| h4096 | all, on | 19,913 | yes | no | 4,096 | 3,443 | 0.0102 | 21.9 | yes |
| h1024 | router, off | 0 | yes | no | 4,096 | 2,891 | 0.0065 | 29.8 | |
| h1024 | router, on | 0 | yes | no | 4,096 | 2,819 | 0.0065 | 33.1 | no |
| B | router, off | 0 | yes | no | 2,048 | 1,689 | 0.0012 | 2.7 | |
| B | router, on | 0 | yes | no | 2,048 | 1,689 | 0.0012 | 2.7 | yes |
| h4096 | router, off | 0 | yes | no | 4,096 | 3,412 | 0.0109 | 17.0 | |
| h4096 | router, on | 0 | yes | no | 4,096 | 3,388 | 0.0094 | 16.3 | no |

* The large relative errors are on logits near zero; the absolute error is at most 1.1% of the largest logit. They are the card's
  arithmetic (0060 to 0067), the same with the switch off.
* Under `VGPU_HOST_GPU_ALL=1` the switch changes no bit. Under the router with no table, two of three rows differ between on and off: the
  router's choices depend on measured time, and the A/B's sha lists show the same spread between `off` runs.
* A/B rows: the sha of the generated ids was the same in all 18 runs of each `.all` row. swa-4096: `out_hash` the same in all 18 runs,
  `worst_err_over_bound` 0.018. bench_fp4-gemv: `worst_err_over_bound` 8.535e-06 in all runs. bench_fp4-gemv, fp4x-4: no launch on the card.
* Ollama smollm2:135m: **the text cannot serve as a check on this row.** In the A/B all 15 runs of each graph setting gave 15 different texts,
  `off` and `off2` included, and the unchanged base build does the same (checked: base twice, and base with `VGPU_HOST_GPU_BATCH=0`,
  `GRAPH=0`, `LIBS=0`). Round 26's data shows the same for this model, native Ollama included (`docs/card-libs-r26-data`,
  "smollm2:135m's text depends on that f16 arithmetic"). Simple mode and card-less turbo give the same 2-token text every time. In the
  decide runs earlier the same day all variants gave one text. Between the two, the rig's `libc6` was upgraded from 2.39-0ubuntu8.12 to
  8.13 as a side effect of installing gdb; whether that is the cause was not established.

## 5. Proofs

* `scripts/r27/prove65.sh` on base 5fe1a74e against the final build, card hidden: `files=140 different=0`, no empty hash file, no non-zero
  exit (`docs/launchq-r28-data/prove/prove.out`).
* Unit tests on the rig (`scripts/r28-launchq/checks.sh fin`, the lists read from `turbo.yml`): turbo list 81 of 81, host_gpu list 11 of 11.
  New: `test_turbo_launchq_r28` (the switch, when the list is trusted, `Residency`'s count of changed objects including a fresh `Residency`
  assigned over a tracked one, the sums rule, the product rule, the history rule).
* Stand-in driver suites: `run_host_gpu_multi_stub.sh`, `run_host_gpu_stub.sh`, `run_host_gpu_alt_stub.sh`, `run_host_gpu_vmm_stub.sh`,
  `run_host_gpu_graph_stub.sh` all pass (`docs/launchq-r28-data/checks/`). New in `run_host_gpu_multi_stub.sh`:
  * step 14: the `many` program (8 allocations; launches, reads, writes, a free and a new allocation in between) gives the mode-off output
    with the switch on, with and without `VGPU_HOST_GPU_ALL=1`; marks are made from the list, `miscounts=0`; the switch off makes none.
  * step 15: a queued launch that fails. The stand-in fails the wait after two queued launches (`STUB_SYNC_FAIL=719`). The program sees the
    same errors at the same calls as when the simulator's own kernel traps: `cudaErrorLaunchFailure` at `cudaDeviceSynchronize`, at
    `cudaGetLastError`, at the next synchronize, at the copy and at a later `cudaMalloc`. Passes with the switch off and on.
* `turbo/tools/check.sh`: the layer reproduces the public tree (615 files). `turbo/tools/apply.sh` applies.
* The base at step 0 (before any change): the same five stand-in suites passed; host_gpu unit list 11 of 11; turbo list 78 of 80, the two
  being `test_turbo_fp4_gemm` (SIGILL on this CPU, no AVX-512; fixed in r28-base 5c4ea8bf) and a test my script failed to build.

## 6. The `VGPU_HOST_GPU_PRESTART=0` crash

`bin/swa_decode 4096 8 cudnn 512 4` with `VGPU_HOST_GPU_PRESTART=0` segfaulted 3 times of 3 on the base build (5fe1a74e), and ran with
`VGPU_HOST_GPU_LIBS=0`. Backtrace: `isspace` inside libcuda's `cuModuleLoadData`, called from `Impl::ops_run` (a cuDNN attention operation).
The program's thread had passed `Runtime::for_device` before the driver's namespace existed, so `r26_thread_enter` had nothing to call and
never ran again on that thread. With the one-line fix in `await_start` the same command passed 3 of 3 with the expected hash. No CI test
covers it: it needs the real driver loaded in its own namespace, which the stand-in driver is not.

## 7. Not tested, and limits

* One card (L4), one driver (620.70.10), CUDA 13.0. No Hopper or Blackwell card, no AMD.
* Several real cards in one process. With more than one runtime the listed marks are off by design (full pass); only the stand-in driver's
  four-card steps ran, and they passed.
* The exact mode with a card under the switch was not timed; the stub suite's exact step passes.
* Item 4 was measured on two programs that never use the driver. A program that uses the driver only in some runs gets a held start in the
  run after a "never used" one and pays the driver's start late in that run. That case was not measured.
* From the code, not measured: a program whose simulation takes longer than 0056's tiny limit gets the verdict "long" from its held run
  and is prestarted again from then on. bench_fp4-gemv and fp4x-4 kept the lower wall time in all 5 rounds.
* The queued-failure test uses the stand-in driver. A real kernel that traps while queued on a real card was not run.
* The one-time work at each kernel's first launch (about 0.5 s of the 16-token mini-h1024 run) is untouched.
* Ollama was measured with smollm2:135m only, and its text is not a usable check (section 4.3).
* h2048, h8192 and mini-A rows of earlier rounds' tables were not run.
* The slope figures in 4.2 are single runs.
