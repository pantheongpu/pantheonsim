# Round 34 part T: the simulator's own cost per launch (patch 0140, `VGPU_HOST_GPU_LAUNCHCOST`)

Branch `r34-launchcost` off origin/r34-pr d4c8350a6. Patch `turbo/patches/0140-launchcost.patch` (after 0127) and a new header
`turbo/files/include/vgpu/host_gpu_r34_launchcost.hpp`. Unit test `tests/unit/test_turbo_launchcost_r34.cpp` (in turbo.yml). The rig was an AWS A10G
(g5.2xlarge, 8 vCPUs, driver 620.70.10, CUDA 13.0). Scripts: `scripts/r34-launchcost/`. Data: `docs/launchcost-r34-data/`.

## Answer

* A launch the card runs through pass-through costs about **4.5 us** in the simulator against **2.7 us** natively, on a microbenchmark of 64
  one-block kernels per step (`lc34.cu`). On mini-B decode it costs 5.5-6 us: 1875 launches per token, about **4 us/launch of host stack** besides
  the driver's own `cuLaunchKernel`. That is about 7.5 ms of a 57 ms token.
* The new diagnostic `VGPU_HOST_GPU_LAUNCHCOST_PROF=1` puts 14 timestamps on the launch path and prints `host_gpu_launchcost:` at exit (table below).
  The cost is spread out, with no one large item. The stamps cost about 0.3 us/launch; the switch is off unless it is exactly `1`.
* **`VGPU_HOST_GPU_LAUNCHCOST=1`** (off; read through `r28_env`) keeps five per-launch answers that do not change between launches:
  1. `module_on_current` (the kernel's module on the current device: a hash of the kernel's name in r30 FIRSTFWD's map every launch). The answer is
     kept per kernel and device, with the module, the device's unload epoch and a generation that every change to those maps bumps (a module made
     whole, a device reset).
  2. `Device::check_launch`'s verdict: a 256-entry per-thread table keyed by device, function, unload epoch, grid, block, cluster, shared bytes, warp
     size and the non-portable flag. These are every field `validate_launch` reads. Only passes are kept; a refusal is checked again every time.
  3. `Runtime::for_device`: a slot's runtime, once made, is never replaced or removed, so it is read without `made_mu`.
  4. `read_launch_env` (one pass over the whole environment): kept per thread while the environment array, its length and every entry's address are
     unchanged. setenv, putenv and unsetenv change one of them.
  5. `async_launch_eligible` asks first what makes its answer no whatever else holds: the default stream, or a CUDA library shim already found
     loaded. The loader pass and the stream-table lookup come after.
  None of these changes which kernel runs, its configuration, its arguments or the route. They only skip work whose answer is already known.
* Measured: **-0.37 to -0.43 us/launch** on lc34 (-6 to -7.5%, A/A 0.1 us). mini-B decode is **+3.8%** and mini-h2048 decode **+2.9%** tok/s
  (A/A 0.6%). granite whole run is -0.6% (A/A 0.3%). llama3.1:8b decode is unchanged; Ollama decode is 3-4 graph replays per token, so the
  per-launch path is not its cost. Texts, ids and hashes are unchanged.
* **Recommended default: on.** It is faster on every row that launches, and no row gets slower beyond the A/A. It is not on in this branch: main owns
  0090's list. It would be one line in `kR28DefaultOn` (`turbo/files/include/vgpu/host_gpu_r28_defaults.hpp`), plus the matching unit check
  (`cut_switch_reads_through_r28_env_and_is_off_by_default`) flipped.
* Not done:
  * Graph batching of eager launches was not redone (autograph-r30 bounds it at 9% or less).
  * The duplicate GateLock (keeps_at_once and then try_launch, 60-110 ns) is part H's code; not touched.
  * The router's per-launch key hash in dflt (route about 70 ns/launch under ALL, 790 ns in the PROF run with dflt) is the router's; not touched.

## Where a launch's time goes (`VGPU_HOST_GPU_LAUNCHCOST_PROF=1`, ns per launch)

lc34, 64 kernels x 3000 steps, 3 arguments, `VGPU_HOST_GPU_ALL=1 VGPU_HOST_GPU_ROUTE_DIR=off` (pure pass-through), one run each. These were
taken on the first build of the cut, with items 1-4 only (`cut1/`).
mini-B decode: the difference between `--new 48` and `--new 16` (32 tokens), 1875 launches per token, same switches, 2 pairs each, current
build (`cut2/`).

| phase | what | lc34 off | lc34 on | mini-B off | mini-B on |
|---|---|---:|---:|---:|---:|
| shim_entry | capture gate, launch env, async order | 288 | 123 | 509 | 220 |
| shim_lock | API lock + profiling ApiCall | 103 | 104 | 150 | 146 |
| shim_lookup | find_kernel, module_on_current, resolved function, attrs | 194 | 174 | 376 | 321 |
| args | ArgsLease + copy | 65 | 65 | 307 | 306 |
| shim_cfg | kernel_calls, async eligibility, config | 180 | 176 | 409 | 196 |
| device | Device::launch to try_launch (kernel table, for_device, keeps, check_launch) | 387 | 246 | 895 | 694 |
| gate_lock | try_launch's GateLock | 64 | 63 | 110 | 2 |
| route | router | 40 | 41 | 67 | 74 |
| pt_checks | pass-through: arg scan, blockers, layout, watchdog | 212 | 211 | 720 | 706 |
| driver | cuLaunchKernel | 2549 | 2495 | 3863 | 3792 |
| pt_post | after the driver | 81 | 77 | 152 | 168 |
| after_try | back in the shim | 156 | 149 | 262 | 292 |
| shim_tail | to the shim's return | 71 | 71 | 112 | 105 |
| **stack without the driver** | | about 1.84 us | about 1.50 us | about 4.07 us | about 3.23 us |
| us/launch (lc34) or dec_steady ms/token (mini-B) | | 4.57 | 4.18 | 56.5, 56.3 | 53.6, 54.4 |

From `perf` (mini-B ALL decode, main thread, children; 1% of the window is about 315 ns/launch), before the cut: launch path 28%, `cuLaunchKernel`
15.3%, module_on_current 1.67%, check_launch 1.18%, read_launch_env 1.05%, getenv 0.76%, ApiCall 1.07%, async_launch_eligible 0.73%,
pthread_mutex_lock 2.9%.

## Timing (A10G, medians [ranges] of kept runs after 2 warm, rows interleaved and rotated per round)

Variants: `native` (no simulator); `base` / `r29` (origin/r34-pr d4c8350a6, its defaults); `dflt` and `dflt2` (this branch, switch unset; the
A/A pair); `cut` and `cut2` (`VGPU_HOST_GPU_LAUNCHCOST=1`, a second A/A pair); `d0` / `old` (`VGPU_HOST_GPU_DEFAULTS=0`, the control); `all` /
`allcut` (`VGPU_HOST_GPU_ALL=1` without and with the switch). Under the defaults, lc34's one-block kernels are below the 16384-thread policy and
run in the simulator. `all` sends them to the card.

### lc34 microbenchmark, us per launch (9 kept rounds; `lc3/`)

| variant | 64 x 3 args | 64 x 10 args | 64 x 3 args, sync every step |
|---|---|---|---|
| native | 2.737 [2.489, 2.752] | 2.782 [2.557, 2.813] | 2.744 [2.470, 2.778] |
| base | 5.969 [5.914, 6.246] | 8.651 [8.561, 8.938] | 5.984 [5.943, 6.234] |
| dflt | 5.975 [5.935, 6.310] | 8.698 [8.638, 9.140] | 5.972 [5.932, 6.285] |
| cut | 5.606 [5.544, 5.893] | 8.255 [8.228, 8.545] | 5.607 [5.563, 5.916] |
| cut2 | 5.702 [5.551, 5.941] | 8.303 [8.217, 8.630] | 5.599 [5.543, 5.900] |
| d0 | 6.096 [6.030, 6.154] | 6.473 [6.291, 9.560] | 6.107 [6.010, 6.520] |
| all | 5.710 [5.684, 5.968] | 8.369 [8.326, 8.472] | 5.711 [5.663, 5.868] |
| allcut | 5.282 [5.241, 5.297] | 7.953 [7.918, 8.047] | 5.300 [5.246, 5.402] |

The hash of every run is native's (73510060eaf8ed25). An earlier build of item 5 called `async_libraries_loaded()` (a loader pass) on every launch
and was slower (`lc` in `ab1/`, 7.1 us); the current build reads the flag that function sets.

### Models (5 kept rounds; `ab2/`)

| row | variant | whole run s | vs dflt | decode tok/s | vs dflt | texts / ids |
|---|---|---|---|---|---|---|
| granite3.1-moe:1b (Ollama 0.40) | native | 4.87 [4.84, 4.88] | -22.9% | 414.8 [414.4, 415.4] | +18.7% | 5/5 = dflt |
| | r29 | 6.31 [6.29, 6.34] | -0.0% | 350.9 [350.7, 351.7] | +0.4% | 5/5 |
| | dflt | 6.32 [6.28, 6.33] | | 349.6 [349.0, 351.0] | | 5/5 |
| | dflt2 | 6.30 [6.28, 6.33] | -0.3% | 349.9 [348.4, 353.2] | +0.1% | 5/5 |
| | old | 14.88 [14.79, 35.78] | +135.5% | 157.7 [152.1, 159.2] | -54.9% | 0/5 (as in earlier rounds) |
| | cut | 6.28 [6.26, 6.30] | -0.6% | 350.6 [349.3, 351.0] | +0.3% | 5/5 |
| | cut2 | 6.28 [6.24, 6.30] | -0.5% | 350.9 [349.7, 351.2] | +0.4% | 5/5 |
| llama3.1:8b (Ollama 0.40) | native | 11.05 [11.02, 11.07] | -4.9% | 92.3 [92.2, 92.5] | +7.0% | 5/5 |
| | r29 | 11.53 [11.52, 11.59] | -0.7% | 86.3 [86.2, 86.4] | +0.1% | 5/5 |
| | dflt | 11.61 [11.52, 11.62] | | 86.3 [86.2, 86.4] | | 5/5 |
| | dflt2 | 11.53 [11.50, 11.60] | -0.7% | 86.2 [85.9, 86.3] | -0.0% | 5/5 |
| | old | 18.43 [18.43, 181.03] | +58.8% | 78.5 [78.3, 78.6] | -9.0% | 5/5 |
| | cut | 11.51 [11.50, 11.58] | -0.9% | 86.2 [86.2, 86.4] | -0.0% | 5/5 |
| | cut2 | 11.52 [11.50, 11.59] | -0.8% | 86.2 [86.2, 86.4] | -0.0% | 5/5 |
| mini-B (torch) | native | 5.96 [5.59, 5.97] | -16.5% | 27.6 [27.1, 28.3] | +80.8% | ids = native |
| | r29 | 7.15 [7.09, 7.79] | +0.2% | 15.4 [15.1, 15.6] | +0.9% | = |
| | dflt | 7.13 [6.77, 7.77] | | 15.2 [15.2, 15.4] | | = |
| | dflt2 | 7.13 [6.83, 7.77] | -0.1% | 15.3 [15.2, 15.5] | +0.6% | = |
| | old | 9.95 [9.42, 11.78] | +39.5% | 8.2 [6.8, 8.5] | -46.3% | = |
| | cut | 7.07 [7.06, 7.68] | -1.0% | 15.8 [15.7, 15.9] | **+3.8%** | = |
| | cut2 | 7.10 [6.66, 7.68] | -0.5% | 15.9 [15.6, 16.1] | **+4.3%** | = |
| mini-h2048 (torch) | native | 5.47 [5.04, 5.50] | -8.3% | 50.8 [50.1, 52.3] | +102.0% | ids = native |
| | r29 | 6.11 [5.92, 6.49] | +2.5% | 25.1 [12.0, 26.0] | -0.2% | = |
| | dflt | 5.97 [5.92, 6.49] | | 25.1 [12.6, 25.6] | | = |
| | dflt2 | 5.97 [5.91, 6.45] | +0.1% | 25.3 [12.6, 25.7] | +0.6% | = |
| | old | 6.95 [6.67, 6.98] | +16.5% | 19.6 [18.0, 19.8] | -21.9% | = |
| | cut | 5.99 [5.89, 6.49] | +0.4% | 25.9 [12.8, 26.2] | **+2.9%** | = |
| | cut2 | 5.92 [5.86, 6.43] | -0.8% | 25.9 [12.9, 26.6] | **+3.1%** | = |

A/A (dflt2 against dflt): granite 0.3% whole / 0.1% decode, mini 0.1% / 0.6%, llama 0.7% / 0.0%. Run totals (2 warm + 5 kept, from an empty
route directory) are in `ab2/table.md`. mini-B's cut is +4.5% and cut2 -2.0% there; that spread is the router's trial runs (dflt2 -1.7%).

### Verify error (one run per variant, final logits against native; `ab2/verify/`)

| row | dflt | dflt2 | r29 | old | cut | cut2 |
|---|---|---|---|---|---|---|
| mini-B worst abs / largest logit | 1.05e-3 | 1.17e-3 | 1.40e-3 | 1.40e-3 | 1.40e-3 | 1.40e-3 |
| mini-h2048 | 1.01e-2 | 1.01e-2 | 1.01e-2 | 1.01e-2 | 1.01e-2 | 1.01e-2 |

`wrong=0` everywhere, and every variant's token ids equal native's. mini-B's sha differs between two runs of the same variant (cuBLAS, atomics, the
router's trials), so it is not a same-bits test. The same-bits evidence is lc34's hash and the 140-file proof below. The switch changes no
launch's kernel, configuration, arguments or route.

## Proofs (rig, this branch's tree; `proofs.log`)

These are on the final tree. The timed rows above came from the build before the last commit, which only changed how the PROF exit line is built
(`summary_line`: no -Wformat-truncation under VGPU_WERROR) and added the unit test's `VTEST_MAIN`.

* `turbo/tools/check.sh`: turbo layer reproduces public resolved (615 files checked); apply.sh rc=0.
* Unit lists of the turbo workflow: turbo list 137/137, including `test_turbo_launchcost_r34` (10 cases); host_gpu list 11/11.
* Stand-in suites (`scripts/ci/standin-suites.sh`, 3 at a time): 16 ok, 0 failed with the switch unset, and 16 ok, 0 failed with
  `VGPU_HOST_GPU_LAUNCHCOST=1`.
* 140-file proof (`scripts/r28-libs2/prove.sh`, no card), origin/r34-pr against this branch: 0 different with switches unset, 0 with
  `VGPU_HOST_GPU_DEFAULTS=0`, 0 with `VGPU_HOST_GPU_LAUNCHCOST=1`.

## Not tested

* Multi-GPU (for_device's other slots, the per-device module notes beyond device 0), cudaDeviceReset in the middle of a timed run, a module
  unloaded and loaded again during a timed run. The unit cases and the 140-file proof cover the logic, not a card.
* A program that sets the environment from another thread while launching (EnvNote is per thread and reads `environ` without a lock, like
  getenv).
* AMD (the cut is in the NVIDIA runtime shim and the common Device/Runtime code; the AMD shim does not call `module_on_current` or
  `async_launch_eligible`).
