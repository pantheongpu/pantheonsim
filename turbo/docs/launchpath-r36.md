# Turbo's own cost per launch on the card

Round 36 wave 7, part U7, patch 0184. One RTX PRO 6000 Blackwell (sm_120, driver 620.70.10, 16 vCPUs), profile `nvidia/rtx-pro-6000-server`, CUDA 13.0.

`VGPU_HOST_GPU_LAUNCHPATH=1`, off unless set. Median [min, max] of 5 kept runs. The control is a second set of default runs.

| | native | default | control | LAUNCHREP=1 (0177) | **LAUNCHPATH=1** |
|---|---|---|---|---|---|
| Qwen4-35B-A3B FP8 decode, ms a token | 92.99 [92.25, 94.09] | 127.76 [126.34, 128.41] | 127.53 [118.01, 127.75] | 124.18 [121.99, 124.88] | **101.54 [100.97, 103.11]** |
| mini-B decode, ms a token | 19.45 [19.41, 19.64] | 33.92 [33.84, 34.25] | 33.58 [33.30, 33.87] | 32.92 [32.77, 33.34] | **23.29 [23.16, 23.41]** |
| mini-h2048 decode, ms a token | 10.34 [10.27, 10.50] | 19.40 [19.34, 19.57] | 19.34 [19.21, 19.42] | 19.12 [18.95, 19.53] | **13.00 [12.86, 13.10]** |
| qwen3.5:4b in Ollama, decode, ms a token | 4.67 [4.65, 4.68] | 5.50 [5.48, 5.50] | 5.50 [5.49, 5.53] | 5.50 [5.49, 5.52] | **5.39 [5.38, 5.41]** |
| resnet50, ms a batch | 5.80 [5.75, 5.89] | 6.12 [6.01, 6.18] | 6.07 [6.00, 6.11] | 5.98 [5.96, 6.11] | **5.76 [5.73, 5.89]** |
| `many`: 300,000 small launches, us a launch | 2.51 [2.49, 2.52] | 3.32 [3.30, 3.33] | 3.30 [3.28, 3.34] | 3.02 [3.02, 3.04] | **2.71 [2.69, 2.73]** |

Every launch ran on the card in every kept run: 0 in the simulator, 0 failed. Results are native's: the same token ids for Qwen4 (its last scores are the same
bytes too), mini-B and mini-h2048, the same text in Ollama, and the sum in `many`. The tie-aware verify says ok for both mini programs (largest difference 0 ulp).

- **Qwen4:** the gap to native goes from 34.8 to 8.6 ms a token. The machine slowed by about 8% during these rows, native too (86.0 to 88.2 ms in the warm rounds, 92.3 to 94.1 after), so compare
  only within the table. Round by round, LAUNCHPATH is 7.5 to 10.9 ms over native (5.2 in one warm round), the default 27.6 to 36.2. The same rows on an earlier build of the switch gave 89.9 native, 123.5 default, 98.5 LAUNCHPATH
  (`qwen4-first-build.tsv`).
- **mini-B and mini-h2048 gain most**, 10.6 and 6.4 ms a token. In mini-B 4.8 ms of it is one defect: a read of a few bytes pulled its whole 64 KiB chunk, and the next launch was then an
  ordinary one (section 3).
- **Ollama hardly gains** (0.1 ms). ggml's launches are mostly replayed as driver graphs, and it launches on streams of its own, while a site is only for the default stream.
- **resnet50 is at native's speed**, 0.3 ms less than before.
- **LAUNCHREP is superseded.** When both are set, LAUNCHPATH is used.

| launches a run | card | sent by the new path | products queued by it |
|---|---|---|---|
| Qwen4 | 425,609 to 425,667 | 395,049 to 395,098 | 44,484 |
| mini-B | 122,438 | 121,925 | 25,185 |
| mini-h2048 | 73,601 | 73,279 | 7,579 |
| qwen3.5:4b in Ollama | 244,258 | 0 | 0 |
| resnet50 | 403 | 327 | 0 |
| `many` | 302,000 | 301,933 | 0 |

Products are counted apart from launches. In Qwen4, 1,394 of the program's launches a run took the ordinary way. The other 29,000 the card counted did not come through the
program's launch call by the shim's own counts; where they come from was not traced.

Time above native divided by the launches of a token (everything turbo adds, not the launch path alone):

| us a launch | launches a token | default | LAUNCHPATH=1 |
|---|---|---|---|
| Qwen4 | 5,600 | 6.2 | 1.5 |
| mini-B | 1,875 | 7.7 | 2.0 |
| mini-h2048 | 1,121 | 8.1 | 2.4 |
| `many` | | 0.81 | 0.20 |

## 1. Where a launch's time went

A settled Qwen4 run has about 5,600 launches a token. Stage timers (`VGPU_HOST_GPU_LAUNCHCOST_PROF=1`, one run each) gave, in ns a launch:

| stage | default | LAUNCHREP=1 |
|---|---|---|
| the driver's launch call (the floor; native pays it too) | 2,416 | 2,424 |
| kernel and module lookup | 1,289 | 1,060 |
| pass-through's checks: memory, module table, watchdog | 581 | 583 |
| the router's unit | 551 | 544 |
| entry, tail, telemetry | 389 | 389 |
| the device's step | 373 | 160 |
| arguments | 253 | 234 |
| limits and settings | 163 | 28 |
| locks | 136 | 140 |

**The lookup line is too high.** The timers are means over the whole run, and this one holds the parsing of modules at their first launches, about 0.5 s in all, which is all of its
1.2 us. What the lookup costs in a settled launch was not timed alone. In the new path, finding the site takes about 45 ns (time stamps in settled launches).

**The cost is mostly memory that is not in the caches (inferred, not measured: the rig has no cache counters).** The same code in a loop of four kernels costs 0.9 us above
native, against about 3.7 us in Qwen4. PyTorch's work between two launches takes the caches, and the ordinary way reads about ten structures a launch.

## 2. The new path

A *site* is one host stub with one launch shape (grid, block, dynamic shared memory). It holds, in a few cache lines, what the ordinary way looked up: the driver's function, the router's
key, and the numbers its checks compared. A launch that finds its site goes to the driver with the program's own argument array.

* **A site is used only while nothing it depends on has changed**: module loads and unloads, registrations, the device, pass-through's state, the memory layout, a rewritten module table, the router's plan.
  Anything else takes the ordinary way, which makes the site again.
* **Still done for every launch**: both locks, the lost and hung device tests, the router's unit, the meter, the count of launches, the watchdog.
* **A launch with a pointer into mapped host memory** is waited for, as before. PyTorch's `CatArrayBatchedCopy` passes a table whose unused rows are stack garbage, which can look like such a
  pointer: up to 4,300 needless waits a run in some builds during the work, 0 or 1 in the final ones. It cannot be queued, because `cudaEventQuery` and `cudaStreamQuery` answer "complete" at once.
* **The table is 1,024 sets of 8.** With 2 ways, shapes pushed each other out up to 10,800 times a run; now 631 sites are made and kept.

## 3. Between the launches

The same switch covers these, all only while every launch goes to the card:

| what | before | now |
|---|---|---|
| a cuBLAS product of a shape already seen | a pass over its operands' chunks | queued directly |
| a copy to a chunk the simulator once read back | refused for a while, so done through the host | stays on the card |
| a read of a few bytes | pulls the 64 KiB chunk; the next launch is an ordinary one | reads those bytes; a fifth read of one chunk with no launch between pulls it as before |
| the router's bound on a trial | asked at every unit | every 0.5 ms |
| `cudaGetDevice`, `cuDevicePrimaryCtxGetState`, constant bytes in `cudaFuncGetAttributes` | lock and lookups | answered from what is known |

Steps on Qwen4, settled ms a token, single runs during the work on an earlier base (native 85.8 to 88.8 beside them):

| built up to | ms a token |
|---|---|
| default | 115.7 to 118.2 |
| LAUNCHREP | 112.9 |
| launch sites | 106.7 |
| + dynamic shared memory, one scan for host pointers, the router's bound | 105.1 |
| + products, copies that stay | 100.7 |
| + 8-way table, launches with host pointers | 95.8, 96.8 |
| + `cudaGetDevice`, `cudaFuncGetAttributes` | 93.4, 94.3 |

The small reads came after that. Qwen4 has 638 a run and did not change; mini-B has 11,505 and went from 29.2 to 24.4 ms.

## 4. What is left

One perf profile each of a settled Qwen4 run (sampling adds 5 to 10%), ms a token on the launching thread (`profile.tsv`):

| | native | LAUNCHPATH=1 |
|---|---|---|
| `cudaLaunchKernel`, driver included | 16.4 | 18.8 |
| the driver's part of it | 16.9 | 16.7 |
| `cublasGemmEx` | 0.5 | 2.6 |
| `cudaGetDevice` | 2.1 | 0.2 |
| the interpreter's own code (python3.12) | 21.9 | 26.6 |

Our part of a launch is now about 2.1 ms a token, 0.4 us a launch, and no function of ours is above 1.1% of the run. The program's own code runs slower than under native, as part M5 found.
Cache pressure from our code would look like this, but it was not measured. The native columns come from the earlier base's session.

## 5. Does the patch cost anything when the switch is unset

It did, and most of that is fixed. Against the base, alternated, the unset switch cost Qwen4 1.5 to 1.9 ms a token in the first builds (`offcost.tsv`). Two causes were found: the last kernel's name was
copied with an allocation at every launch, and `cudaGetDevice`, which PyTorch calls about 46,000 times a token, read a thread-local flag. With both fixed: 118.15 [117.15, 119.02] against
117.06 [115.25, 118.51], 4 runs each. The ranges overlap, but on the merged base the unset switch is again a little slower (mini-B 36.74 against 36.37, mini-h2048 20.89 against 20.75), so
up to about 1% probably remains; its cause was not found. `many` shows 0.01 us a launch, inside its noise.

## 6. Proofs

On the rig, branch `402123a2b` against its base r36-pr2 `554fc43ee`:

| proof | switch unset | `VGPU_HOST_GPU_LAUNCHPATH=1` |
|---|---|---|
| turbo unit tests | 203 of 203 | 203 of 203 |
| stand-in suites | 20 of 20 | 20 of 20 |
| 140 files, simple mode and turbo without a card | 0 differ (also with `VGPU_HOST_GPU_DEFAULTS=0`) | 0 differ |

`apply.sh` has no "does not apply", `check.sh` says 615 files checked, the lint is ok. The `stub` suite has a new step 184 that takes the launch sites; its step 83 counts the copies the old way pulls, so it now
runs without the switch. 

After that the base moved twice more (0192, 0195, 0185), merged without a conflict. At `495eef2d5` all 206 unit tests pass, unset and on. At the last merge, `0a6536b68`: `check.sh` and the lint ok, the unit tests of 0184
and 0185 pass, the 21 stand-in suites pass with the switch on and unset, and 10 of the 32 programs below give the default's bytes. The 140-file proof was not repeated there.

* **32 more programs** (`broad.tsv`; all launches forced to the card): training of an MLP and a small transformer, loops that read a value and branch on it, pinned asynchronous copies with events and a second
  stream, memory given back and taken again, four threads, and every case of `scripts/r28-libs2/decide.py`. LAUNCHPATH gives the default's bytes in all 32. The first six also ran natively: four match, and the
  two training loops differ from native with the defaults already.
* **Rows on the merged base** (3 kept runs for the mini programs, `merged-check.tsv`; the machine still slow): mini-B native 20.79, base 36.37, unset 36.74, LAUNCHPATH 25.18; mini-h2048 11.08, 20.75, 20.89, 13.74.
  Qwen4, 2 runs each: native 93.2 and 97.0, unset 128.2 and 128.5, LAUNCHPATH 102.3 and 102.6. The table at the top is of the build before that merge (`b1147d1e3`).
* **Together with `VGPU_HOST_GPU_CARDMEM`** (patch 0185; mini-h2048 on the last merge, one kept run, `with-cardmem.tsv`): both 13.86 ms, LAUNCHPATH alone 13.76, CARDMEM alone 16.79, default 20.92, native 11.08.
  In a first try with both, the router had not chosen the card after six runs and the sixth ran whole in the simulator (26.8 ms); in the second try it settled on the card from the fourth run on, with both and with
  CARDMEM alone. Why the first try took longer was not found.

## 7. Recommendation and limits

**Turn `VGPU_HOST_GPU_LAUNCHPATH` on by default** (in `r28_env`'s list), after its rows on an A10G, which this part did not have. Every program here gained or stayed the same, and no output changed.
It needs `VGPU_HOST_GPU_LAUNCHCOST` (a default); with that off no site is made. LAUNCHREP can then stay off.

Not tested: other cards (all numbers are one RTX PRO 6000), more than one simulated device, the speed of training and of programs that launch from several threads (their results only), and
first runs (all rows are settled). The `mini-*` rows need 3 to 4 runs before the router settles on the card, so they have 5 warm runs instead of 2.
Those warm runs can differ from native from token 41 of 64 on in mini-h2048, on the base build too, with or without the switch (most ran in the simulator, some on the card); every settled run
gave native's ids. The verify was run on settled runs only, so it is not shown that token 41 is a tie.
In the rows, resnet50's output differs from native's in the last bits with the defaults already, and LAUNCHPATH gives the default's bytes; with CONVPLAN on by default (the merged base) both give native's.

Data: `docs/launchpath-r36-data/` (`summary.tsv`; one file a row with every run). Scripts: `scripts/r36-w7-launchpath/`.
`many` needs `VGPU_HOST_GPU_ALL=1`: its launches have 256 threads, which the size rule keeps in the simulator. Exit line:
`host_gpu_launchpath: on=1 sent= learned= ... waited= gemm= reads=`.
