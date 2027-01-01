# Qwen4's launches outside the launch call, and the launch lane

Round 37, part J, patch 0204. One RTX PRO 6000 Blackwell (sm_120, driver 620.70.10, g7e.2xlarge: 8 vCPUs, 62 GiB), profile `nvidia/rtx-pro-6000-server`, CUDA 13.0.

Two switches, both off unless set to `1`, both nothing where `VGPU_HOST_GPU_LAUNCHPATH` (patch 0184) is off. Part A's patch 0196 turned that one on by default after the tables below were measured,
so "nothing set" in them is today's `VGPU_HOST_GPU_LAUNCHPATH=0`, and "`LAUNCHPATH`" is today's default.

- `VGPU_HOST_GPU_DRVPATH=1`: launches made through the driver API (`cuLaunchKernel`, `cuLaunchKernelEx`) take LAUNCHPATH's sites.
- `VGPU_HOST_GPU_LAUNCHLANE=1`: a launch or cuBLAS product that follows another with nothing changed in between skips the API lock and the per-launch books.

## Result

ms a token, settled decode: 2 warm and 5 kept runs (the minis 5 and 5), order rotated, median [min, max]. Tokens 5 to 64 for Qwen4, 64 new tokens for the minis. "All three" is `LAUNCHPATH` + `DRVPATH` + `LAUNCHLANE`.

| | Qwen4 | mini-B | mini-h2048 |
|---|---|---|---|
| native | 86.02 [84.92, 86.48] | 19.42 [19.17, 19.88] | 10.28 [10.24, 10.34] |
| all three | **89.97 [88.29, 90.66]** | **22.25 [22.20, 22.33]** | **12.46 [12.32, 12.51]** |
| `LAUNCHPATH` | 93.63 [93.22, 94.29] | 23.12 [22.78, 23.28] | 12.77 [12.74, 12.79] |
| nothing set | 116.19 [115.01, 117.02] | 33.49 [33.15, 33.79] | 19.31 [19.16, 19.72] |
| nothing set, again (A/A) | 117.36 [116.04, 117.44] | 33.50 [33.36, 33.79] | 19.30 [19.11, 19.57] |
| `VGPU_HOST_GPU_DEFAULTS=0` | did not finish (section 4) | 69.43 [68.77, 69.90] | no kept runs: it hangs, also without this patch (section 4) |

- Qwen4 is 3.7 ms a token faster than with `LAUNCHPATH` alone, about half of what was left to native (7.6 ms, now 3.9: 4.6 % slower than native). The ranges do not overlap. The same rows on the tree before the last merge gave 85.02, 89.05, 94.01, 117.59 and 116.44.
- Qwen4's 64 token ids and last scores are native's in every kept run of every row, with 0 launches in the simulator and 0 failed. The minis' ids are native's in every kept run too.
- Of about 425,700 card launches in a Qwen4 run, 347,470 `cudaLaunchKernel` and products go by the lane (37,261 are products), 21,100 driver launches by a site.

A loop of launches of one kernel, us a launch (2 warm, 5 kept; `micro.tsv`):

| | `cudaLaunchKernel` | `cuLaunchKernelEx` |
|---|---|---|
| native | 2.499 [2.466, 2.502] | 2.341 [2.325, 2.358] |
| all three | 2.494 [2.488, 2.517] | 2.700 [2.694, 2.730] |
| `LAUNCHPATH` + `DRVPATH` | 2.696 [2.670, 2.701] | 2.690 [2.668, 2.709] |
| `LAUNCHPATH` | 2.685 [2.649, 2.757] | 3.097 [3.064, 3.132] |
| nothing set | 3.303 [3.255, 3.320] | 3.111 [3.085, 3.159] |
| nothing set, again | 3.284 [3.263, 3.336] | 3.103 [3.075, 3.142] |
| the tree without 0204, nothing set | 3.309 [3.301, 3.354] | 3.070 [3.052, 3.148] |

## 1. The 29,000 launches

Part U7 counted about 29,000 card launches a run that did not come through the launch call. They are **Triton's**: PyTorch's compiled kernels are launched by Triton 3.8's own launcher, which
calls the driver's `cuLaunchKernelEx`. LAUNCHPATH hooks `cudaLaunchKernel` only. U7's count was taken with no log switch set, so no part of it is `VGPU_HOST_GPU_ROUTE_LOG` turning the path off.

Native, whole run, launches by the entry the program came in by (uprobes, one run):

| | `cudaLaunchKernel` | `cublasGemmEx` | the driver API |
|---|---|---|---|
| before the first token | 41,262 | 2,184 | 25,023 |
| tokens 1 to 4 | 27,898 | 3,097 | 648 |
| tokens 5 to 64 | 317,620 | 36,841 | 5,141 |

- Of the driver-API launches 29,577 are `cuLaunchKernelEx` from Triton's launcher and about 1,390 `cuLaunchKernel` from unnamed library frames (600 of them with `cublasLtSSSMatmul` on the stack).
- **81 % come before the first token.** A settled token has about 82 to 90 of them against about 5,600 `cudaLaunchKernel`. Graph replays, a second stream, the helper thread and copy kernels send none that were seen.
- Under LAUNCHPATH each took 23.4 us with the probes, 8.0 of it in the driver. They are not where the decode gap is: DRVPATH alone is worth 1 to 2 ms a token at the most (single runs, 92.7 to 90.9 and 92.0 to 91.1).

`VGPU_HOST_GPU_DRVPATH=1` sends 21,100 of them by a site and learns 40. Attributes that say nothing for a launch without clusters or cooperation (Triton passes number 6) are accepted; any other attribute, a stream of the program's own, or packed arguments go the ordinary way. `cublasLt`'s own launches go to the real driver inside the library and were never the simulator's to send.

## 2. Where the settled gap is

`perf` by the outermost CUDA call, ms a token, one run each (`byapi.tsv`; perf slows every run):

| | native | LAUNCHPATH + DRVPATH | + LAUNCHLANE |
|---|---|---|---|
| outside CUDA (Python, PyTorch) | 53.8 | 57.7 | 56.7 |
| `cudaLaunchKernel`, not in the driver | 0.74 | 4.55 | 2.09 |
| `cudaLaunchKernel`, in the driver | 19.0 | 18.4 | 19.3 |
| `cublasGemmEx`, not in cublasLt | 0.69 | 1.99 | 1.76 |

- In a loop LAUNCHPATH's own part is 0.2 us a launch; in Qwen4 it is 0.8 us. The difference is cache misses: the launch reads about 120 cache lines in 30 functions, and the program's own work evicts them
  between launches. `libcudart`'s L1 data misses were 844,000 a token against 101,000 native.
- The rest is not in any CUDA call. The program itself runs about 3 to 4 ms a token slower with the simulator's libraries than with NVIDIA's: more instruction-cache (+8 %), instruction-TLB (+11 to 20 %)
  and L1 data misses (+22 %) in the whole window (`counters.tsv`). A cheaper launch path only reaches it through the cache.

## 3. The lane

After a site launch, all the answers it found are left in one structure: the lock's generation, the module, registration, library, unload and texture numbers, the memory's layout and blocker numbers,
the device, the context, the environment's number. The next `cudaLaunchKernel` or product of the same thread compares them, finds its entry (128 bytes; the tables are in one 2 MiB page) and calls the driver. If
any number differs it goes 0184's way, which leaves the answers anew.

### What the API lock protected, and why the lane is safe without it

The lane does not run unlocked. It holds the card's lock (`GateLock`) against every other writer for the length of the launch; what it does not take is the API lock. Every row was true at the last
site launch, which held both locks.

| what the site launch had under the API lock | without it |
|---|---|
| which kernel a stub is: the registry, the modules, the card's function | Unloading, registering, loading a driver library and dropping a card module each move a number the lane compares. The card's module is unloaded under the card's lock, which the lane holds: a launch is wholly before the unload or sees its new number and goes 0184's way |
| the memory: allocations, who has the newest bytes, host maps, peer links | Every change is made under the card's lock and moves its generation. A thread that pulls memory back, or runs a kernel in the simulator, takes that lock first and so closes the lane; only a site launch, with the API lock, opens it again. Allocations and frees also move the layout number |
| the router's state, the table of module globals, a queued product's map, graphs being recorded | Written only under the card's lock: the same generation. The lane is not opened while the router still predicts, logs or records |
| the thread's device, the API depth, the current context | The calling thread's own. The lane belongs to one thread; another's launch goes 0184's way and takes it over |
| a launch behind a stream's waiting work, deferred launch errors | One relaxed flag each (`g_async_used`, `g_deferred_count`), as 0184. Once a program has queued a host function the lane is never used again. Only the default stream's handles are taken |
| profiling and CUPTI on or off, capture | One flag each, read at every launch |
| texture objects (a site needs an empty table) | Asking for the table to change it moves a number |
| the environment | Patch 0207's number for the thread (`vgpu::r37env::generation()`), asked at every launch: another one once any entry differs, safe while another thread calls `setenv` |
| the lane's own fields | Written and read under the card's lock only. **One simulated device has the lane** (the first to open it), because one device's lock cannot guard what two write; other devices' launches go 0184's way |

Two defects were found by the thread test and are fixed in this patch:

1. **A deadlock.** The lane asked the driver's shim for the thread's context while it held the card's lock. After a program has destroyed any context that question takes the driver shim's lock, and `cuModuleUnload` holds
   that one while it waits for the card's. ThreadSanitizer reported the order, and one stand-in run before the fix did not end in 150 s (its stacks were not looked at, so the link is likely, not shown). The question is now asked before the lock is taken.
2. **Two devices could write one lane** under two locks (found by reading, for the table above). Hence the owner.

### The books, written in batches

The counts, the router's units and the telemetry of up to 64 launches are written together by whoever takes the card's lock next, before anything else is done under it.

| read | is it right? |
|---|---|
| CUPTI callbacks, kernel records | Exact. The lane tests both flags at every launch and leaves when one is set. `host_gpu_r37_lanetrace.cu` switches them on and off in the middle of batches (1, 7, 64, 65, 200 launches): as many enters and exits as launches, 131 records of 131 |
| the exit lines (`host_gpu: N launches ran on the card`, ...) | Exact, also with threads still launching: the last batch is written under the lock at the exit |
| `vgpu smi` in another process | Exact after any wait or copy. Between waits LAUNCHPATH alone is up to 63 launches behind and the lane up to 127. Measured with 2,037 launches: before a wait 1,988 without the lane and 2,019 with it, after it 2,037 in both. The wait used to write the telemetry before it settled; the order is changed here |
| after `abort()`, `_exit` or a kill | No exit lines, with or without the lane. The up to 127 launches above are missing from `vgpu smi`'s last count. The route record on disk is as old as its last save, as before |
| an armed `vgpu fault`, the trial's bound, the watchdog's deadline | Asked after 64 launches or a pause of 1,000,000 ticks (0.25 to 1 ms) at the latest, not at each launch |

## 4. Proofs

Tree A is this branch at eeb716b89, on origin/r37-pr bdd9a2f7d (with 0207). All the tables above are from it. "On" is all three switches exported.

| | result on tree A |
|---|---|
| `apply.sh`, `check.sh`, `turbo-lint.sh` | applies; "turbo layer reproduces public resolved (615 files checked)"; ok |
| unit tests | 211 of 211 with nothing set and with the switches on |
| ThreadSanitizer | `test_turbo_lane_r37` 7 of 7, `test_turbo_launchpath_r36` 6 of 6, `test_host_gpu_track` 23 of 23, the thread test at 2,000 rounds (8,196 launches by the lane, one thread calling `setenv` throughout): 0 reports. One suppression, nvcc's own `__device_stub__` |
| the thread test on the card, 1,500 rounds, twice | 0 errors, 0 words wrong; 6,662 and 6,399 launches by the lane |
| stand-in suites | 26 of 26 with nothing set. With the switches on 24 of 26: `drvpath` and `lane` failed because their "old" run took the exported switches. The scripts now clear them first; see tree B |
| 140 files against bdd9a2f7d without this patch | 0 different with nothing set, with `VGPU_HOST_GPU_DEFAULTS=0` and with the switches on |
| Qwen4's tokens | native's in all 20 kept simulator runs |
| tie-aware verify, minis, settled | 35 runs whose launches all ran on the card: 32 ok, 3 ties (mini-h2048's step 41, 1 ulp, one with each setting), none bad |

Tree B is 5e771f0f0: the same patch on r37-pr 63ba63434, which has part A's 0196 (`LAUNCHPATH` on by default) and part N's 0208.

| | result on tree B |
|---|---|
| `apply.sh`, `check.sh`, `turbo-lint.sh` | as tree A |
| ThreadSanitizer, as above | 0 reports; 8,271 launches by the lane |
| unit tests, switches on | 212 of 212 |
| stand-in suites, switches on | 26 of 26 |
| 140 files against bdd9a2f7d without this patch | 0 different with nothing set and with the switches on |
| Qwen4, 2 warm + 2 kept | native 85.44 [85.39, 85.50], nothing set (`LAUNCHPATH` by default) 92.53 [92.40, 92.67], all three 89.82 [89.48, 90.17]; token ids and scores native's |

Tree C is eaf09b5dc: the same patch on r37-pr 49c911344, which adds 0197, 0205 and 0214 (parts B, K and V). A short re-check: ThreadSanitizer as above 0 reports; stand-in suites with the switches on 26 of 26; Qwen4, two runs each
after three training runs, nothing set 93.98 [93.92, 94.03], all three 89.98 [89.54, 90.42], token ids and scores native's. The unit tests, the 140 files and the minis were not repeated on it.

Tree D is 4449a2d1c, on r37-pr 8cd1eb7a0, which came in last with 0202, 0203 and 0211 (parts H and I; library settles and the router's record). On it only: the build; `lane`, `lanethreads` and `drvpath` on the stand-in driver; `lane` and `lanethreads` (1,500 rounds) on the card;
ThreadSanitizer as above at 1,000 rounds, 0 reports; and one kept run each of mini-B (22.33 ms a token) and mini-h2048 (12.33) with all three, every launch on the card. The rest was done on the head, below.

The head, 4300939da (tree D and this document), built from empty, nothing set, one step after another:

| | result on 4300939da |
|---|---|
| unit tests | 216 of 216 |
| stand-in suites | 28 of 28 |
| 140 files against a build of r37-pr 8cd1eb7a1 | 0 different with nothing set and with `VGPU_HOST_GPU_DEFAULTS=0` |
| Qwen4, all three switches, 2 warm + 2 kept | 89.51 [89.33, 89.70] ms a token; token ids and scores native's (compared with the native rows of tree A; no native run on this one) |

### Seen on the way, not from this patch

- **Qwen4's first run on an empty route record is killed for memory** on 62 GiB of RAM (62.2 GB resident). The head with the switches on and 8cd1eb7a1 with nothing set both were, one run each. The next run on the same record worked.
- **mini-B while it learns.** Runs that send launches to the simulator can be 13 to 16 ulps (fp16) from native's logits, above the verify's 8. Eight fresh sequences of four runs gave this in 3 of 32 runs of the tree without 0204 and in 2 of 32 of this one, never in a run that was all on the card.
  The token ids of those five runs are native's. `verify.tsv`.
- **mini-h2048 with `VGPU_HOST_GPU_DEFAULTS=0` hangs** in its second or third run on the same route record. It did so on the tree without 0204 as well (420 s limit; the run before took 6 s). The main thread spins in `pull_chunks`, copying from the card. Not looked at further.
- **Qwen4 with `VGPU_HOST_GPU_DEFAULTS=0`** is killed for memory on this 62 GiB machine. With 120 GB of swap it had not finished one run in 30 minutes.
- `VGPU_HOST_GPU_DEFAULTS=0` does not turn off a switch that is exported as `1`; it only changes the defaults.

## 5. What is left, and what was not tested

- 3.9 ms a token to native. By the table in section 2 about 1.3 of it is the launch's own part, 1.1 the products', and the rest is outside any CUDA call, where the program runs slower next to the simulator's libraries. These are single perf runs.
- `cuLaunchKernelEx` by a site is still 0.36 us above native: driver launches take a site, never the lane.
- Only this card and driver. Not tested: two GPUs (the owner rule has no test of its own), `CARDMEM` with the lane, the lane on AMD (it is not there), a training run.
- **Recommended default: off** for both. The lane skips a lock that every other path takes; it has the thread tests above and one card behind it.
