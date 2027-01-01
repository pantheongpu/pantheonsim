# Round 33 part F (patch 0125, bug fix): wrong token ids from the cuBLAS warm thread

Branch `r33-allids` off origin/main 1683816d. New switch `VGPU_HOST_GPU_WARMLOCK`, **on** unless set to `0` or `off` (a bug fix), read through
`r28_env`; `VGPU_HOST_GPU_DEFAULTS=0` keeps it on, because the old defaults have the bug too.

Rig: g7e.4xlarge us-east-2 (i-0xxxxxxxxxxxxxxxx), Xeon Platinum 8559C (16 vCPUs, runs pinned to 0-7), RTX PRO 6000 Blackwell Server Edition
(sm_120, 96 GiB), driver 620.70.10, CUDA 13.0, torch 2.14.1+cu130.
Builds (scripts/r28-passthru/build.sh): `b0` = origin/main 1683816d, `f1` = this branch (1268e13b, the code of the final commit).
The bisection ran on `f0` (this branch's first commit, the same engine code as b0) with debug hooks added to its build tree only (section 2.3; not in
git). Data: `docs/allids-r33-data/`.

## 1. Answer

The wrong ids are not a kernel and not a cub policy mismatch. They come from **patch 0061's library warm** (`lib_warm_one`, round 26): the first call
of a new cuBLAS shape goes "the old way" (host path, its products to patch 0029) while a thread of its own runs the same shape once on scratch
memory of the card, so that the library loads its kernel. That thread called cuBLAS (handle setup, scratch fill, `cublasGemmEx` /
`cublasGemmStridedBatchedEx`) with nothing keeping it apart from the launching thread, which goes on calling the card at the same time (its own cuBLAS
calls on the card, patch 0029's products, launches, copies). When the two meet, the program's results change: mini-Ergo B's final logits move
4.5e-2 of the largest logit away from native's, with other token ids. It is a race: how often it hits depends on timing.

- It is not specific to ALL. The defaults hit it as soon as the router (trained route directory) sends the library calls to the card: part E's
  `dflt`, `dflt2` and `rte1` verify runs (eu-west-2 rig) and part C's one bad run on the RTX's own profile are the same bug (their logs: 270 and
  253 warm calls, 236 and 213 patch 0029 products).
- The fix (patch 0125): the warm makes its library calls (handle and math mode, the scratch's fill, the product) **with the runtime's lock `mu`
  held**, and releases it before it waits for the card (`cuCtxSynchronize`) and frees the scratch. The launching thread takes `mu` for every card
  call, so the two no longer meet; it waits at most for one warm's enqueue (the library's kernel load included).

## 2. How it was found

### 2.1 Reproduced (f0, simulated a10g, `scripts/r33-allids/one.sh`: one mini-B run with `--dump`, compared with native's dump by cmp_pt.py)

ALL=1 twice: 4.509e-2 and 4.486e-2 worst |diff| / largest logit, ids md5 8aa317c7 both times (native 848eca64). Defaults with a fresh route directory:
1.17e-3, native's ids.

### 2.2 Switch bisection under ALL=1 (one run each; ok = about 1e-3 and native's ids, bad = 4.5e-2 and other ids)

| setting (with ALL=1) | result |
|---|---|
| VERIFY=all, LOG=1 (per-launch card vs simulator) | ids = native; the only kernel with words outside tolerance is cub's DeviceSelectSweepKernel, which plain ALL refuses anyway (sm120-r31 1.1). No other kernel differs beyond rounding. |
| LIBS=0 (and LIBS2=0) | ok |
| LIBS_GEMM=0 | ok |
| LIBS_LT=0, LIBS2=0 | bad |
| LIBS_VERIFY=1 | ok (12,551 calls compared, wrong=0, worst relative 0.157 on f16 rounding; verify keeps the simulator's results, and no warm runs) |
| LIBS_WARM=0 | ok (4.8e-4) |
| GEMM=0 (patch 0029 off) | ok |
| LAUNCHQ=0 | ok |
| SETTLE2, LIBQ, TORCHK, STEADY, THIN, PASSTHRU, FUSION, BIGCARD, HOSTMAP, WRITE_THROUGH, PIPE, LOAD = 0 | bad |
| KEEP=0 | ok, but uninformative: every library call is then refused and patch 0029 is off (no write watch) |
| rtx-pro-6000-server profile (no refused kernels) | ok in that run (the repeat runs of section 3 find it 0/20 bad under ALL, 2/20 under the defaults) |

### 2.3 Debug hooks (f0 build tree only, gated by an env mask; the base code with the mask unset)

| hook | result |
|---|---|
| cuCtxSynchronize right after each queued patch 0029 product (flags untouched) | ok |
| product waited for at once (no queue) | ok |
| full marks after a product instead of the listed ones | bad |
| cuCtxSynchronize at the start of the next lib_call / host access / launch, or before a free | bad |
| 3 ms sleep after each queued product | ok |
| warm thread: whole warm under `mu` (and settle) | ok |
| warm thread: whole warm under `mu`, no settle | ok |
| warm thread: cuCtxSynchronize before its product, no `mu` | bad |
| warm thread: fill + product enqueued under `mu` (with settle), wait outside | ok |
| warm: product skipped (scratch made, filled, freed) | ok |
| warm: strided-batched products skipped | bad |
| warm: plain (batch 1) products skipped | ok |
| warm scratch 4x + 64 MiB | ok, with the same warm and product counts as a bad run |
| warm scratch + 1 MiB guard band of 0xAB after it | ok; all 250 warms left the guard intact (no out-of-bounds write) |

So: the warm's plain products, made beside the launching thread's card work, change the program's results; nothing is written outside the warm's
scratch, and anything that shifts the timing or the scratch's place hides it. I did not find which driver or library state the two threads share
(the card's cuBLAS and driver are loaded in a namespace of their own, patch 0061); the fix does not depend on it.

## 3. Proof: 20 verify runs per cell (`scripts/r33-allids/repeat.sh`, data `allids-r33-data/rep/`)

Same rig, same setup for both builds. dflt: one route directory per (build, profile), trained by 2 runs first, then 20 runs; allx: ALL=1; allc:
ALL=1 ALLBACK=cpu (10 runs, section 5).
bad = worst |diff| / largest logit > 1e-2 (each bad run also had other token ids; each good run had native's).

| build | profile | dflt bad | allx bad |
|---|---|---|---|
| b0 (base) | nvidia/a10g | **12/20** | **19/20** |
| b0 (base) | rtx-pro-6000-server | **2/20** | 0/20 |
| f1 (fix) | nvidia/a10g | 0/20 | 0/20 |
| f1 (fix) | rtx-pro-6000-server | 0/20 | 0/20 |

ALL + ALLBACK=cpu, a10g: b0 0/10, f1 0/10.

Worst error over the 80 f1 runs: 1.52e-3 (the defaults' usual 1.0-1.5e-3). In the f1 build, ALL with `WARMLOCK=0` is bad again (4.49e-2), with it on
ok (3 of 3), and the summary line says so (`host_gpu_warmlock: on=1 locked=248`).

## 4. Timing (simulated a10g, scripts/r33-allids/run.sh: scripts/r30-fold/ab.sh, medians of 5 kept runs after 2 warm, [min, max])

Variants: `native` = card alone; `r29` = base build b0 with its defaults; `dflt`/`dflt2` = f1 defaults (lock on) and its A/A; `old` = f1 with
DEFAULTS=0 (the control; the lock stays on); `wl0` = f1 with WARMLOCK=0 (the old warm, same build); `allx` = f1 ALL=1; `allxw0` = ALL=1 + WARMLOCK=0.
Verify: one run per variant after the timed ones (scripts/r30-fold/verify.sh), final logits against native's.

mini-B (A/A whole run 0.7%, decode 0.5%):

| variant | whole run s | vs dflt | decode tok/s | prefill s | verify worst/largest | ids = native |
|---|---|---|---|---|---|---|
| native | 5.20 [5.17, 5.29] | -25.7% | 46.5 [46.1, 46.7] | 1.903 | 0 | yes |
| r29 (base) | 6.46 [6.37, 9.33] | -7.7% | 13.7 [10.4, 13.8] | 1.364 | 1.402e-3 | yes |
| dflt | 7.00 [6.83, 9.82] | 0 | 13.5 [10.4, 13.8] | 1.823 | 1.285e-3 | yes |
| dflt2 | 6.95 [6.85, 9.92] | -0.7% | 13.5 [10.5, 13.6] | 1.797 | 1.168e-3 | yes |
| old (DEFAULTS=0) | 7.36 [7.35, 7.96] | +5.1% | 13.7 [9.5, 13.7] | 2.215 | 1.431e-3 | yes |
| wl0 | 6.42 [6.39, 9.31] | -8.3% | 13.7 [10.6, 13.9] | 1.368 | 1.197e-3 | yes |
| allx | 15.72 [15.14, 15.94] | +124.6% | 3.6 [3.5, 3.9] | 3.709 | 1.139e-3 | yes |
| allxw0 | 15.23 [14.73, 15.53] | +117.6% | 3.6 [3.5, 3.8] | 3.171 | **4.486e-2** | **no** |

mini-h2048 (A/A whole run 0.6%, decode 2.6%):

| variant | whole run s | vs dflt | decode tok/s | prefill s | verify worst/largest | ids = native |
|---|---|---|---|---|---|---|
| native | 4.94 [4.50, 5.37] | +29.6% | 75.2 [74.8, 80.2] | 1.855 | 0 | yes |
| r29 (base) | 3.76 [3.48, 3.79] | -1.3% | 30.1 [28.5, 31.0] | 0.563 | 7.576e-3 | yes |
| dflt | 3.81 [3.50, 4.15] | 0 | 29.4 [28.0, 30.5] | 0.564 | 7.576e-3 | yes |
| dflt2 | 3.79 [3.53, 3.85] | -0.6% | 28.6 [26.9, 30.6] | 0.565 | 8.128e-3 | yes |
| old (DEFAULTS=0) | 4.37 [4.20, 4.38] | +14.6% | 28.2 [28.2, 29.3] | 1.001 | 7.576e-3 | yes |
| wl0 | 3.77 [3.75, 4.02] | -1.1% | 30.0 [28.8, 32.0] | 0.563 | 7.576e-3 | yes |
| allx | 11.27 [10.82, 11.55] | +196.0% | 3.8 [3.5, 3.9] | 3.676 | 7.576e-3 | yes |
| allxw0 | 10.78 [10.09, 11.10] | +183.0% | 3.7 [3.5, 4.1] | 3.155 | 7.576e-3 | yes |

The lock has a price on mini-B: the whole run is 7.00 s against 6.46 (base) and 6.42 (WARMLOCK=0), +8%, all of it in prefill (1.82 s against 1.36):
the warm's first call of a shape loads the library's kernel, and the launching thread now waits for that load at its next card call. ALL pays
about 0.5 s of prefill the same way. mini-h2048 sees no cost (3.81 against 3.76/3.77, inside A/A). Decode is unchanged on both rows. The single
verify runs of wl0 and r29 had native's ids here; the race shows in section 3's repeat counts, not in every run. The old (DEFAULTS=0) series on
mini-h2048 had its usual ~10 min router trial in round 2 (run total 685.7 s; allback-r32 saw the same).

### 4.2 The lock against no warm at all (scripts/r33-allids/run2.sh, a second series, same rig)

`nowarm` = f1 with `VGPU_HOST_GPU_LIBS_WARM=0` (no warm thread: race-free by construction). Verify: the series' own verify runs against the first
series' native dump (this series has no native row).

| row | variant | whole run s | vs dflt | decode tok/s | prefill s | verify worst/largest | ids = native |
|---|---|---|---|---|---|---|---|
| mini-B | r29 (base) | 5.98 [5.85, 8.60] | -7.1% | 14.8 [11.8, 15.3] | 1.261 | **4.509e-2** | **no** |
| mini-B | dflt | 6.44 [6.20, 9.18] | 0 | 14.3 [11.9, 14.9] | 1.672 | 1.402e-3 | yes |
| mini-B | dflt2 | 6.40 [6.19, 13.54] | -0.6% | 14.8 [12.0, 15.1] | 1.700 | 1.168e-3 | yes |
| mini-B | wl0 | 6.01 [5.89, 10.29] | -6.7% | 14.8 [11.7, 14.9] | 1.257 | 1.168e-3 | yes |
| mini-B | nowarm | 6.38 [6.15, 9.09] | -0.9% | 14.7 [12.1, 15.1] | 1.653 | 1.168e-3 | yes |
| mini-h2048 | r29 (base) | 3.46 [3.45, 4.10] | -0.9% | 33.0 [31.3, 35.2] | 0.510 | 7.576e-3 | yes |
| mini-h2048 | dflt | 3.49 [3.49, 3.52] | 0 | 30.9 [30.5, 31.3] | 0.517 | 8.128e-3 | yes |
| mini-h2048 | dflt2 | 3.48 [3.46, 3.50] | -0.4% | 31.6 [30.6, 32.7] | 0.517 | 7.655e-3 | yes |
| mini-h2048 | wl0 | 3.50 [3.47, 3.78] | +0.2% | 31.3 [30.6, 34.4] | 0.515 | 7.576e-3 | yes |
| mini-h2048 | nowarm | 3.47 [3.45, 3.50] | -0.6% | 31.8 [30.9, 32.9] | 0.513 | 7.576e-3 | yes |

A/A: mini-B whole run 0.6%, decode 3.7%; mini-h2048 0.4%, 2.4%. The lock costs what having no warm costs (mini-B 6.44 against 6.38, prefill
1.67 against 1.65): the 0.4-0.5 s of mini-B prefill that the warm saved came from the overlap itself, the overlap that gives the wrong ids.
Getting it back safely needs the mechanism (section 2.3), which this part did not find. The base build's single verify run in this series gave other
ids (8aa317c7), as section 3 predicts for about half the a10g runs under the defaults.

## 5. Other paths

- **0119 `ALLBACK=cpu`** (ALL=1 ALLBACK=cpu, simulated a10g, 10 verify runs each, `scripts/r33-allids/repeat.sh ... allc`): base b0 0/10 bad,
  f1 0/10 bad (worst 1.05e-3 and 1.17e-3, native's ids every run). The warm still runs there (b0: warm_calls=84, warmed=57), but far less goes to the
  card beside it: 29 card cuBLAS calls and 114 patch 0029 products, against 1,362 products under plain ALL. So it was not seen to go wrong; the lock
  covers it all the same.
- **Part E's path**: its defaults-with-a-trained-router bad runs are this race (same 4.5e-2, same counters: 270 warm calls, 236 products). Part E's
  branch is not in this tree; its other changes were not tested here.
- **Other warm threads**: none. cuBLASLt calls and the libs2 libraries (patch 0073) have no warm; the warm is the only thread that calls cuBLAS.
- **Still off-thread without `mu`**: patch 0075's COLD workers compile a module's PTX with `cuModuleLoadData` on a thread of their own. On these
  rows they were idle (`host_gpu_cold: compiles=0`: PyTorch's modules are cubins), so this part neither shows them safe nor unsafe. They were not
  put under `mu` (it would hold the launching thread for a whole PTX compile). The driver start thread runs before any card work.

## 6. Proofs

On the rig, f1 against b0 (scripts/r30-fold/proofs.sh f1 b0; logs `allids-r33-data/proofs/`):

- `turbo/tools/apply.sh` rc 0; `turbo/tools/check.sh`: the layer reproduces public resolved (615 files checked), also on the laptop.
- Unit tests, the turbo workflow's lists: 126 of 126 turbo tests pass (`test_turbo_warmlock_r33` among them), 11 of 11 host_gpu tests.
- 140-file proof (scripts/r28-libs2/prove.sh: 16 whole programs and the 19 bench_turbo kernels, simple and turbo, no card): b0 against f1, switches
  unset: files=140 different=0; with VGPU_HOST_GPU_DEFAULTS=0: files=140 different=0.
- Stand-in suites (scripts/ci/standin-suites.sh): 15 of 16 passed on the first run; `warm-exit` failed at its step 4 ("a 1.5 s warm at exit was not
  reported": with the lock the program waited for each 1.5 s stand-in product, warm_s=36 s, and no warm was left in flight at exit). Step 4 now runs
  with WARMLOCK=0 (it pins the exit of a warm running beside the program), steps 1-3 keep the lock, and a new step 7 pins the switch
  (`host_gpu_warmlock: on=1 locked>0` by default, `on=0 locked=0` with WARMLOCK=0, products unchanged). The changed suite passed 3 of 3 runs on f1.
  The rig's f1 build is commit 1268e13b with the changed stand-in script copied in; the runtime code is the same as the branch head's.

## 7. Recommendation

Keep `VGPU_HOST_GPU_WARMLOCK` on (the patch's default): it is a correctness fix for the defaults as well as ALL; `=0` exists only to show the race.
It gives back the warm's speed on mini-B (about +0.45 s prefill, +7-8% of the whole run; nothing on mini-h2048 or in decode), the same as turning
the warm off (`LIBS_WARM=0`, section 4.2). The lock (the plan approved for this part) was kept over turning the warm off: same measured cost,
the warm's other work (shapes loaded before their next call) kept, and a later, narrower lock can start from it. Getting the time back needs the
shared state found (section 2.3).

## 8. Not tested

- Ollama rows, Qwen4, Ergo, resnet50 (no verify of token ids with the fix; the warm runs there too).
- The A10G and the L4 (same-generation cards; whether the race hits there was not measured).
- The COLD workers' module loads beside card work (section 5).
- Which shared state the two threads collide on (section 2.3).
