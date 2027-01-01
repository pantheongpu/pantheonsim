# Round 36 part S: the card refuses a FIRSTFWD cut (patch 0155)

Machine: server1, RTX 3080 Ti 12 GB (sm_86), driver 595.99.02, simulated card `nvidia/rtx3080ti`, torch 2.14.1+cu130.

## 1. What went wrong

With the merged defaults, PyTorch kernels turbo sent to this card stayed in the simulator: `cuModuleLoadData failed (200) (the image with the
simulator's addresses) for the card's sm_86 cubin`. Switching defaults off one at a time (`cutload-r36-data/toggles-3080ti.txt`, one run each) left
one cause: `VGPU_HOST_GPU_FIRSTFWD`, which loads a module one kernel at a time from a "cut" of its cubin.

`scripts/r36-keepwalk/cutload.cpp` loads the forms of a cubin through `cuModuleLoadDataEx`, without the simulator or its address patching. 8 of torch's
sm_86 cubins gave the same answers; the narrowing by section kind was run on 2 of them (`cutload-r36-data/loader-3080ti.txt`):

| form | load |
|---|---|
| original; relaid by our code with nothing dropped | 0 |
| cut as until round 35 (dropped sections keep their type, size 0) | 200 |
| cut without program headers; with the dropped symbols' sizes or values 0 | 200 |
| dropped sections SHT_NULL, or SHT_NOBITS | 0 |
| only the dropped `.text.*` SHT_NULL | 0 |
| every dropped section but `.text.*` SHT_NULL | 200 |

**First cause: an empty `.text.*` section.** The driver's error log is empty in every case. A refused cut does not break the next load on this driver (on
sm_120 it did, turbo/docs/cutfix-r32.md).

Those 8 cubins hold no device functions. Over every kernel of 40 cubins, 1,422 of 1,884 cuts with SHT_NULL were still refused. `cutwhy.cpp` changed one
record at a time, and in pairs, in 73 refused cuts (`which-record.txt`): symbols, `.debug_frame`, `.nv.info` and the section type changed nothing, and
emptying `.nv.callgraph` made all 73 load. **Second cause: `.nv.callgraph` entries that name a function whose code was dropped.**

With both fixed (`cutall.cpp`, `all-kernels.txt`): **8,701 of 8,701 cuts from 110 cubins load**, patched for the simulator's addresses or not; the old form
is refused 8,701 times. (150 cubins drawn at random from torch's 475 for sm_86; 40 of them are not cut at all.)

## 2. What changed

- **The cut** (`host_gpu_r30_firstfwd.hpp`): dropped sections are SHT_NULL, and `.nv.callgraph` keeps its marks and the entries that name no dropped
  function. `VGPU_HOST_GPU_FIRSTFWD_NULL=0` gives the old form.
- **The fallback, on by default** (patch 0155): when the driver refuses a cut, the kernel's card module is made again from the whole module. Once such a
  load has worked, the process cuts no further module. `VGPU_HOST_GPU_FIRSTFWD_FALLBACK=0` turns it off.
- `host_gpu_firstfwd:` gains `cut_refused=` and `cut_fallback=`.

The new form is verified on driver 595.99.02 only. Driver 620.70.10 accepted the old form on an A10G in round 35; the new form has not been loaded on any
620 driver (the one attempt, a rented RTX 5090, had a broken CUDA). There the fallback is the protection.

## 3. Before and after

Medians [min, max]. `old` = as merged (`FIRSTFWD_NULL=0 FIRSTFWD_FALLBACK=0`), `new` = this branch, `new2` = the same again (A/A), `d0` = DEFAULTS=0.
No run of `new` needed the fallback. Verify: tieverify.py against native, worst difference 2 ulps, no BAD in any row.

mini-B, every launch sent to the card (`ALL=1`), 5 rounds, route directory off:

| variant | wall s | prefill s | decode tok/s | on the card | failed loads |
|---|---|---|---|---|---|
| native | 4.23 [4.12, 4.40] | 0.435 | 39.2 [38.4, 39.5] | - | - |
| old | 8.08 [8.00, 8.20] | 2.332 | 12.2 [12.0, 12.6] | 1 of 62,662 | 48 |
| new | 5.13 [4.95, 5.20] | 0.730 | 26.2 [25.9, 26.5] | 62,662 | 0 |
| new2 | 5.11 [5.03, 5.16] | 0.738 | 26.0 [25.3, 26.3] | 62,662 | 0 |
| FIRSTFWD=0 | 5.37 [5.24, 5.46] | 0.991 | 26.7 [26.4, 26.9] | 62,662 | 0 |

mini-B, defaults, one kept route directory per variant, 7 runs in a row:

| variant | run 1 wall s | runs 2-7 wall s | run 1 tok/s | runs 2-7 tok/s | on the card, runs 2-7 |
|---|---|---|---|---|---|
| old | 7.00 | 6.48-6.86 | 12.2 | 12.2-13.2 | 0 or 1 |
| new | 7.22 | 4.83-5.50 | 12.1 | 22.7-24.5 | 61,939-62,662 |
| new2 | 7.17 | 4.83-5.55 | 12.4 | 21.9-25.3 | 61,939-62,662 |
| d0 | 7.48 | 7.10-7.68 | 13.2 | 11.8-12.1 | 0 or 55,003-56,147 |

mini-B, defaults, route directory off (every run a first run), 5 rounds: old 6.94 s [6.70, 6.98], new 7.11 [6.99, 7.20], new2 7.09 [7.02, 7.34], d0 7.47
[7.30, 7.50]. **A first run is about 2.5% slower than before**, more than the A/A difference (0.3%): the router now really tries the card.

moeload (7 GiB, turbo/docs/keepwalk-r36.md), defaults, one kept route directory, on an earlier build of this branch (SHT_NULL and the fallback, without the
call-graph fix, so its torch modules were loaded whole): run 1 22.2 s, runs 2-5 4.29-6.92 s with 5,777-5,786 launches on the card
and native's output hash. There is no `old` series beside it; round 2 of an earlier `old` series took 22.7 s with 0 launches on the card.

A small torch program (14 launches, `ALL=1`, 1 run): old 0 on the card and 5 failed loads, new 14 and 0, output hash equal to native's in both.

## 4. Not tested

Other drivers and cards with the new form (above); resnet and mini-h2048; sm_120 cubins, which are still not cut (patch 0118).

## 5. Proofs (server3, no card, commit 376a7d497, merged with r36-pr 6cc90a4e7)

- apply.sh exit 0, nothing "does not apply"; check.sh 615 files; turbo-lint ok; unit tests 167 of 167.
- 140-file proof against origin/main's shims: 140 files, 0 different, with the switches unset, with DEFAULTS=0 and with KEEPHUGE=1.
- Stand-in suites: 16 of 17. `stub` fails at step 129 (`COLD_WAIT=0 COLD_HOLD=0`: no launch seen beside the second compile). Run alone on this branch it failed
  once and passed once. Unmodified origin/main on the same host failed the suite in 2 of 3 runs (part Q's repeat), at least once at this step.
