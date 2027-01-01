# Round 36 wave 7 part Z7: a cut is tried in a helper process first

Machine: AWS g7e.4xlarge, RTX PRO 6000 Blackwell 96 GB (sm_120), driver 620.70.10, torch 2.14.1+cu130, nothing else on it. Patch 0191,
`turbo/files/include/vgpu/host_gpu_r36_cutguard.hpp`, scripts `scripts/r36-w7-cutguard/`, numbers `docs/cutguard-r36-data/`. Background: `turbo/docs/cutver-r36.md` (part S6),
`turbo/docs/cutdrv-r36.md` (part B4).

**Since round 38 the switch is on by default, and a card with no memory left gives no verdict: `turbo/docs/proofs-120-r38.md`.**

**Results**

1. New switch **`VGPU_HOST_GPU_CUTGUARD=1`, off by default.** A cut image goes to the driver in the user's process only after a helper process has loaded the same bytes. The verdict is kept
   on disk per driver version.
2. **It does what it is for.** With cuts of the form this driver crashes on, resnet50 dies of SIGSEGV without the guard. With it, resnet50 ends with the same output bytes as a good run,
   and the next run starts no helper.
3. **Cost, once per program and driver:** 0.2 s (resnet50), 0.4 s (mini-h2048), 0.5 to 0.6 s over a 7-run series (mini-B).
4. **Later runs:** no helper, about 10 ms to hash the cuts. Not measurable in the wall time (66 settled runs a side: median 4.436 s with, 4.434 s without).
5. Recommendation: on by default where the cut is on. That is one name in 0090's list; it is not done here, and a tree with it in the list has not been proved.

## 1. How it works

- **When:** `function_for` asks before it loads a cut. A cut whose hash (128 bits over the content, and the length) is in the verdict file costs the hash and a map lookup.
- **An unknown cut** is sent to `vgpu __turbo-cutguard`, started at the first one. That process never touches the driver. It forks a worker that does, and reports what became of it.
- **The worker** is replaced before it has loaded 64 MiB, because a process finalizes only about 112 MiB and passes later images unfinalized. It ends after 3 s without work.
- The helper uses the program's own driver cache, so the program then loads the cut from that cache.

| verdict | meaning | what the program does |
|---|---|---|
| `L` | loaded | loads the cut |
| `R` | refused: an error, or a message in the driver's log. Asked again of a fresh worker first, since a rejected cut can fail the load after it | whole image |
| `C` | the worker crashed | whole image |
| `H` | no answer in 60 s; the worker is killed | whole image |
| none | no helper to be had, or it was killed from outside | no cuts in this run; nothing is written |

- **The file:** `<history>/cutguard/<driver>-sm<card>-f<form>.txt`, one line a cut, each appended in one write. When lines disagree, bad beats good. `<driver>` is the version in the library's
  file name, else its size and time. **Raise `kForm` when `r30ff::cut()` changes what it makes.**
- **It gives up on cuts:** after 3 new bad cuts in a process, or when the file holds at least 3 bad ones and more bad than good, the process uses whole images only.
- **The router:** the guard's own time (`extra_s`: the helper's time less its load of a good cut, plus this process's second load) is left out of the price of a run, as patch 0145 does with
  driver finalizations. See section 3.
- Summary line `host_gpu_cutguard:`; `known_good`, `asked`, `loaded`, `refused`, `crashed`, `hung`, `helper`, `stop` and the seconds.

## 2. The card test

`crash.sh`, resnet50, 2 runs from an empty cache each (`crash.jsonl`, the merged tree). `VGPU_HOST_GPU_FIRSTFWD_CRASH=<text>` (tests only) empties the Mercury sections in the cuts of kernels whose name
holds the text: part B4's wrong form. `FIRSTFWD_NULL=0` gives the older form that this driver refuses.

| cuts | guard | run 1 | run 2 | output |
|---|---|---|---|---|
| all crash | off | **SIGSEGV** | **SIGSEGV** | none |
| all crash | on | ends well; 3 crashes in the helper, then no more cuts | ends well, no helper | the good run's bytes |
| one kernel's crashes | off | **SIGSEGV** | **SIGSEGV** | none |
| one kernel's crashes | on | ends well; 1 crash, 4 cuts loaded | ends well, no helper, 4 known good and 1 known bad | the good run's bytes |
| all refused | off | ends well (0155's fallback) | ends well | the good run's bytes |
| all refused | on | ends well; 3 refusals | ends well, no helper | the good run's bytes |

All 403 launches ran on the card in every run that ended. When every cut is bad, run 1 takes 13.1 s instead of 8.8, because the whole images are finalized instead (12.6 s without the guard when every cut is refused).

## 3. First runs and later runs

7-run series from an empty cache, 3 rounds, wall seconds of the whole series, median [min, max] (`final-tree.jsonl`). `off2` is `off` again (A/A). Native was run once, first run only.

| program | native, run 1 | off | off2 | on | the run that pays, off → on |
|---|---|---|---|---|---|
| resnet50 | 11.45 | 21.19 [21.18, 21.22] | 21.17 [21.10, 21.20] | 21.40 [21.38, 21.40] | run 1: 8.74 → 8.96 |
| mini-h2048 | 19.51 | 41.94 [41.84, 41.94] | 41.93 [41.89, 42.03] | 42.47 [42.39, 42.84] | run 2: 4.71 → 5.10 |
| mini-B | 19.76 | 49.17 [49.11, 49.24] | 49.15 [49.02, 49.20] | 53.97 [49.73, 54.10] | see below |

**mini-B's row must not be read as a loss of 4.8 s.** Its cold run settles on the card or on the CPU by chance, guard or not, and the series then takes 49 or 53 s. `cold.sh` counted
where run 2 goes, 10 series each (`cold-runs.jsonl`; `old` is this patch, `on` a version that was dropped, see below): **on the card in 6 of 10 without the guard,
6 of 10 with this patch and 6 of 10 with the dropped version.** The card's first window ends over the exploration's
budget in every one of these runs, after 1 to 108 recorded launches (`cold-windows.txt`). Split by that, 10 rounds (`paths.py`, `series.jsonl`, `series-minib-more.jsonl`,
`final-tree.jsonl`):

| run 2 on | off and off2 | on | difference |
|---|---|---|---|
| the CPU | 53.48 [53.38, 53.78] (9 series) | 54.10 [53.76, 54.45] (7) | +0.6 s |
| the card | 49.16 [49.02, 49.24] (11) | 49.68 [49.34, 49.73] (3) | +0.5 s |

The router made the same choices in every series of a path, with and without the guard.

- **Where the time goes** (mini-h2048, 48 cuts, 41.9 MiB): the helper takes 1.05 s, 0.96 of it loading, and this process's module loads then take 0.6 s instead of 1.2. Net 0.43 s.
- **Later runs** (`later-runs.jsonl`: 3 series of 26 runs, runs 5 to 26): the slowest runs were 5.08, 4.72 and 4.70 s without the guard, 4.78 and 4.72 with it. This was run because 3 of 21
  settled runs with the guard, and none of 42 without, had taken about 4.75 s; it did not repeat.
- **All outputs pass** the tie-aware check. On these rows: mini-B 62 equal and 1 tie, mini-h2048 63 equal, resnet50 one output hash for off, off2 and on. 0 failed loads, 0 non-zero exits.

**Two versions of the router's part were wrong first.** The data is kept. A third change, taking the guard's seconds out of the exploration's budget too, made no difference in the 10 cold
series each way above and was taken out again.

| what the router was told | what happened |
|---|---|
| nothing (`earlier-guard-priced.jsonl`) | 1 of 3 mini-B series tried the default policy once more (run 5: 5.85 s instead of 4.45) |
| all of the helper's time is not the card's cost (`earlier-all-helper-time-held.jsonl`) | mini-h2048 tried the card once more in 3 of 3 series (run 4: 4.60 s instead of 3.83) |
| only `extra_s` is not (now) | no extra trial in 10 mini-B and 6 mini-h2048 series |

## 4. The helper's own use

`pair.py mem`, 3 first runs each (`helper-memory.jsonl`):

| program | card memory | host memory | CPU time | alive |
|---|---|---|---|---|
| mini-B | 690 to 692 MiB | 203 to 206 MiB | 0.4 to 0.9 s | 2.3 to 2.6 s, to the end of the program |
| resnet50 | 690 MiB | 171 to 183 MiB | 0.24 s | 7.6 s; two workers, about 3 and 2 s, no card memory between them |

The card memory is the helper's CUDA context. Nothing of the helper was left after any run.

**A second process on the same cache directory** (`pair.py pair`, 3 rounds, `second-process.jsonl`), wall seconds of the first / the second process:

| program | second started | off | on | verdict file |
|---|---|---|---|---|
| resnet50 | with the first | 8.94 / 8.88 | 9.23 / 9.17 | both ask all 5; 10 lines, 5 distinct, all good |
| resnet50 | when the helper appears | 8.81 / 7.98 | 9.03 / 8.13 | the second knows 2 and asks 3 |
| mini-B | with the first | 22.49 / 22.36 | 22.71 / 22.58 | 20 to 50 lines, 10 to 40 distinct |
| mini-B | when the helper appears | 22.03 / 6.09 | 22.18 / 5.98 | the second loads no cut |

Two processes may both ask for the same cut. That costs time, not correctness.

## 5. Proofs

On the merged tree (origin/r36-pr2 1d4ab8cdb and this branch, code of e73258650), built on the rig:

| check | result |
|---|---|
| unit tests, switch unset / on | 199 of 199 / 199 of 199 |
| stand-in suites, unset / on | 20 ok, 0 failed / 20 ok, 0 failed |
| 140 files against the base: unset / `DEFAULTS=0` / on | 0 / 0 / 0 different |
| layer | all 149 patches apply; check.sh 615 files; turbo-lint ok |
| card test (section 2) | `CRASH_OK` |
| one more round of the series (`merged-tree.jsonl`) | mini-B 49.49 / 49.14 / 49.54 s (off / off2 / on), mini-h2048 41.92 / 41.90 / 42.40, resnet50 21.20 / 21.21 / 21.41; outputs pass |

The 3-round table in section 3 is from the tree before the last merge, which brought in only patch 0186 (off by default).

The stand-in suites and the 140 files have no sm_100+ card, so they show that the switch changes nothing there. The guard itself is covered by its unit test (15 cases, a loader of its own
that loads, refuses, crashes or hangs) and by the card test.

## 6. What it does not cover, and what was not tested

- A cut that loads alone and crashes only together with what the process loaded before it, or when its kernel runs.
- Cuts without Mercury sections (sm_90 and older): not guarded.
- **Card memory:** a card with less than about 700 MiB free was not tried. By design a helper that cannot start its driver means no cuts in that run. That the helper takes the memory the program
  is about to need, for up to 3 s of a first run, is possible.
- A card in exclusive-process mode gives no helper, so no cuts. Not tried.
- Only driver 620.70.10 on one card. Not 615.78.08, the other driver known to crash, nor 620.85.02. No multi-GPU run.
- The 60 s limit for a hung load is tested with a stand-in loader only.
