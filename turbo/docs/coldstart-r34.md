# Round 34 part S (patch 0139): run 1 from empty caches

Branch `r34-coldstart` off `r34-pr` (d4c8350a6; merged with part K's `r34-secondrun2` 72eac533, then r34-pr f9782d27e (SAFEWARM on by default) and
5b82e58a0 (part K folded; 0139 regenerated on its 0132, the same changed lines)). Rig: g7e.4xlarge eu-north-1, NVIDIA RTX PRO 6000 Blackwell Server Edition (sm_120, 96 GB), driver 620.70.10, 16 vCPUs (pinned 0-15), CUDA 13.0,
torch 2.14.1+cu130, Ollama 0.21.0 (granite3.1-moe:1b) and 0.40.21 (llama3.1:8b, `OLLAMA_VULKAN=0 GGML_VK_VISIBLE_DEVICES=-1`). Simulated card:
`nvidia/rtx-pro-6000-server` on every row. Scripts: `scripts/r34-coldstart/` (`setup.sh`, `cs.sh` one run / a series / an ablation with every
per-user cache in one `XDG_CACHE_HOME`, `decide.sh`, `alt.sh`, `xproc.cpp` + `xproc.sh`, `ab.sh`, `abtable.py`, `table.py`, `vf.py`, `proofs.sh`).
Data: `docs/coldstart-r34-data/`.

## Summary

- **Where run 1's extra time goes** (13-15 s on the mini rows, 8 s on granite's first request): the cold plan sends the program's cuBLAS products to
  the card, and on sm_120 the driver finalizes each new cuBLAS kernel (8.7 s for a process's first product). The warm does it under the runtime's
  lock (WARMLOCK), so the program waits. llama3.1:8b's extra (3.2 s) is ggml's PTX JIT and the cold plan, not cuBLAS.
- **The change (0139, `VGPU_HOST_GPU_COLDSTART`)**: part K's helper replays those shapes in a separate idle-priority process; the driver's cache is
  shared, so the program's warm becomes a cache hit, and the program's calls do not wait under the lock.
- **Run 1**: mini-B 21.59 to 8.78 s (-59%), mini-h2048 17.76 to 4.63 s (-74%), granite first request 9.73 to 3.65 s (-62%), llama unchanged.
  The same text in every run (tie-aware verify: no BAD). SAFEWARM (now on in r34-pr) does not change run 1; COLDSTART pays on top of it, with
  WARMLOCK on or off.
- **But it moves the finalization, not removes it**: the first later run that uses those kernels pays 0.7-6 s. On mini-B that run is the default
  policy's trial, so the router records default as slow and settles on cpu: **+9% a run from run 5 on**. Runs 1-5 summed: mini-B -9.3%,
  mini-h2048 -46.7%, granite -33.5%, llama -0.1%.
- **Recommendation: off by default**; on where only first runs count. Turning it on by default needs a router fix (do not count a trial's held
  warm as that policy's time).

## 1. Where run 1's extra time goes (the decides pass, base d4c8350a6)

Every per-user cache in one directory: `XDG_CACHE_HOME=<dir>` holds the route directory (`pantheonsim/route`), the history
(`pantheonsim/host-gpu-history`, which the wrapper turns on, with the driver's cache `cuda-cache` in it: patch 0035), the SASS ok cache
(`pantheonsim/sass-ok`), turbo's `pantheonsim/jit`, and `triton`. A series is 4 runs in a row from an empty directory. Then, from the snapshot after
run 4, one part at a time is removed and the row run once (2 repetitions, medians). Rows: mini-B (`--prompt 128 --new 32`), mini-h2048
(`--prompt 64 --new 16`), granite3.1-moe:1b and llama3.1:8b (`scripts/r28-fold/fold_oll.py` from a fresh server, the first streamed request; its
`first_s` is the whole first request with the model's load).

| row | metric | run 1 | run 2 | run 3 | run 4 | trained (nothing removed) | all removed | driver cache only | route dir only | sass-ok only | hist / jit / triton | all but the driver cache |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mini-B | wall s | 21.25 | 6.26 | 6.86 | 14.42 (card trial) | 6.27 | 21.13 (+14.86) | 6.27 (+0.01) | 7.48 (+1.22) | 6.65 (+0.38) | +0.01 / +0.08 / +0.02 | 8.31 (+2.05) |
| mini-B | prefill s | 14.71 | 1.32 | 1.84 | 8.51 | 1.34 | 14.75 (+13.41) | 1.32 (-0.01) | 1.57 (+0.23) | 1.63 (+0.30) | ~0 | 1.92 (+0.58) |
| mini-h2048 | wall s | 17.48 | 31.76 (card trial) | 3.75 | 4.48 | 3.75 | 17.30 (+13.55) | 3.76 (+0.01) | 4.41 (+0.67) | 4.08 (+0.33) | +0.02 / +0.12 / 0 | 4.84 (+1.09) |
| mini-h2048 | prefill s | 13.79 | 27.83 | 0.74 | 1.32 | 0.74 | 13.82 (+13.08) | 0.74 | 1.26 (+0.51) | 1.04 (+0.29) | ~0 | 1.56 (+0.82) |
| granite | first request s | 9.78 | 1.97 | 1.77 | 2.41 | 1.52 | 9.61 (+8.09) | 8.93 (+7.41) | 2.41 (+0.89) | 1.51 | ~0 | 2.40 (+0.88) |
| granite | wall s | 16.13 | 5.15 | 4.93 | 5.54 | 4.65 | 15.92 (+11.27) | 15.25 (+10.60) | 5.60 (+0.95) | 4.64 | ~0 | 5.61 (+0.95) |
| llama3.1:8b | first request s | 6.63 | 4.22 | 3.18 | 3.20 | 3.20 | 6.41 (+3.21) | 5.39 (+2.19) | 4.40 (+1.21) | 3.19 | ~0 | 4.24 (+1.04) |
| llama3.1:8b | wall s | 14.39 | 8.14 | 7.08 | 7.09 | 7.10 | 14.17 (+7.07) | 13.15 (+6.05) | 8.36 (+1.26) | 7.09 | ~0 | 8.27 (+1.17) |

On the mini rows the driver cache alone costs nothing (the trained plan never uses what is missing), yet with every other part present and the driver
cache gone the cost is the whole 13-15 s: it is the **cold plan's card cuBLAS**. The cold plan runs the default policy, which sends the program's cuBLAS
products to the card; patch 0061 warms each new shape on a thread of its own, and on sm_120 the driver finalizes the kernel cuBLAS picks from its
Mercury sections (8.7 s for the first product of a process, about 70 ms a shape after it: section 2). Under WARMLOCK (0125) the warm holds the
runtime's lock while it enqueues, so the program's card work waits: mini-B 193 warms, `warm_s` 13.7 s, prefill 14.7 s against 1.3 s trained.

Run 1 from empty caches under one switch (`alt.sh`, 2 repetitions on the mini rows, 1 on Ollama; seconds):

| row | metric | base | WARMLOCK=0 | LIBS_WARM=0 | LIBS=0 | ROUTE=cpu | ROUTE=default | DEFAULTS=0 |
|---|---|---|---|---|---|---|---|---|
| mini-B | wall | 21.03, 20.65 | 13.32, 13.37 | 20.98, 20.45 | 7.76, 7.71 | 6.80, 6.76 | 19.88, 19.96 | 20.61, 21.17 |
| mini-B | prefill | 14.67 | 1.54-1.57 | 14.57-14.66 | 1.46 | 1.67 | 14.69-14.76 | 14.76-14.80 |
| mini-h2048 | wall | 17.45, 17.38 | 12.71, 12.62 | 17.27, 16.90 | 4.30, 4.33 | 4.24, 4.18 | 17.05, 17.01 | 17.35, 17.35 |
| granite | first request | 9.62 | 3.41 | 9.57 | 3.44 | 23.9 | 9.70 | 41.3 |
| llama3.1:8b | first request | 6.42 | 6.44 | 6.39 | 6.41 | 185 (CPU) | 6.44 | 83.6 |

- WARMLOCK=0 gives the prefill back but not the run: the finalizations still run in the process (warm_s 10.5 s) and the exit waits for the one in
  flight. LIBS_WARM=0 finalizes in the call itself. Without the card cuBLAS (LIBS=0) run 1 is within 1.5 s (mini-B) and 0.55 s (mini-h2048) of the
  trained run.
- granite's first request: 6.2 of its 8.1 s extra are the card cuBLAS; the rest is ggml's own modules and the cold plan.
- llama3.1:8b (Ollama 0.40) does not warm the card cuBLAS at all (LIBS=0 changes nothing). Its extra is ggml's PTX, JIT-compiled by the driver into
  the same cache (+2.2 s on the first request), and the cold plan (+1.2 s: no LOAD record, `load_s` +1.0 s). 0139 does not change it.
- Cold-plan exploration (route dir alone) costs 0.7-1.2 s on every row and sass-ok 0.3-0.4 s on the mini rows; both are smaller than the card cuBLAS.

## 2. Can another process fill the cache for a process that is running? (`xproc.cpp`)

| step | first cuBLAS bf16 product (1024^3) |
|---|---|
| a process, empty cache | 8.71 s |
| the same, cache filled by the run before | 0.33 s |
| process A made its context and handle, waited; process B ran the product (8.65 s); then A's product | **0.33 s** |

(128 x 4096 x 2048: 8.67 s cold, 0.33 s warm.) A running process reads entries another process wrote after it started, so the finalization can be
done outside the program and outside its lock.

## 3. The change (patch 0139, `VGPU_HOST_GPU_COLDSTART`)

Files: `turbo/files/include/vgpu/host_gpu_r34_coldstart.hpp` (pure parts), `turbo/files/src/runtime/host_gpu_r34_coldstart_members.inc` (Runtime::Impl
members), `turbo/patches/0139-coldstart.patch` (host_gpu.cpp: two includes; host_gpu_r26_libs_members.inc: one call in `lib_warm_loop`, the summary
not waiting for a helper in flight, the summary line), unit test `turbo/files/tests/unit/test_turbo_coldstart_r34.cpp` (found by CI's selection).

- Before the warm thread warms a job (`lib_warm_loop`), the shapes of that job and of the jobs queued behind it (at most 64) are written as part K's
  records (`r34sr::lib_record`). Those that neither this process has met nor the history marks done (`<history>/secondrun/done/L<hash>`, part K's
  marks, shared with SECONDRUN) are replayed by part K's `vgpu __turbo-secondrun-lib` in a fresh process: its own primary context, the same
  libraries, workspace and math mode. The warm thread waits for it with no lock held; the shape's calls go the old way meanwhile, as they already did
  while a shape warms. Then the warm runs as before, now a cache hit, and the shapes are marked done, so a later run starts no helper for them.
- The helper runs at nice 19 and SCHED_IDLE (`VGPU_HOST_GPU_COLDSTART_IDLE`, default on), capped at 120 s (`_CAP_S`). It is not started with under
  2 GiB of free card memory (`_MIN_FREE_MIB`; the helper takes about 0.6 GiB), without turbo's own driver cache, or without the CLI.
- A helper still working when the program exits is killed (`VGPU_HOST_GPU_COLDSTART_EXIT=kill`, the default; `leave` lets it finish, filling the
  cache for the next run while that run starts), and the warm thread then warms nothing more (without that, the killed helper's shape was finalized
  in the process, which the exit waits for: run 1 was 14.8 s instead of 8.3 s on mini-B). Its shapes stay unmarked, so a later run replays them. The
  summary no longer waits for a warm whose helper is in flight.
- The program's calls, the warm, its lock and the card's bits are unchanged: the helper only fills the driver's cache, and its products are thrown
  away. It works the same with WARMLOCK on or off.
- Line: `host_gpu_coldstart: on= in_flight= helpers= sent= shapes= already= failed= killed= low_mem= last_rc= helper_s= why=`.

## 4. A/B

Every cell: series of runs from an empty `XDG_CACHE_HOME` (`ab.sh`, `cs.sh series`, variants in rotated order, one untimed series per row first),
medians over the repetitions with [min, max]; "sum" rows sum each repetition's runs, then take the median. Base = r34-pr f9782d27e (SAFEWARM on).
`aak` = this branch with `VGPU_HOST_GPU_COLDSTART=0` (the A/A), `csk` = `=1`. Build c421325e5 (EXIT=kill and the exit fix; the code of the head).
mini rows: wall s and prefill s, tie-aware verify (part H's `tieverify.py`: bad = a divergence where native's gap > 4 ulps or any earlier step
> 8 ulps off); Ollama rows: first request s and wall s (text hash only). Full tables: `docs/coldstart-r34-data/ab-kill.md`, `ab-long.md`,
`ab-leave.md`.

### 4.1 Runs 1-5, 5 repetitions (llama 3), wall s (Ollama: first request s)

| row | variant | run 1 | run 2 | run 3 | run 4 | run 5 | runs 1-5 |
|---|---|---|---|---|---|---|---|
| mini-B | base | 21.59 [20.83, 21.92] | 6.48 [5.89, 6.50] | 6.46 [6.42, 12.13] | 12.10 [7.00, 13.04] | 6.98 [5.97, 7.04] | 53.92 [51.82, 54.65] |
| mini-B | A/A | 21.47 (-0.5%) | 6.46 (-0.2%) | 6.48 (+0.4%) | 11.99 (-0.9%) | 6.97 (-0.1%) | 53.59 (-0.6%) |
| mini-B | COLDSTART | **8.78** [8.25, 9.53] (-59.3%) | 6.72 [6.41, 7.07] (+3.8%) | 12.47 [12.42, 13.95] (+93%) | 14.08 [13.97, 14.78] (+16%) | 6.47 [6.39, 6.52] (-7.3%) | **48.89** [48.49, 50.44] (-9.3%) |
| mini-h2048 | base | 17.76 [17.28, 17.80] | 32.17 [32.09, 32.32] | 3.91 [3.82, 3.95] | 4.60 [4.55, 5.15] | 3.87 [3.85, 3.93] | 62.33 [62.22, 62.68] |
| mini-h2048 | A/A | 17.69 (-0.4%) | 32.17 (-0.0%) | 3.83 (-2.1%) | 5.01 (+8.8%) | 3.84 (-0.9%) | 62.28 (-0.1%) |
| mini-h2048 | COLDSTART | **4.63** [4.60, 4.67] (-74%) | 12.37 [12.28, 12.53] (-62%) | 3.84 (-1.8%) | 8.32 [8.27, 9.88] (+81%) | 3.82 (-1.2%) | **33.22** [32.83, 34.54] (-46.7%) |
| granite (first request) | base | 9.73 [9.59, 9.89] | 1.65 | 1.19 | 1.96 | 1.19 | 15.71 [15.55, 15.93] |
| granite (first request) | A/A | 9.64 (-0.9%) | 1.64 (-0.4%) | 1.20 (+0.5%) | 1.95 (-0.3%) | 1.19 (0.0%) | 15.61 (-0.6%) |
| granite (first request) | COLDSTART | **3.65** [3.58, 3.70] (-62%) | 2.39 [1.65, 2.44] (+45%) | 1.19 (-0.1%) | 1.96 (+0.2%) | 1.20 (+0.6%) | **10.44** [9.64, 10.53] (-33.5%) |
| granite (wall) | base / COLDSTART | 16.04 / 10.04 (-37%) | 4.85 / 5.58 (+15%) | 4.33 / 4.31 | 5.10 / 5.07 | 4.32 / 4.32 | 34.60 / 29.46 (-14.9%) |
| llama3.1:8b (first request) | base | 6.40 | 4.22 | 3.19 | 3.19 | 3.21 | 20.23 [20.20, 20.24] |
| llama3.1:8b (first request) | A/A / COLDSTART | 6.42 / 6.41 | 4.23 / 4.22 | 3.19 / 3.19 | 3.19 / 3.19 | 3.19 / 3.19 | 20.20 (-0.1%) / 20.21 (-0.1%) |

Plans (route2): mini-B cold, steady (cpu), trial default, trial card, trial or choice; mini-h2048 cold, trial card, trial cpu, trial card, choice
cpu; the same in both arms. Text: every mini-B run 848eca64 or the step-12 near-tie 8aa317c7 (tie-aware verify: ok or tie in every cell, **no
BAD**; worst error 4.5e-2 on the tie runs only, 1.6e-3 otherwise), every mini-h2048 run 520f9001 (ok, worst 1.0e-2 as base), granite ba4dd234 and
llama 06b398c7 in every run of every arm.

### 4.2 The deferred finalization, per row

COLDSTART does not remove the finalization: it moves it out of run 1 to the first later run that sends those shapes to the card (there the warm is
held by SAFEWARM until the helpers are done; `warm_s`/`held_s`), as main asked to report:

| row | run 1 saved | where it lands (median, against base's same run) | net, runs 1-5 |
|---|---|---|---|
| mini-B | -12.81 s | run 3 (trial default) +6.01 s (warm_s 3.2-6 s, helpers 4 x 61 shapes); run 4 (trial card, ref now cpu) +1.98 s | -5.02 s (-9.3%) |
| mini-h2048 | -13.13 s | run 4 (trial card) +3.72 s (warm/held 3.5 s, 2 helpers, 87 shapes); run 2's card trial is 19.8 s *faster* | -29.11 s (-46.7%) |
| granite | -6.08 s (first request) | run 2 +0.74 s (first request) | -5.26 s (-33.5%) |
| llama3.1:8b | 0 | none (no card cuBLAS warm) | -0.02 s (-0.1%) |

With EXIT=kill the helper of run 1 is killed at exit (its first module, about 8.7 s of finalization, is longer than run 1), so the later run pays
it again; with `leave` (section 4.4) it finishes after run 1 and mini-B's run 3 pays 3.4 s instead of 6.0 s.

### 4.3 After the router settles: 9 runs, 3 repetitions (`ab-long.md`)

| row | variant | run 1 | runs 6-9 each (plan) | runs 6-9 | runs 1-9 |
|---|---|---|---|---|---|
| mini-B | base | 21.22 | 5.82-5.86 (choice **default**) | 23.35 [23.30, 23.54] | 77.06 |
| mini-B | COLDSTART | 8.57 | 6.36 (choice **cpu**) | 25.45 [25.38, 25.79] (**+9.0%**) | 73.73 (-4.3%) |
| mini-h2048 | base | 17.20 | 3.78-3.81 (choice cpu) | 15.21 | 76.59 |
| mini-h2048 | COLDSTART | 4.60 | 3.78-3.80 (choice cpu) | 15.18 (-0.1%) | 48.12 (-37.2%) |

**mini-B settles on a slower policy.** The deferred finalization lands in run 3, the trial of the default policy, so route2 records default at
11.84 s wall (base 5.42 s over 4 runs) and route3 default steady 3.92 s (base 2.88 s); the router then picks cpu (6.17 s) for good, 0.5 s (+9%) a
run slower than default. mini-h2048 settles on cpu in both arms (its deferred run is a card trial; card is not chosen either way), granite and
llama are equal from run 3 on.

### 4.4 Earlier builds (mini-B, 5 repetitions; `ab-leave.md`, base r34-pr f9782d27e)

Build 551aa4b69 (EXIT behaviour `leave`, the only behaviour then): SAFEWARM and WARMLOCK.

| variant | run 1 | run 2 | run 3 | run 4 | run 5 | runs 1-3 | runs 1-5 |
|---|---|---|---|---|---|---|---|
| base (SAFEWARM on) | 21.30 [20.95, 21.57] | 6.54 | 6.47 | 12.94 | 7.02 | 34.55 | 54.01 |
| A/A | 21.61 (+1.4%) | 6.55 (+0.2%) | 6.45 (-0.4%) | 12.26 (-5.3%) | 7.00 (-0.2%) | 34.62 (+0.2%) | 54.12 (+0.2%) |
| COLDSTART | **8.29** [8.18, 8.78] (-61.1%) | 6.78 (+3.8%) | 9.89 (+52.9%) | 13.86 (+7.1%) | 6.40 (-8.8%) | 25.17 (-27.2%) | 45.37 (-16.0%) |
| COLDSTART, WARMLOCK=0 | 9.33 [8.19, 9.61] (-56.2%) | 6.80 (+4.1%) | 9.91 (+53.2%) | 14.05 (+8.5%) | 6.53 (-6.9%) | 26.00 (-24.8%) | 46.58 (-13.8%) |
| base, SAFEWARM=0 | 21.25 (-0.2%) | 6.40 (-2.1%) | 7.35 (+13.6%) | 13.79 (+6.5%) | 6.39 (-9.0%) | 35.44 (+2.6%) | |
| COLDSTART, SAFEWARM=0 | 8.16 (-61.7%) | 6.87 (+5.2%) | 7.39 (+14.2%) | 14.04 (+8.4%) | 7.57 (+7.9%) | 22.33 (-35.4%) | |
| DEFAULTS=0 | 21.26 (-0.2%) | 70.56 | 6.88 | 6.84 | 6.83 | 98.46 | |

- SAFEWARM does not change run 1 (21.30 against 21.25 with it off): its gain is in later runs' warm. COLDSTART still cuts run 1 by 61% on top
  of it, with WARMLOCK on (8.29 s) or off (9.33 s).
- With `leave`, the helper of run 1 finishes after the program and mini-B's deferred cost is smaller (run 3 +3.4 s); EXIT=kill (4.1) makes it
  +6.0 s. Run 2 is +3.8% in both builds (section 4.5).
- Build da433a229 (kill, before the exit fix): run 1 14.78 s (the killed helper's shape finalized in the process at exit): fixed in c421325e5
  (`kill1/` in the data).

### 4.5 mini-B run 2 (+3.8%): not explained

Run 2 (the steady plan, policy cpu: no card work at all, the same plan and the same work counters in both arms) is slower with COLDSTART in three
measurements: +3.8% (leave build, 5 reps), +3.8% (kill build, 5 reps: 6.72 [6.41, 7.07] against 6.48 [5.89, 6.50]), +1.3% (long, 3 reps). Its CPU
`busy_s` is 0.2-0.6 s higher. It is not the helper: with EXIT=kill no helper process is left after run 1 (checked with `ps` and `nvidia-smi` right
after a COLDSTART run 1: nothing running, the card idle at 277 MHz). The one difference in run 2's lines is the record run 1 left (route2
`lib_cells=1` against 14: run 1's cuBLAS calls went the old way while their shapes were with a helper). The same run is +1.3% to -2.1% on the
other rows' run 2 or 3 when it has no deferred work (mini-h2048 run 3, granite runs 3-5, llama all runs).

## 5. Proofs

c421325e5's tree (`kill` on the rig, the build the A/B timed) against base f9782d27e:

- `turbo/tools/apply.sh`: rc 0. `turbo/tools/check.sh`: "turbo layer reproduces public resolved (615 files checked)". `scripts/ci/turbo-lint.sh`:
  ok (106 patches apply, 12 stand-in suites listed).
- Unit tests, `scripts/ci/turbo-unit-tests.py test` (CI's selection): **154/154 passed**, `test_turbo_coldstart_r34` among them (0.54 s). (The
  script's `build` step builds only what ctest names a command for, and ctest names none for a test whose executable is not built yet, so on a
  fresh build it reported `test_turbo_ptx_hybrid_jit: runs /nonexistent` and built nothing; base f9782d27e does the same. I built the test targets
  first, then ran the script. Reported to main; not my code.)
- Stand-in suites (`scripts/ci/standin-suites.sh`, 3 at a time): 16 ok, `amd-stub` FAIL once ("rtorn read a torn record", part R's AMD route
  test; 0139 is not on the AMD path). Alone it passes 2/2 on this tree and 2/2 on base: a flake under load.
- 140-file proof (`scripts/r28-libs2/prove.sh`, base against this tree): unset: files=140 different=0; `VGPU_HOST_GPU_DEFAULTS=0`: 140, 0
  different; `VGPU_HOST_GPU_COLDSTART=1` (both sides; base does not read it): 140, 0 different. All rc 0.
- **After merging r34-pr fb3d88b30** (parts Q, T, U; 0139's two includes moved clear of 0140's and 0141's context, the same changed lines), the
  head's tree built on the rig: unit tests **157/157**; stand-in suites **17 ok, 0 failed** (amd-stub ok); 140-file proof unset: 140, 0
  different; `VGPU_HOST_GPU_COLDSTART=1`: 140, 0 different; a mini-B COLDSTART series: run 1 8.33 s, run 2 6.43 s, text 848eca64. The timed A/B
  above is on c421325e5 (the same 0139 code; the merge added only other parts' patches, which are off or unrelated on these rows).
- Step 0 on base d4c8350a6 (before the merges): 136/136 turbo and 11/11 host_gpu unit tests, stand-ins multi, stub, graph, alt, vmm, warm_exit,
  r28_libs2, r28_settle, r28_torchk, fusion all PASS.

## 6. Recommendation

Main's rule for COLDSTART: (a) runs 1-5 summed better, (b) steady runs after the router settles not worse by >1%, (c) no run worse by >1% that
the deferred finalization does not explain; all four rows.

| row | (a) runs 1-5 | (b) settled runs | (c) other runs | verdict |
|---|---|---|---|---|
| mini-B | -9.3% | **+9.0%** (runs 6-9: settles on cpu, base on default) | run 2 +3.8% (4.5) | **fails (b), (c)** |
| mini-h2048 | -46.7% | -0.1% (runs 6-9) | none | meets |
| granite | -33.5% (first request), -14.9% (wall) | runs 3-5 within 0.6% | none | meets |
| llama3.1:8b | -0.1% | within 0.6% | none | meets (no effect) |

**Recommended default: off** (`VGPU_HOST_GPU_COLDSTART` stays out of 0090's list). It is a large run-1 gain where the cold plan's card cuBLAS is
the cost (mini-B -59%, mini-h2048 -74%, granite first request -62%) and leaves the text the same, so it is worth setting where only first runs
count (CI jobs, fresh machines, one-shot programs). It should not be on by default while the deferred finalization can land in a router trial:
the trial then measures the finalization, not the policy. The fix belongs to the router and is not in this part: a trial whose warm was held for
helpers (`held_s`, the coldstart line's `helper_s`) should not count as that policy's sample (rerun the trial, or subtract the held time). With
that, mini-B should settle as base does; then the default can be re-measured.

## Not tested

- The router-side fix above (not this part's code).
- Rows other than the four; other cards (only the RTX PRO 6000, sm_120; on cards without Mercury finalization the first-product cost is smaller,
  so the gain is too); AMD (0139 is NVIDIA only).
- COLDSTART together with SECONDRUN (part K) on: they share the done marks; not measured together.
- `VGPU_HOST_GPU_COLDSTART_EXIT=leave` on mini-h2048, granite and llama (leave was measured on mini-B only, section 4.4), and the leave build's long
  series.
- Low card memory (the 2 GiB gate) and the 120 s cap were tested by the unit test only, not on a full card.
- mini-B run 2's +3.8% (4.5) is not explained.
