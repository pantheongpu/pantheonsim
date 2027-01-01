# Round 33 part E (patch 0124): the all-card back-off from launch 1

Branch `r33-allback1` off origin/main 1683816d. New switch `VGPU_HOST_GPU_ALLBACK_RECORD`. It is **off by default** and read through
`r28_env`. It acts only while `VGPU_HOST_GPU_ALLBACK` (0119) and `VGPU_HOST_GPU_ALL` are on.

## 1. What and why

turbo/docs/allback-r32.md section 3: `ALL=1 ALLBACK=cpu` brings mini-B under ALL from 14.3 s to 9.16 s, but the defaults take 6.25 s. The gap is
the first ~480 launches. They run under ALL before 0119's rule (64 changes of side that cost) can act, and they pay the module loads, the card
images and the first pushes (prefill 3.75 s against 1.29 s).

0124 makes the decision from launch 1 with a record:

- When 0119 acts in a run, that run writes `allback-<key>.r33` (two lines of text) to the route table's directory (`VGPU_HOST_GPU_ROUTE_DIR`,
  else `$XDG_CACHE_HOME/pantheonsim/route` or `~/.cache/pantheonsim/route`; `off` or `0` means no record). The key is the command line
  (`r27::program_key`, a `--port` value left out, no data files), the simulated profile, the driver's version line, the first card's model line
  and the build.
- The next run of the same program reads it in `for_device`, right after `all_on` is read. That is before the router (`r27_init`) and before the
  first allocation. With a record, the run starts backed off:
  - `=1` (any value but `route`): 0119's own state from launch 1. With `ALLBACK=cpu` that is the CPU side (`r32allback_host`); with
    `ALLBACK=1` it is the size rules.
  - `=route`: ALL is set aside for this run and the defaults' router (0067 / route3) is made as if ALL were unset. Because
    `r32allback_done` is set, its card policy can never turn all-card on again.
- A run that started from the record writes none. The record stays until any part of the key changes.
- A program that never backs off writes no record and runs exactly as before. That covers every A10G row (no change of side,
  allback-r32 section 5) and the RTX with its own profile (section 3 below).
- Summary line (switch on, or LOG): `host_gpu_allback1: on= route= record= started= wrote= rec_at_launch=`.

Files:
- `turbo/files/include/vgpu/host_gpu_r33_allback1.hpp`: switch, record name and text, the rules. No driver.
- `turbo/files/src/runtime/host_gpu_r33_allback1_members.inc`: `r33allback1_start`, `r33allback1_note`, the summary.
- `turbo/patches/0124-allback1.patch`, which touches:
  - `host_gpu.cpp`: includes, the start call after `all_on`, the summary.
  - `host_gpu_r27_route_members.inc`: `r27_init` makes the router under ALL when `=route` started backed off.
  - `host_gpu_r32_allback_members.inc`: `r32allback_check` writes the record when it acts.
- Unit test `turbo/files/tests/unit/test_turbo_allback1_r33.cpp`, also added to both lists in `.github/workflows/turbo.yml`.
- README row for 0124.
- `scripts/r33-allback1/run.sh` (decide, final, own) and `verify_rec.sh`.

## 2. Decides (base build 1683816d, simulated a10g on the RTX)

Rig: g7e.4xlarge eu-west-2, RTX PRO 6000 Blackwell Server Edition, driver 620.70.10, CUDA 13.0, torch 2.14.1+cu130. Every number is the
median of 5 kept runs after 2 warm runs, with [min, max]. Script: scripts/r30-fold/ab.sh on vCPUs 0-7, every variant with its own route
directory. Data: `allback1-r33-data/decide/`.

The three proxies are what a run that starts backed off would do. Each has ALL unset and ALL's helpers (BIGCARD, MEMTRACK, MEMTRACK_USER, THIN,
WLOAD, ERGO2, ERGOCARD) set by hand:
- cpu1: `ROUTE=cpu`, the =cpu state.
- size1: `ROUTE=0`, the size rules (=1's state).
- rte1: the router (=route).

| row | dflt | dflt2 (A/A) | old (DEFAULTS=0) | allc (ALL + ALLBACK=cpu) | cpu1 | size1 | rte1 |
|---|---|---|---|---|---|---|---|
| mini-B whole s | 5.96 [5.93, 8.68] | 6.22 (+4.3%) | 6.34 (+6.4%) | 9.13 (+53.1%) | 6.36 (+6.7%) | 5.90 (-1.1%) | 5.96 (+0.0%) |
| mini-h2048 whole s | 3.52 [3.49, 3.59] | 3.48 (-1.0%) | 4.16 (+18.3%) | 6.68 (+89.9%) | 3.65 (+3.9%) | 3.73 (+6.1%) | 3.55 (+1.0%) |

Every proxy is within about 7% of the defaults, against +53% and +90% for allc. Decision: build it.

## 3. Final table (build e2923ac8 + this doc's scripts; simulated a10g on the RTX, then the RTX's own profile)

The setup is the same as section 2. Variants:
- recc: `ALL=1 ALLBACK=cpu ALLBACK_RECORD=1`.
- recb: `ALL=1 ALLBACK=1 ALLBACK_RECORD=1`.
- recr: `ALL=1 ALLBACK=cpu ALLBACK_RECORD=route`.

Each variant's route directory starts empty, so its first warm run is the cold run that writes the record. All 5 kept runs of every rec\* series
started from the record (`started=1`, 5/5 per row, from the jsonl counters).

The verify column is worst |logit diff| / largest logit against native, from the verify run of section 4 (record path). "ids" means the token
ids equal native's. Data: `allback1-r33-data/final/`, `own/`.

### Simulated a10g on the RTX

| row | variant | whole s | vs dflt | decode tok/s | prefill s | verify | ids |
|---|---|---|---|---|---|---|---|
| mini-B | native | 4.83 [4.74, 4.97] | -22.8% | 49.0 | 1.75 | 0 | yes |
| mini-B | dflt | 6.25 [5.94, 13.83] | 0 | 14.8 | 1.27 | 1.40e-3 | yes |
| mini-B | dflt2 (A/A) | 6.35 [6.25, 16.30] | +1.6% | 11.7 | 1.28 | **4.51e-2** | **no** |
| mini-B | old (DEFAULTS=0) | 6.35 [6.32, 6.87] | +1.5% | 14.7 | 1.56 | 1.40e-3 | yes |
| mini-B | allc | 9.40 [9.21, 21.60] | +50.2% | 11.7 | 3.76 | 1.05e-3 | yes |
| mini-B | **recc** | **6.37 [6.06, 6.45]** | +1.8% | 11.9 | 1.26 | 1.64e-3 | yes |
| mini-B | **recb** | **5.90 [5.81, 5.93]** | **-5.7%** | 15.1 | 1.18 | 1.40e-3 | yes |
| mini-B | **recr** | **5.97 [5.83, 6.43]** | **-4.6%** | 14.7 | 1.19 | 1.17e-3 | yes |
| mini-h2048 | native | 4.62 [4.55, 4.67] | +30.7% | 79.4 | 1.73 | 0 | yes |
| mini-h2048 | dflt | 3.53 [3.52, 3.84] | 0 | 31.2 | 0.52 | 7.58e-3 | yes |
| mini-h2048 | dflt2 (A/A) | 3.53 [3.51, 3.55] | -0.1% | 31.6 | 0.52 | 7.58e-3 | yes |
| mini-h2048 | old | 4.18 [4.11, 4.25] | +18.3% | 36.5 | 0.97 | 8.84e-3 | yes |
| mini-h2048 | allc | 11.34 [6.69, 21.40] | +220.8% | 28.6 | 7.79 | 8.52e-3 | yes |
| mini-h2048 | **recc** | **3.66 [3.55, 3.70]** | +3.5% | 30.3 | 0.52 | 8.84e-3 | yes |
| mini-h2048 | **recb** | **3.74 [3.73, 3.78]** | +5.8% | 35.3 | 0.55 | 7.58e-3 | yes |
| mini-h2048 | **recr** | **3.75 [3.56, 3.89]** | +6.2% | 33.0 | 0.55 | 7.58e-3 | yes |

A/A pair: mini-B whole run 1.6%; mini-h2048 0.1%. In the decides pass, allc on mini-h2048 was 6.68 s. Here it is 11.34 [6.69, 21.40]: 2 of the
5 kept runs paid a 14-21 s run (the repeated module finalization of cutfix-r32 section 7, part A's item). The rec\* rows avoid it because they
never load the ALL images.

Run totals (7 runs each, from an empty route directory; the cold run that writes the record included):

| row | dflt | allc | recc | recb | recr |
|---|---|---|---|---|---|
| mini-B | 51.4 | 85.0 (+65%) | 46.8 (-9%) | 52.9 (+3%) | 45.0 (-12%) |
| mini-h2048 | 36.0 | 78.8 (+119%) | 28.6 (-20%) | 35.4 (-2%) | 29.3 (-19%) |

Against allc (today's best ALL), the record cuts mini-B by 32-37% and mini-h2048 by 67-68% (median whole run), and brings both rows within
-6% to +6% of the defaults. mini-B is at or below the defaults with recb and recr. On mini-h2048 every mode is 3.5-6.2% above the defaults
(A/A 0.1%), which is close to the decides proxies (+3.9%, +6.1%, +1.0%). The record removes ALL's cost, but the state it lands in is not
the defaults' tuned router on this row.

Which state is best per row:
- recc (CPU side): decode 11.9 tok/s on mini-B, the CPU side's (cpu1 12.0).
- recb (size rules): best decode on both rows, and the best mini-B whole run.
- recr (router): its h2048 verify run gives the defaults' exact bits (sha f43832ac = dflt's), so it is the defaults' path.

### The RTX's own profile (rtx-pro-6000-server): the switch never acts

| row | variant | whole s | vs dflt | decode tok/s | verify | ids | allback |
|---|---|---|---|---|---|---|---|
| mini-B | dflt | 5.87 [5.85, 8.12] | 0 | 14.6 | 1.05e-3 | yes | |
| mini-B | allc | 5.68 [5.65, 5.93] | -3.2% | 33.7 | 1.40e-3 | yes | backed=0 |
| mini-B | recc | 5.67 [5.62, 5.97] | -3.3% | 33.6 | 1.40e-3 | yes | backed=0, no record, started=0 |
| mini-h2048 | dflt | 3.87 [3.73, 3.96] | 0 | 35.7 | 8.84e-3 | yes | |
| mini-h2048 | allc | 5.13 [5.08, 5.45] | +32.6% | 57.4 | 7.58e-3 | yes | backed=0 |
| mini-h2048 | recc | 5.13 [5.13, 5.20] | +32.7% | 57.0 | 7.58e-3 | yes | backed=0, no record, started=0 |

ALL has no change of side here, so 0119 never acts and no record is written. recc equals allc: the same verify bits (sha 4adee1ed on mini-B,
d42ad27f on h2048), and whole runs within 0.2%. ALL on mini-h2048 with the card's own profile is slower than the defaults for another
reason: the whole-image loads of cutfix-r32 (prefill 2.05 s against 0.75 s). That is not a back-off case, and 0124 leaves it alone.

## 4. Verify of the record path

scripts/r30-fold/verify.sh runs its own command line (`--dump <file>`), which is another record key. So in the final pass the rec\* verify runs
found no record and backed off in-run: recc and recr gave allc's exact bits. `scripts/r33-allback1/verify_rec.sh` copies each rec\* variant's
trained route directory and runs verify.sh twice. The first run writes the record for the verify command line, and the second starts from it
(`started=1`, `rec_at_launch=484` on mini-B and 390 on h2048, in `verify-rec/allback-lines-2.txt`). The table's verify column is that second
run. Every one has token ids equal to native's, and errors equal to the defaults' class (mini-B 1.2-1.6e-3, h2048 7.6-8.8e-3). recc's mini-B
bits equal the decides cpu1 proxy's (sha 80f307d4), and recr's h2048 bits equal dflt's (f43832ac).

Wrong ids in single verify runs, not caused by this patch:
- dflt2 on mini-B gives 4.51e-2 with other ids in the final pass, and dflt and dflt2 both did in the decides pass. This is the default router
  with a trained route directory on the a10g profile. It was reported to main and handed to part F.
- recb's in-run verify run (cold, no record: 0119's `=1` back-off) also gave 4.50e-2, which is allback-r32's allb case.
- recb from the record gives native ids (1.40e-3).

## 5. Proofs

Data: `allback1-r33-data/proofs/` (scripts/r30-fold/proofs.sh ab base, on the same rig after the timed passes).

- apply.sh rc=0; check.sh: turbo layer reproduces public resolved (615 files).
- Unit tests (the workflow's lists): turbo 126/126 (includes `test_turbo_allback1_r33`), host_gpu 11/11. CHECKS PASS.
- Stand-in suites: 16 ok, 0 failed.
- 140-file proof, base 1683816d against this branch: files=140 different=0 (switches unset), and files=140 different=0 with DEFAULTS=0.
- No stand-in step was added: the switch acts only after a real back-off on a card (refused kernels). The unit test covers the switch, the
  record and the rules, and the RTX runs show the path acting (`wrote=1` cold, then `started=1` in 5/5 kept runs per rec* series).

## 6. Recommendation

Keep `VGPU_HOST_GPU_ALLBACK_RECORD` off by default, as the round asks. It acts only under ALL with ALLBACK set, both of which are opt-in.

For ALL users on a cross-generation profile, set `ALLBACK=cpu ALLBACK_RECORD=1`. It keeps 0119's measured `=cpu` choice, and from the second
run it is within 2-4% of the defaults (against +50% and +90% for allc), with native ids. `=route` is the closest to the defaults' bits and is
the best mini-B whole-run total, but it hands the run to the router, whose trained-directory verify issue (section 4) part F owns. `ALLBACK=1`
with the record is the fastest on mini-B (-5.7%), but its cold run is 0119's slower `=1` back-off. If 0090 ever brings ALLBACK with ALL, bring
`ALLBACK_RECORD=1` with it. That needs the A10G timing that allback-r32 section 8 lists.

## 7. Not tested

- A10G timing (the switch cannot act there: no back-off, no record; counters as in allback-r32 section 5).
- Ollama, Qwen4 and Ergo rows under ALL with the record.
- Re-checking a stale record. A record is never re-tested while its key holds, so a program whose ALL would win after some change outside
  the key (a model file, new data) keeps starting backed off. The key leaves data files out because 0124 reads the record before a server's
  runner opens its model.
- Two programs that write the same key at once (the write is a temp file and rename, so the file stays whole, but the last write wins).
