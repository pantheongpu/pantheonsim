# Round 29: the fold (PR #28 head + round 29 parts A-F and H, 0090 defaults last)

> **Raw logs removed (2026-12-18, round 34 cleanup).** The `*.log`, `*.out` and `*.err` files this page cites were deleted from the repository; the tables' data (`.tsv`, `.jsonl`, `.csv`, `.json`, `.md`, proof `.diff`/`.counters` files) stays. The logs remain in git history at commit `d4c8350a6` (`git show d4c8350a6:<path>`, or `git checkout d4c8350a6 -- <dir>`).

Branch `r29-fold`. The tree is the PR #28 head (`origin/r28-pr` a88a6bf6: main + rounds 27/28 + stmatrix 0070; the same tree as `r29-stmatrix`
f9d17955) with the finished round 29 parts merged in. Later it also took `origin/r28-pr` b4cb7cb9 and 2afb2d33 (CI only) and `origin/ci-turbo`
0cba0d48 (a fast-forward). No pull request was opened from here. Scripts: `scripts/r29-fold/`. Data: `docs/fold-r29-data/`. Every number below
was measured; no number is compared with one from another rig or round.

## 1. The stack

| patch | part | branch | switch | default in the fold |
|---|---|---|---|---|
| engine/ | enginepull | r29-enginepull e0ee10a7 (engine/ at public 4321d945, 8 patches refreshed) | `VGPU_PTX_EXACT` | `0` under turbo when unset (commit 2b664aea, in 0090) |
| 0090 | timing | r29-timing cb7a15a2 (56c29a4a: LEAN on) + the fold's defaults (section 3) | `VGPU_HOST_GPU_DEFAULTS` | on (`=0` restores the old defaults) |
| 0091 | router3 | r29-router3 069254d9 | `VGPU_HOST_GPU_ROUTE3`; 0067 sub-switch `VGPU_HOST_GPU_ROUTE_GATEBOUND` | ROUTE3 off; GATEBOUND on |
| 0092 | qwen4prefill | r29-qwen4prefill 109cf293 | `VGPU_HOST_GPU_PREFILL4`, `VGPU_HOST_GPU_VERIFY_NARROW` | PREFILL4 on; VERIFY_NARROW on whenever VERIFY is set |
| 0093 | thin | r29-thin 53c09169 | `VGPU_HOST_GPU_THIN` | on with `ALL` only (section 5) |
| 0094 | ergo2 | r29-ergo2 209219c0 | `VGPU_HOST_GPU_ERGO2` | on with `ALL`, and under router3's card policy |
| 0095 | start | r29-start 4eeaa349 | `VGPU_HOST_GPU_START` | on |

r29-multi3 (part G) is not included.

How the stack was built (`scripts/r29-fold/restack.sh`, `sources.txt`; git and text only): one chain per source rev, one commit per patch
(`git apply --cached`). Each patch is cherry-picked onto the pulled engine plus the merged overlay (3-way, rerere in `scripts/r29-fold/rr-cache`).
A patch is written out again only when its original text no longer applies. `sources.txt` can take a 0090 line of the form `<rev> delta <base-rev>`;
that is how the timing part's change to 0090 is carried over r28-fold-ergo.

There was one conflict: 0094 against 0092/0093, where both sides added includes, members and a stub step. Both were kept. 0093 and 0094 were
written out again (context only); every other patch applies as written. `apply.sh` on the result gives the restacked tree file for file. `check.sh`
passes (615 files) on every head pushed, the last being 0cba0d48.

## 2. The fold's own changes

- `host_gpu_r28_defaults.hpp` (0090):
  - `kR28DefaultOn` gains ROUTE_GATEBOUND, PREFILL4 and START (LEAN came from timing).
  - New table `kR29DefaultWith`: a switch that is on when unset, but only while another switch is on. Entries: VERIFY_NARROW with VERIFY;
    ERGOCARD, ERGO2 and THIN with ALL.
  - A value that is set always wins. `VGPU_HOST_GPU_DEFAULTS=0` turns both lists off.
- The new switches are read through `r28_env`:
  - prefill4 (cublas and members), verify_narrow, gatebound (route members), start, thin, ergocard.
  - ERGO2: `r29ergo2_wanted()` / `r29ergo2_asked()` in `host_gpu_r29_ergo2.hpp`. These replace a per-call getenv in 0094's cublas line.
- 0090's `launch_env.cpp` hunk: `VGPU_PTX_EXACT=0` applies only while the defaults are on.
- 0095: `test_turbo_start_r29_off` (`START=0`) is registered instead of `_on`. Public `test_sass_ok_cache` is pinned to `START=0`.
- 0092 fix (8768cef3): kTrsm library calls now wait for the driver start, as force and verify calls do. The libs2 stand-in, step 7, failed
  when trsm arrived while the driver was still starting (start_host=3, started=0), because `libs_load` never ran. Measured on the L4 with a repro:
  12 of 20 runs failed before the fix, 0 of 20 after; the full suite passed 3 of 3.
- Unit tests:
  - `test_turbo_defaults_r28`: list checks, plus the new test `the_switches_on_alongside_another` (it covers ERGOCARD).
  - `test_turbo_r29_ergo2`: `r29ergo2_wanted` cases.
  - `test_turbo_start_r29`: uses `r28_env`.
- `turbo/README.md`: rows 0090-0095. `.github/workflows/turbo.yml`: the test lists are the union of both sides.

## 3. Defaults (nothing set)

- On: everything 0090 already turned on, plus LEAN, ROUTE_GATEBOUND, PREFILL4 and START. `VGPU_PTX_EXACT=0` under turbo.
- On while another switch is on:
  - VERIFY_NARROW while VERIFY is on.
  - ERGO2, ERGOCARD and THIN while ALL is on.
  - ERGO2 also under router3's card policy, which already implies ERGOCARD.
- Off: ROUTE3, BIGCARD, MULTI2, MEMTRACK, PREFILL120.
- BIGCARD+MEMTRACK+MEMTRACK_USER under ALL: section 6.

## 4. Proofs

A10G g5.2xlarge (us-east-1), CUDA 13.0, build of 988c074e (`scripts/r29-fold/proofs.sh`; data in `docs/fold-r29-data/proofs-a10g-988c074e/`):

- apply.sh rc=0; check.sh: "turbo layer reproduces public resolved (615 files checked)".
- Turbo unit list: 109/109 pass. host_gpu unit list: 11/11 pass.
- Extra unit tests: 6/6 pass (test_turbo_defaults_r28, test_turbo_r29_ergo2, test_turbo_start_r29, test_turbo_start_r29_off,
  test_sass_ok_cache, test_pick_cubin).
- Stand-in suites: 9/10 pass. `r28_libs2_stub` failed step 7 (marked=0), the start race fixed in 8768cef3 (section 2). The same suite on the
  RTX PRO 6000, same build: 3/3 pass.
- 140-file proof, r28pr (a88a6bf6 build) against the fold: files=140, different=0, empty=0, rc_nonzero 0/0, only_in_fold=0.

Final head 0cba0d48, built on the same A10G after the A/B (`proofs.sh final r28pr`; data in `docs/fold-r29-data/proofs-a10g-0cba0d48/`):

- apply.sh rc=0; check.sh: 615 files.
- Turbo unit list: 109/109 pass. host_gpu unit list: 11/11 pass. Extra unit tests: 6/6 pass.
- Stand-in suites: **10/10 pass** ("CHECKS final: PASS"; libs2 included).
- 140-file proof, r28pr against final: files=140, different=0, empty=0, rc_nonzero 0/0, only_in_final=0.

## 5. Defaults A/B on the A10G

`scripts/r29-fold/ab.sh` + `table.py`, A10G g5.2xlarge, vCPUs 0-7, simulated `nvidia/a10g`, `OLLAMA_VULKAN=0 GGML_VK_VISIBLE_DEVICES=-1`.
Each row has 2 warm rounds and 5 kept rounds, all recorded. The variants alternate inside each round, and every variant has its own route
directory. The build is 988c074e for both the fold and `r28` (r28pr a88a6bf6 build).

Variants:
- `native`: the real card.
- `r28`: the PR #28 head, its defaults.
- `r29` / `r29b`: the fold's defaults, twice (an A/A pair).
- `old`: `VGPU_HOST_GPU_DEFAULTS=0`, plus `GGML_CUDA_DISABLE_FUSION=1` on the Ollama 0.21 rows.
- `thin`: THIN=1 on top of the defaults.
- `all`: ALL=1.
- `allx`: ALL + BIGCARD + MEMTRACK + MEMTRACK_USER.

Rows: granite3.1-moe:1b, smollm2:135m (Ollama 0.21), qwen3.5:4b (Ollama 0.40), mini-B, mini-h2048 (torch), ResNet-50 (decide.py, route off).
Every round of every variant, and the change against r29, is in `docs/fold-r29-data/a10g-ab/table.md`.

Medians of the 5 kept rounds:

| row | metric | native | r28 | r29 | r29b | old | thin | all | allx |
|---|---|---|---|---|---|---|---|---|---|
| granite | whole run, s | 4.85 | 6.29 | 6.30 | 6.25 | 10.70 | 6.03 | 6.04 | 6.04 |
| granite | decode, tok/s | 414.58 | 328.20 | 343.08 | 343.10 | 158.65 | 355.50 | 354.51 | 357.95 |
| granite | prefill, tok/s | 14562.91 | 6807.45 | 6909.43 | 6978.57 | 3203.72 | 8176.47 | 8192.46 | 8269.39 |
| smollm2-135m | whole run, s | 3.84 | 4.66 | 4.40 | 4.42 | 7.43 | 4.37 | 4.37 | 4.33 |
| smollm2-135m | decode, tok/s | 630.31 | 490.65 | 510.76 | 512.02 | 313.93 | 527.10 | 527.68 | 529.28 |
| smollm2-135m | prefill, tok/s | 31676.27 | 12325.73 | 12567.82 | 12566.56 | 3974.06 | 13424.10 | 13574.28 | 13687.58 |
| qwen35-4b | whole run, s | 12.14 | 14.68 | 14.65 | 14.84 | 24.03 | 14.02 | 13.21 | 13.20 |
| qwen35-4b | decode, tok/s | 98.26 | 82.01 | 83.45 | 83.56 | 75.31 | 90.17 | 91.01 | 91.04 |
| qwen35-4b | prefill, tok/s | 2460.06 | 1384.99 | 1388.30 | 1386.06 | 674.76 | 1609.73 | 1624.10 | 1626.24 |
| mini-B | whole run, s | 5.96 | 8.17 | 7.40 | 7.95 | 9.16 | 7.85 | 7.30 | 7.07 |
| mini-B | decode, tok/s | 27.16 | 11.76 | 14.38 | 12.35 | 8.84 | 12.52 | 14.97 | 16.44 |
| mini-B | prefill, s | 0.59 | 1.06 | 0.94 | 0.95 | 1.14 | 0.94 | 0.93 | 0.93 |
| mini-h2048 | whole run, s | 5.46 | 6.40 | 6.06 | 6.07 | 5.78 | 6.10 | 6.02 | 5.94 |
| mini-h2048 | decode, tok/s | 51.01 | 20.72 | 25.88 | 25.85 | 21.75 | 25.67 | 25.93 | 30.61 |
| mini-h2048 | prefill, s | 0.52 | 1.07 | 0.90 | 0.90 | 0.95 | 0.89 | 0.90 | 0.89 |
| resnet50 | median call, ms | 10.89 | 19.57 | 19.31 | 19.43 | 628.58 | 19.32 | 19.44 | 18.73 |
| resnet50 | whole run, s | 2.51 | 2.66 | 2.63 | 2.63 | 6.13 | 2.65 | 2.63 | 2.64 |

Texts:
- Every variant gave the same text in every kept round on granite, smollm2, qwen35-4b and ResNet. The exception is r29b on granite: 2 distinct
  texts, one of them r29's.
- On the Ollama rows, every turbo variant's text equals r29's; `old` differs on granite.
- The mini rows vary from run to run on every turbo variant (1 to 5 distinct logits), as in round 28.

What the A/B says:
- r29 against r28: the same or faster on every row.
  - Whole run: granite +0.2%, smollm2 -5.6%, qwen35-4b -0.2%, mini-B -9.4%, mini-h2048 -5.3%, ResNet -1.1%.
  - Decode: granite +4.5%, smollm2 +4.1%, qwen35-4b +1.8%, mini-B +22%, mini-h2048 +25%.
- THIN under plain defaults (`thin` against `r29`) is not "never worse than 1%":
  - mini-B: whole run +6.1%, decode -12.9%.
  - mini-h2048: whole run +0.7%. ResNet whole run +0.6%.
  - The other rows are faster.
  - The A/A pair on mini-B is just as far apart (r29b: +7.4% whole, -14.1% decode). This row is bimodal on this rig, so THIN's mini-B loss may be
    noise, but the rule is not met on the measured numbers. **THIN stays on with ALL only.**

## 6. Should ALL imply BIGCARD + MEMTRACK + MEMTRACK_USER?

The A10G half compares `allx` against `all`, and the rule is no row more than 1% worse. It passes:
- Whole run: granite 6.04 vs 6.04, smollm2 -0.9%, qwen35-4b -0.1%, mini-B -3.2%, mini-h2048 -1.3%, ResNet +0.4% (2.64 vs 2.63; median call
  -3.7%).
- Decode is the same or faster on every row; mini-h2048 is +18%.

RTX PRO 6000 half: g7e.4xlarge, sm_120, simulated `nvidia/rtx-pro-6000-server`, fold build 988c074e, route off (`scripts/r29-fold/big.sh`
into `big2`, then `scripts/r29-fold/rtx3.sh`). Before big2 started, no stray processes were left (`logs/before-big2.txt` was empty). The first big
run is void: stray processes from a restart held 57 GB and the Ergo sim binary was missing. Data: `docs/fold-r29-data/rtx-final/`.

Qwen4-35B-A3B FP8: part A's prompt (89 tokens), 8 new tokens, 1 warm call; whole run includes the model load.

| variant | run 0 whole s | run 1 | run 2 | load s (runs 1-2) | prefill tok/s | decode tok/s | text, ids |
|---|---|---|---|---|---|---|---|
| native | 242.27 (cold page cache) | 76.66 | 76.41 | 63.8, 63.6 | 660-689 | 2.08-2.20 | "Elise Halvorsen, who had", ids 085a24b7 |
| allx (ALL + BIGCARD + MEMTRACK + MEMTRACK_USER) | 120.12 | 118.76 | 114.45 | 64.8, 64.8 | 368 | 0.61-0.64 | same text, same ids as native |
| all (ALL alone, 1 run) | no finish, killed at 2400 s, 0 tokens | - | - | - | - | - | - |

Under allx, every launch ran on the card: 282246 launches, 0 in the simulator, side changes 0, 303 MiB pulled back. BIGCARD admitted 117
instructions in 5 kernels.

Under ALL alone, sm_120 refuses these kernels (class=never), so they fall to the simulator:
- the cub DeviceScan kernels (ENDCOLLECTIVE)
- gatherTopK (ENDCOLLECTIVE)
- `tma_scatter_add_kernel` (SYNCS.CCTL.IVALL)

Real Ergo, 9 layers (4-12), s per group of 9 layers. Each cell gives runs 0 / 1 / 2. The tokens are the same at every ctx (routing_same 9/9 in
every run):

| variant | ctx 512 | ctx 32768 | whole run s | hash 512 / 32768 (all 3 runs unless noted) |
|---|---|---|---|---|
| native | 0.0092 / 0.0093 / 0.0092 | 0.0105 / 0.0105 / 0.0105 | 360.2 / 247.4 / 226.8 | 8e402a90 / 34b84b2e |
| all | 0.0106 / 0.0107 / 0.0107 | 0.0119 / 0.0119 / 0.0120 | 443.5 / 237.0 / 284.0 | run 0 e622e3c5, runs 1-2 87997faa / 957013d1 |
| allx | 0.0107 / 0.0107 / 0.0107 | 0.0119 / 0.0119 / 0.0119 | 403.5 / 380.9 / 409.2 | 87997faa / 957013d1 |
| allxec (+ERGOCARD=1) | 0.0107 / 0.0107 / 0.0107 | 0.0120 / 0.0119 / 0.0119 | 413.1 / 388.6 / 309.3 | 87997faa / 957013d1 |
| allxec_e0 (+ERGO2=0) | 0.0264 / 0.0250 / 0.0254 | 0.0271 / 0.0271 / 0.0271 | 410.4 / 421.1 / 345.2 | 67993af4 / 3e091fed |

What these show for Ergo:
- ALL, allx and allxec give the same per-group time (0.0107 against native 0.0092, +16%).
- ERGO2 is what brings it there: with ERGO2=0 it is 0.025.
- The whole-run column is mostly model load (load_s 205-424 s) and varies with the page cache. It does not separate the variants.

mini-B (torch) under ALL on sm_120 (rtx3; 1 warm + 1 kept round; whole run s, decode tok/s):

| variant | warm whole s | kept whole s | kept decode tok/s | kept prefill s |
|---|---|---|---|---|
| r29 (defaults) | 21.12 | 9.54 | 13.82 | 4.34 |
| all | 1060.55 | 1048.79 | 0.03 | 33.57 |
| allx | 29.38 | 17.29 | 2.75 | 2.67 |
| allec0 (ALL, ERGOCARD=0) | 1100.72 | 1052.07 | 0.03 | 33.72 |
| allxec0 (allx, ERGOCARD=0) | 17.28 | 17.45 | 2.71 | 2.67 |

ERGOCARD (on with ALL since 988c074e) is not the cause. BIGCARD+MEMTRACK+MEMTRACK_USER removes most of the loss: 1049 s becomes 17 s. allx is
still 81% slower than the defaults on this row, and decode is 2.75 against 13.8 tok/s.

**Decision.** The rule was: imply BIGCARD+MEMTRACK+MEMTRACK_USER under ALL only if Qwen4 improves and no A10G row under ALL gets more than 1%
worse.
- Both conditions hold. Qwen4 goes from no finish in 2400 s to 114-120 s, with native's text and ids. The A10G rows are within 1% (above).
- The mini-B rows on sm_120 improve 60x with them.

This fold does **not** change the code for it, on the coordinator's word: the results went in as docs and data only, and ALL stays opt-in in
round 30. The recommendation for the next fold is to add the three to `kR29DefaultWith` under ALL. That means reading
`host_gpu_r28_memtrack_members.inc:28-29`, `host_gpu_resident.hpp:291` and `host_gpu_r28_bigcard.hpp:31` through `r28_env`, with a unit case.

Even with them, ALL on sm_120 is 81% slower than the defaults on mini-B. ALL is an all-card mode, not a default, on cards that refuse
ENDCOLLECTIVE kernels.

## 7. Same build, three cards

`scripts/r29-fold/cross.sh`: one fold build, simulated `nvidia/a10g` everywhere, vCPUs 0-7, 2 warm + 3 kept rounds. Variants: native, r29
(defaults), all (`ALL=1`), cpu (card-less turbo, `VGPU_ENTERPRISE_NVIDIA_DEV=/nonexistent`). Card-less speed depends on the CPU, so each card's
CPU model is listed.

Card-less speed depends on the CPU. On every card, card-less qwen35-4b did not finish a round within the 1800 s cap, so it has no number.

| card | instance | CPU | build |
|---|---|---|---|
| A10G (sm_86, 24 GB) | g5.2xlarge, us-east-1 | AMD EPYC 7R32, 8 vCPU | 988c074e |
| L4 (sm_89, 23 GB) | g6.2xlarge, us-west-2 | AMD EPYC 7R13, 8 vCPU | 988c074e + the one-line 0092 trsm fix (no row here calls trsm) |
| RTX PRO 6000 Blackwell Server (sm_120, 96 GB) | g7e.4xlarge, us-east-2 | Intel Xeon Platinum 8559C, 16 vCPU (runs use 0-7) | 988c074e |

Medians of 3 kept rounds (every round is in `docs/fold-r29-data/cross-{a10g,l4,rtx}/table.md`):

| row | metric | A10G native | A10G r29 | A10G all | A10G cpu | L4 native | L4 r29 | L4 all | L4 cpu | RTX native | RTX r29 | RTX all | RTX cpu |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| granite | whole run, s | 4.86 | 6.29 | 6.07 | 642.62 | 4.28 | 7.07 | 5.80 | 648.48 | 3.51 | 3.88 | 3.76 | 78.97 |
| granite | decode, tok/s | 414.69 | 344.14 | 353.44 | 8.73 | 347.70 | 304.99 | 307.11 | 10.93 | 705.36 | 525.41 | 535.55 | 16.55 |
| smollm2-135m | whole run, s | 3.94 | 4.67 | 4.35 | 62.01 | 3.06 | 4.21 | 4.13 | 49.98 | 2.91 | 3.01 | 2.97 | 30.69 |
| smollm2-135m | decode, tok/s | 626.88 | 511.12 | 527.94 | 11.89 | 517.91 | 448.23 | 461.36 | 15.27 | 964.32 | 746.47 | 785.90 | 27.50 |
| qwen35-4b | whole run, s | 12.16 | 14.86 | 13.44 | no finish | 12.74 | 15.51 | 14.44 | no finish | 7.56 | 9.81 | 9.29 | no finish |
| qwen35-4b | decode, tok/s | 98.24 | 83.68 | 91.03 | - | 72.80 | 65.51 | 69.24 | - | 213.51 | 167.56 | 181.91 | - |
| mini-B | whole run, s | 5.95 | 7.41 | 7.32 | 9.88 | 5.06 | 7.18 | 6.58 | 8.06 | 4.95 | 6.45 | **1100.31** | 6.14 |
| mini-B | decode, tok/s | 27.15 | 14.46 | 14.75 | 8.49 | 29.76 | 12.92 | 15.18 | 10.25 | 49.20 | 11.98 | **0.03** | 12.68 |
| mini-h2048 | whole run, s | 5.45 | 6.07 | 6.05 | 5.86 | 4.51 | 5.36 | 5.27 | 4.79 | 4.67 | 3.90 | **644.88** | 3.54 |
| mini-h2048 | decode, tok/s | 51.77 | 25.24 | 25.89 | 20.43 | 58.07 | 26.13 | 26.17 | 22.86 | 79.38 | 37.80 | **0.03** | 34.63 |
| mini-h8192 | whole run, s | 57.21 | 60.04 | 60.10 | 64.57 | 43.43 | 46.18 | 46.11 | 49.04 | 29.24 | 32.33 | **3600.31 (cap)** | 36.32 |
| mini-h8192 | decode, tok/s | 46.81 | 19.36 | 20.04 | 4.15 | 41.65 | 17.82 | 17.88 | 4.87 | 80.14 | 20.67 | - | 3.65 |
| resnet50 | whole run, s | 2.51 | 2.63 | 2.65 | 5.55 | 2.40 | 2.56 | 2.58 | 4.79 | 2.13 | 2.26 | 2.23 | 3.19 |
| resnet50 | median call, ms | 10.72 | 18.76 | 19.35 | 594.36 | 11.29 | 18.77 | 19.11 | 479.39 | 5.90 | 10.54 | 10.53 | 310.62 |

ALL on the RTX PRO 6000 breaks the torch mini rows. These are the host_gpu lines of mini-B, round 1, under `all`:
- sm_120 refuses `at::native::sbtopk::gatherTopK` (class=never, insn ENDCOLLECTIVE) and the cub `DeviceSelectSweepKernel`.
- Those 6171 launches stay in the simulator, while ALL keeps everything else on the card.
- `host_gpu_side: changes=12342 moved_mib=4038434.8`: about 4 TB pulled back over the run.
- `host_gpu_ergocard: engaged=1 refused=6171`.

On sm_86/sm_89 the same kernels run on the card, and ALL is as fast as the defaults or faster. This is the pattern part A found for Qwen4-35B
under all-card. Which setting fixes it is in section 6.

## 8. Public engine: is the start part's group-writable cache bug reachable without turbo?

No. In public `pantheongpu/pantheonsim` (4321d945; main ef08aae3 differs only in a workflow), only two places create `~/.cache/pantheonsim` or
the SASS ok-cache directory:
- `engine/src/sass/ok_cache.cpp:152-153`: `mkdir` mode 0700.
- `engine/src/sass/jit.cpp:1201`: `mkdir -p` with 0700.

The group-writable directory comes from the turbo overlay: `turbo/files/include/vgpu/host_gpu_history.hpp:360` (`mkdir` 0777; the path is
built at :423-424). Nothing public was opened.

## 9. Rigs

Nothing is pending. All three rigs were left running for the coordinator: the A10G 203.0.113.1; the RTX PRO 6000 203.0.113.1, with the Ergo
and Qwen4 weights in place; and the L4, handed to round 30.

## 10. Not tested

- The A/B, three-card and RTX builds are 988c074e. They do not have the 0092 trsm fix (trsm-only; the A/B and three-card rows have no trsm,
  but Qwen4 under allx made 120 trsm calls through PREFILL4) or the CI-only merges. The final head 0cba0d48 had the proofs (section 4) but no
  timing.
- Card-less qwen35-4b: no finish within 1800 s on any card.
- rtx3 has 1 kept round per variant only.
- ALL alone on Qwen4 ran once, to the 2400 s cap.
- The BIGCARD/MEMTRACK-under-ALL default is recommended but not coded (section 6).
