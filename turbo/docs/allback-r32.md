# Round 32 part C (patch 0119): all-card backs off when it is losing

> **Raw logs removed (2026-12-18, round 34 cleanup).** The `*.log`, `*.out` and `*.err` files this page cites were deleted from the repository; the tables' data (`.tsv`, `.jsonl`, `.csv`, `.json`, `.md`, proof `.diff`/`.counters` files) stays. The logs remain in git history at commit `d4c8350a6` (`git show d4c8350a6:<path>`, or `git checkout d4c8350a6 -- <dir>`).

Branch `r32-allback` off origin/main 181180b5. New switch `VGPU_HOST_GPU_ALLBACK`. It is **off by default**, read through `r28_env`, and not brought
by ALL.

## 1. What and why

turbo/docs/sm120-r31.md section 4.2 describes the problem. Under `VGPU_HOST_GPU_ALL`, with a simulated profile of another generation than the card
(simulated `nvidia/a10g` on the sm_120 RTX PRO 6000), the card refuses cub's `DeviceSelectSweepKernel` and both `gatherTopK` forms (class never, ENDCOLLECTIVE).
Every refused launch between two card launches changes side. The section 29 side rule never acts under ALL: `fit_send` ignores
`side.paying()` while the size policy is active.

- `VGPU_HOST_GPU_ALLBACK=1` (the switch as round 32 specified it). It acts under ALL once three things hold together: at least 64 side changes,
  at least 1 change per 100 card launches, and `SideChanges::paying()`. From then on `all_on` is false for the rest of the process, and the size
  rules decide. The router's card policy (`r27_apply`) and the torchk engagement (`r28torchk_lib`) do not turn it on again. It does not act while
  verifying or after the card is gone.
- `VGPU_HOST_GPU_ALLBACK=cpu` (added after the first final pass, section 3). It uses the same trigger, then backs off to the CPU side. Every
  launch (`try_launch`), cuBLAS/cuBLASLt and libs2 call, card op (`r27_cpu()`) and graph replay (`r27_graph_begin`) stays on the host. This is
  what the router's kCpu unit does.
- Summary line, printed when the switch is on or under LOG:
  `host_gpu_allback: on= cpu= backed= cpu_kept= at_changes= at_card= at_launch= at_moved_mib=`.

Files:
- `turbo/files/include/vgpu/host_gpu_r32_allback.hpp`: the rule and the switch reading, with no driver.
- `turbo/files/src/runtime/host_gpu_r32_allback_members.inc`.
- `turbo/patches/0119-allback.patch`, which touches `host_gpu.cpp`, `host_gpu_r27_route_members.inc` and `host_gpu_r28_torchk_members.inc`. It adds the
  check after each `side.on_card` / `side.on_sim`, the CPU-side launch check, `r27_cpu`, `r27_graph_begin` and the summary.
- Unit test `turbo/files/tests/unit/test_turbo_allback_r32.cpp`, also added to `.github/workflows/turbo.yml`.
- README row for 0119.
- `scripts/r32-allback/run.sh`.

## 2. Decides (base build 181180b5, simulated a10g on the RTX)

Rig: g7e.4xlarge us-west-2, RTX PRO 6000 Blackwell Server Edition, driver 620.70.10, CUDA 13.0, torch 2.14.1+cu130. Every number is the median of
5 kept runs after 2 warm runs, with [min, max]. Script: scripts/r30-fold/ab.sh on vCPUs 0-7. Data: `allback-r32-data/decide/`.

| row | variant | whole s | decode tok/s | side changes / card launches |
|---|---|---|---|---|
| mini-B | dflt | 5.98 [5.91, 8.69] | 14.9 | 0 / 0 |
| mini-B | dflt2 (A/A 0.3%) | 6.00 [5.92, 12.61] | 14.9 | |
| mini-B | old (DEFAULTS=0) | 6.35 [6.30, 6.92] | 14.6 | |
| mini-B | allx (ALL=1: 0112 brings BIGCARD + MEMTRACK) | 14.22 [13.69, 19.69] | 3.8 | 12,342 / 56,267, paying=1 |
| mini-h2048 | dflt | 3.48 [3.48, 3.52] | 32.7 | |
| mini-h2048 | allx | 9.95 [9.90, 21.23] | 4.1 | 6,630 / 16,471, paying=1 |

Under ALL the trigger is met early in every run (22% and 40% of card launches change side), and the ceiling was the defaults' time. Decision:
build it.

## 3. Final table (build 082f4162 = this branch with both modes; simulated a10g on the RTX)

The setup is the same as section 2. Verify is worst |logit diff| / largest logit against native, from one untimed run per variant. "ids" means
the token ids equal native's. Data: `allback-r32-data/final/`.

| row | variant | whole s | vs dflt | decode tok/s | prefill s | verify | ids |
|---|---|---|---|---|---|---|---|
| mini-B | native | 4.84 [4.83, 4.94] | -22.6% | 49.0 | 1.76 | 0 | yes |
| mini-B | dflt | 6.25 [5.95, 8.64] | 0 | 14.5 | 1.29 | 1.40e-3 | yes |
| mini-B | dflt2 (A/A) | 6.23 [5.98, 8.68] | -0.3% | 14.5 | 1.28 | 1.05e-3 | yes |
| mini-B | old (DEFAULTS=0) | 6.38 [6.31, 6.97] | +2.0% | 14.7 | 1.56 | 1.17e-3 | yes |
| mini-B | allx (ALL=1) | 14.30 [13.45, 14.42] | +128.8% | 3.8 | 2.96 | **4.49e-2** | **no** |
| mini-B | allb (ALL=1, ALLBACK=1) | 17.90 [17.73, 18.16] | +186.4% | 3.0 | 4.47 | 4.45e-2 | no |
| mini-B | **allc (ALL=1, ALLBACK=cpu)** | **9.16 [9.11, 9.32]** | +46.6% | **12.0** | 3.75 | 1.05e-3 | **yes** |
| mini-h2048 | native | 4.58 [4.57, 4.91] | +30.7% | 79.6 | 1.73 | 0 | yes |
| mini-h2048 | dflt | 3.51 [3.49, 3.77] | 0 | 32.5 | 0.52 | 8.84e-3 | yes |
| mini-h2048 | dflt2 (A/A) | 3.52 [3.50, 3.82] | +0.3% | 32.2 | 0.52 | 7.58e-3 | yes |
| mini-h2048 | old | 4.17 [4.05, 4.25] | +19.0% | 36.4 | 0.96 | 7.58e-3 | yes |
| mini-h2048 | allx | 10.27 [10.17, 20.84] | +192.9% | 3.8 | 2.96 | 7.58e-3 | yes |
| mini-h2048 | allb | 12.99 [12.91, 13.27] | +270.6% | 2.7 | 4.00 | 8.21e-3 | yes |
| mini-h2048 | **allc** | **6.72 [6.68, 6.76]** | +91.6% | **29.5** | 3.17 | 8.52e-3 | yes |

A/A pair: mini-B whole run 0.3% (decode 0.0%); mini-h2048 0.3% (decode 0.9%). The first final pass on build e575e8a4, which has the =1 mode
only (`final-e575/`), gives the same numbers for allb: mini-B 17.82 s, h2048 12.96 s. In that pass allb's verify run gave 1.17e-3 with
ids = native, while this pass's gave 4.45e-2 with other ids. A single verify run of a variant that is under ALL for its first 484 launches is not
stable.

Run totals (7 runs each, from an empty route directory): mini-B dflt 46.1 s, allx 104.3, allb 125.2, allc 64.5. mini-h2048 dflt 27.7, allx 97.8,
allb 105.7, allc 47.0. The old (DEFAULTS=0) series on mini-h2048 has one run of about 10 minutes in the second round in both the decides and the final
pass (672 s total). That run is the DEFAULTS=0 control with a trained route directory. It is not related to this patch and was not traced.

What the counters say (kept run, `final/*.jsonl`):

- **=1 backs off but loses.** On mini-B it acts at launch 484 (64 changes, 453 card launches). After that the card's cuBLAS still takes 426
  calls, and products are held on the card. The card therefore keeps the memory, and each simulator launch that follows pays a MEMTRACK flip:
  51,139 flips, against 6,171 under plain ALL. Decode falls to 3.0 tok/s. Patch 0112's helpers stay on, because 0090 brings them with ALL. The
  defaults are fast on this program only because the router picks the CPU (`host_gpu_route: policy=cpu`), and once ALL is set no router exists.
- **=cpu works** (with 0112's helpers on, the ALL=1 users get today). It acts at the same point. After that 61,953 launches are kept on the CPU side (`cpu_kept`), the cuBLAS count stays at 29 (the
  calls before the back-off), and memtrack flips fall to 33. Against plain ALL: mini-B -36% whole run and decode 3.2x; mini-h2048 -35% whole run
  and decode 7.8x. mini-B's logits are back to the defaults' error (1.05e-3, ids = native), against plain ALL's 4.5e-2 with other ids.
- allc is still behind the defaults: +47% on mini-B and +92% on mini-h2048. The gap is the first ~480 launches under ALL (prefill 3.75 s against
  1.29 s): module loads, card images and the first pushes. Without ALL the router never pays for those.

## 4. ALL alone (helpers set to 0), one run each

Build 082f4162, simulated a10g on the RTX, ALL=1 with BIGCARD=0, MEMTRACK=0 and MEMTRACK_USER=0 (the round 29-31 "ALL alone" case), one cold run
each (`allback-r32-data/all1/`):

| row | variant | whole s | decode tok/s | prefill s | side changes, moved |
|---|---|---|---|---|---|
| mini-B | all0 (no ALLBACK) | 908.9 | 0.037 | 37.1 | 12,342, 3.85 TiB |
| mini-B | all0b (=1) | **13.07** | **14.8** | 8.05 | 65, 21.0 GiB (acts at launch 484) |
| mini-B | all0c (=cpu) | 14.05 | 11.9 | 8.50 | 65, 21.0 GiB |
| mini-h2048 | all0 | 565.3 | 0.030 | 35.6 | 6,630, 2.37 TiB |
| mini-h2048 | all0b (=1) | **11.88** | **37.1** | 8.40 | 65, 24.1 GiB (acts at launch 390) |
| mini-h2048 | all0c (=cpu) | 12.08 | 31.9 | 8.54 | 65, 24.1 GiB |

Without the helpers, both modes take ALL alone from 9-15 minutes down to about 12-14 s, about 70x and 48x. Here =1 is a little better than =cpu,
because without MEMTRACK there is no flip after the back-off, and the size rules' few card launches pay. These are single cold runs: their prefill
includes first-run module loads.

## 5. A10G rows: no change (part E's A10G g5.2xlarge, lent for this check; data `allback-r32-data/a10g/`)

One run per row with ALL=1, ALLBACK=1, QUIET=0:

| row | result |
|---|---|
| mini-B | `host_gpu_allback: backed=0`, 0 side changes, 62,438 card launches, decode 17.9 tok/s |
| mini-h2048 | `backed=0`, 0 changes, 19,793 card launches |
| resnet50-plain | `backed=0`, 0 changes |
| granite3.1-moe:1b, smollm2:135m, qwen3.5:4b | see below |

The Ollama 0.21 runner's exit summary did not reach the log, even after SIGINT to the run's own runner. Instead, one `VGPU_HOST_GPU_LOG=1` run
was made per model: granite had 0 simulator launches (24,985 card launch lines) and smollm2 had 0 (26,813), so no side change is possible there.
qwen3.5:4b had 6 simulator launches (history keeps) and so at most 12 changes, below the 64 needed. No "changes of side" or allback line
appears (`a10g/ollama-log-counts.txt`). On every A10G row the switch cannot act, so behaviour is the same with it on or off. Only a counter
check was done here; these rows were not timed with the switch on against off.

allhelp-r31's A10G data agrees: mini-B and mini-h2048 under ALL have `host_gpu_side: changes=0`.

## 6. Proofs

- apply.sh rc=0; check.sh: 615 files.
- Unit tests:
  - e575e8a4 (=1 only): turbo list 124/124, which includes `test_turbo_allback_r32`; host_gpu list 11/11.
  - 082f4162: 124/124 and 11/11 (`final/checks-unit-082f.out`).
- Stand-in suites (e575e8a4): 16 ok, 0 failed.
- 140-file proof, base 181180b5 against e575e8a4: files=140 different=0, both with the switches unset and with DEFAULTS=0 (`proofs/`).
- 082f4162 (final code), `proofs-082f/`: stand-in suites 16 ok, 0 failed; 140-file proof base 181180b5 against 082f4162: files=140 different=0,
  unset and DEFAULTS=0.
- No stand-in step was added. The switch acts only on a real card with refused kernels; the unit test covers the rule and the switch reading,
  and the RTX runs show it acting (`backed=1`, `cpu_kept`).

## 7. Recommendation

Keep `VGPU_HOST_GPU_ALLBACK` off by default, as the part asked. ALL is opt-in, and on the A10G rows the switch never acts.

If ALL users on a cross-generation profile need a guard, use `=cpu`. ALL brings its helpers (0112), and with them `=1` is slower than plain ALL
on both rows, while `=cpu` cuts 35-36% off ALL's whole run and restores mini-B's token ids. Without the helpers both modes help about equally
(section 4): `=1` beats `=cpu` by 2-7% on whole run in single runs.

A later step could make `cpu` the meaning of `1`, or bring ALLBACK=cpu with ALL through 0090. That needs its own A10G timing and a cross-check
on an L4 and on the RTX with the card's own profile (where 0107's 999 is part A's).

## 8. Not tested

- The RTX with its own profile (rtx-pro-6000-server).
- Qwen4 and Ergo under ALL.
- Ollama rows on the RTX.
- A10G timing with the switch on against off (counters only).
- The 0.21 runner's exit summary under fold_oll.
- Why the DEFAULTS=0 control's second mini-h2048 run takes about 10 minutes.
- Section 3 of sm120-r31 (cub policy mismatch): `=cpu` side-steps it after the back-off, but the first ~480 launches still run under ALL.
