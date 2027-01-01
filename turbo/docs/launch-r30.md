# Round 30 part A: the card path's fixed cost per launch (patch 0100, VGPU_HOST_GPU_LAUNCH)

Row A of ROUND30.md listed three items. The first two were "cache dlsym per symbol" and "skip cuCtxSetCurrent when current". The third, "settle only on reads", is now part F's (0105, VGPU_HOST_GPU_LIBQ). Main asked this part to merge r30-torchk, keep only what no other part owns, and measure on top of LIBQ=1.

Everything was measured on the A10G rig (g5.2xlarge, 8 vCPU EPYC 7R32, driver 620.70.10, CUDA 13.0). The base is r29-fold 0be1d805 with the 0090 defaults. Data is in `docs/launch-r30-data/`.

## 1. Where the per-launch time goes (the decides measurement, before building)

Method:
- Per-token figures are the difference of two decode lengths: mini-B --new 16/48, Ollama 128/384.
- Real-driver calls are counted by bpftrace uprobes on libcuda (`scripts/r30-launch/calls.bt`, `bt_diff.py`).
- Times come from VGPU_HOST_GPU_LAUNCHQ_PROF.
- The CPU split comes from perf (`scripts/r28-lean`).

Data: `docs/launch-r30-data/decide/`. Script: `scripts/r30-launch/decide.sh`.

| row (decode) | ms/token | card launches/tok | cuCtxSetCurrent/tok | cuCtxSynchronize/tok | DtoH/tok | dlsym/tok | graph launches/tok |
|---|---|---|---|---|---|---|---|
| mini-B ALL=1 | 66.8-71.1 (native ~36) | 1875 (+371 cuBLAS calls) | 3245 (0.15 us each, 0.4 ms/tok) | 910 (5.0 ms/tok waiting) | 222 | 0 | 0 |
| granite3.1-moe:1b dflt | 2.83 | 2 | 3.7 | 0.8 | 4.1 | 0 | 1.0 |
| qwen3.5:4b dflt / ALL | 11.9 / 11.0 | 6.4 | 16 | 4.9 / 2.0 | 10.7 / 1.0 | 0.3 / 0 | 4.0 |

What the measurement shows:
- **dlsym per launch is already gone.** 0081 LEAN's kept answer is in the 0090 defaults: sym_kept equals the launch count and there are about 0 lookups per token. The 65k figure in turbo/docs/start-r29.md predates that default, so there was nothing to build.
- **cuCtxSetCurrent is cheap per call.** Each costs 0.15 us, so about 0.4 ms/token on mini-B and microseconds on Ollama.
- **The two cuBLAS waits are the large item, and part F owns it.** 742 of mini-B's 910 syncs per token are the two waits around each cuBLAS call.
- **The rest of mini-B's stack share is spread thin.** It totals 21 ms/token; the largest leaves are:
  - settle_keeps_for_launch's Rb-tree walk: 1.1 ms/token
  - r28passthru_try self: 1.1
  - the shim's launch body: 1.25
  - pulls: 1.0
  - read_launch_env: 0.7-0.9
  - r28launchq_marks: 0.43
  - async_launch_eligible's dl_iterate_phdr: 0.25

  No leaf is above about 1.8% of wall time.
- **Ollama decode has nothing for this part.** It replays 1-4 card graphs per token, and its waits are the card's own work.

## 2. The switch: VGPU_HOST_GPU_LAUNCH=1 (off by default)

The switch is read through r28_env, is on only for exactly "1", and is not in 0090's list. Code: `vgpu/host_gpu_r30_launch.hpp` and `host_gpu_r30_launch_members.inc`, plus small hunks in patch 0100. It does two things:

1. **cuCtxSetCurrent only when the thread's context changes.** The driver's cuCtxSetCurrent in `api` is wrapped by a per-thread note of the last context this stack made current, after 0071's profile wrap. A failed set is not noted. Nothing in the process pushes, pops, releases or resets the card's context.
2. **No walk over the keep entries when the walk would change nothing.** This covers settle_keeps_for_launch's walk and r28launchq_steady's loop. Only keep_mark raises `Keep::kept`, and it now bumps a process-wide `keep_marks_made()` (host_gpu_resident.hpp). The walk is skipped when the last walk left no entry kept and the count has not moved since.

Neither changes the side a launch runs on, any argument, or the order of anything on the card.

Exit line: `host_gpu_launch: on=1 setcur_skipped= setcur_made= keep_walks= keep_walks_skipped=`. mini-B ALL=1 with LIBQ=1 printed setcur_skipped=144,923, setcur_made=3, keep_walks=1 and keep_walks_skipped=12,519. Its bpftrace count shows no cuCtxSetCurrent reaching the driver, against 2,907 per token without the switch (`decide-launch/`).

## 3. A/B (mini-B)

Run with `scripts/r30-torchk/run.sh launch ab mini-B`, part F's script, using VARS and EXTRA:
- ROUNDS=5 kept rounds after WARM=2.
- The order is rotated and reversed each round.
- Every variant gets its own route directory.

Medians are shown as [min, max]. "vs dflt" is the change of the median against the 0090 defaults.

Verify errors come from one `--dump` run per variant against native's final logits: the worst absolute error over the largest logit. "ids" means the 32 generated token ids equal native's.

| variant | whole run s | vs dflt | decode tok/s | vs dflt | verify worst abs / largest | ids = native |
|---|---|---|---|---|---|---|
| native | 5.91 [5.58, 5.99] | -25.5% | 27.9 [27.0, 28.6] | +125.3% | 0 | yes |
| dflt (0090 defaults) | 7.94 [7.91, 8.02] | 0 | 12.4 [12.3, 12.8] | 0 | 1.345e-03 | yes |
| dflt2 (A/A) | 7.92 [7.85, 8.03] | -0.3% | 12.5 [12.4, 12.7] | +1.0% | 1.169e-03 | yes |
| old (DEFAULTS=0, control) | 9.15 [9.09, 11.20] | +15.2% | 8.9 [6.9, 9.0] | -27.8% | 1.345e-03 | yes |
| libq (LIBQ=1: the new baseline) | 7.66 [7.58, 7.74] | -3.5% | 14.1 [13.6, 14.2] | +13.6% | 1.169e-03 | yes |
| libq2 (A/A of the new baseline) | 7.64 [7.61, 7.79] | -3.7% | 14.0 [13.4, 14.1] | +13.1% | 1.403e-03 | yes |
| launch (LIBQ=1, LAUNCH=1) | 7.54 [7.12, 7.58] | -5.0% | 14.4 [14.3, 16.3] | +16.1% | 1.169e-03 | yes |
| alibq (ALL=1, ROUTE_DIR=off, LIBQ=1) | 7.18 [6.81, 7.24] | -9.6% | 15.9 [15.6, 16.1] | +28.4% | 1.169e-03 | yes |
| alaunch (alibq + LAUNCH=1) | 7.10 [7.08, 7.16] | -10.6% | 16.4 [16.2, 16.5] | +32.3% | 1.169e-03 | yes |

The switch's effect, against its own baseline:
- **launch against libq:** decode +2.1% and whole run -1.6%. The libq/libq2 A/A is 0.7% on decode and 0.3% on the whole run.
- **alaunch against alibq:** decode +3.1% and whole run -1.1%, with tighter ranges.

The ranges of launch and libq do not overlap on decode, apart from launch's upper tail. The gain is small and above the A/A control. It matches the decides estimate of about 1.5 ms/token, roughly 2%.

Every verify error is in the 1.2-1.4e-3 band of the defaults, and every row's ids equal native's. Data: `launch-r30-data/ab-mini-B/`.

## 4. A/B (Ollama decode)

Run with `scripts/r30-torchk/run.sh launch ab-oll granite qwen35-4b`: ROUNDS=5, decode 256, 5 kept rounds. Variants:
- lonly: VGPU_HOST_GPU_LAUNCH=1 alone
- launch: LIBQ=1 and LAUNCH=1

Texts are compared with dflt's and native's. Data: `launch-r30-data/ab-ollama/`.

| row | variant | whole run s | decode tok/s | vs dflt (decode) | = dflt text | = native text |
|---|---|---|---|---|---|---|
| granite (A/A 0.3% / 0.2%) | native | 4.86 [4.83, 4.88] | 415.7 [414.5, 417.5] | +21.0% | 5/5 | 5/5 |
| | dflt | 6.25 [6.21, 7.42] | 343.7 [343.2, 344.2] | 0 | 5/5 | 5/5 |
| | dflt2 | 6.27 [6.21, 7.73] | 343.0 [340.3, 344.2] | -0.2% | 5/5 | 5/5 |
| | old (DEFAULTS=0) | 10.63 [10.56, 28.31] | 158.5 [157.6, 159.0] | -53.9% | 0/5 | 0/5 |
| | lonly | 6.27 [6.22, 7.41] | 344.4 [343.6, 345.3] | +0.2% | 5/5 | 5/5 |
| | launch (LIBQ+LAUNCH) | 6.95 [6.22, 7.70] | 342.5 [341.2, 345.2] | -0.3% | 3/5 | 3/5 |
| qwen3.5:4b (A/A 0.3% / 0.0%) | native | 12.18 [12.16, 12.22] | 98.3 [98.1, 98.3] | +17.2% | 5/5 | 5/5 |
| | dflt | 14.60 [14.58, 14.87] | 83.9 [83.6, 84.1] | 0 | 5/5 | 5/5 |
| | dflt2 | 14.64 [14.57, 14.88] | 83.9 [83.5, 84.6] | 0.0% | 5/5 | 5/5 |
| | old (DEFAULTS=0) | 24.23 [23.91, 64.75] | 75.3 [75.2, 75.5] | -10.2% | 5/5 | 5/5 |
| | lonly | 14.86 [14.59, 15.04] | 83.7 [83.6, 84.1] | -0.2% | 5/5 | 5/5 |
| | launch (LIBQ+LAUNCH) | 14.80 [14.58, 14.86] | 84.0 [83.7, 84.1] | +0.1% | 5/5 | 5/5 |

What the Ollama rows show:
- **VGPU_HOST_GPU_LAUNCH alone (lonly) changes nothing on Ollama decode.** That was expected, since decode there is graph replays.
- **LIBQ with LAUNCH is not clean on granite.** In 2 of 5 rounds (rounds 2 and 3) it gave a different text, from "We'll need to cross the treacherous..." on, and those runs took 6.95-6.97 s against 6.22 s.
- **The old control's 0/5 on granite is expected.** Its text differs because old turns ggml's fusion off (GGML_CUDA_DISABLE_FUSION=1, as in the fold).

Section 4b isolates the granite divergence.

### 4b. Granite isolation

Run with native, dflt, libq, lonly and launch, ROUNDS=5. Data: `launch-r30-data/ab-granite-iso/`.

| variant | whole run s | decode tok/s | texts | = native text |
|---|---|---|---|---|
| native | 4.87 [4.83, 4.88] | 415.7 | 1 | 5/5 |
| dflt | 6.26 [6.21, 7.43] | 343.3 | 2 | 4/5 |
| libq | 6.24 [6.20, 7.70] | 342.3 | 1 | 5/5 |
| lonly | 6.27 [6.24, 7.38] | 344.1 | 2 | 4/5 |
| launch (LIBQ+LAUNCH) | 6.25 [6.21, 7.37] | 343.8 | 1 | 5/5 |

The 0090 defaults with no new switch (dflt) gave a second text in one round in five, as lonly did. In this run, libq and launch matched native 5/5. So the occasional second text on granite comes from the turbo path as it already is, not from LIBQ or LAUNCH. It is likely the slow runs, which are trial runs of another policy (the 7.4-7.7 s maxima in every turbo row).

## 5. Proofs

All on the rig, on the launch tree (data: ~/r28/d/launch/proofs/ on the rig):
- **check.sh:** "turbo layer reproduces public resolved (615 files checked)".
- **The 140-file proof** (scripts/r28-libs2/prove.sh base launch, no card, VGPU_HOST_GPU_LAUNCH=1): `files=140 different=0 empty_hash_files=0 rc_nonzero_base=0 rc_nonzero_launch=0`.
- **checks.sh with the switch unset:**
  - unit turbo list: 111/111 (includes test_turbo_launch_r30 and test_turbo_libq_r30)
  - host_gpu list: 11/11
  - all 10 stand-in suites: rc=0, fails=0
  - result: "CHECKS launch: PASS"
- **checks.sh with VGPU_HOST_GPU_LAUNCH=1 VGPU_HOST_GPU_LIBQ=1:** the same result as with the switch unset. Unit lists 111/111 and 11/11, all 10 stand-in suites pass, "CHECKS launch: PASS".

Data: `launch-r30-data/proofs/`.

## 6. Recommendation

**VGPU_HOST_GPU_LAUNCH: on at the fold**, together with LIBQ on mini-B. On its own it:
- changes no bit: 140/140 files are the same, and every verify error and text is the same as the defaults'
- gave the same texts on every Ollama row
- adds +2-3% to mini-B decode over LIBQ, above the A/A control

It does nothing measurable on Ollama decode.

The granite text change seen once with LIBQ+LAUNCH (section 4) also appears with the plain defaults (section 4b). It is not a reason to hold either switch.

## 7. Not tested

- The walk skip with several runtimes or devices in one process. The count is process-wide, so another runtime's mark only makes a walk happen.
- VMM programs.
- Prefill timing, beyond the table's prefill column.
- resnet50 and the torch rows.
- The router policy switching mid-run with the switch on, beyond what the dflt-style rows saw.
- Any other card than the A10G.
