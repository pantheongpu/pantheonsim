# Round 34 part H: the "stale kept chunk" is an argmax tie

Branch `r34-keepfix` (on origin/r34-pr c52e71d7b; the rigs ran r34-pr 2fcfdb396). **No patch 0134**: there is no stale-chunk bug to fix. What changed: scripts only
(`scripts/r34-keepfix/`: the tie-aware verify and the debug hooks used to look for the bug; `scripts/r34-safewarm/`: part D's scripts that were never
committed), this doc and `turbo/docs/safewarm-r34.md` (part D's doc, which did not exist, with part D's data and the re-measure of SAFEWARM below).

Question (ROUND34.md part H): part D found mini-B (simulated a10g, `VGPU_HOST_GPU_SAFEWARM=1`) giving other token ids in 3-4 of 20 runs, none
with `VGPU_HOST_GPU_WATCH=0` or `KEEP=0`, none with a check of a kept chunk's host bytes before reuse (`R34D_KEEPCHECK`, lost with part D's build
tree), and read it as the card reusing a kept chunk whose host bytes changed behind the write watch. Part A saw Qwen4 write "Elise Marchand" where
native writes "Elise Halvorsen". Find the write path the watch misses and fix it.

Answer: no write is missed. A "bad" mini-B run is a run whose logits at decode step 12 land on an exact fp16 tie between tokens 1142 and 753, where
native's own margin is 2 ulps (A10G) or 1 ulp (RTX PRO 6000). argmax takes the lower index, the decode continues on another token, and the final
logits are 4.5e-2 off: the one number every "bad" run of rounds 33 and 34 shows. Steps 0-11 of those runs are within 3 ulps of native, as in every
good run. Turbo is not bit-exact (docs/modes.md); a last-bit difference that flips a tie is not an error. Qwen4's "Marchand" is a tie too (section 4).

## 1. Rigs and builds

- RTX: g7e.4xlarge us-east-2 (i-0xxxxxxxxxxxxxxxx), RTX PRO 6000 Blackwell Server Edition, driver 620.70.10, Xeon Platinum 8559C 16 vCPUs, Linux 7.0.
- A10G: g5.2xlarge us-east-1 (i-0xxxxxxxxxxxxxxxx), A10G, driver 620.70.10, EPYC 7R32 8 vCPUs, Linux 7.0.
- Both: Deep Learning AMI with the round's user data (ud8.sh), `scripts/r29-timing/setup.sh` (CUDA 13.0, Ollama 0.40, mini_ergo.py), tree `base` =
  r34-pr 2fcfdb396 built by `scripts/r28-passthru/build.sh` (Release, LTO off). Debug builds: the same tree with `scripts/r34-keepfix/diag.py`
  applied to its `build/engine-src` (build tree only) and rebuilt; every timed and every verify row of sections 3 and 5 ran the clean build.
- mini-B = `mini_ergo.py --hidden 1024 --layers 12 --q-heads 16 --kv-heads 2 --head-dim 64 --expert-ff 512 --prompt 128 --new 32` (part D's
  `one.sh`), simulated `nvidia/a10g` on both rigs, CPUs 0-7, each variant with its own route directory trained by 2 runs.

## 2. Looking for the missed write

Debug hooks (`diag.py`, off unless `R34H_DIAG`): every chunk `keep_mark` keeps is noted (its host bytes hashed, the call site, the thread); every
chunk `settle_span` judges still kept, and every kShared chunk `unshare` takes back without a new mark, is checked. Runs: mini-B, SAFEWARM=1, 20 each.

| rig | check | runs | bad (old count) | chunks checked | mismatches |
|---|---|---|---|---|---|
| RTX | none (base) | 20 | 2 | - | - |
| RTX | `=1` card copy (cuMemcpyDtoH) and host hash vs the mark | 20 | 0 | 53,430 (one run) | 0 |
| RTX | `=2` host full hash vs the mark | 20 | 0 | 64,274-85,690 a run | 0 |
| RTX | `=3` a cuCtxSynchronize per settle with kept chunks | 6 (stopped) | 0 | - | - |
| RTX | `=5` host sampled hash (8 words a 4 KiB page) | 30 | 0 | ~186,000 a run | 0 |
| A10G (defaults, no SAFEWARM) | `=5` | 19 | 2 | ~186,000 a run | 0 |

No chunk judged still kept ever had other host bytes than at its mark, and in the one run checked against the card, no kept chunk differed from the
card's copy. The checks that read more memory took the bad runs away (0/70 on the RTX), as part D's KEEPCHECK did (0/20), but so does any change
of timing: the A10G kept 2/19 bad under the cheap sampled check with no mismatch found.

Keeps disabled per call site (`R34H_NOSITE`, keep_mark does nothing there; 20 runs each): A10G defaults: card_gemm push 6 bad; RTX SAFEWARM=1:
reset_for_simulator 2, r28settle push 2, lib_call push 0, SHARE_KEEP=0 1. No site owns the bad runs. `WATCH=0` and `KEEP=0` "fix" them because
without the write watch `card_gemm` and `lib_call` refuse ("no write watch on this machine"): every product runs on the host.

## 3. The tie

`scripts/r34-keepfix/mini_ergo_margin.py` = mini_ergo.py printing the top-3 logits of every decode step. Native (the program on the card, same args):

| step | A10G native top-2 | gap | RTX native top-2 | gap |
|---|---|---|---|---|
| 11 | 753 2.03711, 1142 1.97949 | 0.0576 (29.5 ulps) | the same | 29.5 ulps |
| 12 | 1142 1.98145, 753 1.97949 | 0.00195 (**2 ulps**) | 1142 1.98145, 753 1.98047 | 0.00098 (**1 ulp**) |
| 13 | 753 2.10742, 1142 1.95410 | 0.153 | the same | |

(ulp = fp16 spacing at the top value: 2^-10 at [1, 2), 2^-9 at [2, 4).) Every other step's gap is at least 21 ulps. Under the simulator, step
12's two values land with 1142 ahead by 1 to 3 ulps, level, or behind: the 88 runs of dflt, dflt2, sw and wl0 on the A10G (warm runs
included) give 1.98145/1.97949 x21, 1.98145/1.98047 x30 (in one, wl0-4, the tokens swapped: 753 ahead by 1 ulp), 1.98242/1.97949..1.98145 x12, and level 1.98047/1.98047 x9, 1.98145/1.98145 x16. In a level
run argmax takes 753 (the lower index); in the swapped one 753 is simply ahead.

Tie-aware verify (`scripts/r34-keepfix/tieverify.py`): the first step whose argmax differs from native's is the run's divergence.
- `ok`: none, and every step's top-3 values within **8 ulps** of native's (the measured worst over every run of section 5: 3 ulps);
- `tie`: it diverges where native's top-2 gap is at most **4 ulps** (twice the largest step-to-step difference measured: the arithmetic's own
  spread can close it), and every earlier step is within 8 ulps;
- `BAD`: it diverges where native's gap is larger, or an earlier step (same context as native) is more than 8 ulps off.
`scripts/r34-keepfix/table.py` makes the tables below from a `rot.sh` campaign (rounds rotated, 2 training runs per variant not counted).

## 4. Qwen4: "Marchand" is inside native's own spread

Qwen4-35B-A3B-FP8 on the RTX, part A's lighthouse prompt (89 tokens, chat template, greedy, `--use-kernels off`). Two native forms with the same
context at every step: the greedy decode (`scripts/r34-keepfix/qwen_margin.py`: an 89-token prefill, then one token at a time with the KV cache) and
one forward pass over the prompt plus native's 8 greedy ids (`scripts/r34-keepfix/qwen_tf.py`, teacher-forced). The simulator (defaults,
`nvidia/rtx-pro-6000-server`) ran the teacher-forced form, so its every step has native's context too.

| step | native greedy (top-2) | native, one forward pass | simulator, one forward pass |
|---|---|---|---|
| 0 | El 19.25, Marg 19.0 (E 18.625) | **E** 21.625, Marg 19.5 | **E** 20.75, Marg 20.125, El 19.625 |
| 1 | ise 16.0, ves 14.44 | ise 15.56, ves 13.31 | ise 16.375, iza 13.44 |
| 2 | **Hal 16.0, March 15.9375** (gap 1 bf16 ulp) | **March 15.9375**, Hal 15.19 | Hal 16.25, March 14.5 |
| 3 | vors 27.75 | vors 27.25 | vors 27.375 |
| 4 | en 32.25 | en 32.5 | en 32.25 |
| 5 | , 24.875 . 24.25 | , 25.375 . 23.125 | , 24.25 . 21.25 |
| 6, 7 | who, had | who, had | who, had |

Largest difference of a token both lists name, per step 0-7: native greedy vs native one-pass 3.0, 1.1, 0.8, 0.75, 1.0, 1.1, 0.5, 1.25;
simulator vs native one-pass 0.9, 0.8, 1.4, 2.4, 2.1, 1.9, 0.6, 1.6. The simulator is as far from native as native's two forms are from each other
(this FP8 MoE moves its logits by up to 3 with the shape of the same computation: 89 vs 97 rows). Native's own one-pass form picks " March" at
step 2 and "E" at step 0, where the greedy form picks " Hal" and "El". Every step where the forms disagree has a native gap of at most 0.625
(5 ulps); every step with a gap of 1.5 or more agrees in all three. So "Elise Marchand" (part A, and turbo/docs/qwen4prefill-r29.md under DEFAULTS=0 and
VERIFY) is a choice native itself makes in its other form: a tie, as is the simulator's greedy text in this round, "Elskja Mortensdatter" (the
defaults, one run: step 0 E 19.75 / Marg 19.375 / El 19.125, where native's greedy gap El-Marg is 0.25 = 2 ulps). Part N's warm token (q4n.sh, trained route directory, defaults: id 36 "E" where native and the cold run give 6374 "El") is step 0 of this table:
native's greedy gap there is El 19.25 over E 18.625 = 0.625 = 5 bf16 ulps (2^-3 at [16, 32)), with Marg 2 ulps behind El, and native's own
one-pass form picks E (21.625, El not even in its top 3). So id 36 is also a choice native makes in its other form: a near-tie inside native's
spread, not an error (and part N's final ids match native's). A tie-aware verify of Qwen4 needs
a tolerance of native's own spread (about 3 logits here), not of a few ulps: the 8-ulp `--tol` of section 3 is for mini-B, where native's two
forms agree to the bit.

## 5. Rows: defaults, A/A, SAFEWARM, WARMLOCK=0, DEFAULTS=0 (simulated a10g)

`rot.sh`, 2 training runs per variant (not counted), then rounds of one run per variant, order rotated; `table.py` (tie-aware verdicts, the old
count, prefill and decode medians [min, max] of the kept runs; vs = the change of the median against dflt). dflt2 is the A/A control, d0 =
`VGPU_HOST_GPU_DEFAULTS=0`, sw = `SAFEWARM=1`, wl0 = `WARMLOCK=0`. Final-logit error (worst |diff| / largest logit) of the kept runs in the
last column: how many runs at each value.
Data (each run's STEP/RESULT/summary lines as `.steps`, the CMP lines, the ids): `scripts/r34-keepfix/data/{a10g,rtx}/`; every table
here is `table.py <dir> <dir>/<row>-native.steps [--row mini-h2048]` over it; Qwen4's lines in `data/qwen4/`.

**A10G rig, mini-B, 20 rounds** (nothing else running; native = h8's native run, same build and rig):

| variant | runs | ok / tie / BAD | old count | divergence step (native gap) | worst ulps before | prefill s | vs dflt | decode tok/s | vs dflt | final-logit error |
|---|---|---|---|---|---|---|---|---|---|---|
| dflt | 20 | 18 / 2 / 0 | 2 | 12 (2 ulps) x2 | 3 | 0.845 [0.839, 1.593] | 0 | 15.17 [15.03, 15.39] | 0 | 1.05e-3..1.40e-3 x18, 4.5e-2 x2 |
| dflt2 (A/A) | 20 | 16 / 4 / 0 | 4 | 12 (2) x4 | 2 | 0.847 [0.840, 1.595] | +0.2% | 15.10 [14.92, 15.47] | -0.5% | 1.17e-3..1.40e-3 x16, 4.5e-2 x4 |
| d0 | 20 | 20 / 0 / 0 | 0 | - | 2 | 1.582 [1.566, 2.794] | +87.2% | 8.23 [6.52, 8.50] | -45.8% | 1.17e-3..1.40e-3 |
| sw | 20 | 20 / 0 / 0 | 0 | - | 2 | **0.539** [0.532, 1.585] | **-36.2%** | 15.23 [14.86, 15.55] | +0.4% | **9.36e-4 x18**, 1.05e-3, 1.46e-3 |
| wl0 | 20 | 4 / 16 / 0 | 16 | 12 (2) x16 | 3 | 0.643 [0.634, 1.375] | -24.0% | 15.07 [14.96, 15.49] | -0.7% | 1.17e-3..1.40e-3 x4, 4.5e-2 x16 |

**A10G rig, mini-h2048 (bf16 logits), 10 rounds:**

| variant | runs | ok / tie / BAD | old count | worst ulps (bf16) | prefill s | vs dflt | decode tok/s | vs dflt | final-logit error |
|---|---|---|---|---|---|---|---|---|---|
| dflt | 10 | 10 / 0 / 0 | 10 | 2 | 0.759 [0.755, 0.971] | 0 | 24.29 [12.21, 25.34] | 0 | 1.01e-2..1.26e-2 |
| dflt2 | 10 | 10 / 0 / 0 | 10 | 2 | 0.760 [0.755, 0.971] | +0.2% | 24.30 [12.42, 24.69] | +0.0% | 1.01e-2..1.14e-2 |
| d0 | 10 | 10 / 0 / 0 | 10 | 2 | 1.585 [1.381, 1.593] | +108.8% | 18.53 [17.18, 18.81] | -23.7% | 1.01e-2..1.14e-2 |
| sw | 10 | 10 / 0 / 0 | 1 | 2 | **0.495** [0.485, 0.764] | **-34.8%** | 25.09 [12.36, 25.61] | +3.3% | **0 (native's bits) x8**, 7.6e-3, 1.01e-2 |
| wl0 | 10 | 10 / 0 / 0 | 10 | 2 | 0.596 [0.591, 0.800] | -21.5% | 24.60 [14.30, 25.95] | +1.3% | 1.01e-2..1.14e-2 |

(mini-h2048's 1.01e-2 is the level every round has reported for it, with native's ids: turbo/docs/cut5090-r33.md, firstfwd-r30.md. The old 1e-2 line
calls all of them bad; no step of any run differs from native by more than 2 bf16 ulps or picks another token.)

**RTX rig, mini-B, 20 rounds, verify** (a Qwen4 run shared the card and CPUs 8-15 for part of this campaign, so its times are not used):

| variant | runs | ok / tie / BAD | old count | divergence step (native gap) | worst ulps before | final-logit error |
|---|---|---|---|---|---|---|
| dflt | 20 | 20 / 0 / 0 | 0 | - | 2.5 | 1.17e-3..1.64e-3 |
| dflt2 | 20 | 19 / 1 / 0 | 1 | 12 (1 ulp) | 2.5 | 1.17e-3..1.64e-3, 4.5e-2 |
| d0 | 20 | 20 / 0 / 0 | 0 | - | 3 | 1.11e-3..1.64e-3 |
| sw | 20 | 20 / 0 / 0 | 0 | - | 2.5 | 9.93e-4 x8, 1.05e-3..1.64e-3 |
| wl0 | 20 | 15 / 5 / 0 | 5 | 12 (1) x5 | 2.5 | 1.05e-3..1.64e-3, 4.5e-2 x5 |

**RTX rig, mini-B, 10 rounds, timing** (nothing else running):

| variant | runs | ok / tie / BAD | old count | prefill s | vs dflt | decode tok/s | vs dflt | final-logit error |
|---|---|---|---|---|---|---|---|---|
| dflt | 10 | 10 / 0 / 0 | 0 | 1.728 [1.275, 4.903] | 0 | 14.10 [11.67, 14.32] | 0 | 1.23e-3..1.64e-3 |
| dflt2 (A/A) | 10 | 10 / 0 / 0 | 0 | 1.728 [1.280, 4.220] | +0.1% | 14.07 [11.47, 14.24] | -0.2% | 1.17e-3..1.64e-3 |
| d0 | 10 | 10 / 0 / 0 | 0 | 2.103 [1.706, 2.110] | +21.8% | 14.05 [9.76, 14.18] | -0.3% | 1.11e-3..1.43e-3 |
| sw | 10 | 9 / 1 / 0 | 1 | **1.177** [1.086, 3.654] | **-31.8%** | 14.24 [11.56, 14.47] | +1.0% | 9.35e-4..1.64e-3, 4.5e-2 (the tie, step 12, 1 ulp) |
| wl0 | 10 | 10 / 0 / 0 | 0 | 1.207 [1.195, 3.722] | -30.2% | 14.19 [11.37, 14.41] | +0.6% | 1.11e-3..1.64e-3 |

**RTX rig, mini-h2048, 8 rounds, timing** (DEFAULTS=0 left out: section 6):

| variant | runs | ok / tie / BAD | old count | worst ulps (bf16) | prefill s | vs dflt | decode tok/s | vs dflt | final-logit error |
|---|---|---|---|---|---|---|---|---|---|
| dflt | 8 | 8 / 0 / 0 | 0 | 2 | 0.536 [0.525, 0.543] | 0 | 28.08 [26.96, 28.66] | 0 | 8.84e-3 x8 |
| dflt2 (A/A) | 8 | 8 / 0 / 0 | 0 | 2 | 0.538 [0.531, 1.239] | +0.5% | 27.83 [2.87, 28.26] | -0.9% | 8.84e-3 x8 |
| sw | 8 | 8 / 0 / 0 | 0 | 2 | 0.531 [0.523, 0.541] | -0.8% | 27.77 [26.08, 29.22] | -1.1% | 8.84e-3 x8 |
| wl0 | 8 | 8 / 0 / 0 | 0 | 2 | 0.536 [0.525, 0.718] | +0.1% | 27.49 [25.96, 28.60] | -2.1% | 8.84e-3 x8 |

(On the RTX mini-h2048's warms are not on its prefill's path: no variant moves, as in part D's table.)

- **0 BAD in 332 kept runs** (A10G 150, RTX 182). Every divergence is at decode step 12, with every earlier step within 3 ulps of native: all ties.
- **WARMLOCK=0** ties 16/20 (A10G) and 5/20 (RTX), with no step before 12 more than 3 ulps off and no run with a large-margin divergence. So the
  "19/20 bad without the lock, 0/20 with it" of round 33 (turbo/docs/allids-r33.md 3, the same 4.49-4.54e-2 in every bad run) was this tie as well. The
  lock fixed no wrong arithmetic on mini-B: what it changes is which products of a shape run through which path. While a shape is warming, patch
  0061 sends its products to patch 0029's own GEMM (`lib_warm_fits`), and after the warm to cuBLAS; when the warms finish relative to the program's
  calls decides how many products take each path, and the two round differently. The lock makes that timing steady (likely explanation, not
  measured per product). It is a 0.43-0.55 s cost (A10G 0.20 s here, RTX 0.52 s: dflt vs wl0 prefill) that buys a steadier rounding, not
  correctness. With SAFEWARM on, every recorded shape is warm before the program starts, so the lock has nothing left to order in a steady run
  (it still covers shapes the record lacks).
- **SAFEWARM=1**: 0 BAD, 0 ties on the A10G (20/20 ok), 1 tie in 30 on the RTX. On mini-B its products round the same way almost every run
  (9.36e-4 in 18/20 on the A10G), and on mini-h2048 8/10 runs give **native's exact bits**: with every shape warm before the first product, every
  product takes cuBLAS, as native does. Prefill -36% (A10G) and -32% (RTX) against the defaults, faster than WARMLOCK=0. Proposed as the default
  (turbo/docs/safewarm-r34.md 4).

## 6. Proofs and what was not done

No overlay change on this branch (no patch 0134): `turbo/tools/check.sh` passes on the branch head (615 files), `git diff origin/r34-pr --
turbo engine` is empty, so the 140-file proof, the stand-in suites and the unit tests are r34-pr's own (not rerun here). The debug hooks
(`scripts/r34-keepfix/diag.py`) were applied to the rigs' build trees only, and the rigs' trees were restored and rebuilt clean
(`R34H_NOSITE` absent from `libcudart.so.13.0`) before every row of section 5.

Not done, because there is no fix: the fix-cost rows and the granite/llama 10-run checks under a fix. Not done: Qwen4 under SAFEWARM or
WARMLOCK=0 (one simulated Qwen4 run takes 15-25 min), Qwen4 on the A10G (does not fit), a tie-aware verify of Qwen4 runs in numbers (its
tolerance would be native's own 3-logit spread, section 4), part D's hook masks (`R34D=1,2,6`: their meaning went with part D's build tree).
DEFAULTS=0 on the RTX with mini-h2048 was dropped from the RTX timing: one of its training runs (the series' second) decoded at one token every 1-2 minutes, one
CPU thread busy, and was stopped after step 10 (`data/rtx/d0-slow-h2048.steps`; cause not looked at: DEFAULTS=0 is the old control), and the RTX mini-B d0 series had one 45 s prefill; the A10G rows
carry the DEFAULTS=0 control.

## 7. Part D's bisection, for the record (RTX rig, simulated a10g unless said, 10 or 20 runs; bad = final logits > 1e-2 off native's)

All of these are counts of the step-12 tie: each bad run had the same 4.48-4.55e-2 and the same ids.

| variant (with SAFEWARM=1 unless said) | runs | bad |
|---|---|---|
| base (SAFEWARM=1) | 10 | 0 |
| LAUNCHQ=0 | 10 | 0 |
| GEMM=0 | 10 | 1 |
| LIBQ=0 | 10 | 1 |
| R34D_NOSEEN=1 (hook build) | 10 | 0 |
| ALL=1 | 10 | 0 |
| ALL=1, SAFEWARM=0 | 10 | 0 |
| LIBS_WARM=0, SAFEWARM=0 | 20 | 1 |
| WATCH=0 | 20 | 0 |
| KEEP=0 | 9 | 0 |
| THP off for the process (`nothp.py`) | 20 | 4 |
| R34D_KEEPCHECK=1 (hook build) | 20 | 0 (and 0/20 again from a THP-off route directory) |
| hook build, SAFEWARM=queue, R34D=0 / 1 / 2 / 6 | 10 each | 0 / 1 / 2 / 0 |
| `repeat.sh`: defaults, simulated a10g / rtx-pro-6000-server | 20 / 20 | 0 / 0 |
| `repeat.sh`: SAFEWARM=1, a10g / rtx | 20 / 20 | 3 / 4 |
| `repeat.sh`: SAFEWARM=queue, a10g / rtx | 20 / 20 | 3 / 1 |

With 1-4 ties in 20 for most variants, a 0/10 or 0/20 row is not evidence on its own (P(0/20) at a 15% rate is 4%); taken together they made the
watch look guilty only because WATCH=0 and KEEP=0 send no product to the card.
