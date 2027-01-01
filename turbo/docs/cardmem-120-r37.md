# CARDMEM as a default, measured on an sm_120 card (round 37, part B)

Branch `r37-cardmem-120`. `VGPU_HOST_GPU_CARDMEM` (patch 0185, turbo/docs/gcnfno-r36.md) had been measured on an A10G only. Rig here: g7e.2xlarge (RTX PRO 6000, sm_120, 8 vCPUs, 62 GB, driver
620.70.10, PyTorch for CUDA 13.0). Scripts `scripts/r37-cardmem-120/`, data `docs/cardmem-120-r37-data/`.

**Recommendation: make it a default**, with the new part `lazy`. The branch as handed over has it OFF, because that decision also needs part C's result; reverting commit 5e1e147ae puts it in both
default lists. Every program it was made for gains on this card too, nothing measured got slower,
outputs do not change, and with an older card simulated `lazy` turns no gain into 3 to 17%.

What changed in the code: the part `lazy` (below); the `cardmem` stand-in suite; and `0197-streakstub.patch`, which only touches two timing steps of the `stub` suite.

## Rows, the card's own profile

A training step's (or call's) time in ms, median [min, max] of 5 kept runs after 2 warm ones, order rotated, a warm compile cache before every series. "off" is main 9b78cfb09 with nothing set,
"on" the same tree with CARDMEM a default and nothing set (`own.tsv`; `policy.tsv` has each run's plan and `kept_history`):

| program | native | off | off, A/A | on | on, A/A | off/on | on/native | defaults 0 |
|---|---|---|---|---|---|---|---|---|
| gcn_train | 1.272 [1.267, 1.283] | 3.794 [3.742, 3.856] | 3.836 [3.755, 3.858] | 1.722 [1.702, 1.735] | 1.703 [1.696, 1.721] | 2.20 | 1.35 | 804 |
| gat_train | 1.262 [1.261, 1.266] | 2.713 [2.689, 2.736] | 2.739 [2.718, 2.752] | 1.768 [1.752, 1.796] | 1.790 [1.750, 1.802] | 1.53 | 1.40 | 1330 |
| fno_train | 0.565 [0.547, 0.583] | 4.740 [4.687, 4.834] | 4.725 [4.692, 4.788] | 0.786 [0.777, 0.793] | 0.775 [0.767, 0.784] | 6.03 | 1.39 | 60.3 |
| spectral_train | 2.521 [2.454, 2.610] | 3.732 [3.712, 3.751] | 3.749 [3.707, 3.752] | 3.536 [3.495, 3.586] | 3.544 [3.526, 3.609] | 1.06 | 1.40 | 311 |
| irfft2 | 0.029 | 2.127 [2.118, 2.188] | 2.128 [2.096, 2.167] | 0.141 [0.140, 0.145] | 0.144 [0.141, 0.149] | 15.1 | 4.9 | 11.5 |
| spmm_csc | 0.279 | 4.001 [3.951, 4.075] | 4.000 [3.974, 4.016] | 0.320 [0.313, 0.336] | 0.324 [0.318, 0.329] | 12.5 | 1.15 | 278 |
| gpt_train | 3.960 [3.949, 3.973] | 6.455 [6.442, 6.457] | 6.475 [6.356, 6.497] | 4.418 [4.401, 4.430] | 4.418 [4.402, 4.426] | 1.46 | 1.12 | 1843 |
| convnext_tiny_train | 32.92 [32.89, 32.96] | 39.94 [39.76, 40.09] | 39.87 [39.76, 39.92] | 34.52 [34.49, 34.61] | 34.55 [34.46, 34.59] | 1.16 | 1.05 | 11303 |
| resnet18_train | 5.730 [5.705, 5.744] | 6.496 [6.488, 6.522] | 6.496 [6.482, 6.528] | 6.488 [6.464, 6.496] | 6.486 [6.476, 6.508] | 1.00 | 1.13 | 5746 |
| matrix_exp | 0.476 | 1.824 | 1.811 | 1.813 | 1.817 | 1.01 | 3.81 | 1.819 |
| spmv_f64 | 0.027 | 0.123 | 0.124 | 0.123 | 0.124 | 1.00 | 4.6 | 1.971 |
| sp_tocsr | 0.014 | 0.018 | 0.018 | 0.018 | 0.018 | 1.00 | 1.3 | 0.022 |

- "defaults 0" (`VGPU_HOST_GPU_DEFAULTS=0`) is the median of 3 runs with no warm ones.
- First runs: gcn_train 9.4 and 8.7 ms off, 1.74 on. gat_train's first two runs (about 1 s a step) and gpt_train's first (1.55 to 1.62 s) are the router's, the same in every variant.
- Errors against native are no larger with the switch on: the same bytes for gcn, fno, irfft2, gpt; at most 7e-9 for gat, 1.4e-7 for spectral, 2.5e-6 off and 1.2e-6 on for convnext. resnet18
  (0.14 to 0.16) is not deterministic natively either. The runs with DEFAULTS=0 make fewer steps, so their errors were not looked into.
- **matrix_exp settled off the card in all four variants**, with a warm cache. Its card trial took 1.13 ms off and 0.73 on, so the row says nothing for or against the switch.

### Language models

| model, unit | native | off | off, A/A | on | on, A/A | defaults 0 |
|---|---|---|---|---|---|---|
| mini-B, ms a token | 19.34 [19.28, 19.38] | 34.41 [34.03, 34.66] | 34.45 [33.77, 35.21] | 29.22 [29.12, 29.42] | 29.23 [29.02, 29.37] | 69.56 |
| mini-h2048, ms a token | 10.27 [10.23, 10.33] | 19.46 [19.16, 19.88] | 19.36 [19.24, 19.61] | 15.64 [15.48, 15.72] | 15.62 [15.54, 15.65] | see "The run that looked hung" |
| Qwen4-35B-A3B FP8, ms a token | 86.85 [85.36, 87.83] | 117.77 [117.04, 120.10] | 117.69 [117.34, 118.57] | 113.39 [111.95, 114.29] | 113.13 [111.68, 113.76] | not run |
| Qwen4, prefill, s | 0.128 | 0.200 | | 0.185 | | not run |
| Ollama qwen3.5:4b, ms a token | 4.654 | 5.492 [5.476, 5.521] | 5.483 | 5.474 [5.460, 5.489] | 5.494 | 6.620 |
| Ollama, prefill, tok/s | 5575 | 3022 [2987, 3089] | 3015 | 3373 [3351, 3384] | 3358 | 1311 |

5 warm and 5 kept runs for the minis. Kept runs give native's ids or text in every row. Qwen4 and Ollama decode with the same text in all runs; Ollama's decode does not change, its prefill is 12%
faster. For Qwen4 "on" is `VGPU_HOST_GPU_CARDMEM=1` on main. Tie-aware check (`margin-own.tsv`): mini-B 12 ok and 2 bad, the bad ones one warm run each with the switch off and on (same tokens, a
top-3 value 15/16 ulp from native, in a run the simulator computed); mini-h2048 8 ok and 6 ties (step 41, native's own gap is 1 ulp), both variants alike.

**With patch 0205 in, mini-B's gain is no longer CARDMEM's**: 29.19 / 29.14 off, 28.79 / 29.13 on. 0205 keeps MEMTRACK on in a run that starts on the card, and its exact reads (11,505 a run) save what
CARDMEM's part `read` saved: 0.1 MiB come back instead of 773.

## Beside lazy pulls: the part `lazy`

Patch 0205 (part K) keeps MEMTRACK on. Its lazy pulls start at the first launch the simulator makes over data the card holds, and from then on `r29thin::wanted` refused THIN's and CARDMEM's copies and
fills for the rest of the run, because a chunk left on the card says Host. That is more than needed:

- while it says Host (from the simulator's launch to the card's next one) `r29thin::card_holds` refuses it chunk by chunk already, and the copy goes the old way;
- once it says Card again it has no host page, and its first touch is answered by a read of the card behind the work queued before it. A copy or fill queued on the card is part of that work, as a launch is.

So `lazy` drops the refusal and changes no bookkeeping. It is on with CARDMEM ("1", "all", or as the default); the five old parts by name leave the old behaviour. Tree e7ce0b75d (r37-pr b142d471e, 0205,
this branch), one binary; "five" is `keep,bar,fill,read,queue` (`lz4-*.tsv`):

| program, profile | native | off | off, A/A | five | on | on, A/A | flips a run | MiB back, off / on |
|---|---|---|---|---|---|---|---|---|
| gcn_train, a10g | 1.275 | 311.4 [309.0, 311.6] | 310.5 | 310.1 | 257.7 [256.4, 258.5] | 257.5 | 125 | 4036 / 1674 |
| spmm_csc, a10g | 0.281 | 290.9 [289.4, 293.0] | 290.7 | 290.6 | 279.7 [276.6, 280.9] | 278.8 | 47 | 1124 / 717 |
| gat_train, a10g | 1.263 | 140.8 [140.2, 141.5] | 140.9 | 140.8 | 136.0 [134.7, 136.8] | 136.5 | 150 | 1221 / 1005 |
| gcn_train, own | 1.278 | 3.790 | 3.829 | 1.717 | 1.709 | 1.708 | 0 | 121 / 8 |
| gat_train, own | 1.266 | 2.683 | 2.679 | 1.816 | 1.797 | 1.802 | 0 | 28 / 0.1 |
| fno_train, own | 0.557 | 4.753 | 4.734 | 0.792 | 0.785 | 0.773 | 0 | 313 / 9 |
| gpt_train, own | 3.960 | 6.453 | 6.432 | 4.431 | 4.429 | 4.438 | 0 | 44 / 19 |
| convnext_tiny_train, own | 32.95 | 39.98 | 39.97 | 34.57 | 34.58 | 34.58 | 0 | 125 / 23 |
| irfft2, own | 0.029 | 2.168 | 2.166 | 0.143 | 0.142 | 0.145 | 0 | 107 / 8 |
| spmm_csc, own | 0.276 | 3.966 | 3.993 | 0.332 | 0.332 | 0.326 | 0 | 399 / 154 |

On the own profile none of these makes a lazy pull, so the gain survives 0205 with or without `lazy`. A second part, `side`, handed the lazy chunks back to the card before each copy; it did so 192 to 200
times a run and saved nothing (`lz1-a10g.tsv`), so it was taken out.

### With LAUNCHPATH a default too

The joint tree a98e0eeeb (LAUNCHPATH and CARDMEM on), one binary, "off" is `VGPU_HOST_GPU_CARDMEM=0`, 2 warm and 3 kept runs, 5 warm for mini-B (`j-own.tsv`, `j-a10g.tsv`, `j-mini-own.jsonl`):

| program, profile | native | off | on | off/on |
|---|---|---|---|---|
| gcn_train, own | 1.270 [1.258, 1.275] | 3.693 [3.690, 3.704] | 1.546 [1.540, 1.548] | 2.39 |
| fno_train, own | 0.562 [0.548, 0.571] | 4.684 [4.673, 4.708] | 0.714 [0.710, 0.723] | 6.56 |
| irfft2, own | 0.029 | 2.150 [2.132, 2.168] | 0.140 [0.139, 0.141] | 15.4 |
| spmm_csc, own | 0.276 [0.275, 0.282] | 3.960 [3.922, 4.041] | 0.290 [0.289, 0.291] | 13.7 |
| gcn_train, a10g | 1.286 [1.268, 1.288] | 312.6 [311.1, 312.6] | 258.0 [257.9, 258.9] | 1.21 |
| mini-B, own, ms a token | 19.45 [19.26, 19.54] | 23.20 [23.15, 23.68] | 23.48 [23.44, 23.58] | 0.99 |

Outputs are the same with the switch on and off for all of them, and mini-B's ids are native's in every run. mini-B gains nothing from CARDMEM here.

mini-B's first runs differ from one new route directory to the next, not with the switch (`j-start.tsv`, four more pairs, and the row above). Either the first cold run is chosen for the card and the second run is at full
speed (whole runs of about 8, 4.7, 5.6 s), or it is chosen for the CPU and three runs stay on the simulator (about 9.7, 9.0, 8.0 s) before the fourth goes to the card. With CARDMEM off the slow start came 3 times in 5, with
it on 4 in 5: too few to tell the two apart. One pair with the switch on had a fourth run with 5,792 simulated launches (43 ms a token); why was not looked into.

## With an older card simulated

On main a card runs another architecture's cub and thrust kernels with that architecture's sizes (part D, patch 0199), so these rows are on r37-pr 7bb03ca8b, which has the fix. 5 kept runs, CARDMEM only
(before `lazy`), a10g profile (`a10g.tsv`): fno_train 0.884 -> 0.781, irfft2 2.154 -> 0.144, spectral_train 3.730 -> 3.516, resnet18_train 7.642 -> 7.625 (no change). gpt_train goes back to the simulator from
its fourth run (about 970 ms in every variant). gcn, gat and spmm_csc: no gain, see the section above for them with `lazy`. mini-B: about 68 ms a token in every variant, settled off the card.

What 0199 costs here (`tile-*.tsv`, CARDMEM off): gcn_train 119.0 on main and 310.9 with it (t4: 142.1 and 350.8), spmm_csc 280.3 and 291.7, gat_train 214.4 and 214.3. Main's outputs were right in these three.
The time is the sort kernels run by the simulator (gcn: 5.4 s of simulated kernels, 1.6 s of pulls), not the copying.

mini-B with a10g simulated, on the joint tree (r37-pr b1c91a7e0 with LAUNCHPATH a default, part K's ddadba575): the first runs of a new route directory include two card trials. The decode figure hides
their cost, which falls in the prefill or in the decode depending on where the trial ends (CARDMEM off; on is the same; `j-mini-a10g.tsv`, `lz4-mini-a10g.tsv`, `mini-a10g.tsv`):

| tree | whole run, the two trials, s | decode, ms a token |
|---|---|---|
| r37-pr 7bb03ca8b, before 0205 | 16.7, 16.7 | 68.7, 70.3 |
| e7ce0b75d, 0205 as first written | 37.7, 40.0 | 510, 546 |
| joint tree, 0205 following the policy | 11.1, 12.4 | 94.8, 115.0 |

A settled run takes 7.8 s and 66 to 69 ms a token.

## The `stub` suite's failure

Part V7 saw the streak check of `run_host_gpu_stub.sh` fail twice in exact mode and never again. It is the check, not CARDMEM: it happens on main with the switch unset. Steps 24 and 25 count which launches of a
tiny kernel, `bump`, are sent by the streak rule. If a busy host makes both first launches take 40 us or more (usual: 4 to 14), the size rule sends the kernel by itself and the count is off. The logs of two
failures show estimates of 0.065 and 0.043 ms (`stub-why.tsv`). The other way round, one card launch of `bump` that takes 9 or 16 ms instead of 0.014 makes the rule keep the next ones (seen twice in the
kept logs). Both are the rules doing what they should with a time the host made wrong.

Loops of the two steps taken out of the suite, 8 at once, 480 runs a cell (`stub-loops.tsv`, tree e7ce0b75d):

| step | CARDMEM | nothing else running | beside 8 busy processes |
|---|---|---|---|
| 24 | unset (off) | 2 failed | 3 failed |
| 24 | 1 | 2 failed | 1 failed |
| 25 | unset (off) | 0 | 0 |
| 25 | 1 | 0 | 0 |

These runs set `VGPU_HOST_GPU_DEFAULTS=0`, as the suite does, so "unset" is CARDMEM off. On main (9b78cfb09), beside a build, 480 runs of each step had 1 failure of step 24 and 1 of step 25, and an earlier 200
had 2 and 1. That is up to 1% of the runs on a loaded host, with the switch or without.

0197 makes step 24 run again, up to 5 times, only when its log shows a busy host (either sign above), and gives step 25 `VGPU_HOST_GPU_SHORT=0`, so that nothing but the rule it tests can send the kernel. Its first
form did not know the second sign and still failed 3 of 480 loops beside 8 busy processes; with it, on 5e1e147ae, 480 loops
of steps 24 to 26 beside 8 busy processes had no failure (`stub-fixed24.tsv`).

## The run that looked hung

mini-h2048 with `VGPU_HOST_GPU_DEFAULTS=0` stops answering in the second run of a new route directory: 1 of 10 runs on main, on this branch and on the merged tree, each time run 2 (`hang.tsv`, a 300 s watchdog).
It is slow, not stuck. The stack is a pull for a simulated launch (`reset_for_simulator`, `pull_chunks`) under `nonzero`, and with fewer tokens the run ends: 95, 134 and 196 s for 1, 2 and 4 new tokens, about 35 s
a token, so about 38 minutes for 64 (extrapolated). It is the router's card trial: 490 refused launches brought back 374 GiB. Main has this too; it needs the defaults off, and it was not fixed here.

## Proofs

All the proofs below ran after a merge of r37-pr, on this rig. `proofs.tsv` has the result lines.

| tree | what it is | units | stand-in suites | 140 files |
|---|---|---|---|---|
| mrg3, a19a853b3 | r37-pr 7bb03ca8b, CARDMEM a default, before `lazy` | 208 of 208 | 22 of 22 with it unset, 0 and 1 | 0 different unset, CARDMEM=0, DEFAULTS=0 |
| mrg4, e7ce0b75d | r37-pr b142d471e, 0205, `lazy`, CARDMEM a default | 210 of 210 | 22 of 23 in all three: `cardmem` (below) | 0 different in the same three |
| mrg6, a98e0eeeb | r37-pr b1c91a7e0, ddadba575, CARDMEM a default | 210 of 210 | 23 of 23 unset | 0 different unset, DEFAULTS=0 |
| **mrg7, 5e1e147ae** | **the same with CARDMEM off: the commit to fold** | 210 of 210 | 23 of 23 unset | 0 different unset, DEFAULTS=0 |
| mrg8, the merge of r37-pr e783139b3 | mrg7 and part V's AMD files | 211 of 211 | 23 of 23 unset | 0 different unset |

The 140 files are compared with r37-pr itself (mrg3: 7bb03ca8b; the others: b142d471e with 0205 as first written). mrg4's failure was the suite's own check `simall`, written while the part `side` existed; it was
corrected and passed 10 of 10, then 3 of 3 on mrg6 and mrg7. mrg6 ran with the `stub` script of 9d7dab7bb.

## Not tested

- With LAUNCHPATH on: gat, gpt, convnext, spectral, Qwen4 and Ollama. With `lazy`: t4 profile rows. Not at all: Ollama with a10g simulated, gcn with part D's merge sort admitted.
- One driver, one PyTorch, one sm_120 card. The A10G rows are round 36's; `lazy` has no A10G rows.
- Qwen4: no cold run (its first training needs more host memory than this rig's 62 GB) and no DEFAULTS=0 row.
- mini-h2048 with DEFAULTS=0 has no kept rows (above).
