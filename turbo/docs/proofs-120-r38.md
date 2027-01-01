# What round 37 left open on an sm_120 card (round 38 part E2)

Rig: AWS g7e, RTX PRO 6000 Blackwell Server Edition (96 GB), 16 vCPUs, programs on 8 of them, driver 620.70.10, PyTorch 2.14.1 with CUDA 13.0, 2026-12-28, nothing else on it. The card's own profile. Base: 53f9e0177 (the turbo code of
79220eba4). "Older head": 7c6f8765b. Background: `turbo/docs/headproof-120-r37.md`. Scripts: `scripts/r38-proofs-120/`. Numbers: `docs/proofs-120-r38-data/`.

| question | answer |
|---|---|
| Which default costs resnet18 inference 1.7 % and the spmv chain 2 %? | None that can be shown. With more runs the losses are 0.6 and 0.7 %, inside the spread |
| Do GPT training runs differ from native in the last bits more often than before? | No: 3 of 49 on both heads, 2 of 49 natively |
| Does `QUEUES=auto` ask for two queues here? | Yes, in every PyTorch program |
| The trim guard, `CUTGUARD`, on this card | It works. One defect found and fixed: a full card was written down as a bad image. **Now a default** |

## 1. The two small losses

ms, median [min, max] of the kept runs, order rotated. `q1`: `QUEUES=1`. `u0`: `UNBACK=0`. `f0`: `UNBACK_FILL=0`.

| variant | resnet18 inference, 2,000 calls (15 kept) | spmv_chain (20 kept) | spmv_chain again (40 kept) |
|---|---|---|---|
| native | 0.547 [0.536, 0.557] | 0.2438 [0.2406, 0.2480] | |
| older head | 0.757 [0.744, 0.765] | 0.3043 [0.2978, 0.3146] | 0.3043 [0.2983, 0.3137] |
| defaults | 0.762 [0.743, 0.777] | 0.3060 [0.2989, 0.3132] | 0.3066 [0.3000, 0.3152] |
| defaults again (A/A) | 0.762 [0.744, 0.781] | 0.3073 [0.3011, 0.3138] | 0.3064 [0.2973, 0.3180] |
| `q1` | 0.761 [0.747, 0.772] | 0.3053 [0.2987, 0.3137] | |
| `u0` | 0.761 [0.745, 0.775] | 0.3037 [0.2981, 0.3096] | 0.3063 [0.2972, 0.3115] |
| both | 0.765 [0.746, 0.774] | 0.3039 [0.2986, 0.3122] | |
| `f0` | 0.764 [0.743, 0.776] | 0.3059 [0.2994, 0.3150] | |

In the first spmv_chain series `UNBACK=0` was 0.8 % faster round by round (95 % interval 0.3 to 1.7 %), the only variant whose interval left out 0. The 40 fresh rounds, run to check that, give 0.4 % (-0.1 to 1.1 %). The older head is 0.6 % (resnet18)
and 0.7 to 0.8 % (chain) faster, and those intervals include 0 too. A loss below 1 % cannot be excluded. There is nothing here to change.

## 2. GPT training, last bits

`first36.py gpt`, 49 runs a variant (1 warm, 48 kept), against native's first run:

| variant | runs that differ | which | largest difference of the weights |
|---|---|---|---|
| native | 2 | 17, 42 | 1.8e-06 |
| older head | 3 | 3, 30, 47 | 1.7e-05 |
| defaults | 3 | 3, 6, 43 | 1.7e-05 |
| `QUEUES=1` | 3 | 3, 46, 49 | 1.7e-05 |
| `UNBACK=0` | 1 | 3 | 1.2e-05 |

Run 3 differs in all four: it is the router's trial of the CPU plan, with 18 or 19 launches in the simulator. Without it turbo differs in 0 to 2 of 48 runs and native in 2 of 48. The new defaults do not make it more frequent.

## 3. The queues

The engine says what it asked the driver for (`VGPU_HOST_GPU_LOG=1`): 2 in PyTorch programs, with a convolution or without, 1 with `QUEUES=1` and on the older head. A plain CUDA program gets 1, with `--preload` and without. A bare Python under
`--preload` gets 2 although it never loads cuDNN: `--preload` brings in all of the simulator's libraries when the program names none, its cuDNN too. By `turbo/docs/queues-r36.md` that costs a process 17 ms on an A10G; it was left as it is.

## 4. The trim guard

**The card test** (`crash.sh`: images made wrong on purpose, `turbo/docs/cutguard-r36.md` section 2) passes on the base with the switch set, and on both later trees. Without the guard the program dies of SIGSEGV; with it the output is the good run's, and the next run starts no
helper.

**Cost**, seconds of a first run from empty caches, 5 series, median [min, max]; `CUTGUARD` as a default (19730ceb7) against the base:

| program | native | base | base again | guard on |
|---|---|---|---|---|
| resnet18 | 10.87 [10.87, 10.88] | 8.02 [7.95, 8.07] | 8.02 [8.01, 8.02] | 8.13 [8.12, 8.14] |
| 6-layer encoder | 8.32 [8.31, 8.32] | 6.73 [6.71, 6.77] | 6.75 [6.71, 6.77] | 6.87 [6.84, 6.88] |
| GPT training | 17.41 [17.35, 17.47] | 9.39 [9.37, 9.42] | 9.40 [9.37, 9.41] | 9.71 [9.67, 9.76] |
| mini-B | 19.64 [19.62, 19.66] | 19.40 [19.35, 19.47] | 19.48 [19.39, 19.50] | 19.93 [19.88, 20.04] |
| mini-h2048 | 19.35 [19.34, 19.37] | 18.25 [18.19, 18.31] | 18.29 [18.22, 18.34] | 18.71 [18.65, 18.80] |

That is 0.1 to 0.5 s, once per program and driver. Runs 2 to 7 start no helper and cost the same within the spread; the router makes the same choices (five 7-run series each of mini-B, mini-h2048 and resnet50, on the base with the switch set). In those 105 runs, 505
images were tried and none was refused. The helper takes 690 MiB of card memory while it works.

### A card that is nearly full

Not tried in round 36. Another process holds all but N MiB; resnet50, two runs on the full card, then two with the card free, two series. Wall seconds, first series (the second agrees within 0.1 s; `fullcard.tsv`):

| free MiB | guard off: run 1, run 2 | guard, before the fix: run 1, run 2, free again | guard, fixed: run 1, run 2, free again |
|---|---|---|---|
| 1,000 | 8.97, 3.50 | 10.01, 3.65, 2.26 | 9.95, 3.64, 2.16 |
| 1,300 | 7.37, 1.97 | 11.41, 2.23, 2.28 | 11.21, 2.22, 2.25 |
| 1,450 | 7.38, 1.96 | 12.30, 2.20, 2.23 | 12.32, 2.24, 2.17 |
| 1,600 | 7.38, 1.96 | 10.80, 2.14, 2.10 | 10.43, 2.23, 2.15 |
| 1,800 | 7.39, 1.95 | 8.24, 2.11, 2.06 | 8.19, 2.11, 2.02 |
| 2,100 | 7.35, 1.98 | 7.53, 1.96, 2.04 | 7.56, 1.95, 2.02 |

- **The defect:** a load that failed because the card had no memory left was written to the verdict file as a refusal. At 1,600 MiB three good images were marked bad, and with that the program used no trimmed images again, also with the card free (2.14 s a run
  against 1.99 with the fix, in the last run).
- **The fix** (19730ceb7): the driver's out-of-memory error gives no verdict (`stop=card_full`). The next run with room tries the images again and all five are good. Unit test `a_full_card_says_nothing_about_a_cut`.
- **What stays:** without a verdict the guard uses no trimmed image in that run, by its own rule. So a first run on a nearly full card takes up to 5 s longer, and later ones 0.1 to 0.3 s, until the images have been tried once. At 1,450 and 1,800 MiB
  the helper's own memory also sends 294 and 336 of the first run's 403 launches to the simulator. The output was the same as without the guard in every run. In exclusive-process mode the helper cannot start either: 11.2 s against 7.4, later 2.2 against 2.0 (measured on 05d091389).

## 5. `CUTGUARD` as a default

Commit 05d091389 puts the name in the defaults list (one line) and changes the two unit tests that held it to be off; 19730ceb7 is the fix. Without the default, revert 05d091389 alone: the fix stands by itself.

For it: a driver that crashes on a trimmed image takes the user's process with it, nothing else catches that, and the cost is paid once. Against it: the full card above.

| proof on 19730ceb7, built from empty, against 53f9e0177 | result |
|---|---|
| unit tests, nothing set / `DEFAULTS=0` | 218 of 218 / 218 of 218 |
| stand-in suites, nothing set | 29 of 29 |
| 140 files, nothing set / `DEFAULTS=0` | 0 / 0 different, no non-zero exit |
| card test | `CRASH_OK` |

The same proofs passed on 05d091389. Settled rows on 19730ceb7, ms, 5 kept runs (2 warm; the first three rows 4), median [min, max]:

| row | native | base | base again | new | new again |
|---|---|---|---|---|---|
| mini-B, a token | 21.00 [20.74, 21.34] | 25.52 [25.30, 25.89] | 25.58 [25.46, 25.87] | 25.61 [25.18, 25.79] | 25.44 [25.40, 25.53] |
| mini-h2048, a token | 13.22 [13.18, 13.49] | 17.84 [17.70, 33.09] | 17.71 [17.57, 17.75] | 17.85 [17.65, 34.81] | 17.93 [17.88, 35.03] |
| GPT training | 20.28 [20.28, 20.30] | 20.81 [20.80, 20.84] | 20.83 [20.82, 20.84] | 20.82 [20.82, 20.84] | 20.84 [20.82, 20.85] |
| convnext_tiny training | 32.68 [32.65, 32.72] | 34.14 [34.11, 34.22] | 34.18 [34.10, 34.21] | 34.09 [34.06, 34.20] | 34.14 [34.08, 34.19] |
| resnet18 training | 5.72 [5.67, 5.80] | 6.30 [6.28, 6.33] | 6.32 [6.30, 6.34] | 6.32 [6.31, 6.34] | 6.31 [6.29, 6.34] |
| resnet18 inference | 0.549 [0.547, 0.552] | 0.762 [0.750, 0.770] | 0.766 [0.762, 0.771] | 0.766 [0.763, 0.772] | 0.755 [0.748, 0.772] |

mini-B and mini-h2048 pass the tie-aware check in every run; resnet18 inference has native's bytes. The `DEFAULTS=0` control ran on 05d091389 (`output.md`, run3): mini-B 85.9, mini-h2048 34.5, GPT 9,263 ms. It has the guard off, so the fix does not touch it.

The suites and the 140 files use no sm_100+ card: they show that nothing else changes. The guard itself rests on its unit test and the card test.

## 6. Not tested

Any other driver than 620.70.10, any other sm_100+ card, several cards, Ollama with the guard, and a model that itself fills the card (here another process did). `CUTGUARD` on 53f9e0177 was not tried with a full card, but 05d091389 has the same code.
