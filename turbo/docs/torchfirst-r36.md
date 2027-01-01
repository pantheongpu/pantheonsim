# TORCHFIRST: a PyTorch program's first run starts on the card (round 36, part L5)

`VGPU_HOST_GPU_TORCHFIRST=1`, patch `turbo/patches/0176-torchfirst.patch`. Off unless set. Rig: one A10G (sm_86, 24 GB), 8 vCPU,
2026-12-23. "Measured" numbers are from this rig; anything else is marked inferred.

With the switch on, the first run of a PyTorch program without a convolution starts on the card instead of in the simulator. Whole first run, seconds, median of 3
[min, max], defaults against switch on:

| program | native | defaults | A/A | switch on |
|---|---|---|---|---|
| 6-layer GPT, 20 training steps | 5.56 [5.55, 9.08] | 220.65 [219.70, 220.77] | 220.83 [219.17, 221.38] | 5.87 [5.85, 6.06] |
| encoder inference, 20 passes | 2.20 [2.17, 2.23] | 14.08 [13.94, 14.19] | 14.08 [13.89, 14.23] | 2.32 [2.30, 2.32] |
| MLP, 30 training steps | 3.83 [3.82, 3.83] | 12.08 [12.02, 12.20] | 12.14 [12.04, 12.16] | 4.14 [4.12, 4.14] |
| mini-B generate | 5.93 [5.92, 5.97] | 10.79 [10.73, 12.30] | 10.66 [10.60, 10.89] | 7.71 [7.71, 7.74] |
| mini-h2048 generate | 5.48 [5.01, 5.48] | 7.07 [7.05, 7.08] | 7.08 [7.06, 7.10] | 6.40 [6.36, 6.40] |
| resnet18 eager (control: cuDNN) | 3.98 [3.93, 3.99] | 4.11 [4.09, 4.12] | 4.08 [4.08, 4.11] | 4.08 [4.07, 4.12] |

Runs 4 to 6 are the same with and without it. Recommended: on by default. The costs are in section 3.

## 1. Why a first run stays in the simulator

- TORCHK (patch 0080, 0105) starts the router's card-first admission from one place: `Runtime::lib2_call`, when the card computed a cuDNN, cuFFT, cuSOLVER or
  cuSPARSE call. libtorch being loaded does not count, nor does a cuBLAS call. resnet18 makes a cuDNN call before its first launch, so its first run is
  on the card from launch 0; a transformer or an MLP makes none.
- COLDROUTE (patch 0145) does not choose a route. It keeps work that waited on the driver or on held loads out of a run's price, and gives an ended card
  trial a looser second one. It does nothing for a kernel never seen.
- So the first run is the router's cold run under the size rules: the floor (16,384 threads and 67,108,864 of work), and the cost test, which sets every byte
  the launch would move against a lower bound of the simulator's time. The bound is static (instructions, one pass over the code) and is not corrected by what
  the simulator then takes. Census of the encoder row, 4 passes: 120 of 168 launches kept, 48 as too small and 72 because moving the bytes was priced dearer.
  Its attention kernel took 79 ms a launch in the simulator, 1.90 s in 24 launches.
- The router explores after 2,000 launches and 2 s (`gate_units`, `gate_s`). At about 170 launches a step that is 11 steps for the 6-layer GPT, each of them mostly
  in the simulator.

SIMFLOOR passes the floor for kernels the simulator is slow at, not the cost test, so it does not help here.

## 2. The rule

At start, if `libtorch_cuda.so` is mapped in the process (`dl_iterate_phdr`), the route table has no record of the program and the user set no policy
(`VGPU_HOST_GPU_ROUTE`), the first run goes under the router's card policy from its first launch. This is the policy a later run would try and, on every PyTorch
row here but the tiny-kernel ones, settle on. What it leaves in place and what it adds:

- A launch the card refuses or fails still falls back to the simulator, as under the card policy in any run.
- The run is priced as the card's first run. Until the default has a price of its own: the next run is the card once more, with its loads warm; then the CPU side is tried, held to a tenth of the card's
  run (not a quarter: every PyTorch program pays this trial once). Both are skipped when the first run already predicts the CPU side out. When the CPU side is
  out, the default is not tried.
- Refused kernels between ones the card runs move the memory at each change of side. Patch 0119's rule (64 changes, one per 100 card launches, and the side
  rule says they cost) ends the card policy; the run is then an ordinary cold run and is recorded as one, so the later runs are planned as without the switch.
- A record found late (by data files opened after the start) takes over from the first run's policy.
- Nothing changes for a program without PyTorch or with a record. The switch does no work past start other than one test a launch.

Three variants were measured and dropped:

- waiting for 0.5 s of simulator time before switching: run 1 slower than starting on the card (encoder 3.43 s against 2.32 s, MLP 4.88 s against 4.17 s, one run each);
- recording a backed-off run as a lost card trial: on a simulated T4, run 2 went to the default, 17.3 s, where the card takes 13.2 s;
- trying the CPU side in run 2, held to the first run: a first run is dearer than later ones (h2048 6.39 s against 5.61 s), so in 2 of 3 series the CPU side and the
  default each got whole runs and the program settled at run 7 or later instead of run 4.

## 3. First runs, 3 series of 6 runs from empty route, driver and Triton caches

Tree bed51858f (merged with r36-pr2 at 367320517). Seconds, median [min, max]. "!" marks a trial that was ended early. "Settled" is the first run from which every
later one is within 3% of the median of the last two, by series. All 576 runs exited 0; no launch failed on the card and no module was refused.

| row | variant | run 1 | run 2 | run 3 | runs 4-6 | all | run 1 card/sim | settled at run (by series) | plans, first series | failed / refused / bad exit |
|---|---|---|---|---|---|---|---|---|---|---|
| mlp | native | 3.83 [3.82, 3.83] | 3.83 [3.81, 3.84] | 3.82 [3.82, 3.84] | 3.83 [3.81, 3.86] | 22.96 [22.95, 23.00] | - | 1/1/1 | - | 0 / 0 / 0 |
| mlp | off | 12.08 [12.02, 12.20] | 3.77 [3.76, 3.77] | 4.12 [4.10, 4.13] | 3.75 [3.72, 3.81] | 31.21 [31.12, 31.41] | 0/736 | 4/4/4 | cold:default trial:card trial:cpu! choice:card choice:card choice:card | 0 / 0 / 0 |
| mlp | aa | 12.14 [12.04, 12.16] | 3.75 [3.73, 3.77] | 4.11 [4.08, 4.22] | 3.75 [3.72, 3.79] | 31.26 [31.08, 31.41] | 0/736 | 4/4/4 | cold:default trial:card trial:cpu! choice:card choice:card choice:card | 0 / 0 / 0 |
| mlp | on | 4.14 [4.12, 4.14] | 3.73 [3.73, 3.74] | 4.11 [4.07, 4.12] | 3.76 [3.73, 3.79] | 23.26 [23.17, 23.30] | 736/0 | 4/4/4 | first:card trial:card trial:cpu! choice:card choice:card choice:card | 0 / 0 / 0 |
| enc | native | 2.20 [2.17, 2.23] | 2.18 [2.17, 2.20] | 2.18 [2.17, 2.23] | 2.19 [2.16, 2.21] | 13.11 [13.11, 13.21] | - | 1/1/1 | - | 0 / 0 / 0 |
| enc | off | 14.08 [13.94, 14.19] | 2.25 [2.25, 2.26] | 2.57 [2.55, 2.58] | 2.26 [2.25, 2.27] | 25.68 [25.54, 25.78] | 240/600 | 4/4/4 | cold:default trial:card trial:cpu! choice:card choice:card choice:card | 0 / 0 / 0 |
| enc | aa | 14.08 [13.89, 14.23] | 2.25 [2.25, 2.25] | 2.59 [2.55, 2.59] | 2.26 [2.25, 2.29] | 25.69 [25.48, 25.89] | 240/600 | 4/4/4 | cold:default trial:card trial:cpu! choice:card choice:card choice:card | 0 / 0 / 0 |
| enc | on | 2.32 [2.30, 2.32] | 2.28 [2.25, 2.29] | 2.26 [2.24, 2.29] | 2.26 [2.24, 2.28] | 13.63 [13.54, 13.71] | 840/0 | 1/1/1 | first:card choice:card choice:card choice:card choice:card choice:card | 0 / 0 / 0 |
| resnet18 | native | 3.98 [3.93, 3.99] | 3.96 [3.93, 3.98] | 3.92 [3.92, 3.94] | 3.93 [3.92, 3.94] | 23.64 [23.58, 23.71] | - | 1/1/1 | - | 0 / 0 / 0 |
| resnet18 | off | 4.11 [4.09, 4.12] | 4.04 [4.04, 4.07] | 4.04 [4.03, 4.05] | 4.05 [4.01, 4.08] | 24.34 [24.24, 24.37] | 540/0 | 1/1/1 | torchk torchk torchk torchk torchk torchk | 0 / 0 / 0 |
| resnet18 | aa | 4.08 [4.08, 4.11] | 4.04 [4.03, 4.07] | 4.02 [4.01, 4.09] | 4.07 [4.02, 4.10] | 24.35 [24.24, 24.43] | 540/0 | 1/1/1 | torchk torchk torchk torchk torchk torchk | 0 / 0 / 0 |
| resnet18 | on | 4.08 [4.07, 4.12] | 4.04 [4.01, 4.07] | 4.03 [4.03, 4.05] | 4.03 [4.00, 4.05] | 24.24 [24.17, 24.32] | 540/0 | 1/1/1 | torchk torchk torchk torchk torchk torchk | 0 / 0 / 0 |
| miniB | native | 5.93 [5.92, 5.97] | 5.92 [5.55, 5.96] | 5.94 [5.93, 6.01] | 5.93 [5.49, 5.98] | 35.22 [35.17, 35.76] | - | 1/1/1 | - | 0 / 0 / 0 |
| miniB | off | 10.79 [10.73, 12.30] | 6.80 [6.79, 10.16] | 6.74 [6.73, 7.43] | 6.77 [6.41, 6.79] | 44.59 [44.23, 50.19] | 31200/31463, 22/62641, 30877/31786 | 2/4/2 | cold:card steady:card choice:card choice:card choice:card choice:card | 0 / 0 / 0 |
| miniB | aa | 10.66 [10.60, 10.89] | 6.82 [6.81, 7.03] | 6.76 [6.75, 6.77] | 6.78 [6.73, 6.99] | 44.83 [44.46, 45.03] | 31433/31230, 30088/32575, 31189/31474 | 2/2/3 | cold:card steady:card choice:card choice:card choice:card choice:card | 0 / 0 / 0 |
| miniB | on | 7.71 [7.71, 7.74] | 6.77 [6.70, 6.80] | 7.47 [7.45, 7.47] | 6.79 [6.73, 6.91] | 42.34 [42.17, 42.39] | 62663/0 | 4/4/4 | first:card trial:card trial:cpu! choice:card choice:card choice:card | 0 / 0 / 0 |
| h2048 | native | 5.48 [5.01, 5.48] | 5.47 [5.46, 5.47] | 5.46 [5.45, 5.48] | 5.43 [5.04, 5.47] | 32.30 [32.29, 32.73] | - | 6/1/1 | - | 0 / 0 / 0 |
| h2048 | off | 7.07 [7.05, 7.08] | 5.64 [5.60, 5.66] | 6.26 [6.25, 6.27] | 5.63 [5.59, 5.68] | 35.85 [35.78, 35.97] | 0/19906, 0/19899 | 4/4/4 | cold:default trial:card trial:cpu! choice:card choice:card choice:card | 0 / 0 / 0 |
| h2048 | aa | 7.08 [7.06, 7.10] | 5.64 [5.24, 5.67] | 6.27 [6.25, 6.28] | 5.63 [5.16, 5.65] | 35.86 [35.02, 35.88] | 0/19906 | >6/4/4 | cold:default trial:card trial:cpu! choice:card choice:card choice:card | 0 / 0 / 0 |
| h2048 | on | 6.40 [6.36, 6.40] | 5.62 [5.61, 5.65] | 6.28 [6.27, 6.29] | 5.62 [5.21, 5.66] | 35.13 [34.74, 35.22] | 19899/0 | 4/6/4 | first:card trial:card trial:cpu! choice:card choice:card choice:card | 0 / 0 / 0 |
| tiny | native | 3.69 [3.67, 3.69] | 3.69 [3.67, 3.71] | 3.70 [3.70, 3.71] | 3.69 [3.67, 3.72] | 22.15 [22.14, 22.16] | - | 1/1/1 | - | 0 / 0 / 0 |
| tiny | off | 4.00 [3.99, 4.04] | 4.10 [4.09, 4.10] | 3.66 [3.65, 3.71] | 3.72 [3.66, 3.81] | 22.93 [22.90, 23.08] | 0/3608 | 3/3/3 | cold:default trial:card trial:cpu trial:default trial:card trial:cpu | 0 / 0 / 0 |
| tiny | aa | 4.00 [3.99, 4.01] | 4.11 [4.06, 4.11] | 3.66 [3.62, 3.67] | 3.75 [3.65, 4.01] | 23.00 [22.82, 23.29] | 0/3608 | 3/>6/3 | cold:default trial:card trial:cpu trial:default trial:card choice:cpu | 0 / 0 / 0 |
| tiny | on | 4.01 [3.96, 4.02] | 3.75 [3.75, 3.77] | 3.97 [3.97, 3.98] | 3.77 [3.74, 3.82] | 23.06 [22.96, 23.12] | 3608/0 | 4/4/4 | first:card trial:card trial:cpu! choice:card choice:card choice:card | 0 / 0 / 0 |
| items | native | 2.30 [2.27, 2.31] | 2.29 [2.28, 2.31] | 2.28 [2.28, 2.33] | 2.29 [2.26, 2.34] | 13.73 [13.73, 13.80] | - | 1/1/1 | - | 0 / 0 / 0 |
| items | off | 2.37 [2.35, 2.40] | 2.21 [2.20, 2.22] | 2.21 [2.19, 2.28] | 2.34 [2.20, 2.45] | 13.73 [13.72, 13.85] | 0/15000 | 6/>6/>6 | cold:default trial:card trial:cpu trial:default trial:card choice:cpu | 0 / 0 / 0 |
| items | aa | 2.37 [2.36, 2.38] | 2.24 [2.21, 2.26] | 2.23 [2.20, 2.25] | 2.31 [2.20, 2.43] | 13.79 [13.79, 13.80] | 0/15000 | 6/6/>6 | cold:default trial:card trial:cpu trial:default trial:card choice:cpu | 0 / 0 / 0 |
| items | on | 2.46 [2.44, 2.49] | 2.40 [2.39, 2.41] | 2.27 [2.21, 2.27] | 2.24 [2.22, 2.32] | 13.89 [13.87, 13.90] | 15000/0 | 3/3/3 | first:card trial:card trial:cpu trial:default trial:default choice:cpu | 0 / 0 / 0 |
| gpt | native | 5.56 [5.55, 9.08] | 5.57 [5.54, 5.59] | 5.61 [5.55, 5.61] | 5.57 [5.53, 5.61] | 33.50 [33.31, 37.00] | - | 1/1/2 | - | 0 / 0 / 0 |
| gpt | off | 220.65 [219.70, 220.77] | 5.51 [5.50, 5.54] | 7.22 [7.15, 7.22] | 5.51 [5.49, 5.57] | 249.90 [248.91, 250.16] | 320/2018 | 4/4/4 | cold:default trial:card trial:cpu! choice:card choice:card choice:card | 0 / 0 / 0 |
| gpt | aa | 220.83 [219.17, 221.38] | 5.52 [5.50, 5.68] | 7.20 [7.17, 7.26] | 5.53 [5.48, 5.56] | 250.18 [248.31, 250.93] | 320/2018 | 4/4/4 | cold:default trial:card trial:cpu! choice:card choice:card choice:card | 0 / 0 / 0 |
| gpt | on | 5.87 [5.85, 6.06] | 5.52 [5.49, 5.58] | 5.55 [5.55, 5.58] | 5.53 [5.50, 5.62] | 33.62 [33.51, 33.80] | 2338/0 | 2/2/2 | first:card choice:card choice:card choice:card choice:card choice:card | 0 / 0 / 0 |

- Which rule fired. Defaults: none in run 1 for any row but resnet18 (TORCHK, engaged at launch 0); every other row's run 1 is a cold run. Switch on: TORCHFIRST in
  run 1 of every row but resnet18, where TORCHK engages first and no route record is made in either variant.
- Runs 2 and later follow today's order (the card, the CPU side's trial, the choice). For the GPT and the encoder the trial is skipped, so the switch also saves
  run 3's 1.7 s and 0.3 s.
- Costs: mini-B gets a CPU trial it does not get today: run 3 is 7.47 s against 6.74 s, once. The two rows of tiny kernels gain nothing in run 1; "items" (a readback
  after each tiny kernel, 15,000 launches) pays 0.09 s in run 1 and 0.19 s in run 2. Over 6 runs both are within 1.2% of today.

Outputs against native, all 18 runs of a variant (`verify.tsv`): GPT losses within 6.3e-08 and tensors within 1.5e-05, encoder 2.7e-07, resnet18 1.1e-04,
MLP losses 3.7e-04 and weights 2.3e-03; the same or smaller than with the switch off. Greedy tokens of mini-B and h2048 pass the tie-aware check: 36 runs of 36
(2 of them through a near-tie). The MLP's difference is there without the switch and was not looked into.

### Part D4's training program

`train36.py --model gpt --batch 8`, SGD, 3 + 30 steps, run 1 from an empty route directory, 3 series, ms:

| run 1 | step 1 | step 2 | step 3 | slowest later | median later | card/sim |
|---|---|---|---|---|---|---|
| native | 253 | 44.9 | 44.8 | 44.6 | 44.5 | - |
| defaults | 16,336 | 16,065 | 16,090 | 16,091 | 48.7 | 3853/1986 |
| `ROUTE_GATE_MAX_S=5` | 16,619 | 6,525 | 58.1 | 2,124 | 48.6 | about 5555/284 |
| TORCHFIRST | 557 | 57.5 | 49.4 | 48.9 | 48.3 | 5839/0 |
| both | 559 | 57.6 | 49.6 | 48.9 | 48.3 | 5839/0 |

Run 2 is the same in all four (step 1 546 to 550 ms, median 48.3 to 48.5). With TORCHFIRST the run is fixed on the card policy and never reaches the gate, so
`ROUTE_GATE_MAX_S` adds nothing for this program. It could still matter for programs without PyTorch and for a first run that goes back; neither was measured.

### Other simulated cards on the A10G

Encoder row, one series each. RTX 4090, H100 and RTX 5090 (pilot, earlier tree): run 1 14.0, 15.7 and 14.9 s by default, 2.33, 2.34 and 2.37 s with the switch.
On a simulated T4 the card refuses the attention kernel (120 of 840 launches), and the first run goes back to the cold run's rules:

| T4 | run 1 | run 2 | run 3 | run 4 | run 5 |
|---|---|---|---|---|---|
| defaults | 17.59 | 13.18 | 14.93 | 13.21 | 13.22 |
| switch on | 16.59 | 13.21 | 16.59 | 14.94 | 13.23 |

The switch costs one extra ended trial here (run 3): a run that began on the card does not count as the default's price, so the default is tried once.

## 4. No-regression rows (`noreg.tsv`)

| row | native | defaults | A/A | switch on |
|---|---|---|---|---|
| 11 short CUDA programs, 5 kept runs each | see file | see file | see file | medians within 1.8% of defaults, same card/sim launches, texts equal |
| granite3.1-moe:1b, ms a token | 2.414 | 2.861 [2.849, 2.872] | 2.852 [2.849, 2.861] | 2.858 [2.851, 2.866] |
| resnet50 torch.compile, ms a call | 2.788 | 3.592 [3.567, 3.673] | 3.615 [3.518, 3.678] | 3.576 [3.541, 3.606] |

The switch did not act in any of the 143 runs of the 11 programs that had it set (`acted=0`). Ollama loads no libtorch, so it should not act there either (inferred: its log line was not kept). With `VGPU_HOST_GPU_DEFAULTS=0` it does nothing even when set: the route table it
needs is one of the defaults (encoder and MLP, 3 runs each: plans and launch counts equal).

## 5. Proofs

Tree 8d03d2204, merged with r36-pr2 at 33e889e14, against that base:

- Unit tests: 180 of 180, with `test_turbo_torchfirst_r36`.
- Stand-in suites: 18 ok, 0 failed, with the switch unset and with it on.
- 140 files (no card): 0 different with the switches unset, with `DEFAULTS=0`, and with `TORCHFIRST=1`.
- First runs again, one series of 4 runs (`merged-tree.jsonl`, `merged-tree-verify.tsv`), run 1 defaults against switch on: GPT 221.10 and 5.87 s, encoder 14.05 and 2.31 s,
  MLP 12.14 and 4.19 s, mini-B 10.70 and 7.75 s, h2048 7.10 and 6.39 s, resnet18 4.10 and 4.13 s. Outputs as in section 3.

The 3-series table, D4's program, the T4 row and section 4 were measured on bed51858f, before two changes: later merges of r36-pr2, and the rule that the card-first plan ends
once the default has a price. The second was made because the test of `ROUTE_ENDCOST` failed on the first merged tree that had it: 0176 took a record without a cold run for a
card-first one, also with the switch off.

## 6. Limits

- One card (A10G). The case the going-back rule is for, a simulated a10g on an sm_120 card with refused kernels in a decode loop (955 to 1,100 s under ALL,
  `turbo/docs/allback-r32.md`), was not run; the T4 row is the only one here where the rule fired.
- A program that links libtorch only after the runtime starts is not recognised; not tested. JAX and other frameworks are not covered.
- A PyTorch program that only runs tiny kernels gains nothing, and pays the amounts in section 3.
- Not measured: a first run of a model larger than the card's memory, several GPUs, a server killed during its first run.

Scripts: `scripts/r36-w5-torchfirst/` (`series.py` and `table.py` for section 3, `verify.py`, `gate.sh` and `gatetab.py` for D4's program, `noreg.sh`, `proofs.sh`;
`train36.py` and `one.sh` are part D4's). In `docs/torchfirst-r36-data/`, `table-cpu-trial-in-run2.jsonl` and the pilot files are from earlier trees of this branch.
