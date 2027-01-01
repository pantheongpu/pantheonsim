# How many work queues turbo asks the driver for: `VGPU_HOST_GPU_QUEUES`

Round 36 wave 7, part X7, patch 0187. **Unset: one queue, as before.** A10G (driver 620.70.10, 8 vCPUs), PyTorch cu130, simulated profile `nvidia/a10g`.

- **The single queue protects no ordering.** It saves start-up time: a process that opens the card needs 0.17 s with 1 queue, 0.25 s with the driver's own count.
- **2 queues are as good as 8, and cost 17 ms once per process**, 16 MiB of host memory and 0.2 MiB of card memory.
- **They pay in one of 15 rows:** convnext_tiny training with `VGPU_HOST_GPU_CONVPLAN=1`, 89.4 -> 87.2 ms a step (2.5 %). Without CONVPLAN that row gains nothing.
- **Candidate: `auto`** (2 queues when the program has loaded cuDNN, else 1), switched on together with CONVPLAN. If CONVPLAN stays off, leave the queues at 1.

## 1. What the single queue was for

`CUDA_DEVICE_MAX_CONNECTIONS` is read by the driver once, in `cuInit`. Turbo has set it to 1 since its first version (`12-host-gpu-turbo.md`, 17.3: a short program took
0.24 s without it and 0.155 s with it). Round 12 limited the setting to the time `cuInit` runs, so that the program and its children do not see it; patch 0035 fixed a race in
that. Every note gives the driver's start and teardown time as the reason. None mentions ordering.

Each candidate was looked at in the code and, for the first two, on the card (`uprobe` counts on the driver's stream calls, `queues-r36-data/streams/`):

| what might need one queue | finding |
|---|---|
| turbo's own launches and copies | all on the null stream: the driver runs one stream in order at any queue count. In 6-layer GPT training the driver saw no other stream |
| the card's cuDNN | makes streams of its own. In convnext_tiny it spreads each large depthwise convolution over 8 streams, joined by events recorded and waited for on both sides. Native does the same |
| graph replays | launched on the null stream; the one stream turbo makes for capture is a linear chain (code) |
| the cuBLAS warm-up thread | runs under the runtime's lock, on the null stream (code) |
| the persistent helper (0158) | a process of its own, null stream. Its key holds the `CUDA_*` variables (code) |
| second-run helpers | load modules, launch nothing (code) |
| the peer check of two cards | one stream of its own, waited for before its result is used (code; needs two cards, not run) |
| card memory | 0.2 MiB for the second queue, 1.3 MiB for 8 (below) |

No ordering assumption was found, so there was none to fix. That is also why more queues change so little: with everything on one stream, only cuDNN's own streams can run side by side.

## 2. The cost

A bare native program that opens the card and leaves, median of 7 (`ctxmem.tsv`):

| queues | 1 | 2 | 4 | driver's own | 8 | 16 | 32 |
|---|---|---|---|---|---|---|---|
| wall, s | 0.169 | 0.186 | 0.224 | 0.250 | 0.288 | 0.432 | 0.735 |
| making the context, ms | 51 | 61 | 77 | 95 | 113 | 186 | 348 |
| host memory, MiB | 98 | 114 | 147 | 179 | 211 | 341 | 600 |
| card memory more than with 1, MiB | 0 | 0.2 | 0.6 | 0.8 | 1.3 | 2.8 | 5.8 |

Peak card memory of whole runs (convnext_tiny, resnet50 and GPT training) is the same at 1, 2 and 4 queues, and 1 MiB more at 8 and at the driver's own (`peak-card-memory.txt`).

Short programs, wall seconds (5 kept, `progs.md`). st_dep and st_copy use several streams, mt is a multi-threaded launcher:

| program | native | native, 1 queue | turbo 1 | 1 again | 2 | 4 | 8 | driver's own |
|---|---|---|---|---|---|---|---|---|
| st_dep | 0.286 | 0.220 | 0.262 | 0.262 | 0.274 | 0.351 | 0.403 | 0.375 |
| st_copy | 0.393 | 0.280 | 0.474 | 0.466 | 0.481 | 0.559 | 0.608 | 0.581 |
| mt | 0.270 | 0.243 | 0.379 | 0.379 | 0.392 | 0.469 | 0.521 | 0.491 |
| conc | 0.400 | 0.287 | 0.624 | 0.624 | 0.686 | 0.663 | 0.765 | 0.741 |
| dep | 0.454 | 0.438 | 0.577 | 0.573 | 0.636 | 0.614 | 0.717 | 0.690 |

Output equals native's in every run (7 of 7 each). vadd runs in the simulator and never opens the card (0.03 s at every count). st_copy, conc and dep each have one kept turbo
run that is much slower (conc and dep 5.9 s) at every count, 1 included; not traced. Turbo runs the program's streams on its null stream, so more queues cannot help these programs.

## 3. The rows

2 warm runs and 5 kept, median [min, max]. ms a step (`rows.md`; CONVPLAN on for turbo; "own" is the driver's count):

| row | native / again | native 1 / 8 queues | turbo 1 / again | 2 | 4 | 8 | own |
|---|---|---|---|---|---|---|---|
| convnext_tiny training | 75.82 / 75.87 | **79.66** / 75.80 | 89.70 [89.46, 89.79] / 89.25 [89.21, 89.96] | **87.34 [87.05, 87.86]** | 87.04 [86.80, 87.38] | 87.30 [86.76, 87.64] | 87.34 |
| resnet18 training | 18.46 / 18.46 | 18.46 / 18.46 | 19.06 / 19.07 | 19.09 | 19.10 | 19.10 | 19.08 |
| resnet50 training | 59.22 / 59.23 | 59.22 / 59.22 | 60.02 / 60.00 | 60.00 | 59.99 | 60.00 | 60.01 |
| 6-layer GPT training | 14.39 / 14.39 | 14.39 / 14.39 | 19.78 / 19.68 | 19.74 | 19.65 | 19.71 | 19.73 |
| convnext_tiny inference | 18.12 / 18.13 | 18.12 / 18.12 | 18.97 / 18.98 | 18.99 | 18.98 | 18.99 | 18.98 |
| resnet18 inference | 5.90 / 5.90 | 5.89 / 5.90 | 5.95 / 5.96 | 5.96 | 5.96 | 5.95 | 5.97 |
| resnet50 inference | 18.85 / 18.85 | 18.85 / 18.86 | 18.92 / 18.91 | 18.92 | 18.91 | 18.91 | 18.91 |

Settled decode, ms a token (`mini-1.tsv`, `mini-2.tsv`, `h2048.tsv`); token ids equal native's in 5 of 5 everywhere:

| row | native / again | native 1 / 8 queues | turbo 1 / again | 2 | 4 | 8 | own |
|---|---|---|---|---|---|---|---|
| mini-B | 36.62 / 37.42 | 37.20 / 37.09 | 61.27 / 61.41 | 61.39 | 60.17 | 61.22 | 61.06 |
| mini-h2048 | 18.91 / 19.03 | 18.89 / 18.86 | 33.92 / 34.20 | 34.11 | 34.02 | 33.77 | 34.09 |

mini-B's native cells come from a second session: in the first, the script took `nat_q1` and `nat_q8` for turbo variants, so in `mini-1.tsv` those two names are turbo at 1 and 8
queues, not native. That session's native was 37.20.

Ollama, tokens/s (`ollama.md`); texts equal native's in 5 of 5 everywhere:

| model | | native | native, 1 queue | turbo 1 / again | 2 | 4 | 8 | own |
|---|---|---|---|---|---|---|---|---|
| granite3.1-moe:1b | decode | 414.4 | 415.1 | 345.3 / 344.7 | 343.9 | 343.9 | 344.9 | 343.3 |
| | prefill | 14518 | 14534 | 7048 / 7166 | 7239 | 7175 | 7245 | 7694 |
| llama3.1:8b | decode | 92.0 | 92.4 | 86.9 / 87.0 | 87.0 | 86.9 | 87.0 | 86.8 |
| | prefill | 3894 | 3898 | 2509 / 2506 | 2504 | 2501 | 2523 | 2508 |
| qwen3.5:4b | decode | 98.1 | 98.0 | 89.5 / 89.5 | 89.5 | 89.5 | 89.5 | 89.5 |
| | prefill | 2467 | 2468 | 1949 / 1945 | 1939 | 1944 | 1946 | 1947 |

granite's prefill varies between 6750 and 7982 from run to run at every count, so 7694 is not a gain. Native was not run at 8 queues under Ollama.

**Is it more than convnext?** Other nets with grouped convolutions, and convnext without CONVPLAN, with the switch itself (`grouped-nets.md`, `without-convplan.md`, `switch.md`), ms a step:

| row | native | native, 1 queue | turbo 1 / again | `auto` | 4 |
|---|---|---|---|---|---|
| convnext_tiny training | - | - | 89.42 [89.37, 90.09] | **87.17 [87.01, 87.48]**, again 87.57 [86.85, 87.74] | - |
| convnext_tiny training, CONVPLAN off | 75.85 | - | 149.82 / 150.12 | 149.97 | 150.00 |
| efficientnet_b0 training | 34.77 | 34.81 | 42.00 / 42.12 | 41.79 | 42.09 |
| efficientnet_b0 training, CONVPLAN off | 34.77 | - | 47.35 / 47.52 | 47.98 | 47.76 |
| mobilenet_v3_small training | 14.81 | 14.86 | 21.62 / 21.45 | 21.47 | 21.43 |
| efficientnet_b0 inference | 8.91 | 8.95 | 9.75 / 9.91 | 9.65 | 9.82 |

No: only convnext, whose native run is also the only one that slows clearly with 1 queue.

Launches on the card in the kept runs, the same at every count, none failed on the card: all of them in the convnets and both minis; all but 0, 42 or 45 of 4273 in GPT training;
all but 20 of 172974 (llama3.1:8b) and 33 of 244593 (qwen3.5:4b), which were too small to send. granite's runner under this Ollama version left no count.

## 4. Results at another count

- **mini-B, 20 repeats** at 1, `auto` and 8 queues (`repeat.tsv`, `repeat-verify.txt`): the tie-aware verify against native says ok for 20 of 20 at each, and the 20 runs of
  each setting print the same top-3 values at every step.
- **Weights and outputs** after 25 steps, 3 runs a setting. Both inference rows: the same bytes at 1, 2 and 8 queues (`results-per-count.md`). GPT training: the runs that were
  wholly on the card give the same bytes at 1, 2 and 8 queues; those where the simulator took 45 to 47 launches are 1.3e-7 away, at every count, and all are within 1.4e-7 of
  native (`gpt-redo.txt`). The convnets' training does not repeat itself at 1 queue, and neither does native; runs at 2 or 8 queues are as far from runs at 1 as those are
  from each other (convnext 1.3e-6, resnet18 0.15, resnet50 1.3 against 1.5 and 1.4, worst tensor).

## 5. The switch

`VGPU_HOST_GPU_QUEUES` (`files/include/vgpu/host_gpu_r36_queues.hpp`):

| value | queues |
|---|---|
| not set, empty, or not valid | 1 |
| `auto` | 2 if the program has loaded cuDNN when the driver starts, else 1 |
| `1` to `32` | that many |
| `driver` | nothing is asked for: the driver's own count |

- A `CUDA_DEVICE_MAX_CONNECTIONS` the user sets, empty included, still wins.
- `auto` is resolved when the driver starts. PyTorch loads cuDNN at import, so every PyTorch program gets 2, those without convolutions too; that costs them the 17 ms. Plain CUDA programs
  keep 1, and so should Ollama, whose runner does not use cuDNN (not run with the switch).
- The default is one constant, `kNotSet`. Setting it to `kAuto` makes `auto` the default; `VGPU_HOST_GPU_DEFAULTS=0` then still gives 1.
- A turbo process started by another one with a different setting replaces the count it inherits.
- `VGPU_HOST_GPU_LOG=1` prints the count asked for.

## 6. Proofs

On the branch before its last merge, against its base (`proofs.sh`):

| proof | switch unset | `VGPU_HOST_GPU_QUEUES=auto` |
|---|---|---|
| unit tests | 194 of 194 | - |
| stand-in suites | 19 ok, 0 failed | 19 ok, 0 failed |
| 140 files, no card | 0 different | 0 different |
| 140 files, `VGPU_HOST_GPU_DEFAULTS=0` | 0 different | - |

**After merging origin/r36-pr2 at `fb4de231b`** (0188, 0189, 0190, 0193). Patch 0189 gives the driver's C library its own copy of the environment. The copy holds turbo's own string
for the queue count, not a copy of it, so a count written or shown later still reaches the driver. Checked on the card (`merged-tree.md`, `merged-tree-progs.md`):

- convnext_tiny training: 1 queue 89.49 and 89.46 ms, `auto` 87.28, native 75.79;
- st_dep: 0.267 s at 1, 0.269 at `auto` (which is 1 there), 0.413 at 8, 0.410 when the user's own variable says 8;
- 0189's setenv test: 10 of 10 runs pass at 1, `auto` and 8;
- unit tests 198 of 198; stand-in suites 20 ok, 0 failed with the switch unset and with `auto`; 140 files 0 different with the switch unset and with `auto`.

After the last merge (`1d4ab8cdb`, patch 0186): `apply.sh` clean, `check.sh` 615 files, `turbo-lint: ok`, unit tests
199 of 199, stand-in suites 20 ok, 0 failed with the switch unset and with `auto`; convnext_tiny training 89.52 and 89.62 ms at 1 queue, 87.20 at `auto`, 75.80 native
(`last-tree.md`). The 140 files were not run again after this merge.

## 7. Not tested

- Other cards, more than one card, MIG, MPS, and `CONVPLAN` nets other than those above.
- Queue counts with two programs sharing the card.
- The cases marked "code" in section 1 were read, not traced.

Scripts: `scripts/r36-w7-queues/` (`decide.sh`, `rest.sh`, `after.sh`, `more.sh`, `redo.sh`, `proofs.sh`, `final.sh`).
