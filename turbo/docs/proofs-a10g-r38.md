# Round 38 part E1: the switches round 37 left off, proved or not (patch 0221)

One A10G (24 GB, 8 vCPUs), CUDA 13.0 (JAX and TensorFlow: 12.9), simulating an A10G unless a row says otherwise. Base is 53f9e0177.

| Switch | Patch | Default | Why |
|---|---|---|---|
| `VGPU_HOST_GPU_DRVPATH`, `VGPU_HOST_GPU_LAUNCHLANE` | 0204 | **on** (0221) | faster decode in two rows, no loss in the others; a race in DRVPATH found and fixed |
| `VGPU_HOST_GPU_FRAMEWORKS` (brings `FWSPEED`) | 0201 | **off** | three of round 37's four conditions are met; the fourth, a real card of another architecture, cannot be met on this rig |
| `VGPU_HOST_GPU_HELPER_AUTO` | 0206 | **off** | all proofs pass, but it leaves a process for 60 s, and round 37 left that decision to the user |

## 1. Proofs

On 4e38f4b03, built from empty, against a build of 53f9e0177 (`proofs.sh`, `proofs.md`). Later commits change only this document, its data and scripts.

| Check | nothing set | `HELPER_AUTO=1` | `FRAMEWORKS=1` | `DEFAULTS=0` |
|---|---|---|---|---|
| unit tests | 218 of 218 | 218 of 218 | 218 of 218 | - |
| stand-in suites | 30 of 30 | 30 of 30 | 30 of 30 | - |
| 140 files without a card, different | 0 | 0 | 0 | 0 |

The layer applies cleanly, `check.sh` reproduces the resolved tree and turbo-lint is ok. "Nothing set" has DRVPATH and LAUNCHLANE on.

## 2. DRVPATH and LAUNCHLANE

### The race

`r37dp_env_plain` (driver_r37_drvpath.inc) compared and copied `environ` itself. A `setenv` on another thread frees that array, so a launch through the driver API could read freed memory.
Patch 0207 had moved the same check in runtime_api.cpp to `vgpu::r37env::generation()`; 0204's copy was left behind. It now does the same.

Round 37's ThreadSanitizer run had 0 reports because its thread test unsets DRVPATH, which was then off by default: the code never ran. With the default on, the same test reaches it.

| `tsan.sh`'s thread test, 1,000 rounds, 12 runs each in turns | runs with reports |
|---|---|
| 0221 without the fix | 12 of 12 (every one in `r37dp_env_plain`, with the lane off and on) |
| 4e38f4b03 | 0 of 12 |

`run_host_gpu_r37_setenv_stub.sh` now fails if a source file of the shims reads `environ` itself. No wrong word was seen before the fix either.

### Rows

2 warm runs (the minis 4), 5 kept, order rotated, all launches on the card in every kept run. Median; "before" and "now" are two arms each. Built from 4e38f4b03.

| Row | native | before | now |
|---|---|---|---|
| mini-B, ms a token | 38.07 | 45.67, 45.39 | 42.93, 43.78 |
| mini-h2048, ms a token | 20.48 | 26.61, 26.37 | 25.42, 25.40 |
| `cudaLaunchKernel` loop, us a launch | 2.75 | 3.14 | 2.73, 2.75 |
| `cuLaunchKernelEx` loop, us a launch | 2.47 | 3.90 | 3.13, 3.09 |
| GPT training, ms a step | 14.36 | 15.21, 15.22 | 15.22, 15.24 |
| ConvNeXt-tiny training | 75.60 | 77.26, 77.21 | 77.24, 77.22 |
| ResNet-18 training | 18.45 | 19.02, 19.01 | 19.01, 19.00 |
| LSTM training | 8.32 | 11.03, 11.03 | 11.00, 11.00 |
| smollm2, decode tok/s | 217.8 | 200.5, 200.2 | 200.4, 200.4 |
| granite3.1-moe 1b, decode tok/s | 415.8 | 342.9, 344.5 | 344.5, 343.7 |

So the pair is worth 4 to 5 % of a token in the two minis and nothing measurable in training or Ollama. Tie-aware token check against native: 20 of 20 for each mini. Ollama's texts are native's, 5 of 5.
A small GPT decoded token by token (new tree before the fix): 2.249 now, 2.257 with both off, 1.617 native: inside the spread.

`DEFAULTS=0`, GPT training: 1,775 and 1,770 ms a step before, 1,776 and 1,775 now: no difference. Each arm's 5 runs include one that the router made in the simulator to learn (5.4 s a step), the same one in every arm (`train-d0.md`).

On the card: the thread test, 1,500 rounds twice, 0 wrong words; the lane, driver-path and two-device tests pass.

### Two devices

A program that sees two devices takes neither path: both need pass-through, which is for one visible device. `run_host_gpu_r38_lanedev_stub.sh` (new, stand-in suite `lanedev`) requires that no launch goes by the lane there,
that each stand-in card gets as many launches as without it, and the simulator's words. On the A10G it passes with device 0 on the card (8,520 launches) and device 1 in the simulator.

### Not tested

Two real cards; AMD; the lane with a CUPTI trace attached (this build has no libcupti, so that step of the thread test did not run); any card but the A10G here (round 37's rows are from an RTX PRO 6000).

## 3. FRAMEWORKS

Round 37's four conditions (turbo/docs/fwspeed-r37.md, section 7):

1. **PyTorch rows complete: met.** 7 kept runs, ms a step or token (`torch.tsv`):

   | Program | native | off | off, A/A | on |
   |---|---|---|---|---|
   | convolution net | 8.483 | 8.831 | 8.824 | 8.838 |
   | GPT, token by token | 1.617 | 2.249 | 2.250 | 2.240 |
   | GPT training | 19.859 | 20.342 | 20.314 | 20.316 |
   | mix | 2.208 | 2.615 | 2.632 | 2.578 |

   No loss. The GPT training that was stopped after 900 s in round 37 now ends in about 11 s on its first run.
2. **Proofs on the tree it is folded into: met** (section 1, `FRAMEWORKS=1`).
3. **A real card of another architecture: not met.** This rig has one A10G. Part V has the RTX PRO 6000 for it.
4. **Sorts on a card that can run the simulated card's image but is of another architecture: met.** As an A100 (sm_80) with the memory pool limited to fit the A10G (`sort80.sh`), all 3,667 launches of JAX and 1,312 of TensorFlow ran on the card: 0 wrong of 497 and of 214, twice.

Settled rows with it on, 5 kept runs, native / on, ms a step (`frameworks.tsv`): JAX MLP 1.652 / 1.700, convolution net 4.743 / 4.837, transformer 5.520 / 5.637; TensorFlow 3.523 / 3.528, 6.085 / 6.101, 11.930 / 11.877; CuPy mix 6.232 / 7.141. No failed run.
Sorts as an A10G, T4, A100 and H100: 0 wrong wherever they finish (`sorts.md`). **JAX as an H100 stops with `CUDA_ERROR_NOT_SUPPORTED`** from the command-buffer graphs, as round 37 recorded; it does so with FRAMEWORKS on.

These rows and sorts are from 0221 before the race fix. JAX and TensorFlow use no launch site even when settled (`launchpath sent=0`); the cause was not looked for.

If part V's rows on the RTX PRO 6000 show native's values and no loss, nothing listed in round 37 stands against the default.

## 4. HELPER_AUTO

From 0221 before the race fix; no helper divided by the variant, 5 runs (`helper-sequences.md`, `helper-gaps.md`):

| Sequence | helper for 60 s (round 36) | AUTO |
|---|---|---|
| ATAX x 10 / silu x 10 / GEMM x 10 | 1.70 / 2.62 / 1.43 | 1.56 / 2.14 / 1.34 |
| suite of 11 programs | 1.22 | 1.18 |
| build and run x 5 | 2.76 | 1.63 |
| programs 2 s apart | 1.67 | 1.34 |
| one silu / one GEMM | 1.09 / 1.05 | 0.99 / 1.02 |

- 1,435 and 455 programs: all exit 0 with the right text. 72 kills of the helper at random moments: all programs right.
- 2, 4 and 8 programs at once, 10 times each: right. A program that wants the whole card right after, 80 times: got it at the first try. A full card, and a helper directory open to others: right, without the helper.
- A second user: has a helper of its own in its own directory; the first user's directory is refused (`no_dir`) and the program runs without one (on 4e38f4b03, `helper-second-user.jsonl`; the two failed `user` lines in `helper-cases.jsonl` are the rig's home directory being closed to other users, so the program could not be started).
- After the last program: 250 MiB of card memory for 1.03 s, then none; 31 MB of host memory until 60 s.

What a job runner sees (`helper-jobs-idle.md`): a pipe that waits for every writer and a `systemd-run --wait` service end at once, and the service leaves no helper. **A systemd scope stays active while the helper lives, up to 60 s.** A batch system that waits for every process of a job would wait too.

**Not a default.** Nothing measured is against it, but a process that outlives the program is a change of behaviour that round 37 left to the user, and no decision is recorded. To turn it on: add `VGPU_HOST_GPU_HELPER_AUTO` to `kR28DefaultOn` and to `tests/unit/test_turbo_defaults_r28.cpp`.

## 5. History folders

The kernel history follows `XDG_CACHE_HOME` unless `VGPU_HOST_GPU_HISTORY` is set.

- Own folder per variant from the start: the minis (`settled.py`) and the helper sequences (`gaps.py`).
- `hist.sh`, a fresh `VGPU_HOST_GPU_HISTORY` per row and variant: the training, `DEFAULTS=0` and Ollama rows in section 2. The first pass shared one folder between builds and gave the same medians (`train-shared-history.md`, `ollama-shared-history.md`).
- **Shared one folder, not repeated:** the PyTorch, JAX, TensorFlow and CuPy rows of section 3, whose arms are switch settings of one build. Every kept run had all its launches on the card. The launch loops and sorts too.

A route record's key is the whole command line, so a run number in an output path makes every run a first run. `fw2.sh` uses one command line per variant for that reason.

## 6. Scripts

`scripts/r38-proofs-a10g/`: `lane.sh`, `hist.sh`, `fw2.sh` (rows), `fw.sh` (first runs, sorts), `sort80.sh`, `helper.sh`, `proofs.sh`, `fwtab.py`, `mkpatch.sh`.
