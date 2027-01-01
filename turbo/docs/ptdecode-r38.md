# PyTorch decode against the real card

Round 38, part D, patch 0220. One RTX PRO 6000 Blackwell (sm_120, 96 GB, driver 620.70.10, 16 vCPUs), profile `nvidia/rtx-pro-6000-server`, CUDA 13.0, PyTorch 2.14.1.

Two causes, two switches, both on when not set:

- `VGPU_HOST_GPU_LATESITE`: no run that TORCHFIRST put on the card used LAUNCHPATH's launch sites. Now they do.
- `VGPU_HOST_GPU_READQ`: a program's small read waited for the card and then asked for the copy, two round trips. Now the copy is queued behind the launches and waited for once.

Milliseconds a token, commit f96085f14 with nothing set, median [min, max] of 5 kept runs. The control is the base (53f9e0177) a second time.

| | native | base | control | **patched** | of native, before and after |
|---|---|---|---|---|---|
| Qwen4-35B-A3B FP8 | 88.75 [88.34, 90.12] | 115.00 [114.55, 117.26] | 115.87 [114.85, 117.82] | **97.38 [96.87, 100.90]** | 77 %, 91 % |
| small GPT, first run | 0.680 [0.671, 0.732] | 1.172 [1.134, 1.191] | - | **1.050 [1.010, 1.078]** | 58 %, 65 % |
| mini-B | 20.37 [20.20, 20.53] | 24.44 [24.17, 24.77] | 24.87 [24.27, 25.12] | **23.74 [22.95, 23.94]** | 83 %, 86 % |
| mini-h2048 | 10.50 [10.50, 10.78] | 13.15 [12.97, 13.39] | 13.55 [13.07, 13.79] | **11.99 [11.79, 12.38]** | 80 %, 88 % |

Token ids are native's in every kept run. Every launch of these rows ran on the card and none failed. A second patched set of Qwen4 gave 98.16 [97.17, 99.26].

The task's "54 %" for Qwen4 and "55 to 61 %" for the minis were measured before LAUNCHPATH became a default. The Qwen4 row had improved to about 92 % in round 37 (`turbo/docs/qwen4bypass-r37.md`) and fell
back to 77 % when TORCHFIRST became a default.

## 1. Launch sites in runs TORCHFIRST starts

TORCHFIRST puts a PyTorch program with no route record on the card from its first launch. LAUNCHPATH stayed closed for the whole of such a run (`host_gpu_launchpath: sent=0`), for two conditions: the rule had
acted, and the router still wanted a predicted CPU price for each launch. Two kinds of program are affected:

- **every first run**, so also every run of a program whose command line changes each time (part E1 found this on an A10G);
- **every run of a program that opens its model after its first launch**, as transformers does. TORCHFIRST acts, the record is found a few launches later, and the sites stayed closed all the same. Qwen4:
  0 of about 425,400 launches from their sites, now about 395,200.

Those two questions are now answered at the site itself (`r38ls_unit`): whether changes of side should make the run leave the card, and the sum of predicted CPU prices the next run is planned from. One launch in 64
of a kind goes the ordinary way, which works the price out again. Once a record's plan has replaced the rule's, nothing is left to ask. In the stand-in test a first run records the same units and the same
predicted price with the switch and without. In the small GPT's rows runs 2 to 5 get the same plans.

Not covered:

- **Cold runs under the default policy** (a plain CUDA program with no record, plan `cold default`). A site skips the router and the size rules, which is right only when the card is the settled answer. In a cold
  run the router is still timing windows of launches to choose, and the size rules decide each launch.
- **The launch lane** (0204) stays closed in first runs: it writes its launches down later, without the predicted prices.

## 2. Small reads

`tensor.item()` and `nonzero` read a few bytes the last launches wrote. In the profiles these reads cost 3.4 ms a token on both minis, against 1.8 and 1.9 native (`profiles.tsv`): the largest single gap on mini-h2048
and close to the launch path's on mini-B. A bare CUDA loop shows the order alone: 22.7 us for wait then copy, 18.8 us for queued copy then wait, behind four short launches (`readorder.tsv`). With a long kernel
the order makes no difference.

A launch that failed is still reported at the read. When the driver refuses the queued copy, the old way is taken.

| ms a token | native | without | control | with READQ | with READQ, DRVPATH and LAUNCHLANE |
|---|---|---|---|---|---|
| mini-B | 20.47 [19.79, 20.69] | 24.26 [23.77, 24.52] | 24.00 [23.67, 24.14] | 22.86 [22.73, 23.62] | 22.06 [21.83, 22.21] |
| mini-h2048 | 10.59 [10.53, 10.84] | 13.48 [13.29, 13.55] | 13.19 [13.06, 13.37] | 12.17 [11.75, 12.36] | 11.70 [11.63, 11.76] |

mini-B's gain varies between sets: about 1.2 ms here, 0.7 ms in the final rows above. Qwen4 makes about 6 such reads a token and does not change: 95.56 [93.68, 97.12] with, 95.69 [94.76, 96.33] without, 6 runs each.

## 3. What did not change

Patched tree, both switches off against both on:

| | native | off | on |
|---|---|---|---|
| resnet50, ms a batch, 5 runs | 5.867 [5.817, 5.905] | 6.307 [6.215, 6.740] | 6.325 [6.219, 6.559] |
| qwen3.5:4b in Ollama, decode ms a token, 7 runs | 4.688 [4.670, 4.712] | 5.427 [5.384, 5.738] | 5.408 [5.387, 5.668] |
| the same, prefill tokens a second | 5454 [5414, 5481] | 3348 [2822, 3364] | 3363 [2980, 3376] |

- 32 PyTorch programs (training, convolutions, solvers, threads, pinned copies): the same result hash with READQ as without. Six of them also ran natively: four match native, `mlp_train` and
  `gpt_train` do not, with READQ or without (`broad.tsv`).
- `scripts/r38-ptdecode/reads.py` (reads of every type and size, writes between reads, a second stream, page-locked memory, a failing device assert): native's lines with READQ and without.
- Tie-aware verify: ok for both minis, 3 runs each, both switches on and both off, largest difference 0 ulp.
- The small GPT in training: 6.66 ms a step before and after, native 6.16.

## 4. Proofs

All on f96085f14, built from empty (`ptdecode-r38-data/proofs-f96085f14.md`):

- apply, `check.sh` and lint clean;
- unit tests 220 of 220 with nothing set, both switches 1, both 0;
- stand-in suites 31 of 31 with nothing set and with both 1;
- the 140 files: 0 different from 53f9e0177 with nothing set, `VGPU_HOST_GPU_DEFAULTS=0`, both 1, both 0.

The first table is f96085f14's. The tables of sections 2 and 3 were measured on earlier builds of the same patch, with the switches set by name. New tests: `test_turbo_readq_r38`,
`test_turbo_latesite_r38`, `run_host_gpu_r38_readq_stub.sh`, `run_host_gpu_r38_latesite_stub.sh`.

`VGPU_HOST_GPU_DEFAULTS=0` control: mini-B alike on both trees. **mini-h2048 hangs in its second run on the same record, on the base as on the patched tree** (3 of 3 series each, stopped after 100 s; round 37 saw it too). Not fixed here.

## 5. What is left

- **Launches.** The rest of the gap is mostly the launch path. DRVPATH and LAUNCHLANE (0204, off, part E1) take Qwen4 from 95.44 to 92.55 [91.73, 93.28] against 87.70 native in one set, 95 % of native.
- **The small GPT stays at about 1.0 ms against 0.68 native in settled runs too.** Not profiled.
- **The route key** is a hash of the whole command line (only `--port` is dropped) and of the path and size of every data file of 16 MiB or more. A new prompt, seed or output path makes a run a first run. Part T
  has this.
- **Unseen lengths.** `r34sw_note` rewrites the whole warm record for every new product shape, and a growing KV cache makes one each token: 0.25 to 0.29 ms a token over 192 new tokens. Settled lengths do not pay it.
- **Not measured:** an A10G, where the closed path costs more (E1: 2.59 against 1.62 ms native).

Scripts: `scripts/r38-ptdecode/`. Data: `docs/ptdecode-r38-data/`.
