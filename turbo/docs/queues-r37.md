# Three switches of round 36 as defaults: `QUEUES=auto`, `UNBACK`, `CUTGUARD`

Round 37 part F, patch 0200. AWS g5.2xlarge: A10G (sm_86), driver 620.70.10, 8 vCPUs, PyTorch cu130, simulated profile `nvidia/a10g`. Scripts `scripts/r37-queues/`, numbers
`docs/queues-r37-data/`. Rows are 2 warm + 5 kept runs, order rotated, median [min, max], unless a table says otherwise.

| switch | recommendation | why |
|---|---|---|
| `VGPU_HOST_GPU_QUEUES=auto` | **default** | convnext_tiny training 89.1 -> 86.6 to 87.1 ms a step; no other row is slower |
| `VGPU_HOST_GPU_UNBACK` | **default, only with patch 0200** | a program that frees memory no longer fills the card; costs a few ms to 50 ms for each model or large buffer swapped |
| `VGPU_HOST_GPU_CUTGUARD` | **off, built** | it cannot act on an A10G, so nothing here shows how it behaves as a default on a card where it does |

`auto` is not in 0090's list, because "1" means one queue there; its default is `r36q::kNotSet`. `UNBACK` is in both lists. `VGPU_HOST_GPU_DEFAULTS=0` turns both off.

## 1. `QUEUES=auto`

`base` is r37-pr (b142d471e), `def` the same with this branch merged; both have CONVPLAN on (`f-rows.md`). ms a training step:

| program | native | base | def | def again (A/A) |
|---|---|---|---|---|
| convnext_tiny | 75.21 | 89.11 [88.66, 89.22] | **87.10 [86.42, 87.86]** | **86.63 [86.53, 87.41]** |
| convnext_tiny, `def` with `QUEUES=1` | | | 89.05 [89.03, 89.53] | |
| resnet50 | 59.05 | 59.83 | 59.85 | 59.86 |
| resnet18 | 18.43 | 19.05 | 19.06 | 19.07 |
| GPT, 6 layers | 14.36 | 19.68 [19.63, 19.94] | 19.72 [19.63, 19.93] | 19.74 [19.66, 19.75] |
| LSTM | 8.31 | 11.31 [11.27, 11.33] | 11.09 [11.09, 11.15] | 11.10 [11.08, 11.11] |

The `QUEUES=1` row shows that the queues, not the other default, give convnext_tiny its gain. What makes LSTM 0.2 ms faster was not looked into. Inference: convnext_tiny and resnet50
unchanged. Decode: mini-B 62.0 ms a token on base, 62.3 and 61.9 on def; mini-h2048 34.8, then 35.1 and 34.6 (`f-mini.tsv`). Ollama, three models: decode within 0.6 %, all texts native's
(`f-oll.md`). Prefill is as noisy as between the two `def` series.

**The first step of a program is up to 13 ms longer on `def`** (resnet50 618 -> 630 ms, convnext_tiny 908 -> 915, GPT 222 -> 227). With `QUEUES=1` convnext_tiny's is 916, so most of it
is UNBACK.

**Cold starts.** In the first rows mini-h2048's second run went to the simulator in both `auto` series and in neither one-queue series. Twelve series a side from an empty route directory
(`coldq.md`) do not repeat it: the first two runs are in the simulator in 6 of 12 series with one queue and 5 of 12 with `auto`; all settle on the card; a series takes 47.23 s
[45.36, 49.57] and 46.36 s [45.59, 48.79]. mini-B routes the same way in all 24. The router does this by itself.

`DEFAULTS=0` with and without `auto` (`q-d0.md`): the same within wide ranges. Everything ran in the simulator there, so this control does not exercise the queues.

## 2. `UNBACK`

### The fault, and patch 0200

With the switch as round 36 left it, a kernel that touches freed memory gets card error 700. The context is then lost with all the card's data. With the switch off the same kernel
goes on. Patch 0200 maps a shared block of zeros wherever the window, up to its highest address so far, has no memory of its own (`VGPU_HOST_GPU_UNBACK_FILL=0` turns this off).

**The first version of the patch (1d3f823f9) was wrong.** The driver maps a physical block only whole (error 801 for a part). That version had one 16 MiB block, so it switched itself off at
the first space that was no multiple of 16 MiB. The out-of-range test had only multiples, and the stand-in driver took partial mappings, so both passed; `broken=1` in the threads test
showed it. Now there are four blocks (2, 4, 8, 16 MiB; 30 MiB of card memory at most), the stand-in driver refuses a partial mapping, and the test also frees odd sizes. `broken=0`
in all 164 summaries of the merged tree's runs.

### What a stray access gets

`oob.cu`, three sizes of freed memory, two runs each, and two sizes again on the merged tree. The live allocations kept their data in every run.

| a kernel | A10G natively | switch off | default now |
|---|---|---|---|
| reads memory that was used and freed | `cudaErrorIllegalAddress` | success, **the old bytes** | success, **zeros** |
| reads memory freed before any launch | `cudaErrorIllegalAddress` | success, zeros | success, zeros |
| writes freed memory, reads it back | `cudaErrorIllegalAddress` | success, what it wrote | success, what it wrote |
| reads 1 GiB above the highest allocation | `cudaErrorIllegalAddress` | error, the process ends | the same |

So the behaviour is **not identical** to the switch off: a read after free gives zeros and not the old bytes. Why that is acceptable as a default:

- Both hide a fault that a card reports. Turbo already hid it; this neither adds nor removes a warning.
- Zeros are the better wrong answer: old bytes let a use after free look right, zeros make a wrong result likelier to be seen.
- A program that is correct never sees either value. The alternative, no fill, ends the process, and with it programs that ran before.

One thing is new: stray writes to different freed places can land in the same shared block and be read back through each other (by design; not measured). They cannot reach a live allocation.
Turbo is no tool for finding use after free, with the switch or without.

### Memory and time

Built from origin/main with 0200 (`unback-summary.md`, `leak.jsonl`, `ub-grow.md`); the 6,000-round row repeated on the merged tree with the same result.

| program | | native | off | default now | without the fill |
|---|---|---|---|---|---|
| 400 rounds of 128 MiB | card, MiB, at most | 385 | 22,290 | **546** | 530 |
| | ms a round, first / second half | 2.0 / 2.0 | 1.3 / 104.8 | 5.2 / 5.2 | 4.3 / 4.3 |
| 6,000 rounds of 7 MiB, 5 alive | card, MiB, at most | 289 | 22,352 | **584** | 562 |
| | ms a round | 0.40 / 0.40 | 0.40 / 13.6 | 0.76 / 0.77 | 0.72 / 0.72 |
| PyTorch `benchmark`, 1,200 shapes (one run) | card less PyTorch's, MiB | 311 | 22,330 | **1,654** | |
| | ms a step, first pass / again / again | 188 / 0.9 / 0.9 | 712 / 294 / 303 | 199 / 9.7 / 1.5 | |
| 4 threads, 600 rounds (5 runs) | s | | 13.1 to 16.5 | **2.0 to 2.2** | |
| one process, 4 models, 12 times | s | 13.5 | 140.6 | **22.5** | 22.4 |
| **the same, 4 times: the card never fills** | s | 4.96 | 7.48 [7.46, 7.52] | **7.83 [7.82, 7.86]** | 7.78 |

No wrong values in any of them. In the 12-times row 8 of the 48 results with the switch off differ from the first loop's, because a full card sends work to the simulator; by default none do.

**The cost** is the last row, 5 %: 3 ms (resnet50) to 50 ms (vit_b_16) more each time a model is loaded, run and freed. 0.05 s of the 0.35 s is the fill. A loop that allocates and frees large
buffers pays up to 4 ms a round until the point where the card would have filled.

**Ollama server that changes models** (10 steps, 3 models, `MAX_LOADED_MODELS` 1 and 3, one server each, `swap-ollama-*.jsonl`): on and off give the same texts and the same card memory at every
step, 0 MiB after the last unload. Each model runs in a process of its own, so nothing accumulates there and the switch has nothing to do. Seven of the 18 texts differ from
native's, the same with the switch on and off. This ran with the first version of 0200, whose fault does not apply: Ollama holds address reservations, and then there is no fill.

## 3. `CUTGUARD`

The guard acts on a trimmed image for sm_100 and newer. On this card (sm_86):

| 3 runs from an empty cache, 5 rounds (`cg.jsonl`), s | off | off again | on |
|---|---|---|---|
| resnet50, run 1 / 2 / 3 | 2.67 / 2.62 / 2.61 | 2.67 / 2.61 / 2.61 | 2.67 / 2.61 / 2.61 |
| mini-B, run 1 / 2 / 3 | 10.97 / 7.00 / 6.96 | 10.91 / 6.97 / 6.90 | 11.06 / 7.01 / 6.96 |

No helper process, no verdict file and no summary line in any run, also not with an RTX PRO 6000 simulated on this A10G (`cg120.jsonl`, one round). So:

- Its 0.2 to 0.6 s are **not** paid here, and programs with no trimmed image see no change.
- **An A10G cannot show** the cost, a refusal, a crash that is caught, the helper's 700 MiB of card memory, or how it works with round 37's other changes.

It was in the default lists of the first merged tree (r37-pr b142d471e), and all proofs passed. They would: none of them has an sm_100+ card. It is therefore handed back off. What it needs is one run of `cutguard-r36.md`'s
sections 2 and 3 on an sm_100+ card with r37-pr, best with a second driver version. Then it is one name in each list, and the first line of its unit test.

## 4. Proofs

The rows of sections 1 to 3 ran on the first merged tree, which also had CUTGUARD on. Then r37-pr moved, CUTGUARD was taken out of the lists, and the proofs were repeated:

| tree | against | unit tests | stand-in suites, nothing set / the three set by hand | 140 files |
|---|---|---|---|---|
| origin/main 9b78cfb09 + this branch, three defaults | main | 207 of 207 | 21 of 21 / 21 of 21 | 0 differ: unset, three set, `DEFAULTS=0` |
| r37-pr **b142d471e** + this branch, three defaults | r37-pr | 210 of 210 | 23 of 23 / 23 of 23 | 0 differ: unset, three set, `DEFAULTS=0` |
| **r37-pr 63ba63434** (LAUNCHPATH a default) + this branch, **QUEUES and UNBACK defaults** | r37-pr | 210 of 210 | 23 of 23 / 23 of 23 | 0 differ: unset, `DEFAULTS=0` |
| r37-pr 8cd1eb7a1 (0202, 0203, 0205, 0211, 0214) + this branch, the same two (**0c70723d8**) | r37-pr | 214 of 214 | 25 of 25 with nothing set | 0 differ: unset, `DEFAULTS=0` |
| r37-pr ceb3b5ce7 (CARDMEM, ROUTE_FIRSTUSE) + this branch (**342fd441c**) | r37-pr | 217 of 217 | 27 of 28 (`stopped`, below) / 28 of 28 with its new text | 0 differ: unset, `DEFAULTS=0` |
| **r37-pr ac803c8a3** (also LIBSTAY, LIBS2_MORE_SPARSE, TORCHFIRST) + this branch (**95323f374**) | r37-pr | 217 of 217 | 28 of 28 with nothing set | 0 differ: unset, `DEFAULTS=0` |

On 0c70723d8 a first run of the suites, beside a build, gave 24 of 25: step 4 of `stopped` (patch 0211). Its three policies cost the same within 3 %, so a busy host decides which one the fifth
run gets, and with the card's the memory shortage it waits for does not come. Under load (10 busy loops on 8 vCPUs) r37-pr alone failed 8 of 10 and this branch 4 of 10. The step now makes the
stand-in card slow (commit 4cf1809ee, test only): 25 of 25 under load on each tree.

That commit also required that the fifth run is not one of the slow card, which was wrong: the router may still try or choose it, on r37-pr alone too. What the step needs is the memory stop, so
since 7e14ebc77 (test only) it checks that stop itself, in the program's output and in the engine's log. 100 of 100 runs pass, quiet and under load, on 342fd441c and on ceb3b5ce7. 17 of them
started on the card (all quiet ones), and memory stopped each (`stopped-loops.md`).

The stand-in suites start from `DEFAULTS=0`, so only their second run sees the switches. The 140 files use no card: they show that the simulator is untouched.

Card checks on the third tree (`merged-checks.md`, `merged2-rows.md`): the out-of-range reads, the threads and the 6,000-round loop as in section 2, `broken=0`; the 4-model program 7.86 s against
7.54 on r37-pr, results native's; convnext_tiny training 85.95 [85.62, 86.28] ms a step against 88.35 [88.31, 88.38] (2 kept runs). The full rows were not repeated on it.

Card checks on 95323f374 against ac803c8a3 (`merged3-checks.md`, which also has the same on 342fd441c): convnext_tiny training 77.07 [77.01, 77.13] ms a step against 80.84 [80.82, 80.86],
native 75.20 (2 kept runs). mini-B 44.17 and 44.09 ms a token against 43.81, ranges overlap, tokens native's in 9 of 9; one run in each series still had 723 launches in the simulator, so the row
was not fully settled. The 128 MiB allocate/free loop: 0 wrong, 546 MiB of card memory against 6,674 with `UNBACK=0`, 5.16 ms a round against 1.29. The 4-model program: 7.82 s against 7.52
(vit_b_16 205 ms against 157, convnext_tiny 85 against 69), results native's; `broken=0` everywhere.

**Decode check.** mini-B and mini-h2048 pass the tie-aware check on both defaults series (`f-verify.md`). One mini-B run with `DEFAULTS=0` did not: 15 ulps from native where 8 are allowed, all tokens
native's. It was a cold run, almost wholly in the simulator. Repeated from an empty route directory, r37-pr without this branch does the same in 2 of 6 runs and this branch in 3 of 6. So it is
older than this branch and belongs to the old defaults' cold runs. The cause was not looked for.

## 5. Not tested

- Any card but an A10G, any driver but 620.70.10; more than one card. With several cards or runtimes UNBACK does nothing, by its own rule; the stop of the fill when a window is spread
  over cards was not run.
- UNBACK with the persistent helper, where it is off by rule too.
- Newer Ollama models (qwen3.5 needs a newer Ollama than the rig's).
- The program's own `CUDA_DEVICE_MAX_CONNECTIONS` with `auto` on this tree (round 36 tested it).

## 6. The round's final head on an A10G

Plain r37-pr **79220eba4** (LAUNCHPATH, CARDMEM, ROUTE_FIRSTUSE, LIBSTAY, LIBS2_MORE_SPARSE, TORCHFIRST and UNBACK on, QUEUES `auto`, 0216 in), built from empty, nothing set, one step after
another (`final-head.md`). The base is ac803c8a3, the same without UNBACK, QUEUES `auto`, 0201 and 0216.

- Unit tests 218 of 218. Stand-in suites 29 of 29. The 140 files: 0 differ with nothing set, 0 with `DEFAULTS=0`.
- Card rows, median [min, max]; decode rows 4 warm + 3 kept, all launches on the card, tokens native's in 9 of 9 for each program, tie-aware check passed without a tie:

| row | native | ac803c8a3 | 79220eba4 | again (A/A) |
|---|---|---|---|---|
| convnext_tiny training, ms a step (2 kept) | 75.24 | 80.85 [80.76, 80.93] | 77.12 [77.09, 77.16] | |
| mini-B, ms a token | 36.12 [35.12, 37.56] | 43.66 [43.31, 43.70] | 43.34 [43.20, 43.73] | 44.22 [43.95, 44.28] |
| mini-h2048, ms a token | 18.97 [18.27, 18.97] | 23.19 [23.02, 23.20] | 22.94 [22.75, 23.14] | 23.09 [22.91, 23.17] |
| 4-model program, 4 loops, s (3 runs) | | 7.49 [7.48, 7.50] | 7.84 [7.84, 7.85] | |
| 4-model program, 12 loops, s (2 runs) | 13.54, 13.55 | | 22.74, 22.53 | |
| enc, one cold first run, s | 2.22 | | 2.37 | |
| gpt, one cold first run, s | 5.53 | | 5.83 | |

- The 4-model program keeps UNBACK's cost: 5 % slower; vit_b_16 206 ms against 155, convnext_tiny 86 against 68. Results are native's in every run.
- The 128 MiB allocate/free loop: 0 wrong, 546 MiB of card memory against 6,674 with `UNBACK=0`, 5.15 ms a round against 1.29. `broken=0` in all 38 lines of the fill.
- The cold runs of enc and gpt start on the card, with no launch in the simulator, and give native's bits. They are single runs.
