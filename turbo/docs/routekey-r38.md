# Round 38 part T: a program's route record found again when its arguments change (patch 0230)

`VGPU_HOST_GPU_ROUTEKEY=1`; **off unless set**. All rows here: one A10G, profile nvidia/a10g.

## The key until now, and what it cost

A record is found by `r27::program_key`: a hash of every argument of the command line (only `--port` is left out) and of the path and size of every data file of 16 MiB or more that the
process holds. A script's content is not in it. So a new prompt, seed or output path is a new program:

* no plan: every run is a first run (`plan=first card` with TORCHFIRST for PyTorch, `plan=cold default` for other programs);
* the launch path stays closed for the whole run (`sent=0`): it opens for a fixed plan, and not in a run TORCHFIRST acted in (part D's patch 0220 opens it there, for PyTorch only);
* the router's table gains a record a run (patch 0231, `routefile-r38.md`).

**Ollama is not affected**: the key is the runner's command line and the model's blob, so another prompt is the same program. A row below shows it.

Base 53f9e0177, defaults, 2 warm + 5 kept runs, rotated order, medians [min, max]:

| Program | Row | ms a step or token | Speed of native | Wall s | Plan | Record | TORCHFIRST acted | Launch path sent |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| small GPT, token by token | native | 1.569 [1.518, 1.605] | 1.000 | 2.91 [2.88, 2.97] | - | - | - | - |
| small GPT, token by token | same | 2.274 [2.244, 2.301] | 0.690 | 3.12 [3.09, 3.68] | choice card, trial cpu | 1 | 0 | 15370..15604 |
| small GPT, token by token | new | 2.552 [2.408, 2.574] | 0.615 | 3.38 [3.30, 3.39] | first card | 0 | 1 | 0 |
| mini-B decode | native | 36.394 [34.994, 37.204] | 1.000 | 7.12 [6.74, 7.17] | - | - | - | - |
| mini-B decode | same | 44.238 [43.731, 44.352] | 0.823 | 7.67 [7.28, 8.59] | choice card, trial cpu | 1 | 0 | 121185..121874 |
| mini-B decode | new | 56.561 [55.417, 58.217] | 0.643 | 8.88 [8.82, 8.99] | first card | 0 | 1 | 0 |
| CUDA stencil, no PyTorch | native | 0.019 [0.019, 0.019] | 1.000 | 1.38 [1.38, 1.43] | - | - | - | - |
| CUDA stencil, no PyTorch | same | 0.019 [0.019, 0.019] | 0.996 | 1.38 [1.38, 1.38] | choice card | 1 | 0 | 60536 |
| CUDA stencil, no PyTorch | new | 0.032 [0.032, 0.032] | 0.587 | 2.17 [2.16, 2.19] | cold default | 0 | 0 | 0 |
| GPT training | native | 19.884 [19.797, 19.894] | 1.000 | 7.71 [7.66, 7.75] | - | - | - | - |
| GPT training | same | 20.336 [20.290, 20.372] | 0.978 | 7.80 [7.71, 7.90] | choice card | 1 | 0 | 24518 |
| GPT training | new | 20.342 [20.330, 20.366] | 0.978 | 7.96 [7.93, 8.05] | first card | 0 | 1 | 0 |
| Ollama granite3.1-moe:1b | native | 2.403 [2.395, 2.405] | 1.000 | 4.67 [4.67, 4.72] | - | - | - | - |
| Ollama granite3.1-moe:1b | same | 2.779 [2.740, 2.809] | 0.865 | 5.34 [5.13, 5.66] | - | - | - | - |
| Ollama granite3.1-moe:1b | new | 2.777 [2.742, 2.877] | 0.865 | 5.10 [4.94, 5.94] | - | - | - | - |

## What the switch does

**Two keys.** The exact key first, as before: a command line that ran before has its own record. Without one, the program's *family*:

| Program | Family |
| --- | --- |
| Not an interpreter | the executable's path |
| python, perl, ruby, node, julia, lua, Rscript, pypy | the interpreter and its name as called (an environment's python is a link; its libraries are the environment's), and the script's real path **and content**, or `-m module`, or the text of `-c` |
| A session, a script on standard input, a script that cannot be read | none: as without the switch |

and the data files of 16 MiB or more, as in the exact key.

**Variants.** A family keeps its last 8 workloads (`<hex>.route3k`, beside the table; 256 for all programs). Each has the exact key its record is under, its arguments as sorted 16-bit hashes
(an option's value is hashed with the option; the arguments' text is not in the file), and a sketch of what the program did. A run without an exact record is lent the record of the variant with the
most arguments in common, the latest among equals. Its plan is that record's next step (a trial, a choice), and it is priced **into that record**: no new record.

**The check.** Before this patch nothing compared the workload. What existed: a trial is ended when it falls behind the reference's profile, and `CARDBACK` leaves a card that copies back too much. A
settled choice without a priced reference, the usual state of a PyTorch program, had no check. A lent record is therefore checked for the whole run against the lender's sketch, which has at 4, 8, 16, ...
launches the threads launched so far and the bytes allocated, and which kernels ran:

| Difference | When it is asked | Limit |
| --- | --- | --- |
| work | before every launch, that launch included | more than 2 times the threads the lender had launched by its next point (and 1 Mi threads more); at a point also less than half |
| memory | at each point | 1.6 times, and 64 MiB apart |
| kernels | at every launch | more than 4 kernels the lender never ran, and more than a quarter of those seen |
| time | a CPU choice with no reference | 2.5 times its own profile at as many launches, and 0.5 s |

On a difference the lender's record is put back as it was, and the run goes on **from that launch**: by the settled policy of another variant of the family that matches so far (the run is then priced nowhere, it had two
plans), or as a program without a record, under its own key, with what a first run does (TORCHFIRST's card, if it applies). Its record and sketch are the family's next variant.

**Lengths.** Runs with other arguments may be longer or shorter, so with the switch on two policies' whole runs are compared only when their launches are within 10 %; otherwise their profiles are, at
the launches both reached. A trial longer than its reference is not ended for that.

**Side files.** The hint files beside the table (modules to load ahead, parsed kernels, library warm shapes) use the family's key without data files. They are hints: each is checked where it is used.

None of this changes what a launch computes. A wrong loan costs time only.

**Why not the primary key alone** (one record a program, whatever the arguments): a small and a large model through one script would share a record, and its choice would swing between
them; the first launches of the large one would run on the small one's plan with nothing to stop it.

## Rows with the switch on

Tree with 0230 and 0231. `same`/`new` as above; `vary`: the changed argument also changes the work a little (prompt 100 to 159 tokens and 48 to 87 new ones, 45,000 to 72,000 steps);
`same2` is the A/A control.

| Program | Row | ms a step or token | Speed of native | Wall s | Plan | Record | TORCHFIRST acted | Launch path sent |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| small GPT, token by token | native | 1.579 [1.524, 1.609] | 1.000 | 2.94 [2.90, 2.95] | - | - | - | - |
| small GPT, token by token | same | 2.275 [2.246, 2.293] | 0.694 | 3.15 [3.12, 3.67] | choice card, trial cpu | 1 | 0 | 15273..15604 |
| small GPT, token by token | same2 | 2.272 [2.244, 2.291] | 0.695 | 3.10 [3.08, 3.68] | choice card, trial cpu | 1 | 0 | 15370..15604 |
| small GPT, token by token | new | 2.553 [2.545, 2.579] | 0.619 | 3.37 [3.31, 3.39] | first card | 0 | 1 | 0 |
| small GPT, token by token | same-on | 2.274 [2.241, 2.295] | 0.694 | 3.14 [3.10, 3.66] | choice card, trial cpu | 1 | 0 | 15273..15604 |
| small GPT, token by token | new-on | 2.266 [2.233, 2.296] | 0.697 | 3.10 [3.08, 3.67] | choice card, trial cpu | 1 | 0 | 15273..15604 |
| small GPT, token by token | vary | 2.570 [2.556, 2.589] | 0.614 | 3.78 [3.38, 3.96] | first card | 0 | 1 | 0 |
| small GPT, token by token | vary-on | 2.280 [2.238, 2.289] | 0.693 | 3.55 [3.19, 3.86] | choice card, trial cpu | 1 | 0 | 16220..26524 |
| mini-B decode | native | 36.930 [36.191, 37.417] | 1.000 | 7.17 [7.09, 7.20] | - | - | - | - |
| mini-B decode | same | 44.639 [43.706, 45.809] | 0.827 | 7.70 [7.26, 8.74] | choice card, trial cpu | 1 | 0 | 121185..121875 |
| mini-B decode | same2 | 44.387 [43.197, 45.356] | 0.832 | 7.69 [7.59, 8.63] | choice card, trial cpu | 1 | 0 | 121178..121872 |
| mini-B decode | new | 56.507 [55.552, 58.143] | 0.654 | 8.86 [8.79, 8.97] | first card | 0 | 1 | 0 |
| mini-B decode | same-on | 44.673 [42.852, 45.128] | 0.827 | 7.69 [7.59, 8.66] | choice card, trial cpu | 1 | 0 | 121185..121874 |
| mini-B decode | new-on | 43.979 [43.057, 45.080] | 0.840 | 7.67 [7.60, 8.22] | choice card, trial cpu | 1 | 0 | 121185..121874 |
| mini-B decode | vary | 56.863 [56.110, 57.584] | 0.649 | 9.19 [8.21, 9.46] | first card | 0 | 1 | 0 |
| mini-B decode | vary-on | 44.645 [43.697, 46.047] | 0.827 | 8.17 [7.23, 9.03] | choice card, trial cpu | 1 | 0 | 99334..153671 |
| CUDA stencil, no PyTorch | native | 0.019 [0.019, 0.019] | 1.000 | 1.38 [1.37, 1.43] | - | - | - | - |
| CUDA stencil, no PyTorch | same | 0.019 [0.019, 0.019] | 0.996 | 1.38 [1.37, 1.43] | choice card | 1 | 0 | 60536 |
| CUDA stencil, no PyTorch | same2 | 0.019 [0.019, 0.019] | 0.995 | 1.37 [1.37, 1.43] | choice card | 1 | 0 | 60536 |
| CUDA stencil, no PyTorch | new | 0.032 [0.032, 0.032] | 0.588 | 2.16 [2.15, 2.16] | cold default | 0 | 0 | 0 |
| CUDA stencil, no PyTorch | same-on | 0.019 [0.019, 0.019] | 0.991 | 1.38 [1.38, 1.39] | choice card | 1 | 0 | 60536 |
| CUDA stencil, no PyTorch | new-on | 0.019 [0.019, 0.019] | 0.986 | 1.38 [1.38, 1.39] | choice card | 1 | 0 | 60536 |
| CUDA stencil, no PyTorch | vary | 0.032 [0.032, 0.032] | 0.588 | 2.06 [1.87, 2.26] | cold default | 0 | 0 | 0 |
| CUDA stencil, no PyTorch | vary-on | 0.019 [0.019, 0.019] | 0.994 | 1.32 [1.21, 1.43] | choice card | 1 | 0 | 51439..63547 |
| GPT training | native | 19.895 [19.876, 19.899] | 1.000 | 7.71 [7.70, 7.73] | - | - | - | - |
| GPT training | same | 20.375 [20.371, 20.394] | 0.976 | 7.86 [7.84, 7.88] | choice card | 1 | 0 | 24518 |
| GPT training | same2 | 20.368 [20.351, 20.381] | 0.977 | 7.82 [7.71, 7.84] | choice card | 1 | 0 | 24518 |
| GPT training | new | 20.375 [20.347, 20.392] | 0.976 | 7.95 [7.90, 7.98] | first card | 0 | 1 | 0 |
| GPT training | same-on | 20.369 [20.357, 20.396] | 0.977 | 7.86 [7.78, 7.88] | choice card | 1 | 0 | 24518 |
| GPT training | new-on | 20.380 [20.351, 20.382] | 0.976 | 7.79 [7.72, 7.86] | choice card | 1 | 0 | 24518 |
| GPT training | vary | 20.380 [20.369, 20.411] | 0.976 | 7.95 [6.91, 8.97] | first card | 0 | 1 | 0 |
| GPT training | vary-on | 20.378 [20.354, 20.396] | 0.976 | 7.85 [6.75, 8.86] | choice card | 1 | 0 | 18418..30618 |
| Ollama granite3.1-moe:1b | native | 2.400 [2.393, 2.405] | 1.000 | 4.68 [4.66, 4.68] | - | - | - | - |
| Ollama granite3.1-moe:1b | same | 2.768 [2.753, 2.778] | 0.867 | 5.16 [5.13, 5.17] | - | - | - | - |
| Ollama granite3.1-moe:1b | same2 | 2.787 [2.753, 2.799] | 0.861 | 5.16 [5.10, 5.41] | - | - | - | - |
| Ollama granite3.1-moe:1b | new | 2.776 [2.744, 2.813] | 0.864 | 5.15 [5.09, 5.61] | - | - | - | - |
| Ollama granite3.1-moe:1b | same-on | 2.770 [2.742, 2.907] | 0.866 | 5.17 [5.14, 5.17] | - | - | - | - |
| Ollama granite3.1-moe:1b | new-on | 2.759 [2.747, 2.893] | 0.870 | 5.35 [4.95, 5.76] | - | - | - | - |
| Ollama granite3.1-moe:1b | vary | 2.767 [2.742, 2.814] | 0.867 | 5.12 [5.08, 5.64] | - | - | - | - |
| Ollama granite3.1-moe:1b | vary-on | 2.785 [2.746, 2.789] | 0.862 | 5.31 [4.93, 5.62] | - | - | - | - |

`VGPU_HOST_GPU_DEFAULTS=0` (2 warm + 3 kept):

| Program | Row | ms a step or token | Speed of native | Wall s |
| --- | --- | --- | --- | --- |
| small GPT, token by token | native | 1.595 [1.591, 1.612] | 1.000 | 2.94 [2.91, 2.94] |
| small GPT, token by token | same0 | 19.128 [18.848, 19.419] | 0.083 | 9.64 [9.50, 11.71] |
| small GPT, token by token | new0 | 19.519 [19.291, 19.828] | 0.082 | 9.82 [9.77, 9.84] |
| mini-B decode | native | 36.591 [36.433, 37.518] | 1.000 | 7.12 [7.11, 7.17] |
| mini-B decode | same0 | 139.587 [138.504, 143.349] | 0.262 | 15.00 [14.91, 16.29] |
| mini-B decode | new0 | 125.723 [124.486, 125.834] | 0.291 | 15.09 [15.04, 15.16] |
| CUDA stencil, no PyTorch | native | 0.019 [0.019, 0.019] | 1.000 | 1.43 [1.43, 1.45] |
| CUDA stencil, no PyTorch | same0 | 0.019 [0.019, 0.381] | 0.993 | 1.37 [1.36, 22.98] |
| CUDA stencil, no PyTorch | new0 | 0.034 [0.034, 0.034] | 0.548 | 2.29 [2.28, 2.29] |

## The same program, another workload

`wrong.py`: workload A five times with a changed argument each time (its record settles), then B through the same program five times, then A twice; against B alone. One series.

| A, then B | Left at launch, because | B's first run: ms | B's plans over 5 runs | B's last run: ms | B alone, arguments changed, switch off: ms, median of 5 | Native: ms | A afterwards |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GPT decode; GPT training (another mode of one script) | 6, work | 20.27 | first card, choice card, choice card, choice card, choice card | 20.31 | 20.34 | 19.76 | choice card, 2.30 and 2.31 |
| mini, 256 wide, 2 layers; mini-B, 1024 wide, 12 layers | 8, memory | 57.69 | cold card, steady card, trial default, trial cpu, choice card | 44.20 | 56.86 | 36.91 | choice cpu, 6.05 and 6.10 |
| mini-B; mini, 256 wide, 2 layers | 8, memory | 5.90 | first card, trial card, trial cpu, choice card, choice card | 4.09 | 5.71 | 2.85 | choice card, 44.69 and 43.07 |
| stencil n=64; stencil n=4096 | 1, work | 0.4447 | cold default, trial default, trial card, choice card, choice card | 0.2672 | 0.4450 | 0.2667 | choice card, 0.0058 and 0.0057 |
| stencil n=4096; stencil n=64 | 4, work | 0.1358 | cold default, trial card, trial cpu, choice card, choice card | 0.0057 | 0.1364 | 0.0031 | choice card, 0.2673 and 0.2672 |
| stencil, 3,000 steps; stencil, 120,000 steps: the same workload, longer | kept | 0.0188 | choice card, choice card, choice card, choice card, choice card | 0.0188 | 0.0269 | 0.0188 | choice card, 0.0197 and 0.0198 |

"Left at launch 6" means that launch already ran on B's own plan. Every B ended on the card at its settled speed, where a B alone with
changed arguments and the switch off stays at a first run's. GPT training and mini-B settle on the card with the same command line too (rows above); the small mini and the stencils at these sizes have no such row.
A had its plan again at once. B's first run cost about what a first run costs. The small mini settled on the CPU as A of the second pair and on the card as B of the third: its whole runs are within
0.3 s of one another, and the router goes by them.

## The card's memory held by another process

mini-B needs 654 MiB of its own; `hog.c` leaves so much free. This stands for the too-large model.

| Free on the card | Row | Wall s of runs 1 to 6 | Plans |
| --- | --- | --- | --- |
| 1,500 MiB: it fits | native | 7.0, 7.0, 7.1, 7.0, 7.3, 7.0 | - |
| 1,500 MiB: it fits | switch off, same command line | 8.5, 7.7, 8.6, 7.6, 7.7, 7.6 | first card, trial card, trial cpu, choice card, choice card, choice card |
| 1,500 MiB: it fits | switch off, output path changed | 8.9, 8.8, 8.8, 8.8, 8.8, 8.9 | first card, first card, first card, first card, first card, first card |
| 1,500 MiB: it fits | switch on, output path changed | 8.8, 7.7, 8.6, 7.7, 7.7, 7.6 | first card, trial card, trial cpu, choice card, choice card, choice card |
| 899 MiB: it does not | native | out of memory, 6 of 6 | - |
| 899 MiB: it does not | switch off, same command line | 168.6, 144.7, 13.9, 15.3, 13.9, 13.5 | first card, trial card, trial cpu, trial default, choice cpu, choice cpu |
| 899 MiB: it does not | switch off, output path changed | 168.4, 168.5, 168.5, 168.9, 168.6, 168.6 | first card, first card, first card, first card, first card, first card |
| 899 MiB: it does not | switch on, output path changed | 168.7, 144.5, 14.1, 15.2, 13.9, 13.9 | first card, trial card, trial cpu, trial default, choice cpu, choice cpu |

At 899 MiB the first run tried 122,439 launches on the card and 122,418 failed. That run and the card trial after it, over 300 s together, are paid once with the switch on, and the first one in every run with it off.
**That a first run stays on a card that refuses nearly every launch, and that a card trial follows it, is not changed here.**

## First runs also differ in their bits

mini-B (fp16): the final logits of the settled runs are native's, bit for bit. In runs without a record they differ from native's by up to 0.0032 (the largest logit is 2.14), and from one first run to the next:
7 changed-argument runs on the base gave 7 results, all with native's tokens. GPT training's loss is one float32 step away in a first run. This is the base's behaviour, seen while making these rows. A
possible cause, not tested: 322 library calls of such a run take the older path while their kernel is prepared, so the path may depend on time. With the switch on, the settled runs with changed arguments
(the fourth and later ones) had native's logits.

## Limits

* A data file of 16 MiB or more with a new path (an input video, a dataset shard) is still a new family.
* More than 8 workloads through one program: the one not used for longest starts again as a first run.
* Workloads that launch the same grids of the same kernels with as much memory and differ only inside the kernels (a loop count, sparsity) are not told apart by work or memory. A trial has its
  reference; a CPU choice has the time check; a card choice stays on the card.
* A script that imports the code that changed is the same family (only the script's own content is in the key). The check decides.
* A run lent a record in the middle of its trials continues them: the third run may be a CPU trial, as with the same command line.
* The switch is read by the NVIDIA card path only; the AMD path's record is unchanged.

## Whether it should be a default

Not yet; I recommend it as a candidate after the measurements below. The rows say yes: changed arguments cost nothing more than the same command line, in four programs (Ollama never had the
problem), and five pairs of different workloads and one longer run each ended on a good plan. Still to be measured:

1. Other cards. All rows are one A10G. The thresholds (2 times the work, 1.6 times the memory) come from reasoning and these programs, not from a sweep.
2. Programs whose work depends on their data (a batch size found at run time, early stopping, mixed prompts of very different lengths in one script). A prompt more than about twice as long is another variant
   by the work rule; eight variants may be too few there.
3. Several runs of one program at the same time, which now share one record. The last save wins, as before between any two programs, but they are more often the same record now.
4. A record settled with the card free and lent while another process holds it (the same is true today of the same command line).
5. A larger set of real scripts with the switch on, for wrong loans that the check misses: they would show as a run slower than its first run.

## Proofs

`scripts/r38-routekey/proofs.sh` on the A10G host, against 53f9e0177. The commit after 6f536cbb3 changes documents, data and scripts only.

| | 0a97f2f30 (0230 alone) | 6f536cbb3 (0230 and 0231) |
| --- | --- | --- |
| Unit tests | 219 of 219 | 220 of 220 |
| Stand-in suites | 30 of 30 | 30 of 30 |
| 140 files, nothing set | 0 different | 0 different |
| 140 files, `VGPU_HOST_GPU_DEFAULTS=0` | 0 different | 0 different |
| `check.sh`, `turbo-lint.sh` | ok | ok |

The 140 files run without a card, so they say that simple mode and the CPU paths kept their bits; the router's part is in the unit tests, the stand-in suites and the rows. `ROUTEKEY=1` was not run
through the 140 files or the other stand-in suites. Data: `routekey-r38-data/`.

Code: `include/vgpu/host_gpu_r38_routekey.hpp` (no driver, no engine state), `src/runtime/host_gpu_r38_routekey_members.inc`. Tests: `tests/unit/test_turbo_routekey_r38.cpp`, and the stand-in suite
`routekey` (`nvidia/tests/e2e/run_host_gpu_r38_routekey_stub.sh`). The run prints `host_gpu_routekey: on=1 ... lent= from= left= moved=` in its summary.
