# Round 38 part J: say why turbo runs on the CPU (patch 0227)

Turbo could leave the host GPU without a word. It now prints one line on stderr for each cause, once in a process. Nothing about
where the work runs has changed, and nothing goes to stdout.

Switch: `VGPU_HOST_GPU_NOTICE` (r28_env, on by default). `VGPU_HOST_GPU_NOTICE=0`, `VGPU_QUIET=1` and `VGPU_HOST_GPU_DEFAULTS=0`
turn it off. Every line starts with `host_gpu: notice: ` and ends with ` (VGPU_HOST_GPU_NOTICE=0 hides this line)`.

## The lines

| Cause | When | Text |
| --- | --- | --- |
| Card held, no context | The driver answers "out of memory" (2) to the context | another process holds the host GPU's memory and leaves no room for this program, which runs on the CPU (host GPU mode off); nvidia-smi shows the process |
| Card not available | The driver answers "device unavailable" (46) | the host GPU is not available (another process has it in exclusive compute mode, or its compute mode is prohibited), so this program runs on the CPU (host GPU mode off); nvidia-smi shows both |
| Card partly held | GPU memory could not be put on the card, it would have fitted an empty card, and others held more than 768 MiB at the start | this program uses X GiB of GPU memory so far, and other processes held about Y GiB of the host GPU's Z GiB when it started, so some or all of its work runs on the CPU, slower; nvidia-smi shows the processes |
| Does not fit | The same refusal in every other case | this program's GPU memory (X GiB so far) does not fit the host GPU (Z GiB, F GiB of it free), so some or all of its work runs on the CPU, slower |
| Router, chosen | The run is on the CPU by the recorded choice and is 2 s old | this program runs on the CPU: its earlier runs were faster there (A s, against B s with the host GPU); VGPU_HOST_GPU_ROUTE=card always takes the host GPU |
| Router, comparing | The run is a CPU trial and is 2 s old | this run is on the CPU, to compare it with the host GPU; later runs take the faster of the two; VGPU_HOST_GPU_ROUTE=card ... |
| Router, measured now | The run itself settled on the CPU | this program now runs on the CPU: it measured faster there than with the host GPU; VGPU_HOST_GPU_ROUTE=card ... |

The first three rows are one cause and share one line a process. The first two replace `host_gpu: no context; mode off`, which stays for other driver errors and
with the notice off. The router says nothing when the user set `VGPU_HOST_GPU_ROUTE`, or after a memory line in the same process.
The 2 s (`VGPU_HOST_GPU_NOTICE_AFTER_S`) keep short programs quiet.

## Where the code is

`include/vgpu/host_gpu_r38_notice.hpp` has the texts, the switch, the once-per-process record and the writer. Another part says a
line with `r38nt::say(Cause, text)`. `src/runtime/host_gpu_r38_notice_members.inc` has the triggers. The writer polls stderr first,
blocks SIGPIPE, keeps errno and writes a line with one `write`.

## Measured on an A10G (22.1 GiB)

`notice-r38-data/card.md`: a PyTorch program, base tree and new tree, the same result in every case.

| Case | Base says | New lines |
| --- | --- | --- |
| Card free | nothing | 0 |
| Another process holds 22.3 GB | `no context; mode off` | 1 |
| Another process holds 16 GB | nothing (0 of 405 launches on the card) | 1 |
| Exclusive compute mode | `no context; mode off` | 1 |
| Program of 24.1 GiB | nothing (0 of 405 launches on the card) | 1 |

`notice-r38-data/apps.md`: programs that read stderr.

* Ollama 0.21.0, smollm2:135m, the card taken: 8 servers, line on and off in turn. Same texts, no `level=ERROR` line, decode
  12.02 to 12.07 tok/s with the card full and 10.67 to 10.75 with it partly held, on and off alike.
* The router over 8 runs of one program: run 3 says that it compares, runs 6 to 8 that the CPU was chosen; the others say nothing.
* pytest, the card taken: a file that checks its own stdout, a child's stdout and a child's merged output passes with capture fd, sys
  and off, line on and off. The lines were there: one in the pytest process and one in the child when on, none when off.

## Cost when there is nothing to say

`notice-r38-data/rows.tsv`, from `scripts/r38-notice/rows.sh`: 2 warm + 5 kept rounds, rotated order, medians [min, max].

| Row | native | base | new | new again (A/A) | new, DEFAULTS=0 |
| --- | --- | --- | --- | --- | --- |
| granite3.1-moe:1b prefill, tok/s | 14552 [14541, 14562] | 9822 [9765, 9890] | 9880 [9775, 10171] | 9873 [9831, 10184] | 1225 [703, 1237] |
| granite3.1-moe:1b decode, tok/s | 414.1 [412.9, 415.1] | 357.5 [348.2, 360.9] | 359.9 [357.5, 360.8] | 359.0 [357.8, 360.9] | 239.4 [237.6, 242.8] |
| smollm2:latest prefill, tok/s | 10094 [10081, 10100] | 6099 [6089, 6250] | 6097 [6052, 6237] | 6111 [5957, 6221] | 2844 [2827, 2879] |
| smollm2:latest decode, tok/s | 217.7 [217.4, 217.9] | 204.5 [204.4, 205.5] | 204.9 [204.0, 205.2] | 204.7 [204.1, 205.4] | 177.3 [176.1, 178.4] |
| 40,000 small launches, s | 1.745 [1.669, 1.787] | 2.215 [2.204, 2.714] | 2.211 [2.173, 2.778] | 2.187 [2.149, 2.746] | 3.622 [3.560, 3.649] |

No difference between base and new beyond the A/A, no notice line, and the same Ollama texts within base and new. The launch program's
printed sums vary between runs on the base tree as well (2 values in 5 runs on base and on new). With `DEFAULTS=0` there were 5 values,
and 2 texts for granite; that control was run on the new tree only, so it is not compared with base.

## Proofs

All on commit f9904bdf3 (rig: A10G, 8 vCPUs, CUDA 13.0); the commit after it changes only docs and `scripts/r38-notice/`.
`notice-r38-data/proofs.md`:

* apply.sh, check.sh (615 files), turbo-lint: ok.
* Unit tests: 219 of 219, with `test_turbo_notice_r38`.
* Stand-in suites: 30 of 30, with the new suite `notice`.
* 140-file exactness against base 53f9e0177: 0 different, with the switches unset and with `VGPU_HOST_GPU_DEFAULTS=0`.

The card cases, Ollama and router runs above were made on 518de533e, which has the same library sources.

## Not covered

* Kernels that the size rules or the history of a short program keep on the CPU, and router runs under 2 s.
* AMD cards, and a window spread over several cards.
* Refusals of library calls alone with `VGPU_HOST_GPU_UNBACK=0`.
* A process that takes the card after this one started is not named: the "does not fit" line then shows what is free.
