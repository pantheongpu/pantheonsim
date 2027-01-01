# Round 28 part R: what of a run the card does not speed up, and the first forward's text work (patch 0074)

Branch `r28-load`. Patch `turbo/patches/0074-load.patch`, files `turbo/files/include/vgpu/host_gpu_r28_load.hpp`,
`turbo/files/src/runtime/host_gpu_r28_load_members.inc`, `turbo/files/src/runtime/host_gpu_r28_load_rt.inc`,
`turbo/files/tests/unit/test_turbo_load_r28.cpp`. Switch `VGPU_HOST_GPU_LOAD` (off unless set to 1). Scripts `scripts/r28-load/`, data
`docs/load-r28-data/`.

Every number here was measured on one rig: AWS g5.4xlarge, NVIDIA A10G (sm_86, 24 GB), 16 vCPU AMD EPYC 7R32 (AVX2, no AVX-512), in
eu-central-1. Numbers are medians with the range in brackets. Nothing is compared with a number from another rig or another round.

## 1. The question

Part R's evidence was: mini-h8192 decodes 5.1 -> 12.3 tok/s with the card, but the whole run goes 45.6 -> 44.8 s. So where does the rest of a
run go, and which of it is the simulator's to shrink? The plan named three candidates: the weight load (copied into simulated memory, then pushed
to the card), large host-to-device copies, and teardown.

## 2. The whole process by phase (measured before building anything)

`scripts/r28-load/decide.sh`: 3 timed rounds after one unrecorded warm-up, variants alternating, vCPUs 0-15, one process at a time, the driver's
compute cache warm (the cold cache is part S). Build: r28-base 5fe1a74e. Variants: `host` = turbo with the card hidden; `card` = the default
(the router; its table warm after the warm-up); `all` = `VGPU_HOST_GPU_ALL=1`; `native` = the same program on the real card with no simulator.
Each variant has its own `VGPU_HOST_GPU_ROUTE_DIR`. mini-Ergo is `scripts/r28-load/mini_phase.py` (mini_ergo.py with a clock around each phase;
same result hash). Ollama is 0.21.0, started fresh for every run, with `OLLAMA_VULKAN=0 GGML_VK_VISIBLE_DEVICES=-1`; its log says the Vulkan
back end is disabled and the device is `library=CUDA`, the simulated A10G. Full tables: `docs/load-r28-data/decide/tables.md`.

Seconds, host / card / all / native:

| phase | mini-B | mini-h8192 |
| --- | --- | --- |
| whole run | 8.53 / 7.10 / 7.19 / 5.76 | 62.85 / 61.09 / 60.89 / 56.98 |
| wrapper and Python start | 0.05 / 0.05 / 0.05 / 0.01 | 0.05 / 0.05 / 0.05 / 0.01 |
| import torch | 1.28 / 1.32 / 1.32 / 1.29 | 1.27 / 1.32 / 1.32 / 1.28 |
| weights: torch.randn on the CPU | 2.64 / 2.44 / 2.53 / 2.64 | 48.18 / 48.31 / 48.30 / 48.49 |
| weights: CPU cast to bf16 | 0.04 / 0.04 / 0.04 / 0.04 | 3.89 / 3.93 / 3.89 / 4.12 |
| weights: host-to-device copy | 0.094 / 0.096 / 0.098 / 0.242 | 1.88 / 1.89 / 1.90 / 1.55 |
| prefill (first forward) | 2.94 / 1.58 / 1.57 / 0.59 | 2.84 / 1.88 / 1.87 / 0.52 |
| decode | 0.99 / 0.81 / 0.80 / 0.30 | 3.76 / 1.38 / 1.36 / 0.35 |
| teardown | 0.46 / 0.60 / 0.61 / 0.57 | 0.96 / 1.17 / 1.17 / 0.57 |

On mini-h8192 the later push of the weights to the card (inside the prefill) is 11.05 GiB in 1.02 s (the pipe's line of one logged run).

| phase | Ollama granite3.1-moe:1b | Ollama smollm2:latest |
| --- | --- | --- |
| whole run (start, 3 requests, stop) | 28.76 / 5.77 / 5.75 / 2.44 | 49.56 / 5.93 / 5.65 / 2.48 |
| server start | 0.35 / 0.38 / 0.38 / 0.57 | 0.35 / 0.38 / 0.38 / 0.56 |
| load (Ollama's load_duration) | 1.75 / 1.78 / 1.77 / 1.50 | 1.75 / 2.04 / 1.78 / 1.51 |
| first prefill (66 and 48 tokens) | 8.35 / 2.17 / 2.15 / 0.014 | 6.89 / 1.88 / 1.88 / 0.011 |
| decode, 8 tokens | 0.70 / 0.20 / 0.19 / 0.025 | 1.31 / 0.33 / 0.33 / 0.036 |
| a later prefill, 263 tokens | 15.47 / 0.21 / 0.19 / 0.019 | 29.17 / 0.22 / 0.21 / 0.022 |
| stop | 0.11 / 0.21 / 0.21 / 0.16 | 0.11 / 0.21 / 0.21 / 0.16 |

In the `card` column one of the three rounds of each Ollama model ran everything on the CPU (whole run 28.9 s and 50.0 s, the host's text):
the router's trial round. The medians above are not moved by it; section 6 counts such rounds apart.

What the tables say:

1. **mini-Ergo's run is the program's own CPU work.** On mini-h8192, 48.3 s of torch.randn and 3.9 s of the cast are 85% of the 61 s, and they
   are the same natively. That is why the card's faster decode barely moved the whole run. Nothing in this stack can shrink it.
2. **The weight copies are small.** The copy into simulated memory is 1.89 s for 10.8 GiB on mini-h8192 (native 1.55 s) and 0.10 s on mini-B
   (faster than native). The push to the card is 1.0 s on mini-h8192 and 0.15 s for granite's 1.57 GiB. Ollama's load is within 0.03 s of the
   host-only run on granite.
3. **Teardown is small.** 0.2 s over host-only on mini-h8192 and 0.6 s over native. On Ollama the unload is 0.24 s against 0.31 s natively and
   nothing is pulled back at unload.
4. **The large piece that is the simulator's is the first forward on Ollama**: 2.17 s on granite against 0.21 s for a later prefill four times
   as long, and 0.014 s natively. It is paid in every run, with the driver's cache warm.

### Where the first forward goes

`perf record` (999 Hz, DWARF call graphs) over the window from the end of the load to the first answer of one granite run with the card
(`docs/load-r28-data/decide-perf/`). 81% of the samples are inside the card's launch path, almost all on one thread, while 15 vCPUs idle:

| share of the window | where |
| ---: | --- |
| 58% | `module_card`: choosing and reading the card's image of a module, the first time a kernel of it is launched |
| 14-18% | ... of which the fatbin's PTX decompressed (zstd) |
| 16% | ... `ptx_card_scan` (a parse of the whole text) |
| 23% | ... `scan_ptx_for_card` (a second pass over the whole text) |
| 22-27% | `function_for`: of which `ptx_card_rewrite` 16-19% (a third pass, parsing again) and the driver's `cuModuleLoadData` 6-8% |

So about 1.7 s of the 2.2 s is text work on the launching thread: 19 modules of ggml-cuda, each a PTX text of 1 to 5 MB (62 MB for the 38 texts
the driver is given: every module before and after the rewrite), decompressed, read twice and rewritten, one after the other.

### Part S's switch does not remove it

Part S (`VGPU_HOST_GPU_COLD=1`, patch 0075) compiles one card module per launched kernel on a worker. With the driver's cache warm it leaves
the first prefill where it was: 2.28 s (2.26-2.31) with COLD=1 against 2.18 s without, on granite (section 6 has the rows). perf with
COLD=1 (`docs/load-r28-data/cold-perf/`, taken on part S's earlier commit 2e781e0a): `module_card` 44%, part S's `r28cold_module` 18% (the same
`ptx_card_rewrite` 12%, its own text checks 6%), the worker's `cuModuleLoadData` 3.4%. Part S moves the driver's compile, which is small when
the cache is warm; the text work is whole-module and still on the launching thread.

## 3. What was built, and what was not

**Not built: weights straight to the card, threaded or mapped copies, a cheaper teardown.** The numbers above bound them: copying the weights
to the card once, from the program's buffer, could save at most the 1.9 s copy of mini-h8192's 61 s (3%) and 0.1 to 0.3 s on Ollama, and the
host RAM the weights take. It also has a real downside: anything on the CPU side that later reads the weights (a launch the simulator keeps
pulls everything back) pays the copy then. Teardown has 0.2 to 0.6 s to give on mini-Ergo and nothing on Ollama. None of it was built; these
are the measured ceilings, not results.

**Built: the card's PTX text prepared ahead of the first forward** (`VGPU_HOST_GPU_LOAD=1`).

- `CardSource::list` (the fatbin's images decompressed), `ptx_card_scan`, `scan_ptx_for_card` and `ptx_card_rewrite` are pure functions of the
  text and a few switches. With the switch on, the launching thread's calls leave a small record: which registered fatbins the card was given as
  PTX, and the arguments the calls had (the card's sm, the mode's switches, the rewrite's window base and size).
- The next run of the same program reads the record when it starts. When the program registers a fatbin that the record names
  (`__cudaRegisterFatBinary`, at library load, before the model is loaded), worker threads (half the cores, at most 4;
  `VGPU_HOST_GPU_LOAD_THREADS`) make the same calls ahead, while the program loads its weights.
- At the module's first launch `module_card` and `function_for` (and part S's `r28cold_module`) take a worker's result only when its text is
  byte for byte the text they hold and every argument is the one they would pass. Otherwise they make the call themselves, as before. A job
  still queued when the launching thread arrives is dropped; one that is running is waited for (it is the same work).
- No driver call moves, and the driver is given the same text either way (section 5).

The record is a file `load-<16 hex digits>.r28` in the route table's directory (`VGPU_HOST_GPU_ROUTE_DIR`; with `=off` there is no record and
the switch does nothing). Its name is a hash of the program's key (patch 0067's `program_key` of the command line, a `--port` value left out),
the driver's version line, the card's model line and the simulator's build stamp, the same things patch 0067 keys its table file by. So a
record made under another driver, card or build is never found. The file holds the fatbins' digests and the switches, nothing else: no path, no
argument (pinned by the unit test and by stub step 74). It is rewritten whole and renamed into place at each change, because a server's runner
is killed, not ended. A module unused for three runs is dropped from it; at most 512 modules.

### An engine race found on the way

`nvidia/src/fatbin.cpp` `zstd()` set its "tried" flag before `dlopen` had returned. A second thread asking in that window was told there is no
zstd; its fatbin's PTX was then dropped without a message and the module's kernels stayed in the simulator ("the module has no image the card
can load"). One thread loaded fatbins until now, so it never showed; the first run with workers lost all but one of granite's 19 modules and went to the CPU
(30.7 s). Patch 0074 makes the load `std::call_once`. The same code is in the public engine; main has the diff and a unit test for it
(8 threads at once: 0 of 20 runs pass with the old loader, 20 of 20 with the fix, built by hand on the rig).

### The engine hunks

Fifteen small hunks, every one at least four lines away from patch 0075's, so 0074 and 0075 apply in either order (0074 is a diff on 0067;
`scripts/r28-load/mkhunks.py` makes the hunks and `mkpatch.sh` the patch):

- `src/runtime/host_gpu.cpp`: two includes; the three calls (`r28load_scan`, `r28load_ptxscan`, `r28load_rewrite` in place of the three
  functions); the summary line; the init call; `r28load_drain()` at exit; the include of the process's part.
- `nvidia/src/runtime_api.cpp`: an include; four lines in `__cudaRegisterFatBinary`; `__cudaUnregisterFatBinary` drains the workers (no worker
  is left reading a fatbin that is going away).
- `nvidia/src/fatbin.cpp`: the `call_once` above.
- `nvidia/tests/e2e/run_host_gpu_stub.sh`: step 74.

One line outside the patch: in part S's `turbo/files/src/runtime/host_gpu_r28_cold_members.inc`, `r28cold_module` calls `r28load_rewrite(...)`
where it called `ptx_card_rewrite(...)` (the same result; the same call with the switch off). Part S does not carry that line; it is on this
branch and has to be kept when the two are folded.

## 4. Tests

- Unit test `tests/unit/test_turbo_load_r28.cpp` (in `turbo.yml`'s target list and `-R` expression), 9 cases: the switch and the worker count;
  the record (what is written is read back, every truncation and several foreign texts refused, ageing, the cap, no path in the text); the
  record's key (program, driver, card and build each change it; a record under another key is not found); a fatbin's digest; a worker's
  results equal the launching thread's own calls field for field, and are handed out only for the same bytes and arguments, the rewrite once;
  a long text that differs only in the middle (same index key) is no hit; retargeted sm_90 text; modules that are not prepared; a queued job
  dropped, a running one waited for, the end leaving no worker; the process's record.
- Stand-in driver, `run_host_gpu_stub.sh` step 74, on the PTX-only build of host_gpu_fit.cu: no line and no record with the switch off; the
  first run with it leaves a record of one module that names nothing of the program; the second run prepares the module and every call takes
  the worker's result; the driver's calls and the program's output are those of the run without the switch; a run without the wait is right
  whoever gets there first; a bad record is ignored and replaced; no route directory, no record.

## 5. Bits

- Simple and exact mode, and turbo without a card: `scripts/r27/prove65.sh` (16 whole programs and 19 kernels, simple and turbo, the D2H hash
  and the counters, no card visible), r28-base 5fe1a74e against the final build: **140 files, 0 different**, no empty hash file, no failing
  run. (The final build holds patch 0075 as well.)
- What the card is given: `VGPU_HOST_GPU_PTX_DUMP` writes every PTX text handed to the driver, before and after the rewrite, named by its
  hash. Without the switch and with it (the run that has the record): granite **38 of 38 files byte-identical**, smollm2 **30 of 30**
  (`scripts/r28-load/ab.sh` stage v; `docs/load-r28-data/ab/verify/ptx.txt`). In those runs 19 and 15 modules were read ahead and rewritten
  ahead by workers and 0 by the launching thread; in the first run with the switch 0 ahead and 19 and 15 by the launching thread.
- The generated text is the same in every card round of every variant: granite `' began to read. The first recipe was'`, smollm2
  `' began to read. "I have a'`. These are also the texts of the native run. The router's host-only trial rounds give the host's text
  (`' began to read. He was ama'`, `' began to read. "Ah, a'`), with and without the switch.
- mini-B against the host-only run (stage v): ids the same; 1,664 of 2,048 last logits differ, worst |error| / max |logit| = 9.8e-4, no NaN,
  with the switch and without. Against the run without the switch: **0 logits differ**. The switch changes nothing there: PyTorch's modules
  reach the card as cubins, not PTX, so nothing is recorded or prepared (the summary line counts 0 everywhere).
- The switch has no verify error of its own to report: it changes when a text is made, not the text. The card path's error is the one above,
  unchanged.

## 6. Before and after

`scripts/r28-load/ab.sh`, final build (r28-load e8d92ac9: patches 0074 and 0075 on r28-base; part S at 25159163). 5 timed rounds after one
unrecorded warm-up round, variants alternating in a changing order, vCPUs 0-15, one process at a time, driver cache warm. Every variant has its
own `VGPU_HOST_GPU_ROUTE_DIR` (`<root>/route/<row>/<variant>`, emptied first); the warm-up round of a LOAD variant is the one that leaves the
record. Ollama 0.21.0, Vulkan off, device `library=CUDA` (the simulated A10G) in every run. "Whole run" is the server's start, three requests
(a 1-token answer to a short prompt: the load and the first prefill; 8 tokens; a 263-token prompt), the unload and the stop.
Data: `docs/load-r28-data/ab/`.

### Ollama granite3.1-moe:1b

| variant | rounds | whole run, s | load, s | first prefill, s | 8-token decode, tok/s | later prefill, s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ALL=1 (A) | 5 | 5.82 (5.82-5.83) | 1.78 (1.77-1.78) | 2.18 (2.15-2.19) | 39.5 (39.1-44.1) | 0.202 (0.196-0.213) |
| ALL=1 (A again: the control) | 5 | 5.81 (5.80-5.87) | 1.77 (1.77-1.78) | 2.18 (2.16-2.18) | 41.2 (39.0-41.6) | 0.206 (0.202-0.214) |
| ALL=1 LOAD=1 | 5 | **3.62 (3.61-3.65)** | 1.78 (1.78-1.79) | **0.53 (0.52-0.53)** | 139.5 (126.0-141.2) | 0.209 (0.200-0.213) |
| ALL=1 COLD=1 | 5 | 6.00 (5.94-6.04) | 1.78 (1.77-1.78) | 2.28 (2.28-2.29) | 38.4 (36.9-40.3) | 0.203 (0.199-0.219) |
| ALL=1 COLD=1 LOAD=1 | 5 | 3.75 (3.74-3.78) | 1.78 (1.78-1.80) | 0.61 (0.60-0.63) | 104.0 (100.9-107.3) | 0.216 (0.205-0.219) |
| default (router), card rounds | 4 | 5.81 (5.80-5.85) | 1.78 (1.78-1.78) | 2.18 (2.17-2.19) | 41.5 (40.7-44.2) | 0.199 (0.196-0.202) |
| default LOAD=1, card rounds | 4 | 3.62 (3.61-3.63) | 1.78 (1.78-1.78) | 0.53 (0.53-0.53) | 139.2 (138.0-141.7) | 0.211 (0.197-0.212) |
| default, the router's trial round | 1 | 29.04 | 1.78 | 8.40 | 11.1 | |
| default LOAD=1, the router's trial round | 1 | 29.09 | 1.78 | 8.38 | 11.1 | |

### Ollama smollm2:latest

| variant | rounds | whole run, s | load, s | first prefill, s | 8-token decode, tok/s | later prefill, s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ALL=1 (A) | 5 | 5.71 (5.69-5.99) | 1.79 (1.77-2.04) | 1.89 (1.87-1.91) | 23.8 (23.6-25.1) | 0.222 (0.214-0.223) |
| ALL=1 (A again: the control) | 5 | 5.71 (5.68-5.74) | 1.78 (1.78-1.79) | 1.90 (1.89-1.91) | 23.7 (22.9-24.4) | 0.214 (0.200-0.223) |
| ALL=1 LOAD=1 | 5 | **3.87 (3.60-3.90)** | 2.04 (1.79-2.04) | **0.48 (0.47-0.49)** | 109.4 (104.1-116.2) | 0.221 (0.218-0.222) |
| ALL=1 COLD=1 | 5 | 5.89 (5.87-5.92) | 1.78 (1.78-1.79) | 2.01 (2.00-2.01) | 22.5 (21.8-23.4) | 0.219 (0.217-0.226) |
| ALL=1 COLD=1 LOAD=1 | 5 | 4.02 (3.77-4.05) | 2.04 (1.78-2.04) | 0.58 (0.57-0.59) | 88.5 (83.1-88.7) | 0.223 (0.216-0.225) |
| default (router), card rounds | 4 | 5.76 (5.69-6.00) | 1.79 (1.78-2.04) | 1.89 (1.86-1.91) | 23.8 (23.0-24.2) | 0.214 (0.202-0.223) |
| default LOAD=1, card rounds | 3 | 3.90 (3.88-3.91) | 2.04 (2.04-2.05) | 0.48 (0.47-0.49) | 112.8 (105.0-113.2) | 0.222 (0.219-0.223) |
| default, the router's trial round | 1 | 50.40 | 2.04 | 6.89 | 6.0 | |
| default LOAD=1, the router's trial round | 1 | 50.59 | 2.04 | 6.89 | 6.0 | |

What the rows say:

- The first prefill goes from 2.18 s to 0.53 s on granite and from 1.89 s to 0.48 s on smollm2; the whole run from 5.82 s to 3.62 s (-38%)
  and from 5.71 s to 3.87 s (-32%). The two control columns agree to 0.01 s on the first prefill.
- The 8-token decode is faster too (39.5 -> 139.5 tok/s on granite): it is the second request of the process, and the modules whose kernels
  are first launched there were prepared as well. A later prefill is unchanged.
- With part S's COLD=1 the gain is the same size (2.28 -> 0.61 s, 2.01 -> 0.58 s). COLD=1 itself costs about 0.1 s here, with or without LOAD
  (warm cache; its case is the cold one).
- Under the router the card rounds are the ALL=1 rows. In each default variant one of the five rounds was the router's host-only trial
  (29 s and 50 s, the host's text). The switch does not change a trial round (29.09 s against 29.04 s, 50.59 s against 50.40 s; one round
  each): the workers' work is spent for nothing there.
- **A cost that shows: smollm2's load.** Ollama's load_duration for smollm2 takes one of two values in these runs, 1.78 s or 2.04 s, with and
  without the switch (it is 2.04 s in 2 of the 5 A rounds and in none of the control's). With the switch it is the higher one more often
  (4 of 5 rounds, and 3 of 5 with COLD=1). The workers run during the load, so they are the likely cause, but this was not isolated. The
  whole-run numbers above include it. granite's load does not move (1.78 s in every round).
- The worker count does not move the whole run (smollm2, ALL=1, 5 rounds each, own pass; `docs/load-r28-data/ab/threads-smollm2-latest.jsonl`):

  | workers | whole run, s | load, s (the five rounds) | first prefill, s |
  | --- | ---: | --- | ---: |
  | no switch | 5.74 (5.67-5.98) | 1.78 2.04 1.77 1.80 1.78 | 1.89 (1.89-1.90) |
  | 1 | 3.85 (3.81-3.87) | 1.79 1.79 1.79 2.04 1.79 | 0.70 (0.46-0.75) |
  | 2 | 3.85 (3.57-3.87) | 2.04 2.04 2.04 2.04 1.79 | 0.48 (0.46-0.49) |
  | 4 (the default here) | 3.87 (3.85-3.89) | 2.04 2.04 2.04 2.04 2.04 | 0.47 (0.46-0.49) |
  | 8 | 3.88 (3.60-3.90) | 2.04 2.04 2.04 2.04 1.79 | 0.49 (0.45-0.49) |

  With one worker the load keeps its lower value but the work is not finished when the first forward starts, and the first prefill is longer by
  about what the load saved; with more workers it is the other way round. The rounds with both low values (3.57 s, 3.60 s) show there is about
  0.25 s more to have on smollm2. Not found: what in the load the workers slow down.
- One round failed and is left out: default LOAD=1 on smollm2, round 3, where the server could not bind its port (the measuring script's port
  pick; the server never started). In an earlier pass on commit 7af1ab61 (same numbers to 0.02 s on the first prefill; its data was not kept) one round failed after its three requests had answered, when
  Ollama's own server panicked (nil pointer) in `GET /api/ps` while the script polled the unload.

### The record's edge cases

3 single runs each, alternating, the route directory set up fresh before every run (`ab.sh` stage s):

| case | granite whole run, s | granite first prefill, s | smollm2 whole run, s | smollm2 first prefill, s |
| --- | ---: | ---: | ---: | ---: |
| ALL=1, no switch | 5.88 (5.87-5.91) | 2.19 (2.17-2.21) | 5.72 (5.69-6.01) | 1.88 (1.88-1.91) |
| LOAD=1, no record yet (the first run) | 5.88 (5.85-5.90) | 2.19 (2.18-2.20) | 5.76 (5.76-5.82) | 1.93 (1.92-1.93) |
| LOAD=1, this model's record left by an earlier build | 5.90 (5.86-5.95) | 2.20 (2.20-2.20) | 5.83 (5.77-6.01) | 1.93 (1.92-1.93) |
| LOAD=1, the other model's record in the directory | 5.89 (5.88-5.90) | 2.20 (2.20-2.22) | 5.79 (5.73-6.05) | 1.92 (1.91-1.93) |
| LOAD=1, a record whose switches are not this run's | 4.91 (4.90-4.94) | 1.45 (1.45-1.48) | 5.08 (5.06-5.09) | 1.27 (1.26-1.27) |

- The first run with the switch equals a run without it on granite; on smollm2 its first prefill is 0.04 s longer (1.93 s against 1.88 s,
  3 runs each: outside the ranges, small, and not explained; the only extra work is writing the small record at each change).
- A record from an earlier build, or from the other model, has another file name and is not found: the run is the first-run row. (Ollama's
  runner has a different key for each model.) The earlier build's record is a real one, left by commit 39d2513b.
- A record with other switches (here `printf_off` flipped and another window base, edited by hand): the workers' second pass and rewrite are
  refused because their arguments differ, the fill and the first scan are still taken. No result is used that does not match, the text out is
  the same, and the run is faster than without the switch, not slower.

### mini-Ergo

`ab.sh` stage m, 5 rounds after a warm-up, `mini_phase.py`, `--gpu nvidia/l40s` (mini-B: hidden 1024, 12 layers, prompt 128, 8 new tokens;
mini-h8192: the h8192 configuration, prompt 32, 16 new tokens). The switch prepares nothing for these programs (section 5), so the rows are a
check that it costs nothing.

| row | variant | whole run, s | weights, s | of which H2D copy, s | prefill, s | decode, s | teardown, s | result hash |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| mini-B | ALL=1 (A) | 7.21 (7.14-7.32) | 2.79 (2.76-2.87) | 0.098 (0.096-0.100) | 1.59 (1.58-1.60) | 0.803 (0.789-0.817) | 0.603 (0.596-0.652) | 55b60d5ee0d96000 |
| mini-B | ALL=1 (A again) | 7.12 (7.03-7.28) | 2.75 (2.67-2.86) | 0.098 (0.096-0.098) | 1.58 (1.58-1.60) | 0.795 (0.782-0.801) | 0.597 (0.594-0.651) | 55b60d5ee0d96000 |
| mini-B | ALL=1 LOAD=1 | 7.17 (7.10-7.25) | 2.74 (2.69-2.85) | 0.097 (0.095-0.099) | 1.59 (1.58-1.60) | 0.802 (0.785-0.810) | 0.603 (0.592-0.656) | 55b60d5ee0d96000 |
| mini-B | default (router) | 7.11 (7.10-8.67) | 2.75 (2.74-2.78) | 0.097 (0.094-0.099) | 1.58 (1.57-2.95) | 0.802 (0.777-1.025) | 0.598 (0.535-0.602) | 55b6... in 4 rounds, 38f3... (the host's) in 1 |
| mini-B | default LOAD=1 | 7.14 (7.10-8.70) | 2.74 (2.73-2.88) | 0.097 (0.096-0.099) | 1.59 (1.58-2.94) | 0.806 (0.785-1.028) | 0.598 (0.537-0.650) | 55b6... in 4 rounds, 38f3... (the host's) in 1 |
| mini-h8192 | ALL=1 (A) | 60.82 (60.81-61.00) | 54.77 (54.74-54.94) | 1.90 (1.89-1.90) | 1.87 (1.86-1.87) | 1.34 (1.33-1.35) | 1.17 (1.17-1.17) | 7a14d27b0c51d9d4 |
| mini-h8192 | ALL=1 (A again) | 60.95 (54.14-61.04) | 54.82 (48.12-54.96) | 1.91 (1.90-1.92) | 1.87 (1.86-1.89) | 1.33 (1.32-1.38) | 1.17 (1.17-1.18) | 7a14d27b0c51d9d4 |
| mini-h8192 | ALL=1 LOAD=1 | 60.87 (60.62-61.09) | 54.77 (54.57-55.01) | 1.90 (1.88-1.93) | 1.87 (1.86-1.90) | 1.36 (1.33-1.37) | 1.17 (1.17-1.17) | 7a14d27b0c51d9d4 |

No row moves outside its control. (The 8.7 s rounds of the two default rows are the router's host-only trial round, with the host's hash. One
control round of mini-h8192 had a 48.1 s weight phase instead of 54.8 s: the program's own torch.randn, not this change.) The hashes are the
same with and without the switch.

## 7. Recommended default

**On by default once folded; off in this branch, as the round's rule asks.** Reasons, all measured above: every Ollama row is 1.4 to 2.2 s
faster (-32% to -38% of the whole run), the mini-Ergo rows do not change (nothing is prepared for a program whose modules are cubins), a first
run and a run with a stale or foreign record are not slower, and the card is given byte-identical text. What it costs: the workers' CPU during
the load (an estimate: about the 1.7 s the launching thread spent before, for granite's 19 modules; wasted in a round the router keeps on the
CPU), the rewritten texts held until they are taken (an estimate: about half of the 62 MB of texts dumped for granite), and the smollm2 load
step above. If main wants every row strictly not slower before it is on, the open item is
that load step.

## 8. Not tested, and limits

- One rig, one card (A10G, sm_86), one driver. No retargeted run on a real card (plain sm_90 PTX on an older card is covered by the unit test
  only); round 27's wider retarget is never prepared ahead (the launching thread does it, as before).
- Only Ollama 0.21.0 with two small models, and mini-Ergo. No program with more PTX modules than cores, no multi-card run, no run with
  `VGPU_HOST_GPU_VERIFY`.
- The cold driver cache is part S's; every number here has it warm.
- The smollm2 load step (1.78 s or 2.04 s) is not explained (section 6 has what the worker count showed).
- A program that unloads a library while its fatbin is being prepared is handled by the drain at `__cudaUnregisterFatBinary`; no test loads
  and unloads a library in a loop.
- A forked copy of the process (the sampled launches) sees "nothing prepared" and makes its own calls; covered by reasoning (a pid check in
  the store), not by a test.
- The stub suite's programs hold one PTX module; two zstd fatbins loaded at once, the case that found the loader race, is covered by the
  Ollama runs and by the public unit test main has, not by a test in this branch.
- The whole-module text work that is left with the switch on (0.5 s of first prefill against 0.2 s for a later one) was not profiled again.
