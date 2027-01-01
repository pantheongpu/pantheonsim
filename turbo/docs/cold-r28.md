# Round 28 part S: the cold start of GPU offload

> **Raw logs removed (2026-12-18, round 34 cleanup).** The `*.log`, `*.out` and `*.err` files this page cites were deleted from the repository; the tables' data (`.tsv`, `.jsonl`, `.csv`, `.json`, `.md`, proof `.diff`/`.counters` files) stays. The logs remain in git history at commit `d4c8350a6` (`git show d4c8350a6:<path>`, or `git checkout d4c8350a6 -- <dir>`).

Patch `turbo/patches/0075-cold.patch`, switch `VGPU_HOST_GPU_COLD=1` (off by default). Branch `r28-cold`, on `r28-base` 5c4ea8bf.

## What was wrong

The first time a program runs on a machine, the card's driver has to compile every PTX module turbo gives it. Turbo already loads a module only when
a launch is first routed to it, but it gives the driver the whole module, and Ollama's modules are large: each holds tens to hundreds of template
kernels of which a model launches one to six.

## What the patch does

With `VGPU_HOST_GPU_COLD=1`:

1. One card module per kernel. When a launch is first routed to the card, the driver is given the module's text with every other `.entry` removed.
   Everything else (declarations, variables, every `.func`) is kept byte for byte, so a kernel still has every function it calls. The text is the
   same on every run, so the driver's own cache hits on later runs.
2. The compile runs on a worker thread. By default the launch waits for its own kernel (0.015 to 0.48 s each, measured). The worker still matters
   for the other two settings below.
3. A module the router keeps on the CPU is never compiled (this was already so; nothing changes).
4. If the driver refuses a one-kernel text, the whole module is compiled instead, as before the patch. If that also fails the kernels stay in the
   simulator and it is said once, as before.

When a module is not cut. Each card module has its own copy of every module-level variable, so two kernels in two card modules must not talk through
one. A module is cut only when its text is the round 17 rewrite (every `.global` an instruction names is read at the simulator's address, through a
table the runtime fills alike in every card module), or declares no `.global` at all. It is never cut when it declares a managed variable, a texture
or a surface. Otherwise it is compiled whole (counted as `whole_for_variables` in the summary line). Module-level `.shared` does not stop the cut:
that is how nvcc declares `__shared__` arrays, and shared memory lives for one block of one launch.

Other switches (all only read when `VGPU_HOST_GPU_COLD=1`):

| switch | default | meaning |
|---|---|---|
| `VGPU_HOST_GPU_COLD_WAIT` | `1` | `1`: a launch waits for its kernel's compile. `0`: it never waits, the simulator runs it. `auto`: it waits when the card holds memory the simulator lacks or the simulator's lower-bound time for the launch is not under the compile time left. |
| `VGPU_HOST_GPU_COLD_SPLIT` | `1` | `0`: the whole module is compiled (on the worker), not one kernel. |
| `VGPU_HOST_GPU_COLD_HOLD` | on only with `WAIT=0` | every card launch stays in the simulator while any compile is pending. |
| `VGPU_HOST_GPU_COLD_THREADS` | `1` | worker threads (1 to 16). More than one gains nothing: see below. |
| `VGPU_HOST_GPU_COLD_LOG` | off | one `host_gpu_cold_live:` line per finished compile (an Ollama runner is killed before any summary is printed). |

Launches that are checked against the simulator (`VGPU_HOST_GPU_VERIFY`, sampled launches) always wait.

Files: `turbo/files/include/vgpu/host_gpu_r28_cold.hpp` (the cut, the worker, the wait rule), `turbo/files/src/runtime/host_gpu_r28_cold_members.inc`
(the runtime's side), `turbo/files/tests/unit/test_turbo_cold_r28.cpp`, and seven short hunks in `host_gpu.cpp` (two includes, five hooks) plus the
stand-in driver and its step 75, all in the patch.

## Setup of every measurement

g6.2xlarge, NVIDIA L4, 8 vCPUs (AMD EPYC 7R13, no AVX-512), driver 620.70.10, CUDA 13.0. Simulated profile `nvidia/a10g` for Ollama, `nvidia/l40s`
for mini-B. Ollama 0.21.0 with `OLLAMA_VULKAN=0 GGML_VK_VISIBLE_DEVICES=-1` (set from the first A/B on; the decides runs were made before that note and without
the two variables, and their server log says Vulkan support is disabled). Every A/B row records the device line
`library=CUDA name=CUDA0 description="NVIDIA A10G"` (the simulated card). vCPUs 0-7. One fresh server per run. Three
requests per run: a streamed 16-token one (time to first token, "first request"), a 263-token prefill and a 16-token decode. "Whole run" is from the
first request sent to the last answer.

Cold = an empty `CUDA_CACHE_PATH` and an empty `VGPU_HOST_GPU_ROUTE_DIR` for that one run. Warm = one cache directory and one route directory per
variant, filled by 3 throwaway runs first (the router's training). base = r28-base 5fe1a74e. fin = this branch. All numbers are medians of 5
alternating rounds with the lowest and highest in brackets, unless a row says otherwise. Scripts: `scripts/r28-cold/`. Data: `docs/cold-r28-data/`.

## Decides (before any code): where the cold time goes

One cold run with logging (`decide/count/COUNT.md`):

| run | card modules loaded | kernels in them | kernels launched on the card | launches on the card | load s, all modules | largest module |
|---|---|---|---|---|---|---|
| granite3.1-moe:1b | 19 | 1,094 | 31 | 3,366 | 43.6 | 10.0 s (64 kernels) |
| smollm2:latest | 15 | 738 | 23 | 2,497 | 46.2 | 11.2 s (25 kernels) |
| mini-B | 0 | 0 | 0 | 0 | 0 | none (6 images read, none loaded) |

Compile time per module, granite (seconds, kernels in the module): 10.02 (64), 8.65 (288), 6.40 (180), 4.63 (25), 3.37 (25), 2.93 (25), 2.22 (58),
1.92 (72), 0.67 (36), 0.56 (30), 0.50 (41), 0.43 (97), 0.29 (18), 0.28 (40), 0.24 (14), 0.20 (7), 0.18 (69), 0.04 (4), 0.03 (1). smollm2:latest:
11.22 (25), 9.97 (64), 9.56 (25), 6.42 (180), 3.91 (23), 1.96 (23), 0.66 (36), 0.54 (79), 0.50 (41), 0.43 (97), 0.29 (18), 0.28 (40), 0.24 (14),
0.19 (69), 0.04 (4).

Timing, 3 rounds (`decide/time/`):

| model | variant | first token s | whole run s |
|---|---|---|---|
| granite3.1-moe:1b | cold | 35.82 (35.69-35.92) | 48.10 (47.85-48.22) |
| granite3.1-moe:1b | cold again (A/A) | 36.04 (35.79-36.15) | 48.37 (48.07-48.49) |
| granite3.1-moe:1b | warm, 2 runs | 3.12, 3.13 | 4.14, 4.14 |
| granite3.1-moe:1b | CPU-only turbo | 16.96 (16.96-17.02) | 48.73 (48.56-48.88) |
| smollm2:latest | cold | 31.27 (30.95-31.72) | 50.41 (49.99-51.25) |
| smollm2:latest | cold again (A/A) | 31.19 (31.05-31.20) | 50.32 (50.18-50.39) |
| smollm2:latest | warm, 2 runs | 2.91, 2.94 | 4.16, 4.19 |
| smollm2:latest | CPU-only turbo | 13.84 (13.79-13.84) | 82.69 (82.64-83.13) |
| mini-B (wall s) | cold / cold again / warm / CPU-only | 5.75 / 5.74 / 5.68 / 5.50 | |

(The third warm run of each model was the router's CPU training run and is left out; the runner now does 3 training runs first.)

So 32.7 s of granite's 44.0 s cold cost falls before the first token (74%), and 28.3 s of smollm2's 46.2 s (61%). mini-B has no cold cost: the
default rules send it nothing, and PyTorch's modules are cubins, which need no compile.

The driver alone, outside the simulator (`scripts/r28-cold/jit_time.c` on granite's dumped card PTX, the driver's cache off, 3 repeats, `decide/jit/`):

| what is compiled | time |
|---|---|
| the 19 whole modules, one after another | 43.8 s |
| the 33 launched kernels, each as its own module, one after another | 2.86, 2.87, 2.88 s (largest 0.48 s, smallest 0.015 s) |
| the same 33, on 33 threads at once | 3.14 s wall |
| the 19 whole modules, on 19 threads at once | 43.5 s wall |
| a launch of an already loaded kernel while the 19 whole modules compile on another thread | worst 43.1 s (it waits for all of them) |
| the same while the 33 one-kernel modules compile | worst 1.66 s |

Three things follow. The cost is the unused kernels, not the used ones. The driver compiles one module at a time, so more worker threads gain
nothing. And the driver does not launch anything while it compiles, so a background compile cannot be hidden behind card work; only CPU work can run
beside it. CPU-only turbo is 5 times slower than the card to the first token on granite (17.0 s against 3.1 s warm), so "keep the first launches on
the CPU" only pays if the compile is long, and after the cut it is not.

## Result: cold

First A/B (`ab1/`, 5 rounds, all seven variants alternating; this build still had the `auto` wait rule as its default):

| model | variant | first token s | whole run s | kernels compiled | compile s | text as base |
|---|---|---|---|---|---|---|
| granite3.1-moe:1b | base | 35.78 (35.73-35.79) | 47.95 (47.84-47.98) | | | yes |
| granite3.1-moe:1b | base again (A/A) | 35.80 (35.74-35.86) | 48.01 (47.83-48.15) | | | yes |
| granite3.1-moe:1b | fin, switch off | 35.75 (35.70-35.85) | 48.01 (47.82-48.15) | | | yes |
| granite3.1-moe:1b | fin, COLD=1 WAIT=auto | 5.36 (5.35-5.38) | 8.20 (8.19-8.22) | 31 | 2.96 | yes |
| granite3.1-moe:1b | fin, COLD=1 WAIT=1 | 5.32 (5.30-5.32) | 8.15 (8.13-8.18) | 31 | 2.90 | yes |
| granite3.1-moe:1b | fin, COLD=1 WAIT=0 | 5.11 (5.10-5.12) | 8.05 (8.02-8.07) | 31 | 2.98 | NO |
| granite3.1-moe:1b | fin, COLD=1 SPLIT=0 WAIT=auto | 35.92 (35.88-35.98) | 48.10 (48.05-48.20) | 19 modules | 43.25 | yes |
| smollm2:latest | base | 31.10 (31.06-31.21) | 50.22 (50.06-50.31) | | | yes |
| smollm2:latest | base again (A/A) | 31.03 (31.02-31.21) | 50.13 (49.97-50.22) | | | yes |
| smollm2:latest | fin, switch off | 31.02 (31.00-31.19) | 50.17 (50.13-50.45) | | | yes |
| smollm2:latest | fin, COLD=1 WAIT=auto | 5.19 (5.18-5.21) | 7.99 (7.97-8.01) | 23 | 3.05 | yes |
| smollm2:latest | fin, COLD=1 WAIT=1 | 5.19 (5.18-5.20) | 7.98 (7.93-7.99) | 23 | 3.01 | yes |
| smollm2:latest | fin, COLD=1 WAIT=0 | 5.14 (5.11-5.14) | 8.16 (8.12-8.17) | 23 | 3.09 | NO |
| smollm2:latest | fin, COLD=1 SPLIT=0 WAIT=auto | 16.07 (16.05-16.12) | 54.37 (54.26-54.55) | 15 modules | 50.53 | yes |

Second A/B on the final build, where waiting is the default (`ab2/`, 5 rounds):

| model | variant | first token s | whole run s | kernels compiled | compile s | text as base |
|---|---|---|---|---|---|---|
| granite3.1-moe:1b | fin, COLD=1 | 5.17 (5.15-5.18) | 7.92 (7.89-7.94) | 31 | 2.85 | yes |
| granite3.1-moe:1b | fin, COLD=1 again (A/A) | 5.19 (5.15-5.20) | 7.96 (7.92-7.98) | 31 | 2.91 | yes |
| granite3.1-moe:1b | fin, COLD=1 SPLIT=0 | 35.76 (35.61-35.88) | 47.95 (47.78-48.11) | 19 modules | 42.91 | yes |
| smollm2:latest | fin, COLD=1 | 5.07 (5.07-5.07) | 7.79 (7.78-7.83) | 23 | 3.02 | yes |
| smollm2:latest | fin, COLD=1 again (A/A) | 5.07 (5.05-5.07) | 7.79 (7.77-7.81) | 23 | 3.01 | yes |
| smollm2:latest | fin, COLD=1 SPLIT=0 | 31.01 (30.93-31.12) | 50.13 (49.93-50.29) | 15 modules | 45.38 | yes |

Read with the base rows of the first A/B (same rig, same day, not the same alternation): cold granite first token 35.78 s to 5.17 s, whole run
47.95 s to 7.92 s; cold smollm2:latest first token 31.10 s to 5.07 s, whole run 50.22 s to 7.79 s. A cold run is now about 2 s behind a warm
one to the first token, which is the compile of the kernels the model does launch.

What the other settings showed:

- The gain is the cut. With `SPLIT=0` (whole modules on the worker) the cold time is the base's.
- `WAIT=0` (the brief's "first launches stay on the CPU") is 0.06 to 0.25 s quicker to the first token on these two models, 0.15 s quicker over the
  whole granite run and 0.18 s slower over the whole smollm2 run. Its answers are partly the simulator's and partly the card's, so the text differs
  from the base's and would differ between a cold and a warm run of the same prompt. Not the default for that reason.
- `WAIT=auto` equals `WAIT=1` with the cut, and loses badly without it on smollm2 (whole run 54.4 s against 50.1 s: the launches it keeps in the
  simulator are slow and the router then prefers the CPU). Not the default.
- In a cold run the warm-prefill request is slower than the base's (granite 257 against 659 tok/s, smollm2 290 against 1,291 tok/s): the kernels
  that first appear in the second request are compiled then, where the base had already compiled their whole module during the first request.
  The whole-run time includes this.

## Result: warm (the driver's cache and the route table filled)

Final build (`ab3/warm.jsonl`, 5 rounds, the four variants alternating):

| model | variant | first token s | whole run s | warm prefill tok/s | warm decode tok/s |
|---|---|---|---|---|---|
| granite3.1-moe:1b | base | 3.12 (3.10-3.13) | 4.16 (4.13-4.17) | 1554 (1475-1611) | 236 (234-237) |
| granite3.1-moe:1b | base again (A/A) | 3.13 (3.12-3.13) | 4.15 (4.13-4.16) | 1465 (1449-1655) | 234 (230-243) |
| granite3.1-moe:1b | fin, switch off | 3.13 (3.11-3.13) | 4.15 (4.14-4.16) | 1473 (1468-1650) | 237 (233-239) |
| granite3.1-moe:1b | fin, COLD=1 | 3.06 (3.05-3.07) | 4.08 (4.07-4.09) | 1441 (1432-1551) | 235 (234-238) |
| smollm2:latest | base | 2.94 (2.93-2.94) | 4.19 (4.18-4.21) | 1301 (1288-1371) | 119 (118-119) |
| smollm2:latest | base again (A/A) | 2.94 (2.93-2.94) | 4.19 (4.15-4.21) | 1328 (1301-1446) | 118 (118-119) |
| smollm2:latest | fin, switch off | 2.94 (2.94-2.95) | 4.20 (4.19-4.20) | 1292 (1287-1382) | 118 (118-119) |
| smollm2:latest | fin, COLD=1 | 2.88 (2.87-2.89) | 4.12 (4.09-4.13) | 1267 (1255-1361) | 119 (118-119) |

With the switch on the driver's cache hits every one-kernel module: 31 loads in 0.033 s on granite, 23 in 0.026 s on smollm2. Warm with the
switch on is 0.06 to 0.07 s quicker to the first token than the base on both models (outside the A/A range) and the same amount quicker over the
whole run. With the switch off the build equals the base. The same with the router's table off (`post/WARM-NOROUTE.md`): granite first token base
3.80 (3.79-3.80), again 3.80 (3.79-3.83), switch off 3.82 (3.80-3.83), COLD=1 3.75 (3.73-3.76); smollm2 3.53, 3.53, 3.53, 3.48.

Warm prefill tok/s is noisy in every variant (the base's own two rows differ by 6% on granite); the medians with the switch on are the lowest
on granite but inside the base's ranges. Judge by the whole run.

Two things were slower in earlier builds of this branch and are fixed in the table above:

- A second pass over each module's text for the variable check, with a search that ran to the end of the module for every variable. Part R
  measured it at 5.5% of a warm first forward on an A10G; here warm granite first token was 3.28 s against 3.13 s (`ab1/warm.jsonl`). The check
  is now part of the one pass and the search stays inside its line.
- With the switch OFF the build was 0.05 to 0.06 s slower than the base to the first warm token on both models (`ab2/warm.jsonl`: granite 3.19
  against 3.13 s, smollm2 2.99 against 2.94 s), though no statement of the patch runs on that path. A profile (`perf/`, one run each, so only a
  hint) showed `ptxcard::parse`, which every module load runs, at 2.55% of the samples against 1.98%. The new header called ptxcard's small line
  helpers from a second place. It now has its own copies of them, and the difference is gone (the table above). This is a guess confirmed by the
  timing only: the cause inside the compiler was not looked at.

## A third model, measured by part N on another card

Not measured on this rig. Part N ran this branch at 25159163 (the build whose default wait rule was still `auto`) on top of its patch 0070
(branch r28-models): qwen3.5:4b, Ollama 0.40.21, RTX PRO 6000, sm_120 profile, an empty driver cache and an empty route directory for every run,
3 alternating rounds, 32 new tokens. N keeps the data in `docs/models-r28-data/cold` on r28-models.

| variant | load s | first token after load s | whole run s | decode tok/s |
|---|---|---|---|---|
| COLD off | 45.70 | 68.45 | 117.4 | 14.9 |
| COLD off again (A/A) | 45.96 | 69.30 | 118.4 | 14.9 |
| COLD=1 | 5.85 | 7.79 | 15.5 | 37.8 |

The same text in all 9 runs, equal to CPU-only and to native. With COLD=1: 22 modules, all cut, 53 kernels compiled in 4.77 s, none failed,
50 launches waited 4.08 s in all, 3 ran in the simulator meanwhile, the last compile ended 10.84 s into the run. Off: 22 whole modules compiled
in 106.9 s.

## mini-B

Three cold runs each way, alternating, final build, l40s profile, router's table off (`post/MINI-B.txt`). Wall seconds: switch off 6.45, 5.74,
5.75 (the first run of the set read the files from disk); switch on 5.77, 5.75, 5.75. Prefill 74.2 against 74.1 tok/s, decode 9.5 against 9.5 tok/s
(medians). With the switch on the summary says `modules=0 compiles=0`: nothing is routed to the card, so there is nothing to compile, as in the
decides run. The 8 token ids are the same in every run. The hash of the logits differs from run to run with the switch off as well (3 different
hashes in the 4 base runs of the decides stage), so it says nothing about this patch.

## The card's error against the simulator

`scripts/r28-cold/verify.sh`: a cold run with `VGPU_HOST_GPU_VERIFY=1`, where every launch on the card is also run by the simulator and compared.

Final build, `VGPU_HOST_GPU_COLD=1`, an empty driver cache and route directory (`post/verify-on/`). The requests are those of
`scripts/r26/verify_oll.sh`, so the rows can be read beside round 26's (`turbo/docs/card-home-r26.md` 3.3, patch 0064, another rig).

| workload | card launches | words compared | words different | outside tolerance | max_abs | max_rel | where max_rel is | text |
|---|---:|---:|---:|---:|---:|---:|---|---|
| granite3.1-moe:1b, COLD=1 | 10,767 | 4.45e12 | 11,600 | 3,069 | 0.348 | 2.34 | `topk_moe_cuda` (router weights) | "Once upon a time, in the vast" / " began to read. He was ama" |
| smollm2:latest, COLD=1 | 7,435 | 4.42e12 | 0 | 0 | 0 | 0 | - | "Chapter One: Once Upon a Time" / " began to read. \"Ah, a" |
| round 26, granite, for comparison | 10,767 | 4.45e12 | 15,626 | 5,399 | 0.324 | 2.51 | `topk_moe_cuda` | |
| round 26, smollm2:latest, for comparison | 7,435 | 4.42e12 | 0 | 0 | 0 | 0 | - | |

The same number of card launches and of words as in round 26, so every kernel that went to the card as part of a whole module goes there as its own
module. smollm2:latest: no word differs. granite: the differing words are of the same kind and size as before this patch and the worst is the same
kernel, `topk_moe_cuda`, whose result depends on the order of its threads (`turbo/docs/simple-thread-determinism.md`); the count varies from run to run.
The switch-off error was not measured again on this rig (a verify run takes 50 minutes a model here); the comparison is with round 26's table.
mini-B sends nothing to the card, so there is nothing to compare.

## Proofs

All on the rig, on the final build (db3a9350's tree), `post/`:

- Simple mode and turbo without a card keep their bits: `scripts/r27/prove65.sh`, base against fin, `files=140 different=0`, no empty hash file, no
  failed run (`post/prove.out`).
- Unit tests (the "CPU turbo tests" list of `.github/workflows/turbo.yml`, to which `test_turbo_cold_r28` is added): 81 of 81 pass, the new test
  12 of 12 (`post/UNIT.txt`). `test_turbo_fp4_gemm` passes on this AVX2-only CPU after r28-base 5c4ea8bf, printing `[ SKIP ] expand_x: this CPU
  cannot run it`.
- Stand-in driver: `run_host_gpu_stub.sh` passes with the new step 75, `run_host_gpu_multi_stub.sh` passes (`post/STUBS.txt`). Step 75 covers:
  the switch off (whole module, no cold line); never wait (3 launches simulated, none reaches the card early, the process ends only after the
  compile); always wait (two kernels compiled one at a time, 4 launches reach the card); the cut off; a refused one-kernel text followed by the
  whole module; a card that loads nothing (output equal to the mode-off output, two refusals said once each); `auto`; and the default.
- `turbo/tools/check.sh`: `turbo layer reproduces public resolved (615 files checked)`.

## A bug found on the card

The first build ran the cold hook before the launch made the card's context current. The write map's allocation then failed on a thread that had
not used the card yet, launches were not recorded, and the run fell back to CPU speeds (first token 18 s). Fixed by making the context current in
the hook. The stand-in driver has no `cuMemAlloc`, so its step 75 does not cover this; the A/B on the card does (a run that hit it is 3 times slower).

## Recommended default

`VGPU_HOST_GPU_COLD=1` (with its own defaults: cut on, launches wait, one worker). It is faster on both Ollama rows cold (6.9 and 6.1 times to the
first token, 6.1 and 6.4 times over the whole run), 0.06 to 0.07 s faster warm, changes nothing on mini-B, and gives the same text as the base. It is left OFF in the patch; main decides.

## Not tested

- Ollama 0.40 and the sm_120 profile on this rig (Ollama 0.21.0 here, and no patch 0070): part N's row above is the only measurement, of an earlier
  build of this branch, and it has no warm rows.
- Any card other than the L4, and any profile other than a10g and l40s.
- A module that must be compiled whole for its variables (a managed variable or a texture, or a `.global` in a text that is not the rewrite) on a
  real card: none of the three workloads has one (`whole_for_variables=0`). The rule is unit-tested and the whole-module path is the stub suite's.
- A one-kernel text the real driver refuses: it did not happen (31 and 23 kernels here, 53 in part N's run, none failed). The fallback is tested on
  the stand-in driver only.
- More than one simulated card, and programs that load cubins (nothing changes for them: only PTX modules are handled).
- smollm2:135m, and any workload other than the three named in the brief.
- The interplay with part R's patch 0074 (main folds a one-line change in `r28cold_module` at fold time).
