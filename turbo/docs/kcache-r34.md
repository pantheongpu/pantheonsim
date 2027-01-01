# Round 34 part Q (patch 0137): a persistent cache of compiled kernels, and what is left after CUDA's cache and 0132

Branch `r34-kcache`. It started off origin/r34-pr 2fcfdb39 for the decides measurement and was then rebased onto origin/r34-secondrun2 72eac533
(part K's 0132, as main asked). Rig: g7e.4xlarge eu-west-2 (13.40.116.171), RTX PRO 6000 Blackwell Server Edition (sm_120), 16 vCPU, 124 GiB,
driver 620.70.10, CUDA 13.0 toolkit, torch 2.14.1+cu130, Ollama 0.40.21 (`OLLAMA_VULKAN=0 GGML_VK_VISIBLE_DEVICES=-1`). Simulated card:
`nvidia/rtx-pro-6000-server` on every row.

Builds (scripts/r29-ergo2/build.sh, Release, LTO off):
- `base`: r34-pr 2fcfdb39.
- `k`: r34-secondrun2 72eac533 (0132 with K's card cuBLAS replay).
- `fin`: this branch. The turbo files measured are c3ab3f44's; they were copied into the 1aeaa43c tree and rebuilt in place.

Scripts are in `scripts/r34-kcache/`:
- `setup.sh`, `sync.sh`: rig setup.
- `series.sh`: N runs in a row from an empty history.
- `ab.sh`: the A/B.
- `oll.sh`: Ollama server starts on one history.
- `lnktest.cpp`: the driver's linker on Mercury cubins.
- `table.py`, `proofs.sh`.

Data is in `docs/kcache-r34-data/`.

The branch was then merged with origin/r34-pr 5b82e58a (K folded in). 0137's context was regenerated against that 0132, and the changed lines
are the same. The measurements below are on K's 72eac533 base, before r34-pr made SAFEWARM a default; that combination was not re-measured.

**Answer.**
- **A cache of turbo's own compiled kernels cannot pay, so none was built.** Whatever a later process still compiles, it compiles for the
  first time. Everything compiled before is already a driver-cache hit, and a hit loads as fast as a plain load (section 1).
- **What is left is first-time finalization the driver has never seen.**
  - Part K owns the card cuBLAS's own images (0132).
  - This part takes the modules that a later run's route sends to the card for the first time.
- **`VGPU_HOST_GPU_SECONDRUN_AHEAD=1`** (patch 0137, off by default, needs `VGPU_HOST_GPU_SECONDRUN=1`) does this. At exit, every module the
  run kept in the simulator gets its card image made as `function_for` would load it. The Mercury ones go to 0132's queue, and the helper
  finalizes them before the next run. Numbers: section 3.

## 1. The decides measurement (base build, before any code)

| row | what the later process still pays | a driver-cache hit? | what an own cache could win |
|---|---|---|---|
| qwen3.5:4b, server starts 2 and 3 | 63 PTX JITs, 0.044 s in all (start 1: 7.38 s). 66a wall 0.90 / 0.88 s against 66b's 0.34 | yes (0 new cache files) | <= 0.04 s; the 0.55 s of 66a is not compiling |
| llama3.1:8b, starts 2 and 3 | 36 JITs, 0.031 s (start 1: 6.17 s). 66a 0.60 / 0.58 s against 66b's 0.29 | yes | <= 0.03 s |
| mini-h2048 ALL+BIGCARD, runs 1-4 | 20.4 / 20.6 / 18.5 / 5.6 s; mod_load 10.0 / 11.0 / 12.3 / 1.26 s | runs 2-3: first finalizations held back by the driver's ~112 MiB per-process budget | 0: 0132's helper does it |
| same with 0132 (F's helper) | 20.7 / 12.3 / 5.7 / 5.6 s. Run 2 mod_load 1.25 s (all hits) but 7 new cache files: the card cuBLAS's own kernels | turbo's images yes, cuBLAS's no | about 6.7 s, by noting cuBLAS's loads (part K) |
| mini-h2048, the defaults | 16.8 / 31.6 / 3.8 / 5.0 s (two series, within 0.4 s). Run 2: 25 images loaded for the first time, mod_load 14.7 s, cache 18 -> 35 files | no: never compiled (run 1 sent 1 module to the card; run 2's route sends 25) | none from a cache; about 14 s by finalizing ahead |
| mini-B, the defaults | 20.6 / 6.4 / 12.4 / 6.4 s and 20.9 / 6.5 / 7.2 / 13.9 s. In run 3 or 4 the route sends 7-8 new modules: mod_load 6.0-6.9 s, +6-7 cache files | no: first finalization | the same remedy |

The Ollama rows are 3 server starts on one history, with requests 66a, 66b, 483a, 483b and 32 new tokens
(`docs/kcache-r34-data/d/Q/oll/base/*/series.txt`). The mini rows are 4 runs in a row from an empty history and route directory, two series each,
with the same ids in every run (`docs/kcache-r34-data/d/Q/*/series.txt`).

Probes on the 16 Mercury images 0132 queues on mini-h2048 ALL+BIGCARD (`q/lnk.txt`, `q/ldhit.txt`):
- **The driver's linker refuses them.** `cuLinkCreate` + `cuLinkAddData(CU_JIT_INPUT_CUBIN)` returns 209 (`CUDA_ERROR_NO_BINARY_FOR_GPU`) on
  all 16. So no public call makes a finalized image that could be kept and loaded without finalization.
- **A cache hit already loads at a plain load's rate.** The 16 images (162 MiB) load in 0.855-0.885 s once cached, about 5.3 ms/MiB. Part F
  measured 5-7 ms/MiB for an unfinalized load, so a kept image has no faster form to load.
- **Round 27 had tried and dropped an own PTX cache** (turbo/docs/card-eligible-r27.md section 2): it was no faster warm and 3.7 s slower cold.

The history directory (and with it the driver cache) is one per user, shared by every program (patch 0035), so a cross-program cache has
nothing to add either.

## 2. The change (patch 0137, `VGPU_HOST_GPU_SECONDRUN_AHEAD`, off unless set)

Files:
- `turbo/files/include/vgpu/host_gpu_r34_kahead.hpp`: the switch, the cap, the per-module decision, the stats line.
- `turbo/files/src/runtime/host_gpu_r34_kahead_members.inc`: Impl members.
- `turbo/patches/0137-kahead.patch`: in host_gpu.cpp, the two includes and one call in `try_launch`. It touches none of 0132's hunks.
- Unit test `turbo/files/tests/unit/test_turbo_kahead_r34.cpp`: 6 cases, found by CI by name.

How it works:
- **Remember.** `try_launch` (mu held) remembers each module a launch reaches, once, by its key. It keeps the simulator module's and the card
  source's shared pointers and no bytes. This happens only with 0132 on and turbo's own driver cache (`r34sr_ready`).
- **Exit.** An `atexit` handler is registered at the first such launch, after the summary's handler, so it runs first. 0132's exit step in that
  handler then sees what it adds.
  - For each remembered module the card did not load in the run, it makes the card image with `module_card`, and takes `function_for`'s
    choice of bytes (the simulator's addresses patched in).
  - It skips PTX modules (the driver's JIT cache keeps those), refused images, and images with no Mercury section.
  - Each remaining image whose hash the history does not mark done is added to `Impl::r34sr_noted` (K's list). 0132's exit step writes it to
    `<history>/secondrun/q`, and K's helper finalizes it in a process of its own.
- **Skip on later runs.** Once a module is settled (queued, done, not Mercury, or PTX), the hash of the simulator's own cubin is marked
  `done/A<hash>`. A later exit then skips the module without making its image.
- **Side effects undone.** `module_card` counts in the run's numbers (img_modules and the image read times, printed after the handler) and in
  ImageRent's rate (kept in the history), so the handler saves both and puts them back.
- **Cap.** `VGPU_HOST_GPU_SECONDRUN_AHEAD_MIB` caps what one exit queues (default 1024).
- Line: `host_gpu_kahead: on=1 modules= loaded= marked= no_card= ptx= refused= plain= done= dup= over_cap= queued= queued_mib= s=`.

A first build took the gate lock in the handler and aborted at exit ("The futex facility returned an unexpected error code"). The summary's
handler takes no lock either, so the fixed handler takes none. The statics the handler reads are now made before it is registered.

## 3. Measurement

Rows from `scripts/r34-kcache/ab.sh` (`table.md`): 2 repetitions, each a series of 4 runs in a row from an empty history and route directory
under the defaults, vCPUs 0-15, order rotated. Each next run starts after the 0132 helper has finished (WAITHELPER: a fixed 2 s sleep, so 2.00
means no helper ran). Values are medians [min, max] of the 2 series. "vs" is against `kb`.

Variants:
- `kb`: build k, nothing set.
- `sr`: k with `SECONDRUN=1`, 0132 alone (the "without").
- `ka`: fin with `SECONDRUN=1 SECONDRUN_AHEAD=1` (the "with").
- `off`: fin with nothing set (the A/A against kb).
- `d0`: fin with `VGPU_HOST_GPU_DEFAULTS=0` (the control).

The ids are the same on every run of every variant, except the killed d0 runs, which printed none (hash of the ids list: h2048 520f9001, mini-B 848eca64). These rows checked ids only: no `--dump` and no logit verify.

### mini-h2048 (`$(cfg h2048) --prompt 64 --new 16`), the defaults

| variant | run 1 wall s | run 2 | run 3 | run 4 | runs 1+2 | runs 1-4 |
|---|---|---|---|---|---|---|
| kb | 16.78 [16.74, 16.81] | 31.54 [31.41, 31.67] | 3.79 | 4.98 | 48.31 | 57.08 |
| sr (0132 alone) | 17.15 (+2.2%) | 32.00 (+1.5%) | 3.82 | 5.12 | 49.14 (+1.7%) | 58.08 (+1.8%) |
| **ka (0137)** | **17.92 [17.92, 17.92] (+6.8%)** | **18.34 [18.17, 18.51] (-41.8%)** | 3.85 | 4.91 | **36.26 (-24.9%)** | **45.03 (-21.1%)** |
| off (A/A) | 16.85 (+0.4%) | 31.76 (+0.7%) | 3.82 | 4.99 | 48.61 (+0.6%) | 57.42 (+0.6%) |
| d0 (control) | 16.81 | **>300: both runs killed at 300 s** (TLIM) | 3.88 | 3.82 | - | - |

- Run 2 mod_load: kb 14.71 s with 17 new cache files. ka: 1.17 s and 0 new files, so all 25 images are cache hits.
- What ka's run 2 still spends above the settled run (18.3 against 3.8 s) is not compiling: no file is added and mod_load is 1.17 s. Its
  prefill is 14.8 s against 27.6 s. [not split further: the route's second run; see "not tested"]
- Run 1's exit queued 27 images (233.3 MiB). The kahead handler took 0.50 s (`s=`), and the 0132 helper then ran 33.1 s at idle priority
  (K's cuBLAS shapes included: lib_queued 77).
- Later exits: run 2's handler took 0.002 s (23 modules loaded, 4 marked); runs 3-4 0.04 s (27 marked, nothing made).

### mini-B (mini_ergo.py --hidden 1024 --layers 12 ..., --prompt 128 --new 32), the defaults

| variant | run 1 wall s | run 2 | run 3 | run 4 | runs 1+2 | runs 1-4 |
|---|---|---|---|---|---|---|
| kb | 20.74 [20.64, 20.85] | 6.32 | 6.97 | 13.87 [13.81, 13.93] | 27.07 | 47.90 |
| sr (0132 alone) | 20.72 | 6.43 | 10.32 [7.00, 13.64] | 10.13 [6.39, 13.86] | 27.15 | 47.60 (-0.6%) |
| **ka (0137)** | **21.57 [21.56, 21.59] (+4.0%)** | 6.47 (+2.3%) | 7.01 | **9.51 [9.46, 9.57] (-31.4%)** | 28.04 (+3.6%) | **44.56 (-7.0%)** |
| off (A/A) | 20.74 | 6.38 | 6.99 | 14.22 (+2.5%) | 27.12 | 48.33 (+0.9%) |
| d0 (control) | 21.28 | 69.05 [68.72, 69.37] | 6.44 | 6.44 | 90.32 | 103.20 |

- The route sends 7 new modules to the card in run 3 or 4: kb and off at run 4, sr at run 3 in one series and run 4 in the other. That run's
  mod_load is 6.9-7.6 s with 7 new cache files.
- With ka the same run's mod_load is 1.17 s and no file is added. The 26 images (228.6 MiB) were queued at run 1's exit (0.48 s), and the
  helper ran for 33.1 s.

### Run 1's cost, and the A/A

- **Run 1 is slower: +1.14 s on mini-h2048 (+6.8%) and +0.83 s on mini-B (+4.0%), against kb.**
  - In both rows the ranges are apart from kb's and from sr's (sr's run 1: +0.37 s and -0.02 s).
  - The handler itself took 0.48-0.50 s, and 0132's write of the 228-233 MiB queue 0.07 s. The rest is not split.
  - The helper after run 1 takes 33 s of idle-priority wall (with K's cuBLAS replay; sr's helper alone: 16.3 s on mini-h2048, 2.9 s on mini-B).
- **A/A** (`off` against `kb`, the switch unset): within 1.0% on every run of mini-h2048. On mini-B it is within 0.9% on runs 1-3, +2.5% on
  run 4 (ranges overlap: [13.86, 14.59] against [13.81, 13.93]), and +0.9% over runs 1-4.

### Ollama: the rows that must not change

Rows from `oll.sh`: 3 server starts on one history, 2 repetitions. Variants: k with `SECONDRUN=1` (`sr`) against fin with
`SECONDRUN=1 SECONDRUN_AHEAD=1` (`ka`). Ollama's card code is PTX, which has no simulator cubin, so nothing is remembered:
`host_gpu_kahead: modules=0 queued=0`, s <= 0.0001.

| model | start | 66a wall s sr / ka | 66b | 483a | 483b | text |
|---|---|---|---|---|---|---|
| llama3.1:8b | 1 | 2.959 / 2.936 (-0.8%) | 1.202 / 1.192 | 4.860 / 4.823 | 0.278 / 0.278 | same, all runs |
| | 2 | 0.595 / 0.594 (-0.3%) | 0.292 / 0.290 | 0.484 / 0.482 | 0.274 / 0.272 | same |
| | 3 | 0.581 / 0.572 (-1.5%) | 0.273 / 0.271 | 0.454 / 0.467 (+3.0%) | 0.255 / 0.255 | same |
| qwen3.5:4b | 1 | 4.636 / 4.662 (+0.5%) | 0.331 / 0.337 | 3.854 / 3.846 | 0.392 / 0.399 | same |
| | 2 | 0.894 / 0.885 (-1.0%) | 0.333 / 0.331 | 0.669 / 0.665 | 0.392 / 0.392 | same |
| | 3 | 0.852 / 0.867 (+1.8%) | 0.301 / 0.309 (+2.5%) | 0.628 / 0.640 (+2.0%) | 0.356 / 0.365 (+2.5%) | same |

Only 2 repetitions per cell. qwen's start 3 is 1.8-2.5% slower with ka, with the two runs on each side apart. llama's start 3 has two cells
1.5% the other way. The switch's only work on these rows is one state check and one pointer test per launch, before it returns, so start 3 is
taken as noise between server starts [not proven: 2 repetitions]. It is the same text in every run.

## 4. Proofs

`scripts/r34-kcache/proofs.sh fin k`, on the measured fin tree against k:
- apply.sh: rc 0. check.sh: the layer reproduces public (615 files).
- Unit lists: 135/135 (turbo, test_turbo_kahead_r34's 6 cases included) and 11/11 (host_gpu). Stand-in suites: 16 ok, 0 failed.
- 140-file proof, k against fin, no card seen: files=140 different=0 and rc_nonzero 0 on both sides in all three passes: switches unset,
  `VGPU_HOST_GPU_DEFAULTS=0`, and `SECONDRUN=1 SECONDRUN_AHEAD=1` on both sides (k reads only SECONDRUN).
- After the merge with r34-pr 5b82e58a: apply.sh and check.sh pass (615 files), and `scripts/ci/turbo-lint.sh` is ok (106 patches apply). No
  build or test was run on the merged tree.
- Step 0 on base (r34-pr 2fcfdb39): CHECKS PASS, 135/135 and 11/11, all 10 stand-in suites PASS.

## 5. Recommendation

Keep `VGPU_HOST_GPU_SECONDRUN_AHEAD` **off** by default, like 0132's `VGPU_HOST_GPU_SECONDRUN`, which it needs.

It is a large win where a route change sends new modules to the card. It turns that run's first finalizations into cache hits:
- mini-h2048 run 2: 31.5 -> 18.3 s; runs 1-4: -21.1%.
- mini-B's route-change run: 13.9 -> 9.5 s; runs 1-4: -7.0%.
- The same ids throughout.

It is not a pure win:
- Run 1 is +0.8 to +1.1 s (+4.0% / +6.8%).
- The exit queues 230 MiB of images, and the helper then works for 33 s at idle priority.

Turn it on with `SECONDRUN=1` where the same Blackwell-profile program runs repeatedly from one history (CI runners that keep the history,
benchmark loops). Ollama-style PTX programs are unaffected: nothing is remembered.

Seen in passing (the control, not this part): under `VGPU_HOST_GPU_DEFAULTS=0`, run 2 is pathologic. mini-h2048 ran over 300 s in both
series (killed), and mini-B took 69.1 s against 6.4 s for runs 3-4. In both cases it was the run after the first, with the route directory
run 1 wrote. Not investigated.

## Not tested

- Other cards and drivers. The per-process budget and Mercury are Blackwell-only. On older profiles the images are not Mercury and nothing is
  queued (`plain`).
- Several turbo processes sharing a history at the same exit (the queue and lock are 0132's).
- A card near full memory while the helper runs.
- Programs with many more simulator-only modules than the mini rows. The cap bounds the queue, not the time spent making images at exit.
- What ka's run 2 still spends on mini-h2048 above the settled run (14.5 s, none of it compiling), and how run 1's extra second splits
  between the handler, the queue write and the larger exit.
- Logit verify: these rows compared ids only. The card's bits cannot change (only the driver's cache is filled, keyed by the image's bytes),
  but that was not measured with `--dump`.
- 5 repetitions: the A/B has 2 series per variant (main asked for 2), and the Ollama rows have 2 per cell.
- The ALL+BIGCARD rows. Every module is loaded in run 1 there (img_modules=27 from run 1), so 0137 should find them all `loaded` and add nothing [inferred, not run].
