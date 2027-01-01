# The five Ergo turbo branches folded, and one combined measurement (round 14)

Rounds 10 to 13 made five turbo changes for an Ergo-shaped decode, each on its own branch and each measured against a tree without the others. This round
merges them into one tree (branch `r14-ergo-fold`) and measures every proxy and component program once more, on one rig, on two builds: `origin/main`
(`2a3f1617`, patches 0001 to 0018) and the folded tree (patches 0001 to 0023). **The proxies are not Ergo** (`turbo/docs/ergo-proxy.md`); nothing here is a
measurement of the real model. Raw data: `docs/ergo-combined-data/`. Scripts: `scripts/r14/`.

| Patch | Branch | What | Its own page |
| --- | --- | --- | --- |
| `0019-tier-uniform-loads` | `r10-moe-profile` | both modes: `LDCU`, `IADD.64` and four more forms run in the SASS tier (sm_100 and later code) | `turbo/docs/ergo-proxy.md`, section 5 |
| `0020-offload-policy` | `r12-offload-policy` | turbo with a card: small launches stay in the simulator | `turbo/docs/ergo-proxy-offload.md` |
| `0021-cublas-gemv` | `r13-moe` | turbo: half/bfloat16 `cublasGemmEx` with n = 1 as a streamed matrix-vector product | `turbo/docs/ergo-moe.md` |
| `0022-sdpa-window` | `r13-swa` | turbo: cuDNN attention with a band mask computes only the kept keys | `turbo/docs/ergo-swa.md` |
| `0023-fp4-unpack` | `r13-fp4` | turbo: the MXFP4 unpack as a 256-entry table | `turbo/docs/ergo-fp4.md` |

`r11-l40s` (documents and data only) and, through the branches above, `r9-ergo-proxy` and `r11-a10g` are in the fold too.

## Result in short

* The five patches live together: they apply in order on one tree, the tree builds, their tests pass, and every gain the branches reported is there again
  on the folded build, at about the size each branch reported.
* **The gains are per component. There is no combined "Ergo-shaped decode token" number**, because no single program here runs all five paths
  (see "One program?" below). The components that got faster in turbo, folded build against main: the cuBLAS expert products 10.8x, the three
  sliding-window attention layers 13.6x at a context of 4,096 and 132x at 32,768 (3.3x and 3.9x for the group of four with its global layer), the MXFP4
  decode product 2.9x and the MXFP4 prefill product 1.6x.
* mini-Ergo decode: with the card present the folded turbo is no longer slower than simple (1.07x, 1.06x, 1.01x of simple, where main's turbo was 0.18x,
  0.26x, 0.33x). On the sm_120 profile the folded build decodes about 1.24x (A), 1.2x (B) and 1.07x (larger) faster than main, **the same in both modes** (patch 0019 is not turbo).
  Turbo against simple on the same build is still 1.0x for mini-Ergo decode: nothing in the fold makes a PyTorch decode step faster in turbo than in simple.
* Ollama (granite3.1-moe:1b, smollm2:135m): unchanged by the fold, in both modes, within the spread.
* The granite text change is **not the offload policy; it is host-thread variation**: main's turbo, which has no policy, shows it too, and with one
  simulator thread 28 of 28 runs give one text in every variant. A side finding to follow up: in simple mode the text at one thread differs from the
  text at 16 threads ("The granite text").

## Setup

| | |
| --- | --- |
| Rig | AWS g5.4xlarge `i-0xxxxxxxxxxxxxxxx` (us-west-2): AMD EPYC 7R32, 16 vCPU = 8 cores x 2 threads, AVX2 + FMA + F16C (**no AVX-512**), 62 GB, one NVIDIA A10G (23028 MiB), driver 620.70.06, Ubuntu 24.04.5, kernel 7.0.0-1018-aws |
| Builds | `base` = `origin/main` `2a3f1617`; `fold` = `r14-ergo-fold` (merge commits `7ee6bf5a` to `2266c0a3`, then `a1144b51`). Both built natively on the rig the same way (`turbo/docs/ergo-proxy-a10g.md`): nvcc 13.2, g++ 13.3, `cmake -B build -DVGPU_LTO=OFF`, Release, `vgpu-enterprise` and the shims. Two shim targets were left out of both builds: `vgpucupti` (as in round 11) and `vgpunccl` (it does not compile against this machine image's NCCL header; not needed here) |
| License | test key, `--machines any`, expires 2026-12-30 |
| Programs | mini-Ergo: `scripts/ergo-proxy/mini_ergo.py`, torch 2.14.1+cu130. Ollama v0.21.0. `moe_ergo` and `swa_decode` built `nvcc -O2 -arch=sm_90`, `bench_fp4` `-arch=sm_120a` (commands in `scripts/r14/pinned.sh`) |
| Method | 5 rounds; every round runs each (build, mode) once, in an order that rotates from round to round; the cell is the median, the range in brackets |
| mini-Ergo, Ollama | through the wrapper (`vgpu-enterprise --mode simple|turbo run --gpu ...`) as a user runs it, host threads at the default, one process at a time, nothing else on the machine. Drivers `scripts/ergo-proxy/r12_mini.py`, `r12_ollama.py` |
| Component programs | as their own rounds ran them: `VGPU_THREADS=1`, one pinned vCPU (2, 4, 6; the three programs ran side by side on separate cores, siblings idle), `VGPU_ENTERPRISE_MODE` set directly, so no card in the loop. Drivers `scripts/r13/moe_ab.py`, `scripts/ergo-swa/sweep.py`, `turbo/tools/ab-builds.py` |
| "With the card" | the wrapper finds the A10G and sets `VGPU_HOST_GPU=turbo` (and, on the folded build, the policy defaults). Simulated GPU `nvidia/a10g`, the card's own architecture, as in rounds 11 and 12 |
| "No card" | the same command with `VGPU_ENTERPRISE_NVIDIA_DEV=/nonexistent`: the wrapper then sees what it sees on a host without a card (no `VGPU_HOST_GPU`, result cache on). Run on `nvidia/a10g` and on `nvidia/rtx5090` (sm_120 code, where patch 0019's forms are; rounds 9 and 10 used that profile). Simple mode never uses the card, so the simple cells of a profile are one set of runs |
| Result cache | each variant has its own cache directory, emptied before round 1, so a build never reads another's stored results. A variant's later rounds do read what its earlier rounds stored: see the note under the table |

## The folded tree

* Six merges with merge commits, history kept. Conflicts were in `turbo/README.md`, `turbo/docs/upstream-sync.md` and `turbo/docs/turbo-cpu-results.md` only (each branch
  added a row at the same place); both sides kept everywhere. No file of `engine/` is touched.
* Patches 0001 to 0023 apply in order with no change to any patch. 0019 and 0023 both edit `src/sass/tier.cpp` and `src/sass/exec.cpp`; 0023 applies after
  0019 with a line offset. None had to be regenerated.
* `turbo/manifest.sha256` is unchanged: no branch changed `engine/`, `turbo/BASE`, patch 0001 or a file the manifest lists.
* On the rig: `turbo/tools/check.sh` passes on both trees (615 files), `turbo/tools/apply.sh` stage 2 passes, both trees build.
* Tests on the folded build (`docs/ergo-combined-data/unit-tests.txt`, `swa-and-wrapper-tests.txt`):

| Patch | Test | Result |
| --- | --- | --- |
| 0019 | `test_tier` (the form list), `test_jit_resid` | pass |
| 0020 | `test_turbo_offload_policy` | 6 of 6 |
| 0020 | `test_host_gpu_logic`; wrapper tests `tests/run_tests.sh` | 149 of 149; 32 of 32 |
| 0021 | `test_turbo_gemv` | 3 of 3 (the avx512 and bf16 targets are reported as skipped on this CPU: only avx2 ran) |
| 0022 | `scripts/ergo-swa/same_bits.sh` | pass, 11 cases |
| 0023 | `test_turbo_fp4` | 3 of 3 |
| older | `test_turbo_core` (3 settings), `test_turbo_tensor`, `test_turbo_half`, `test_turbo_sfu`, `test_turbo_amd` (3 settings), `test_turbo_block_order`, `turbo_error` and its self-test, `test_warp_stride_load`, `test_sass_mem_rows` | pass |

  `test_turbo_bf16` was not built (this CPU has no AVX512-BF16). The engine's full unit and e2e suites were not run.
* `.github/workflows/turbo.yml` now names `test_turbo_gemv` and `test_turbo_offload_policy` beside `test_turbo_fp4`; both exist as build targets and as
  ctest names on this build. The workflow itself has not run (it runs on pull requests, and there is none).

## The combined table

Ratios are written as speed-ups: above 1 is faster. "Main" is `origin/main`, "folded" is `r14-ergo-fold`. Seconds: lower is better; tokens/s: higher is better.

| Measurement | unit | main simple | main turbo | folded simple | folded turbo | turbo / simple, main | turbo / simple, folded | folded turbo / main turbo | folded simple / main simple |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| mini-Ergo A prefill, with the card, nvidia/a10g [1] | tokens/s | 30.05 (24.45 to 30.18) | 20.50 (20.42 to 20.55) | 30.36 (24.90 to 30.46) | 25.28 (25.26 to 25.38) | 0.68x | 0.83x | 1.23x | 1.01x |
| mini-Ergo A decode, with the card, nvidia/a10g [2] | tokens/s | 8.432 (8.196 to 8.470) | 1.508 (1.469 to 1.509) | 8.407 (7.893 to 8.487) | 9.015 (7.709 to 9.067) | 0.18x | 1.07x | 5.98x | 1.00x |
| mini-Ergo A prefill, no card, nvidia/a10g | tokens/s | 30.05 (24.45 to 30.18) | 68.15 (45.26 to 68.51) | 30.36 (24.90 to 30.46) | 68.31 (45.62 to 68.58) | 2.27x | 2.25x | 1.00x | 1.01x |
| mini-Ergo A decode, no card, nvidia/a10g | tokens/s | 8.432 (8.196 to 8.470) | 8.520 (7.678 to 8.653) | 8.407 (7.893 to 8.487) | 8.613 (7.703 to 8.682) | 1.01x | 1.02x | 1.01x | 1.00x |
| mini-Ergo A prefill, no card, nvidia/rtx5090 | tokens/s | 56.48 (38.91 to 56.97) | 57.19 (39.22 to 57.40) | 59.98 (40.69 to 60.28) | 60.50 (40.97 to 60.82) | 1.01x | 1.01x | 1.06x | 1.06x |
| mini-Ergo A decode, no card, nvidia/rtx5090 | tokens/s | 6.519 (6.022 to 6.581) | 6.767 (6.131 to 6.827) | 8.156 (7.352 to 8.212) | 8.376 (7.504 to 8.455) | 1.04x | 1.03x | 1.24x | 1.25x |
| mini-Ergo B prefill, with the card, nvidia/a10g [3] | tokens/s | 16.75 (15.58 to 16.76) | 26.13 (26.10 to 26.28) | 16.88 (15.77 to 16.94) | 29.12 (28.17 to 29.21) | 1.56x | 1.73x | 1.11x | 1.01x |
| mini-Ergo B decode, with the card, nvidia/a10g [4] | tokens/s | 2.729 (2.710 to 2.754) | 0.720 (0.710 to 0.729) | 2.757 (2.716 to 2.784) | 2.921 (2.912 to 2.943) | 0.26x | 1.06x | 4.06x | 1.01x |
| mini-Ergo B prefill, no card, nvidia/a10g | tokens/s | 16.75 (15.58 to 16.76) | 47.65 (39.61 to 47.99) | 16.88 (15.77 to 16.94) | 48.03 (39.86 to 48.16) | 2.84x | 2.85x | 1.01x | 1.01x |
| mini-Ergo B decode, no card, nvidia/a10g | tokens/s | 2.729 (2.710 to 2.754) | 2.779 (2.743 to 2.800) | 2.757 (2.716 to 2.784) | 2.804 (2.769 to 2.848) | 1.02x | 1.02x | 1.01x | 1.01x |
| mini-Ergo B prefill, no card, nvidia/rtx5090 | tokens/s | 45.02 (37.38 to 45.14) | 46.11 (37.96 to 46.21) | 49.87 (40.37 to 50.03) | 51.11 (41.34 to 51.22) | 1.02x | 1.02x | 1.11x | 1.11x |
| mini-Ergo B decode, no card, nvidia/rtx5090 | tokens/s | 2.273 (2.250 to 2.280) | 2.322 (2.303 to 2.338) | 2.670 (2.615 to 2.703) | 2.792 (2.774 to 2.822) | 1.02x | 1.05x | 1.20x | 1.17x |
| mini-Ergo larger prefill, with the card, nvidia/a10g [5] | tokens/s | 1.780 (1.750 to 2.060) | 6.280 (6.270 to 6.350) | 1.780 (1.700 to 2.200) | 9.280 (8.750 to 9.340) | 3.53x | 5.21x | 1.48x | 1.00x |
| mini-Ergo larger decode, with the card, nvidia/a10g [6] | tokens/s | 1.873 (1.851 to 1.899) | 0.620 (0.606 to 0.624) | 1.870 (1.840 to 1.883) | 1.887 (1.870 to 1.890) | 0.33x | 1.01x | 3.04x | 1.00x |
| mini-Ergo larger prefill, no card, nvidia/a10g | tokens/s | 1.780 (1.750 to 2.060) | 16.11 (12.48 to 16.19) | 1.780 (1.700 to 2.200) | 16.07 (12.55 to 16.18) | 9.05x | 9.03x | 1.00x | 1.00x |
| mini-Ergo larger decode, no card, nvidia/a10g | tokens/s | 1.873 (1.851 to 1.899) | 1.853 (1.821 to 1.860) | 1.870 (1.840 to 1.883) | 1.854 (1.817 to 1.859) | 0.99x | 0.99x | 1.00x | 1.00x |
| mini-Ergo larger prefill, no card, nvidia/rtx5090 | tokens/s | 14.75 (11.80 to 14.79) | 14.67 (11.84 to 14.73) | 15.47 (12.03 to 15.64) | 15.48 (11.91 to 15.53) | 0.99x | 1.00x | 1.06x | 1.05x |
| mini-Ergo larger decode, no card, nvidia/rtx5090 | tokens/s | 1.758 (1.681 to 1.770) | 1.713 (1.635 to 1.719) | 1.872 (1.850 to 1.882) | 1.854 (1.839 to 1.857) | 0.97x | 0.99x | 1.08x | 1.06x |
| moe_ergo cuBLAS per-expert, hidden 4096, 1 layer (layer loop) | s | 0.8903 (0.8842 to 0.9049) | 0.8758 (0.8715 to 0.9013) | 0.8843 (0.8807 to 0.8856) | 0.0810 (0.0802 to 0.0819) | 1.02x | 10.92x | 10.81x | 1.01x |
| moe_ergo cuBLAS per-expert, hidden 8192, 1 layer (layer loop) | s | 1.756 (1.754 to 1.780) | 1.755 (1.744 to 1.760) | 1.754 (1.752 to 1.786) | 0.1629 (0.1607 to 0.1633) | 1.00x | 10.77x | 10.77x | 1.00x |
| swa_decode cuDNN, context 4096, three local layers | s | 0.5548 (0.5502 to 0.5608) | 0.5594 (0.5526 to 0.5642) | 0.5586 (0.5472 to 0.5608) | 0.0412 (0.0409 to 0.0422) | 0.99x | 13.56x | 13.58x | 0.99x |
| swa_decode cuDNN, context 4096, four layers | s | 0.7396 (0.7308 to 0.7487) | 0.7433 (0.7359 to 0.7484) | 0.7410 (0.7281 to 0.7433) | 0.2253 (0.2218 to 0.2299) | 1.00x | 3.29x | 3.30x | 1.00x |
| swa_decode cuDNN, context 32768, three local layers | s | 5.354 (5.282 to 5.406) | 5.317 (5.304 to 5.403) | 5.392 (5.317 to 5.407) | 0.0403 (0.0399 to 0.0404) | 1.01x | 133.79x | 131.94x | 0.99x |
| swa_decode cuDNN, context 32768, four layers | s | 7.147 (7.026 to 7.195) | 7.084 (7.055 to 7.176) | 7.155 (7.075 to 7.168) | 1.826 (1.796 to 1.838) | 1.01x | 3.92x | 3.88x | 1.00x |
| bench_fp4 decode GEMV, sm_120a (kernel loop) | s | 2.921 (2.919 to 2.928) | 2.920 (2.916 to 2.925) | 2.746 (2.735 to 2.756) | 0.9980 (0.9960 to 1.0010) | 1.00x | 2.75x | 2.93x | 1.06x |
| bench_fp4 prefill GEMM, sm_120a (kernel loop) | s | 4.265 (4.258 to 4.273) | 0.6130 (0.6120 to 0.6160) | 4.246 (4.240 to 4.251) | 0.3870 (0.3770 to 0.3880) | 6.96x | 10.97x | 1.58x | 1.00x |
| Ollama granite3.1-moe:1b prefill (244 tokens) | tokens/s | 6.689 (6.502 to 6.763) | 6.648 (6.548 to 6.847) | 6.580 (6.518 to 6.725) | 6.564 (6.273 to 6.895) | 0.99x | 1.00x | 0.99x | 0.98x |
| Ollama granite3.1-moe:1b decode (16 tokens) | tokens/s | 0.286 (0.281 to 0.291) | 0.276 (0.270 to 0.282) | 0.280 (0.277 to 0.288) | 0.270 (0.254 to 0.288) | 0.97x | 0.97x | 0.98x | 0.98x |
| Ollama smollm2:135m prefill (181 tokens) | tokens/s | 25.39 (24.87 to 25.65) | 38.43 (37.71 to 39.31) | 25.30 (25.20 to 25.39) | 38.77 (38.15 to 39.28) | 1.51x | 1.53x | 1.01x | 1.00x |
| Ollama smollm2:135m decode (2 tokens) | tokens/s | 1.153 (1.127 to 1.177) | 1.156 (1.146 to 1.169) | 1.151 (1.138 to 1.188) | 1.157 (1.153 to 1.195) | 1.00x | 1.01x | 1.00x | 1.00x |

* [1] launches card / simulator: main 2792 / 8457; folded 0 / 11249
* [2] launches card / simulator: main 2792 / 8457; folded 0 / 11249
* [3] launches card / simulator: main 8076 / 9362; folded 0 / 17438
* [4] launches card / simulator: main 8076 / 9362; folded 0 / 17438
* [5] launches card / simulator: main 2003 / 4471; folded 0 / 6474
* [6] launches card / simulator: main 2003 / 4471; folded 0 / 6474

The first round alone, tokens/s (one run per cell; why it matters is the first note below):

| mini-Ergo, first round (empty result cache) | main simple | main turbo | folded simple | folded turbo |
| --- | ---: | ---: | ---: | ---: |
| A prefill, with the card, nvidia/a10g | 24.45 | 20.50 | 24.90 | 25.26 |
| A decode, with the card, nvidia/a10g | 8.196 | 1.469 | 8.070 | 8.986 |
| A prefill, no card, nvidia/a10g | 24.45 | 45.26 | 24.90 | 45.62 |
| A decode, no card, nvidia/a10g | 8.196 | 7.678 | 8.070 | 7.703 |
| A prefill, no card, nvidia/rtx5090 | 38.91 | 39.22 | 40.69 | 40.97 |
| A decode, no card, nvidia/rtx5090 | 6.022 | 6.131 | 7.352 | 7.504 |
| B prefill, with the card, nvidia/a10g | 15.58 | 26.13 | 15.77 | 28.17 |
| B decode, with the card, nvidia/a10g | 2.710 | 0.710 | 2.716 | 2.912 |
| B prefill, no card, nvidia/a10g | 15.58 | 39.61 | 15.77 | 39.86 |
| B decode, no card, nvidia/a10g | 2.710 | 2.752 | 2.716 | 2.769 |
| B prefill, no card, nvidia/rtx5090 | 37.38 | 37.96 | 40.37 | 41.34 |
| B decode, no card, nvidia/rtx5090 | 2.280 | 2.322 | 2.615 | 2.805 |
| larger prefill, with the card, nvidia/a10g | 1.75 | 6.35 | 1.92 | 8.75 |
| larger decode, with the card, nvidia/a10g | 1.851 | 0.606 | 1.840 | 1.870 |
| larger prefill, no card, nvidia/a10g | 1.75 | 12.48 | 1.92 | 12.55 |
| larger decode, no card, nvidia/a10g | 1.851 | 1.821 | 1.840 | 1.817 |
| larger prefill, no card, nvidia/rtx5090 | 11.80 | 11.84 | 12.03 | 11.91 |
| larger decode, no card, nvidia/rtx5090 | 1.681 | 1.635 | 1.850 | 1.839 |

Notes on the table:

* **Result cache and the mini-Ergo prefill cells.** The wrapper keeps launch results between runs when it does not use a card. Rounds 2 to 5 of a variant
  therefore start with the results of its earlier rounds, and the low end of a prefill range is round 1, the only run with an empty cache. With the card
  present the wrapper switches the cache off in turbo, so those cells have no such effect. The first-round table is the like-for-like view of the first
  pass; the medians are what a second and later run of the same program gets. mini-Ergo's "prefill" is the first pass and includes start-up, as in every
  earlier round. Decode is touched much less (its first round is within 11% of the median in every cell).
* **The card costs the first pass.** With the policy no launch reaches the card in any mini-Ergo config (notes 1 to 6), yet the folded turbo's first pass
  with the card present is slower than without it (first round: A 25.3 against 45.6, B 28.2 against 39.9, larger 8.8 against 12.6 tokens/s). I did not
  break that down (the driver start and the card bookkeeping are the candidates). For config A it leaves turbo with the card below simple with a warm cache
  (25.3 against 30.4) and level with simple on a first run (25.3 against 24.9).
* `moe_ergo` ran 1 layer (the program's default; `turbo/docs/ergo-moe.md` used 4). The ratio here, 10.8x, is larger than that page's 6.8x: a different CPU
  (EPYC 7R32, AVX2 path, against a Sapphire Rapids), where the exact host GEMM it replaces is slower relative to the new path. Not profiled.
* `bench_fp4` kernel seconds are the medians and ranges `ab-builds.py` prints (it keeps no per-run file). The folded build is 6% faster on the decode GEMV in
  simple mode too: that is patch 0019 on sm_120 code, not 0023.
* `swa_decode`: simple and turbo are the same speed on main (the cuDNN host path is not one of turbo's CPU kernels); the whole gain is patch 0022.

## What each patch moved, on this rig

| Patch | Where it shows | Folded against main | Same bits? |
| --- | --- | --- | --- |
| 0019 (both modes) | mini-Ergo on `nvidia/rtx5090`, decode | A 1.25x simple, 1.24x turbo; B 1.17x, 1.20x; larger 1.06x, 1.08x. Nothing on `nvidia/a10g` (1.00x to 1.01x; the forms are those of sm_100 and later code) | simple: ids-and-logits hash equal on both builds, every config and profile |
| 0020 (turbo, card) | mini-Ergo with the card, decode | A 6.0x, B 4.1x, larger 3.0x against main's turbo; 0 launches on the card (main: 2,792, 8,076, 2,003) | no, by design: launches move from the card's arithmetic to turbo's CPU arithmetic |
| 0021 (turbo) | `moe_ergo` cuBLAS per-expert | 10.8x at hidden 4096 and at 8192 (layer loop); 1.56x and 1.76x of the process CPU time | simple equal; turbo differs in the last bits (`moe.md`, hash columns), as its page says |
| 0022 (turbo) | `swa_decode` | local layers 13.6x (4,096) and 132x (32,768); four layers 3.3x and 3.9x | yes: one output hash per context in all four cells |
| 0023 (turbo) | `bench_fp4` | decode GEMV 2.9x, prefill GEMM 1.6x (11x against simple) | yes: checksums equal across builds in each mode |

mini-Ergo's turbo hash on the folded build differs from main's card-less turbo hash for the fp16 configs (A `105b8457...` against `5ada5b18...`, B
`38f32658...` against `0e22a55a...`) and is equal for the bf16 larger config (`c399d9d0...`). The generated ids are part of the hash and I did not compare
logits by value this round; the likely source is patch 0021 (PyTorch's fp16 matrix-vector products are `cublasGemmEx` calls), **not confirmed**. With the
card present the folded turbo gives the same hash as without it (nothing reaches the card).

## One program?

The round asked for a combined "Ergo-shaped decode token" estimate only if one program can measure it. It cannot be measured here, so there is no estimate:

* mini-Ergo (PyTorch) runs paths 0019 and 0020, and probably 0021 (above). It does not run 0022 or 0023: its attention is a masked softmax written in
  PyTorch, not cuDNN's attention graph, and PyTorch has no MXFP4 weights (no `F2FP ... E2M1` unpack is executed).
* The three component programs each run one path: `moe_ergo` 0021, `swa_decode` 0022, `bench_fp4` 0023.
* A program that runs all of them would have to be written: cuBLAS experts, cuDNN windowed attention and MXFP4 products in one layer. Two of the paths
  exclude each other for the same matrix (an expert product is either a cuBLAS call on bf16 weights, 0021, or a dequantising kernel on MXFP4 weights, 0023),
  so the mix of such a program would be my choice and its speed-up would follow from that choice, not from Ergo. Multiplying the component ratios is
  wrong for the same reason: they apply to different shares of a token, and the shares of the real model are not known.

What can be said: each component of an Ergo-shaped decode step that the earlier rounds named now has a turbo path, and the table gives the gain of each
on its own program.

## The granite text

Round 12 saw granite3.1-moe:1b write its usual opening in 5 of 5 simple runs and 5 of 5 turbo runs without the policy, but in only 3 of 5 runs with the
policy, and left the cause open. This round, same prompt and options (greedy, seed 1, 16 tokens):

**Default host threads (16), 5 alternating runs each, through the wrapper with the card present** (`ollama/ollama-granite.jsonl`):

| Variant | "Once upon a time, in the vast and mystical realm of Eldoria" | another opening |
| --- | ---: | --- |
| main, simple | 5 of 5 | |
| folded, simple | 5 of 5 | |
| main, turbo (no policy exists in this build) | 4 of 5 | 1: "In the vast expanse of the ancient world, there existed a realm" |
| folded, turbo (policy on, the wrapper's defaults) | 4 of 5 | 1: "In the vast expanse of the ancient world, where dragons ro" |
| folded, turbo, policy off (`VGPU_HOST_GPU_MIN_THREADS=0 VGPU_HOST_GPU_MIN_WORK=0`) | 5 of 5 | |

**One simulator thread (`VGPU_THREADS=1`), decode only, each server pinned to one core** (`ollama/granite-text-t1*.jsonl`; `scripts/r14/granite_text.py`):

| Variant | runs | text |
| --- | ---: | --- |
| folded, turbo, policy on | 12 | "Once upon a time, in the vast and mystical realm of Draconia", 12 of 12 |
| folded, turbo, policy off | 4 | the same, 4 of 4 |
| folded, turbo, no card seen | 4 | the same, 4 of 4 |
| main, turbo | 4 | the same, 4 of 4 |
| folded, simple | 4 | the same, 4 of 4 |

`scripts/r14/granite_text.sh` ran five variants side by side, 4 runs each; 8 more policy-on runs (`-extra-a`, `-extra-b`) and the two controls below
were started by hand with `granite_text.py` (each record carries its variant, environment and vCPUs). A one-thread run takes about 10 minutes, so these
ran in parallel on separate cores; speed was not measured in them.

What this shows:

* **It is not the policy.** The alternate opening also comes from main's turbo, which has no policy (1 of 5 here; round 11 saw the same sentence in 1 of
  5 turbo runs before the policy existed), and with the policy switched off the folded build's 5 runs happen to agree. Round 12's "5 of 5 without, 3 of
  5 with" was a small sample of a turbo run that changes its text now and then with or without the policy.
* **It is host-thread variation.** With one simulator thread all 28 runs give one text: policy on, policy off, no card, main, and simple mode too. The
  change of text needs several host threads.
* Simple mode did not change its text between runs at 16 threads (10 of 10 here), turbo did (2 of 15). I did not find which kernel or which of turbo's
  paths is sensitive to the thread timing; granite's logits are near ties (round 12), so one last-bit difference is enough.
* **A finding I did not expect and did not chase:** the one-thread text ("... realm of Draconia") is not the 16-thread text ("... realm of Eldoria"),
  and that holds in **simple mode**. Two controls on the folded build in simple mode separate the pinning from the thread count
  (`ollama/granite-text-control-*.jsonl`, 2 runs each): unpinned with `VGPU_THREADS=1` gives "Draconia"; pinned to one core with `VGPU_THREADS=16` gives
  "Draconia" as well. So the text follows how many simulator threads really run at once, not the mode and not the policy. For this model the simulator's
  output in simple mode depends on the host thread count. Whether that is a kernel whose result legitimately depends on the order of its blocks (a real
  card is not deterministic there either) or a fault in the engine, I did not investigate; it deserves its own look, because simple mode is described as
  bit accurate.
* Not shown: that Ollama's kernels reach the card at all (rounds 11 and 12 could not show it either). If none does, the policy has nothing to decide for
  granite, which fits the result above.

## Limits

* One rig, one A10G, one CPU type without AVX-512: the AVX-512 and BF16 turbo kernels did not run here. The component rounds measured on Sapphire Rapids;
  their numbers are in their own pages and differ in size from these (same direction).
* 5 rounds per cell; ranges, not confidence intervals. mini-Ergo and Ollama are unpinned with default host threads.
* The mini-Ergo prefill medians include the result-cache effect described above; use the first-round table to compare first passes.
* Not rerun this round: `scripts/r6prove/prove.sh`, `scripts/r13/moe_prove.sh` and `scripts/r6prove/prove-fp4.sh` (the whole-program same-bits proofs
  of each branch) on the folded tree. The same-bits statements above rest on the hashes the measurement programs print and on the unit tests.
* Whether an Ollama kernel ever reaches the card is still not shown (the runner's counters are lost when it is stopped, as in rounds 11 and 12).
* Nothing here changes round 9's extrapolation for the real Ergo.
