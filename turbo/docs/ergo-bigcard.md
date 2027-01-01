# The card on a bigger card and bigger models, and the stacked tree's first real-card run (round 17, part 6)

Round 15 (`turbo/docs/ergo-card.md`, patch 0029) made the host GPU pay for an Ergo-shaped model on an A10G: weights stay on the card and the cuBLAS shim's
16-bit products run there. That was measured against `r14-ergo-fold`, where the host's products were slow. This round asks whether it still pays on the
stacked tree `r15-ergo-fold` (patches 0001 to 0029, where the host's products are threaded and read in place: 0024, 0027), on a bigger card (L40S, 48 GB)
and on bigger models. It is also the first time the stacked tree ran on a real card, and that found a crash at start-up, which patch
`turbo/patches/0035-env-slot.patch` fixes (section 3). **The proxies are not Ergo** (`turbo/docs/ergo-proxy.md`). Raw data: `docs/ergo-bigcard-data/`.
Scripts: `scripts/r17/`.

**The host is AVX2 only** (EPYC 7R13, no AVX-512; g7e with an AVX-512 CPU had no capacity), like the A10G rig of round 15. Nothing here says how the card
compares with an AVX-512 host.

## 1. Result

Rig `i-0xxxxxxxxxxxxxxxx` (g6e.4xlarge: L40S 48 GB, driver 620.70.06, EPYC 7R13 with AVX2 only, 16 vCPU, 124 GB, Linux 7.0.0-1018-aws, glibc 2.39, gcc 13.3,
nvcc 13.2, `-DVGPU_LTO=OFF`). 5 alternating rounds, every run under `taskset -c 0-15`, `VGPU_MEMO=0` (result cache off) in every variant, medians (lowest to
highest). Columns:

- **simple**: the stacked tree in simple mode.
- **turbo, no 0029**: the stack without patch 0029 (0001 to 0028), turbo, card visible. **again** is the same a second time (the A/A control).
- **turbo, no card**: the stacked tree, turbo, `VGPU_ENTERPRISE_NVIDIA_DEV=/nonexistent` (no card seen): the host alone.
- **turbo, card**: the stacked tree, turbo, card visible: patch 0029 at work.

| workload | simple | turbo, no 0029 | again | turbo, no card | turbo, card | card / no 0029 | card / no card |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| mini-Ergo hidden 1024 (0.18 GiB), decode tok/s | 16.06 | 16.82 (16.66 to 16.87) | 16.84 | 19.45 (19.28 to 19.73) | 16.65 (16.43 to 16.83) | 0.99x | 0.86x |
| mini-Ergo hidden 2048 (0.70 GiB), decode tok/s | 9.692 | 12.39 (12.35 to 12.52) | 12.39 | 13.84 (13.81 to 14.04) | 13.37 (13.14 to 13.52), 4 runs | 1.08x | 0.97x |
| mini-Ergo hidden 4096 (2.2 GiB, round 15's "large"), decode tok/s | 2.427 | 7.333 (7.278 to 7.461) | 7.484 | 8.069 (8.040 to 8.162) | 10.80 (10.58 to 10.87) | 1.47x | 1.34x |
| same, 64 new tokens, decode tok/s | 2.457 | 8.111 (8.047 to 8.162) | 8.156 | 8.386 (8.302 to 8.501) | 11.97 (11.92 to 12.04) | 1.48x | 1.43x |
| same, 256 prompt tokens, decode tok/s | 2.200 | 5.396 (5.373 to 5.447) | 5.358 | 6.083 (6.048 to 6.166) | 7.303 (7.254 to 7.401) | 1.35x | 1.20x |
| mini-Ergo hidden 8192 (10.1 GiB), decode tok/s | 0.695 | 3.244 (3.221 to 3.275) | 3.210 | 3.286 (3.244 to 3.322) | 7.251 (7.238 to 7.277) | 2.24x | 2.21x |
| mini-Ergo hidden 8192, 6 layers, wider experts (30.4 GiB on the card), decode tok/s | 0.232 | 1.615 (1.593 to 1.623) | 1.607 | 1.610 (1.583 to 1.655) | 4.053 (4.016 to 4.067) | 2.51x | 2.52x |
| mini-Ergo hidden 4096, prefill tok/s, 32 tokens (first pass of a fresh process) | 3.60 | 14.08 (13.66 to 14.31) | 14.13 | 28.35 (27.62 to 28.41) | 14.40 (14.07 to 14.43) | 1.02x | 0.51x |
| same, 256 tokens | 13.51 | 58.74 (58.56 to 59.05) | 58.94 | 81.50 (81.20 to 81.87) | 75.00 (74.63 to 75.11) | 1.28x | 0.92x |
| mini-Ergo hidden 8192, prefill tok/s, 32 tokens | 0.51 | 9.56 (9.52 to 9.58) | 9.57 | 14.73 (14.63 to 14.79) | 8.68 (8.66 to 8.71) | 0.91x | 0.59x |
| mini-Ergo hidden 8192 x 6, prefill tok/s, 32 tokens | 0.16 | 5.29 (5.11 to 5.30) | 5.27 | 6.73 (6.66 to 6.81) | 4.02 (4.01 to 4.06) | 0.76x | 0.60x |
| Ollama smollm2:1.7b fp16 (3.4 GB), warm prefill tok/s, 3 rounds | 6.206 | 21.53 (21.51 to 21.58) | 21.47 | 20.95 (20.85 to 20.98) | 23.07 (23.05 to 23.11) | 1.07x | 1.10x |
| same, warm decode tok/s | 0.1077 | 0.1273 | 0.1273 | 0.1272 | 0.1277 | 1.00x | 1.00x |
| Ollama smollm2:135m (16-bit, 0.27 GB), warm prefill tok/s | 37.88 | 75.22 (74.75 to 75.57) | 75.09 | 75.44 (75.04 to 75.61) | 86.78 (84.87 to 87.44) | 1.15x | 1.15x |
| same, warm decode tok/s (2 tokens: the model stops) | 1.472 | 1.727 (1.723 to 1.739) | 1.740 | 1.752 (1.709 to 1.764) | 1.742 (1.721 to 1.745) | 1.01x | 0.99x |
| same, first prefill tok/s, fresh server | 31.35 | 67.02 (66.36 to 67.09) | 66.75 | 67.38 (67.10 to 67.56) | 62.49 (62.40 to 62.66) | 0.93x | 0.93x |
| same, first decode tok/s, fresh server | 1.458 | 1.731 (1.723 to 1.739) | 1.731 | 1.725 (1.706 to 1.753) | 1.548 (1.545 to 1.554) | 0.89x | 0.90x |
| same, load s | 3.58 | 3.33 | 3.34 | 2.55 | 3.64 | +0.31 s | +1.09 s |

In one paragraph:

- **Decode.** The card pays from hidden 4096 up and the gain grows with the hidden size: 1.34x at 4096 and 2.21x at 8192 against the host alone. At hidden
  2048 it is level with the host alone (0.97x) and at 1024 it loses (0.86x). The largest model run, 30.4 GiB on the 48 GB card, gains 2.5x. So the crossover of the whole decode loop sits between hidden 2048 and 4096.
- **Round 15's 4.45x is now 1.34x to 1.47x.** Not because the card is worse (the L40S does a warm 4096 x 1 x 4096 product in 0.21 ms, the A10G did it in 0.36 ms)
  but because the stacked tree's host path is 4 times faster than the one 0029 was measured against (turbo decode at hidden 4096 without 0029: 1.88 tok/s on
  `r14-ergo-fold`, 7.33 here; patches 0024 and 0027).
- **Prefill and the first pass.** A process that sees the card pays about 1.1 s on its first pass, with or without patch 0029 (hidden 4096, 32 tokens:
  1.13 s with no card, 2.27 s without 0029, 2.22 s with it). That cost is not 0029's. With 256 prompt tokens 0029 recovers most of it (58.7 to 75.0 tok/s; the
  host alone does 81.5).
- **A crash at start-up was found and fixed** (section 3): 4 of 150 fresh card runs of the stacked tree died with SIGSEGV; with patch 0035, 0 of 250.
- **The cost rule's host rates are stale** (section 6): it assumes 1.5e9 fma/s for the host's one-row product; the stacked tree's host does 1.8e10 to 7.7e10.
  The rule still decides correctly for the model sizes where the card wins, because its fixed cost and floor do the work, but it sends small single-row
  products to the card that the host does faster (hidden 1024 and 2048 above).

## 2. First real-card run of the stacked tree

`origin/r15-ergo-fold` (head `bffc61fc`, patches 0001 to 0029) had not been built by anyone. On this rig:

- **It builds as it is**, no patch needed editing. Not built: `vgpucupti` (no `cupti.h` on the rig) and `vgpunccl` (the rig's `nccl.h` is older than the shim
  wants); `test_turbo_bf16` was not built either. `turbo/tools/check.sh` passes (615 files).
- **Unit tests** (`scripts/r17/unit.sh`, every `test_turbo_*` and `test_host_gpu_*` target that was built): **66 of 66 pass** (`unit-tests.txt`); 67 of 67
  with patch 0035 (`unit-tests-fix.txt`).
- **`scripts/r15/card_gemm_check.sh`**: **17 of 17 checks pass in each of its 3 modes**, 16 products on the card (`card-gemm-check.txt`).
- **End-to-end host-GPU tests** (`e2e.txt`): `e2e_host_gpu` (real card, 55 s), `e2e_host_gpu_stub` (372 s) and `e2e_host_gpu_multi_stub` pass, on the
  stacked tree and with 0035. They must be run with `VGPU_ENTERPRISE_MODE=turbo` in the environment; without it `e2e_host_gpu_stub` fails, which is the
  test's setup, not a fault.
- One thing for whoever builds next: the top-level build runs the engine as an ExternalProject, serially. Building `build/engine-build` directly with `-j16`
  is what makes it bearable.

## 3. The start-up crash, its cause and patch 0035

**What happened.** With the card visible, a fresh PyTorch process in turbo mode sometimes died with SIGSEGV before its first kernel. One of the 5 card runs
of the hidden 2048 A/B died that way (exit -11; that is why its row above has 4 runs). A loop of fresh short runs (`scripts/r17/crash_loop.sh`: mini-Ergo
hidden 1024, 4 prompt tokens, 1 new) counted it:

| build | card | fresh runs | SIGSEGV |
| --- | --- | ---: | ---: |
| stacked tree (0001 to 0029) | visible | 150 | **4** |
| stack without 0029 (0001 to 0028) | visible | 150 | 0 |
| stacked tree | not seen | 100 | 0 |
| stacked tree with patch 0035 | visible | 250 | **0** |

(`crash-loop-before.txt`, `crash-loop-fix.txt`.) 0 of 150 without 0029 does not clear that build: the code at fault is patch 0008's and is the same there.
At 4 in 150 a loop of 150 misses it about 2 times in 100 if the rate were the same, so 0029 very likely widens the window (its start does more work on the
driver-start thread), but the fault is older. **And the build without 0029 did crash once, under Ollama**: in the smollm2:135m A/B of section 8, one of its 10
fresh servers lost its runner to SIGSEGV "during cgo execution" in `ggml_backend_load_all_from_path`, that is while the CUDA backend's libraries were being
loaded, the same window (`ollama-smollm2_135m.jsonl`, the record with `"error"`). No core was kept for that one, so it is consistent with the same race, not
shown to be it. Ollama's server then waited for the dead runner until the driver script's one-hour timeout. None of the 10 Ollama servers on the build with
0035 crashed (6 with smollm2:135m, 4 with smollm2:1.7b), and the 6 later servers of the build without 0029 did not crash either.

**Cause.** The core files that were read show one picture: the main thread is in glibc's `getenv` (called for `VGPU_TRACE` from `__cudaRegisterVar` while
PyTorch's libraries are being loaded) reading the environment array; the host-GPU runtime's driver-start thread is in `setenv`
(`driver_queue_count_begin` in `src/runtime/host_gpu.cpp`, which sets `CUDA_DEVICE_MAX_CONNECTIONS=1` for the time the driver is brought up, and
`hist_init`, which sets `CUDA_CACHE_PATH`). glibc 2.39's `setenv` of a new name reallocates the array on every call and frees the old one; `getenv` takes no
lock. The runtime had a constructor, `make_room_in_environment`, that did a `setenv` and `unsetenv` at load so that the later call would "reuse its own
array"; its comment marked that as inferred. It does not hold on this glibc.

**Fix (patch `0035-env-slot.patch`, `turbo/files/include/vgpu/host_gpu_env.hpp`).** No `setenv`, `unsetenv` or `putenv` from the runtime once the process
has threads. The constructor, which runs while the library is loaded, plants both variables with `putenv` under names nobody reads (the first letter in
lower case: `cUDA_DEVICE_MAX_CONNECTIONS=1`, `cUDA_CACHE_PATH=...`); the code that used to call `setenv` and `unsetenv` now stores one byte (`EnvSlot::show`,
`EnvSlot::hide`), which neither moves nor frees anything a reader may be looking at. A variable the user or the program has set stays theirs. The runtime is
linked into both `libcuda` and `libcudart`; the second copy finds the first one's entry and adopts it. Other `setenv`/`unsetenv`/`putenv` calls were
looked for in the applied tree: outside the command-line tool (which sets its variables before it starts the program) the two above were the only ones in the
runtime; the engine's NVSHMEM shim and ROCm SMI shim each have one, on paths these runs do not take, and were left alone. The comment in `host_gpu.cpp` now says what was measured.

- Unit test `test_turbo_env_slot` (4 tests, wired into `.github/workflows/turbo.yml`): passes on the rig.
- **Speed is unchanged**: hidden 4096 decode 10.98 tok/s (10.95 to 11.15) without the patch, 10.97 (10.55 to 11.10) and 11.02 (10.98 to 11.10) with it, the
  same output hash (`mini-h4096-fix.jsonl`).
- **Bits**: `scripts/r17/prove35.sh` runs `scripts/r6prove/prove.sh` (16 whole programs and the 19 `bench_turbo` kernels, each in simple and in turbo with
  no card, the D2H hash and the counters) on three builds: without 0029, the stacked tree, and with 0035. **140 files each, 0 different** between the first and
  each of the other two, no empty hash, no failed run (`prove.txt`). So neither 0029 nor 0035 changes a bit in simple mode or in turbo without a card.
- Visible side effect: a turbo process's environment now holds `cUDA_DEVICE_MAX_CONNECTIONS=1` (and `cUDA_CACHE_PATH`) while the real name is hidden, and
  child processes inherit it. Nothing reads those names.
- The card rows of hidden 8192 x 6 and all of Ollama were run on the build with 0035; the earlier rows on the build without
  it (the speed check above says the two do not differ).

## 4. mini-Ergo as the hidden size grows

`scripts/r17/configs.sh` keeps round 15's "large" shape (4 layers, 64 experts top-8, heads of 128, kv = q/8, window 64, bfloat16) and scales the widths with
the hidden size. `scripts/r17/mini.sh <config> <prompt> <new> <rounds>` runs the variants in alternating order.

Decode tok/s, 32 prompt tokens, 4 new tokens:

| hidden | weights | simple | turbo, no 0029 | again | turbo, no card | turbo, card | card / no card | products on the card | pushed to the card |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 | 0.18 GiB | 16.06 (16.00 to 16.27) | 16.82 | 16.84 | 19.45 | 16.65 | 0.86x | not counted | not counted |
| 2048 | 0.70 GiB | 9.692 (9.632 to 9.961) | 12.39 | 12.39 | 13.84 | 13.37 | 0.97x | not counted | not counted |
| 4096 | 2.2 GiB | 2.427 (2.341 to 2.451) | 7.333 | 7.484 | 8.069 | 10.80 | 1.34x | 874 | 2,281 MiB |
| 8192 | 10.1 GiB | 0.695 (0.692 to 0.700) | 3.244 | 3.210 | 3.286 | 7.251 | 2.21x | 952 | 10,402 MiB |
| 8192, 6 layers, expert width 2048 | 30.4 GiB | 0.232 (0.231 to 0.233) | 1.615 | 1.607 | 1.610 | 4.053 | 2.52x | 1,558 | 31,280 MiB |

First pass (prefill of 32 tokens in a fresh process), seconds:

| hidden | simple | turbo, no 0029 | turbo, no card | turbo, card |
| ---: | ---: | ---: | ---: | ---: |
| 1024 | 1.372 | 1.626 | 0.546 | 1.615 |
| 2048 | 3.639 | 1.777 | 0.690 | 1.748 |
| 4096 | 8.882 | 2.273 | 1.129 | 2.222 |
| 8192 | 63.21 | 3.347 | 2.172 | 3.685 |
| 8192, 6 layers | 204.5 | 6.046 | 4.752 | 7.958 |

- The card's decode advantage comes only from the products: with `VGPU_HOST_GPU_GEMM=0` (weights still kept on the card, products on the host) hidden 4096
  decodes at 7.527 tok/s (7.198 to 7.667), level with the build without 0029, and gives the host path's output hash.
- No launch of the program's own kernels went to the card in any of these runs (hidden 4096: 0 launches on the card, 6,467 in the simulator; the policy
  keeps them: too small, or the bytes cost more than the simulator's time). Everything the card did is the cuBLAS shim's bf16 products.
- A card that is visible costs decode speed even without 0029: 7.33 against 8.07 tok/s at hidden 4096, 12.39 against 13.84 at 2048, 16.82 against 19.45 at
  1024 (about 8 to 13%), and about 1.1 s on the first pass at every size. Section 8 looks at where that goes.
- The whole run (process wall, which includes building the model and Python start) hardly moves at 4 new tokens: hidden 4096, 9.82 s with no card, 11.40 s
  with the card; hidden 8192, 44.15 s and 45.77 s. With 64 new tokens at hidden 4096 the card run is the shortest (16.45 s against 16.94 s with no card and
  18.76 s without 0029). **Long generations are where the card pays in wall time; a short one loses the first-pass second.**
- Output: the hash is over the token ids and the last logits. Turbo without 0029, turbo with no card and `VGPU_HOST_GPU_GEMM=0` give one hash; the card run
  gives another (its products are cuBLAS's on the card, last bits differ); simple mode gives its own, as before. The token ids were compared over 16 new tokens (`ids.txt`): at hidden 4096 the card's 16 ids are
  the host's; **at hidden 8192 the first 7 are the same and the other 9 differ** (random weights, greedy choice: a last-bit difference in the logits picks
  another token, and the texts part from there). That is what turbo with a card means for a model; it was not seen in round 15's 4-token checks.
- Mixed control (`mini-mixed.jsonl`, round 12's heavy-kernel-plus-tiny-kernels program): 0.136 s heavy and 0.016 s tiny with or without 0029; 0029 changes
  nothing for a program with no bf16 products.

## 5. Products per second, card against host

`scripts/r17/gemm_sweep.cpp` times `cublasGemmEx` (bf16 operands, the shape the shim sends to the card) for a list of `m x n x k` cases; `scripts/r17/sweep.sh`
runs 5 alternating rounds of: host (no card seen), the build without 0029, the card forced (`VGPU_HOST_GPU_GEMM_MARGIN=0`, floor 1), the card by the rule.
Times are the median call in ms, warm. n is the number of rows on the activation side (1 = decode).

**One operator, called again and again** (`sweep.txt`). This flatters the host: a weight matrix of up to 32 MiB sits in the CPU's 32 MiB L3.

| m x n x k | fma per call | host, ms | card, ms | host / card | host fma/s | card fma/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 x 1 x 1024 | 1.0 M | 0.039 (0.037 to 0.049) | 0.027 | 1.44x | 2.7e10 | 3.9e10 |
| 2048 x 1 x 2048 | 4.2 M | 0.086 (0.084 to 0.135) | 0.091 | 0.95x | 4.9e10 | 4.6e10 |
| 512 x 1 x 4096 | 2.1 M | 0.058 | 0.123 | 0.47x | 3.6e10 | 1.7e10 |
| 4096 x 1 x 512 | 2.1 M | 0.090 | 0.049 | 1.85x | 2.3e10 | 4.3e10 |
| 4096 x 1 x 4096 | 16.8 M | 0.217 (0.215 to 0.293) | 0.209 | 1.04x | 7.7e10 | 8.0e10 |
| 1024 x 1 x 8192 | 8.4 M | 0.133 | 0.413 | 0.32x | 6.3e10 | 2.0e10 |
| 8192 x 1 x 8192 | 67 M | 3.119 | 0.585 | 5.33x | 2.2e10 | 1.1e11 |
| 16384 x 1 x 16384 | 268 M | 13.94 | 3.660 | 3.81x | 1.9e10 | 7.3e10 |
| 32768 x 1 x 32768 (2 GiB operator) | 1,074 M | 55.23 | 13.05 | 4.23x | 1.9e10 | 8.2e10 |
| 4096 x 4 x 4096 | 67 M | 3.910 | 0.243 | 16.1x | 1.7e10 | 2.8e11 |
| 4096 x 32 x 4096 | 537 M | 7.147 | 0.662 | 10.8x | 7.5e10 | 8.1e11 |
| 8192 x 32 x 8192 | 2,147 M | 27.59 | 4.809 | 5.74x | 7.8e10 | 4.5e11 |
| 16384 x 32 x 16384 | 8,590 M | 107.7 | 16.28 | 6.62x | 8.0e10 | 5.3e11 |
| 4096 x 256 x 4096 | 4,295 M | 39.36 | 3.405 | 11.6x | 1.1e11 | 1.3e12 |
| 8192 x 256 x 8192 | 17,180 M | 148.9 | 14.89 | 10.0x | 1.2e11 | 1.2e12 |

**Several operators in rotation** (`sweep-many.txt`; the "copies" column is how many distinct weight matrices take turns, about 256 MiB in all per case).
This is what a model does: each layer's matrix is cold in the CPU's cache when its turn comes.

| m x n x k | copies | host, ms | card, ms | host / card | host fma/s | card fma/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 x 1 x 1024 | 128 | 0.070 | 0.029 | 2.42x | 1.5e10 | 3.6e10 |
| 2048 x 1 x 2048 | 32 | 0.249 | 0.228 | 1.09x | 1.7e10 | 1.8e10 |
| 512 x 1 x 4096 | 64 | 0.118 | 0.056 | 2.13x | 1.8e10 | 3.8e10 |
| 4096 x 1 x 512 | 64 | 0.145 | 0.126 | 1.15x | 1.5e10 | 1.7e10 |
| 4096 x 1 x 4096 | 8 | 0.917 (0.912 to 0.927) | 0.230 (0.228 to 0.230) | 3.99x | 1.8e10 | 7.3e10 |
| 1024 x 1 x 8192 | 16 | 0.466 | 0.431 | 1.08x | 1.8e10 | 1.9e10 |
| 2048 x 1 x 8192 | 8 | 0.902 | 0.237 | 3.80x | 1.9e10 | 7.1e10 |
| 8192 x 1 x 8192 | 4 | 3.546 | 3.227 | 1.10x | 1.9e10 | 2.1e10 |
| 16384 x 1 x 16384 | 2 | 13.92 | 7.953 | 1.75x | 1.9e10 | 3.4e10 |
| 4096 x 4 x 4096 | 8 | 3.704 | 0.258 | 14.3x | 1.8e10 | 2.6e11 |
| 512 x 8 x 4096 | 64 | 0.956 | 0.097 | 9.91x | 1.8e10 | 1.7e11 |
| 1024 x 32 x 1024 | 128 | 0.928 | 0.086 | 10.7x | 3.6e10 | 3.9e11 |
| 4096 x 32 x 4096 | 8 | 7.149 | 0.712 | 10.0x | 7.5e10 | 7.5e11 |
| 8192 x 32 x 8192 | 4 | 27.52 | 4.852 | 5.67x | 7.8e10 | 4.4e11 |
| 4096 x 256 x 4096 | 8 | 40.01 | 4.067 | 9.84x | 1.1e11 | 1.1e12 |

(All cases, ranges and two more variants: `python3 scripts/r17/sweep_table.py docs/ergo-bigcard-data/sweep.txt`. The control: the build without 0029 with
the card visible agrees with the host with no card within 12% in every row of the one-operator table and 4% in the rotating one. The stacked tree with the card visible and
`VGPU_HOST_GPU_GEMM=0` agrees too, except in six small one-row cases of the one-operator table, where it is 1.2 to 1.9 times slower than the host with no
card, 2048 x 1 x 2048 the worst at 0.161 against 0.086 ms: 0029's keeping of the weights on the card costs the host path something when the products are
switched off. In rotation that difference is at most 11% (512 x 1 x 4096).)

What the sweep says:

- **One row (decode).** The host streams about 1.8e10 to 1.9e10 fma/s once the weights do not fit its cache; the card does 7e10 to 1.1e11 when it is at its
  best. Square 4096: 0.92 ms on the host, 0.23 ms on the card (4.0x). The host only keeps up when one small matrix stays in its L3 (4096 x 1 x 4096 alone:
  0.217 against 0.209 ms), which a model with several layers does not do.
- **Several rows (prefill).** The card is 5 to 16 times faster at every size measured, 1.1e12 to 1.3e12 fma/s at 256 rows against 1.1e11 on the host.
- **Crossover in work per call.** In rotation the card wins or ties every case from 1 M fma up; with a single cached operator the host wins 512 x 1 x 4096
  and 1024 x 1 x 8192 (wide input, few outputs) and ties 2048 and 4096 square. There is no clean threshold in fma: the shape matters as much as the size.
- **Card timings are not smooth, and the cause was not found.** n = 2 and n = 8 at 4096 square take 0.82 and 0.90 ms on the card where n = 4 takes 0.24 ms.
  8192 x 1 x 8192 takes 0.585 ms with one operator and 3.2 ms with 4 in rotation; 16384 square goes from 3.66 to 7.95 ms with 2. 1024 x 1 x 8192 is 0.41 ms
  where 2048 x 1 x 8192, twice the work, is 0.24 ms. These look like cuBLAS choosing different kernels per shape, and for the rotating case possibly the
  card-side handling of several large operators; neither was checked. The model's own log agrees with the slow figures (hidden 8192 decode: 302 calls of
  1024 x 1 x 8192 at 0.79 ms average, `gemm-shapes-h8192.txt`), so the hidden 8192 result above already contains them and has room to improve.
- **First call.** The first product on an operator pays the push: 302 ms for the 2 GiB operator on the card against 55 ms on the host; 21.7 ms against
  0.6 ms for 32 MiB.

## 6. The cost rule against these numbers

Patch 0029's rule (`gemm_pays`) assumes: host 1.5e9 fma/s for one row and 4e8 otherwise, card 2e10, 150 us fixed, margin 1.5, floor 2^21 fma (2^20 in the
shim). Measured on this rig with the stacked tree:

| | rule | measured |
| --- | ---: | ---: |
| host, one row | 1.5e9 fma/s | 1.5e10 to 1.9e10 streamed, up to 7.7e10 cache-resident |
| host, several rows | 4e8 fma/s | 1.1e10 (2 rows) to 1.2e11 (256 rows) |
| card | 2e10 fma/s | 1.7e10 to 1.1e11 one row, 4e10 to 1.3e12 several rows |
| fixed cost per call on the card | 150 us | 27 to 56 us (the whole call for the smallest cases) |

The host constants are 10 to 300 times too low for the stacked tree (they date from before 0024 and 0027). In the sweep the rule sent every case of 2^21 fma
or more to the card; "card by the rule" and "card forced" differ only for 1024 x 1 x 1024 (under the floor, kept on the host, where the card would have been
faster in rotation: 0.029 against 0.070 ms). The wrong decisions measured are the single-operator 512 x 1 x 4096 and 1024 x 1 x 8192 (sent, host 2 to 3 times
faster) and that floor. For the models here the rule is right from hidden 4096 up and costs 3% at hidden 2048 and 14% at 1024 against the host alone, part
of which is the card-visible cost that is there without 0029. **The constants were not changed in this part** (measurement only); re-fitting them to the
stacked tree's host, per shape, is the follow-up.

## 7. A fresh process and a fresh server

`scripts/r17/diag.sh`, `start.txt`: the sweep program with one tiny case, 5 rounds, whole-process wall and the first product.

| | process wall | first product |
| --- | ---: | ---: |
| turbo, no card | 0.068 s | 2.0 ms |
| turbo, card visible, no 0029 | 0.249 s | 2.0 ms |
| turbo, card (0029) | 0.284 s and 0.282 s | 147 ms |

So the card costs a fresh process 0.18 s to be found and started, and 0029 adds 0.03 s to the process and moves 0.15 s into the first product. A PyTorch
process pays more on its first pass (about 1.1 s, section 4).

## 8. Ollama, 16-bit models

`scripts/r17/ollama.sh` (driver `r17_ollama.py`): a fresh `ollama serve` per run under the wrapper; load, a first prefill (about 180 tokens) and decode, then
the same again warm. Ollama 0.21.0. Its own kernels are PTX and stay in the simulator (smollm2:135m: 2,293 launches kept because the PTX declares a module
variable, 1,887 by the policy, 0 on the card; that is part 4's subject); what the card gets is the cuBLAS shim's f16 products, which Ollama uses in prefill.

**smollm2:135m** (0.27 GB of f16 weights; 5 rounds; the card build has 0035):

| | simple | turbo, no 0029 | again | turbo, no card | turbo, card |
| --- | ---: | ---: | ---: | ---: | ---: |
| load s | 3.58 | 3.33 | 3.34 | 2.55 | 3.64 |
| first prefill tok/s | 31.35 | 67.02 (66.36 to 67.09) | 66.75 | 67.38 (67.10 to 67.56) | 62.49 (62.40 to 62.66) |
| first decode tok/s (2 tokens) | 1.458 | 1.731 | 1.731 | 1.725 | 1.548 (1.545 to 1.554) |
| warm prefill tok/s | 37.88 | 75.22 (74.75 to 75.57) | 75.09 | 75.44 (75.04 to 75.61) | 86.78 (84.87 to 87.44) |
| warm decode tok/s (2 tokens) | 1.472 | 1.727 | 1.740 | 1.752 | 1.742 |

828 products on the card in the logged run, none kept on the host; the largest shape is 1536 x 181 x 576. The fresh-server cost: load is 0.8 s longer when a
card is visible (1.1 s with 0029), the first prefill is 7% slower with 0029 and the first decode 10% slower; warm, prefill gains 15% and decode is level.
The model stops after 2 tokens on the simulator in every mode (known, part 3's side task), so "long generation" could not be measured with it. One
`turbo, no 0029` server crashed at start (section 3); its row has 4 runs for the "again" column.

**smollm2:1.7b-instruct-fp16** (3.4 GB of f16 weights; **3 rounds, not 5**: the rig's shutdown time left room for no more; the card build has 0035):

| | simple | turbo, no 0029 | again | turbo, no card | turbo, card |
| --- | ---: | ---: | ---: | ---: | ---: |
| load s | 18.42 | 6.21 (6.21 to 6.30) | 6.22 | 5.76 (5.75 to 5.80) | 6.36 (6.34 to 6.38) |
| first prefill tok/s (about 180 tokens) | 4.833 | 19.05 (19.02 to 19.09) | 19.05 | 19.15 (18.51 to 19.16) | 19.04 (19.04 to 19.05) |
| first decode tok/s (4 tokens) | 0.1251 | 0.1485 | 0.1488 | 0.1485 | 0.1481 |
| warm prefill tok/s | 6.206 | 21.53 (21.51 to 21.58) | 21.47 | 20.95 (20.85 to 20.98) | 23.07 (23.05 to 23.11) |
| warm decode tok/s (8 tokens) | 0.1077 | 0.1273 | 0.1273 | 0.1272 | 0.1277 |

Every variant wrote the same text. **On a 16-bit Ollama model of several GB the card gives 7 to 10% in warm prefill and nothing else**: decode is Ollama's
own PTX kernels (0.13 tok/s in every turbo variant, 76% interpreter per `turbo/docs/ergo-ptx.md`), which no card run here takes. Of the 660 products of the logged
run 522 went to the card and **138 stayed on the host, the largest ones (8192 x 180 x 2048 and 2048 x 180 x 8192), refused with "an operand is not inside
one device allocation"** (`ollama-smollm2_1.7b-instruct-fp16-card-use.txt`): the products that would gain most are the ones the card does not get. The
products that did go are slow there for their size (8192 x 25 x 2048 at 8.2 ms where the sweep's 4096 x 32 x 4096, a little more work, takes 0.7 ms). Both
are things to fix before Ollama prefill can gain what mini-Ergo's does. One short profiling run was started by mistake while the first round's simple-mode
server was running; the simple column's first round may be a little slow for it (4.32 against 4.83 and 4.86 tok/s first prefill). A long generation was not
measured: at 0.13 tok/s it did not fit.

## 9. Where the cost of a visible card goes (a first look, nothing fixed)

Asked for by the coordinator late in the round, as the first step of a re-calibration of the card rule (patch 0036, **not written**: see section 11).
mini-Ergo hidden 1024, 32 prompt tokens, 16 new, the build with 0035, 5 rounds (`mini-bisect2.jsonl`; 3 rounds for the switches of `mini-bisect.jsonl` and
`mini-bisect3.jsonl`):

| variant | decode tok/s | first pass s | process wall s |
| --- | ---: | ---: | ---: |
| no card seen | 21.86 (21.67 to 21.97) | 0.529 | 3.20 |
| card visible, `VGPU_HOST_GPU=off` | 21.76 (21.62 to 21.87) | 0.594 | 3.28 |
| card visible, products off (`VGPU_HOST_GPU_GEMM=0`) | 19.80 (19.75 to 19.95) | 1.589 | 4.75 |
| the same with `VGPU_HOST_GPU_HISTORY=0` | 20.11 (19.94 to 20.40) | 1.591 | 4.52 |
| card visible, products on | 19.87 (19.69 to 20.17) | 1.578 | 4.76 |

- With the mode switched off the cost is gone, so it is the host-GPU mode's own work, not the driver being loaded.
- None of these switches removes it (3 rounds each, decode 19.75 to 20.14 tok/s, first pass 1.58 to 1.60 s): `VGPU_HOST_GPU_VMM=0`, `_KEEP=0`, `_WATCH=0`,
  `_GEMM=0`, all four together, `_PRESTART=0`, `_FIT=0`. So it is not patch 0029's keeping or write watch, and not the memory mapping.
- `VGPU_HOST_GPU_HISTORY=0` takes 0.23 s off the process (not off the first pass): that is the hash of the program's device code, which the history computes
  when the libraries register their kernels (`history::Hasher::bytes`, 209 samples at 999 Hz on the main thread, byte-serial over PyTorch's fatbins).
- A profile of the main thread (`perf-threads.txt`, `perf-card-main-inclusive.txt`; the card run has about 1,600 samples more, 1.6 s): zstd decompression
  of device code 364 samples against 81 (the card run decompresses more of PyTorch's kernel images), kernel time 1,028 against 493 (page faults and zeroing
  of fresh pages), `memmove` 363 against 200, `memset` 155 against 76, the hash 209 against 0. The launch decision itself (`Runtime::try_launch`, inclusive)
  is 0.5% of the samples, about 0.07 s for the whole run: **the decision is not what costs**. What copies and faults memory on each launch when a card is
  visible (the 8% of decode, about 4 ms a token here) was not found in the time there was; the callers of those `memmove` and page-fault samples are the next
  thing to read.

So for "a card must never make turbo slower than the host alone" the measured parts are: about 1.05 s on the first pass and 0.45 s outside it per process
(0.23 s of it the history hash; more device code decompressed), and 8 to 13% of decode at small hidden sizes, none of it from the product rule. The product
rule itself does not lose against the build without it in any decode row of section 4; where the card loses against the host alone it is this cost.

## 10. Against round 15 on the A10G

| | A10G rig, `r14-ergo-fold` + 0029 (round 15) | L40S rig, `r15-ergo-fold` (this round) |
| --- | ---: | ---: |
| hidden 4096 decode, turbo without 0029 | 1.879 tok/s | 7.333 tok/s |
| hidden 4096 decode, turbo with the card | 8.358 tok/s | 10.80 tok/s |
| gain of 0029 | 4.45x | 1.47x (1.34x against the host with no card) |
| hidden 4096 prefill of 256 tokens, without / with | 41.16 / 53.09 tok/s (1.29x) | 58.74 / 75.00 tok/s (1.28x) |
| warm 4096 x 1 x 4096 product on the card | 0.36 ms | 0.21 ms (0.23 in rotation) |

The two rigs differ in CPU as well (EPYC 7R32 against 7R13, both AVX2 only), so the columns are not an A/B; the A10G was not re-measured on the stacked tree
here (parts 4 and 7 have A10G rigs).

## 11. Not tested, and limits

- **No AVX-512 host.** Every host figure is AVX2. On an AVX-512 host the host's products are faster and the crossover moves up; by how much is not known.
- **The proxies are not Ergo.** No real Ergo weights; no MXFP4 experts on the card (part 7's subject); Ollama's own kernels are not sent to the card (part 4).
- **Patch 0036 (re-calibrating the card rule so that a card never loses) was not written.** The task came when about two hours of rig time were left, most
  of it already committed to the Ollama rounds and the proof. Done of it: the first look of section 9 (where the cost is not) and the measured rates of
  section 6. Not done: finding and removing the per-launch cost, the first-pass cost, measuring the host's rates at start-up or first use, the before/after
  of the three losing workloads (`bench_fp4` gemm, `moe_ergo` impl=cublas, mini-Ergo large prefill of 32 tokens); those three were not run on this rig at all.
- Ollama smollm2:1.7b has 3 rounds, not 5; llama3.2:3b-fp16 (downloaded) was not run; no long Ollama generation.
- hidden 16384 (in `configs.sh`) was not run. The largest model run holds 30.4 GiB on the 48 GB card.
- The anomaly check planned for the rotating 8192 x 1 x 8192 case (a logged run) was not made.
- The card's slow shapes (section 5) were measured, not explained.
- Where the first-pass cost and the decode cost of a visible card go is only partly known (section 9).
- One card, one process at a time. No run with two processes sharing the card, no multi-GPU.
- The crash fix was proved by counting (0 of 250) and by reading the cores, not by a tool such as TSan.
- `test_turbo_bf16`, `vgpucupti` and `vgpunccl` were not built on this rig.
- The cost-rule constants were not re-fitted.

## Files

- `turbo/patches/0035-env-slot.patch`, `turbo/files/include/vgpu/host_gpu_env.hpp`, `turbo/files/tests/unit/test_turbo_env_slot.cpp`.
- `scripts/r17/`: `configs.sh`, `mini.sh`, `bigcard_table.py` (mini-Ergo; `table.py` on its branch); `gemm_sweep.cpp`, `sweep.sh`, `sweep_table.py` (products); `r17_ollama.py`, `ollama.sh`;
  `diag.sh` (logged runs, start cost, mixed control); `unit.sh`; `crash_loop.sh`; `prove35.sh`; `chain1.sh`, `chain2.sh` (the order things were run in).
- `docs/ergo-bigcard-data/` (see its `README.md`).
