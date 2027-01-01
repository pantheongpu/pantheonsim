# The router: the faster route, chosen per program (round 27 part J, patch 0067)

> **Raw logs removed (2026-12-18, round 34 cleanup).** The `*.log`, `*.out` and `*.err` files this page cites were deleted from the repository; the tables' data (`.tsv`, `.jsonl`, `.csv`, `.json`, `.md`, proof `.diff`/`.counters` files) stays. The logs remain in git history at commit `d4c8350a6` (`git show d4c8350a6:<path>`, or `git checkout d4c8350a6 -- <dir>`).

Turbo mode with a host GPU. Rigs: NVIDIA L4 (sm_89, g6.4xlarge) and NVIDIA A10G (sm_86, g5.4xlarge), vCPUs 0-15 pinned, CUDA 13.0, Ollama 0.21.0.
Branch `r27-route` on `fc40461f` (`base`). `engine/` is untouched: new files in `turbo/files`, hunks on existing files in
`turbo/patches/0067-route.patch`. Data: `route-r27-data/`.

## Summary

- **What it does.** Turbo with a card has three routes for a launch: the card, the CPU host paths (host code with the simulator's bits), and
  the simulator. One router (`include/vgpu/host_gpu_r27_route.hpp`) now picks between three whole policies:
  - `default`: today's rules;
  - `card`: `VGPU_HOST_GPU_ALL=1`, card first;
  - `cpu`: nothing on the card.
  It also tries a per-key mix of them. It is on by default in turbo with a card.
- **How it chooses.** It measures each unit (a launch or a graph replay) while the program runs. A route table on disk
  (`~/.cache/pantheonsim/route/`) remembers what earlier runs of the same program measured.
  - A program's first run is today's default.
  - Its second and third runs try `card` and `cpu`, one whole run each.
  - After that, every run starts on the cheapest from its first launch, with no exploration.
  - A long program also explores during the run, within a budget of 3% of its time.
- **Measured result** (final A/B, both cards, 5 rounds; section 4). `warm` is the router on a trained table; "best" is the best of
  `default`, `all` and `host` on that row and metric.
  - **Within 5% of the best of `default` and `all` on every mini-Ergo table row (short decodes and p256), in whole-process time** (0.952x to 1.012x on both cards). The
    lowest are the p256 rows, which the whole-run price puts on the card. Per-phase tok/s can be further off where the card trades decode
    for prefill (section 4).
  - **Card-less turbo (`host`) is faster on every row under 10 s** (warm is 0.70x to 0.94x of `host` in whole-process time). That is the
    card's fixed start-up and exit cost, which the router does not price.
  - **Prefill: warm gets `all`'s gains.**

    | row | rig | warm | `all` | `default` |
    |---|---|---|---|---|
    | h8192 | L4 | 20.6 | 20.6 | 12.4 |
    | h8192 | A10G | 17.1 | 17.1 | 10.2 |
    | mini-B | L4 | 94.9 | 95.2 | 68.6 |
    | mini-B | A10G | 80.6 | 80.6 | 55.2 |
    | granite (Ollama) | L4 | 152.9 | 153.4 | 15.0 |

  - **Decode: warm keeps `default` where the card loses.** h2048: 24.7 against `all`'s 17.8 tok/s on the L4; 21.8 against 16.6 on the A10G.
  - **Not met:**
    - **Long decodes** (`--new 128`): warm 0.86x to 0.95x of the best on several rows. The gate on the card plus a switch to the steady
      policy costs more than it saves. `default` alone was within 5% on most (section 4, "Long rows").
    - **Library proxies:** under 128 launches, never priced. `all` or `host` win several; moe-cublas `host` is 0.112 against 0.173 s.
    - **smollm2:latest cold prefill:** 0.69x / 0.75x of `all`. A whole-run price diluted by a server's idle time gave a tie.
    - **Library rows:** bimodal with the router on (open).
    - **smollm2:135m on the A10G, cold router:** decode 26.9 against `default`'s 264 tok/s (open; the row part H's 0065 changes).
- **The cold-start prior was measured and switched off.** The brief's static-rate prior (choose the card for large shapes on a cold run) can
  only act once the first 64 launches are seen, after the memory is already placed. On the L4 it lost on every row where it fired: decode
  0.49x to 0.81x of `default`, prefill no gain (section 4). A cold run is therefore today's default, and the card for large shapes comes from
  the table from launch one. `VGPU_HOST_GPU_ROUTE_PRIOR_UNIT_S` turns the prior back on.
- **The per-key mix** (each kernel and shape class on its cheapest route) measured a near-tie: 0.991x and 0.997x of the best pure policy on
  h1024 and mini-B, long decodes. It is kept only when it measures 3% cheaper, so it never won adoption. The per-key table (estimate,
  labelled) puts the most a mix could win at 3% to 6% (section 5).
- **ALL x libs fold bug, fixed in 0067** (section 6). On `fc40461f`, h1024 with `--prompt 32` on the L4:
  - `VGPU_HOST_GPU_ALL=1` ran at 0.131 tok/s with a 19.9 s prefill;
  - `ALL=1 VGPU_HOST_GPU_LIBS=0` ran at 15.98 tok/s with a 1.23 s prefill.
  - With the fix, ALL=1 measures 19.6 tok/s on h1024 (final A/B).
  With ALL off, the fix is byte-for-byte `fc40461f`'s behaviour (`held_product_first` is false whenever ALL is off).
- **Error against the simulator** (section 7): no NaN and no crash on any row or variant, on both cards. Mini-Ergo ids are the simulator's on h1024 to h4096, mini-A and mini-B, with the
  card, `all` and the router; the logits error is 0.1% to 1.1% of the largest logit. h8192 differs from the 7th token with the card, as in
  round 26: a bf16 near-tie, which a native run on the card also flips. The Ollama texts are the same in every card variant and every round
  on both cards (granite, smollm2:latest and smollm2:135m), except one A10G cold-router granite round. The card-variant text differs from
  card-less turbo's in its later tokens, as `default`'s already did on `fc40461f`.
- **Simple mode and card-less turbo keep their bits.** `scripts/r27/prove.sh`, base against fin with the card hidden:
  `files=140 different=0` (section 8).
- **Tests.** `tests/unit/test_turbo_route_r27.cpp` (21 tests) is in the CI targets list and the `-R` regex of `turbo.yml`. Step 67 of
  `run_host_gpu_stub.sh` covers the switches and the route table (second run reads its record, a corrupt file is ignored, output unchanged).

## 1. Switches

| setting | effect |
|---|---|
| (default) | the router, on in turbo with a card |
| `VGPU_HOST_GPU_ROUTE=0` | today's rules, as `fc40461f` (plus the fold-bug fix, which changes nothing with ALL off) |
| `VGPU_HOST_GPU_ROUTE=default\|card\|cpu` | one policy, no exploration |
| `VGPU_HOST_GPU_ALL=0\|1` set either way, `VGPU_HOST_GPU_VERIFY`, exact mode | router off; each rule's own switch decides, as before |
| `VGPU_HOST_GPU_ROUTE_LOG=1` | the per-key table and every window at exit |
| `VGPU_HOST_GPU_ROUTE_DIR=<dir>\|off` | the route table's directory (default `$XDG_CACHE_HOME/pantheonsim/route`, else `~/.cache/pantheonsim/route`); `off` or `0`: no table |
| `VGPU_HOST_GPU_ROUTE_PRIOR_UNIT_S=<s>` | the cold prior: card from unit 64 when the first 64 units averaged this long (off by default) |
| `VGPU_HOST_GPU_ROUTE_GATE`, `_GATE_S`, `_WINDOW`, `_ABORT`, `_BUDGET`, `_MIX`, `_MIX_MARGIN`, `_PULL_GBS`, `_GATE_MAX_S` | tuning (header comments) |

Every summary prints `host_gpu_route:` (policy, units per route, exploration spent) and `host_gpu_route_table:`. The latter shows whether a
record was read, the runs, the gate's policy and its price per unit, the key's hash and whether it was found late.

## 2. Why a per-program policy: the decides tables

Base build (`fc40461f`), 5 alternating rounds. `all` here is ALL=1 + `VGPU_HOST_GPU_LIBS=0`, a stand-in for the fold fix on the base build;
`all_libs` is plain ALL=1 (Ollama only).

### L4

| workload | metric | default | all | host | all_libs | best |
|---|---|---:|---:|---:|---:|---:|
| bench_fp4-gemm | kernel_s | 0.042 (0.041 to 0.044) | 0.042 (0.042 to 0.042) | 0.042 (0.042 to 0.045) |  | all 0.042 |
| bench_fp4-gemv | kernel_s | 0.061 (0.06 to 0.062) | 0.061 (0.06 to 0.064) | 0.057 (0.056 to 0.058) |  | host 0.057 |
| fp4x-16 | kernel_s | 0.1926 (0.192 to 0.1956) | 0.1932 (0.1924 to 0.1947) | 0.1926 (0.1917 to 0.1933) |  | default 0.1926 |
| fp4x-4 | kernel_s | 0.08104 (0.08068 to 0.08155) | 0.0811 (0.08062 to 0.08133) | 0.08097 (0.08086 to 0.08116) |  | host 0.08097 |
| mini-A | prefill_tps | 58.75 (58.57 to 59.21) | 52.03 (51.67 to 52.15) | 59.29 (59.08 to 59.85) |  | host 59.29 |
| mini-A | decode_tps | 20.43 (20.32 to 20.73) | 18.99 (18.74 to 19.55) | 23.03 (22.89 to 23.57) |  | host 23.03 |
| mini-B | prefill_tps | 68.04 (67.79 to 68.53) | 96.93 (96.67 to 97.46) | 56.43 (56.41 to 56.52) |  | all 96.93 |
| mini-B | decode_tps | 9.35 (9.301 to 9.474) | 10.91 (10.79 to 10.97) | 10.26 (10.18 to 10.37) |  | all 10.91 |
| mini-h1024-decode | prefill_tps | 34.26 (34.1 to 34.31) | 26.09 (25.78 to 26.18) | 37.06 (36.91 to 37.08) |  | host 37.06 |
| mini-h1024-decode | decode_tps | 31.17 (30.59 to 32.31) | 19.84 (19.4 to 20.16) | 33.7 (33.05 to 34.84) |  | host 33.7 |
| mini-h1024-p256 | prefill_tps | 182.7 (162.7 to 184.2) | 155.4 (152.4 to 157.2) | 187.2 (181.3 to 189.8) |  | host 187.2 |
| mini-h1024-p256 | decode_tps | 17.03 (16.71 to 17.99) | 5.073 (4.899 to 5.189) | 18.79 (18.28 to 19.12) |  | host 18.79 |
| mini-h2048-decode | prefill_tps | 29.88 (29.63 to 29.98) | 25.36 (25.23 to 25.57) | 32.15 (32.07 to 32.3) |  | host 32.15 |
| mini-h2048-decode | decode_tps | 24.54 (24.13 to 24.88) | 17.93 (17.61 to 18.71) | 23.54 (23.41 to 24.11) |  | default 24.54 |
| mini-h2048-p256 | prefill_tps | 140.3 (136.9 to 140.6) | 139.7 (139.3 to 140) | 130 (128.2 to 131.4) |  | default 140.3 |
| mini-h2048-p256 | decode_tps | 13.1 (12.93 to 13.36) | 4.452 (4.432 to 4.508) | 13.63 (13.37 to 13.77) |  | host 13.63 |
| mini-h4096-decode | prefill_tps | 23.26 (23.11 to 23.32) | 24.22 (23.91 to 24.4) | 23.08 (22.91 to 23.2) |  | all 24.22 |
| mini-h4096-decode | decode_tps | 18.94 (18.88 to 19.26) | 16.46 (16.09 to 16.61) | 12.51 (12.4 to 12.72) |  | default 18.94 |
| mini-h4096-p256 | prefill_tps | 99.24 (92.17 to 99.34) | 91.09 (90.42 to 92.53) | 74.61 (73.8 to 76.67) |  | default 99.24 |
| mini-h4096-p256 | decode_tps | 10.57 (10.12 to 10.7) | 4.097 (4.01 to 4.193) | 8.287 (8.17 to 8.331) |  | default 10.57 |
| mini-h8192-decode | prefill_tps | 12.29 (11.96 to 12.35) | 20.97 (20.1 to 21.03) | 15.07 (12.16 to 15.12) |  | all 20.97 |
| mini-h8192-decode | decode_tps | 12.24 (11.98 to 12.41) | 12.3 (12.03 to 12.34) | 5.104 (4.754 to 5.208) |  | all 12.3 |
| mini-h8192-p256 | prefill_tps | 52.74 (51.17 to 52.77) | 38.36 (36.34 to 38.5) | 36.62 (34.91 to 36.79) |  | default 52.74 |
| mini-h8192-p256 | decode_tps | 6.997 (6.876 to 7.106) | 2.801 (2.546 to 2.895) | 3.981 (3.941 to 4.069) |  | default 6.997 |
| mini-larger | prefill_tps | 23.26 (23.16 to 23.31) | 24.3 (24.16 to 24.53) | 23.17 (22.93 to 23.2) |  | all 24.3 |
| mini-larger | decode_tps | 15.57 (15.23 to 15.61) | 13.84 (13.58 to 14.21) | 11.34 (11.21 to 11.47) |  | default 15.57 |
| moe-cublas-grouped | kernel_loop_s | 0.171 (0.1704 to 0.1727) | 0.1117 (0.1113 to 0.1124) | 0.1104 (0.1102 to 0.1111) |  | host 0.1104 |
| moe-cublas | kernel_loop_s | 0.1156 (0.1154 to 0.117) | 0.1135 (0.1132 to 0.1141) | 0.1132 (0.1129 to 0.1134) |  | host 0.1132 |
| swa-32768 | total_s | 0.1071 (0.107 to 0.1082) | 0.1065 (0.1061 to 0.1073) | 0.1385 (0.1379 to 0.1417) |  | all 0.1065 |
| swa-4096 | total_s | 0.0304 (0.0303 to 0.0305) | 0.0303 (0.0302 to 0.0304) | 0.0878 (0.0872 to 0.0881) |  | all 0.0303 |
| lib-batched_bf16 | median_ms | 0.5193 (0.5136 to 0.5356) | 3.423 (3.421 to 3.537) | 3.401 (3.398 to 3.406) |  | default 0.5193 |
| lib-batched_bf16 | total_ms | 516.1 (512.1 to 520.6) | 1378 (1376 to 1420) | 1367 (1364 to 1369) |  | default 516.1 |
| lib-gemm_bf16_256 | median_ms | 0.4561 (0.4522 to 0.4585) | 6.714 (6.709 to 6.746) | 38.24 (36.79 to 38.49) |  | default 0.4561 |
| lib-gemm_bf16_256 | total_ms | 593.9 (557.2 to 676.5) | 2874 (2864 to 2890) | 1.521e+04 (1.477e+04 to 1.545e+04) |  | default 593.9 |
| lib-gemm_bf16_32 | median_ms | 0.125 (0.123 to 0.8646) | 0.8691 (0.8684 to 0.8726) | 5.21 (5.189 to 5.244) |  | default 0.125 |
| lib-gemm_bf16_32 | total_ms | 393.6 (387.2 to 465.4) | 495.1 (491.6 to 499.2) | 2097 (2088 to 2111) |  | default 393.6 |
| lib-gemm_bf16_small | median_ms | 0.054 (0.0438 to 0.0637) | 0.039 (0.0387 to 0.0397) | 0.4271 (0.4268 to 0.4323) |  | all 0.039 |
| lib-gemm_bf16_small | total_ms | 174.5 (159.1 to 240.5) | 97.79 (95.6 to 102.6) | 173.4 (171.7 to 175.1) |  | all 97.79 |
| lib-gemm_f16_32 | median_ms | 0.1351 (0.1301 to 0.1378) | 0.8637 (0.8617 to 0.8639) | 5.508 (5.488 to 5.682) |  | default 0.1351 |
| lib-gemm_f16_32 | total_ms | 399.5 (395.6 to 409.1) | 490.6 (489.8 to 499.2) | 2214 (2210 to 2278) |  | default 399.5 |
| lib-gemv_bf16 | median_ms | 0.2075 (0.2048 to 0.2115) | 0.2032 (0.2018 to 0.21) | 0.2 (0.1953 to 0.2039) |  | host 0.2 |
| lib-gemv_bf16 | total_ms | 96.16 (92.67 to 98.32) | 99.53 (94.1 to 105.3) | 84.26 (82.59 to 85.79) |  | host 84.26 |
| lib-grouped_bf16 | median_ms | 0.3539 (0.3472 to 0.3585) | 0.3765 (0.3726 to 0.3876) | 4.435 (4.424 to 4.455) |  | default 0.3539 |
| lib-grouped_bf16 | total_ms | 429.2 (425 to 440.2) | 257.5 (255.8 to 275.8) | 1780 (1776 to 1788) |  | all 257.5 |
| lib-lt_bias_bf16 | median_ms | 0.1202 (0.1197 to 0.1277) | 2.305 (2.303 to 2.333) | 6.106 (5.959 to 6.19) |  | default 0.1202 |
| lib-lt_bias_bf16 | total_ms | 409.4 (341.9 to 411.9) | 1068 (1024 to 1082) | 2466 (2393 to 2665) |  | default 409.4 |
| lib-lt_gelu_f16 | median_ms | 0.1237 (0.1222 to 0.1245) | 6.993 (6.966 to 7.006) | 10.75 (10.72 to 10.88) |  | default 0.1237 |
| lib-lt_gelu_f16 | total_ms | 435.8 (425.1 to 437.9) | 2939 (2929 to 2949) | 4317 (4303 to 4369) |  | default 435.8 |
| lib-sbatched_bf16 | median_ms | 0.1332 (0.1322 to 0.134) | 3.435 (3.419 to 3.447) | 3.408 (3.401 to 3.414) |  | default 0.1332 |
| lib-sbatched_bf16 | total_ms | 403 (399.3 to 406.1) | 1381 (1375 to 1385) | 1368 (1366 to 1371) |  | default 403 |
| lib-sgemm_512 | median_ms | 0.2667 (0.2577 to 0.2922) | 1.404 (1.372 to 1.411) | 1.403 (1.382 to 1.461) |  | default 0.2667 |
| lib-sgemm_512 | total_ms | 316.6 (305 to 343.3) | 595.7 (581.6 to 597.1) | 566.8 (557.9 to 590.5) |  | default 316.6 |
| moe-cublas-32 | kernel_loop_s | 0.2648 (0.2577 to 0.2801) | 0.194 (0.1913 to 0.195) | 0.331 (0.318 to 0.3544) |  | all 0.194 |
| torch-bmm_bf16 | median_ms | 0.2171 (0.213 to 0.22) | 3.084 (3.041 to 3.111) | 3.089 (3.071 to 3.108) |  | default 0.2171 |
| torch-bmm_bf16 | total_ms | 380.2 (323.4 to 384.4) | 621.4 (612.8 to 626.5) | 622.2 (618.5 to 626.6) |  | default 380.2 |
| torch-linear_bf16_1 | median_ms | 0.3365 (0.3345 to 0.3398) | 0.3355 (0.3331 to 0.3426) | 0.3187 (0.3108 to 0.4538) |  | host 0.3187 |
| torch-linear_bf16_1 | total_ms | 71.81 (71.75 to 73.63) | 72.34 (71.49 to 74.79) | 70.53 (68.1 to 109.5) |  | host 70.53 |
| torch-linear_bf16_32 | median_ms | 0.9214 (0.9205 to 0.9261) | 0.9074 (0.9053 to 0.9086) | 5.428 (5.411 to 5.452) |  | all 0.9074 |
| torch-linear_bf16_32 | total_ms | 373.8 (307.7 to 379.5) | 201.6 (201.2 to 203) | 1100 (1094 to 1105) |  | all 201.6 |
| torch-linear_bias_bf16_32 | median_ms | 0.1874 (0.1858 to 0.1926) | 2.367 (2.362 to 2.371) | 6.425 (6.381 to 6.686) |  | default 0.1874 |
| torch-linear_bias_bf16_32 | total_ms | 361.4 (359.3 to 366.8) | 501.4 (498.9 to 523.7) | 1411 (1355 to 1429) |  | default 361.4 |
| torch-mm_f32 | median_ms | 1.666 (1.624 to 1.708) | 1.638 (1.595 to 1.643) | 1.597 (1.583 to 1.641) |  | host 1.597 |
| torch-mm_f32 | total_ms | 316.7 (311.3 to 322.6) | 333.6 (325.6 to 333.7) | 324.7 (322.3 to 333.6) |  | default 316.7 |
| torch-mm_tf32 | median_ms | 0.2891 (0.2873 to 0.29) | 1.752 (1.744 to 1.77) | 1.784 (1.758 to 1.794) |  | default 0.2891 |
| torch-mm_tf32 | total_ms | 269.1 (265.9 to 271.7) | 379.6 (372.8 to 391.4) | 388.5 (381.9 to 395.9) |  | default 269.1 |
| ollama-granite3.1-moe-1b | load_s | 3.73 (3.73 to 3.73) | 2.85 (2.85 to 2.85) |  | 3.02 (3.02 to 3.02) | all 2.85 |
| ollama-granite3.1-moe-1b | prefill_tps | 101 (101 to 101) | 155.1 (155.1 to 155.1) |  | 135 (135 to 135) | all 155.1 |
| ollama-granite3.1-moe-1b | decode_tps | 27.88 (27.88 to 27.88) | 26.95 (26.95 to 26.95) |  | 28.28 (28.28 to 28.28) | default 27.88 |
| ollama-granite3.1-moe-1b | prefill2_tps | 688.9 (688.9 to 688.9) | 1491 (1491 to 1491) |  | 827.1 (827.1 to 827.1) | all 1491 |
| ollama-granite3.1-moe-1b | decode2_tps | 231.1 (231.1 to 231.1) | 235.7 (235.7 to 235.7) |  | 233.4 (233.4 to 233.4) | all 235.7 |

### A10G

| workload | metric | default | all | host | all_libs | best |
|---|---|---:|---:|---:|---:|---:|
| bench_fp4-gemm | kernel_s | 0.056 (0.051 to 0.056) | 0.053 (0.05 to 0.059) | 0.056 (0.053 to 0.064) |  | all 0.053 |
| bench_fp4-gemv | kernel_s | 0.093 (0.085 to 0.101) | 0.09 (0.087 to 0.098) | 0.082 (0.079 to 0.092) |  | host 0.082 |
| fp4x-16 | kernel_s | 0.2692 (0.2672 to 0.2792) | 0.2718 (0.2689 to 0.2869) | 0.2697 (0.2686 to 0.2787) |  | default 0.2692 |
| fp4x-4 | kernel_s | 0.1125 (0.1114 to 0.13) | 0.1129 (0.1116 to 0.118) | 0.1118 (0.1116 to 0.1195) |  | host 0.1118 |
| mini-A | prefill_tps | 48.05 (47.88 to 48.15) | 43.22 (43.1 to 43.36) | 47.79 (47.69 to 47.91) |  | default 48.05 |
| mini-A | decode_tps | 17.4 (17.32 to 18) | 17.52 (17.46 to 17.7) | 19.69 (19.08 to 19.86) |  | host 19.69 |
| mini-B | prefill_tps | 55.12 (54.4 to 55.18) | 81.98 (81.82 to 82.15) | 43.37 (43.23 to 43.58) |  | all 81.98 |
| mini-B | decode_tps | 8.369 (8.239 to 8.635) | 10.08 (9.882 to 10.17) | 8.05 (8.027 to 8.149) |  | all 10.08 |
| mini-h1024-decode | prefill_tps | 28.19 (27.9 to 28.33) | 21.66 (21.52 to 21.81) | 29.84 (29.66 to 30.01) |  | host 29.84 |
| mini-h1024-decode | decode_tps | 27.02 (26.27 to 28.1) | 17.82 (17.59 to 18.1) | 27.74 (27.44 to 28.78) |  | host 27.74 |
| mini-h1024-p256 | prefill_tps | 154.3 (153.5 to 155) | 134 (133.3 to 134.3) | 154.5 (153.4 to 155.3) |  | host 154.5 |
| mini-h1024-p256 | decode_tps | 15.06 (14.43 to 15.15) | 4.526 (4.432 to 4.562) | 16.06 (15.58 to 16.23) |  | host 16.06 |
| mini-h2048-decode | prefill_tps | 24.74 (24.53 to 24.87) | 21.29 (21.02 to 21.35) | 26.03 (25.9 to 26.05) |  | host 26.03 |
| mini-h2048-decode | decode_tps | 21.93 (21.46 to 22.02) | 16.38 (16.14 to 16.95) | 19.86 (19.68 to 19.91) |  | default 21.93 |
| mini-h2048-p256 | prefill_tps | 116.5 (116.4 to 117) | 119 (117.3 to 119.7) | 103.7 (103.6 to 104.2) |  | all 119 |
| mini-h2048-p256 | decode_tps | 11.12 (11.03 to 11.3) | 3.94 (3.819 to 3.961) | 11.1 (10.87 to 11.16) |  | default 11.12 |
| mini-h4096-decode | prefill_tps | 19.04 (18.89 to 19.1) | 20.28 (20.18 to 20.32) | 17.82 (17.77 to 17.87) |  | all 20.28 |
| mini-h4096-decode | decode_tps | 16.95 (16.77 to 17.35) | 15.17 (15.1 to 15.74) | 10.13 (9.858 to 10.16) |  | default 16.95 |
| mini-h4096-p256 | prefill_tps | 79.38 (77.89 to 79.82) | 74.9 (73.93 to 75.17) | 56.25 (56.09 to 56.36) |  | default 79.38 |
| mini-h4096-p256 | decode_tps | 9.113 (8.955 to 9.364) | 3.628 (3.505 to 3.682) | 6.445 (6.37 to 6.543) |  | default 9.113 |
| mini-h8192-decode | prefill_tps | 10.01 (9.46 to 10.13) | 17.32 (17.17 to 17.37) | 10.7 (10.63 to 11.23) |  | all 17.32 |
| mini-h8192-decode | decode_tps | 11.77 (10.94 to 11.97) | 11.98 (11.59 to 12) | 4.254 (4.214 to 4.337) |  | all 11.98 |
| mini-h8192-p256 | prefill_tps | 42.39 (42.33 to 42.43) | 31.9 (31.68 to 31.99) | 28.48 (28.43 to 28.55) |  | default 42.39 |
| mini-h8192-p256 | decode_tps | 6.281 (6.055 to 6.32) | 2.522 (2.48 to 2.528) | 3.197 (3.192 to 3.207) |  | default 6.281 |
| mini-larger | prefill_tps | 19 (18.98 to 19.05) | 20.27 (20.07 to 20.47) | 17.75 (17.67 to 17.79) |  | all 20.27 |
| mini-larger | decode_tps | 13.36 (13.23 to 13.44) | 12.96 (12.45 to 12.97) | 9.042 (8.896 to 9.064) |  | default 13.36 |
| moe-cublas-grouped | kernel_loop_s | 0.1292 (0.1277 to 0.2592) | 0.1089 (0.1056 to 0.1143) | 0.1237 (0.1234 to 0.1245) |  | all 0.1089 |
| moe-cublas | kernel_loop_s | 0.2517 (0.2255 to 0.2632) | 0.1081 (0.1067 to 0.116) | 0.1283 (0.1274 to 0.1293) |  | all 0.1081 |
| swa-32768 | total_s | 0.0795 (0.0793 to 0.0798) | 0.0796 (0.0794 to 0.0797) | 0.1664 (0.166 to 0.1687) |  | default 0.0795 |
| swa-4096 | total_s | 0.0259 (0.0256 to 0.0259) | 0.0259 (0.0257 to 0.0262) | 0.113 (0.1114 to 0.116) |  | all 0.0259 |
| lib-batched_bf16 | median_ms | 0.616 (0.6137 to 0.6187) | 4.422 (4.419 to 4.432) | 4.405 (4.404 to 4.42) |  | default 0.616 |
| lib-batched_bf16 | total_ms | 581.6 (573.3 to 583) | 1778 (1774 to 1783) | 1770 (1767 to 1774) |  | default 581.6 |
| lib-gemm_bf16_256 | median_ms | 0.5647 (0.5578 to 0.5717) | 11.39 (11.38 to 11.39) | 44.64 (44.54 to 44.72) |  | default 0.5647 |
| lib-gemm_bf16_256 | total_ms | 1845 (809.2 to 2469) | 4723 (4720 to 4725) | 1.791e+04 (1.786e+04 to 1.794e+04) |  | default 1845 |
| lib-gemm_bf16_32 | median_ms | 0.1669 (0.1664 to 0.1713) | 1.494 (1.494 to 1.499) | 6.41 (6.386 to 6.429) |  | default 0.1669 |
| lib-gemm_bf16_32 | total_ms | 439.4 (427.9 to 512.7) | 741.4 (741.2 to 744) | 2578 (2569 to 2582) |  | default 439.4 |
| lib-gemm_bf16_small | median_ms | 0.0484 (0.0482 to 0.0637) | 0.0429 (0.0427 to 0.043) | 0.5157 (0.5152 to 0.5188) |  | all 0.0429 |
| lib-gemm_bf16_small | total_ms | 228.3 (225.3 to 305.9) | 153.9 (153.6 to 157.1) | 206.4 (205.5 to 207.6) |  | all 153.9 |
| lib-gemm_f16_32 | median_ms | 0.1674 (0.167 to 1.499) | 1.493 (1.491 to 1.495) | 6.636 (6.627 to 6.643) |  | default 0.1674 |
| lib-gemm_f16_32 | total_ms | 461.1 (442.8 to 561.3) | 744.5 (738.5 to 749.8) | 2666 (2661 to 2668) |  | default 461.1 |
| lib-gemv_bf16 | median_ms | 0.8504 (0.8489 to 0.8585) | 0.8483 (0.8433 to 0.8605) | 0.81 (0.8064 to 0.8121) |  | host 0.81 |
| lib-gemv_bf16 | total_ms | 344.3 (342.7 to 346.5) | 342.8 (341.3 to 346.7) | 326.5 (325.8 to 327.3) |  | host 326.5 |
| lib-grouped_bf16 | median_ms | 0.6554 (0.4703 to 0.6576) | 0.5265 (0.5232 to 0.5304) | 5.22 (5.188 to 5.255) |  | all 0.5265 |
| lib-grouped_bf16 | total_ms | 441.1 (425.4 to 497.2) | 316.8 (314.6 to 317.8) | 2101 (2088 to 2112) |  | all 316.8 |
| lib-lt_bias_bf16 | median_ms | 0.1676 (0.1672 to 0.1682) | 3.062 (3.059 to 3.071) | 7.047 (7.031 to 7.096) |  | default 0.1676 |
| lib-lt_bias_bf16 | total_ms | 449.2 (443.6 to 459.7) | 1366 (1365 to 1375) | 2830 (2824 to 2847) |  | default 449.2 |
| lib-lt_gelu_f16 | median_ms | 0.1697 (0.1685 to 0.172) | 8.5 (8.499 to 8.517) | 12.98 (12.95 to 12.99) |  | default 0.1697 |
| lib-lt_gelu_f16 | total_ms | 470.7 (467.7 to 476.9) | 3540 (3539 to 3551) | 5204 (5195 to 5206) |  | default 470.7 |
| lib-sbatched_bf16 | median_ms | 0.143 (0.1405 to 0.1438) | 4.425 (4.42 to 4.431) | 4.415 (4.407 to 4.421) |  | default 0.143 |
| lib-sbatched_bf16 | total_ms | 426.8 (422.6 to 437.8) | 1776 (1775 to 1779) | 1772 (1768 to 1775) |  | default 426.8 |
| lib-sgemm_512 | median_ms | 0.2657 (0.2644 to 0.2771) | 2.132 (2.114 to 2.153) | 2.115 (2.103 to 2.128) |  | default 0.2657 |
| lib-sgemm_512 | total_ms | 386.5 (378.9 to 388.7) | 889.5 (883.3 to 898.3) | 850.7 (846.3 to 854.8) |  | default 386.5 |
| moe-cublas-32 | kernel_loop_s | 0.2927 (0.2886 to 0.2975) | 0.1863 (0.1818 to 0.1893) | 0.3824 (0.3808 to 0.3872) |  | all 0.1863 |
| torch-bmm_bf16 | median_ms | 0.2152 (0.207 to 0.2241) | 3.88 (3.856 to 3.898) | 3.867 (3.847 to 3.931) |  | default 0.2152 |
| torch-bmm_bf16 | total_ms | 408 (404.4 to 409.7) | 782.3 (776.2 to 783.8) | 780.8 (774.3 to 791.4) |  | default 408 |
| torch-linear_bf16_1 | median_ms | 0.9321 (0.9302 to 0.9349) | 0.9302 (0.9199 to 0.9337) | 0.9183 (0.9148 to 0.9228) |  | host 0.9183 |
| torch-linear_bf16_1 | total_ms | 190.4 (189.2 to 191.3) | 189.3 (188.6 to 192.1) | 187.6 (186.9 to 187.9) |  | host 187.6 |
| torch-linear_bf16_32 | median_ms | 1.583 (1.581 to 1.585) | 1.559 (1.558 to 1.562) | 6.562 (6.532 to 6.648) |  | all 1.559 |
| torch-linear_bf16_32 | total_ms | 407.9 (406.5 to 413.8) | 331.1 (330.8 to 331.9) | 1322 (1317 to 1339) |  | all 331.1 |
| torch-linear_bias_bf16_32 | median_ms | 0.2326 (0.2319 to 0.239) | 3.128 (3.126 to 3.145) | 7.262 (7.243 to 7.307) |  | default 0.2326 |
| torch-linear_bias_bf16_32 | total_ms | 436.6 (434.2 to 439.7) | 649.4 (647.3 to 651.3) | 1463 (1458 to 1470) |  | default 436.6 |
| torch-mm_f32 | median_ms | 0.3049 (0.3011 to 0.3121) | 2.349 (2.342 to 2.38) | 2.359 (2.346 to 2.388) |  | default 0.3049 |
| torch-mm_f32 | total_ms | 342 (336.6 to 348.1) | 477.2 (476.5 to 483) | 477.3 (474.6 to 484.9) |  | default 342 |
| torch-mm_tf32 | median_ms | 0.2952 (0.2929 to 0.3432) | 2.51 (2.506 to 2.537) | 2.508 (2.486 to 2.524) |  | default 0.2952 |
| torch-mm_tf32 | total_ms | 337.5 (329 to 344) | 508.6 (506.8 to 511.9) | 507.1 (503.3 to 509.7) |  | default 337.5 |
| ollama-granite3.1-moe-1b | load_s | 4.6 (4.57 to 44.15) | 3.93 (3.93 to 3.94) | 10.11 (10.09 to 10.13) | 4.11 (4.1 to 4.13) | all 3.93 |
| ollama-granite3.1-moe-1b | prefill_tps | 82.31 (81.9 to 86.8) | 117.9 (117.8 to 118.5) | 14.87 (14.81 to 14.9) | 104.8 (104.6 to 106.1) | all 117.9 |
| ollama-granite3.1-moe-1b | decode_tps | 20.59 (1.173 to 21.93) | 20.57 (20.27 to 22.27) | 11.46 (11.4 to 11.49) | 20.25 (20.01 to 22.14) | default 20.59 |
| ollama-granite3.1-moe-1b | prefill2_tps | 552.7 (543.2 to 563.4) | 1207 (1142 to 1276) | 17.98 (17.93 to 18.02) | 648.4 (646.2 to 677.5) | all 1207 |
| ollama-granite3.1-moe-1b | decode2_tps | 241.7 (234.4 to 242.6) | 237.9 (227.5 to 243.9) | 11.6 (11.47 to 11.62) | 235.2 (234.6 to 244.4) | default 241.7 |
| ollama-smollm2-135m | load_s | 2.87 (2.85 to 3.45) | 2.44 (2.43 to 2.44) | 2.36 (2.35 to 2.37) | 3.56 (3.55 to 3.58) | host 2.36 |
| ollama-smollm2-135m | prefill_tps | 109.8 (109.6 to 110.6) | 153.7 (153.1 to 154.7) | 92.47 (92.18 to 93.19) | 61.24 (61.02 to 118.5) | all 153.7 |
| ollama-smollm2-135m | decode_tps | 24.39 (23.81 to 24.74) | 25 (24.86 to 25.5) | 13.12 (13.11 to 13.14) | 2.671 (2.641 to 26.22) | all 25 |
| ollama-smollm2-135m | prefill2_tps | 90.87 (90.33 to 91.86) | 4030 (3995 to 4053) | 135.7 (135.3 to 136.1) | 138 (92.89 to 139.7) | all 4030 |
| ollama-smollm2-135m | decode2_tps | 265.8 (253.8 to 268.3) | 300 (294.6 to 308.7) | 13.47 (13.41 to 13.5) | 2.968 (2.947 to 259.2) | all 300 |
| ollama-smollm2-latest | load_s | 4.4 (4.36 to 17.26) | 3.69 (3.66 to 3.72) | 8.64 (8.62 to 8.64) | 3.71 (3.7 to 3.72) | all 3.69 |
| ollama-smollm2-latest | prefill_tps | 68.56 (68.46 to 68.85) | 92.49 (92.1 to 92.59) | 7.164 (7.149 to 7.168) | 91.84 (91.58 to 92.55) | all 92.49 |
| ollama-smollm2-latest | decode_tps | 23.46 (1.07 to 25.29) | 23.97 (23.12 to 25.17) | 5.898 (5.871 to 5.915) | 24.05 (23.94 to 25.37) | all 23.97 |
| ollama-smollm2-latest | prefill2_tps | 3779 (3718 to 3811) | 3808 (3722 to 3824) | 7.99 (7.975 to 8.004) | 3792 (3755 to 3820) | all 3808 |
| ollama-smollm2-latest | decode2_tps | 187.5 (184.5 to 189.9) | 189.4 (187.5 to 191.1) | 5.88 (5.873 to 5.912) | 186.8 (185.5 to 191.3) | all 189.4 |


No variant is best on every row:

| winner | rows |
|---|---|
| `all` | the large mini-Ergo prefills (h8192, mini-B), the Ollama prefills, swa |
| `default` | the mini-Ergo decodes from h2048 up, and the cuBLAS products of the library proxies |
| `host` | the small rows, moe-cublas (its host products), fp4 gemv |

So the router chooses per program.

It chooses a policy, not a route per launch. A kernel that is cheaper on the CPU alone still pulls the card's results back before it and
pushes its own after it when its neighbours are on the card. So trying one launch on the other side pays those copies and never finds the
cheaper state.

## 3. Design

Header comment of `host_gpu_r27_route.hpp` in full. In short:

### Units and cost

- **Unit:** one launch, or one CUDA graph replay.
- **Cost of a unit:** the time from its start to the next unit's start: push, launch or host path or simulator, the pulls a host read makes,
  the program's own work.
- **Queue waits:** a wait for the card's queue is shared out over the launches it waited for.
- **Keys:** kernel name hash, plus a shape class (log2 of grid blocks, block threads, log2 of argument bytes).

### Within a run

- **Gate:** the first 2000 units and 2 s (a model's warm-up and prefill) run on the run's starting policy.
- **Explore:** after the gate, A-B-A rounds:
  - a reference window of the incumbent;
  - each challenger (cpu first);
  - the incumbent again.
- **Fair comparison:**
  - A challenger is scored only on the keys the reference window ran, covering at least 90% of the incumbent's recent time weight.
  - A window that is clearly losing (1.3x) ends early.
- **Budget:** what the challengers cost over the incumbent's price stays under 3% of the program's time so far, plus 5 ms. A move of the
  memory estimated over the budget waits. The estimate is card-only bytes at a static 6 GB/s, doubled.
- **Exploit:** the incumbent runs, with re-checks at doubling intervals.
- **Mix:** tried after the pure policies. A key leaves the mix's base only for a route at least 10% cheaper for it, and never moves to the
  card unless the base is the card.

### Across runs: the route table

`host_gpu_r27_route_table.hpp`.

- **Files:** one file per (simulated profile, driver version line, card model line, build id). The file name is a hash of those.
- **Records:** one record per program.
- **Program key:**
  - the command line, minus `--port` values (a server's runner gets a new port each time);
  - plus the data files the process holds open or mapped: files of at least 16 MB, not `.so`, `/dev`, `/proc`, `/sys`, `/tmp`, `/run`, not
    deleted, each with its size.
- **Why data files are in the key:** Ollama's runner command line is `ollama runner --ollama-engine --port N` for every model. Without the
  files, granite, smollm2:latest and smollm2:135m would share one record.
  - The files are read when the runtime starts.
  - If none was open then, they are read again at unit 64; a record found then is used from that unit.
  - Measured on the A10G, one table, models in turn (granite, smollm2:latest, smollm2:135m, granite): three records, and granite's second
    run read its own (runs=2).
  - In the final A/B, each rig's Ollama table holds exactly three records, one per model.
  - A Python script run with other arguments (another prompt or batch size) is another program and starts cold.
- **What is stored: a hash, never a path or argument.** The table holds the key's 64-bit FNV-1a hash and numbers only. The summary prints the
  same hash (`key=`). Kernel names appear only in the `VGPU_HOST_GPU_ROUTE_LOG` table. The unit test
  `the_program_key_is_its_command_line_without_the_port_and_its_data_files` writes a record for a program whose command line and data file
  name a user, a script and a prompt, and checks that the table text holds none of them.
- **Record contents:**
  - per policy: the number of priced runs and the price per unit;
  - the steady incumbent the last exploring run settled on;
  - the runs.
- **How a run uses its record:**
  1. A program with no record runs today's default.
  2. A program whose runs never get past the gate (no steady policy) tries `card` and then `cpu` for one whole run each. Each run is priced
     per unit from unit 64 to its last unit. Then every run takes the cheapest, `default` unless another is cheaper by 3%.
     - A policy that wins the prefill and loses the decode after it is judged by the sum, as the program runs both.
  3. A program that learned a steady policy prices only the gate, then switches to the steady policy at the gate's end. It does not explore;
     re-checks come 8x further apart.
- **Safety:**
  - The file is versioned (`pantheonsim-route 2`).
  - It is written to a temporary file and renamed, after re-reading and merging other runs' records.
  - It is ignored whole if any line does not parse or holds an out-of-range or non-finite value.
  - It is advice: a policy only changes which rules are asked. Every launch still passes the card's own eligibility checks (fit, refusals),
    so a record cannot send a launch the card cannot run.

## 4. Final A/B

Both rigs ran `scripts/r27/final.sh` with nothing else running: vCPUs 0-15 pinned, 5 alternating rounds per row (`scripts/r18/ab.py`). The
L4 ran from 23:12Z to 01:50Z, the A10G from 23:12Z to 02:34Z. They are separate machines, so the passes ran at the same time.

**Variants** (`scripts/r27/vars-final.sh`):

| variant | what it runs |
|---|---|
| `route` | the router cold: no table, `VGPU_HOST_GPU_ROUTE_DIR=off`, so every run is a first run |
| `warm` | the router on a table trained by three runs of each row first |
| `warm_again` | the same as `warm`: the A/A control |
| `default` | today's rules, `VGPU_HOST_GPU_ROUTE=0` |
| `all` | `VGPU_HOST_GPU_ALL=1` with the fold fix |
| `host` | turbo without the card |

**Rows:**

- **Simulated profiles:** mini-Ergo simulates `nvidia/l40s`, Ollama `nvidia/a10g`, the library proxies `nvidia/l4`, moe and swa
  `nvidia/h100`, the fp4 rows `nvidia/rtx5090`.
- **Long rows:** `--new 128`, mini-B `--new 64`.
- **Ollama:** the three models in turn, sharing one table, after the driver's ComputeCache was warmed by one run of every variant.

**Raw data and full tables:** `route-r27-data/final-l4/` and `final-a10g/`. `TABLE-warm.md` has every variant with lowest and highest, plus
the A/A column; `TABLE-route-cold.md` has the cold router. In the table below, "best" is the best median of `default`, `all` and `host`.
Ratios above 1.00x are faster than best. `wall_s` is the whole process.

**A/A control** (`warm_again` against `warm`, library proxies aside):

- L4: 0.99x to 1.01x on every row.
- A10G: 0.96x to 1.06x, with two exceptions:
  - mini-A prefill, 0.88x: bimodal at 42 or 48 tok/s in every router variant and in `all`;
  - moe-cublas, 0.84x: bimodal, as on the L4 in the first pass.

| workload | metric | L4 warm | L4 best | L4 warm/best | L4 cold/best | A10G warm | A10G best | A10G warm/best | A10G cold/best |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bench_fp4-gemm | wall_s | 0.166 | host 0.164 | 0.99x | 0.99x | 0.189 | default 0.184 | 0.97x | 0.97x |
| bench_fp4-gemm | kernel_s | 0.042 | default 0.041 | 0.98x | 1.00x | 0.057 | default 0.052 | 0.91x | 0.90x |
| bench_fp4-gemv | wall_s | 0.474 | host 0.471 | 0.99x | 1.00x | 0.571 | host 0.572 | 1.00x | 0.87x |
| bench_fp4-gemv | kernel_s | 0.057 | host 0.056 | 0.98x | 0.98x | 0.079 | host 0.084 | 1.06x | 0.92x |
| fp4x-16 | wall_s | 0.557 | host 0.482 | 0.87x | 0.86x | 0.684 | host 0.606 | 0.89x | 0.88x |
| fp4x-16 | kernel_s | 0.1917 | all 0.1906 | 0.99x | 1.00x | 0.2691 | all 0.27 | 1.00x | 0.99x |
| fp4x-4 | wall_s | 0.445 | host 0.37 | 0.83x | 0.83x | 0.526 | host 0.453 | 0.86x | 0.84x |
| fp4x-4 | kernel_s | 0.08059 | host 0.08061 | 1.00x | 1.00x | 0.1139 | all 0.1124 | 0.99x | 0.99x |
| mini-A | wall_s | 3.789 | host 3.493 | 0.92x | 0.92x | 4.662 | host 4.36 | 0.94x | 0.94x |
| mini-A | prefill_tps | 59.18 | host 59.34 | 1.00x | 0.99x | 48.37 | default 48.2 | 1.00x | 1.00x |
| mini-A | decode_tps | 20.39 | host 23.48 | 0.87x | 0.87x | 17.36 | host 19.33 | 0.90x | 0.91x |
| mini-B | wall_s | 5.227 | all 5.229 | 1.00x | 0.89x | 7.05 | all 6.935 | 0.98x | 0.87x |
| mini-B | prefill_tps | 94.94 | all 95.2 | 1.00x | 0.72x | 80.59 | all 80.59 | 1.00x | 0.68x |
| mini-B | decode_tps | 10.76 | all 11.07 | 0.97x | 0.86x | 9.854 | all 9.938 | 0.99x | 0.84x |
| mini-h1024-decode | wall_s | 3.535 | host 3.257 | 0.92x | 0.92x | 4.524 | host 4.252 | 0.94x | 0.93x |
| mini-h1024-decode | prefill_tps | 34.31 | host 37.25 | 0.92x | 0.92x | 28.27 | host 29.94 | 0.94x | 0.94x |
| mini-h1024-decode | decode_tps | 31.65 | host 33.99 | 0.93x | 0.93x | 26.38 | host 28.51 | 0.93x | 0.91x |
| mini-h1024-p256 | wall_s | 3.584 | host 3.328 | 0.93x | 0.93x | 4.621 | host 4.39 | 0.95x | 0.95x |
| mini-h1024-p256 | prefill_tps | 188.7 | host 196.2 | 0.96x | 0.97x | 154.6 | host 154.9 | 1.00x | 1.00x |
| mini-h1024-p256 | decode_tps | 18.06 | host 19.62 | 0.92x | 0.93x | 15.03 | host 16.1 | 0.93x | 0.93x |
| mini-h2048-decode | wall_s | 5.088 | host 4.736 | 0.93x | 0.93x | 6.93 | host 6.834 | 0.99x | 0.99x |
| mini-h2048-decode | prefill_tps | 29.92 | host 32.38 | 0.92x | 0.93x | 24.81 | host 26 | 0.95x | 0.95x |
| mini-h2048-decode | decode_tps | 24.66 | default 24.72 | 1.00x | 1.00x | 21.81 | default 22.15 | 0.98x | 0.99x |
| mini-h2048-p256 | wall_s | 5.496 | host 5.126 | 0.93x | 0.96x | 7.556 | host 7.218 | 0.96x | 0.99x |
| mini-h2048-p256 | prefill_tps | 153.6 | all 153.9 | 1.00x | 0.93x | 129.2 | all 129.4 | 1.00x | 0.90x |
| mini-h2048-p256 | decode_tps | 7.155 | host 14.12 | 0.51x | 0.97x | 6.183 | host 11.14 | 0.55x | 1.00x |
| mini-h4096-decode | wall_s | 10.68 | default 10.7 | 1.00x | 1.00x | 16.41 | default 16.1 | 0.98x | 1.00x |
| mini-h4096-decode | prefill_tps | 23.35 | all 23.6 | 0.99x | 0.99x | 19.84 | all 19.84 | 1.00x | 0.96x |
| mini-h4096-decode | decode_tps | 19.1 | default 19.2 | 0.99x | 1.01x | 15.03 | default 17.01 | 0.88x | 1.01x |
| mini-h4096-p256 | wall_s | 11.79 | default 11.22 | 0.95x | 1.00x | 17.58 | default 16.97 | 0.97x | 1.00x |
| mini-h4096-p256 | prefill_tps | 97.03 | default 100.5 | 0.97x | 0.99x | 78.62 | default 79.66 | 0.99x | 1.00x |
| mini-h4096-p256 | decode_tps | 6.388 | default 10.84 | 0.59x | 1.00x | 5.644 | default 9.14 | 0.62x | 0.99x |
| mini-h8192-decode | wall_s | 44.26 | all 44.15 | 1.00x | 0.99x | 60.9 | all 60.84 | 1.00x | 0.99x |
| mini-h8192-decode | prefill_tps | 20.59 | all 20.64 | 1.00x | 0.60x | 17.09 | all 17.05 | 1.00x | 0.60x |
| mini-h8192-decode | decode_tps | 12.28 | default 12.61 | 0.97x | 0.99x | 11.95 | default 12.06 | 0.99x | 0.98x |
| mini-h8192-p256 | wall_s | 45.74 | default 45.51 | 0.99x | 1.00x | 66.04 | default 63.18 | 0.96x | 1.00x |
| mini-h8192-p256 | prefill_tps | 53.11 | default 53.23 | 1.00x | 1.00x | 33.08 | default 42.67 | 0.78x | 1.00x |
| mini-h8192-p256 | decode_tps | 7.14 | default 7.224 | 0.99x | 0.99x | 4.286 | default 6.32 | 0.68x | 0.96x |
| mini-larger | wall_s | 10.17 | host 9.816 | 0.97x | 0.98x | 15.78 | host 15.39 | 0.98x | 1.00x |
| mini-larger | prefill_tps | 23.7 | all 23.71 | 1.00x | 0.98x | 19.89 | all 19.93 | 1.00x | 0.96x |
| mini-larger | decode_tps | 13.9 | default 15.52 | 0.90x | 1.00x | 12.45 | default 13.52 | 0.92x | 0.99x |
| moe-cublas-grouped | wall_s | 1.596 | host 1.424 | 0.89x | 0.89x | 1.671 | host 1.479 | 0.89x | 0.94x |
| moe-cublas-grouped | kernel_loop_s | 0.1704 | host 0.1091 | 0.64x | 0.64x | 0.1899 | all 0.1089 | 0.57x | 0.85x |
| moe-cublas | wall_s | 1.603 | host 1.437 | 0.90x | 0.89x | 1.958 | host 1.477 | 0.75x | 0.76x |
| moe-cublas | kernel_loop_s | 0.1733 | host 0.1121 | 0.65x | 0.64x | 0.23 | all 0.1142 | 0.50x | 0.43x |
| swa-32768 | wall_s | 0.883 | host 0.795 | 0.90x | 0.90x | 0.974 | host 0.957 | 0.98x | 0.98x |
| swa-32768 | total_s | 0.1083 | all 0.1069 | 0.99x | 0.99x | 0.0797 | default 0.0796 | 1.00x | 1.00x |
| swa-4096 | wall_s | 0.282 | host 0.197 | 0.70x | 0.70x | 0.286 | host 0.244 | 0.85x | 0.85x |
| swa-4096 | total_s | 0.0302 | default 0.0303 | 1.00x | 1.00x | 0.026 | all 0.026 | 1.00x | 1.00x |
| lib-batched_bf16 | wall_s | 0.641 | all 0.639 | 1.00x | 0.99x | 0.761 | all 0.709 | 0.93x | 0.99x |
| lib-batched_bf16 | median_ms | 0.5209 | all 0.5188 | 1.00x | 0.99x | 0.6087 | all 0.6039 | 0.99x | 1.00x |
| lib-batched_bf16 | total_ms | 515.9 | default 513.2 | 0.99x | 0.99x | 571.3 | all 568.8 | 1.00x | 0.99x |
| lib-gemm_bf16_256 | wall_s | 0.813 | default 0.828 | 1.02x | 1.00x | 3.081 | default 1.141 | 0.37x | 0.33x |
| lib-gemm_bf16_256 | median_ms | 0.4599 | all 0.4549 | 0.99x | 0.99x | 11.39 | default 0.5517 | 0.05x | 0.05x |
| lib-gemm_bf16_256 | total_ms | 621 | default 630.7 | 1.02x | 1.01x | 2864 | default 924.9 | 0.32x | 0.28x |
| lib-gemm_bf16_32 | wall_s | 0.579 | all 0.577 | 1.00x | 1.00x | 0.787 | all 0.637 | 0.81x | 0.96x |
| lib-gemm_bf16_32 | median_ms | 0.1231 | all 0.1229 | 1.00x | 1.00x | 1.504 | all 0.167 | 0.11x | 0.99x |
| lib-gemm_bf16_32 | total_ms | 385.9 | default 388.2 | 1.01x | 1.01x | 578.7 | all 429.7 | 0.74x | 0.94x |
| lib-gemm_bf16_small | wall_s | 0.476 | host 0.182 | 0.38x | 0.39x | 0.521 | host 0.219 | 0.42x | 0.42x |
| lib-gemm_bf16_small | median_ms | 0.0463 | default 0.055 | 1.19x | 1.03x | 0.0483 | all 0.0483 | 1.00x | 1.00x |
| lib-gemm_bf16_small | total_ms | 225.5 | host 170.1 | 0.75x | 0.60x | 226.2 | host 205.9 | 0.91x | 0.89x |
| lib-gemm_f16_32 | wall_s | 0.716 | all 0.724 | 1.01x | 1.01x | 0.823 | default 0.811 | 0.99x | 0.97x |
| lib-gemm_f16_32 | median_ms | 0.1337 | default 0.1351 | 1.01x | 0.98x | 0.1671 | default 0.1669 | 1.00x | 1.00x |
| lib-gemm_f16_32 | total_ms | 401.3 | default 398.4 | 0.99x | 0.99x | 454.2 | default 445.2 | 0.98x | 0.98x |
| lib-gemv_bf16 | wall_s | 0.291 | host 0.153 | 0.53x | 0.53x | 0.498 | host 0.404 | 0.81x | 0.81x |
| lib-gemv_bf16 | median_ms | 0.2152 | host 0.1998 | 0.93x | 0.97x | 0.8507 | host 0.8116 | 0.95x | 0.96x |
| lib-gemv_bf16 | total_ms | 99.41 | host 83.8 | 0.84x | 0.85x | 343.6 | host 327.5 | 0.95x | 0.95x |
| lib-grouped_bf16 | wall_s | 0.604 | default 0.598 | 0.99x | 0.99x | 0.687 | default 0.682 | 0.99x | 0.99x |
| lib-grouped_bf16 | median_ms | 0.3577 | default 0.3505 | 0.98x | 0.98x | 0.4679 | default 0.4693 | 1.00x | 1.00x |
| lib-grouped_bf16 | total_ms | 427.9 | default 426.3 | 1.00x | 0.99x | 498.4 | all 472.5 | 0.95x | 0.93x |
| lib-lt_bias_bf16 | wall_s | 0.596 | default 0.596 | 1.00x | 0.99x | 0.656 | default 0.654 | 1.00x | 0.99x |
| lib-lt_bias_bf16 | median_ms | 0.1192 | all 0.1196 | 1.00x | 0.99x | 0.1681 | all 0.1676 | 1.00x | 1.00x |
| lib-lt_bias_bf16 | total_ms | 404.2 | default 406 | 1.00x | 0.99x | 446.6 | all 445.5 | 1.00x | 0.99x |
| lib-lt_gelu_f16 | wall_s | 0.747 | default 0.745 | 1.00x | 0.99x | 0.833 | default 0.83 | 1.00x | 1.00x |
| lib-lt_gelu_f16 | median_ms | 0.123 | default 0.1228 | 1.00x | 0.99x | 0.1697 | all 0.1692 | 1.00x | 1.00x |
| lib-lt_gelu_f16 | total_ms | 423.8 | default 425.4 | 1.00x | 0.99x | 465.6 | default 462.2 | 0.99x | 1.00x |
| lib-sbatched_bf16 | wall_s | 0.519 | all 0.519 | 1.00x | 0.99x | 0.563 | default 0.563 | 1.00x | 1.00x |
| lib-sbatched_bf16 | median_ms | 0.1319 | default 0.1318 | 1.00x | 1.00x | 0.1406 | default 0.1402 | 1.00x | 0.99x |
| lib-sbatched_bf16 | total_ms | 391.7 | default 391.6 | 1.00x | 0.99x | 421.1 | default 418.3 | 0.99x | 0.99x |
| lib-sgemm_512 | wall_s | 0.462 | default 0.461 | 1.00x | 0.99x | 0.503 | all 0.504 | 1.00x | 1.00x |
| lib-sgemm_512 | median_ms | 0.2556 | all 0.2522 | 0.99x | 0.99x | 0.2658 | all 0.2645 | 1.00x | 1.00x |
| lib-sgemm_512 | total_ms | 348 | all 350.2 | 1.01x | 1.00x | 381.9 | all 379.7 | 0.99x | 1.00x |
| moe-cublas-32 | wall_s | 17.95 | host 17.51 | 0.98x | 0.98x | 16.31 | all 15.94 | 0.98x | 0.97x |
| moe-cublas-32 | kernel_loop_s | 0.2588 | all 0.2568 | 0.99x | 0.99x | 0.2922 | all 0.1819 | 0.62x | 0.62x |
| torch-bmm_bf16 | wall_s | 1.966 | all 1.889 | 0.96x | 0.96x | 2.29 | all 2.181 | 0.95x | 0.96x |
| torch-bmm_bf16 | median_ms | 0.2172 | all 0.1993 | 0.92x | 0.92x | 0.2074 | all 0.2099 | 1.01x | 0.99x |
| torch-bmm_bf16 | total_ms | 377.2 | all 242.1 | 0.64x | 0.64x | 405.9 | all 267.3 | 0.66x | 0.66x |
| torch-linear_bf16_1 | wall_s | 1.645 | host 1.628 | 0.99x | 0.99x | 2.075 | host 2.043 | 0.98x | 0.99x |
| torch-linear_bf16_1 | median_ms | 0.2809 | host 0.2788 | 0.99x | 1.00x | 0.9311 | host 0.9141 | 0.98x | 0.98x |
| torch-linear_bf16_1 | total_ms | 59.96 | host 59.45 | 0.99x | 0.99x | 190.5 | host 186.7 | 0.98x | 0.98x |
| torch-linear_bf16_32 | wall_s | 2.071 | all 1.987 | 0.96x | 0.96x | 2.423 | all 2.319 | 0.96x | 0.95x |
| torch-linear_bf16_32 | median_ms | 0.9202 | all 0.919 | 1.00x | 1.00x | 1.583 | all 0.2372 | 0.15x | 0.15x |
| torch-linear_bf16_32 | total_ms | 367.5 | all 224.6 | 0.61x | 0.61x | 406 | all 264.3 | 0.65x | 0.65x |
| torch-linear_bias_bf16_32 | wall_s | 2.108 | all 2.002 | 0.95x | 0.95x | 2.467 | all 2.345 | 0.95x | 0.96x |
| torch-linear_bias_bf16_32 | median_ms | 0.1859 | default 0.1854 | 1.00x | 1.00x | 0.2331 | all 0.2313 | 0.99x | 0.99x |
| torch-linear_bias_bf16_32 | total_ms | 402 | all 247.3 | 0.62x | 0.61x | 434.5 | all 279.2 | 0.64x | 0.64x |
| torch-mm_f32 | wall_s | 1.854 | host 1.751 | 0.94x | 0.94x | 2.145 | all 2.017 | 0.94x | 0.94x |
| torch-mm_f32 | median_ms | 1.607 | all 0.2866 | 0.18x | 0.18x | 0.3046 | all 0.2989 | 0.98x | 0.98x |
| torch-mm_f32 | total_ms | 311 | all 183 | 0.59x | 0.59x | 341.3 | all 198.2 | 0.58x | 0.58x |
| torch-mm_tf32 | wall_s | 1.843 | all 1.744 | 0.95x | 0.95x | 2.14 | all 2.027 | 0.95x | 0.95x |
| torch-mm_tf32 | median_ms | 1.658 | all 0.2658 | 0.16x | 0.16x | 0.2995 | all 0.2877 | 0.96x | 0.96x |
| torch-mm_tf32 | total_ms | 298.6 | all 169.7 | 0.57x | 0.56x | 333.9 | all 194.7 | 0.58x | 0.58x |
| ollama-granite3.1-moe-1b | load_s | 3.14 | all 3.14 | 1.00x | 0.84x | 3.96 | all 3.96 | 1.00x | 0.87x |
| ollama-granite3.1-moe-1b | prefill_tps | 153.9 | all 153.4 | 1.00x | 0.66x | 117.8 | all 117.5 | 1.00x | 0.74x |
| ollama-granite3.1-moe-1b | decode_tps | 26.66 | all 28.18 | 0.95x | 1.01x | 20.57 | default 20.41 | 1.01x | 1.00x |
| ollama-granite3.1-moe-1b | prefill2_tps | 1543 | all 1458 | 1.06x | 0.48x | 1193 | all 1231 | 0.97x | 0.47x |
| ollama-granite3.1-moe-1b | decode2_tps | 236 | default 234.4 | 1.01x | 0.99x | 230.5 | all 238.7 | 0.97x | 0.99x |
| ollama-smollm2-135m | load_s | 1.87 | host 1.82 | 0.97x | 0.82x | 2.45 | host 2.36 | 0.96x | 0.83x |
| ollama-smollm2-135m | prefill_tps | 199.4 | all 199.2 | 1.00x | 0.69x | 153.9 | all 153.9 | 1.00x | 0.71x |
| ollama-smollm2-135m | decode_tps | 33.17 | all 32.73 | 1.01x | 0.12x | 24.44 | all 26.04 | 0.94x | 0.97x |
| ollama-smollm2-135m | prefill2_tps | 3842 | all 3934 | 0.98x | 0.03x | 3958 | all 3999 | 0.99x | 0.02x |
| ollama-smollm2-135m | decode2_tps | 308.4 | all 309.2 | 1.00x | 0.02x | 308.1 | all 301.2 | 1.02x | 0.09x |
| ollama-smollm2-latest | load_s | 3.64 | all 2.97 | 0.82x | 0.81x | 4.39 | all 3.7 | 0.84x | 0.84x |
| ollama-smollm2-latest | prefill_tps | 83.25 | all 119.9 | 0.69x | 0.69x | 69.09 | all 92.1 | 0.75x | 0.75x |
| ollama-smollm2-latest | decode_tps | 28.84 | all 28.79 | 1.00x | 1.00x | 24.29 | all 24.45 | 0.99x | 0.98x |
| ollama-smollm2-latest | prefill2_tps | 3896 | all 3972 | 0.98x | 0.99x | 3767 | all 3829 | 0.98x | 0.99x |
| ollama-smollm2-latest | decode2_tps | 125 | default 125.3 | 1.00x | 1.00x | 189.6 | all 191.4 | 0.99x | 0.99x |


### What the table shows

1. **Large prefills: warm gets `all`'s prefill.**

   | row | rig | warm prefill | `all` | `default` |
   |---|---|---|---|---|
   | h8192 | L4 | 20.6 | 20.6 | 12.4 |
   | h8192 | A10G | 17.1 | 17.1 | 10.2 |
   | mini-B | L4 | 94.9 | 95.2 | 68.6 |
   | mini-B | A10G | 80.6 | 80.6 | 55.2 |
   | granite | L4 | 152.9 | 153.4 | 15.0 |

   Granite is the Ollama first prefill; its `default` is 15.0 because the Ollama rows on `fc40461f` run the libraries' rules. The cold
   router (`route`) is today's default on these rows. The card is learned by the third run: two trials, then the cheapest.
2. **Decode where the card loses: warm stays on `default`.** h2048 decode: L4 24.7 against `all`'s 17.8; A10G 21.8 against 16.6.

3. **Whole-run choice and phase tok/s disagree on the p256 rows** (prefill 256, two decode tokens), on both cards and with h4096 on the A10G:
   - warm runs on the card;
   - it wins prefill (L4 h2048 153.6 against 143.8 tok/s);
   - it loses the two decode tokens (7.2 against 13.7).

   The router prices whole runs, and the card's whole run measured cheaper per unit, past the 3% margin. Whole-process time says otherwise:
   - warm 0.96x to 0.95x of `default`, by 0.1 to 0.5 s;
   - the price starts at unit 64 and ends at the last unit, so it misses the program's exit (the card's last pulls and context teardown).

   This is the known gap of the whole-run price.
4. **Card-less turbo (`host`) is faster in whole-process time on every row under 10 s** (0.70x to 0.94x).
   - This is the fixed cost of a card being present: driver library load, context creation and teardown, about 0.1 to 0.3 s per process.
   - It is outside the units the router prices, and `cpu` with a card present still pays part of it.
   - The router cannot choose "no card" for a process that has already started its driver; that choice belongs to the user
     (`VGPU_ENTERPRISE_NVIDIA_DEV`, or plain turbo).
   - The per-phase tok/s gaps to `host` on mini-A and h1024 (0.87x to 0.93x) are the same kind: `cpu` measured within 3% of `default` there,
     so the router keeps `default`.
5. **Programs under 128 launches are never priced.** These are the library proxies (`lib-*`, `torch-*`, `moe-cublas*`): mostly cuBLAS calls,
   with 0 to 50 launches. They keep today's default, and `all` or `host` win some of them:
   - torch linear on the A10G: `all` 0.237 ms against 1.58 ms;
   - moe-cublas: `host` 0.112 s against 0.173 s.

   A table entry for library calls (pricing them as units) is the follow-up.
6. **Library rows are bimodal with the router on (open).** On the A10G, `lib-gemm_bf16_256` median per call was 0.55 ms or 11.4 ms. Rounds
   at 11.4 ms by variant:

   | variant | rounds at 11.4 ms |
   |---|---|
   | `route` | 3 of 5 |
   | `warm` | 3 of 5 |
   | `warm_again` | 1 of 5 |
   | `all` | 2 of 5 |
   | `default` | 0 of 5 |

   - The router's summary says `units=0`, so no router policy was involved.
   - The libraries' measured rule (0061) settles on the slow side in those runs. Its first-call sample is timing-dependent, and something in
     0067's library hunk shifts it.
   - It was not root-caused in time, so it stays an open finding. `VGPU_HOST_GPU_ROUTE=0` avoids it.
   - The L4 shows it on fewer rows.
7. **Ollama:**
   - granite and smollm2:135m: warm is within 0.94x to 1.06x of the best on every metric.
   - smollm2:latest: warm stayed on `default`, losing the cold prefill against `all` (L4 83.7 against 119.9 tok/s; A10G 0.75x) and load
     time (0.82x).
   - Its record shows `default` 693 us per unit against `card` 695: a tie.
   - A server's runner spends most of its life idle between requests, and that idle time is spread over the units as if it were work. This
     dilutes the prefill difference. Pricing a server's units without its idle gaps is the follow-up.
8. **Cold (`route`, no table) against `default`:**
   - L4: 0.96x to 1.08x on every mini-Ergo and Ollama row.
   - A10G: 0.96x to 1.04x, with one exception, smollm2:135m:
     - warm decode (`decode2`): 26.9 tok/s against `default`'s 264;
     - warm prefill: 91 against 91, the same.
   - With the trained table that row is 308 (1.02x of `all`).
   - Not root-caused: this is the row part H's 0065 spread fix changes most (5.0 to 306 tok/s), on a base where the spread measures the
     reserved window instead of live memory.

### Long rows (decode `--new 128`, mini-B `--new 64`): not met

These rows ran last, 11:25Z to 12:03Z on 2026-12-11. The first pass's long stage wrote nothing (`final.sh` did not make its directory), so
this is a separate run with the same method: 3 training runs, then 5 alternating rounds. Tables: `final-*/TABLE-long.md`.

**L4**

| workload | metric | route | warm | warm_again | default | all | host | best | warm/best | warm_again/warm |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mini-B-long | wall_s | 11.85 (11.77 to 11.87) | 11.07 (11.01 to 11.74) | 11.12 (11.08 to 11.81) | 11.32 (11.23 to 11.35) | 9.963 (9.859 to 10.07) | 11.07 (10.99 to 11.13) | all 9.963 | 0.90x | 1.00x |
| mini-B-long | prefill_tps | 67.88 (67.64 to 68.12) | 94.5 (94.25 to 94.57) | 94.72 (94.17 to 95.19) | 68.32 (67.9 to 68.54) | 94.35 (93.78 to 95.16) | 56.47 (55.97 to 56.68) | all 94.35 | 1.00x | 1.00x |
| mini-B-long | decode_tps | 9.541 (9.508 to 9.638) | 10.04 (9.073 to 10.12) | 9.963 (8.985 to 10.01) | 10.32 (10.21 to 10.43) | 11.72 (11.52 to 11.91) | 10.83 (10.7 to 10.97) | all 11.72 | 0.86x | 0.99x |
| mini-h1024-long | wall_s | 7.054 (7.024 to 7.074) | 7.105 (7.066 to 7.161) | 7.084 (6.951 to 7.144) | 6.706 (6.695 to 6.715) | 9.53 (9.394 to 9.554) | 6.245 (6.21 to 6.279) | host 6.245 | 0.88x | 1.00x |
| mini-h1024-long | prefill_tps | 34.26 (34.24 to 34.38) | 34.25 (33.95 to 34.42) | 34.27 (34.17 to 34.37) | 34.22 (34.13 to 34.29) | 25.32 (25.23 to 25.48) | 37.15 (37.09 to 37.27) | host 37.15 | 0.92x | 1.00x |
| mini-h1024-long | decode_tps | 32.35 (32.23 to 32.49) | 31.91 (31.48 to 32.35) | 32.16 (31.76 to 33.14) | 35.02 (34.82 to 35.13) | 20.88 (20.83 to 21.38) | 37 (36.51 to 37.33) | host 37 | 0.86x | 1.01x |
| mini-h2048-long | wall_s | 9.334 (9.291 to 9.394) | 9.314 (9.252 to 9.337) | 9.314 (9.266 to 9.407) | 9.222 (9.186 to 9.286) | 11.38 (11.22 to 11.54) | 9.12 (9.096 to 9.159) | host 9.12 | 0.98x | 1.00x |
| mini-h2048-long | prefill_tps | 29.83 (29.77 to 29.88) | 29.82 (29.65 to 29.88) | 29.85 (29.73 to 29.93) | 29.66 (29.32 to 30.28) | 24.8 (24.66 to 24.88) | 32.16 (32.1 to 32.27) | host 32.16 | 0.93x | 1.00x |
| mini-h2048-long | decode_tps | 26.35 (25.98 to 26.58) | 26.46 (26.37 to 26.86) | 26.39 (26.02 to 26.67) | 27.01 (26.61 to 27.19) | 18.99 (18.59 to 19.41) | 25.4 (25.29 to 25.6) | default 27.01 | 0.98x | 1.00x |
| mini-h4096-long | wall_s | 15.88 (15.81 to 15.97) | 17.4 (17.34 to 17.52) | 17.38 (17.21 to 17.45) | 15.84 (15.82 to 15.89) | 17.28 (17.15 to 17.48) | 19.48 (19.24 to 19.57) | default 15.84 | 0.91x | 1.00x |
| mini-h4096-long | prefill_tps | 23.17 (22.98 to 23.24) | 23.51 (23.4 to 23.61) | 23.52 (23.45 to 23.72) | 23.24 (23.14 to 23.29) | 23.55 (23.44 to 23.68) | 23.05 (22.92 to 23.12) | all 23.55 | 1.00x | 1.00x |
| mini-h4096-long | decode_tps | 21.41 (21.12 to 21.62) | 17.83 (17.71 to 17.95) | 17.99 (17.74 to 18.25) | 21.51 (21.28 to 21.59) | 17.42 (16.89 to 17.74) | 12.84 (12.7 to 13.16) | default 21.51 | 0.83x | 1.01x |

**A10G**

| workload | metric | route | warm | warm_again | default | all | host | best | warm/best | warm_again/warm |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mini-B-long | wall_s | 14.76 (14.46 to 14.9) | 14.07 (13.83 to 14.91) | 14.69 (13.95 to 14.8) | 14.11 (13.88 to 14.23) | 12.23 (12.03 to 12.28) | 14.75 (14.59 to 15.03) | all 12.23 | 0.87x | 0.96x |
| mini-B-long | prefill_tps | 55.08 (54.94 to 55.41) | 80.54 (79.85 to 80.72) | 80.12 (79.69 to 80.67) | 55.19 (55.09 to 55.41) | 80.84 (80.03 to 81.02) | 43.42 (43.39 to 43.57) | all 80.84 | 1.00x | 0.99x |
| mini-B-long | decode_tps | 8.525 (8.409 to 8.611) | 7.986 (7.613 to 8.56) | 7.759 (7.694 to 8.645) | 9.121 (9.027 to 9.275) | 10.81 (10.72 to 11.2) | 8.547 (8.433 to 8.71) | all 10.81 | 0.74x | 0.97x |
| mini-h1024-long | wall_s | 8.745 (8.651 to 8.828) | 8.681 (8.626 to 8.72) | 8.774 (8.525 to 8.822) | 8.447 (8.292 to 8.505) | 10.97 (10.87 to 11.14) | 7.897 (7.786 to 7.968) | host 7.897 | 0.91x | 0.99x |
| mini-h1024-long | prefill_tps | 28.21 (28.01 to 28.43) | 28.32 (28.22 to 28.39) | 28.22 (28.18 to 28.31) | 28.13 (28.01 to 28.21) | 21.38 (21.27 to 21.39) | 30.02 (29.84 to 30.16) | host 30.02 | 0.94x | 1.00x |
| mini-h1024-long | decode_tps | 26.71 (26.56 to 27.46) | 27.53 (26.81 to 27.65) | 26.87 (26.66 to 28.21) | 28.62 (28.21 to 29.14) | 19.42 (18.84 to 19.67) | 30.45 (30.05 to 31.25) | host 30.45 | 0.90x | 0.98x |
| mini-h2048-long | wall_s | 12.17 (11.44 to 12.39) | 12.08 (11.55 to 12.46) | 12.06 (11.57 to 12.32) | 11.45 (11.4 to 11.58) | 13.76 (13.7 to 13.97) | 12.17 (11.93 to 12.43) | default 11.45 | 0.95x | 1.00x |
| mini-h2048-long | prefill_tps | 24.78 (24.62 to 24.85) | 24.87 (24.71 to 24.94) | 24.8 (24.75 to 24.9) | 24.86 (24.82 to 24.92) | 20.97 (20.88 to 21.06) | 26.07 (26.02 to 26.08) | host 26.07 | 0.95x | 1.00x |
| mini-h2048-long | decode_tps | 22.25 (21.71 to 24.29) | 22.34 (21.36 to 23.89) | 21.74 (21.14 to 23.73) | 24.26 (24.11 to 24.37) | 18.19 (17.7 to 18.36) | 20.62 (20.29 to 20.9) | default 24.26 | 0.92x | 0.97x |
| mini-h4096-long | wall_s | 22 (20.58 to 22.25) | 23.44 (23.3 to 23.6) | 23.74 (23.35 to 23.98) | 21.83 (21.78 to 21.95) | 23.02 (21.9 to 23.71) | 27.22 (26.06 to 27.65) | default 21.83 | 0.93x | 0.99x |
| mini-h4096-long | prefill_tps | 19.09 (18.95 to 19.15) | 19.93 (19.76 to 19.98) | 19.9 (19.73 to 19.99) | 19.12 (18.95 to 19.17) | 19.91 (19.8 to 19.94) | 17.77 (17.72 to 17.8) | all 19.91 | 1.00x | 1.00x |
| mini-h4096-long | decode_tps | 18.82 (18.47 to 19) | 16.32 (16.11 to 16.51) | 16.18 (16.11 to 16.61) | 19.32 (18.98 to 19.52) | 16.32 (16.01 to 16.78) | 10.2 (10.05 to 10.37) | default 19.32 | 0.84x | 0.99x |

On long rows warm is 0.86x to 0.95x of the best in whole-process time on several rows, on both cards. `default` alone would have been within
5% on most of them. Per row (from the `host_gpu_route:` lines in `final-*/long/*.jsonl`):

- **h4096-long.**
  - These runs learn a steady policy, so the gate is priced on its own. The card's gate is cheaper per unit (L4 336 against default's
    not-priced cold gate), so the gate runs on the card.
  - The gate is 2000 units and then 2 s. On the card that is the prefill plus about 40,000 decode launches. After it, the switch to the
    steady `default` moves the memory back.
  - Decode is 17.8 against `default`'s 21.5 tok/s. Whole-process time is 0.91x (L4) and 0.93x (A10G).
- **mini-B-long.**
  - L4: the cold run's exploration settled on `cpu`. `card` (`all`, 11.7 decode) was not adopted, because its window costs a move the
    budget did not cover, so it was never tried in-run. Result 0.90x.
  - A10G: the steady is `default` with a card gate. Result 0.87x of `all`.
- **h1024-long.** `host` (card-less) is best (0.88x / 0.91x). The router's `cpu` is the right side, but it pays the card's fixed cost (see 4
  above). `default` is 0.94x / 0.97x.

**What would fix it** (not done in this round):
- price the gate together with what follows it under the same policy (a whole-run price for programs that learned a steady policy too);
- end the gate at the prefill's end rather than after 2 s more;
- let a challenger whose move did not fit the budget be tried in a later run, from the start, as the trials are.

### The cold prior, measured and switched off

The first final pass (`route-r27-data/final-v1-l4/`, the same rows, 5 rounds) had the brief's static-rate prior on, at 25 ms. The prior
switched to the card at unit 64 when the first 64 units averaged at least that long. Cold router against `default`, decode tok/s:

| row | cold router | `default` |
|---|---|---|
| h2048 | 12.6 | 25.0 |
| h4096 | 12.1 | 19.3 |
| h8192 | 9.2 | 12.4 |
| mini-B | 7.7 | 9.5 |
| larger | 10.6 | 15.6 |

Prefill on those rows did not gain either; h8192 measured 12.2 against 12.3. By unit 64 the model's weights are already placed in the
simulator, and the card then pulls them launch by launch. So a cold run is today's default. The card for large shapes comes from the second
run (a trial) and from the third run on (the table), from launch one.

### Learning, run by run

L4, one route table, five runs of each row in order (`scripts/r27/seq.sh`, `route-r27-data/learn-l4/`, single runs, prefill/decode tok/s):

```
h2048 run1 prefill_tps=29.70 decode_tps=24.184 gate=default gate_us=60.12 
h2048 run2 prefill_tps=24.66 decode_tps=17.365 gate=card gate_us=74.56 
h2048 run3 prefill_tps=31.87 decode_tps=22.879 gate=cpu gate_us=61.38 
h2048 run4 prefill_tps=29.81 decode_tps=24.474 gate=default gate_us=59.52 
h2048 run5 prefill_tps=29.81 decode_tps=24.710 gate=default gate_us=59.17 
h4096 run1 prefill_tps=23.09 decode_tps=19.115 gate=default gate_us=81.38 
h4096 run2 prefill_tps=23.72 decode_tps=16.509 gate=card gate_us=78.43 
h4096 run3 prefill_tps=22.89 decode_tps=12.511 gate=cpu gate_us=107.96 
h4096 run4 prefill_tps=23.60 decode_tps=16.166 gate=card gate_us=79.77 
h4096 run5 prefill_tps=23.11 decode_tps=19.020 gate=default gate_us=81.50 
h8192 run1 prefill_tps=12.28 decode_tps=12.435 gate=default gate_us=157.19 
h8192 run2 prefill_tps=20.59 decode_tps=12.351 gate=card gate_us=101.59 
h8192 run3 prefill_tps=14.93 decode_tps=5.149 gate=cpu gate_us=230.29 
h8192 run4 prefill_tps=20.44 decode_tps=12.457 gate=card gate_us=101.32 
h8192 run5 prefill_tps=20.42 decode_tps=12.285 gate=card gate_us=102.19 
B run1 prefill_tps=67.65 decode_tps=9.420 gate=default gate_us=125.36 
B run2 prefill_tps=94.42 decode_tps=10.798 gate=card gate_us=78.43 
B run3 prefill_tps=56.51 decode_tps=9.616 gate=cpu gate_us=149.73 
B run4 prefill_tps=93.74 decode_tps=10.786 gate=card gate_us=78.59 
B run5 prefill_tps=94.43 decode_tps=10.859 gate=card gate_us=78.00 
P2048 run1 prefill_tps=139.16 decode_tps=13.586 gate=default gate_us=290.13 
P2048 run2 prefill_tps=151.63 decode_tps=7.135 gate=card gate_us=225.46 
P2048 run3 prefill_tps=133.48 decode_tps=13.999 gate=cpu gate_us=327.51 
P2048 run4 prefill_tps=151.24 decode_tps=6.996 gate=card gate_us=226.53 
P2048 run5 prefill_tps=151.75 decode_tps=6.974 gate=card gate_us=226.96 
P4096 run1 prefill_tps=99.79 decode_tps=10.591 gate=default gate_us=435.33 
P4096 run2 prefill_tps=96.14 decode_tps=6.610 gate=card gate_us=368.69 
P4096 run3 prefill_tps=76.24 decode_tps=8.523 gate=cpu gate_us=599.81 
P4096 run4 prefill_tps=95.96 decode_tps=6.543 gate=card gate_us=369.98 
P4096 run5 prefill_tps=95.79 decode_tps=6.424 gate=card gate_us=372.06
```

- Run 1 is cold (default). Runs 2 and 3 are the card and cpu trials, each one whole run. Runs 4 and 5 take the cheapest.
- The trials are what learning costs: up to 0.70x decode on h2048 in run 2.

### A10G h2048: is warm still trialling or flipping?

No. The records (`route-r27-data/final-a10g/table/mini-h2048-decode.jsonl`, the `host_gpu_route_table:` lines) show:

- Training run 1: default. Runs 2 and 3: the card and cpu trials, at 16.8 and 18.8 tok/s.
- Every timed warm and warm_again run (runs 6 to 15): `gate=default` at 68.4 to 70.1 us per unit. Decode 21.2 to 22.0 tok/s, against
  `default`'s 21.5 to 22.3.

The choice did not flip. The decode range is the program's own noise, the same as `default`'s.

Where policies are near-tied at the 3% margin, the choice does flip from run to run. In the learning sequence above, h4096 on the L4:

| run | choice | price per unit | decode tok/s |
|---|---|---|---|
| 4 | card | 79.8 us | 16.2 |
| 5 | default | 81.5 us | 19.0 |

The two prices are near the edge (card 78.4 to 79.8 us, default 81.4 us), and the card's running price crosses it. On the A10G, warm h4096
decode is 15.0 against `default`'s 17.0 with a 1.04x A/A, the same tie. Holding a choice until a challenger wins by the margin twice is the
follow-up.

A wider warm range, as part P saw, is what a table that is still in its trial runs gives:
- the card trial: 16.5 tok/s, as `all`;
- the cpu trial: about 19 tok/s, as `host`.

Three training runs complete the trials only when the first run is a priced default run; ab.py's warm-up round counts as one. If part P's
timed runs 4 to 6 were reading a table whose trials were not complete, some of them were still trials. Their `host_gpu_route_table:` lines
(`gate=` per run) would show it.

### mini-B output under `default` (ROUTE=0)

`default` gave four different output hashes in five rounds on the A10G (`c6a6...`, `96e3...`, `934d...`, `138b...`), while warm/`all`
(`55b6...` every round) and `host` were stable. Under today's rules, which launches reach the card is decided by measured times:
- the size policy's cost test;
- the rent rules;
- the libraries' sampled rule.

So run to run a different set of products runs on the card (bf16 with fp32 accumulation, in another order) or on the host path, and the
logits round differently. With ALL=1 every launch goes to the card, and with `host` none does, so those runs are deterministic.


## 5. The per-key mix

The mix is tried after the three pure policies when a long run explores, and adopted only when it measures 3% cheaper than the incumbent. On
the L4, long decodes (`route-r27-data/keytable-l4/`, `VGPU_HOST_GPU_ROUTE_LOG=1`, one run each, an earlier build of this branch):

- h1024 `--new 256`: score_mix 0.998 against cpu's 1.000 (incumbent cpu, decode 32.9 tok/s).
- mini-B `--new 256`: score_mix 0.991 against cpu's 1.000 (incumbent cpu, decode 10.0 tok/s).

Both are a near-tie under the 3% margin, so the incumbent was kept. The per-key table of h1024 (first rows; the columns are units, the
incumbent's route, launches per route, then us per unit for default/card/cpu/mix):

```
host_gpu_route_key: units route launches(default/card/cpu) us_per_unit(default/card/cpu/mix) name
host_gpu_route_key: 49344 cpu 13997/0/35347 19.5/0.0/19.7/19.8 _ZN14at_cuda_detail3cub6detail6select23DeviceSelectSweepKern g0 b128
host_gpu_route_key: 49344 cpu 13999/0/35345 24.7/0.0/25.0/24.6 _ZN2at6native29vectorized_elementwise_kernelILi4ENS0_13AUnar g0 b128
host_gpu_route_key: 49344 cpu 13998/0/35346 9.1/0.0/9.1/9.0 _ZN14at_cuda_detail3cub6detail6reduce28DeviceReduceSingleTil g0 b256
host_gpu_route_key: 49344 cpu 13998/0/35346 2.9/0.0/2.9/2.8 _ZN14at_cuda_detail3cub6detail4scan23DeviceCompactInitKernel g0 b128
host_gpu_route_key: 9513 cpu 2699/1/6813 112.8/0.0/112.2/114.3 _ZN2at6native29vectorized_elementwise_kernelILi4ENS0_13Binar g0 b128
host_gpu_route_key: 7208 cpu 2051/1/5156 80.8/0.0/72.8/74.3 _ZN2at6native29vectorized_elementwise_kernelILi4EZZZNS0_62_G g0 b128
host_gpu_route_key: 6414 cpu 1810/1/4603 71.7/0.0/62.3/61.1 _ZN2at6native24index_elementwise_kernelILi128ELi4EZNS0_16gpu g1 b128
host_gpu_route_key: 6216 cpu 1796/0/4420 26.9/0.0/26.9/27.1 _ZN2at6native43_GLOBAL__N__a7e516da_10_Nonzero_cu_cba1aaa013 g0 b256
host_gpu_route_key: 6216 cpu 1796/1/4419 20.8/0.0/19.4/19.4 _ZN2at6native24index_elementwise_kernelILi128ELi4EZNS0_16gpu g0 b128
host_gpu_route_key: 6158 cpu 1738/1/4419 74.5/0.0/71.9/74.4 _ZN2at6native34_scatter_gather_elementwise_kernelILi128ELi8E g0 b128
host_gpu_route_key: 6158 cpu 1738/1/4419 19.4/0.0/18.6/18.2 _ZN2at6native18elementwise_kernelILi128ELi4EZNS0_22gpu_kerne g1 b128
host_gpu_route_key: 3460 cpu 1155/0/2305 83.9/0.0/24.1/22.7 _ZN2at6native29vectorized_elementwise_kernelILi4EZNS0_25bflo g0 b128
host_gpu_route_key: 2817 cpu 808/0/2009 17.1/0.0/17.1/17.8 _ZN2at6native27unrolled_elementwise_kernelIZZZNS0_23direct_c g1 b128
host_gpu_route_key: 2816 cpu 790/0/2026 35.9/0.0/33.3/31.8 _ZN2at6native29vectorized_elementwise_kernelILi4ENS0_15CUDAF g0 b128
host_gpu_route_key: 2313 cpu 656/0/1657 29.1/0.0/29.8/27.7 _ZN2at6native29vectorized_elementwise_kernelILi4EZZZNS0_17rs g0 b128
```

Most of the time is in small PyTorch elementwise, index and cub kernels, where `default` and `cpu` cost the same within noise. A few keys are
cheaper on cpu (bf16 conversion: 83.9 against 24.1 us; RangeFactories 53.7 against 27.7 us). None is cheaper on the card, because a card
launch from the host's side costs more than these kernels do.

Estimate from that table (not a measurement): each key on its cheapest route saves 3% to 6% over the best pure policy, before the cost of
moving memory between keys on different sides. The measured mix (0.991, 0.998) found less. So the router keeps the pure policy, and the mix
stays as a candidate that wins only where it measures 3% cheaper.

## 6. The ALL x libs fold bug

On `fc40461f` (round 26's fold), `VGPU_HOST_GPU_ALL=1` was about 120x slower on mini-Ergo. L4, h1024 `--prompt 32`:

| run | decode | prefill |
|---|---|---|
| default | 31.8 tok/s | |
| ALL=1 | 0.131 tok/s | 19.9 s |
| ALL=1 + `VGPU_HOST_GPU_LIBS=0` | 15.98 tok/s | 1.23 s |

`BATCH=0`, `HOME_FAST=0` and `STEADY=0` each left ALL=1 at 0.13 tok/s.

There were two causes:

1. `Runtime::Impl::lib_call` (`host_gpu_r26_libs_members.inc`) ran `settle()` + `reset_for_simulator()` whenever the card held anything. Under
   ALL the card holds the memory nearly always, so every cuBLAS call pulled all live memory back. Round 26 had removed the same pull from
   `card_gemm` with `gemm_card_held`.
2. `Runtime::card_gemm` stepped aside whenever the libraries took the product, so 0060's held path never ran while the libraries were on.

The fix in 0067 is `held_product_first(all_on, mode_off, card_only_count)`. When ALL is on and the card holds memory:
- `lib_call` refuses;
- `card_gemm` does not step aside, so the product takes `gemm_card_held`.

With ALL off `held_product_first` is false, and every path is `fc40461f`'s. It is pinned by
`the_held_product_goes_first_only_card_first_with_memory_on_the_card`.

After the fix (L4, final A/B, `all` = ALL=1 with the fix):
- h1024 decode: 19.6 tok/s;
- mini-B: 95.2 prefill / 11.1 decode;
- h8192 prefill: 20.6 against default's 12.4.

0067 also restores 0060's steady path after a simulator phase. It had stayed off while keep entries with nothing kept remained, which made a
card window after a simulator window 3x slower (`steady_keeps`, `host_gpu_r26_all_members.inc`). The ALL=1 card/simulator ping-pong that part
H saw on mini-Ergo is not present with the fix: ALL=1 runs every mini-Ergo launch on the card.

## 7. Error against the simulator

`scripts/r27/verify.sh`: one run per row and variant with `--dump` (the last logits) and the ids, against `host` (turbo, card hidden).

| variant | what runs |
|---|---|
| `route` | cold router |
| `warm` | the third run on a fresh table |
| `card` | `VGPU_HOST_GPU_ROUTE=card` |
| `all` | ALL=1 |

`max_abs_over_scale` is the worst absolute logit error over the largest absolute logit of the simulator's run.

**Every row on both cards: no NaN, no crash, the texts and ids as listed.** Logits error, ids and NaN by row:

| rig | row | variant | ids same | first id diff | NaN | max abs | over scale | bit-identical |
|---|---|---|---|---|---|---:|---:|---|
| L4 | h1024 | route | True | None | False | 0.01562 | 0.006536 | False |
| L4 | h1024 | warm | True | None | False | 0 | 0 | True |
| L4 | h1024 | card | True | None | False | 0.01562 | 0.006536 | False |
| L4 | h1024 | all | True | None | False | 0.01562 | 0.006536 | False |
| L4 | h2048 | route | True | None | False | 0.01855 | 0.005472 | False |
| L4 | h2048 | warm | True | None | False | 0 | 0 | True |
| L4 | h2048 | card | True | None | False | 0.02344 | 0.006912 | False |
| L4 | h2048 | all | True | None | False | 0.02344 | 0.006912 | False |
| L4 | h4096 | route | True | None | False | 0.04688 | 0.009375 | False |
| L4 | h4096 | warm | True | None | False | 0 | 0 | True |
| L4 | h4096 | card | True | None | False | 0.05078 | 0.01016 | False |
| L4 | h4096 | all | True | None | False | 0.05078 | 0.01016 | False |
| L4 | h8192 | route | False | 9 | False | 9.969 | 1.47 | False |
| L4 | h8192 | warm | True | None | False | 0 | 0 | True |
| L4 | h8192 | card | False | 7 | False | 9.406 | 1.387 | False |
| L4 | h8192 | all | False | 7 | False | 9.406 | 1.387 | False |
| L4 | A | route | True | None | False | 0.001465 | 0.0009074 | False |
| L4 | A | warm | True | None | False | 0 | 0 | True |
| L4 | A | card | True | None | False | 0.001709 | 0.001059 | False |
| L4 | A | all | True | None | False | 0.001709 | 0.001059 | False |
| L4 | B | route | True | None | False | 0.003418 | 0.001509 | False |
| L4 | B | warm | True | None | False | 0 | 0 | True |
| L4 | B | card | True | None | False | 0.00293 | 0.001293 | False |
| L4 | B | all | True | None | False | 0.00293 | 0.001293 | False |
| A10G | h1024 | route | True | None | False | 0.01562 | 0.006536 | False |
| A10G | h1024 | warm | True | None | False | 0 | 0 | True |
| A10G | h1024 | card | True | None | False | 0.01562 | 0.006536 | False |
| A10G | h1024 | all | True | None | False | 0.01562 | 0.006536 | False |
| A10G | h2048 | route | False | 2 | False | 1.748 | 0.5154 | False |
| A10G | h2048 | warm | True | None | False | 0 | 0 | True |
| A10G | h2048 | card | True | None | False | 0.02344 | 0.006912 | False |
| A10G | h2048 | all | True | None | False | 0.02344 | 0.006912 | False |
| A10G | h4096 | route | True | None | False | 0.05469 | 0.01094 | False |
| A10G | h4096 | warm | True | None | False | 0 | 0 | True |
| A10G | h4096 | card | True | None | False | 0.05078 | 0.01016 | False |
| A10G | h4096 | all | True | None | False | 0.05078 | 0.01016 | False |
| A10G | h8192 | route | False | 14 | False | 10.88 | 1.604 | False |
| A10G | h8192 | warm | True | None | False | 0 | 0 | True |
| A10G | h8192 | card | False | 7 | False | 9.406 | 1.387 | False |
| A10G | h8192 | all | False | 7 | False | 9.406 | 1.387 | False |
| A10G | A | route | True | None | False | 0.002014 | 0.001248 | False |
| A10G | A | warm | True | None | False | 0 | 0 | True |
| A10G | A | card | True | None | False | 0.001709 | 0.001059 | False |
| A10G | A | all | True | None | False | 0.001709 | 0.001059 | False |
| A10G | B | route | True | None | False | 0.00293 | 0.001293 | False |
| A10G | B | warm | True | None | False | 0 | 0 | True |
| A10G | B | card | True | None | False | 0.00293 | 0.001293 | False |
| A10G | B | all | True | None | False | 0.00293 | 0.001293 | False |

**h1024 to h4096, mini-A and mini-B:**
- The ids are the simulator's on both cards with the card (`card`, `all`) and with the router.
- The worst logit error is 0.1% to 1.1% of the largest logit (0.0017 to 0.055 absolute): the card's bf16 products with fp32 accumulation in
  its own order.

**`warm` is bit-identical to card-less turbo on every row.** In `verify.sh` the compared run is the table's third run, which is the `cpu`
trial (no steady policy yet). It runs the host paths and the simulator only, so it keeps the simulator's bits. The summary's `policy=`
prints the incumbent label, `default`, not the trial.

**h8192: the ids differ from the 7th to 14th token with `card`/`all` and with today's rules (`route` here, cold, is `default`).**
- The logits error after that is of a different token history (1.4x to 1.6x of the largest logit), so it measures the divergence, not an
  error.
- Round 26 measured the same row: the logits that pick the 8th token have their top three within one or two bf16 steps, and a native run on
  the card diverges at the 13th token without the simulator (`card-all-r26.md`). A near-tie decided by rounding is not a wrong answer.

**A10G h2048 cold (`route`, today's rules): the ids differ from the 2nd token.**
- That run is not on the card's path: it is the same timing-dependent split of today's rules that gave mini-B four output hashes in five
  rounds (section 4).
- `card` and `all` keep the simulator's ids on that row.


Ollama, final A/B: the generated text (cold request and raw-mode decode) is identical across `route`, `warm`, `warm_again`, `default` and `all` in every round on
both cards for all three models, with one exception: one of the A10G cold-router (`route`) granite rounds began "In the vast expanse of
the" instead of "Once upon a time, in the vast". That is the same timing-dependent split of today's rules that `route` (cold) runs. The
card variants' raw-mode continuation ("began to read. The first recipe was" for granite) differs from card-less turbo's ("began to read. He
was ama"), as `default` on `fc40461f` already did. smollm2:135m's text is the same in every variant, `host` included.

## 8. Simple mode and card-less turbo keep their bits

`scripts/r27/prove.sh ~/r27 ~/r27/prove` on the A10G runs `scripts/r6prove/prove.sh` for base (`fc40461f`) and fin with
`VGPU_ENTERPRISE_NVIDIA_DEV=/nonexistent`. It covers simple mode and card-less turbo, 140 files (`route-r27-data/prove-a10g/`):

```
RESULT base against fin: files=140 different=0 empty_hash_files=0 rc_nonzero_base=0 rc_nonzero_fin=0
```

The proof ran on a build of `dbe30d91`. Later changes touch only the router's choices and the route table's key, neither of which runs
without a card.

Also run on the rigs (A10G, `329a2da3` and later):
- `turbo/tools/check.sh`: "turbo layer reproduces public resolved (615 files checked)".
- `turbo/tools/apply.sh`: the applied tree equals the built tree.
- The stand-in driver test `nvidia/tests/e2e/run_host_gpu_stub.sh` with step 67, including the route table checks: PASS.

## 9. Tests

`tests/unit/test_turbo_route_r27.cpp` has 21 tests; 21/21 pass on the L4 and A10G. CI: `test_turbo_route_r27` is in `turbo.yml`'s targets
list and `-R` regex. The tests cover:

- the switch;
- the held-product rule;
- a short program paying no exploration;
- the cheaper policy winning with bounded exploration;
- early abort;
- noise;
- crossing costs;
- queued waits;
- mix adoption only when cheaper;
- the budget;
- fixed policies;
- keys;
- cut-retry;
- move estimates;
- phase changes during a round;
- table round-trip and corruption;
- a second run starting on what the first learned;
- each policy tried once, then the cheapest;
- the program key (port ignored, two models give two keys, file order) and that the table holds no path or argument;
- a record found late;
- whole-run pricing beating gate-only pricing (the p256 case).

Stub step 67 covers `ROUTE=card`, `ROUTE=cpu`, the default line, ALL turning the router off, and the table: a first run leaves a version-2
record, a second run reads it, a corrupt file is ignored, and the output is unchanged every time.

## 10. Not tested, open, or limits

- **The cold prior is off.** Its cost was measured (section 4); its benefit was not found.
- **Programs under 128 launches are never priced** (the library proxies). They keep today's default. A route table entry for library calls
  is the follow-up.
- **The card's fixed start-up and exit cost** (`host` faster on short rows) is outside the units the router prices.
- **A whole-run price misses the program's exit** (the p256 rows), and includes a server's idle time (smollm2:latest).
- **Open:**
  - the bimodal library rows with the router on;
  - smollm2:135m cold on the A10G.
- **Near-ties flip:** h4096 on the L4 flipped between card and default across runs (prices 78.4 to 79.8 against 81.4 us per unit, at the 3%
  edge; section 4).
- **Not run:**
  - FP8 library rows (not in the decides list);
  - Qwen.
- **Part H's 0065 changes are not in this branch:** the refused elementwise kernels on h100-on-sm_89, smollm2:135m's "memory larger than the
  card", and the spread's live-memory measure.
  - smollm2:135m warm decode went from 5.0 to 306 tok/s on the L4 with 0065 (part H). The 135m rows of the decides tables, on `fc40461f`,
    are limited by that bug and not by routing, and the folded build will show different 135m rows.
  - The router takes whatever routes 0065 and 0066 leave: it measures, it does not assume their costs.
- **One card per rig.** The multi-card spread was not routed.
