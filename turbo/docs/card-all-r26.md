# Every kernel to the card, round 26 part C (patch 0060)

> **Raw logs removed (2026-12-18, round 34 cleanup).** The `*.log`, `*.out` and `*.err` files this page cites were deleted from the repository; the tables' data (`.tsv`, `.jsonl`, `.csv`, `.json`, `.md`, proof `.diff`/`.counters` files) stays. The logs remain in git history at commit `d4c8350a6` (`git show d4c8350a6:<path>`, or `git checkout d4c8350a6 -- <dir>`).

Turbo mode with a host GPU, NVIDIA L4 (sm_89, 23 GB, g6.4xlarge, us-west-2), simulated `nvidia/l40s` for mini-Ergo and `nvidia/a10g` for Ollama.
Patch 0060 is a turbo-overlay patch on 0058; `engine/` is untouched. Branch point `cb96636c` (`base`); branch head build `fin`.

## Summary

- **Why mini-Ergo showed "0 launches ran on the card, 0 not admitted, 0 too small"**: the summary's "too small" counted only the size rule's
  refusals (`refused_size`). Every mini-Ergo launch was kept in the simulator by other speed rules, which the summary never added up: on h2048
  decode, the wrapper's policy (`kept=19511`, of them `kept_early=19391`, `kept_cost=8`) and the round 23 rent rules (`image kept=141`,
  `push_kept_early=28`). Together they cover all 19,688 launches. The summary now counts every speed rule as "too small", and a new
  `host_gpu_split:` line gives card / host path / interpreter and the keeps by rule.
- **`VGPU_HOST_GPU_ALL=1`** (off by default until part B makes the card's launch cheap; measured below): admission is fit-only. The size policy,
  its cost test and the image and push rent rules no longer keep launches in the simulator; the CPU host paths (turbo_copy, turbo_route,
  turbo_cat, ptxk/ptxkp/ptxf8/ptxf8b/ptxfa/ptxol) run only after the card refused a launch (`Runtime::host_paths_gated`).
- **Three things kept launches off the card once the rules were gone**, each found by measurement and fixed:
  1. `kernel_eligible` refused any launch with an argument word inside another simulated device's VA window. PyTorch's `direct_copy_kernel`
     packs two 32-bit strides in one word (`0x210000010800`), which reads as an address in window 1. 120 launches per h2048 run were refused,
     and each one pulled the whole program back (`reset_for_simulator`, about 400 MB). The test now applies only when more than one runtime
     exists (`r26_other_windows_live`).
  2. Runtime::card_gemm pulled everything back before deciding (`reset_for_simulator`), and its size floor sent small products to the host,
     which pulled their operands. With the card holding the memory a product now goes to the card without pulling (`gemm_card_held`), and the
     cuBLAS shim offers products under 2^20 multiply-adds too (`VGPU_HOST_GPU_SMALL_GEMM=0` stops that).
  3. Per-launch cost of the card path: each launch made four passes over every tracked allocation (about 1,000 on mini-Ergo). A
     `Residency::epoch` counts every residency change in the process; when nothing changed since the last launch's mark, the passes are skipped
     (`steady_now`, `VGPU_HOST_GPU_STEADY=0` turns it off). The watchdog woke its thread on every arm and disarm (10 % of decode CPU); it now
     polls (at most limit/8, clamped to 10 ms..1 s).
- **Launch split** (section 2): with the default, mini-Ergo runs 0 launches on the card (about two thirds host path, one third simulator); with
  `VGPU_HOST_GPU_ALL=1` every launch runs on the card on every mini-Ergo row (17,439 to 20,930), 0 host path, 0 simulator.
- **Result** (5 alternating rounds, A/A control 0.99x to 1.02x, section 1):
  - **Ollama gains with ALL=1**: warm decode 1.27x over `card_before` on granite3.1-moe:1b (25.5 against 20.1 tok/s), 1.26x on smollm2:latest
    (27.6 against 22.0), 1.30x on smollm2:135m (32.5 against 24.9); smollm2:135m warm prefill 5.74x (2,766 against 482); first prefill 1.33x to
    1.43x; load 1.14x to 1.23x faster. `card_policy` (the new default, ALL off) already gets most of the decode gain (1.19x to 1.27x) from the
    other-window fix alone.
  - **mini-Ergo loses with ALL=1 on every decode row**: 0.23x (h1024-p256) to 0.95x (mini-B) of `card_before`; prefill gains on the large rows
    (h8192 1.73x, mini-B 1.39x). This is the per-launch cost of today's card path (section 3), so **ALL ships off**, and the default
    (`card_policy`) measures 0.99x to 1.02x of `card_before` on every mini-Ergo, kernel and Ollama-cold row, with the Ollama warm gains above.
  - **Native ceiling on the L4** (no simulator): mini-Ergo decode 2.75x to 13.3x over ALL=1; Ollama warm decode 354 tok/s granite (13.9x over
    ALL=1), 140 smollm2:latest (5.0x), 542 smollm2:135m (16.7x).
- **Error against the simulator**: ids identical on h1024, h2048, h4096, mini-A and mini-B, before, with the default and with ALL=1; the
  default's logits are bit-identical to `card_before`'s on every row. h8192 differs from the
  simulator's from the 8th token with `all` (and from the 13th natively, on the same card, without the simulator); the logits that pick the
  8th token have their top three within 0.0625 (one or two bf16 steps) in all three runs, and `all`'s worst error there is 0.35 against the
  native run's 0.41: a near-tie decided by the card's rounding in the router product, not a wrong result (section 4). No NaN anywhere.
- **Simple mode and card-less turbo keep their bits**: `scripts/r6prove/prove.sh`, base against fin, files=140 different=0 (section 5).

## 1. Table

Rig: NVIDIA L4 (sm_89), g6.4xlarge, us-west-2, vCPUs 0-15 pinned, CUDA 13.0, Ollama 0.21.0. `scripts/r26/run_all.sh` (stages: proof, errors,
`scripts/r18/table_runs.sh` with `scripts/r26/vars-r26.sh`, `scripts/r26/oll_ab.sh`, `scripts/r18/native.py`). Variants: `host` and `host_again`
are turbo on the host alone with `fin` (the A/A control); `card_before` is the branch point `cb96636c` with the card; `card_policy` is `fin`
with the card and its default (ALL off); `card_all` is `fin` with `VGPU_HOST_GPU_ALL=1`; `simple` is simple mode with `fin` (no simple column
for Ollama); `native` is the same program on the L4 without the simulator. mini-Ergo simulates `nvidia/l40s`, Ollama `nvidia/a10g`
(VGPU_MEMO=0, GGML_CUDA_DISABLE_FUSION=1 for smollm2:135m), bench_fp4/fp4x `nvidia/rtx5090`, moe/swa `nvidia/h100`. Each cell is the median of 5
alternating rounds, lowest and highest in brackets; above 1.00x is faster than the denominator. Raw files: `card-all-r26-data/`.

The native Ollama rows are below the table: `scripts/r18/native.py` names smollm2:latest and smollm2:135m both `ollama-smollm2`, so table.py
mixed them; split by model: smollm2:latest warm decode 139.5, warm prefill 10,060, first decode 135.4 tok/s; smollm2:135m 541.8, 36,062, 495.3;
granite3.1-moe:1b 354.1, 15,599, 344.0. No native run of the h1024/h2048 rows (native.py has none).

| workload | metric | card_all | card_before | card_policy | host | host_again | native | simple | card_all/card_before | card_policy/card_before | card_all/host | host_again/host | native/card_all |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bench_fp4-gemm | kernel_s | 0.041 (0.04 to 0.041) | 0.041 (0.041 to 0.045) | 0.041 (0.04 to 0.042) | 0.041 (0.041 to 0.042) | 0.041 (0.041 to 0.041) |  | 0.319 (0.319 to 0.32) | 1.00x | 1.00x | 1.00x | 1.00x |  |
| bench_fp4-gemv | kernel_s | 0.062 (0.061 to 0.062) | 0.061 (0.061 to 0.063) | 0.061 (0.061 to 0.062) | 0.057 (0.056 to 0.057) | 0.056 (0.056 to 0.058) |  | 3.586 (3.582 to 3.59) | 0.98x | 1.00x | 0.92x | 1.02x |  |
| fp4x-16 | kernel_s | 0.1932 (0.193 to 0.1939) | 0.1912 (0.1901 to 0.1918) | 0.1935 (0.1901 to 0.1936) | 0.1934 (0.1926 to 0.1938) | 0.1925 (0.1917 to 0.1931) |  |  | 0.99x | 0.99x | 1.00x | 1.00x |  |
| fp4x-4 | kernel_s | 0.08125 (0.08094 to 0.08152) | 0.08094 (0.08081 to 0.08135) | 0.08127 (0.08087 to 0.08156) | 0.08126 (0.08103 to 0.08153) | 0.08094 (0.08088 to 0.08154) |  | 3.592 (3.59 to 3.594) | 1.00x | 1.00x | 1.00x | 1.00x |  |
| mini-A | decode_tps | 15.71 (15.35 to 15.98) | 22.3 (21.84 to 22.34) | 22.01 (21.59 to 22.28) | 23.14 (22.95 to 23.39) | 23.39 (23.09 to 23.64) | 43.28 (42.9 to 44.54) | 12.3 (12.27 to 12.45) | 0.70x | 0.99x | 0.68x | 1.01x | 2.75x |
| mini-A | prefill_tps | 51.59 (51.52 to 51.91) | 63.68 (63.46 to 63.96) | 63.81 (63.73 to 64.18) | 60.16 (59.98 to 60.59) | 60.1 (59.92 to 60.53) | 130.4 (130.2 to 130.9) | 31.91 (31.85 to 31.96) | 0.81x | 1.00x | 0.86x | 1.00x | 2.53x |
| mini-B | decode_tps | 9.219 (9.191 to 9.335) | 9.668 (9.566 to 9.796) | 9.652 (9.524 to 9.677) | 10.23 (10.09 to 10.28) | 10.24 (10.02 to 10.45) | 30.6 (30.06 to 30.64) | 3.94 (3.935 to 3.997) | 0.95x | 1.00x | 0.90x | 1.00x | 3.32x |
| mini-B | prefill_tps | 95.43 (95.31 to 96.23) | 68.77 (68.68 to 69.02) | 68.63 (68.46 to 69.1) | 57.04 (56.68 to 57.36) | 56.94 (56.66 to 57.22) | 246.6 (245.9 to 247.7) | 21.73 (21.71 to 21.9) | 1.39x | 1.00x | 1.67x | 1.00x | 2.58x |
| mini-h1024-decode | decode_tps | 15.74 (15.31 to 16.21) | 32.78 (32.66 to 33.18) | 32.93 (32.53 to 33.43) | 33.94 (33.58 to 34.43) | 33.55 (33.33 to 34.15) |  | 17.27 (17.21 to 17.38) | 0.48x | 1.00x | 0.46x | 0.99x |  |
| mini-h1024-decode | prefill_tps | 25.81 (25.71 to 26.03) | 37.5 (37.45 to 37.63) | 37.43 (37.27 to 37.66) | 37.34 (37.17 to 37.46) | 37.45 (37.39 to 37.56) |  | 18.69 (18.62 to 18.71) | 0.69x | 1.00x | 0.69x | 1.00x |  |
| mini-h1024-p256 | decode_tps | 4.315 (4.241 to 4.449) | 18.87 (18.73 to 19.09) | 18.94 (18.92 to 19.1) | 19.62 (19.49 to 19.8) | 19.69 (19.46 to 19.98) |  | 11.65 (11.45 to 11.79) | 0.23x | 1.00x | 0.22x | 1.00x |  |
| mini-h1024-p256 | prefill_tps | 153.4 (152.3 to 155.4) | 203.3 (202.7 to 204.3) | 203.1 (202.2 to 203.6) | 196.3 (196.1 to 197.2) | 196.5 (196.1 to 197.7) |  | 90.56 (90.28 to 90.73) | 0.75x | 1.00x | 0.78x | 1.00x |  |
| mini-h2048-decode | decode_tps | 14.65 (14.39 to 14.8) | 24.4 (24.21 to 24.55) | 24.82 (24.31 to 25.02) | 24.07 (23.89 to 24.29) | 24.21 (23.98 to 24.43) |  | 10.13 (9.822 to 10.24) | 0.60x | 1.02x | 0.61x | 1.01x |  |
| mini-h2048-decode | prefill_tps | 25.24 (25.15 to 25.39) | 32.65 (32.6 to 32.78) | 32.75 (32.73 to 32.87) | 32.45 (32.27 to 32.58) | 32.52 (32.27 to 32.62) |  | 8.05 (8 to 8.06) | 0.77x | 1.00x | 0.78x | 1.00x |  |
| mini-h2048-p256 | decode_tps | 3.844 (3.778 to 3.901) | 13.51 (13.43 to 13.65) | 13.75 (13.61 to 13.86) | 14.22 (14.17 to 14.4) | 14.31 (14.08 to 14.36) |  | 7.219 (7.081 to 7.306) | 0.28x | 1.02x | 0.27x | 1.01x |  |
| mini-h2048-p256 | prefill_tps | 136.9 (135.8 to 137.6) | 148 (147.7 to 148.7) | 147.8 (147.7 to 148.3) | 134.7 (133.8 to 134.9) | 134.8 (134.1 to 135.4) |  | 40.88 (40.85 to 40.93) | 0.93x | 1.00x | 1.02x | 1.00x |  |
| mini-h4096-decode | decode_tps | 13.72 (13.55 to 13.77) | 18.46 (18.15 to 18.53) | 18.45 (18.28 to 18.56) | 12.8 (12.59 to 13.04) | 12.77 (12.53 to 13.01) | 59.77 (57.92 to 60.29) | 2.51 (2.487 to 2.544) | 0.74x | 1.00x | 1.07x | 1.00x | 4.36x |
| mini-h4096-decode | prefill_tps | 24.01 (23.74 to 24.1) | 23.71 (23.6 to 23.74) | 23.73 (23.71 to 23.74) | 23.21 (23.14 to 23.35) | 23.2 (23.12 to 23.32) | 66.03 (65.51 to 66.52) | 3.5 (3.48 to 3.5) | 1.01x | 1.00x | 1.03x | 1.00x | 2.75x |
| mini-h4096-p256 | decode_tps | 3.56 (3.498 to 3.654) | 9.391 (9.321 to 9.463) | 9.396 (9.345 to 9.446) | 8.433 (8.372 to 8.516) | 8.438 (8.391 to 8.57) | 47.27 (46.31 to 47.41) | 2.19 (2.132 to 2.199) | 0.38x | 1.00x | 0.42x | 1.00x | 13.28x |
| mini-h4096-p256 | prefill_tps | 89.33 (88.96 to 90.52) | 91.23 (91.19 to 91.48) | 91.8 (91.53 to 92.02) | 77.04 (76.7 to 77.27) | 76.9 (76.27 to 77.05) | 515 (513.8 to 523.5) | 13.31 (13.29 to 13.35) | 0.98x | 1.01x | 1.16x | 1.00x | 5.76x |
| mini-h8192-decode | decode_tps | 10.59 (10.52 to 10.66) | 11.63 (11.48 to 11.74) | 11.68 (11.53 to 11.74) | 5.283 (5.216 to 5.373) | 5.406 (5.291 to 5.414) | 43.27 (42.82 to 43.49) | 0.72 (0.711 to 0.723) | 0.91x | 1.00x | 2.01x | 1.02x | 4.08x |
| mini-h8192-decode | prefill_tps | 20.89 (20.87 to 20.91) | 12.05 (12.01 to 12.07) | 12.06 (12 to 12.07) | 15.27 (15.22 to 15.29) | 15.3 (15.22 to 15.31) | 62.85 (62.74 to 63) | 0.51 (0.51 to 0.51) | 1.73x | 1.00x | 1.37x | 1.00x | 3.01x |
| mini-h8192-p256 | decode_tps | 2.539 (2.529 to 2.568) | 4.27 (4.233 to 4.315) | 4.253 (4.228 to 4.28) | 4.11 (4.083 to 4.144) | 4.118 (4.11 to 4.171) | 29.62 (29.53 to 29.85) |  | 0.59x | 1.00x | 0.62x | 1.00x | 11.67x |
| mini-h8192-p256 | prefill_tps | 38.15 (38.06 to 38.37) | 36.45 (36.27 to 36.52) | 36.73 (36.63 to 36.91) | 36.88 (36.76 to 36.96) | 36.83 (36.77 to 36.94) | 502 (500.2 to 504.1) |  | 1.05x | 1.01x | 1.03x | 1.00x | 13.16x |
| mini-larger | decode_tps | 11.84 (11.72 to 11.97) | 14.76 (14.65 to 14.96) | 14.66 (14.54 to 14.77) | 11.29 (11.21 to 11.32) | 11.27 (11.12 to 11.4) | 50.62 (50.13 to 51.69) | 2.453 (2.434 to 2.473) | 0.80x | 0.99x | 1.05x | 1.00x | 4.27x |
| mini-larger | prefill_tps | 24.03 (23.94 to 24.14) | 23.74 (23.68 to 23.76) | 23.67 (23.6 to 23.76) | 23.27 (23.19 to 23.42) | 23.26 (23.2 to 23.41) | 66.05 (65.8 to 66.26) | 3.49 (3.48 to 3.51) | 1.01x | 1.00x | 1.03x | 1.00x | 2.75x |
| moe-cublas-grouped | kernel_loop_s | 0.1104 (0.1102 to 0.1108) | 0.11 (0.1099 to 0.11) | 0.1098 (0.1097 to 0.1099) | 0.1091 (0.1087 to 0.1094) | 0.1093 (0.1091 to 0.1097) |  | 2.132 (2.13 to 2.143) | 1.00x | 1.00x | 0.99x | 1.00x |  |
| moe-cublas | kernel_loop_s | 0.1128 (0.1123 to 0.1133) | 0.1129 (0.1124 to 0.1133) | 0.1126 (0.1125 to 0.1128) | 0.1118 (0.1113 to 0.1119) | 0.1119 (0.1114 to 0.1121) |  | 2.146 (2.143 to 2.203) | 1.00x | 1.00x | 0.99x | 1.00x |  |
| swa-32768 | total_s | 0.1058 (0.1053 to 0.1064) | 0.106 (0.105 to 0.1064) | 0.1058 (0.105 to 0.1066) | 0.1391 (0.1378 to 0.1402) | 0.1398 (0.1383 to 0.1404) |  | 39.26 (39.21 to 39.41) | 1.00x | 1.00x | 1.31x | 0.99x |  |
| swa-4096 | total_s | 0.0303 (0.0301 to 0.0304) | 0.0303 (0.0302 to 0.0305) | 0.0303 (0.0302 to 0.0304) | 0.0866 (0.0859 to 0.0879) | 0.0862 (0.0855 to 0.0876) |  | 4.774 (4.742 to 4.808) | 1.00x | 1.00x | 2.86x | 1.00x |  |
| ollama-granite3.1-moe-1b | prefill2_tps | 1232 (1219 to 1308) | 1139 (1130 to 1220) | 1220 (1208 to 1360) | 18.26 (18.23 to 18.3) | 18.33 (18.29 to 18.38) |  |  | 1.08x | 1.07x | 67.45x | 1.00x |  |
| ollama-granite3.1-moe-1b | decode2_tps | 25.52 (25.19 to 25.81) | 20.14 (19.29 to 20.49) | 25.05 (24.81 to 25.36) | 14.7 (14.62 to 14.83) | 14.72 (14.67 to 14.87) |  |  | 1.27x | 1.24x | 1.74x | 1.00x |  |
| ollama-granite3.1-moe-1b | prefill_tps | 149.7 (149.2 to 151.6) | 112.8 (111.6 to 113.2) | 113.1 (112.6 to 113.3) | 15.03 (14.98 to 15.08) | 15.04 (15.02 to 15.09) |  |  | 1.33x | 1.00x | 9.96x | 1.00x |  |
| ollama-granite3.1-moe-1b | decode_tps | 14.11 (14.04 to 14.6) | 12.48 (12.25 to 12.83) | 14.2 (13.93 to 14.66) | 14.63 (14.54 to 14.81) | 14.63 (14.52 to 14.68) |  |  | 1.13x | 1.14x | 0.96x | 1.00x |  |
| ollama-granite3.1-moe-1b | load_s | 3.17 (3.15 to 3.18) | 3.62 (3.62 to 3.63) | 3.6 (3.58 to 3.61) | 9.86 (9.63 to 9.89) | 9.87 (9.63 to 9.87) |  |  | 1.14x | 1.01x | 3.11x | 1.00x |  |
| ollama-smollm2-135m | prefill2_tps | 2766 (2724 to 2783) | 481.7 (478.1 to 486.6) | 490 (488 to 497.9) | 178.6 (177.8 to 179.2) | 179.3 (178.6 to 179.9) |  |  | 5.74x | 1.02x | 15.49x | 1.00x |  |
| ollama-smollm2-135m | decode2_tps | 32.45 (32.05 to 32.9) | 24.89 (24.08 to 25.6) | 29.54 (29.08 to 30.14) | 17.94 (17.81 to 18.53) | 18.27 (17.98 to 18.36) |  |  | 1.30x | 1.19x | 1.81x | 1.02x |  |
| ollama-smollm2-135m | prefill_tps | 194.7 (192.9 to 195.1) | 138.1 (137.2 to 138.5) | 138.1 (137.6 to 141.6) | 120 (119.7 to 120.8) | 120.5 (119.8 to 121.3) |  |  | 1.41x | 1.00x | 1.62x | 1.00x |  |
| ollama-smollm2-135m | decode_tps | 17.83 (17.62 to 18.01) | 15.28 (15.03 to 15.46) | 16.86 (16.74 to 17.19) | 17.66 (17.43 to 17.75) | 17.73 (17.52 to 17.9) |  |  | 1.17x | 1.10x | 1.01x | 1.00x |  |
| ollama-smollm2-135m | load_s | 1.89 (1.88 to 1.89) | 2.15 (2.15 to 2.16) | 2.15 (2.15 to 2.16) | 1.81 (1.8 to 1.82) | 1.81 (1.81 to 1.82) |  |  | 1.14x | 1.00x | 0.96x | 1.00x |  |
| ollama-smollm2-latest | prefill2_tps | 2509 (2488 to 2529) | 2105 (2044 to 2122) | 2524 (2518 to 2558) | 7.845 (7.789 to 7.859) | 7.844 (7.829 to 7.845) |  |  | 1.19x | 1.20x | 319.86x | 1.00x |  |
| ollama-smollm2-latest | decode2_tps | 27.64 (27.52 to 28.1) | 21.96 (21.77 to 22.45) | 27.91 (27.63 to 28.08) | 7.949 (7.927 to 7.992) | 7.939 (7.925 to 7.959) |  |  | 1.26x | 1.27x | 3.48x | 1.00x |  |
| ollama-smollm2-latest | prefill_tps | 117.1 (116.4 to 119.1) | 81.59 (81.51 to 82.05) | 82.27 (82.19 to 82.58) | 7.024 (7.019 to 7.04) | 7.045 (7.032 to 7.051) |  |  | 1.43x | 1.01x | 16.66x | 1.00x |  |
| ollama-smollm2-latest | decode_tps | 16.08 (15.99 to 16.11) | 14.04 (13.6 to 14.11) | 16.06 (16.03 to 16.26) | 7.948 (7.911 to 7.987) | 7.919 (7.866 to 8.022) |  |  | 1.15x | 1.14x | 2.02x | 1.00x |  |
| ollama-smollm2-latest | load_s | 3 (2.99 to 3.01) | 3.7 (3.69 to 3.71) | 3.67 (3.67 to 3.68) | 8.35 (8.33 to 8.36) | 8.35 (8.32 to 8.36) |  |  | 1.23x | 1.01x | 2.78x | 1.00x |  |
| ollama-granite3.1-moe | prefill2_tps |  |  |  |  |  | 1.56e+04 (1.541e+04 to 1.593e+04) |  |  |  |  |  |  |
| ollama-granite3.1-moe | decode2_tps |  |  |  |  |  | 354.1 (337.9 to 355.7) |  |  |  |  |  |  |
| ollama-granite3.1-moe | decode_tps |  |  |  |  |  | 344 (303.7 to 344.6) |  |  |  |  |  |  |
| ollama-granite3.1-moe | load_s |  |  |  |  |  | 1.24 (1.23 to 37.01) |  |  |  |  |  |  |
| ollama-smollm2 | prefill2_tps |  |  |  |  |  | 2.275e+04 (1.001e+04 to 3.724e+04) n=10 |  |  |  |  |  |  |
| ollama-smollm2 | decode2_tps |  |  |  |  |  | 333.6 (137.4 to 546.7) n=10 |  |  |  |  |  |  |
| ollama-smollm2 | decode_tps |  |  |  |  |  | 308.7 (134.6 to 507.1) n=10 |  |  |  |  |  |  |
| ollama-smollm2 | load_s |  |  |  |  |  | 1.235 (0.99 to 10.52) n=10 |  |  |  |  |  |  |


## 2. Launch split

One run of each row (`card-all-r26-data/err/<row>-{before,policy,all}.log`, the run the errors are measured on), `host_gpu_split:` line:

| row | default: card | default: host path | default: simulator | ALL=1: card | ALL=1: host path | ALL=1: simulator |
|---|---:|---:|---:|---:|---:|---:|
| h1024 | 0 | 12,718 | 6,684 | 19,402 | 0 | 0 |
| h2048 | 0 | 12,857 | 6,832 | 19,689 | 0 | 0 |
| h4096 | 0 | 12,975 | 6,952 | 19,913 | 0 | 0 |
| h8192 | 0 | 13,034 | 7,068 | 20,102 | 0 | 0 |
| mini-A | 0 | 11,002 | 9,928 | 20,930 | 0 | 0 |
| mini-B | 0 | 8,876 | 8,563 | 17,439 | 0 | 0 |

`card_before` (cb96636c) has no split line; its summary says 0 on the card and every launch in the simulator, as part A saw (its host-path
launches are counted there as simulator launches). In both builds with the default the cuBLAS products above the floor go to the card
(`host_gpu_gemm:`). On Ollama every variant with a card already sent the ggml kernels to the card before this patch.

**The per-kernel rule** (card against host path, asked for "measured, not assumed"): with today's launch the card path costs about 55-80 us per
launch end to end on mini-Ergo decode (h1024: 63 ms per token at about 1,150 launches, against 29 ms on the host), the simulator and the host paths
about 25-35 us. The kernels themselves are 9 us median on the card (`VGPU_HOST_GPU_LOG=1`, section 3). So with today's protocol the host path
is faster for every mini-Ergo kernel, and a per-kernel rule would only move launches back to the simulator and bring the pulls of round 25
back; per program, the size policy already makes that choice, which is why ALL ships off. Assuming part B's cheaper launch (no synchronisation
and no protocol per launch, about 10-15 us: an estimate, not measured), the card would win on every kernel of these rows and the policy could go.

## 3. Where the card path's time goes (perf, mini-Ergo h2048 decode, `fin` with ALL)

Before the steady path (first ALL build): `std::_Rb_tree_increment` 18 %, `Impl::launch` 16 %, `Residency::card_prepare` 6.5 %, `update_slot`
3.8 %, `card_only_len` 3.5 %: passes over `im.res` (a `std::map` of about 1,000 allocations and 14k chunks) several times per launch.
Decode went 4.84 to 7.24 tok/s (32 new) with the steady path, 8.63 with the small products on the card, 12.5 with the steady mark taken off
the steady path, 14.3 with the watchdog's poll. In the final profile: `try_launch` 42.6 % inclusive, of it `cuCtxSynchronize` 17.7 %,
`gemm_card_held` 9.8 %, `pull_chunks` 7.0 % (host reads of card memory: `.item()`, `nonzero`), `cuLaunchKernel` 6.6 %.

With `VGPU_HOST_GPU_LOG=1` (h2048, 16 new): 19,688 kernel launches, kernel (launch + sync) median 9 us, whole card path median 12 us
(protocol median 2 us), sum 0.74 s; 4,211 products held on the card, median 13 us, sum 0.13 s. The card itself is not where the time goes;
the rest of each launch is the runtime's own path (stream and context checks in the shim, the gate on host reads of card memory, the
synchronisation after every launch).

## 4. Error against the simulator

`card-all-r26-data/ERR` (scripts/r26/err_mini.py): mini-Ergo's generated ids and last logits against card-less turbo with the same build
(the simulator's result), for the branch point, the default and ALL=1. No NaN in any run.

| row | ids same (before / default / ALL=1) | worst error / largest logit: before | default | ALL=1 |
|---|---|---:|---:|---:|
| h1024 (16 new) | yes / yes / yes | 0.65 % | 0.65 % | 0.65 % |
| h2048 (16 new) | yes / yes / yes | 0.46 % | 0.46 % | 0.69 % |
| h4096 (16 new) | yes / yes / yes | 1.27 % | 1.27 % | 1.02 % |
| h8192 (16 new) | yes / yes / no, from token 8 | 1.84 % | 1.84 % | (other tokens) |
| mini-A | yes / yes / yes | 0.14 % | 0.14 % | 0.11 % |
| mini-B | yes / yes / yes | 0.12 % | 0.12 % | 0.10 % |

h8192 with ALL=1: the logits that pick the 8th token (`--new 7`, dev run) have their top three within 0.0625 in every run (card-less: 2831 6.281,
3927 6.219, 2142 6.219; ALL=1: 2142 6.281, 3927 6.281, 2831 6.250; native: 2831 6.313, 2142 6.250). ALL=1's worst error on them is 0.35 against
card-less, the native run's 0.41, and with `VGPU_HOST_GPU_SMALL_GEMM=0` 0.34 (the router product, 64x1x8192, decides it). Native PyTorch on the
same card leaves the simulator's ids at token 13. A near-tie, not a wrong result. `card_gemm_check` with every product forced to the card
(25 products, 4 new small shapes): all within the tolerance, the bfloat16 ones bit-identical to the host's.

Ollama text (warm request, every run of the 5): card_before, card_policy and card_all write the same text on all three models. Against the
host alone: smollm2:135m the same; granite3.1-moe:1b "The first recipe was" against "He was ama", smollm2:latest "I have a" against "Ah, a";
the card's text already differed before this patch (`card_before`). Natively on the L4 smollm2:latest writes the card's text and granite the
host's; native smollm2:135m changes from run to run (fusion was not turned off for the native run).

Not measured: `VGPU_HOST_GPU_VERIFY=1` per-launch errors (a verified mini-Ergo run took over 25 minutes and was stopped).

## 5. Proof: simple mode and card-less turbo unchanged

`scripts/r26/run_all.sh` stage 1 (`scripts/r6prove/prove.sh`, 16 whole programs in simple and in turbo with no card, the D2H hash and the
counters, `ARCH=sm_90 GPU=nvidia/h100`) for `base` (cb96636c) and `fin` (the final build, ALL off by default), run twice (with ALL on by
default and with the final default), both times:
`RESULT base against fin: files=140 different=0 empty_hash_files=0 rc_nonzero_base=0 rc_nonzero_fin=0`.

## 6. Tests

- `tests/unit/test_turbo_card_all_r26.cpp` (CPU turbo step of `.github/workflows/turbo.yml`): the switch, the size rules with and without
  the policy, the split, the threaded host-path counter, the speed keeps' total, the other-window rule. Passed on the rig with
  `test_turbo_card_rows_r25`, `test_turbo_card_resident`, `test_turbo_card_rows`, `test_turbo_offload_policy`, `test_turbo_copy`,
  `test_turbo_route`, `test_turbo_cat` (8/8).
- `nvidia/tests/e2e/run_host_gpu_stub.sh` step 65 (stand-in driver): with the wrapper's policy, `small` reaches the card path with ALL on and
  prints `host_gpu_split: all=1`; without it (the default) no module is loaded, "too small" is nonzero, `host_gpu_split: all=0 card=0`; the
  output equals the mode-off output both ways. `e2e_host_gpu_stub` passed on the final build (`card-all-r26-data/logs/e2e-fin-stub3.log`);
`e2e_host_gpu_multi_stub` and `e2e_host_gpu` (real L4, profile nvidia/l4) passed on the build with ALL on by default.
- `scripts/r15/card_gemm_check.cpp` gained four small shapes (the router 64x1x8192, odd shapes with gaps and beta); with
  `VGPU_HOST_GPU_GEMM_MIN_WORK=1 VGPU_HOST_GPU_GEMM_MARGIN=0` all 25 products ran on the L4 within tolerance (RESULT bad=0).

## 7. Not done, not tested

- ALL stays off by default: the size policy and its "too small" keeps go only when part B's cheaper launch is in. Re-measure the
  mini-Ergo rows with ALL=1 then.
- No per-kernel host-vs-card rule was implemented (section 2 says why); the cheap-launch side of it is an estimate, not a measurement.
- `VGPU_HOST_GPU_VERIFY=1` errors were not measured (too slow on mini-Ergo).
- Qwen4 was not run (does not fit the L4's 23 GB). No native run of mini-h1024/h2048 (not in `native.py`). Native smollm2:135m ran without
  GGML_CUDA_DISABLE_FUSION.
- The small-product path to the card has no CI test of its own (only `scripts/r15/card_gemm_check.cpp`, a card test, with forced settings).
- `e2e_host_gpu` and `e2e_host_gpu_multi_stub` were not re-run after the default flip (the stub test was).
- The `fin` binaries measured were built from a `cublas_api.cpp` with one more blank line than the patch's (no code difference).
