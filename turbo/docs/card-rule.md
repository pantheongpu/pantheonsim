# Card rule: turbo with a card is not slower than turbo on the host alone (round 18, patches 0036 and 0044)

> **Raw logs removed (2026-12-18, round 34 cleanup).** The `*.log`, `*.out` and `*.err` files this page cites were deleted from the repository; the tables' data (`.tsv`, `.jsonl`, `.csv`, `.json`, `.md`, proof `.diff`/`.counters` files) stays. The logs remain in git history at commit `d4c8350a6` (`git show d4c8350a6:<path>`, or `git checkout d4c8350a6 -- <dir>`).

Rig: g7e.4xlarge (us-east-2), RTX PRO 6000 Blackwell Server Edition (sm_120, 96 GB), 16 vCPUs (AVX-512), CUDA 13.2, driver as in
`card-rule-data/checks-cr2/machine.txt`. Every row below was measured on that one machine. Builds:

- `final`: the round 17 stack (r15-ergo-fold at 48eb98f2) = the "before" column;
- `cr`: `final` + patch 0036 = the "after" column;
- `cr44`: `cr` + 0044 as first written. Its relocation pass was slow on PyTorch's cubins (section 7); it is kept only for that finding.
- `v7`: `cr` + the final 0044, the turbo layer at the head of the branch. Its five-round table (section 1b), checks, crash loop and proof are
  the final ones.
- `v2`, `v5`, `v6`: the PTX rent-or-buy attempts of section 3, taken back.

Variants in every table: `simple` (simple mode), `host` (turbo with the card hidden from the launcher, `VGPU_ENTERPRISE_NVIDIA_DEV=/nonexistent`:
turbo on the host alone), `host_again` (the same, the A/A control) and the card variants (turbo with the card, the launcher's defaults). The simulated
profile is the one each workload was written for (mini-Ergo `nvidia/l40s`, moe and swa `nvidia/h100`, the FP4 programs `nvidia/rtx5090`). Five
alternating rounds (`scripts/r18/ab.py`), every process pinned to vCPUs 0-15, `VGPU_MEMO=0`; each cell is the median with the range of the five in
brackets. The A/A control (`host_again` against `host`) is within 4 % on every row (the largest: smollm2's warm prefill, 3.9 %).
Scripts: `scripts/r18/table_runs.sh` with `vars-base.sh` (the first baseline), `vars-after.sh` (`cr`) and `vars-after-v7.sh` (`v7`), `scripts/r18/table.py`. Raw data: `card-rule-data/`.

## Summary

- **Goal met for most rows; seven rows still lose by more than 10 %** (`v7`, section 1).
  - With 0036, turbo with the card is within 0.92x to 1.0x of turbo on the host alone on the other rows the host wins.
  - It still wins where the card won.
  - The rows that still lose:
    - the mini-Ergo first forwards at hidden 4096 and 8192 and `larger` (0.77x to 0.78x): the card buys the weights in the first forward;
    - `h1024-p256` prefill (0.74x);
    - `h2048-p256` prefill and decode (0.88x, 0.89x);
    - `moe-cublas-grouped` (0.25x): one PTX kernel pushes 866 MiB in a 0.04 s program.
  - Before 0036 these and 13 other rows lost by more than 10 %, down to 0.13x (bench_fp4 gemv), 0.25x (moe) and 0.27x (mini prefill).
- **What got worse.** Where the card already won, a few rows are slower than before, though still far ahead of the host:
  - swa 4096 and 32768: 13.4x and 5.3x the host, against 16.1x and 6.4x before;
  - Ollama's first request after a fresh server start: granite prefill 7.1x against 8.5x, smollm2 decode 8.8x against 9.9x.
  - The cause is the measured rule's host probes and rent-or-buy delay. The warm requests are unchanged within the ranges.
- **(i) The cost of a visible card.** Mini-Ergo h1024's first forward went from 2.05 s to 0.505 s (host alone 0.47 s).
- **(ii) Measured rates.** These end the card's losses on cuBLAS products, the MXFP4 kind and cuBLASLt sums where the host is faster:
  moe 1 token 0.25x to 0.99x, bench_fp4 gemv 0.13x to 1.03x.
  A rent-or-buy rule for a PTX kernel's first card launch (moe grouped 0.24x to 0.80x) was measured and taken back. It cost Ollama's warm
  prefill 28 %.
- **(iii) Orders.** The MXFP4 host path goes first (measured: fp4x-4 0.0515 s against 0.0654 s card-first).
  PTX kernels stay card-first (granite decode 20.6 against 9.4 tok/s host-first).
- **0044, a wrong-results fix.** Turbo with an sm_100+ card wrote `__device__` variables into the driver's copy (Mercury relocation tables).
  It also adds `LDCU` to the exact set. Its first version made PyTorch's prefill 7x slower; the final one does not (section 7).
- **Real card.** The same programs natively on the RTX PRO 6000 are in section 5.


## 1. Before and after

The final build `v7` (0036 and the final 0044), five rounds, `card-rule-data/after-v7/` (`after-v7-table.md` for every column). Speed ratios: above 1
the card variant is faster (tokens per second divided, or seconds inverted). `before` = the round 17 stack with the card, `after` = `v7` with the card;
`simple` and `host alone` are `v7`'s.

| workload | metric | simple | host alone | card, before | card, after | after vs host | before vs host | after vs simple |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| bench_fp4-gemm | kernel_s | 0.277 (0.277 to 0.278) | 0.024 (0.024 to 0.025) | 0.025 (0.025 to 0.025) | 0.024 (0.024 to 0.025) | 1.00x | 0.96x | 11.54x |
| bench_fp4-gemv | kernel_s | 2.956 (2.948 to 2.959) | 0.031 (0.03 to 0.031) | 0.24 (0.137 to 0.246) | 0.03 (0.03 to 0.031) | 1.03x | 0.13x | 98.53x |
| fp4x-16 | kernel_s |  | 0.0977 (0.0967 to 0.09924) | 0.1185 (0.1181 to 0.1202) | 0.09792 (0.097 to 0.09986) | 1.00x | 0.82x |  |
| fp4x-4 | kernel_s | 2.986 (2.981 to 2.989) | 0.0515 (0.05062 to 0.05187) | 0.09551 (0.09511 to 0.09796) | 0.05121 (0.05077 to 0.05169) | 1.01x | 0.54x | 58.31x |
| mini-A | decode_tps | 15.64 (15.24 to 16.41) | 25.8 (25.39 to 26.84) | 20.18 (20.04 to 20.42) | 24.55 (24.25 to 25.57) | 0.95x | 0.78x | 1.57x |
| mini-A | prefill_tps | 44.93 (44.65 to 46.27) | 96.85 (96.53 to 100.5) | 33.98 (33.78 to 34.57) | 96.85 (96.08 to 99.09) | 1.00x | 0.35x | 2.16x |
| mini-B | decode_tps | 4.138 (4.088 to 4.177) | 9.921 (9.702 to 9.987) | 7.803 (7.641 to 8.053) | 9.331 (9.199 to 9.748) | 0.94x | 0.79x | 2.25x |
| mini-B | prefill_tps | 28.7 (28.51 to 28.86) | 80.59 (80.41 to 83.3) | 49.71 (49.63 to 50.69) | 79.19 (79.03 to 81.1) | 0.98x | 0.62x | 2.76x |
| mini-h1024-decode | decode_tps | 23.44 (23.19 to 23.88) | 34.93 (34.87 to 35.43) | 28.18 (28.1 to 28.3) | 32.98 (32.6 to 33.3) | 0.94x | 0.81x | 1.41x |
| mini-h1024-decode | prefill_tps | 26.76 (26.71 to 26.8) | 67.9 (67.21 to 68.07) | 18.21 (18.12 to 18.31) | 63.22 (62.92 to 63.51) | 0.93x | 0.27x | 2.36x |
| mini-h1024-p256 | decode_tps | 16.98 (16.78 to 17.05) | 23.77 (23.6 to 23.78) | 14.62 (14.21 to 14.79) | 21.78 (21.58 to 22.3) | 0.92x | 0.62x | 1.28x |
| mini-h1024-p256 | prefill_tps | 126.6 (126.2 to 127.2) | 298.2 (297.5 to 299.6) | 125.9 (125 to 126.1) | 221.4 (221 to 222.3) | 0.74x | 0.42x | 1.75x |
| mini-h2048-decode | decode_tps | 11.59 (11.38 to 11.83) | 22.7 (22.35 to 23.06) | 21.36 (21.2 to 21.66) | 24.04 (23.8 to 24.3) | 1.06x | 0.94x | 2.07x |
| mini-h2048-decode | prefill_tps | 10.07 (9.88 to 10.12) | 52.88 (52.35 to 52.97) | 16.91 (16.84 to 16.96) | 49.05 (48.75 to 49.48) | 0.93x | 0.32x | 4.87x |
| mini-h2048-p256 | decode_tps | 8.746 (8.552 to 8.927) | 15.55 (15.21 to 15.66) | 10.98 (10.94 to 11.15) | 13.84 (13.78 to 14.73) | 0.89x | 0.71x | 1.58x |
| mini-h2048-p256 | prefill_tps | 51.88 (51.39 to 52.62) | 186.6 (184.8 to 188.3) | 104.2 (104.1 to 104.7) | 164.4 (163.6 to 164.6) | 0.88x | 0.56x | 3.17x |
| mini-h4096-decode | decode_tps | 3.124 (3.073 to 3.162) | 9.148 (9.084 to 9.175) | 15.71 (15.65 to 15.72) | 17.19 (17.09 to 17.49) | 1.88x | 1.72x | 5.50x |
| mini-h4096-decode | prefill_tps | 3.86 (3.84 to 4.11) | 32 (31.71 to 32.06) | 13.41 (13.36 to 13.44) | 25.05 (24.95 to 25.11) | 0.78x | 0.42x | 6.49x |
| mini-h4096-p256 | decode_tps | 2.712 (2.667 to 2.75) | 7.429 (7.378 to 7.495) | 8.24 (8.183 to 8.366) | 10.75 (10.67 to 10.85) | 1.45x | 1.11x | 3.96x |
| mini-h4096-p256 | prefill_tps | 14.84 (14.78 to 15.53) | 96.18 (95.58 to 97.32) | 75.64 (75.52 to 75.8) | 100.9 (100.5 to 101) | 1.05x | 0.79x | 6.80x |
| mini-h8192-decode | decode_tps | 0.847 (0.84 to 0.852) | 2.939 (2.91 to 3.003) | 10.57 (10.5 to 10.62) | 10.9 (10.88 to 11.03) | 3.71x | 3.60x | 12.87x |
| mini-h8192-decode | prefill_tps | 0.66 (0.64 to 0.66) | 13.09 (13.04 to 13.15) | 7.97 (7.88 to 7.99) | 10.1 (10.07 to 10.21) | 0.77x | 0.61x | 15.30x |
| mini-h8192-p256 | decode_tps |  | 2.808 (2.767 to 2.826) | 5.837 (5.808 to 5.854) | 5.145 (5.118 to 5.213) | 1.83x | 2.08x |  |
| mini-h8192-p256 | prefill_tps |  | 37.45 (37.04 to 37.78) | 41.95 (41.81 to 42.08) | 47.63 (47.42 to 47.96) | 1.27x | 1.12x |  |
| mini-larger | decode_tps | 3.048 (2.964 to 3.083) | 8.658 (8.323 to 8.715) | 13.36 (13.32 to 13.6) | 14.4 (14.36 to 14.47) | 1.66x | 1.54x | 4.72x |
| mini-larger | prefill_tps | 3.84 (3.76 to 3.91) | 31.8 (31.03 to 31.9) | 13.25 (13.09 to 13.37) | 24.83 (24.51 to 24.84) | 0.78x | 0.42x | 6.47x |
| moe-cublas-grouped | kernel_loop_s | 1.579 (1.553 to 1.603) | 0.0442 (0.0439 to 0.0447) | 0.1743 (0.17 to 0.1761) | 0.1801 (0.1756 to 0.1831) | 0.25x | 0.25x | 8.77x |
| moe-cublas | kernel_loop_s | 1.576 (1.554 to 1.601) | 0.0448 (0.0441 to 0.0452) | 0.1761 (0.1744 to 0.1835) | 0.0453 (0.0448 to 0.0455) | 0.99x | 0.25x | 34.79x |
| ollama-granite3.1-moe | prefill2_tps | 11.4 (10.4 to 12.31) | 19.65 (19.61 to 19.73) | 1377 (1313 to 1422) | 1312 (1271 to 1425) | 66.77x | 70.08x | 115.09x |
| ollama-granite3.1-moe | decode2_tps | 0.458 (0.3984 to 0.5111) | 9.095 (9.048 to 9.109) | 20.61 (20.23 to 20.73) | 20.56 (20.3 to 20.75) | 2.26x | 2.27x | 44.89x |
| ollama-granite3.1-moe | prefill_tps | 9.836 (8.977 to 10.61) | 16.74 (16.72 to 16.79) | 142.3 (141.7 to 142.8) | 119.4 (116.4 to 120.8) | 7.13x | 8.50x | 12.14x |
| ollama-granite3.1-moe | decode_tps | 0.46 (0.398 to 0.5097) | 9.073 (8.995 to 9.118) | 12.77 (12.6 to 12.91) | 11.61 (11.39 to 11.65) | 1.28x | 1.41x | 25.24x |
| ollama-smollm2 | prefill2_tps | 48.53 (45.83 to 49.98) | 105.8 (105.5 to 110.6) | 509.7 (486.2 to 520) | 505.1 (498.3 to 511.7) | 4.77x | 4.82x | 10.41x |
| ollama-smollm2 | decode2_tps | 1.796 (1.784 to 1.817) | 2.249 (2.238 to 2.311) | 43.6 (43.42 to 44.08) | 43.56 (42.94 to 44.05) | 19.37x | 19.39x | 24.25x |
| ollama-smollm2 | prefill_tps | 39.66 (37.3 to 40.38) | 94.38 (94.06 to 98.25) | 150.8 (145.6 to 152) | 127.6 (125.8 to 129.4) | 1.35x | 1.60x | 3.22x |
| ollama-smollm2 | decode_tps | 1.775 (1.77 to 1.812) | 2.257 (2.222 to 2.285) | 22.24 (22.17 to 22.81) | 19.79 (19.3 to 20.25) | 8.77x | 9.85x | 11.15x |
| swa-32768 | total_s | 36.85 (36.83 to 37.23) | 0.4037 (0.4026 to 0.4046) | 0.063 (0.0627 to 0.063) | 0.076 (0.0758 to 0.0763) | 5.31x | 6.41x | 484.87x |
| swa-4096 | total_s | 3.65 (3.618 to 3.685) | 0.2925 (0.2912 to 0.2941) | 0.0182 (0.0181 to 0.0183) | 0.0219 (0.0217 to 0.0219) | 13.36x | 16.07x | 166.67x |

`*_tps` are tokens per second; `kernel_s`, `kernel_loop_s`, `total_s` seconds. Ollama: `prefill_tps`/`decode_tps` are the first request of a fresh
server, `prefill2_tps`/`decode2_tps` the second (warm) one; `load_s` is in the raw table.

The same table for 0036 alone (`cr`, `card-rule-data/after-table.md`, an earlier five rounds) agrees with this one within 3 % on every
`after vs host` ratio except bench_fp4 gemv (0.91x there, 1.03x here), moe grouped (0.24x, 0.25x) and the two warm Ollama prefills
(granite 71.9x and 66.8x, smollm2 4.55x and 4.77x; their ranges overlap). The `before` columns of the two runs and of the
first baseline (`base-table.md`) agree within 5 %, except bench_fp4 gemv. Its card path was noisy before 0036: 0.13 to 0.67 s across the runs.

## 2. (i) What a visible card cost every process

mini-Ergo hidden 1024 (32-token prompt, 16 new tokens), one run per step, seconds of the first forward (prefill) and per decode step:

| step | card prefill | card decode | host alone |
|---|---:|---:|---:|
| round 17 stack | 2.05 | | 0.48 / 0.46 |
| card images read lazily, only those the card can run | 1.2 to 1.4 | | |
| a launch the size policy keeps is kept before its verdict | 0.56 | | |
| 0033's copy path also with a card | | 0.48 | 0.46 |
| the simulator borrows the shim's cubin | 0.505 | 0.481 | 0.47 / 0.46 |

What each step removed:

1. **Every cubin of every fatbin, decompressed and copied at first launch.** PyTorch registers fatbins that hold one cubin per architecture;
   the card's image list (`card_source_from_fatbin`) decompressed and copied all of them the first time any kernel of the module ran. The list is now
   filled when a kernel of the module is first judged for the card, with only the images the card can run (`CardSource::fill`).
   `VGPU_HOST_GPU_LAZY_IMAGES=0` gives back the old behaviour.
2. **The verdict for launches that could never go to the card.** Judging a kernel reads, analyses and relocates its module's card image.
   The size policy (16384 threads, 2^26 work, loop factor 8) then keeps most of a small model's launches on the host anyway.
   A launch the policy keeps is now kept before its verdict, using the simulator's own decoded code: instructions counted twice and its loop found by the flow analysis.
   `kept_early=` in the summary counts these; `VGPU_HOST_GPU_EARLY_POLICY=0` turns it off.
3. **PyTorch's copy kernels back in the simulator.** Patch 0033 (copies as host `memcpy`) was off whenever a card was visible, so those
   launches were interpreted: about 15 % of mini-Ergo's decode on this machine. The path is now taken for a launch the card did not take.
   It is reported to the host-GPU runtime as a simulated launch, so the runtime knows those bytes are the simulator's.
   `VGPU_HOST_GPU_TURBO_COPY=0` turns it off.
4. **A second copy of every module image.** With `VGPU_HOST_GPU` set (even to `off`) the simulator's loader kept its own copy of each cubin.
   It now borrows the shim's registered cubin, which lives for the whole process (`__cudaUnregisterFatBinary` is a no-op).
   Under `VGPU_HOST_GPU=off` no copy is made at all.
   - Check: `VGPU_HOST_GPU=off` now runs mini h1024 in the card-less time (0.47 s prefill).
5. **The program digest for the history.** It hashed every word of every image. It is now a sampled digest: the whole image up to 1 MiB, above that
   the first and last 64 KiB plus 256 bytes every 256 KiB, mixed with the length.
   `test_turbo_card_rates` checks that two large images differing in one sampled block are told apart.

What is left: the driver's start (`cuInit`, `osDevReadReg032` in the profile), about 0.03 s per process. That is the difference between
0.505 s and 0.47 s above.

## 3. (ii) Measured rates instead of fixed ones

Patches 0029 (cuBLAS products on the card) and 0034 (attention, cuBLASLt sums, the MXFP4 kind) decided with fixed rates: assumed card FLOP/s,
copy GB/s and host FLOP/s. On this machine those rates sent work to the card that the host did faster (moe cublas 0.25x, bench_fp4 gemv 0.05x in the first baseline and 0.16x in section 1's run).
0036 decides by times measured in the process. They are kept per cell of (path, rows, log2 work) in `vgpu/host_gpu_rates.hpp` `RateBook`:

- the host side: the shims time their host path whenever the card did not take the work, and report it through `vgpu_turbo_note_host_v1`;
- the card side: the runtime times the card's launch, wait and copy back, and the copy rate to the card.

The rule (`RateBook::choose`):

- **Host first.** A cell of the rate book with no host time yet goes to the host (`kHostProbes` calls).
- **Card probe.** A cell goes to the card only for a probe, and only when the copy it needs is cheaper than the measured host time
  (`no_probe_whose_copy_alone_loses`).
- **Rent or buy.** The operands' first copy to the card (`push_first`) is paid once and then the operands stay resident.
  The cell is allowed onto the card only after the host has spent at least that copy's time on it (`host_spent >= push_first / move_per_s`).
  A program that calls a product four times never pays a 32 MB copy for it; one that calls it many times pays it once and then wins
  (`rent_then_buy`: 1.2 ms per host call, 32 MiB → the card after exactly 7 host calls, never for a 4-call program).
- **Card faster.** After the probe, the side with the smaller measured time wins.
  Re-exploration flips a cell to the card only when the card is already faster or the copy alone is smaller than the host time.

`VGPU_HOST_GPU_RATES=0` gives back the fixed rates.

Single-run checks during development, seconds:

| workload | before | after | host alone |
|---|---:|---:|---:|
| moe cublas loop | 0.0677 | 0.0450 | 0.0450 |
| mini h4096 decode (tok/s) | 15.7 | 17.1 | 8.8 |

In the five-round table (section 1):

- moe cublas, 1 token: 0.99x the host (0.25x before);
- bench_fp4 gemv: 1.03x (0.13x before);
- fp4x-4 and fp4x-16: 1.01x and 1.00x (0.54x, 0.82x before). These go with the order switch of section 4.

`scripts/r17/cardops_check.sh` part 3 (cuBLASLt, 4 calls per program, `card-rule-data/checks-cr2/cardops-check.txt`):

- the two 1-row products now stay on the host: 0.0076 s and 0.0073 s in the card run against 0.0074 s and 0.0071 s on the host.
  Without rent-or-buy they were 0.025 s on the card (`checks-cr/`).
- The check reports these as FAIL ("no sums came from the card"); that is its expectation of the fixed rule, not a fault.
- The 5-, 16- and 32-row products still take their two card probes and lose in a 4-call program: 0.024 s against 0.016 s,
  0.030 s against 0.023 s, and 0.053 s against 0.040 s. A probe costs at most one copy and one card call; a longer program repays it.

**Still losing: moe-cublas-grouped (0.25x).** What loses is one PTX kernel's launch, not the products (single run with `VGPU_HOST_GPU_LOG=2`).

- `k_swiglu`'s module has only `compute_90` PTX for the card, so patch 0032 records it.
- 0032's size policy charges a recorded PTX kernel what its last card launch moved, and nothing before its first one.
- So its first launch goes to the card and pushes every tracked byte the card lacks: all 256 experts, 866 MiB, 151 ms.
  The whole program takes 0.044 s on the host.
- After that push the weights are on the card, and the program's 90 products go there at about 0.05 ms each. The loss is the push.

A rent-or-buy rule for that first launch was tried three times and taken back. The rule: the launch waits until the simulator has spent on the
process what the push costs at the measured rate (`first_push_bought`, not in the final patches). Five rounds each unless noted:

1. **Per kernel** (build `v2`, `card-rule-data/after-v2/`).
   - PyTorch's prefill fell far below the host alone, for example mini-B 11.1 against 84.0 tok/s.
   - That was not the rule. `v2` also carried the first version of 0044, which made PyTorch's prefill 7x slower by itself (section 7).
     The `cr44` build with no rule gave mini-B 11.5 s against 1.56 s.
2. **Off once the process pushed anything**, with 0044 fixed (build `v5`, `card-rule-data/after-v5/`).
   - moe-cublas-grouped went from 0.24x to 0.80x the host (0.0551 s).
   - The mini-Ergo rows stayed as with `cr`.
   - But Ollama lost: smollm2:135m's warm prefill fell to 368 tok/s against 504 with `cr`, and granite's first-request prefill to 98 against 120.
   - `VGPU_HOST_GPU_PTX_BUY=0` on the same build gave back 510 (`card-rule-data/ptx-buy-ollama-ab.jsonl`, two alternating runs).
   - With `VGPU_HOST_GPU_LOG=1` the rule held 39 launches of Ollama's small kernels (`convert_unary`, `rms_norm`, `rope_norm`) while 8492 others
     ran on the card. So its "nothing pushed yet" test did not see Ollama's card work.
3. **Off once anything ran on the card or was pushed** (build `v6`, single runs).
   - The same Ollama loss: 366 against 499 tok/s.
   - Why the rule still fired there was not found.

The final 0036 has no such rule; moe-cublas-grouped stays at 0.25x.


## 4. (iii) Two paths for one launch: the order switches

When two turbo paths can take the same launch, an order switch picks which one is tried first:

- **MXFP4** (`VGPU_HOST_GPU_FP4_ORDER`): patch 0030's host MXFP4 decode or 0034's card MXFP4 kind;
- **PTX kernels** (`VGPU_HOST_GPU_PTXK_ORDER`): patch 0031's host PTX kernels or 0032's own PTX kernels on the card.

Both orders were measured with `scripts/r18/vars-order.sh` on build `cr` (0036), five rounds, `card-rule-data/order/`. `card_fp4card` / `card_fp4host` set `VGPU_HOST_GPU_FP4_ORDER`, `card_ptxkcard` /
`card_ptxkhost` set `VGPU_HOST_GPU_PTXK_ORDER`, `host` is turbo with no card:

| workload | metric | card_fp4card | card_fp4host | card_ptxkcard | card_ptxkhost | host |
|---|---|---:|---:|---:|---:|---:|
| bench_fp4-gemm | kernel_s | 0.025 (0.024 to 0.025) | 0.025 (0.024 to 0.025) |  |  | 0.025 (0.024 to 0.025) |
| bench_fp4-gemv | kernel_s | 0.031 (0.031 to 0.031) | 0.03 (0.03 to 0.03) |  |  | 0.031 (0.031 to 0.031) |
| fp4x-16 | kernel_s | 0.1099 (0.1087 to 0.1108) | 0.09868 (0.09703 to 0.09909) |  |  | 0.09834 (0.09714 to 0.09883) |
| fp4x-4 | kernel_s | 0.06544 (0.06453 to 0.06572) | 0.05147 (0.05128 to 0.05157) |  |  | 0.05189 (0.05125 to 0.05232) |
| ollama-granite3.1-moe | prefill2_tps |  |  | 1341 (1295 to 1438) | 1144 (1139 to 1215) | 19.66 (19.6 to 19.76) |
| ollama-granite3.1-moe | decode2_tps |  |  | 20.63 (20.43 to 20.91) | 9.414 (9.36 to 9.494) | 9.111 (9.066 to 9.187) |
| ollama-granite3.1-moe | prefill_tps |  |  | 120.3 (119.9 to 120.5) | 146.2 (145.1 to 147.8) | 16.73 (16.7 to 16.84) |
| ollama-granite3.1-moe | decode_tps |  |  | 11.69 (11.58 to 12.1) | 7.083 (7.067 to 7.217) | 9.063 (9.048 to 9.145) |
| ollama-granite3.1-moe | load_s |  |  | 3.26 (3.24 to 3.52) | 3.13 (3.11 to 3.14) | 9.19 (8.93 to 9.2) |
| ollama-smollm2 | prefill2_tps |  |  | 504.4 (490.6 to 520.9) | 512.9 (510.6 to 526.1) | 110.3 (110.2 to 110.6) |
| ollama-smollm2 | decode2_tps |  |  | 43.9 (43.29 to 44.33) | 43.98 (43.57 to 44.34) | 2.297 (2.237 to 2.309) |
| ollama-smollm2 | prefill_tps |  |  | 129.4 (127.7 to 130.4) | 131.4 (129.1 to 132.1) | 98.36 (98.27 to 98.61) |
| ollama-smollm2 | decode_tps |  |  | 20.09 (19.7 to 20.41) | 20.3 (20.16 to 20.5) | 2.268 (2.262 to 2.291) |
| ollama-smollm2 | load_s |  |  | 2.21 (2.17 to 2.21) | 2.21 (2.2 to 2.21) | 1.94 (1.93 to 1.95) |

- **MXFP4: host first.** It is the default (`kFp4OrderHostDefault = true`).
  - The host path is never slower than the host alone: gemv 0.030 s against 0.031 s, fp4x-4 0.0515 s against 0.0519 s.
  - The card's MXFP4 kind first loses: fp4x-4 0.0654 s, fp4x-16 0.110 s.
  - (bench_fp4 gemv is 0.031 s either way: with 0036's rates the card's kind is not taken there.)
- **PTX kernels: card first.** It is the default (`kPtxkOrderHostDefault = false`).
  - Ollama granite decodes at 20.6 tok/s card-first against 9.4 host-first (warm), and 11.7 against 7.1 on a fresh server.
  - The host-first order is faster only on granite's prefill of a fresh server (146 against 120 tok/s) and is slower on its warm prefill
    (1144 against 1341).
  - smollm2:135m is the same either way within the ranges.


## 5. Native card, simple, turbo host, turbo with card

The same programs on the RTX PRO 6000 with no simulator at all (`scripts/r18/native.py`), against the simulator rows of section 1 (after).
Ollama v0.21.0 with `granite3.1-moe:1b` and `smollm2:135m` (the `smollm2` rows of the other tables are this 135M model); warm prefill and decode
(the second request to a loaded model), 3 runs. mini-Ergo in PyTorch (the rig's `torch-cu13` venv) on the card (`--device cuda`), the same
`mini_ergo.py` and arguments, two warm-up runs then 3 runs. The simulator columns are the medians of the `cr` table (`after-table.md`; within 3 % of `v7`'s on these rows). Raw: `card-rule-data/native/`.

| workload | metric | native card | simple | turbo, host alone | turbo, with card | native / turbo with card |
|---|---|---:|---:|---:|---:|---:|
| mini-A | prefill_tps | 36.05 | 46.06 | 100 | 98.57 | 0.4x |
| mini-A | decode_tps | 67.21 | 16.33 | 26.58 | 24.77 | 2.7x |
| mini-B | prefill_tps | 71.63 | 29.76 | 83.76 | 81.61 | 0.9x |
| mini-B | decode_tps | 40.86 | 4.345 | 9.91 | 9.383 | 4.4x |
| mini-larger | prefill_tps | 19.22 | 3.86 | 32.04 | 24.96 | 0.8x |
| mini-larger | decode_tps | 38.79 | 3.072 | 8.67 | 14.59 | 2.7x |
| mini-h4096-decode | prefill_tps | 19.24 | 3.85 | 32.13 | 25.16 | 0.8x |
| mini-h4096-decode | decode_tps | 70.93 | 3.109 | 9.06 | 17.22 | 4.1x |
| mini-h8192-decode | prefill_tps | 18.06 | 0.66 | 13.1 | 10.16 | 1.8x |
| mini-h8192-decode | decode_tps | 82.4 | 0.865 | 2.97 | 10.98 | 7.5x |
| mini-h4096-p256 | prefill_tps | 147.8 | 15.24 | 96.05 | 102 | 1.4x |
| mini-h4096-p256 | decode_tps | 22.49 | 2.735 | 7.451 | 10.66 | 2.1x |
| mini-h8192-p256 | prefill_tps | 148.5 |  | 37.54 | 47.72 | 3.1x |
| mini-h8192-p256 | decode_tps | 22.19 |  | 2.807 | 5.206 | 4.3x |
| ollama-granite3.1-moe | prefill2_tps | 2.656e+04 | 10.98 | 19.74 | 1419 | 18.7x |
| ollama-granite3.1-moe | decode2_tps | 666.9 | 0.4343 | 9.031 | 20.52 | 32.5x |
| ollama-smollm2 | prefill2_tps | 4.856e+04 | 50.77 | 110.8 | 504.4 | 96.3x |
| ollama-smollm2 | decode2_tps | 947.6 | 1.828 | 2.303 | 43.79 | 21.6x |

How to read it:

- **Native prefill is a fresh process's first forward, as in every other column.** It includes PyTorch's start on the card: cuBLAS handles and
  module loading. Most of PyTorch's cu13 kernels have no sm_120 code and are compiled from PTX by the driver.
  - That compile is 15 to 16 s per process with the driver's default 256 MiB cache, which is too small for them (the cache held 315 MiB). The
    first attempt, not kept, measured mini-A's prefill at 3.95 and 4.27 tok/s.
  - `native.py` therefore sets `CUDA_CACHE_MAXSIZE` to 4 GiB and warms the cache twice.
  - Even so, the native prefill of the small configurations is below the simulator's host path. It is not a measure of the card's speed.
- **Native decode is the card's speed.** It is 2x to 8x turbo with the card on mini-Ergo and 22x to 33x on Ollama.
  The p256 rows decode only 2 tokens, so their decode is one step after the prefill.
- Ollama native: granite decodes at 667 tok/s warm and smollm2:135m at 948, against 20.5 and 43.8 in turbo with the card.


`smollm2:135m`'s decode in the simulator (both modes) is a measurement of 1 or 2 tokens: under the simulator the model stops after one or two
tokens (round 17, `turbo/docs/ergo-ptxjit.md`, "smollm2:135m stops after one token"; round 23 found the cause, llama.cpp's fused gate/up kernel launched in place, not flash attention: `turbo/docs/ergo-flash.md`), while the native run decodes the full answer. Its
native-vs-simulator decode ratio is therefore not comparable; its prefill ratio is.

## 6. Checks, crash loop and simple-mode proof

On build `v7` (the turbo layer at the head of the branch), `scripts/r18/checks.sh`, `card-rule-data/checks-v7/`:

| check | result |
|---|---|
| `scripts/r17/unit.sh` (turbo unit tests, incl. `test_turbo_card_rates` 12 cases, `test_turbo_merc_image` 3) | 76/76 passed |
| ctest `test_turbo_*`, `test_host_gpu_*`, gates | 46/46 passed |
| `scripts/r15/card_gemm_check.sh` (cuBLAS products on the card against the host, 3 passes) | `bad=0` three times |
| `scripts/r17/cardops_check.sh` part 1, attention | 16 of 17 cases on the card, none over the bound (worst 54 ulp) |
| `cardops_check.sh` part 2, MXFP4 | FAIL, as on the round 17 stack (`checks-final/`): the kind is never trusted on sm_120; checksums equal in every mode |
| `cardops_check.sh` part 3, cuBLASLt | FAIL on the two 1-row products: they now stay on the host by the measured rule (section 3); not a fault |
| `e2e_host_gpu_stub`, `e2e_host_gpu_multi_stub` | passed |
| `e2e_host_gpu` with the sm_120 profile | 14 FAIL lines (21 before 0044): see section 7 |

- **Crash loop** (`scripts/r17/crash_loop.sh`, 200 fresh PyTorch processes with the card): 200 of 200 exit 0 on `cr`, on `cr44` and on `v7`
  (`card-rule-data/crash/`).
- **Simple mode and card-less turbo keep their bits.** `scripts/r18/prove36.sh` runs `scripts/r6prove/prove.sh` (16 whole programs and the
  19 bench_turbo kernels, each in simple and in turbo, the shims run directly so no card is used) on `final` and on `v7` (and before on `cr44`, the same result).
  - Result: 140 files (the D2H hash and the counters of each run) compared, 0 different, every run exit 0 (`card-rule-data/prove-v7/`, and `prove/` for
    `cr44`, with the hashes and a sha256 of every file).
  - The only engine changes 0036 makes outside host-GPU mode are the image view (`ImageBytes`, the same bytes) and the skipped copy under
    `VGPU_HOST_GPU=off`.
- On `cr` (0036 alone) the same checks gave the same results (`checks-cr2/`), except `test_turbo_merc_image`. That test fails there because
  the test file is in `turbo/files` while 0044 is not applied, which is the bug it was written to catch.


## 7. Patch 0044: wrong results with an sm_100+ card, and no exact set on sm_120

`e2e_host_gpu` with `VGPU_HOST_GPU_TEST_PROFILE=nvidia/rtx-pro-6000-server` on this card failed on the round 17 stack (and on `cr`).
There were two independent faults:

**(b) Turbo: "kernels with module variables on the card change the output".**

- **Where.** The launch is `host_gpu_vars`' `with_vars` (and every kernel of a module with a `__device__` variable).
  The variable was `dev_acc`.
  - A copy of the test kernel (`dbg.cu`) gave the same output natively and in the simulator.
  - Under turbo with the card the output differed: every read of `dev_acc` gave 0 and every write was lost, while the constants were right.
- **Why.** A CUDA 13 cubin for sm_100 and later carries two code forms:
  - the SASS sections;
  - "Mercury" sections (`.nv.capmerc.text.*`, `.nv.merc.*`). These have their own relocation tables: section type `0x70000082`, entry type
    `0x10000 | the plain type`, against their own symbol table `.nv.merc.symtab` (type `0x70000085`).
- **What went wrong.** The driver applies those tables when it loads the image.
  - `readelf` of the test's sm_120 cubin shows `dev_acc` twice:
    - in `.rela.nv.constant4`, type 2, which `card_image_at_sim_addresses` (patch sp66) rewrites to the simulator's address;
    - in `.nv.merc.rela.nv.constant.pic`, type 65538, which it did not rewrite.
  - So the driver wrote its own copy's address into bank 4, over the simulator's.
  - The kernel then worked on the driver's copy of the variable, which nobody else reads or writes.
- **Fix.**
  - `host_gpu_image.hpp` applies the Mercury tables the same way: 24-byte entries, the symbol table's type checked, the `0x10000` bit masked off.
  - A Mercury symbol whose section is not a variable section is found by name in the plain symbol table; both tables share one string table.
  - A Mercury relocation of a variable into Mercury code is refused, so that kernel stays in the simulator; it was not seen in any program here.
- **Result.** With 0044 the test kernel's output in turbo with the card equals the native output, word for word:
  `vars 0: out 50292c2ecb57b125 acc 94c90f5302222725`. Without 0044 it was `out 93085218d228f325 acc 3db89515168faf25`.
- **A cost found later.** The first version of the fix (build `cr44`) looked a Mercury symbol up by name in the plain table for every
  Mercury relocation that was not a variable. That is almost every entry of a PyTorch cubin, so the lookup was quadratic: mini-B's prefill took
  11.5 s against 1.56 s without 0044 (single runs).
  - The final 0044 indexes the plain tables' variables once per image, and only for symbols of Mercury data sections (`.nv.merc.nv.*`).
  - With it mini-B's prefill is 1.58 s; the test kernel's output still equals the native one.
  - The checks of `cr44` (section 6, `checks-cr44/`) are of the first version; those of `v7` are of the final one.
- **Test that would have caught it.** `tests/unit/test_turbo_merc_image.cpp`, wired into `.github/workflows/turbo.yml`.
  - It builds an ELF with the sm_120 layout: plain and Mercury SYMTAB and rela tables, bank 4 in both forms.
  - It checks that both banks get the simulator's address of the variable.
  - It checks that a Mercury relocation into Mercury code is refused.
  - It needs no card, so it runs in CI.
  - `e2e_host_gpu` with the sm_120 profile also catches it on a card.

**(a) Exact parts: "LDCU ... not in exact set".**

sm_100 replaced sm_90's `ULDC` (uniform load from a constant bank) with `LDCU`. Every sm_120 kernel loads its parameters with it.
`LDCU` was missing from the exact set (`exact_mnemonic_allowed`), so exact mode sent no sm_120 kernel to the card. 0044 adds it.

- **Not a test-profile gap.** The profile is right; the card really is sm_120.
- **Not a gap in the simulator's engine.** The public engine decodes and runs `LDCU` already; the simple-mode results here are right.
- **An enterprise exact-set gap.** The exact set is part of the host-GPU layer, `turbo/files/include/vgpu/host_gpu.hpp`, which the public engine
  does not have. So the fix does not belong in the public engine.
- **Why it is safe.** `LDCU` is a plain load: the card and the simulator read the same constant bank, so it cannot change bits.

**`e2e_host_gpu` with the sm_120 profile, after 0044** (`checks-v7/e2e-e2e_host_gpu.log`, the same as `checks-cr44/`; against `checks-cr2/`
without it): 21 FAIL lines
become 14.

- **Now pass:**
  - every module-variable check, in turbo ("kernels with module variables on the card change the output") and in exact verify;
  - the `LDCU` refusals (`with_vars`, the texture and graph checks).
- **Still fail.** These are exact-set gaps of sm_120 code, not wrong results:
  - `through_pointer` is refused on `HFMA2 R9, -RZ, RZ, 0, 1.78813934326171875e-07`. That is sm_120's way to load a constant into a register,
    and the exact set has no rule for it.
  - The square-root idioms (`sqrt`, `sqrtdiv`) are not recognised in sm_120's code.
  - As a result, the checks that need exact-set kernels on the card fail: fewer than 8 launches on the card, the persistent run, the samples
    with the driver up (`two`, `twoshort`).
  - These were not worked on; they belong with the exact set's sm_120 support (enterprise layer).


**sm_86 / sm_89 profiles.** The test cannot run here under them, by its design. It compiles its programs with `-arch=sm_<card's cc>` and needs the simulated profile to
be the card (`run_host_gpu.sh`). With `VGPU_HOST_GPU_TEST_PROFILE=nvidia/a10g` or `nvidia/l40s` on this card, every run stops at its first
kernel, on `final` and on `cr44` alike: "has neither SASS this GPU runs nor PTX it can JIT (SASS for sm_120, PTX for sm_120; this device is
sm_86)" (`card-rule-data/profiles/`).

What does show the fault is sm_100+ only is the cubins themselves. `host_gpu_vars.cu` compiled with CUDA 13.2's nvcc for each architecture:

| arch | Mercury sections | Mercury relocation tables |
|---|---:|---:|
| sm_86, sm_89, sm_90 | 0 | 0 |
| sm_100, sm_120 | 21 | 2 |

So an sm_86 or sm_89 card's image has only the plain tables, which sp66 already applied. Round 17's `e2e_host_gpu` run on an L40S (sm_89) passed
in full (`turbo/docs/ergo-bigcard.md`); no sm_86 card was used in this round. A card of sm_100 or later (B200, GB200, RTX 50, RTX PRO 6000) needs 0044.

## 8. What was not tested

- **Untested cards.** No card other than this RTX PRO 6000 (sm_120) was used in round 18.
  - 0036's rules were measured only here; the rates are measured per process, so they adapt, but the size policy's constants were not re-tuned.
  - 0044 was not run on an sm_100 card (B200). The cubin layout is the same as sm_120's (table above).
- **Not covered by the timed rows.** Multi-GPU runs, AMD, exact mode's speed, and programs with a history directory from an older build.
  The history's program digest changed (sampled).
- **Seven rows still lose to the host alone by more than 10 %** (section 1). There are also the swa and fresh-Ollama rows that are slower than before.
- **Exact set on sm_120** (`HFMA2` constant loads, the square-root idioms): not worked on.
- **The PTX rent-or-buy** was tried three ways and taken back (section 3). Why the last version still held kernels back in Ollama was not
  found.
- **The native prefill numbers** include PyTorch's first-forward start on the card (section 5).
- **Ranges.** The single-run development numbers of sections 2, 3 and 7 have no ranges; the tables of sections 1 and 4 do.
- **The first run of a new build.** With the card, the first process of a newly built tree ran mini-B's prefill in 1.91 s, and every later one
  in about 1.57 s. This was seen on `v4`, `v5` and `v7`, single runs. The cause is not known (a fresh history is a guess, not checked). In the
  tables it is at most one round of five.


## 9. Notes for the fold

- Patch numbers 0037 to 0043 belong to round 18's other parts; 0036 and 0044 apply on 48eb98f2 alone and in glob order with the others as long as
  no other part edits the same hunks of `src/runtime/host_gpu.cpp` (`Impl::launch`'s start, the summary line) or `src/runtime/runtime.cpp`
  (`Device::launch`'s copy path).
- 0044 is independent of 0036 (it touches only `host_gpu_image.hpp` and `host_gpu.hpp`) and fixes wrong results on every sm_100+ card;
  fold it even if 0036 is held.
- `scripts/r17/cardops_check.sh`'s MXFP4 part fails on this sm_120 card on the round 17 stack already (`card-rule-data/checks-final/`) and with 0036:
  the checksums of simple, host and card are equal (bench_fp4 and the mutant), but 0034's MXFP4 kind is never trusted (`learn_runs=6 trusted=0`), so
  "the kernel was not trusted" and "the mutant was not rejected". Not a wrong result; the check was written on an L40S. Not looked into further.
- 0036 changes the summary line `host_gpu_policy:` (adds `kept_early=`) and adds `host_gpu_rates:`. Scripts that parse the summary by position
  need a look.
- New switches, all on by default:
  - `VGPU_HOST_GPU_LAZY_IMAGES`, `VGPU_HOST_GPU_EARLY_POLICY`, `VGPU_HOST_GPU_TURBO_COPY`, `VGPU_HOST_GPU_RATES`: 0 = round 17's behaviour;
  - `VGPU_HOST_GPU_FP4_ORDER`, `VGPU_HOST_GPU_PTXK_ORDER`: host or card.
- `scripts/r18/` holds the drivers of every table here:
  - `table_runs.sh` with `vars-*.sh`;
  - `native.py`, `checks.sh`, `prove36.sh`;
  - `after_all.sh`, `after_final.sh` and `after_v7.sh` (the rig chains; `after_v7.sh` is the final one);
  - `after_v2.sh`, `after_v5.sh` and their `vars-after-*.sh` (the taken-back attempts).
- 0044's unit test (`test_turbo_merc_image`) checks the relocations, not the speed. Building the index once per image is what keeps
  PyTorch's prefill as without 0044; a timing test in CI would be flaky, so the `mini-B` row of section 1 is the check.

