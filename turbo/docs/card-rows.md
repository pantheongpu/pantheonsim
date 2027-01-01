# Card rows: the rows where turbo with a card still lost to turbo on the host alone (round 23, patch 0050)

Rig: g7e.4xlarge (eu-central-1), RTX PRO 6000 Blackwell Server Edition (sm_120, 96 GB), 16 vCPUs, CUDA 13, driver as in
`card-rows-data/checks/machine.txt`. Every number below was measured on that one machine. Builds:

- `base`: main at 4598a7f6 (the turbo layer up to patch 0049), the "before" column (`card_before`);
- `fin`: `base` + patch 0050, the branch head, the "after" column (`card_after`), and also `host`, `host_again` and `simple`;
- `v5`: round 18's PTX rent-or-buy build (section 4), rebuilt here to find why it lost.

Variants: `host` (turbo with the card hidden from the launcher, `VGPU_ENTERPRISE_NVIDIA_DEV=/nonexistent`: turbo on the host alone), `host_again`
(the same again: the A/A control), `card_before` and `card_after` (turbo with the card, the launcher's defaults), `simple` (simple mode). Five
alternating rounds (`scripts/r18/table_runs.sh` with `scripts/r23/vars-r23.sh`, `scripts/r18/table.py`), every process pinned to vCPUs 0-15,
`VGPU_MEMO=0`; each cell is the median with the range of the five in brackets. Script for the whole run: `scripts/r23/fin.sh`. Raw data:
`card-rows-data/`.

## Summary

- **The named rows now win or tie** (`card_after/host`, before in brackets as `card_before/host`):
  - first forward (prefill) at h4096 1.19x (0.75x), h8192 1.32x (0.62x), `larger` 1.19x (0.75x);
  - `h1024-p256` prefill 1.08x (0.73x);
  - `h2048-p256` prefill 1.06x (0.88x), decode 0.97x (0.79x): 17.77 (17.63 to 18.13) against the host's 18.36 (18.34 to 18.74), 3 % short,
    just outside the A/A control's 1 % on this row;
  - `moe-cublas-grouped` 0.98x (0.25x), as the A/A control's 0.98x on that row.
- **Every other row where the card won still wins, most by more than before**: the h4096/h8192/`larger` decodes 1.67x to 4.61x (1.24x to 3.06x),
  their p256 prefills 1.34x and 1.56x (1.05x, 1.11x), Ollama's first request after a fresh server (smollm2 prefill 161.9 against 131.5 tok/s,
  decode 24.18 against 20.41; granite prefill 140.1 against 121.8, decode 13.41 against 11.85), the load times (smollm2 1.93 s against 2.17 s,
  granite 2.97 s against 3.23 s). swa unchanged (3.20x and 2.31x; not worked on).
- **Rows still below the host**, all better than before: the small-model decodes mini-A 0.95x (0.76x), mini-B 0.95x (0.82x), h1024 0.96x (0.67x),
  h1024-p256 0.95x (0.74x); fp4x 0.99x; moe-cublas 0.98x (A/A 1.00x); the Ollama load times 0.82x (granite) and 0.95x (smollm2): not investigated.
- **One row got worse than before: smollm2's warm prefill**, 488.0 (478.7 to 491.4) against 518.6 (502.7 to 525.1) tok/s, 6 %. Still 3.71x the
  host. Section 5: it is PushRent (2.3); with `VGPU_HOST_GPU_PUSH_RENT=0` it is 512.8 against `base`'s 506.0. Its cause was not found.
- **Round 18's loss is explained** (section 4): the process's first push was charged to the PTX kernel that carried it, for good.
- **Bits**: simple mode and card-less turbo, 140 files, 0 different. Unit tests 92/92 and 62/62 on the rig; `cardops_check.sh` the same 6 FAIL lines as `base`, `e2e_host_gpu` the 14 known sm_120 FAIL lines (section 6).

## 1. Table

`card_after/host` is the goal's ratio: 1.00x or more means turbo with the card is not slower than turbo on the host alone. `host_again/host` is the
A/A control: from 0.98x to 1.03x on every row, so a ratio within about 3 % of 1.00x is noise. The rows the task named are the mini-Ergo `prefill_tps`
rows of h4096, h8192 and `larger` (their first forward), `mini-h1024-p256` prefill, `mini-h2048-p256` prefill and decode, and `moe-cublas-grouped`.

| workload | metric | card_after | card_before | host | host_again | simple | card_after/host | card_before/host | host_again/host |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bench_fp4-gemm | kernel_s | 0.027 (0.027 to 0.028) | 0.027 (0.027 to 0.027) | 0.027 (0.027 to 0.028) | 0.027 (0.027 to 0.028) | 0.273 (0.273 to 0.274) | 1.00x | 1.00x | 1.00x |
| bench_fp4-gemv | kernel_s | 0.031 (0.03 to 0.031) | 0.031 (0.03 to 0.033) | 0.031 (0.03 to 0.031) | 0.03 (0.03 to 0.031) | 2.838 (2.833 to 2.841) | 1.00x | 1.00x | 1.03x |
| fp4x-16 | kernel_s | 0.09689 (0.09658 to 0.09819) | 0.09681 (0.09646 to 0.09933) | 0.09628 (0.09422 to 0.09646) | 0.09437 (0.09413 to 0.09652) |  | 0.99x | 0.99x | 1.02x |
| fp4x-4 | kernel_s | 0.05125 (0.05057 to 0.05167) | 0.05134 (0.05067 to 0.052) | 0.05061 (0.05039 to 0.05082) | 0.05044 (0.0501 to 0.05098) | 2.858 (2.853 to 2.86) | 0.99x | 0.99x | 1.00x |
| mini-A | decode_tps | 32.03 (31.55 to 32.65) | 25.54 (25.02 to 25.86) | 33.55 (33.23 to 33.68) | 33.7 (33.15 to 33.83) | 16.72 (16.53 to 16.86) | 0.95x | 0.76x | 1.00x |
| mini-A | prefill_tps | 114.1 (113.6 to 114.6) | 100.2 (99.98 to 100.6) | 103.7 (102.7 to 103.8) | 103.2 (102.9 to 103.5) | 47.42 (47.26 to 47.46) | 1.10x | 0.97x | 0.99x |
| mini-B | decode_tps | 10.74 (10.5 to 10.86) | 9.241 (9.168 to 9.5) | 11.28 (11.17 to 11.34) | 11.38 (11.18 to 11.55) | 4.485 (4.394 to 4.563) | 0.95x | 0.82x | 1.01x |
| mini-B | prefill_tps | 102.1 (102 to 102.4) | 82.46 (81.95 to 82.63) | 84.76 (84.3 to 85.17) | 85.11 (84.5 to 85.59) | 30.75 (30.2 to 31.44) | 1.20x | 0.97x | 1.00x |
| mini-h1024-decode | decode_tps | 49.81 (49.38 to 50.59) | 34.53 (33.96 to 34.7) | 51.79 (51.44 to 52.48) | 52.08 (50.83 to 52.52) | 24.2 (24.01 to 24.42) | 0.96x | 0.67x | 1.01x |
| mini-h1024-decode | prefill_tps | 72.11 (71.88 to 72.5) | 65.43 (64.97 to 65.52) | 71.38 (71.07 to 72.08) | 71.37 (71.04 to 71.88) | 27.64 (27.55 to 27.69) | 1.01x | 0.92x | 1.00x |
| mini-h1024-p256 | decode_tps | 28.25 (27.69 to 28.43) | 22.06 (21.65 to 22.25) | 29.84 (29.45 to 30.32) | 29.96 (29.07 to 30.16) | 16.81 (16.58 to 17.18) | 0.95x | 0.74x | 1.00x |
| mini-h1024-p256 | prefill_tps | 333.6 (331.8 to 337.3) | 225.9 (224.6 to 227) | 307.6 (305 to 309.2) | 307.4 (306.7 to 308.4) | 128.1 (127.8 to 128.8) | 1.08x | 0.73x | 1.00x |
| mini-h2048-decode | decode_tps | 34.58 (33.64 to 34.77) | 24.83 (24.5 to 24.96) | 33.09 (31.31 to 33.65) | 32.97 (31.83 to 33.11) | 12.1 (11.68 to 12.21) | 1.05x | 0.75x | 1.00x |
| mini-h2048-decode | prefill_tps | 57.62 (56.69 to 57.7) | 50.88 (50.67 to 51.25) | 56.37 (56.29 to 56.67) | 56.24 (56.05 to 56.52) | 10.26 (10.12 to 10.34) | 1.02x | 0.90x | 1.00x |
| mini-h2048-p256 | decode_tps | 17.77 (17.63 to 18.13) | 14.57 (14.46 to 14.7) | 18.36 (18.34 to 18.74) | 18.46 (18.22 to 19.11) | 8.704 (8.653 to 8.837) | 0.97x | 0.79x | 1.01x |
| mini-h2048-p256 | prefill_tps | 200.8 (200.2 to 201.2) | 166.8 (166.1 to 168.1) | 189.3 (188.7 to 191.5) | 190.5 (188.7 to 191.4) | 52.47 (51.2 to 52.67) | 1.06x | 0.88x | 1.01x |
| mini-h4096-decode | decode_tps | 24.44 (24.22 to 24.53) | 17.12 (17.03 to 17.17) | 11.16 (11.06 to 11.41) | 11.17 (11 to 11.25) | 3.177 (3.143 to 3.185) | 2.19x | 1.53x | 1.00x |
| mini-h4096-decode | prefill_tps | 40.69 (40.4 to 40.87) | 25.61 (25.19 to 25.72) | 34.24 (34.14 to 34.6) | 34.3 (34.11 to 34.48) | 3.88 (3.82 to 3.91) | 1.19x | 0.75x | 1.00x |
| mini-h4096-p256 | decode_tps | 14.39 (14.34 to 14.41) | 10.71 (10.57 to 10.77) | 8.62 (8.516 to 8.654) | 8.64 (8.561 to 8.73) | 2.732 (2.69 to 2.805) | 1.67x | 1.24x | 1.00x |
| mini-h4096-p256 | prefill_tps | 130.6 (129.8 to 131.2) | 102.5 (102 to 102.6) | 97.8 (97.65 to 98.05) | 97.93 (96.89 to 98.79) | 14.96 (14.82 to 15.05) | 1.34x | 1.05x | 1.00x |
| mini-h8192-decode | decode_tps | 16.57 (16.07 to 16.74) | 11.02 (10.93 to 11.24) | 3.594 (3.591 to 3.612) | 3.594 (3.583 to 3.641) | 0.87 (0.858 to 0.876) | 4.61x | 3.06x | 1.00x |
| mini-h8192-decode | prefill_tps | 22.5 (20.58 to 22.87) | 10.51 (10.4 to 10.62) | 17.04 (16.99 to 17.16) | 17.16 (16.98 to 17.21) | 0.65 (0.65 to 0.66) | 1.32x | 0.62x | 1.01x |
| mini-h8192-p256 | decode_tps | 9.107 (9.041 to 9.219) | 5.533 (5.508 to 5.569) | 3.261 (3.243 to 3.277) | 3.26 (3.228 to 3.269) |  | 2.79x | 1.70x | 1.00x |
| mini-h8192-p256 | prefill_tps | 67.7 (67.62 to 67.81) | 48.15 (47.78 to 48.42) | 43.31 (43.29 to 43.46) | 43.62 (42.9 to 43.8) |  | 1.56x | 1.11x | 1.01x |
| mini-larger | decode_tps | 21.84 (21.6 to 22.04) | 14.32 (14.19 to 14.42) | 10.89 (10.78 to 10.93) | 10.83 (10.76 to 10.94) | 3.154 (3.106 to 3.182) | 2.00x | 1.31x | 0.99x |
| mini-larger | prefill_tps | 40.86 (40.74 to 41.14) | 25.8 (25.65 to 25.81) | 34.23 (33.9 to 34.47) | 34.29 (34.04 to 34.38) | 3.88 (3.85 to 3.93) | 1.19x | 0.75x | 1.00x |
| moe-cublas-grouped | kernel_loop_s | 0.0437 (0.0436 to 0.0457) | 0.1718 (0.1708 to 0.1806) | 0.0429 (0.0427 to 0.0432) | 0.0439 (0.0428 to 0.044) | 1.535 (1.53 to 1.56) | 0.98x | 0.25x | 0.98x |
| moe-cublas | kernel_loop_s | 0.0445 (0.0442 to 0.0446) | 0.0442 (0.0441 to 0.0448) | 0.0438 (0.0436 to 0.044) | 0.0437 (0.0436 to 0.0439) | 1.528 (1.527 to 1.545) | 0.98x | 0.99x | 1.00x |
| ollama-granite3.1-moe | prefill2_tps | 1310 (1303 to 1454) | 1371 (1316 to 1453) | 81.29 (80.8 to 81.29) | 81.3 (81.16 to 81.51) | 11.6 (11.13 to 11.96) | 16.12x | 16.87x | 1.00x |
| ollama-granite3.1-moe | decode2_tps | 20.68 (20.66 to 20.93) | 20.7 (20.3 to 20.84) | 13.4 (13.32 to 13.44) | 13.29 (13.28 to 13.38) | 0.4702 (0.4395 to 0.502) | 1.54x | 1.55x | 0.99x |
| ollama-granite3.1-moe | prefill_tps | 140.1 (138.1 to 140.9) | 121.8 (121.6 to 123) | 79.34 (79.16 to 79.73) | 79.37 (79.08 to 79.5) | 10.05 (9.592 to 10.42) | 1.77x | 1.53x | 1.00x |
| ollama-granite3.1-moe | decode_tps | 13.41 (13.22 to 13.83) | 11.85 (11.63 to 12.12) | 13.28 (13.17 to 13.39) | 13.26 (13.25 to 13.39) | 0.4731 (0.4432 to 0.5023) | 1.01x | 0.89x | 1.00x |
| ollama-granite3.1-moe | load_s | 2.97 (2.95 to 3.21) | 3.23 (3.22 to 3.48) | 2.44 (2.44 to 2.69) | 2.43 (2.43 to 2.45) | 14.69 (13.8 to 15.41) | 0.82x | 0.76x | 1.00x |
| ollama-smollm2 | prefill2_tps | 488 (478.7 to 491.4) | 518.6 (502.7 to 525.1) | 131.4 (130.7 to 131.9) | 131.9 (131.4 to 132.2) | 50.63 (45.82 to 53.47) | 3.71x | 3.95x | 1.00x |
| ollama-smollm2 | decode2_tps | 44.38 (43.93 to 44.4) | 44.35 (44.24 to 44.67) | 2.365 (2.335 to 2.371) | 2.359 (2.352 to 2.385) | 1.862 (1.835 to 1.88) | 18.77x | 18.76x | 1.00x |
| ollama-smollm2 | prefill_tps | 161.9 (159.1 to 162.7) | 131.5 (131.2 to 132.3) | 117 (116.5 to 117.5) | 116.8 (116.7 to 117.2) | 41.01 (37.64 to 43.22) | 1.38x | 1.12x | 1.00x |
| ollama-smollm2 | decode_tps | 24.18 (24.09 to 24.24) | 20.41 (20.1 to 20.57) | 2.352 (2.348 to 2.36) | 2.343 (2.341 to 2.353) | 1.858 (1.834 to 1.868) | 10.28x | 8.68x | 1.00x |
| ollama-smollm2 | load_s | 1.93 (1.92 to 1.95) | 2.17 (2.15 to 2.18) | 1.83 (1.81 to 1.84) | 1.83 (1.83 to 1.84) | 2.71 (2.69 to 2.75) | 0.95x | 0.84x | 1.00x |
| swa-32768 | total_s | 0.0739 (0.0733 to 0.0743) | 0.075 (0.0749 to 0.0754) | 0.1706 (0.1697 to 0.1748) | 0.1699 (0.168 to 0.171) | 35.33 (35.23 to 35.37) | 2.31x | 2.27x | 1.00x |
| swa-4096 | total_s | 0.0216 (0.0215 to 0.0217) | 0.0216 (0.0215 to 0.0218) | 0.0692 (0.0681 to 0.0717) | 0.069 (0.0672 to 0.0705) | 3.488 (3.449 to 3.497) | 3.20x | 3.20x | 1.00x |

Units: `*_tps` tokens a second (more is better), `kernel_s`, `kernel_loop_s`, `total_s` and `load_s` seconds (less is better); the ratios are always
oriented so that more than 1.00x means faster than `host`. Ollama: `prefill`/`decode` are the first request after a fresh server start,
`prefill2`/`decode2` the warm request after it.

## 2. What patch 0050 does, and why

Every switch below defaults to on; `=0` gives the round 22 behaviour for that piece. The summary lines at exit (`host_gpu_pipe`, `host_gpu_rent`,
`host_gpu_start`, with `VGPU_HOST_GPU_LOG=1`) say what each did.

### 2.1 Copies to the card through pinned staging (`VGPU_HOST_GPU_PIPE`, `VGPU_HOST_GPU_PIPE_THREADS`)

Every copy to the card was one host thread reading the simulator's bytes into a pageable vector, then `cuMemcpyHtoD` from it. The driver copies
pageable memory again into its own pinned buffer before the DMA: 4.5 to 5.3 GB/s measured (`host_gpu_rates move_gbps`). The mini-Ergo h4096 first
forward pushes 2.4 GiB of weights, so 0.46 s of its time was copying. A copy of 2 MiB or more now goes in 16 MiB blocks through two pinned buffers
(`cuMemHostAlloc`): up to 6 of the simulator's own worker threads (`exec::run_parallel`, idle while the launching thread pushes) read the bytes into
one buffer in 1 MiB slices while the DMA of the other runs (`cuMemcpyHtoDAsync` on the legacy stream, which every later launch and copy is ordered
after). The same bytes go to the same addresses. `push_finish` waits for the last blocks before the launch, so a failed copy fails where it did
before. The buffers are made by the driver start thread, off any launch's clock (pinning them takes about 10 ms, which the measured copy rate had
counted as a slow copy).

A bug found on the way: the worker threads must read as the simulator's own code (`InternalScope`). Without it a worker's read went through the
access gate, which waits for the lock the launching thread holds, and Ollama hung at its first push (spinning at 600 % CPU).

### 2.2 Rent or buy for a module's card image (`VGPU_HOST_GPU_IMAGE_RENT`)

Making a module's card image costs about 3 ns a byte before it is measured, then the measured rate. A
launch of a module with no image yet is kept on the host until the simulator has spent on that module what making the image costs; then the image is
made and the verdict decides as before. A launch predicted to take longer than making the image buys it at once (`ImageRent` in
`files/include/vgpu/host_gpu_rows.hpp`). This is the classic ski-rental bound: never more than twice the better of the two choices.

### 2.3 Rent or buy for a recorded PTX kernel's first push (`VGPU_HOST_GPU_PUSH_RENT`)

moe grouped lost 4x: its `k_swiglu` is a PTX kernel whose first card launch pushes 866 MiB of weights, in a program that runs 0.04 s on the host.
`PushRent` keeps such a launch on the host until the simulator has spent what the push costs at the measured copy rate, once per process. It is also
asked before the verdict, together with "the measured rule would not pay for the push" (`policy_pays`): when both say keep, the launch is kept
without scanning the kernel's PTX for the card (7 to 10 ms for moe's module, which was the rest of moe's loss).

### 2.4 The process's first push is not charged to a PTX kernel (`ptx_charged_push`): round 18's loss

Section 4. (Section 5 is the cost PushRent has on Ollama.)

### 2.5 0041's MoE routing also with a card (`VGPU_HOST_GPU_TURBO_ROUTE`)

Patch 0041 routes a MoE layer's grouped product to the experts that have tokens. It was off when a card was present; it is now on in both cases
(`src/runtime/runtime.cpp`, a small hunk). The card path launches what the route leaves, and `note_simulated` is called on the route's path as on the
others.

### 2.6 The early keep without lookups by name (`VGPU_HOST_GPU_FAST_KEEP`)

A decode token of mini-Ergo h1024 is about 1,100 launches that patch 0036's early policy keeps on the host. Each went through four maps keyed by the
kernel's name (about a hundred characters for a PyTorch kernel, copied into a key for two of them), then the launch checks the simulator also makes:
about a microsecond a launch, 5 % of a token. A kernel the early policy kept once is now remembered by its `EntryFn`, and a later launch is kept by the
same tests on the same values, with the same counts and the same history, without the lookups. Anything that can change the answer is checked every
time (the sass pointer, the module, the name, a module image made since, the size test on this launch's threads, verify and logging, the history
hold); anything else takes the full path. `Runtime::keeps_at_once` lets `Device::launch` skip `check_launch` for such a launch. `note_simulated` uses the cached history and time entries. Outputs and policy counts were the same with and without it.

### 2.7 Faster PTX scans

`scan_ptx_for_card` and `ptx_card_scan` run on every module the first time a kernel of it is asked about. Measured over 127 sm_120 PTX files (the
workloads' own and PyTorch's) with `scripts/r23/scanbench.cpp`: `scan_ptx_for_card` from 32.8 to 14.8 ns a byte (string views for words, statement
splitting in bulk, ASCII class tests in place of the locale's `isalnum`, a used-name set of only the pieces of declared names, the class tests in
order of frequency); `ptx_card_scan` 12 ns a byte, unchanged. A digest of both scans' results is the same for every file in both builds (78 admitted,
49 refused).

### 2.8 Tried and kept off

`VGPU_HOST_GPU_START_NICE` (the driver start thread's niceness, default 0): a positive niceness did not move the fresh-server Ollama rows beyond their
ranges. The knob is kept, at 0.

## 3. Proofs

Simple mode and turbo without a card keep their bits: `scripts/r18/prove36.sh` (it runs `scripts/r6prove/prove.sh`: 16 whole programs and
the 19 `bench_turbo` kernels, each in simple mode and in turbo, through the shims directly, so no card is used; the D2H hash and the counters of
every run) on `base` (`final` in the script, a link to `base`) and on `fin`, then every file of one against the other:

    RESULT final against fin: files=140 different=0 empty_hash_files=0 rc_nonzero_final=0 rc_nonzero_fin=0

(`card-rows-data/prove.txt`; the D2H hash files of both builds in `card-rows-data/prove/`, the counters were compared on the rig and not kept.)

With a card, the outputs of a mini-Ergo h1024 decode with and without `VGPU_HOST_GPU_FAST_KEEP` were the same text, with the same policy counts
(launches kept, early, on the card), measured during development and not kept as a file.

## 4. Round 18's PTX rent-or-buy loss (smollm2 warm prefill 368 against 511 tok/s)

Round 18 (`turbo/docs/card-rule.md` section 3, build `v5`) tried a rent-or-buy rule for a PTX kernel's first card launch and took it back: it cost
Ollama's warm prefill 28 %. The cause, measured on `v5` rebuilt here (smollm2, the warm request after a fresh one, two runs each):

| `v5` build | warm prefill tok/s |
|---|---|
| `v5` | 353, 356 |
| `v5` with the rule off (`VGPU_HOST_GPU_PTX_BUY=0`) | 491, 473 |
| `v5` with the fix below | 474, 446 |
| `v5` with the fix, rule off | 487, 471 |

The rule held nothing in the warm request. Raw data: `card-rows-data/v5-ollama/`
(`v5real.jsonl`, `v5fix.jsonl`). What it changed was which
kernel made the process's first push. Held, the first launches stayed on the host, and the first card launch afterwards was a small
`convert_unary<half,float>`, which pushed everything written so far: 454 to 598 MiB of weights. `ptx_hist` charged that push to that kernel, and a
kernel's charge is renewed only by a card launch, which the charge itself prevents. So `convert_unary` stayed on the simulator for the rest of the
process: 207 launches in each warm prefill. The first push of a process is the weights, not the kernel's own cost, so it is no longer charged
(`ptx_charged_push`, test `ptx_first_push_is_not_charged`). Patch 0050's own `PushRent` (2.3) is that rule's idea with the fix.

## 5. PushRent and smollm2's warm prefill

The table's one row worse than before. Each switch of the patch off in turn, smollm2, three alternating rounds
(`card-rows-data/pushrent-ollama-table.md`):

| variant | warm prefill tok/s | fresh prefill tok/s |
|---|---|---|
| `card_before` (`base`) | 506.0 (500.4 to 516.2) | 130.7 (130.6 to 130.8) |
| `card_after` (`fin`) | 487.7 (474.2 to 488.3) | 162.9 (161.3 to 163.7) |
| `VGPU_HOST_GPU_PUSH_RENT=0` | 512.8 (509.1 to 521.9) | 175.2 (172.6 to 175.4) |
| `VGPU_HOST_GPU_PIPE=0` | 482.0 (472.5 to 489.8) | 153.6 (150.1 to 157.8) |
| `VGPU_HOST_GPU_IMAGE_RENT=0` | 483.7 (477.0 to 488.2) | 161.7 (161.6 to 164.1) |
| `VGPU_HOST_GPU_FAST_KEEP=0` | 480.0 (468.2 to 489.8) | 162.4 (162.1 to 166.0) |
| `VGPU_HOST_GPU_TURBO_ROUTE=0` | 487.5 (478.3 to 489.0) | 161.3 (158.4 to 164.5) |

PushRent holds the first launches of each Ollama runner process (the load request's and the fresh request's: about 160 launches, until the
simulator has spent the 450 to 494 MiB push's 0.08 to 0.1 s), which is its rent and costs the fresh prefill 7 % against no PushRent. It holds nothing
in the warm request. With `VGPU_HOST_GPU_LOG=1` the warm request's decisions were the same launch for launch with and without it (719 kernel
launches and 207 products on the card, the same kernels kept), and the card's kernel and copy times were within 3 ms of each other, yet the request
took 465 ms against 422 ms (`card-rows-data/pushrent-ollama/log-smollm2.jsonl`; the logs were not kept). A whole-machine `perf` profile shows the
simulator's interpreter only in the two hold periods, none in the warm request. Where the other 40 ms go was not found. The switch is kept on: it is
what brings moe grouped from 0.25x to 0.98x, and the row it costs still wins 3.7x over the host.

## 6. Checks

All on `fin`, `scripts/r18/checks.sh` (`card-rows-data/checks/`):

- Unit tests: the `turbo` workflow's list (`scripts/r17/unit.sh`) 92 of 92 pass, every `test_turbo_*` and `test_host_gpu_*` test 62 of 62 pass,
  `test_turbo_card_rows` (patch 0050's 9 tests) among them. (`checks.sh`'s first pass ran before the test targets were built and listed 32 as
  `Not Run`; the targets were then built and both runs repeated: the files are the second run.)
- `card_gemm_check.sh`: `RESULT bad=0`.
- `cardops_check.sh`: 6 FAIL lines, the same 6 lines on `base` (`card-rows-data/checks-base/cardops-check.txt`): the trust test of a kernel, the
  mutant rejection and 4 cuBLASLt shapes that sent no sum to the card. Patch 0050 adds none and fixes none.
- `e2e_host_gpu` with `VGPU_HOST_GPU_TEST_PROFILE=nvidia/rtx-pro-6000-server`: 14 FAIL lines, the 14 sm_120 exact-set gaps the task named (the
  square-root idioms, `through_pointer`'s `HFMA2`, the sampling tests whose kernels are not in the exact set, the persistent copy test). Not worked on.
  `e2e_host_gpu_stub` and `e2e_host_gpu_multi_stub` pass.

## 7. Not tested, or not done

- The 14 `e2e_host_gpu` FAIL lines on sm_120 (the exact-set gaps, optional in the task) were not worked on.
- swa was not worked on specifically; its rows are in the table.
- No B200 or other card: the RTX PRO 6000 only.
- The crash loop (`turbo/docs/card-rule.md` section 6) was not run for this patch.
- `VGPU_HOST_GPU_START_NICE` had no measured effect (2.8).
- The cause of PushRent's 5 % on smollm2's warm prefill (section 5).
- The small-model decode rows (0.95x to 0.96x) were not in the task's list; the fast keep (2.6) took them from 0.67x-0.82x, the rest is not closed.
- granite's warm prefill with and without PushRent was not measured separately (the table: 1310 against 1371 tok/s, ranges overlapping).
