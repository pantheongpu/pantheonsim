# The launch path's bookkeeping with the card as home (round 26, part home, patch 0064)

Turbo mode with a host GPU only. RTX PRO 6000 (sm_120, g7e.4xlarge, eu-central-1). Patch 0064 applies after part E's 0062 (queued card launches,
deferred write maps, CUDA graphs on the card). `engine/` is untouched.

This part first wrote its own single-device queue as patch 0059 on `r25-fold`. Part E's 0062 does the same thing, so the coordinator had this part
rebuilt on E's queue as 0064. 0064 keeps only what E does not have:
- the per-launch bookkeeping cuts;
- a cache of each kernel's card function;
- a wait for the queue at the program's own synchronize.

Section 4 has the measurements of 0059 standalone. They are labelled as such, and they show what a queue plus the bookkeeping cuts give over r25-fold.
Section 3 has 0064's measurements over 0062.

Summary.
- **0064 over 0062, Ollama with E's graphs on (the default).** Warm decode2 is unchanged: granite 350.9 vs 354.9/352.6 (0062 and its A/A),
  smollm2:latest 379.1 vs 375.1/378.4, 135m 455.9 vs 457.3/460.2. The graph replay is one `cuGraphLaunch` per token and never enters the launch path.
  - First decode (graphs not built yet): +4% granite, +15% 135m, +9% latest.
  - Warm prefill: smollm2:latest 4,867 vs 3,464 tok/s (+41%), granite +5% to +11%, 135m +6%.
- **With graphs off (`VGPU_HOST_GPU_GRAPH=0`, every launch through the launch path).** 0064 makes warm decode 2.1x to 2.5x faster:
  - granite 125.6 vs 51.4;
  - 135m 123.2 vs 59.0;
  - latest 152.1 vs 60.9.
- **Text.** Identical across all five variants and all 25 runs of each model (one text per model).
- **0059 standalone on r25-fold (section 4).** Its own queue plus the same cuts made warm decode 6.5x faster than r25-fold with the card (granite 135.0
  vs 20.8, latest 162.5 vs 24.7, 135m 171.4 vs 44.4), still 3x to 6x under native.
- **Error against the simulator (`VGPU_HOST_GPU_VERIFY=1`).** Measured on every Ollama model (0064) and on five mini-Ergo rows (0059); table in
  section 3.3. No NaN, no crash, sensible text.
- **Simple mode and card-less turbo.** Unchanged: 140 of 140 hash and counter files identical between 0062 and 0064 (section 3.4).

## 1. What 0064 changes

With 0062's queue a launch no longer waits for the card. What is left per launch is the launch path's own CPU work. In smollm2:135m's decode, every
one of about 600 launches per token walked every tracked allocation several times. Ollama uses VMM, which gives one entry per mapping; PyTorch's mini-A
has 2,019 entries. The cuts below are on by default; `VGPU_HOST_GPU_HOME_FAST=0` turns them all off.

- **Push walk.** The push walks only the allocations that `update_slot` noted since the last push: an allocation whose chunks became the simulator's.
  Every change of a chunk's state outside the launch path ends in `update_slot`, so the list is complete.
  - `sync_tracking` and a free move `home_epoch`. After either, the next push walks every allocation again, because entries may have gone and new ones
    are all `Host`.
  - An allocation with nothing to push is skipped. `Residency::card_prepare` used to walk every chunk of every allocation on every launch.
  - A list longer than twice the tracked count plus 64 is dropped (`home_list_full`), and the next push walks everything.
- **Sums.** The bytes to push and the bytes only the card holds are not counted for a launch that goes to the card whatever they say: turbo fit, sent
  because the card holds the memory, not verifying, not logging. The sums only feed the size rules and the log.
- **Sparse window.** A window already backed for this layout is not walked again (`home_backed_syncs`). The backing only grows.
- **Failure question.** "Does the card hold data the simulator does not?" is asked only when a push, a constant bank or a kernel fails, not counted on
  every launch.
- **Slots after a deferred map.** After a queued recorded launch (0062's deferred map), only the slots of the allocations the launch pushed to are
  updated. Before, every allocation was updated, though none of their chunk states had changed.
- **Card function.** `cuModuleGetFunction` runs once per kernel (`home_fns`), keyed by the `EntryFn` and checked against the module key and the name.
- **PTX table.** `sync_ptx_table` checks an unchanged table without building a vector.
- **Arguments.** They are passed to the driver from `args` without a copy.
- **Program synchronize.** The program's synchronize waits for the queue (`Runtime::settle_queue`). This covers `cudaDeviceSynchronize`,
  `cudaStreamSynchronize` (which waits in the same body), `cudaEventSynchronize`, `cuCtxSynchronize` and `cuStreamSynchronize`.
  - With 0062 alone, a queued kernel's assert or trap surfaces at the next access to card-held memory, the simulator's next launch, or the process's end.
  - With 0064, `cudaDeviceSynchronize` returns it, sticky, the way a card's runtime reports a kernel fault (`set_error` under a launch's name).

## 2. Overlap with the other round 26 parts

- **Part E (0062).** 0064 drops 0059's queue, deferred map and settle, and uses E's: `r26g::queue_launch`, `r26_defer_map`, `r26_settled`, the waits
  in `before_access`, `reset_for_simulator` and `pull_for_copy`. 0064's hunks sit next to E's in `host_gpu.cpp`. They are the ahead test and the
  slots after a deferred map, and they read `r26_map_due` and `inflight`. Its `runtime_api.cpp` hunks are in other functions than E's graph hunks.
- **Part C (0060, `r26-all`).** There are three overlaps.
  - *Push walk.* C's `Residency::epoch` steady path skips the push walk and the marking walk when no Residency in the process changed since the last
    card launch. It is active only with `VGPU_HOST_GPU_ALL`, which is off by default in `r26-all`'s head. 0064's noted list covers the same walk, plus
    the case where a few allocations changed. When nothing changed, the noted list is empty and the walk costs nothing either. The coordinator's call:
    keep 0064's list. C's steady path then only saves the marking walk (`card_launched` on chunks already `Card`) for a launch that is not a deferred
    map. At the fold, C's `if (!steady)` guards go around 0064's `home_push_list` loop, or C's push guard is dropped.
  - *Watchdog.* 0059 had a quiet re-arm. 0064 drops it in favour of C's polling watchdog, which does the same thing (no wake-up per launch) another way.
  - *Argument check.* C's other-window check and `gemm_card_held` do not touch 0064's lines.
- **Scripts.** 0059's `scripts/r26/vars-r26.sh` was renamed `vars-home.sh`, because C has a different `scripts/r26/vars-r26.sh`. `native.py --models`
  is written exactly as C wrote it. The `smollm2:latest` file name (`ollama-smollm2-latest.jsonl`) is the only extra line.

## 3. 0064 over 0062 (RTX PRO 6000, `scripts/r26/chain_e.sh`, data `docs/card-home-r26-data/over-0062/`)

`e0` is `r26-graph` 4bd876c7 (patch 0062); `e64` is this branch (0064 on 0062). Every cell: median (min to max) of 5 runs.

### 3.1 Ollama, simulated a10g, 5 alternating rounds

Setup:
- One server per run, `scripts/r15/r15_ollama.py`, Ollama 0.21.0, vCPUs 0-15.
- smollm2:135m runs with `GGML_CUDA_DISABLE_FUSION=1`. With fusion on, its text differs from run to run even natively (section 4.1).
- `ab_e.sh`: `e0` twice is the A/A control.

| model | variant | load s | first decode tok/s | warm prefill tok/s | warm decode tok/s |
| --- | --- | ---: | ---: | ---: | ---: |
| granite3.1-moe:1b | e0 | 2.96 (2.94-2.97) | 30.58 (29.23-31.44) | 1536 (1535-1683) | 354.9 (348.8-362.9) |
| | e0_again | 2.96 (2.94-2.98) | 29.39 (29.25-31.36) | 1633 (1540-1765) | 352.6 (334.3-366.3) |
| | e64 | 2.91 (2.91-2.93) | 31.93 (30.76-33.40) | 1706 (1686-1920) | 350.9 (340.8-365.5) |
| | e0, graphs off | 2.95 (2.95-2.97) | 21.41 (21.07-22.12) | 1731 (1536-1767) | 51.4 (51.2-51.5) |
| | e64, graphs off | 2.94 (2.93-2.94) | 27.99 (27.73-28.78) | 1817 (1772-1945) | 125.6 (122.1-127.7) |
| smollm2:latest | e0 | 3.25 (3.23-3.26) | 40.78 (38.31-41.12) | 3464 (3366-3535) | 375.1 (371.7-385.5) |
| | e0_again | 3.24 (3.22-3.25) | 40.78 (40.62-41.06) | 3432 (3345-3477) | 378.4 (376.2-383.1) |
| | e64 | 3.21 (3.21-3.22) | 44.33 (41.58-46.68) | 4867 (4730-4956) | 379.1 (375.0-380.5) |
| | e0, graphs off | 3.24 (3.21-3.25) | 27.94 (27.01-28.03) | 3444 (3365-3495) | 60.9 (59.0-61.3) |
| | e64, graphs off | 3.22 (3.20-3.23) | 39.15 (39.11-39.51) | 4767 (4636-4931) | 152.1 (149.6-156.7) |
| smollm2:135m (fusion off) | e0 | 1.90 (1.88-1.90) | 38.33 (38.19-40.08) | 732 (719-736) | 457.3 (442.1-458.7) |
| | e0_again | 1.88 (1.88-1.92) | 38.36 (38.04-39.85) | 728 (697-750) | 460.2 (434.9-470.3) |
| | e64 | 1.84 (1.84-1.84) | 44.27 (43.79-44.52) | 775 (716-784) | 455.9 (442.2-465.2) |
| | e0, graphs off | 1.89 (1.89-1.90) | 26.92 (26.31-27.13) | 726 (719-735) | 59.0 (57.8-59.9) |
| | e64, graphs off | 1.84 (1.84-1.85) | 36.53 (36.10-36.71) | 762 (734-776) | 123.2 (121.3-123.9) |

e64/e0:

| model | first decode | warm prefill | warm decode | warm decode, graphs off | A/A warm decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| granite3.1-moe:1b | 1.04 | 1.11 | 0.99 | 2.44 | 0.99 |
| smollm2:latest | 1.09 | 1.41 | 1.01 | 2.50 | 1.01 |
| smollm2:135m | 1.15 | 1.06 | 1.00 | 2.09 | 1.01 |

- Warm decode with graphs: 0062's graph replay pushes once and launches once per token, so 0064 has nothing to cut there.
- Native ceilings, measured in section 4 on the same card: granite 656, latest 502, 135m 989 (fusion on). With graphs, 0062+0064 sit at 0.54x,
  0.75x and about 0.46x of them.
- Text. Each model gives one text over all 25 runs (five variants of five runs):
  - granite: "began to read. The first recipe was", which is native's text;
  - latest: "began to read. "Ah, a", which is native's;
  - 135m: "began to read. "Ah, yes".

### 3.2 Tests on e64

- Stand-in driver: `run_host_gpu_multi_stub.sh` PASS. Its step 13 checks:
  - output the same as with the mode off;
  - the queue waited for once per read-back, by the program's synchronize (`program_settles=2`, sequence L,L,L,S,L,L,S);
  - the card function looked up once (`fn_hits` > 0).
- Unit tests `test_turbo_card_home_r26` and `test_turbo_card_graph_r26`: passed.

### 3.3 The card's error against the simulator

`VGPU_HOST_GPU_VERIFY=1`: every launch on the card is also run by the simulator and compared, word by word.

| workload | build | card launches | words compared | words different | outside tolerance | max_abs | max_rel | where max_rel is | text |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| granite3.1-moe:1b | 0064 | 10,767 | 4.45e12 | 15,626 | 5,399 | 0.324 | 2.51 | `topk_moe_cuda` (router weights) | sensible, no NaN |
| smollm2:latest | 0064 | 7,435 | 4.42e12 | 0 | 0 | 0 | 0 | - | the same as the card runs' |
| smollm2:135m (fusion off) | 0064 | 10,449 | 1.24e12 | 5,462,446 | 2,989,496 | 0.058 | 1035 | `mul_mat_vec_f<half,...,256>` (f16 accumulator, values near zero) | the same as the card runs' |
| mini-h1024-decode | 0059 | 16,086 | 8.87e11 | 13,815 | 0 | 3.8e-6 | 2.6e-7 | | |
| mini-h1024-p256 | 0059 | 3,661 | 2.07e11 | 213,143 | 0 | 3.8e-6 | 2.6e-7 | | |
| mini-h2048-decode | 0059 | 16,246 | 3.19e12 | 26,332 | 0 | 3.8e-6 | 3.1e-7 | | |
| mini-h2048-p256 | 0059 | 3,899 | 7.69e11 | 428,445 | 0 | 3.8e-6 | 3.3e-7 | | |
| mini-h4096-p256 | 0059 | 3,914 | 2.91e12 | 853,534 | 0 | 3.8e-6 | 3.7e-7 | | |

How to read the table:
- Words compared count every live word after each launch, not only the launch's output.
- The Ollama runs are one server per model: load, decode 8, warm prefill, decode 8 (`verify_oll.sh`; the sums of every launch's line,
  `VGPU_HOST_GPU_LOG=1`).
- A verify run keeps the simulator's results, so its text is the simulator's. granite's verify text "began to read. He was ama" is host turbo's;
  the card runs give native's.
- The mini-Ergo rows run on the card only in a verify run. Verify turns the size policy off; under the policy, these rows launch nothing on the card
  (part C's subject).
- mini-h4096-decode and mini-h8192-decode reached the hour's timeout under verify, and mini-h8192-p256 was stopped. No error figure for those three.

### 3.4 Simple mode and card-less turbo keep their bits

`scripts/r6prove/prove.sh` ran for e0 and e64 on the rig (cuda-13.2, sm_90, simulated h100). It covers 16 whole programs and the 19 kernel workloads
of `bench_turbo`, in simple mode and in turbo with no card. Each run records the D2H hash and the counters.

**140 of 140 files identical, 0 different, every run rc 0** (`over-0062/prove-result.txt`).

### 3.5 The program rows, 0064 against 0062 (`scripts/r18/table_runs.sh` with `scripts/r26/vars-e.sh`, `scripts/r26/table_e.py`; data `over-0062/table_e/`)

5 alternating rounds, vCPUs 0-15, every variant with the card. No row launches a kernel on the card (`launches_card` 0): the size policy keeps
mini-Ergo's kernels in the simulator, and the bench programs' work goes to the host paths. That is part C's subject. So 0064 changes nothing here:
every e64/e0 ratio is between 0.98 and 1.01, as is the A/A ratio. Output hashes agree. mini-h1024-p256 gives 2 hashes under e0 and e64 alike, which
part E's doc also records under `nondeterminism/`.

| workload | metric | e0 | e0_again | e64 | e64/e0 | A/A | card launches e0 / e64 | outputs per variant | failed runs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |
| bench_fp4-gemm | kernel_s | 0.0280 (0.0270 to 0.0290) | 0.0280 (0.0280 to 0.0280) | 0.0280 (0.0280 to 0.0310) | 1.00 | 1.00 | 0.0 / 0.0 | e0: 1; e0_again: 1; e64: 1 | 0 |
| bench_fp4-gemv | kernel_s | 0.0320 (0.0310 to 0.0320) | 0.0320 (0.0310 to 0.0330) | 0.0320 (0.0310 to 0.0330) | 1.00 | 1.00 | 0.0 / 0.0 | e0: 1; e0_again: 1; e64: 1 | 0 |
| fp4x-16 | kernel_s | 0.0942 (0.0934 to 0.0963) | 0.0948 (0.0943 to 0.0963) | 0.0964 (0.0944 to 0.0969) | 0.98 | 0.99 | 0.0 / 0.0 | e0: 1; e0_again: 1; e64: 1 | 0 |
|  | per_layer_s | 0.0059 (0.0058 to 0.0060) | 0.0059 (0.0059 to 0.0060) | 0.0060 (0.0059 to 0.0061) | 0.98 | 0.99 |  |  |  |
| fp4x-4 | kernel_s | 0.0498 (0.0497 to 0.0504) | 0.0503 (0.0501 to 0.0504) | 0.0502 (0.0501 to 0.0505) | 0.99 | 0.99 | 0.0 / 0.0 | e0: 1; e0_again: 1; e64: 1 | 0 |
|  | per_layer_s | 0.0125 (0.0124 to 0.0126) | 0.0126 (0.0125 to 0.0126) | 0.0126 (0.0125 to 0.0126) | 0.99 | 0.99 |  |  |  |
| mini-A | prefill_tps | 77.13 (76.97 to 77.23) | 77.07 (77.05 to 77.47) | 77.01 (76.87 to 77.10) | 1.00 | 1.00 | 0.0 / 0.0 | e0: 1; e0_again: 1; e64: 1 | 0 |
|  | decode_tps | 32.38 (31.69 to 32.67) | 32.65 (31.77 to 32.76) | 32.27 (31.64 to 32.55) | 1.00 | 1.01 |  |  |  |
| mini-B | prefill_tps | 84.39 (84.14 to 84.71) | 84.40 (84.17 to 84.64) | 84.79 (84.37 to 85.13) | 1.00 | 1.00 | 0.0 / 0.0 | e0: 1; e0_again: 1; e64: 1 | 0 |
|  | decode_tps | 10.64 (10.44 to 10.74) | 10.72 (10.50 to 10.83) | 10.59 (10.53 to 10.90) | 1.00 | 1.01 |  |  |  |
| mini-h1024-decode | prefill_s | 0.7160 (0.7150 to 0.7180) | 0.7170 (0.7150 to 0.7200) | 0.7190 (0.7150 to 0.7200) | 1.00 | 1.00 | 0.0 / 0.0 | e0: 1; e0_again: 1; e64: 1 | 0 |
|  | prefill_tps | 44.66 (44.56 to 44.73) | 44.64 (44.43 to 44.76) | 44.51 (44.43 to 44.75) | 1.00 | 1.00 |  |  |  |
|  | decode_tps | 50.62 (50.45 to 51.24) | 50.81 (49.78 to 51.39) | 49.66 (49.41 to 51.18) | 0.98 | 1.00 |  |  |  |
| mini-h1024-p256 | prefill_s | 1.0160 (1.0120 to 1.0200) | 1.0170 (1.0140 to 1.0200) | 1.0120 (1.0060 to 1.0180) | 1.00 | 1.00 | 0.0 / 0.0 | e0: 2; e0_again: 1; e64: 2 | 0 |
|  | prefill_tps | 251.87 (251.07 to 253.08) | 251.78 (250.90 to 252.58) | 253.04 (251.54 to 254.44) | 1.00 | 1.00 |  |  |  |
|  | decode_tps | 25.16 (25.06 to 25.32) | 25.05 (24.92 to 25.31) | 24.84 (24.66 to 24.93) | 0.99 | 1.00 |  |  |  |
| mini-h2048-decode | prefill_s | 0.8260 (0.8230 to 0.8310) | 0.8260 (0.8250 to 0.8290) | 0.8300 (0.8250 to 0.8320) | 1.00 | 1.00 | 0.0 / 0.0 | e0: 1; e0_again: 1; e64: 1 | 0 |
|  | prefill_tps | 38.72 (38.51 to 38.89) | 38.74 (38.58 to 38.81) | 38.54 (38.44 to 38.77) | 1.00 | 1.00 |  |  |  |
|  | decode_tps | 34.91 (34.54 to 35.74) | 34.68 (34.05 to 35.96) | 34.59 (34.20 to 35.23) | 0.99 | 0.99 |  |  |  |
| mini-h2048-p256 | prefill_s | 1.5050 (1.5010 to 1.5190) | 1.5070 (1.5040 to 1.5170) | 1.4930 (1.4880 to 1.5040) | 1.01 | 1.00 | 0.0 / 0.0 | e0: 1; e0_again: 1; e64: 1 | 0 |
|  | prefill_tps | 170.05 (168.55 to 170.58) | 169.90 (168.72 to 170.16) | 171.46 (170.22 to 172.04) | 1.01 | 1.00 |  |  |  |
|  | decode_tps | 16.36 (16.11 to 16.69) | 16.47 (16.21 to 16.64) | 16.51 (16.31 to 16.58) | 1.01 | 1.01 |  |  |  |
| mini-h4096-decode | prefill_s | 1.0510 (1.0460 to 1.0540) | 1.0460 (1.0430 to 1.0540) | 1.0490 (1.0430 to 1.0490) | 1.00 | 1.00 | 0.0 / 0.0 | e0: 1; e0_again: 1; e64: 1 | 0 |
|  | prefill_tps | 30.46 (30.36 to 30.60) | 30.59 (30.37 to 30.68) | 30.52 (30.49 to 30.67) | 1.00 | 1.00 |  |  |  |
|  | decode_tps | 25.60 (25.25 to 25.70) | 25.48 (25.26 to 25.83) | 25.38 (25.07 to 25.49) | 0.99 | 1.00 |  |  |  |
| mini-h4096-p256 | prefill_s | 2.1710 (2.1650 to 2.1730) | 2.1730 (2.1680 to 2.1760) | 2.1460 (2.1370 to 2.1600) | 1.01 | 1.00 | 0.0 / 0.0 | e0: 1; e0_again: 1; e64: 1 | 0 |
|  | prefill_tps | 117.92 (117.83 to 118.25) | 117.82 (117.64 to 118.07) | 119.27 (118.51 to 119.81) | 1.01 | 1.00 |  |  |  |
|  | decode_tps | 13.39 (13.35 to 13.51) | 13.32 (12.84 to 13.41) | 13.36 (13.31 to 13.36) | 1.00 | 0.99 |  |  |  |
| mini-h8192-decode | prefill_s | 1.6830 (1.6740 to 1.6840) | 1.6800 (1.6690 to 1.6840) | 1.6740 (1.6720 to 1.6810) | 1.01 | 1.00 | 0.0 / 0.0 | e0: 1; e0_again: 1; e64: 1 | 0 |
|  | prefill_tps | 19.01 (19.00 to 19.11) | 19.05 (19.00 to 19.17) | 19.12 (19.04 to 19.13) | 1.01 | 1.00 |  |  |  |
|  | decode_tps | 17.16 (17.10 to 17.31) | 17.18 (17.07 to 17.27) | 17.22 (17.18 to 17.34) | 1.00 | 1.00 |  |  |  |
| mini-h8192-p256 | prefill_s | 3.9050 (3.8770 to 3.9210) | 3.9370 (3.9120 to 3.9430) | 3.8750 (3.8480 to 3.8860) | 1.01 | 0.99 | 0.0 / 0.0 | e0: 1; e0_again: 1; e64: 1 | 0 |
|  | prefill_tps | 65.56 (65.30 to 66.03) | 65.03 (64.92 to 65.43) | 66.07 (65.88 to 66.53) | 1.01 | 0.99 |  |  |  |
|  | decode_tps | 8.7260 (8.6700 to 8.7970) | 8.7380 (8.7050 to 8.8370) | 8.7410 (8.6840 to 8.8060) | 1.00 | 1.00 |  |  |  |
| mini-larger | prefill_tps | 30.62 (30.43 to 30.75) | 30.49 (30.41 to 30.71) | 30.59 (30.40 to 30.64) | 1.00 | 1.00 | 0.0 / 0.0 | e0: 1; e0_again: 1; e64: 1 | 0 |
|  | decode_tps | 21.46 (21.24 to 21.54) | 21.35 (21.25 to 21.52) | 21.37 (21.05 to 21.45) | 1.00 | 0.99 |  |  |  |
| moe-cublas-grouped | kernel_loop_s | 0.0411 (0.0409 to 0.0415) | 0.0412 (0.0410 to 0.0419) | 0.0414 (0.0409 to 0.0422) | 0.99 | 1.00 | 0.0 / 0.0 | e0: 1; e0_again: 1; e64: 1 | 0 |
| moe-cublas | kernel_loop_s | 0.0423 (0.0420 to 0.0440) | 0.0423 (0.0416 to 0.0425) | 0.0420 (0.0416 to 0.0423) | 1.01 | 1.00 | 0.0 / 0.0 | e0: 1; e0_again: 1; e64: 1 | 0 |
| swa-32768 | total_s | 0.0529 (0.0527 to 0.0533) | 0.0531 (0.0530 to 0.0534) | 0.0530 (0.0529 to 0.0531) | 1.00 | 1.00 | 0.0 / 0.0 | e0: 1; e0_again: 1; e64: 1 | 0 |
|  | local_s | 0.0102 (0.0102 to 0.0103) | 0.0103 (0.0102 to 0.0103) | 0.0102 (0.0101 to 0.0103) | 1.00 | 0.99 |  |  |  |
|  | global_s | 0.0426 (0.0426 to 0.0431) | 0.0428 (0.0428 to 0.0432) | 0.0428 (0.0426 to 0.0429) | 1.00 | 1.00 |  |  |  |
| swa-4096 | total_s | 0.0196 (0.0196 to 0.0197) | 0.0196 (0.0196 to 0.0197) | 0.0196 (0.0196 to 0.0197) | 1.00 | 1.00 | 0.0 / 0.0 | e0: 1; e0_again: 1; e64: 1 | 0 |
|  | local_s | 0.0098 (0.0098 to 0.0098) | 0.0098 (0.0098 to 0.0099) | 0.0098 (0.0098 to 0.0098) | 1.00 | 1.00 |  |  |  |
|  | global_s | 0.0098 (0.0098 to 0.0098) | 0.0098 (0.0097 to 0.0098) | 0.0098 (0.0097 to 0.0098) | 1.00 | 1.00 |  |  |  |

## 4. 0059 standalone on r25-fold (labelled as such; data `docs/card-home-r26-data/standalone-0059/`)

0059 was 0064's cuts plus a single-device queue and a deferred write map of its own (E's are now used instead). `card_before` is r25-fold cb96636c
with the card; `card_after` is 0059 with the card; `host` is new with no card (twice, the A/A control); `simple` is simple mode. 5 alternating rounds.

### 4.1 Ollama

Simulated a10g. Warm decode tok/s (decode2); the full table is in `table/` and `scripts/r26/table.py`.

| model | host | host_again | card_before | card_after | simple | native | after/before | native/after | A/A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| granite3.1-moe:1b | 20.0 | 20.0 | 20.8 | 135.0 | 0.44 | 655.8 | 6.48 | 4.86 | 1.00 |
| smollm2:latest | 9.85 | 9.84 | 24.7 | 162.5 | 0.136 | 502.5 | 6.58 | 3.09 | 1.00 |
| smollm2:135m (fusion on) | 4.09 | 4.08 | 44.4 | 171.4 | 1.84 | 988.6 | 3.86 | 5.77 | 1.00 |

- Warm prefill, after/before: 1.23 (granite), 2.01 (latest), 1.10 (135m).
- First decode: 13.3 to 28.3, 16.8 to 39.4, 24.2 to 39.8.
- Text.
  - granite's card text is native's and simple's; host turbo's differs ("He was ama").
  - smollm2:latest's card text is native's and host turbo's; simple's differs.
  - smollm2:135m with fusion on gives 4 to 5 different texts in 5 runs, natively as well. ggml's fused kernels are not deterministic, which is why
    section 3 runs it with fusion off.
- All texts are sensible continuations; no NaN, no crash.

### 4.2 Not measured standalone

The campaign was stopped when the coordinator asked for the rebase, at the verify step. So the mini-Ergo and bench rows of the table were not run
for 0059 (`table` step); section 3.5 has them for 0064 against 0062. The stand-in tests (all four, base and new) and the unit tests passed.


## 5. Not tested, and limits

- **A queued kernel's assert or trap at the program's synchronize.**
  - Not exercised on a card or by the stand-in driver: the stand-in kernels do not fail.
  - The path is `settle` (0062's `r26_settled`) throwing `Err::DeviceAssert` or `Err::Trap`, then `set_error` under a launch's name. That sets the
    sticky error, and the call reports it through `dead_context()`.
- **Allocations made on the card at `cudaMalloc`, with no host copy (the brief's (1) as written): not done.**
  - The card already backs the simulator's window at the same addresses. After a card launch, every chunk it wrote is the card's. The simulator's
    copy comes back only through the gate (per 64 KiB chunk, when the program reads it) or before a launch the simulator runs.
  - What is left is the simulator's launch, which still takes back every chunk the card holds (`reset_for_simulator`), because a launch's reach is
    not known. Doing it lazily puts the gate in the interpreter's inner loop; that was not tried.
  - In the Ollama rows no simulator launch comes between the card's in decode: 743 of 743 warm prefill launches ran on the card.
- **cuBLAS products' results left on the card.** That is part C's `gemm_card_held` (0060).
- **Qwen4-35B-A3B-FP8 generate():** not run.
- **The e2e host-GPU tests on a real card** (`run_host_gpu.sh` and its kin): not run for 0064. Its card paths were exercised by the Ollama rows above
  and its stand-in test.

