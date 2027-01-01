# Round 35 part E: gpt-oss:20b's 483-token prompt under VGPU_HOST_GPU_PARSEAHEAD (patch 0149, VGPU_HOST_GPU_HEAPWARM)

Branch `r35-gptoss` off origin/r34-pr f46778bad. Rig: RTX PRO 6000 Server, g7e.4xlarge, eu-west-2. Turbo mode, Ollama 0.40, through the
r28-prefill2 runner `scripts/r28-prefill2/pf28.py`:
* one fresh server per run;
* requests 66a, 66b, 483a and 1899a, 32 new tokens each;
* `VGPU_HOST_GPU_ROUTE_DIR=off`, CPUs 0-15;
* new option `--procstat`: each request's per-thread CPU, run-queue wait and page faults from /proc.

Scripts are in `scripts/r35-gptoss/`; data is in `docs/gptoss-r35-data/` (tables only, no logs). Every row is 13 runs (2 warm + 11 kept), arms
interleaved within each round. Numbers are median [min, max]. "Paired" means the per-round difference against the arm named, with the number of
rounds in which the first arm was slower.

## Answer

1. **The loss is real, about 2-3 ms. It is page faults on the request thread, not compute.**
   * Decides: 13 rounds, 4 ON arms against 4 OFF arms (`decides.md`). 483a takes 113.5 ms ON against 110.9 ms OFF: +2.6 ms (-2.3% tok/s),
     bootstrap 95% [+1.06, +5.55] ms. ON is slower in 37/44 paired rounds.
   * The A/A pair (off2/off) differs by 2.2% on its own. That is why earlier 5-round rows could not separate the loss from noise.
   * All threads' CPU in 483a is the same, 903 ms ON against 905 ms OFF. The page faults differ: ~6,500 ON against ~3,200 OFF, almost all on the
     request thread.
   * perf page-fault samples with data addresses (`faultmaps.md`, `faultsites.md`):
     * ON takes ~2,700 faults in the main `[heap]` (brk); OFF takes ~0 there.
     * The sites are ordinary heap growth. 917 are in `MemoryManager::read_chunks`, writing a D2H copy's destination. The rest are cuBLAS
       `gemm_mixed` staging vectors, `ptx::lex`/`parse`, and llama's own allocations.
2. **Why PARSEAHEAD causes it.**
   * With PARSEAHEAD off, the request thread decompresses all 12 PTX images of each of 23 fatbins during load and 66a. That pushes the brk heap's
     high-water mark far up with pages already touched, and later requests reuse those pages.
   * PARSEAHEAD's pick (patches 0122/0144) decompresses only the picked image, off the request thread. That makes 66a 16% faster and the whole run
     6.8% faster, but 483a now grows the heap into fresh pages.
   * Ruled out:
     * the 2 s gap before 483a: `ongap/offgap` is still -3.0%;
     * the simulator's heap tuning: the same mmap/trim thresholds through `GLIBC_TUNABLES` change nothing (`ontun/offtun`).
3. **Patch 0149 (`VGPU_HOST_GPU_HEAPWARM`) takes the faults off the request thread without putting the decompression back.**
   * It is on by default (0090's defaults list), turbo mode only.
   * It sets `M_TOP_PAD` to 128 MiB, so the break grows that far past what an allocation needs.
   * A detached helper thread waits 1 s, then checks the break every 2 ms. When the break has moved, the helper faults in the part of
     `[break - 128 MiB, break)` it has not done yet, writable, with `madvise(MADV_POPULATE_WRITE)`, in 4 MiB pieces.
   * `MADV_POPULATE_WRITE` writes no byte, so contents and bits are unchanged. On a kernel without it (before Linux 5.14) the helper stops.
4. **Final rows (build 1d49c0d42).**
   * gpt-oss:20b 483a, defaults against `HEAPWARM=0` (round 34's defaults): -5.6 ms paired, slower in 2/22 rounds (+7.1% tok/s).
   * Defaults against `PARSEAHEAD=0`: -0.10 ms, 10/22. **The PARSEAHEAD loss is gone.**
   * llama3.1:8b and gemma4:e4b gain on 66a, 66b and 483a as well; see the tables.
   * Every arm gives the same text as `hw0` in 13/13 rounds on all three models. The exception is `d0` on gpt-oss and gemma: it differs from turbo's text there in
     every round, with or without this patch (`ab32-*`, `ab128-*`).
5. **Three steps got to that build. Each was measured, and each is kept in the data directory.**
   * **32 MiB pad** (`ab32-*.md`):
     * the first requests gained (gpt-oss 66a +1.9%, llama 483a +6.8%, gemma 483a +3.8%);
     * gpt-oss's 483a still trailed `PARSEAHEAD=0` by ~3.7%;
     * the helper itself ran ~9 ms on another core during 483a (perf), and the break moved 15 times.
   * **128 MiB pad** (`ab128-*.md`, `pad-gpt-oss-20b.md`):
     * the break moves 5 times and the 483a loss is gone;
     * but Ollama's server took 130 ms longer to answer (`serverstart.md`): six short device-discovery processes (`llama-server --list-devices`,
       `ollama gpu-discover`, each under 0.4 s) each faulted in a whole pad;
     * llama's 483a also preferred 32 MiB by 7.8 ms.
   * **Final:** the helper does only the new part of the range, in pieces (`abinc-gpt-oss-20b.md`), and waits 1 s before its first look
     (`VGPU_HOST_GPU_HEAPWARM_DELAY_MS`). With that:
     * the discovery processes do no populate at all (strace: 0 calls);
     * server start is back to `hw0`'s;
     * 32 and 128 MiB tie on llama (483a +2.2 ms paired, 14/22, bootstrap [-6.0, +5.3]);
     * 128 MiB is better on gpt-oss's 483a (-5.1 ms, 2/22).

## Rows (final build: 128 MiB pad, 1 s delay, new part only)

Arms:
* `hw`, `hw2`: the defaults (PARSEAHEAD on, HEAPWARM on), the A/A pair.
* `hw0`: `VGPU_HOST_GPU_HEAPWARM=0`, round 34's defaults.
* `hw32`: `VGPU_HOST_GPU_HEAPWARM_MIB=32`.
* `pa0`: `VGPU_HOST_GPU_PARSEAHEAD=0`, HEAPWARM on.
* `off`: PARSEAHEAD=0 and HEAPWARM=0, round 34 with the switch off.
* `d0`: `VGPU_HOST_GPU_DEFAULTS=0`, the control.

Prefill tok/s per request. "whole s" is server start + load + the four requests.

**gpt-oss:20b** (`ab-gpt-oss-20b.md`)

| arm | 66a | 66b | 483a | 1899a | whole s | server start s | load s |
|---|---:|---:|---:|---:|---:|---:|---:|
| hw | 77.25 [76.64, 77.44] | 1020 [989.3, 1025] | 4194 [4012, 4256] | 6415 [6223, 6449] | 11.02 [10.96, 11.65] | 1.062 [1.024, 1.114] | 7.927 [7.907, 8.107] |
| hw2 | 77.16 [76.29, 77.7] | 1018 [1012, 1025] | 4099 [3917, 4243] | 6416 [6333, 6454] | 11.04 [10.98, 11.11] | 1.096 [1.028, 1.109] | 7.94 [7.906, 8.062] |
| hw0 | 76.83 [76.21, 77.03] | 1003 [987.5, 1027] | 3887 [3818, 4114] | 6314 [6221, 6375] | 11.12 [10.9, 11.28] | 1.097 [1.058, 1.110] | 7.973 [7.765, 8.155] |
| hw32 | 78.41 [77.07, 78.67] | 1018 [1002, 1024] | 3975 [3808, 4078] | 6378 [6312, 6447] | 11.05 [10.73, 11.22] | 1.055 [1.016, 1.105] | 7.943 [7.667, 8.106] |
| pa0 | 71.32 [69.12, 71.68] | 1018 [972.1, 1026] | 4172 [3889, 4226] | 6398 [6225, 6431] | 11.5 [11.4, 12.09] | 1.126 [1.080, 1.159] | 8.248 [8.203, 8.569] |
| off | 66.32 [65.75, 67.61] | 1016 [1006, 1023] | 4177 [3928, 4227] | 6365 [6243, 6468] | 11.63 [11.48, 12.18] | 1.100 [1.063, 1.149] | 8.3 [8.242, 8.898] |
| d0 | 26.02 [25.52, 26.18] | 84.47 [83.38, 85.63] | 171.7 [18.42, 172.3] | 212.3 [210.2, 213.1] | 26.01 [25.93, 50.13] | 1.053 [0.983, 1.076] | 9.801 [9.791, 9.914] |

paired 483a tok/s ratios (median [min, max]) and whole run: `hw/hw0: 483a +6.6% [+3.0, +11.2]  whole -0.8%  (n=11)`; `hw2/hw: 483a -1.8% [-5.8, +1.9]  whole +0.1%  (n=11)`; `hw/pa0: 483a +0.3% [-3.8, +9.4]  whole -4.0%  (n=11)`; `hw32/hw: 483a -6.2% [-9.2, -0.2]  whole +0.4%  (n=11)`; `hw0/off: 483a -5.9% [-8.3, +3.1]  whole -5.0%  (n=11)`

**llama3.1:8b** (`ab-llama3.1-8b.md`)

| arm | 66a | 66b | 483a | 1899a | whole s | server start s | load s |
|---|---:|---:|---:|---:|---:|---:|---:|
| hw | 182.5 [177.9, 185] | 499.1 [496.5, 505.3] | 1567 [1486, 1587] | 6708 [6618, 6732] | 6.479 [6.41, 6.796] | 1.056 [1.022, 1.096] | 3.576 [3.558, 3.881] |
| hw2 | 178.2 [174.9, 183.7] | 498.5 [494, 501.8] | 1560 [1507, 1576] | 6706 [6688, 6738] | 6.502 [6.433, 6.776] | 1.047 [1.026, 1.096] | 3.571 [3.558, 3.865] |
| hw0 | 170.8 [164.9, 176.2] | 481.2 [473.5, 503.4] | 1467 [1447, 1513] | 6709 [6681, 6732] | 6.567 [6.488, 6.822] | 1.076 [1.033, 1.106] | 3.563 [3.554, 3.812] |
| hw32 | 180.9 [176.4, 187.9] | 493.6 [483.9, 501.8] | 1573 [1512, 1612] | 6713 [6680, 6737] | 6.504 [6.455, 6.838] | 1.065 [1.025, 1.107] | 3.57 [3.55, 3.876] |
| pa0 | 120.4 [119.9, 122.2] | 493.5 [425.2, 498.5] | 1595 [1493, 1605] | 6713 [6627, 6743] | 7.02 [6.957, 7.565] | 1.125 [1.072, 1.155] | 3.841 [3.824, 4.432] |
| off | 101.6 [98.28, 104.2] | 489.2 [470.4, 504.5] | 1475 [1395, 1596] | 6720 [6678, 6744] | 7.414 [7.191, 7.755] | 1.130 [1.063, 1.167] | 4.117 [3.842, 4.426] |
| d0 | 42.69 [42.3, 42.97] | 410.6 [401.6, 416.6] | 1413 [1359, 1454] | 5156 [5099, 5212] | 9.455 [9.386, 9.756] | 1.051 [1.000, 1.081] | 5.053 [5.041, 5.325] |

paired 483a tok/s ratios (median [min, max]) and whole run: `hw/hw0: 483a +6.7% [+1.3, +9.6]  whole -1.0%  (n=11)`; `hw2/hw: 483a -1.0% [-3.9, +5.7]  whole +0.1%  (n=11)`; `hw/pa0: 483a -1.7% [-4.5, +5.3]  whole -7.8%  (n=11)`; `hw32/hw: 483a +0.4% [-4.2, +6.6]  whole +0.5%  (n=11)`; `hw0/off: 483a -0.9% [-8.2, +8.5]  whole -11.2%  (n=11)`

**gemma4:e4b** (`ab-gemma4-e4b.md`)

| arm | 66a | 66b | 483a | 1899a | whole s | server start s | load s |
|---|---:|---:|---:|---:|---:|---:|---:|
| hw | 73.05 [72.17, 74.11] | 1046 [994.3, 1059] | 1655 [1610, 1682] | 6209 [5942, 6312] | 8.322 [8.038, 8.408] | 1.098 [1.035, 1.133] | 4.727 [4.487, 4.768] |
| hw2 | 73.25 [72.15, 74.12] | 1046 [1040, 1053] | 1658 [1604, 1674] | 6219 [5971, 6278] | 8.334 [8.023, 8.39] | 1.087 [1.018, 1.121] | 4.744 [4.505, 4.761] |
| hw0 | 70.21 [69.48, 71.27] | 1050 [1042, 1055] | 1564 [1522, 1579] | 5989 [5955, 6019] | 8.557 [8.344, 8.68] | 1.097 [1.017, 1.114] | 4.9 [4.738, 5.016] |
| hw32 | 72.19 [71.72, 72.86] | 1041 [1035, 1049] | 1619 [1553, 1636] | 6139 [5999, 6179] | 8.34 [8.248, 8.615] | 1.072 [1.019, 1.093] | 4.739 [4.67, 5.012] |
| pa0 | 56.43 [54.4, 56.78] | 1045 [993.6, 1054] | 1636 [1554, 1648] | 6234 [6148, 6262] | 8.873 [8.766, 9.436] | 1.120 [1.077, 1.174] | 4.947 [4.926, 5.51] |
| off | 50.3 [48.97, 51.86] | 1043 [1037, 1051] | 1532 [1491, 1566] | 5977 [5925, 6007] | 9.213 [9.167, 9.492] | 1.100 [1.076, 1.151] | 5.175 [5.164, 5.441] |
| d0 | 26.44 [26.17, 26.58] | 492 [467.5, 502.9] | 1118 [1105, 1131] | 2471 [2420, 2531] | 13.44 [13.2, 13.55] | 1.052 [0.994, 1.077] | 6.886 [6.867, 6.898] |

paired 483a tok/s ratios (median [min, max]) and whole run: `hw/hw0: 483a +6.0% [+2.4, +9.5]  whole -3.1%  (n=11)`; `hw2/hw: 483a -0.1% [-1.7, +3.9]  whole +0.4%  (n=11)`; `hw/pa0: 483a +1.2% [-2.3, +8.2]  whole -7.0%  (n=11)`; `hw32/hw: 483a -2.2% [-4.1, +0.5]  whole +0.4%  (n=11)`; `hw0/off: 483a +2.1% [-1.4, +5.7]  whole -8.7%  (n=11)`

The `d0` 483a minimum on gpt-oss (18.4 tok/s) is one DEFAULTS=0 run that stalled (whole run 50 s). The same stall shows in the `ab128` and `abinc` d0 rows, not in `ab32` or the decides, and in no turbo arm. HEAPWARM is off under DEFAULTS=0.

## Before and after, ms per request (pooled `hw`+`hw2` against the arm named, median difference, bootstrap 95% CI, paired rounds slower)

Negative = the defaults are faster.

| model | request | vs hw0 (round 34 defaults) | vs pa0 (PARSEAHEAD=0) | vs hw32 (32 MiB pad) |
|---|---|---|---|---|
| gpt-oss-20b | 66a | -4.19 [-7.50, -2.55], paired -4.43, 3/22 | -67.56 [-69.32, -63.69], paired -67.32, 0/22 | +12.38 [+5.61, +14.07], paired +12.02, 20/22 |
| gpt-oss-20b | 66b | -0.96 [-1.60, -0.28], paired -0.90, 5/22 | -0.05 [-0.56, +0.30], paired -0.11, 10/22 | -0.03 [-0.40, +0.26], paired -0.00, 11/22 |
| gpt-oss-20b | 483a | -7.78 [-8.89, -3.07], paired -5.62, 2/22 | +0.28 [-4.28, +2.08], paired -0.10, 10/22 | -5.16 [-9.17, -2.52], paired -5.09, 2/22 |
| gpt-oss-20b | 1899a | -4.40 [-7.33, -3.24], paired -4.67, 3/22 | -0.75 [-1.90, +0.38], paired -0.70, 8/22 | -1.59 [-3.69, -0.74], paired -2.43, 4/22 |
| llama3.1-8b | 66a | -18.73 [-26.94, -12.63], paired -22.49, 0/22 | -178.10 [-182.85, -173.40], paired -177.92, 0/22 | +2.44 [-3.92, +11.80], paired +4.52, 14/22 |
| llama3.1-8b | 66b | -4.66 [-6.46, -2.48], paired -4.33, 2/22 | -1.37 [-10.54, -0.45], paired -2.42, 1/22 | -1.35 [-1.89, -0.80], paired -1.01, 4/22 |
| llama3.1-8b | 483a | -19.78 [-21.05, -13.64], paired -16.58, 0/22 | +5.33 [-7.11, +7.72], paired +6.07, 15/22 | +1.34 [-5.97, +5.32], paired +2.19, 14/22 |
| llama3.1-8b | 1899a | +0.09 [-0.47, +0.59], paired -0.01, 11/22 | +0.24 [-0.76, +0.57], paired +0.31, 15/22 | +0.25 [-0.49, +0.99], paired +0.36, 14/22 |
| gemma4-e4b | 66a | -38.13 [-45.96, -32.71], paired -39.17, 0/22 | -264.27 [-270.42, -259.40], paired -265.83, 0/22 | -12.67 [-18.68, -7.04], paired -11.61, 1/22 |
| gemma4-e4b | 66b | +0.23 [-0.08, +0.51], paired +0.12, 13/22 | -0.02 [-0.46, +0.30], paired -0.15, 9/22 | -0.27 [-0.52, +0.07], paired -0.26, 7/22 |
| gemma4-e4b | 483a | -16.24 [-17.86, -15.32], paired -16.83, 0/22 | -3.43 [-4.79, -1.44], paired -3.35, 4/22 | -6.38 [-8.15, -5.40], paired -6.54, 1/22 |
| gemma4-e4b | 1899a | -10.70 [-12.06, -8.93], paired -10.25, 3/22 | +0.88 [-1.96, +2.92], paired +1.10, 15/22 | -3.49 [-8.13, -1.54], paired -4.17, 4/22 |

* gpt-oss 66a is 12 ms slower at 128 MiB than at 32 (20/22). 66a is the request in which the 128 MiB pad is first faulted in. 483a and 1899a
  are 5.1 ms and 2.4 ms faster at 128 MiB, and the whole run ties (`hw32/hw` +0.4%).
* llama: 128 and 32 MiB tie on every request.
* gemma: 128 MiB is faster on 66a (-11.6 ms), 483a (-6.5 ms) and 1899a (-4.2 ms).

## gpt-oss:20b on the merged head (ad1cde6db: r35-pr's COLDROUTE, STEADYLOAD, LIBS2_PLAN and GRAPHPRED defaults in as well; 9 rounds, 7 kept; `ab-merged-gpt-oss-20b.md`)

| arm | 66a | 66b | 483a | 1899a | whole s |
|---|---:|---:|---:|---:|---:|
| hw | 74.67 [74.51, 74.96] | 1026 [1011, 1030] | 4093 [3926, 4139] | 6403 [6369, 6454] | 11.06 [11.02, 11.22] |
| hw2 | 74.74 [74.21, 74.79] | 1023 [1006, 1030] | 4079 [3915, 4143] | 6388 [6374, 6424] | 11.08 [11.01, 11.26] |
| hw0 | 74.12 [73.81, 74.41] | 1016 [997.6, 1025] | 3844 [3765, 3954] | 6328 [6217, 6345] | 11.13 [11.06, 11.25] |
| pa0 | 69.24 [68.29, 69.57] | 1018 [1006, 1029] | 4118 [4063, 4151] | 6394 [6351, 6439] | 11.5 [11.44, 11.7] |
| off | 64.61 [63.84, 65.12] | 1015 [1010, 1025] | 3944 [3859, 4085] | 6365 [6322, 6390] | 11.84 [11.78, 12.1] |
| d0 | 25.68 [25.52, 25.87] | 83.91 [82.2, 85.23] | 171.5 [17.85, 172.5] | 210.7 [207.5, 212.2] | 26.28 [26.02, 49.42] |

483a against `hw0`: -7.06 ms [-9.56, -2.99], paired -5.58 ms, slower in 1/14. Against `pa0`: +0.87 ms [-0.78, +3.74], paired +0.67 ms, 10/14 (not
significant; the A/A pair `hw2/hw` is +0.5%). Whole run against `hw0`: -0.4% (paired). Texts: every turbo arm = `hw0` in 9/9 rounds.

## Request-thread page faults and CPU in 483a (`ab4-mainfaults-*.md`; medians)

| model | arm | request-thread faults | request-thread CPU ms | other threads' faults (the helper included) |
|---|---|---:|---:|---:|
| gpt-oss-20b | hw | 1579 | 262.9 | 1268 |
| gpt-oss-20b | hw0 | 5362 | 271.5 | 1268 |
| gpt-oss-20b | hw32 | 2158 | 263.8 | 9454 |
| gpt-oss-20b | off | 1579 | 263.4 | 1268 |
| gpt-oss-20b | pa0 | 1579 | 264.8 | 1268 |
| llama3.1-8b | hw | 594 | 443.5 | 32728 |
| llama3.1-8b | hw0 | 22757 | 471.8 | 2008 |
| llama3.1-8b | hw32 | 2927 | 448.0 | 18392 |
| llama3.1-8b | off | 19606 | 468.9 | 2008 |
| llama3.1-8b | pa0 | 268 | 444.3 | 2008 |
| gemma4-e4b | hw | 586 | 445.3 | 38292 |
| gemma4-e4b | hw0 | 15310 | 460.7 | 5524 |
| gemma4-e4b | hw32 | 4579 | 451.5 | 13716 |
| gemma4-e4b | off | 19098 | 467.4 | 5524 |
| gemma4-e4b | pa0 | 586 | 448.2 | 38292 |

With HEAPWARM, the request thread takes as few faults as with PARSEAHEAD=0 (gpt-oss 1,579; llama 594 against 268; gemma 586), and they move to
the helper (other threads). Its CPU in 483a drops 8.6 ms on gpt-oss, 28 ms on llama and 15 ms on gemma, against `hw0`.

## Mini rows (mini-Ergo torch and granite on Ollama; `r30-fold/ab.sh`, 5 kept rounds, verify against native)

Build `fin` = 1d49c0d42. `dflt` = this branch's defaults (HEAPWARM on); `hw0` = `VGPU_HOST_GPU_HEAPWARM=0`; `old` = `VGPU_HOST_GPU_DEFAULTS=0`, the control;
`native` = the card. Full tables: `mini-table.md`. The 32 MiB version's run is kept in `mini32-*.md`.

| row | dflt whole s | dflt2 (A/A) | hw0 | hw0 vs dflt | old (DEFAULTS=0) | verify vs native, dflt / hw0 (worst abs; ids = native) |
|---|---|---|---|---|---|---|
| granite (Ollama) | 3.61 [3.61, 3.65] | 3.62 [3.59, 3.65] | 3.62 [3.60, 3.62] | +0.2%, same | 8.66 [8.62, 26.11] | texts = dflt 5/5, = native 5/5 (both) |
| mini-B | 5.65 [5.56, 6.23] | 5.68 [5.61, 6.30] | 5.83 [5.80, 6.45] | +3.1%, slower | 6.98 [6.93, 7.00] | 1.402e-03 / 1.402e-03; yes / yes |
| mini-h2048 | 3.58 [3.57, 3.59] | 3.58 [3.57, 3.64] | 3.76 [3.73, 3.78] | +5.1%, slower | 4.48 [3.86, 4.52] | 8.128e-03 / 8.128e-03; yes / yes |

* mini-h2048's prefill is 0.579 s with HEAPWARM against 0.725 s without.
* One `old` (DEFAULTS=0) mini-h2048 run hung past 150 s, as in the 32 MiB run, and a watchdog killed it (`mini-watchdog.txt`). With DEFAULTS=0,
  HEAPWARM is off, so this patch cannot be involved.

## Proofs (on this branch's head, rig)

On the merged head ad1cde6db (this branch with origin/r35-pr a01336187 merged in), built on the rig, with `scripts/r30-fold/proofs.sh fin base`
(base = r34-pr f46778bad). Output: `proofs.md`.

* `apply.sh`: rc 0. `check.sh`: "turbo layer reproduces public resolved (615 files checked)". `turbo-lint.sh`: "all 117 patches apply ... ok" (laptop).
* Unit lists (`scripts/r28-fold/checks.sh fin u`): 165/165 passed, `test_turbo_heapwarm_r35` and `test_turbo_defaults_r28` included.
  * The first proofs run, on 1d49c0d42, failed here: the new test had no `VTEST_MAIN` and did not link, so the unit build stopped.
  * Fixed in ad1cde6db. Every timed row above is from builds whose engine, shims and CLI compiled; only that test's binary was missing.
* Stand-in suites (`scripts/ci/standin-suites.sh`, 3 at a time): 17 ok, 0 failed.
* 140-file proof (`scripts/r28-libs2/prove.sh`, no card), base against this head:
  * switches unset: files=140 different=0 empty_hash_files=0 rc_nonzero_base=0 rc_nonzero_fin=0 only_in_fin=0;
  * `VGPU_HOST_GPU_DEFAULTS=0`: files=140 different=0 (same fields, all 0).

## Recommendation

`VGPU_HOST_GPU_HEAPWARM` on by default (it is in 0090's list here): 128 MiB pad, 1 s delay, 2 ms period. It ends gpt-oss's 483a loss under
PARSEAHEAD, and it gains on the first requests of all three models. Texts are unchanged, and server start is unchanged.
* `VGPU_HOST_GPU_HEAPWARM=0` (or `VGPU_HOST_GPU_DEFAULTS=0`) gives round 34's behaviour.
* The cost is up to 128 MiB more resident memory in a process that has run at least 1 s and grown its heap. That memory is touched heap the
  allocator would have used anyway: it is the free top of the heap, kept faulted in.

## Not tested

* Other cards and hosts: the rows are only on this RTX PRO 6000 g7e.4xlarge, 16 vCPUs.
* Kernels without `MADV_POPULATE_WRITE`: the EINVAL stop is covered by code reading only, not run.
* Long-lived servers with many requests: only one server per run, four requests.
* Programs that trim their heap often. A trim followed by regrowth past the done mark between two looks is missed: slower, never different.
* `VGPU_HOST_HEAP=0` together with HEAPWARM: the helper is off then, and that case was read, not timed.
* Pads other than 32 and 128 MiB, delays other than 0 and 1000 ms, and periods other than 2 ms.
* AMD cards and native mode: HEAPWARM is turbo-only, and only the host-GPU runtime starts it.
* `scripts/r35-gptoss/offcpu.py` (the request thread's off-CPU time from `sched:sched_switch`) returned nothing on the rig's perf records. The
  helper's share of 483a was measured instead with CPU samples per thread (`perfwin.py --thread`).
