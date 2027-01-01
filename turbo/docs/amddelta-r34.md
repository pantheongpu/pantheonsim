# Round 34 part G: AMD card path follow-ups (delta by default, the gate's slowdown, a GEMM size estimate)

Branch `r34-amd` off origin/main 95d6eb761. Patch 0133 (`turbo/patches/0133-amdgate.patch`, two lines: the AMD code-object reader keeps each
kernel argument's metadata `.name`); the rest is in the 0090/0110 overlay files. Built and tested without a card on an AWS c7i.4xlarge
(ROCm 7.2.0 compiler and rocBLAS from AMD's apt repository, no driver). Timed rows on a RunPod **MI350X** (gfx950, ROCm 7.2.4, EPYC 9755 limited to
27 CPUs, `VGPU_THREADS=32`); RunPod had no MI300X again. About 30 min of pod time. Scripts: `scripts/r34-amd/`. Data: `docs/amddelta-r34-data/`.

## Answer

1. **`VGPU_HOST_GPU_AMD_DELTA` is now the behaviour whenever `VGPU_HOST_GPU_AMD=1`** (file-only: `{AMD_DELTA, with AMD}` in 0090's
   `kR29DefaultWith`). `VGPU_HOST_GPU_AMD_DELTA=0` or `VGPU_HOST_GPU_DEFAULTS=0` gives round 32's write-through back. `VGPU_HOST_GPU_AMD` itself
   stays off and outside the defaults. On the MI350X, `amd_def` (AMD=1 alone) equals round 33's delta row on every program (vadd64m 0.622 s against
   write-through 1.284; rbgemm4096 0.445 against 0.614; gemm4096 0.381 against 0.463), and the DEFAULTS=0 control `amd_d0` equals write-through.
   Every program prints the same line under `amd_wt` and `amd_def`.
2. **The gate's 3-8% "slowdown with the card never started" is not work the gate does.** On the c7i (no card, gate held off with
   `VGPU_HOST_GPU_AMD_GATE_START_S=1e9`), gemm1024 runs 1.096 s against 1.075 s (+2%), with the same instruction count (135.13e9 against 135.16e9,
   `perf stat -r 5`) and 2% more cycles. The extra samples sit in the simulator's `run_groups` loop, at loads of decoded-instruction fields.
   * A gate that returns "keep" as its first statement still shows it.
   * Padding the stream thread's heap (16 B-4 KiB) or its mmaps (4 KiB-8 MiB) before the first launch does not move it.
   * A `dlmopen` of a second C library on the stream thread removes it. That is what the AMD=1 path does when the card is absent (`start()`),
     which is why that control row ties with card-less turbo.
   * So it is a sensitivity of the simulator's hot loop to the process's memory/loader layout, not a cost of GATE. It moves from run to run of the
     setup: on this pod, rbgemm2048 under the gate is now 5% *faster* than card-less (0.650 against 0.686), and gemm1024 is 5% slower (0.332 against
     0.315; A/A 0.301). No change to the gate would pay; none was made. The proper fix (making the simulator's hot loop insensitive to layout) is
     engine work outside this part.
3. **The gate now prices a rocBLAS/hipBLASLt GEMM kernel before its first launch** (`VGPU_HOST_GPU_AMD_GATE_FLOPS`, on with GATE unless "0").
   * ROCm 7.2's gfx950 libraries name the problem's sizes in the kernel metadata. Counted over every rocBLAS and hipBLASLt code object:
     * `SizesFree0/1/2` + `SizesSum0`, one u32 each: 62,374 kernels;
     * packed `SizesFree` (u96) + `SizesSum`: 3,896 kernels (the fallback libraries).
   * The gate reads them from the launch's argument bytes. The work is 2·M·N·batch·K, priced at 0.01 ns a flop until the simulator has run that
     kernel; after that, at its measured seconds per flop (kept per kernel name, so it carries across sizes).
   * **rbgemm4096 goes from 1.198 s (round 33 gate, 1.91x) to 0.448 s (5.12x), the same as without the gate (0.445).** rbgemm512/1024/2048 stay in the
     simulator, as before (2048 is 17 GFLOP, 0.17 s estimated against the 0.25 s start).

## Rows (MI350X, seconds, median (min-max) of 5 kept runs after 2 warm, 7 runs per row, rows interleaved per run)

* `sim_turbo`, `sim_turbo_aa` (A/A) and `turbo_d0` (`VGPU_HOST_GPU_DEFAULTS=0`): card-less turbo.
* `amd_wt`: `VGPU_HOST_GPU_AMD=1 VGPU_HOST_GPU_AMD_DELTA=0`, round 32's write-through.
* `amd_def`: `VGPU_HOST_GPU_AMD=1` alone; with this branch that means delta copies.
* `amd_d0`: `VGPU_HOST_GPU_AMD=1 VGPU_HOST_GPU_DEFAULTS=0`, the control; it should equal write-through.
* `amd_gate0`: + `VGPU_HOST_GPU_AMD_GATE=1 VGPU_HOST_GPU_AMD_GATE_FLOPS=0`, round 33's gate.
* `amd_gate`: + `VGPU_HOST_GPU_AMD_GATE=1`, this branch's gate.

| program | native | sim_turbo | sim_turbo_aa | turbo_d0 | amd_wt | amd_def | amd_d0 | amd_gate0 | amd_gate | sim_turbo / amd_def | sim_turbo / amd_gate0 | sim_turbo / amd_gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| vadd64m | 0.357 (0.346-0.359) | 0.583 (0.574-0.607) | 0.630 (0.603-0.697) | 0.606 (0.589-0.633) | 1.284 (1.277-1.378) | 0.622 (0.616-0.633) | 1.272 (1.265-1.288) | 0.628 (0.621-0.630) | 0.623 (0.613-0.627) | 0.94x | 0.93x | 0.94x |
| gemm1024 | 0.253 (0.244-0.256) | 0.315 (0.303-0.316) | 0.301 (0.296-0.308) | 0.312 (0.311-0.326) | 0.263 (0.258-0.271) | 0.253 (0.249-0.263) | 0.265 (0.257-0.267) | 0.329 (0.323-0.337) | 0.332 (0.330-0.343) | 1.25x | 0.96x | 0.95x |
| gemm2048 | 0.257 (0.255-0.276) | 2.149 (2.109-2.190) | 2.159 (2.138-2.200) | 2.156 (2.113-2.237) | 0.297 (0.295-0.303) | 0.278 (0.270-0.282) | 0.293 (0.290-0.306) | 0.283 (0.278-0.283) | 0.277 (0.272-0.286) | 7.73x | 7.59x | 7.76x |
| gemm4096 | 0.310 (0.306-0.318) | 16.781 (16.635-17.668) | 17.232 (16.906-18.412) | 17.465 (16.786-17.632) | 0.463 (0.460-0.465) | 0.381 (0.375-0.386) | 0.461 (0.451-0.463) | 0.383 (0.379-0.387) | 0.379 (0.378-0.395) | 44.04x | 43.81x | 44.28x |
| rbgemm1024 | 0.311 (0.305-0.320) | 0.147 (0.142-0.151) | 0.149 (0.147-0.153) | 0.150 (0.136-0.152) | 0.443 (0.435-0.451) | 0.345 (0.338-0.346) | 0.434 (0.431-0.437) | 0.147 (0.144-0.156) | 0.147 (0.146-0.159) | 0.43x | 1.00x | 1.00x |
| rbgemm2048 | 0.306 (0.301-0.343) | 0.686 (0.667-0.690) | 0.683 (0.666-0.747) | 0.689 (0.653-0.721) | 0.470 (0.463-0.479) | 0.364 (0.357-0.365) | 0.468 (0.464-0.474) | 0.654 (0.638-0.656) | 0.650 (0.633-0.681) | 1.88x | 1.05x | 1.06x |
| rbgemm4096 | 0.346 (0.343-0.353) | 2.292 (2.260-2.339) | 2.303 (2.269-2.387) | 2.313 (2.280-2.354) | 0.614 (0.606-0.644) | 0.445 (0.440-0.450) | 0.614 (0.612-0.616) | 1.198 (1.190-1.224) | 0.448 (0.445-0.470) | 5.15x | 1.91x | 5.12x |
| vadd | 0.265 (0.255-0.275) | 0.151 (0.140-0.159) | 0.142 (0.142-0.144) | 0.145 (0.143-0.148) | 0.478 (0.464-0.492) | 0.273 (0.270-0.278) | 0.482 (0.477-0.485) | 0.146 (0.142-0.148) | 0.145 (0.138-0.165) | 0.55x | 1.03x | 1.04x |
| gemm512 | 0.251 (0.248-0.283) | 0.098 (0.091-0.101) | 0.096 (0.092-0.101) | 0.094 (0.089-0.106) | 0.246 (0.240-0.251) | 0.257 (0.243-0.272) | 0.238 (0.237-0.247) | 0.098 (0.094-0.111) | 0.095 (0.090-0.099) | 0.38x | 1.00x | 1.03x |
| rbgemm512 | 0.307 (0.298-0.316) | 0.083 (0.081-0.089) | 0.079 (0.078-0.082) | 0.080 (0.077-0.084) | 0.427 (0.417-0.435) | 0.337 (0.335-0.339) | 0.420 (0.412-0.429) | 0.082 (0.078-0.085) | 0.079 (0.078-0.086) | 0.25x | 1.01x | 1.05x |
| stencil | 0.263 (0.246-0.287) | 0.021 (0.020-0.023) | 0.022 (0.019-0.025) | 0.020 (0.020-0.023) | 0.249 (0.247-0.258) | 0.263 (0.255-0.272) | 0.248 (0.241-0.257) | 0.021 (0.020-0.022) | 0.021 (0.018-0.027) | 0.08x | 1.00x | 1.00x |
| softmax | 0.256 (0.245-0.275) | 0.050 (0.047-0.054) | 0.048 (0.044-0.051) | 0.047 (0.045-0.052) | 0.260 (0.259-0.267) | 0.265 (0.259-0.279) | 0.256 (0.251-0.271) | 0.049 (0.044-0.060) | 0.054 (0.045-0.061) | 0.19x | 1.02x | 0.93x |
| rope_fast | 0.266 (0.246-0.274) | 0.033 (0.029-0.041) | 0.029 (0.027-0.030) | 0.030 (0.027-0.033) | 0.277 (0.271-0.284) | 0.263 (0.256-0.272) | 0.266 (0.260-0.277) | 0.029 (0.028-0.036) | 0.030 (0.029-0.032) | 0.13x | 1.14x | 1.10x |
| kernel_sums | 0.237 (0.226-0.251) | 0.021 (0.019-0.023) | 0.020 (0.015-0.021) | 0.017 (0.016-0.021) | 0.243 (0.240-0.244) | 0.236 (0.226-0.247) | 0.239 (0.237-0.246) | 0.017 (0.016-0.020) | 0.019 (0.018-0.023) | 0.09x | 1.24x | 1.11x |
| gelu_tanh | 0.256 (0.241-0.258) | 0.031 (0.030-0.032) | 0.030 (0.029-0.036) | 0.032 (0.028-0.034) | 0.264 (0.257-0.284) | 0.261 (0.248-0.271) | 0.261 (0.255-0.263) | 0.033 (0.031-0.034) | 0.029 (0.028-0.033) | 0.12x | 0.94x | 1.07x |
| delta_test | 0.300 (0.284-0.318) | 0.123 (0.113-0.125) | 0.115 (0.107-0.123) | 0.113 (0.109-0.119) | 0.394 (0.386-0.413) | 0.341 (0.334-0.358) | 0.390 (0.384-0.399) | 0.125 (0.116-0.133) | 0.122 (0.112-0.134) | 0.36x | 0.98x | 1.01x |

The A/A pair agrees within the noise of each row (the widest: vadd64m 0.583 against 0.630, gemm4096 16.78 against 17.23). On the 20 ms rows, ±3 ms
is run-to-run noise. `turbo_d0` matches the defaults: no 0090 switch acts on AMD launches.

Gate decisions (summary lines in `rows.tsv`):
* `amd_gate` sends rbgemm4096's three launches to the card (round 33: the first stayed in the simulator).
* The gate keeps the card off for rbgemm512/1024/2048, gemm512/1024, vadd, stencil, softmax, rope_fast, kernel_sums, gelu_tanh and delta_test.
* It sends gemm2048/4096 and vadd64m from their first launch.

Copies, `amd_def` per run (write-through in brackets), as round 33's delta:
* vadd64m: 512 MiB pushed, 256 MiB pulled [3841 / 3841];
* gemm4096: 128 / 64 [577 / 577];
* rbgemm4096: 134 / 64 [1054 / 1054].

## No-card decides (c7i.4xlarge, 16 vCPUs, gfx950 programs under amd/mi350x, median (min-max) of 10 kept runs after 2 warm, interleaved; `c7i-ab1.tsv`)

| program | sim_turbo | sim_turbo (A/A) | AMD=1 + GATE, card never starts | AMD=1, ROCm absent (every launch refused) |
| --- | --- | --- | --- | --- |
| gemm512 | 0.173 (0.168-0.179) | 0.173 (0.167-0.179) | 0.174 (0.171-0.178) | 0.171 (0.168-0.182) |
| gemm1024 | 1.075 (1.068-1.081) | 1.079 (1.072-1.097) | 1.096 (1.088-1.105) | 1.079 (1.074-1.088) |
| rbgemm1024 | 0.355 (0.349-0.366) | 0.355 (0.353-0.362) | 0.359 (0.357-0.380) | 0.356 (0.353-0.368) |
| kernel_sums | 0.016 (0.016-0.021) | 0.016 (0.015-0.021) | 0.019 (0.016-0.022) | 0.017 (0.016-0.022) |

`c7i-decides.tsv` is an earlier 7-run pass with all rows. On the c7i's slower CPU, round 33's gate sends gemm1024's later launches toward the card, which
fails there. So that pass is not a clean card-never-starts row; the A/B above holds the gate off.

The perf bisection (gemm1024, `perf stat -r 3`, cycles / elapsed s):
* card-less 57.5e9 / 1.08;
* gate returning at once 58.8e9 / 1.10;
* the same plus a `dlmopen` of libc 57.7e9 / 1.08;
* the same plus a heap pad of 16-4096 B 58.7-58.9e9 / 1.09-1.10;
* the same plus an mmap of 4 KiB-8 MiB 58.4-58.8e9 / 1.09-1.10;
* environment length padded like the gate's variables 57.6e9 / 1.07.

The diagnostic switches were a local build only and are not in the branch.

## Verify error per timed row (`VGPU_HOST_GPU_AMD_VERIFY=1`, default tolerance, `verify.tsv`)

Identical to round 33's MI350X table:
* vadd64m, gemm512-4096, vadd, stencil and delta_test: 0 different.
* rbgemm512 / 1024 / 2048 / 4096: max_rel 1.45e-5 / 2.1e-4 / 2.9e-6 / 1.4e-6.
* softmax 0, kernel_sums 2.9e-7, gelu_tanh 6.5e-4, rope_fast 0.0255.

These come from the simulator's MFMA and transcendental rounding (turbo/docs/mi300x-r32.md 3b), not from the card path. Every run of every row printed PASS. Each
program's line is the same under amd_wt and amd_def, and under amd_gate0 and amd_gate wherever both ran on the same side. rocBLAS's `worst_rel`
differs between card and simulator, as it did in round 33.

## Proofs

* Unit tests:
  * `test_turbo_defaults_r28` 9/9 (new case `round34_amd_delta_with_amd`);
  * `test_turbo_amdcard_r33` 9/9 (new case `gate_gemm_flops_from_arguments`: both argument forms, batch 0, short or odd arguments, the 512-4096 choices);
  * `test_turbo_amdcard_r30` 9/9.
* `turbo/tools/check.sh`: 615 files.
* Stand-in card (`tools/amdcard-r33/run_stub.sh`, now 9 rows): PASS on the c7i. New rows:
  * `amddef` (AMD=1 alone) copies exactly the delta row's bytes (63 MB in, 90 MB out);
  * `wtd0` (DEFAULTS=0) copies write-through's (310 / 310 MB).
* 140-file proof (`scripts/r6prove/prove.sh`, 95d6eb761 against this branch, c7i, CUDA 13.0): files=140 different=0.

## Recommendation

* `VGPU_HOST_GPU_AMD_DELTA`: on with AMD=1, as done here.
* `VGPU_HOST_GPU_AMD_GATE`: still opt-in, but its one real cost (rbgemm4096) is gone. Main could consider it as AMD=1's default next round.
  * Against: rbgemm2048 and gemm1024 stay in the simulator when the card would win (1.88x and 1.25x), because the gate decides per launch and does
    not know a program will make three.
  * For: it turns ten small-program losses (0.08x-0.55x) into ties.
* `VGPU_HOST_GPU_AMD_GATE_FLOPS`: on with the gate (as done). `VGPU_HOST_GPU_AMD_GATE_FLOP_NS` (0.01) is the MI350X pod's EPYC rate; slower hosts would
  want more (the c7i measured 0.027-0.048), which only keeps more launches in the simulator.

## Not done / not tested

* The MI300X (gfx942): no stock again. The gfx942 libraries were not surveyed for argument names; the gate falls back to round 33's estimate for
  a kernel without them.
* A fix for the simulator's layout sensitivity: engine work, not a gate change.
* A program-level gate (one that would send rbgemm2048's three launches to the card).
* Ollama-ROCm, multi-device and peer launches, and host-mapped memory (unchanged from round 33).
* `run_stub.sh` in CI (still needs a CMake hook).
* The pod's own stub/unit runs (done on the c7i only, to save pod time).
