# CPU turbo, phase 0: baselines (exact engine, before any turbo kernel exists)

Measured 2026-11-18 by the bench workstream. Plan: `turbo/docs/turbo-cpu.md`. Nothing here is an estimate: every number comes from
`turbo/tools/cpu-bench.sh` runs on the two machines below, and the full tables (including the raw spread of every side) follow.

## What was measured, and how

* **Workloads**: `turbo/files/tools/bench/kernels/bench_turbo.cu`, 19 programs, one workload per process, each self-checking
  against a double-precision host reference **within a stated tolerance** (turbo is not bit exact) and printing PASS only inside it.
  Special values (zeros, infinities, NaN, overflow, underflow, ties) are checked by class before the timed phase.
  `wmma_f16 wmma_bf16 wmma_tf32 mma_f16 mma_bf16 mma_tf32` (tensor, `mma.sync` m16n8k16 and m16n8k8), `hfma2_f16 hfma2_bf16`
  (packed `HFMA2` / `HFMA2.BF16_V2` recurrences), `cvt` (f32 <-> f16, f32 <-> bf16, packed), `rcp rsqrt sqrt ex2 lg2 sin cos tanh`
  (PTX `.approx`, the MUFU unit), `fdiv` (IEEE f32 division, the FCHK idiom), `ml_mix` (wmma + ex2 + rcp + f16 HFMA2 + bf16 rounding).
  The SASS of the sm_90 binary contains `HMMA.16816.F32`, `.BF16`, `HMMA.1684/1688.F32.TF32`, `HFMA2`, `HFMA2.BF16_V2`,
  `F2FP.F16/BF16.F32.PACK_AB`, `MUFU.{RCP,RSQ,SQRT,EX2,LG2,SIN,COS,TANH}` and `FCHK` (checked with `cuobjdump -sass`).
  Each full-size run takes 3 to 8 s of simulator CPU time on the machines below (the Ampere-rule runs use `--scale 20`).
* **Tolerances** (constants beside each workload; the BENCH line prints `worst_err_over_bound`, 0 = exact, 1 = at the bound):
  tensor: `3 * iters * 2^-23` relative (positive operands with 8 significant bits, so only the f32 accumulation differs;
  measured worst case on the exact engine: Hopper rule up to 1.2 ulp of the final value per step, Ampere rule up to 2.04, depending on where the result sits in its binade); packed f16 / bf16: 4 ulp of the format around the recurrence's fixed
  point; conversions: 2^-11 (f16) and 2^-8 (bf16) relative per sum; rcp rsqrt sqrt ex2: 2^-20 relative (hardware is about 2^-22);
  lg2 2^-20 relative + 2^-20 absolute; sin cos 2^-19 absolute on [-2, 2); tanh 2^-10 relative + 2^-16 absolute; fdiv 1 ulp.
  Sums use f32 within a round of 256 terms and a double total across rounds, so the bound does not loosen with run length.
* **Harness**: each workload under setting A and setting B, alternating A B A B for 5 pairs (3 for the Ampere table), one simulator
  thread (`VGPU_THREADS=1`), pinned to one CPU with `taskset` (its SMT sibling idle), `VGPU_QUIET=1`, `VGPU_GPU=nvidia/h100`
  unless stated, a clean `VGPU_*` environment. Time = `wait4` user + system of that process. Reported: median wall and CPU time per
  side, the median of the per-pair ratio B/A (with min..max), the spread of each side (max - min over median), warp instructions
  (`VGPU_COUNTERS`, one run per side, exact) and warp-instructions per CPU second (process CPU time, like `bench.sh`).
* **Settings**: `exact` = nothing set. `interim` = `VGPU_TC_EXACT=0 VGPU_MUFU_EXACT=0`, the stand-in for turbo until the CPU-turbo
  kernels land (`turbo` = `VGPU_TURBO_CPU=1` is already a name in the harness). `tc0` = `VGPU_TC_EXACT=0` only.
* **Engine**: the layered engine built from origin/main `d49348aa` (`cmake -B build -DVGPU_LTO=OFF`, g++ 13.3, Release), default profile
  `nvidia/h100` (compute capability 9.0, the Hopper tensor-sum rule). Workload binary: nvcc 13.0.88, `-O2 -arch=sm_90`
  (sha256 starts `6214a59bd2b0b476`), and `-arch=sm_86` (sha256 starts `b47c31a1991577d7`) for the RTX 3060 profile.
  Same binary on both machines, compiled once on server2 (no GPU needed) and kept as the cached artifact
  `~/.cache/vgpu-bench/bench_turbo.<hash of source + arch>`.

| | server2 | AWS rig (`i-0xxxxxxxxxxxxxxxx`, c7i.2xlarge) |
| --- | --- | --- |
| CPU | AMD Ryzen 9 9950X (Zen 5), 16 cores / 32 threads | Intel Xeon Platinum 8488C (Sapphire Rapids), 4 cores / 8 vCPUs, KVM |
| ISA relevant here | AVX-512 F/BW/VL, BF16, VNNI; no FP16, no AMX | the same plus AVX512-FP16, AMX (tile, bf16, int8); AMX permission request works |
| Pinned | CPU 15 (sibling 31 idle), `nice -n 19` | vCPU 2 (sibling 6 idle) |
| State | idle-gated (load < 6, >= 5 GB free); shared with production Postgres, load 2 to 5 during the runs; cpufreq governor `powersave`, boost on | nothing else running (load 1.0) |
| Kernel | 7.0.0-43-generic | 7.0.0-1017-aws |

## Noise: the A/A control (the same build against itself)

Largest |B/A - 1| over the 19 workloads: **server2 1.0%** (largest single-side spread 3.6%, fdiv), **rig 0.4%** (spread 1.8%).
Both are under the 3% the project set, so a difference above about 3% on server2 and 1% on the rig is believable; the quiet rig is
the better machine for small effects. On server2 the fast workloads (`hfma2`, `cvt`, `fdiv`, the MUFU set) carry 1 to 3% spread.

## Findings

1. **The Hopper rule is expensive.** On the default H100 profile the exact tensor sum is **26x to 43x slower** than the sequential
   sum (`VGPU_TC_EXACT=0`) on these workloads (B/A 0.023 to 0.038): f16 wmma 43x on Zen 5 and 37x on Sapphire Rapids, bf16 40x and 34x,
   tf32 31x and 26x, mma f16 42x and 36x, mma bf16 38x and 32x, mma tf32 32x and 28x. Exact warp-instructions per second are
   8 to 28 M/s; the sequential sum runs at 270 to 900 M/s. Instruction counts are identical in both modes.
2. **`VGPU_TC_EXACT=0` on the RTX 3060 (Ampere rule) is 1.9x to 3.8x, not 3.5x to 4.5x.** wmma and mma in f16 and bf16: 1.9x to 2.0x on
   Zen 5, 2.5x to 2.6x on the rig; tf32: 3.7x to 3.8x on Zen 5 and 3.6x to 3.8x on the rig. The older figure holds only for tf32 and was measured before the exact path got faster.
   On the H100 profile the sequential path is the current floor for tensor work (0.11 s against 4.8 s for 60.7 M instructions on Zen 5, `wmma_f16`);
   what a fused or AVX512-BF16 kernel must beat is the `tc0` side, not the exact one.
3. **MUFU model (`VGPU_MUFU_EXACT=0`) is worth little except for rcp, rsqrt, sqrt and division**: rcp, rsqrt, sqrt 2.1x to 2.4x faster on both
   machines; fdiv 1.42x to 1.45x faster; ex2 1.10x to 1.16x and lg2 1.08x to 1.11x; sin, cos and tanh within +-7% (sin is 4% to 6% *slower* with it off on both,
   cos 7% slower on Zen 5 and level on the rig; tanh 6% faster on Zen 5, 1% on the rig). The ceiling for turbo on special functions is therefore the host-precision
   path, and the plan's measured "2 to 3%" for whole programs stands.
4. **Packed f16, bf16 and conversions have no switch today**, so `interim` leaves them unchanged (B/A 1.00): these are the baselines to beat.
   Zen 5 / Sapphire Rapids, exact: `hfma2_f16` 2.0 G instructions in 3.0 s / 6.3 s (670 M / 318 M warp-instr/s), `hfma2_bf16` 0.50 G in
   4.2 s / 6.7 s (120 M / 75 M, bf16 is 5.6x and 4.2x slower per instruction than f16), `cvt` 7.7 G instructions in 3.7 s / 6.4 s
   (the cheapest per instruction: 2.1 G / 1.2 G).
5. **`ml_mix`** (one wmma per step plus the epilogue) is 2.8x faster with `interim` on Zen 5 and 2.5x on the rig, almost all of it the tensor sum.
6. The tolerances hold for the exact engine with margin: worst error over bound is 0.54 (`ml_mix`), 0.44 (`fdiv`), 0.40 (tensor f16/bf16,
   Hopper rule), 0.40 (hfma2), at most 0.17 elsewhere; the sequential sum gives the same errors (0.31 and 0.20 on the tensor workloads).
   A turbo kernel that is worse than the exact engine by more than the headroom shows up as a FAIL, not as a speed-up.

## Reproduce

```
# compile once (no GPU needed), cache by hash of source + arch
nvcc -std=c++17 -O2 -arch=sm_90 -cudart shared -Xcompiler -ffp-contract=off turbo/files/tools/bench/kernels/bench_turbo.cu -o ~/.cache/vgpu-bench/bench_turbo.<key>
# the engine's shim must be built:  ninja vgpucudart vgpucuda  in build/engine-build
turbo/tools/cpu-bench.sh --build build/engine-build --cpu 2 --a exact --b exact   --pairs 5 --no-counters   # A/A control
turbo/tools/cpu-bench.sh --build build/engine-build --cpu 2 --a exact --b interim --pairs 5                  # exact vs interim
turbo/tools/cpu-bench.sh --build build/engine-build --cpu 2 --a exact --b turbo   --pairs 5                  # once the kernels land
turbo/tools/cpu-bench.sh --arch sm_86 --gpu nvidia/rtx3060 --scale 20 --workloads wmma_f16 ... --a exact --b tc0 --pairs 3
```
`--help` lists the settings. Take the machine lock (`flock -w 1800 /tmp/turbo-cpu.lock`) around every run on the shared machines.

## Full tables

Engine `d49348aa` for every table; the harness is this branch (`turbo-cpu/bench`).

### server2 (Zen 5)

#### A/A control, h100 profile

A/A control, h100 profile: exact vs exact, 5 pairs alternating A B A B, pinned to CPU 15, VGPU_THREADS=1, VGPU_GPU=nvidia/h100, size full

Machine: AMD Ryzen 9 9950X 16-Core Processor, 32 logical CPUs, kernel 7.0.0-43-generic, load at start 1.78; ISA: avx2 avx512f avx512bw avx512vl avx512_bf16 avx512_vnni; commit d49348aa; 2026-11-18 18:36Z.
A = `exact` (no switches), B = `exact` (no switches).

| workload | A wall s | B wall s | A CPU s | B CPU s | B/A CPU (median; min..max) | spread A / B | A warp-instr/s | B warp-instr/s | instr A | instr B | worst err/bound B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| wmma_f16 | 4.82 | 4.82 | 4.82 | 4.82 | 1.000 (1.000..1.002) | 0.3% / 0.1% | n/a | n/a | 0 | 0 | 0.386 |
| wmma_bf16 | 4.83 | 4.83 | 4.83 | 4.83 | 1.000 (1.000..1.000) | 0.0% / 0.1% | n/a | n/a | 0 | 0 | 0.386 |
| wmma_tf32 | 5.37 | 5.37 | 5.37 | 5.37 | 1.001 (0.999..1.002) | 0.3% / 0.4% | n/a | n/a | 0 | 0 | 0.325 |
| mma_f16 | 4.84 | 4.84 | 4.84 | 4.84 | 1.000 (0.999..1.000) | 0.1% / 0.1% | n/a | n/a | 0 | 0 | 0.401 |
| mma_bf16 | 4.85 | 4.85 | 4.85 | 4.85 | 1.000 (0.999..1.001) | 0.1% / 0.1% | n/a | n/a | 0 | 0 | 0.401 |
| mma_tf32 | 3.99 | 4.00 | 3.99 | 4.00 | 1.001 (0.998..1.003) | 0.8% / 0.4% | n/a | n/a | 0 | 0 | 0.255 |
| hfma2_f16 | 3.01 | 3.00 | 3.01 | 3.00 | 0.999 (0.992..1.005) | 0.8% / 0.9% | n/a | n/a | 0 | 0 | 0.395 |
| hfma2_bf16 | 4.20 | 4.19 | 4.20 | 4.19 | 0.999 (0.992..1.004) | 1.0% / 0.4% | n/a | n/a | 0 | 0 | 0.399 |
| cvt | 3.65 | 3.64 | 3.65 | 3.64 | 0.995 (0.988..1.004) | 2.0% / 1.2% | n/a | n/a | 0 | 0 | 0.000 |
| rcp | 4.19 | 4.20 | 4.19 | 4.20 | 1.000 (0.991..1.017) | 2.1% / 1.9% | n/a | n/a | 0 | 0 | 0.083 |
| rsqrt | 4.38 | 4.37 | 4.38 | 4.37 | 0.999 (0.989..1.002) | 1.3% / 1.9% | n/a | n/a | 0 | 0 | 0.089 |
| sqrt | 4.40 | 4.39 | 4.40 | 4.39 | 0.999 (0.991..1.015) | 0.9% / 1.6% | n/a | n/a | 0 | 0 | 0.086 |
| ex2 | 4.47 | 4.45 | 4.47 | 4.45 | 0.996 (0.989..1.004) | 0.6% / 1.4% | n/a | n/a | 0 | 0 | 0.116 |
| lg2 | 4.59 | 4.58 | 4.59 | 4.58 | 0.998 (0.986..1.012) | 1.9% / 1.6% | n/a | n/a | 0 | 0 | 0.110 |
| sin | 4.26 | 4.29 | 4.26 | 4.29 | 1.010 (0.987..1.019) | 1.6% / 2.1% | n/a | n/a | 0 | 0 | 0.134 |
| cos | 4.26 | 4.27 | 4.26 | 4.27 | 1.002 (0.999..1.010) | 1.6% / 1.3% | n/a | n/a | 0 | 0 | 0.174 |
| tanh | 4.89 | 4.88 | 4.89 | 4.88 | 0.997 (0.996..1.003) | 1.4% / 0.9% | n/a | n/a | 0 | 0 | 0.009 |
| fdiv | 3.75 | 3.72 | 3.75 | 3.72 | 0.994 (0.992..1.011) | 3.6% / 3.0% | n/a | n/a | 0 | 0 | 0.436 |
| ml_mix | 4.61 | 4.63 | 4.61 | 4.63 | 1.006 (0.996..1.009) | 0.6% / 0.9% | n/a | n/a | 0 | 0 | 0.537 |

Largest |B/A - 1| over the workloads: 1.0%; largest spread (max-min over median CPU time of one side): 3.6%.
This is an A/A control (the same setting on both sides): the largest |B/A - 1| is the noise floor.

#### exact against interim, h100 profile

exact vs interim, h100 profile: exact vs interim, 5 pairs alternating A B A B, pinned to CPU 15, VGPU_THREADS=1, VGPU_GPU=nvidia/h100, size full

Machine: AMD Ryzen 9 9950X 16-Core Processor, 32 logical CPUs, kernel 7.0.0-43-generic, load at start 2.00; ISA: avx2 avx512f avx512bw avx512vl avx512_bf16 avx512_vnni; commit d49348aa; 2026-11-18 18:50Z.
A = `exact` (no switches), B = `interim` (VGPU_TC_EXACT=0,VGPU_MUFU_EXACT=0).

| workload | A wall s | B wall s | A CPU s | B CPU s | B/A CPU (median; min..max) | spread A / B | A warp-instr/s | B warp-instr/s | instr A | instr B | worst err/bound B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| wmma_f16 | 4.85 | 0.11 | 4.85 | 0.11 | 0.023 (0.023..0.023) | 0.1% / 0.9% | 12.50 M | 542.95 M | 60,659,968 | 60,659,968 | 0.309 |
| wmma_bf16 | 4.86 | 0.12 | 4.86 | 0.12 | 0.025 (0.025..0.025) | 0.2% / 0.5% | 12.48 M | 503.90 M | 60,659,968 | 60,659,968 | 0.309 |
| wmma_tf32 | 5.40 | 0.17 | 5.40 | 0.17 | 0.032 (0.032..0.032) | 0.2% / 0.4% | 22.33 M | 695.50 M | 120,471,744 | 120,471,744 | 0.204 |
| mma_f16 | 4.86 | 0.12 | 4.86 | 0.12 | 0.024 (0.024..0.024) | 0.2% / 1.0% | 17.13 M | 716.07 M | 83,216,128 | 83,216,128 | 0.307 |
| mma_bf16 | 4.86 | 0.12 | 4.86 | 0.12 | 0.026 (0.025..0.026) | 0.1% / 1.5% | 17.12 M | 670.07 M | 83,216,128 | 83,216,128 | 0.307 |
| mma_tf32 | 3.99 | 0.12 | 3.99 | 0.12 | 0.031 (0.031..0.031) | 0.4% / 1.0% | 27.84 M | 903.48 M | 110,936,128 | 110,936,128 | 0.197 |
| hfma2_f16 | 3.00 | 3.00 | 3.00 | 3.00 | 1.001 (0.992..1.009) | 1.2% / 1.0% | 669.32 M | 669.52 M | 2,006,470,964 | 2,006,470,964 | 0.395 |
| hfma2_bf16 | 4.20 | 4.20 | 4.20 | 4.20 | 1.001 (0.997..1.015) | 0.5% / 1.8% | 119.58 M | 119.49 M | 501,674,165 | 501,674,165 | 0.399 |
| cvt | 3.66 | 3.66 | 3.66 | 3.66 | 1.003 (0.996..1.017) | 0.3% / 2.1% | 2112.16 M | 2108.96 M | 7,727,550,674 | 7,727,550,674 | 0.000 |
| rcp | 4.20 | 1.81 | 4.20 | 1.81 | 0.435 (0.423..0.436) | 2.5% / 1.3% | 651.49 M | 1509.62 M | 2,733,632,171 | 2,733,632,171 | 0.057 |
| rsqrt | 4.35 | 1.98 | 4.35 | 1.98 | 0.453 (0.452..0.460) | 1.8% / 1.9% | 628.54 M | 1381.99 M | 2,733,632,171 | 2,733,632,171 | 0.059 |
| sqrt | 4.38 | 1.90 | 4.38 | 1.90 | 0.430 (0.424..0.435) | 1.7% / 1.3% | 623.70 M | 1440.10 M | 2,733,632,171 | 2,733,632,171 | 0.060 |
| ex2 | 4.49 | 3.86 | 4.49 | 3.86 | 0.860 (0.836..0.880) | 1.5% / 5.8% | 608.41 M | 708.33 M | 2,733,632,171 | 2,733,632,171 | 0.059 |
| lg2 | 4.62 | 4.15 | 4.62 | 4.15 | 0.898 (0.893..0.906) | 1.5% / 1.1% | 591.19 M | 658.21 M | 2,733,632,171 | 2,733,632,171 | 0.039 |
| sin | 4.27 | 4.46 | 4.27 | 4.46 | 1.044 (1.036..1.054) | 0.7% / 1.5% | 728.57 M | 698.07 M | 3,112,103,660 | 3,112,103,660 | 0.043 |
| cos | 4.24 | 4.55 | 4.24 | 4.55 | 1.072 (1.056..1.084) | 2.1% / 1.6% | 734.48 M | 683.97 M | 3,112,103,660 | 3,112,103,660 | 0.130 |
| tanh | 4.88 | 4.63 | 4.88 | 4.63 | 0.943 (0.942..0.961) | 1.5% / 1.6% | 560.65 M | 590.67 M | 2,733,632,171 | 2,733,632,171 | 0.000 |
| fdiv | 3.73 | 2.58 | 3.73 | 2.58 | 0.692 (0.681..0.698) | 1.1% / 2.9% | 1519.16 M | 2197.27 M | 5,671,525,758 | 5,671,525,758 | 0.436 |
| ml_mix | 4.61 | 1.62 | 4.61 | 1.62 | 0.351 (0.339..0.355) | 1.2% / 4.3% | 345.21 M | 984.18 M | 1,592,950,848 | 1,592,950,848 | 0.537 |

Largest |B/A - 1| over the workloads: 97.7%; largest spread (max-min over median CPU time of one side): 5.8%.

#### exact against `VGPU_TC_EXACT=0`, rtx3060 profile (Ampere rule), `--scale 20`

exact vs VGPU_TC_EXACT=0, rtx3060 profile (Ampere rule), scale 20: exact vs tc0, 3 pairs alternating A B A B, pinned to CPU 15, VGPU_THREADS=1, VGPU_GPU=nvidia/rtx3060, size full, scale 20

Machine: AMD Ryzen 9 9950X 16-Core Processor, 32 logical CPUs, kernel 7.0.0-43-generic, load at start 4.98; ISA: avx2 avx512f avx512bw avx512vl avx512_bf16 avx512_vnni; commit d49348aa; 2026-11-18 19:04Z.
A = `exact` (no switches), B = `tc0` (VGPU_TC_EXACT=0).

| workload | A wall s | B wall s | A CPU s | B CPU s | B/A CPU (median; min..max) | spread A / B | A warp-instr/s | B warp-instr/s | instr A | instr B | worst err/bound B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| wmma_f16 | 4.04 | 2.06 | 4.04 | 2.06 | 0.511 (0.511..0.512) | 0.2% / 0.4% | 208.74 M | 408.51 M | 843,184,576 | 843,184,576 | 0.296 |
| wmma_bf16 | 4.17 | 2.22 | 4.17 | 2.22 | 0.533 (0.531..0.536) | 0.2% / 0.6% | 201.99 M | 379.03 M | 843,184,576 | 843,184,576 | 0.296 |
| wmma_tf32 | 11.56 | 3.02 | 11.56 | 3.02 | 0.261 (0.260..0.262) | 0.3% / 0.7% | 208.36 M | 798.42 M | 2,407,762,464 | 2,407,762,464 | 0.216 |
| mma_f16 | 4.11 | 2.07 | 4.11 | 2.07 | 0.502 (0.501..0.505) | 0.6% / 0.4% | 230.72 M | 458.50 M | 947,574,016 | 947,574,016 | 0.272 |
| mma_bf16 | 4.28 | 2.23 | 4.28 | 2.23 | 0.522 (0.518..0.526) | 1.5% / 0.0% | 221.37 M | 424.29 M | 947,574,016 | 947,574,016 | 0.272 |
| mma_tf32 | 7.85 | 2.13 | 7.85 | 2.13 | 0.273 (0.267..0.273) | 1.9% / 0.4% | 160.98 M | 591.94 M | 1,263,412,960 | 1,263,412,960 | 0.227 |

Largest |B/A - 1| over the workloads: 73.9%; largest spread (max-min over median CPU time of one side): 1.9%.

### AWS rig (Sapphire Rapids)

#### A/A control, h100 profile

A/A control, h100 profile: exact vs exact, 5 pairs alternating A B A B, pinned to CPU 2, VGPU_THREADS=1, VGPU_GPU=nvidia/h100, size full

Machine: Intel(R) Xeon(R) Platinum 8488C, 8 logical CPUs, kernel 7.0.0-1017-aws, load at start 0.78; ISA: avx2 avx512f avx512bw avx512vl avx512_bf16 avx512_vnni avx512_fp16 amx_tile amx_bf16; commit d49348aa; 2026-11-18 18:36Z.
A = `exact` (no switches), B = `exact` (no switches).

| workload | A wall s | B wall s | A CPU s | B CPU s | B/A CPU (median; min..max) | spread A / B | A warp-instr/s | B warp-instr/s | instr A | instr B | worst err/bound B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| wmma_f16 | 7.57 | 7.57 | 7.57 | 7.57 | 1.000 (0.999..1.001) | 0.1% / 0.1% | n/a | n/a | 0 | 0 | 0.386 |
| wmma_bf16 | 7.58 | 7.59 | 7.58 | 7.59 | 1.000 (1.000..1.001) | 0.1% / 0.1% | n/a | n/a | 0 | 0 | 0.386 |
| wmma_tf32 | 8.36 | 8.36 | 8.36 | 8.36 | 1.000 (0.999..1.000) | 0.1% / 0.1% | n/a | n/a | 0 | 0 | 0.325 |
| mma_f16 | 7.58 | 7.57 | 7.57 | 7.57 | 1.000 (0.999..1.000) | 0.2% / 0.1% | n/a | n/a | 0 | 0 | 0.401 |
| mma_bf16 | 7.59 | 7.59 | 7.59 | 7.59 | 1.000 (1.000..1.000) | 0.1% / 0.1% | n/a | n/a | 0 | 0 | 0.401 |
| mma_tf32 | 6.40 | 6.40 | 6.40 | 6.40 | 1.000 (1.000..1.001) | 0.1% / 0.1% | n/a | n/a | 0 | 0 | 0.255 |
| hfma2_f16 | 6.30 | 6.30 | 6.30 | 6.30 | 0.999 (0.987..1.001) | 1.8% / 0.5% | n/a | n/a | 0 | 0 | 0.395 |
| hfma2_bf16 | 6.66 | 6.66 | 6.66 | 6.66 | 1.000 (0.996..1.004) | 0.5% / 0.7% | n/a | n/a | 0 | 0 | 0.399 |
| cvt | 6.37 | 6.36 | 6.37 | 6.36 | 1.000 (0.994..1.003) | 0.8% / 0.5% | n/a | n/a | 0 | 0 | 0.000 |
| rcp | 6.70 | 6.71 | 6.70 | 6.71 | 1.001 (1.000..1.003) | 0.1% / 0.2% | n/a | n/a | 0 | 0 | 0.083 |
| rsqrt | 7.13 | 7.13 | 7.13 | 7.13 | 0.999 (0.998..1.001) | 0.1% / 0.2% | n/a | n/a | 0 | 0 | 0.089 |
| sqrt | 7.51 | 7.51 | 7.51 | 7.51 | 1.000 (0.999..1.001) | 0.4% / 0.3% | n/a | n/a | 0 | 0 | 0.086 |
| ex2 | 7.20 | 7.19 | 7.20 | 7.19 | 0.999 (0.995..1.000) | 0.5% / 0.1% | n/a | n/a | 0 | 0 | 0.116 |
| lg2 | 7.83 | 7.85 | 7.83 | 7.85 | 1.001 (0.997..1.004) | 0.3% / 0.4% | n/a | n/a | 0 | 0 | 0.110 |
| sin | 6.65 | 6.66 | 6.65 | 6.66 | 1.001 (0.999..1.001) | 0.1% / 0.1% | n/a | n/a | 0 | 0 | 0.134 |
| cos | 6.66 | 6.64 | 6.66 | 6.64 | 0.998 (0.994..1.007) | 0.7% / 1.0% | n/a | n/a | 0 | 0 | 0.174 |
| tanh | 8.02 | 8.03 | 8.02 | 8.03 | 1.001 (0.999..1.002) | 0.3% / 0.5% | n/a | n/a | 0 | 0 | 0.009 |
| fdiv | 6.41 | 6.38 | 6.41 | 6.38 | 0.996 (0.995..1.002) | 0.6% / 0.3% | n/a | n/a | 0 | 0 | 0.436 |
| ml_mix | 7.70 | 7.70 | 7.70 | 7.70 | 1.000 (1.000..1.002) | 0.1% / 0.1% | n/a | n/a | 0 | 0 | 0.537 |

Largest |B/A - 1| over the workloads: 0.4%; largest spread (max-min over median CPU time of one side): 1.8%.
This is an A/A control (the same setting on both sides): the largest |B/A - 1| is the noise floor.

#### exact against interim, h100 profile

exact vs interim, h100 profile: exact vs interim, 5 pairs alternating A B A B, pinned to CPU 2, VGPU_THREADS=1, VGPU_GPU=nvidia/h100, size full

Machine: Intel(R) Xeon(R) Platinum 8488C, 8 logical CPUs, kernel 7.0.0-1017-aws, load at start 1.01; ISA: avx2 avx512f avx512bw avx512vl avx512_bf16 avx512_vnni avx512_fp16 amx_tile amx_bf16; commit d49348aa; 2026-11-18 18:59Z.
A = `exact` (no switches), B = `interim` (VGPU_TC_EXACT=0,VGPU_MUFU_EXACT=0).

| workload | A wall s | B wall s | A CPU s | B CPU s | B/A CPU (median; min..max) | spread A / B | A warp-instr/s | B warp-instr/s | instr A | instr B | worst err/bound B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| wmma_f16 | 7.57 | 0.20 | 7.57 | 0.20 | 0.027 (0.026..0.027) | 0.1% / 1.8% | 8.01 M | 300.63 M | 60,659,968 | 60,659,968 | 0.309 |
| wmma_bf16 | 7.58 | 0.22 | 7.58 | 0.22 | 0.029 (0.029..0.030) | 0.1% / 1.4% | 8.00 M | 271.37 M | 60,659,968 | 60,659,968 | 0.309 |
| wmma_tf32 | 8.36 | 0.32 | 8.36 | 0.32 | 0.038 (0.038..0.038) | 0.1% / 0.3% | 14.41 M | 377.29 M | 120,471,744 | 120,471,744 | 0.204 |
| mma_f16 | 7.57 | 0.21 | 7.57 | 0.21 | 0.028 (0.028..0.028) | 0.1% / 1.3% | 10.99 M | 390.13 M | 83,216,128 | 83,216,128 | 0.307 |
| mma_bf16 | 7.59 | 0.24 | 7.59 | 0.24 | 0.031 (0.031..0.031) | 0.2% / 0.9% | 10.97 M | 352.41 M | 83,216,128 | 83,216,128 | 0.307 |
| mma_tf32 | 6.40 | 0.23 | 6.40 | 0.23 | 0.036 (0.036..0.036) | 0.1% / 0.9% | 17.34 M | 483.38 M | 110,936,128 | 110,936,128 | 0.197 |
| hfma2_f16 | 6.30 | 6.31 | 6.30 | 6.31 | 1.000 (0.984..1.003) | 1.8% / 0.3% | 318.41 M | 318.20 M | 2,006,470,964 | 2,006,470,964 | 0.395 |
| hfma2_bf16 | 6.66 | 6.66 | 6.66 | 6.66 | 1.000 (1.000..1.001) | 0.1% / 0.1% | 75.34 M | 75.34 M | 501,674,165 | 501,674,165 | 0.399 |
| cvt | 6.37 | 6.36 | 6.37 | 6.36 | 1.001 (0.993..1.003) | 0.8% / 0.7% | 1214.02 M | 1215.14 M | 7,727,550,674 | 7,727,550,674 | 0.000 |
| rcp | 6.70 | 3.08 | 6.70 | 3.08 | 0.459 (0.456..0.463) | 0.3% / 1.4% | 407.78 M | 887.51 M | 2,733,632,171 | 2,733,632,171 | 0.057 |
| rsqrt | 7.13 | 3.36 | 7.13 | 3.36 | 0.471 (0.471..0.472) | 0.2% / 0.1% | 383.34 M | 813.44 M | 2,733,632,171 | 2,733,632,171 | 0.059 |
| sqrt | 7.52 | 3.11 | 7.52 | 3.11 | 0.413 (0.412..0.416) | 0.7% / 0.9% | 363.30 M | 879.65 M | 2,733,632,171 | 2,733,632,171 | 0.060 |
| ex2 | 7.19 | 6.55 | 7.19 | 6.55 | 0.910 (0.907..0.913) | 0.4% / 0.6% | 380.06 M | 417.49 M | 2,733,632,171 | 2,733,632,171 | 0.059 |
| lg2 | 7.83 | 7.24 | 7.83 | 7.24 | 0.925 (0.922..0.927) | 0.3% / 0.4% | 349.15 M | 377.44 M | 2,733,632,171 | 2,733,632,171 | 0.039 |
| sin | 6.66 | 7.06 | 6.66 | 7.06 | 1.059 (1.059..1.061) | 0.4% / 0.3% | 467.45 M | 441.11 M | 3,112,103,660 | 3,112,103,660 | 0.043 |
| cos | 6.64 | 6.65 | 6.64 | 6.65 | 1.000 (0.999..1.002) | 0.2% / 0.2% | 468.41 M | 468.27 M | 3,112,103,660 | 3,112,103,660 | 0.130 |
| tanh | 8.02 | 7.91 | 8.02 | 7.91 | 0.986 (0.985..0.987) | 0.2% / 0.1% | 340.81 M | 345.54 M | 2,733,632,171 | 2,733,632,171 | 0.000 |
| fdiv | 6.41 | 4.50 | 6.41 | 4.50 | 0.703 (0.701..0.706) | 0.7% / 0.2% | 885.01 M | 1259.73 M | 5,671,525,758 | 5,671,525,758 | 0.436 |
| ml_mix | 7.70 | 3.14 | 7.70 | 3.14 | 0.407 (0.407..0.408) | 0.1% / 0.2% | 206.84 M | 507.75 M | 1,592,950,848 | 1,592,950,848 | 0.537 |

Largest |B/A - 1| over the workloads: 97.3%; largest spread (max-min over median CPU time of one side): 1.8%.

#### exact against `VGPU_TC_EXACT=0`, rtx3060 profile (Ampere rule), `--scale 20`

exact vs VGPU_TC_EXACT=0, rtx3060 profile (Ampere rule), scale 20: exact vs tc0, 3 pairs alternating A B A B, pinned to CPU 2, VGPU_THREADS=1, VGPU_GPU=nvidia/rtx3060, size full, scale 20

Machine: Intel(R) Xeon(R) Platinum 8488C, 8 logical CPUs, kernel 7.0.0-1017-aws, load at start 1.00; ISA: avx2 avx512f avx512bw avx512vl avx512_bf16 avx512_vnni avx512_fp16 amx_tile amx_bf16; commit d49348aa; 2026-11-18 19:20Z.
A = `exact` (no switches), B = `tc0` (VGPU_TC_EXACT=0).

| workload | A wall s | B wall s | A CPU s | B CPU s | B/A CPU (median; min..max) | spread A / B | A warp-instr/s | B warp-instr/s | instr A | instr B | worst err/bound B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| wmma_f16 | 9.87 | 3.80 | 9.87 | 3.80 | 0.385 (0.379..0.387) | 0.1% / 1.8% | 85.45 M | 221.97 M | 843,184,576 | 843,184,576 | 0.296 |
| wmma_bf16 | 10.40 | 4.07 | 10.40 | 4.07 | 0.391 (0.390..0.398) | 0.2% / 1.9% | 81.06 M | 207.35 M | 843,184,576 | 843,184,576 | 0.296 |
| wmma_tf32 | 20.06 | 5.60 | 20.05 | 5.59 | 0.279 (0.278..0.280) | 0.7% / 0.4% | 120.06 M | 430.36 M | 2,407,762,464 | 2,407,762,464 | 0.216 |
| mma_f16 | 10.02 | 3.88 | 10.01 | 3.88 | 0.388 (0.382..0.391) | 0.2% / 2.1% | 94.62 M | 244.15 M | 947,574,016 | 947,574,016 | 0.272 |
| mma_bf16 | 10.54 | 4.29 | 10.54 | 4.29 | 0.407 (0.403..0.408) | 0.2% / 1.1% | 89.91 M | 221.01 M | 947,574,016 | 947,574,016 | 0.272 |
| mma_tf32 | 15.13 | 4.03 | 15.13 | 4.03 | 0.266 (0.266..0.270) | 0.6% / 0.9% | 83.49 M | 313.52 M | 1,263,412,960 | 1,263,412,960 | 0.227 |

Largest |B/A - 1| over the workloads: 73.4%; largest spread (max-min over median CPU time of one side): 2.1%.

## Turbo against exact: the integrated branch (2026-11-18, `turbo-cpu-integration`)

Same harness and method as above (`turbo/tools/cpu-bench.sh`, one workload per process, tolerance-checked, one simulator thread, pinned, SMT sibling idle,
5 pairs alternating A B A B, default `nvidia/h100` profile, the layered engine built with `-DVGPU_LTO=OFF`, g++ 13.3, Release). Setting `turbo` =
`VGPU_ENTERPRISE_MODE=turbo VGPU_TC_EXACT=0`, which is what `vgpu-enterprise --mode turbo` sets for the engine. Code: the integration branch (all five
workstreams merged, patch 0006 on the single gate). Machines: server2 (Ryzen 9 9950X, Zen 5, CPU 15, `nice -n 19`, shared with production Postgres, load 2 to 3)
and the AWS rig (c7i.2xlarge, Xeon Platinum 8488C Sapphire Rapids, vCPU 2, nothing else running). Every workload printed PASS (inside its tolerance) in every run.

**Noise (A/A control, exact against exact, 5 pairs):** server2: largest |B/A - 1| over the workloads: 0.7%; largest spread (max-min over median CPU time of one side): 4.5%. Rig: largest |B/A - 1| over the workloads: 0.4%; largest spread (max-min over median CPU time of one side): 1.3%. Both are under the 3% the project set, so every ratio below is outside the noise.


### Exact against turbo (CPU seconds of the process, median of 5 pairs; ratio = turbo / exact)

| workload | server2 exact s | server2 turbo s | server2 speed-up | rig exact s | rig turbo s | rig speed-up | warp instructions exact | turbo |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| wmma_f16 | 4.85 | 0.05 | 90.9x | 7.58 | 0.13 | 58.8x | 60,659,968 | 60,659,968 |
| wmma_bf16 | 4.86 | 0.04 | 125.0x | 7.59 | 0.12 | 62.5x | 60,659,968 | 60,659,968 |
| wmma_tf32 | 5.40 | 0.09 | 58.8x | 8.37 | 0.18 | 47.6x | 120,471,744 | 120,471,744 |
| mma_f16 | 4.88 | 0.06 | 76.9x | 7.58 | 0.14 | 52.6x | 83,216,128 | 83,216,128 |
| mma_bf16 | 4.89 | 0.05 | 111.1x | 7.59 | 0.13 | 58.8x | 83,216,128 | 83,216,128 |
| mma_tf32 | 4.02 | 0.06 | 66.7x | 6.41 | 0.13 | 50.0x | 110,936,128 | 110,936,128 |
| hfma2_f16 | 3.02 | 0.78 | 3.9x | 6.30 | 1.28 | 4.9x | 2,006,470,964 | 2,006,470,964 |
| hfma2_bf16 | 4.22 | 0.54 | 7.8x | 6.68 | 1.08 | 6.2x | 501,674,165 | 501,674,165 |
| cvt | 3.78 | 2.59 | 1.5x | 6.55 | 4.61 | 1.4x | 7,727,550,674 | 7,727,550,674 |
| rcp | 4.23 | 1.84 | 2.3x | 6.72 | 2.96 | 2.3x | 2,733,632,171 | 2,733,632,171 |
| rsqrt | 4.37 | 1.86 | 2.3x | 7.17 | 3.02 | 2.4x | 2,733,632,171 | 2,733,632,171 |
| sqrt | 4.53 | 1.84 | 2.5x | 7.44 | 2.96 | 2.5x | 2,733,632,171 | 2,733,632,171 |
| ex2 | 4.46 | 1.84 | 2.4x | 7.23 | 3.04 | 2.4x | 2,733,632,171 | 2,733,632,171 |
| lg2 | 4.79 | 1.94 | 2.5x | 7.85 | 3.22 | 2.4x | 2,733,632,171 | 2,733,632,171 |
| sin | 4.21 | 1.59 | 2.6x | 6.75 | 2.36 | 2.9x | 3,112,103,660 | 3,112,103,660 |
| cos | 4.23 | 1.61 | 2.6x | 6.73 | 2.37 | 2.8x | 3,112,103,660 | 3,112,103,660 |
| tanh | 5.10 | 2.06 | 2.5x | 8.08 | 3.43 | 2.4x | 2,733,632,171 | 2,733,632,171 |
| fdiv | 3.69 | 1.07 | 3.5x | 6.44 | 1.75 | 3.7x | 5,671,525,758 | 1,910,768,876 |
| ml_mix | 4.65 | 0.57 | 8.1x | 7.79 | 1.08 | 7.2x | 1,592,950,848 | 1,592,950,848 |

The tensor rows are against the exact Hopper rule (26x to 43x slower than the sequential sum); the fair bar is the next table. `fdiv` executes fewer warp
instructions in turbo (known difference i): 5.67 G to 1.91 G. All other instruction counts are identical.

### The tensor bar: `VGPU_TC_EXACT=0` against turbo (what the old turbo did against what it does now)

| workload | server2 `tc0` s | server2 turbo s | server2 speed-up | rig `tc0` s | rig turbo s | rig speed-up |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| wmma_f16 | 0.11 | 0.05 | 2.1x | 0.21 | 0.13 | 1.6x |
| wmma_bf16 | 0.12 | 0.04 | 3.2x | 0.22 | 0.12 | 1.9x |
| wmma_tf32 | 0.18 | 0.09 | 2.0x | 0.33 | 0.17 | 1.9x |
| mma_f16 | 0.12 | 0.06 | 1.9x | 0.22 | 0.14 | 1.5x |
| mma_bf16 | 0.13 | 0.05 | 2.7x | 0.24 | 0.13 | 1.8x |
| mma_tf32 | 0.13 | 0.06 | 2.1x | 0.23 | 0.12 | 1.9x |

Read together: against the old turbo setting (`VGPU_TC_EXACT=0`) the tensor workloads are 1.9x to 3.2x faster on server2 and 1.5x to 1.9x on the rig.
The special functions are 2.3x to 2.9x faster than exact on both machines (the `interim` setting gave 1.0x to 2.4x on the same workloads, see above: ex2, lg2, sin,
cos and tanh were at most 1.16x). Packed f16, packed bf16 and conversions, which had no switch at all, are 3.9x, 7.8x and 1.5x faster on server2, 4.9x, 6.2x and 1.4x on the rig.
The mixed workload (`ml_mix`, one wmma per step plus the epilogue) is 8.1x and 7.2x faster than exact (against 2.8x and 2.5x for `interim`).

Not measured here: whole programs (only the 19 kernels-in-a-loop workloads above, so a real program gains less, in proportion to the share of
its time in these instructions: the plan's measured 2 to 3% for MUFU-only programs still stands as the lower end), and AMX (measured later: "AMX and AVX512-FP16" below). Raw tables and JSON: the harness `--out/--json` files of the runs above.

## Simple against turbo on a CI runner (the `bench-modes` job, 2026-11-19)

Measured by `scripts/bench-modes.sh`, run as a trial through the `turbo` workflow on a scratch branch (run 44433266432, job "simple against turbo, fixed work";
the `bench-modes` workflow file itself cannot be dispatched until it is on `main`). The runner was a shared burst instance: Xeon Platinum 8488C (Sapphire Rapids),
8 logical CPUs, load 2.5 at the start of the control and 5.0 at the start of the timed pass, other jobs running. Not a quiet host. Commit `2565969b` (this
branch's scripts on `turbo-cpu-integration` `c4a1a334`).

This is not the experiment of the tables above: both sides have the JIT switches the product modes set (`VGPU_JIT=1 VGPU_JIT_LINK=1 VGPU_JIT_FUSE=1`),
simple is `VGPU_ENTERPRISE_MODE=simple`, turbo is `VGPU_ENTERPRISE_MODE=turbo VGPU_TC_EXACT=0`, the result cache is off in both. Same 19 programs, same method
(process CPU seconds, one thread, pinned to CPU 7, 5 pairs alternating, median). The control (simple against simple, 3 pairs) moved by up to **6.1%** (`lg2`);
most programs moved under 0.5%, and single runs were disturbed by up to 58% (largest spread of one side). The min..max column shows the disturbed pairs
(`sqrt`, `ex2`, `fdiv`, `ml_mix`): the median is the number to read.

| program | simple s | turbo s | speed-up (min..max over pairs) | control difference | turbo worst error / tolerance |
| --- | ---: | ---: | ---: | ---: | ---: |
| wmma_f16 | 10.25 | 0.15 | 69.57x (68.95..70.15) | 0.1% | 0.31 |
| wmma_bf16 | 9.67 | 0.13 | 74.47x (68.50..79.78) | 0.1% | 0.31 |
| wmma_tf32 | 11.36 | 0.22 | 50.52x (49.43..50.81) | 0.2% | 0.20 |
| mma_f16 | 10.33 | 0.17 | 61.84x (61.48..63.07) | 3.6% | 0.31 |
| mma_bf16 | 10.32 | 0.16 | 64.42x (61.93..70.36) | 0.1% | 0.31 |
| mma_tf32 | 7.47 | 0.14 | 53.52x (52.79..55.55) | 0.0% | 0.20 |
| hfma2_f16 | 5.94 | 1.21 | 4.92x (4.85..4.97) | 0.0% | 0.39 |
| hfma2_bf16 | 6.27 | 1.01 | 6.17x (6.12..6.23) | 0.4% | 0.40 |
| cvt | 6.19 | 4.39 | 1.41x (1.38..1.43) | 0.4% | 0.00 |
| rcp | 6.33 | 2.86 | 2.21x (1.64..2.23) | 3.5% | 0.06 |
| rsqrt | 6.76 | 2.89 | 2.34x (1.96..3.19) | 1.2% | 0.07 |
| sqrt | 7.04 | 2.82 | 2.50x (2.08..4.02) | 0.2% | 0.06 |
| ex2 | 6.80 | 2.87 | 2.38x (2.36..4.06) | 0.1% | 0.06 |
| lg2 | 7.39 | 3.02 | 2.45x (2.44..2.46) | 6.1% | 0.04 |
| sin | 6.41 | 2.25 | 2.83x (2.69..2.93) | 0.1% | 0.04 |
| cos | 6.35 | 2.28 | 2.80x (2.69..2.81) | 1.7% | 0.13 |
| tanh | 10.62 | 3.93 | 2.71x (1.99..3.00) | 0.3% | 0.00 |
| fdiv | 7.01 | 1.80 | 3.70x (3.10..5.23) | 0.5% | 0.44 |
| ml_mix | 8.53 | 1.05 | 7.69x (5.37..9.70) | 0.1% | 0.54 |

Every program passed its tolerance in both modes. The speed-ups are close to the quiet-rig column above (same CPU model): packed f16 4.9x, packed bf16 6.2x,
conversions 1.4x, MUFU 2.2x to 2.8x, `fdiv` 3.7x, `ml_mix` 7.7x against 7.2x. The tensor rows are higher here (50x to 74x against 48x to 63x) because simple
took longer (about 10 s against 7.6 s); whether that is the load or the JIT switches is not known. One run on one machine: it shows the job works and gives
the size of the effect, not a second decimal.

## Whole programs: simple against turbo (2026-11-19)

Everything above times one instruction family in a loop. This section times whole programs: they allocate, copy, load, store, branch,
run their kernels and check the result on the host. Measured by the `programs` set of `scripts/bench-modes.sh` (`bench-modes` workflow,
`set: programs`). The numbers are process CPU seconds of the **whole program**, host part included.

**For a buyer.** Measured on 15 programs, CPU turbo, no card. A program whose time is in tensor-core matrix products gets about **13x**
(two programs: a half-precision matrix multiply and an attention head; the same instruction alone in a loop gets 49x to 66x, the rest of
the program does not shrink). Programs heavy in float division, square roots, `tanhf` or packed half arithmetic get **1.4x to 2.2x**
(four programs). Two programs whose index arithmetic divides integers or takes remainders (a sort and a stencil) get **1.3x**: the likely
reason is that a card divides integers through its float reciprocal unit. The other seven get **nothing, 0.99x to 1.02x**: stencils that only add and multiply, double precision, hashing and
ciphers, and code whose `sin`, `cos` or `exp` is the library's own polynomial. No program was slower in turbo outside the noise (0.8%), and
every program passed its own result check in turbo. Two conditions: the binary must be built for the simulated card's architecture
(the same 12 programs built for another one ran from PTX and got 1.00x, see below), and these are 15 programs on one machine, not a promise for a 16th.

### The table (run 44525158186)

Runner `burst-i-0xxxxxxxxxxxxxxxx-1`, a shared burst instance: Xeon Platinum 8488C (Sapphire Rapids), 8 logical CPUs, pinned to CPU 7, other jobs
running. Load 2.20 at the start of the control, 2.28 at the start of the timed pass, 2.34 at the end. Both modes with the JIT switches the product
sets, result cache off, one simulator thread, profile `nvidia/h100`, 5 pairs alternating, median; control (simple against simple) 3 pairs.
**Noise of this run: the control moved by at most 0.8%** (`conv_f16`). Every program ran on the SASS executor (`running SASS: an sm_90 cubin`
in its log; the table of the run has the column). "Check" is the program's own verdict in turbo.

| program | what it is | simple s | turbo s | speed-up (min..max over pairs) | control difference | check in turbo | warp instructions, simple / turbo |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| gemm_f16 | ML: half-precision matrix multiply on tensor cores, 1024 x 1024 | 7.08 | 0.55 | 12.76x (12.48..12.84) | 0.2% | PASS (error 0.00 of its bound) | 8,560,640 / 8,560,640 |
| attention_f16 | ML: one attention head, 2048 tokens x 256, half operands on tensor cores, float softmax | 13.05 | 1.02 | 12.87x (12.40..12.91) | 0.4% | PASS (0.02) | 26,943,744 / 21,176,576 |
| conv_f16 | ML: 3x3 convolution, 48 channels, 256 x 256, packed half arithmetic | 6.48 | 4.65 | 1.40x (1.39..1.40) | 0.8% | PASS (0.16) | 116,146,176 / 116,146,176 |
| attention | ML: attention of one query over 262144 keys, float | 4.77 | 4.64 | 1.02x (1.02..1.04) | 0.2% | PASS | 71,271,776 / 69,862,752 |
| gelu | ML: bias + GELU on half data (`tanhf` in float) | 4.38 | 2.55 | 1.72x (1.72..1.72) | 0.1% | PASS | 96,665,600 / 96,665,600 |
| heat2d | HPC: 2D heat equation, 5-point float stencil | 10.38 | 8.41 | 1.29x (1.23..1.30) | 0.6% | PASS | 389,939,200 / 389,939,200 |
| laplace3d | HPC: 3D Laplace, 6-point float stencil | 7.86 | 7.98 | 1.00x (0.98..1.01) | 0.1% | PASS | 336,035,080 / 336,035,080 |
| iso2dfd | HPC: 2D wave propagation, 16th-order float stencil | 7.31 | 7.38 | 0.99x (0.93..1.01) | 0.2% | PASS | 229,376,000 / 229,376,000 |
| kalman | Linear algebra: batched Kalman filter in double | 4.14 | 4.20 | 0.99x (0.97..1.01) | 0.1% | PASS | 125,168,960 / 125,168,960 |
| lombscargle | Special functions: periodogram, 100 million `sincosf` | 3.53 | 3.54 | 1.00x (1.00..1.03) | 0.3% | PASS | 158,213,300 / 157,675,819 |
| matern | Special functions: Matern kernel sums (`sqrtf`, `expf`, division) | 12.62 | 5.94 | 2.21x (2.10..2.24) | 0.5% | PASS | 394,320,192 / 205,051,392 |
| haccmk | Special functions: HACC force kernel (`sqrtf`, reciprocal) | 13.71 | 7.98 | 1.76x (1.60..1.79) | 0.7% | PASS | 360,030,620 / 360,030,620 |
| chacha20 | Integer: ChaCha20 cipher | 6.39 | 6.51 | 1.01x (0.98..1.05) | 0.7% | PASS | 464,680,000 / 464,680,000 |
| jenkins-hash | Integer: Jenkins hash of 4 million strings | 6.96 | 7.10 | 1.01x (0.92..1.09) | 0.4% | PASS | 210,292,836 / 210,292,836 |
| bitonic-sort | Integer and memory: bitonic sort of 2^20 integers | 13.58 | 10.07 | 1.35x (1.31..1.37) | 0.1% | PASS | 436,306,090 / 436,306,090 |

`kalman` and `iso2dfd` read 0.99x, and the median turbo time of `chacha20`, `jenkins-hash` and `laplace3d` is 1% to 2% above the median simple
time although their median pair ratio is 1.00x to 1.01x. All of that is inside the spread of their own pairs (0.92 to 1.09) though at the edge
of the control's 0.8%; one run cannot say whether turbo costs these programs 1%. It is reported, not explained.

### The programs, and why each gets what it gets

Sources and licences. `gemm_f16`, `attention_f16`, `conv_f16`: original programs of this repository (`scripts/bench-programs/*.cu`), built with
`nvcc -arch=sm_90`. The other twelve: HeCBench (github.com/zjin-lcf/HeCBench, BSD-3-Clause; `gelu` and `lombscargle` carry NVIDIA's Apache-2.0 header,
`iso2dfd` and `bitonic-sort` Intel's MIT header, `chacha20` is public domain), fetched in CI at the commit the public engine pins (`7d2d3c5`,
`engine/ci/external/suites.sh fetch`) and built there with `nvcc -arch=sm_90`. Nothing of HeCBench is in this repository. Arguments are in
`scripts/bench-programs/programs.txt`; they are sized for seconds of simulator time, not HeCBench's defaults. Not used: PolyBench/GPU (its repository
states no licence) and Rodinia (its check is a byte comparison with a card's output, which turbo may miss by the last bits). Every program checks
itself against a host reference and prints PASS or FAIL; the three original ones also print their worst error over a stated bound.

What is measured about "why": the class of every thread instruction executed in simple mode (`VGPU_COUNTERS`, exact), and how many instructions of
the families turbo has a kernel for are in each binary (`cuobjdump -sass`, a static count, not how often they run). There is no per-program time
profile from this job; the profile of the three original programs is in the next section ("Where the tensor path spends time now").

| program | speed-up | thread instructions by class, simple mode | in the binary: tensor / packed half / MUFU / FCHK / float conversions | reading |
| --- | ---: | --- | --- | --- |
| gemm_f16 | 12.8x | int 54%, mem 25%, tensor 18%; 524,288 tensor issues | 10 / 0 / 0 / 0 / 0 | In simple mode the 524,288 tensor sums are nearly all of the 7 s. Turbo removes that; the 0.55 s left is loading operands and moving fragments (profile: tensor kernel 7.5% of turbo time, `load_batch` 19.4%, `exec_mma` 16.4%). |
| attention_f16 | 12.9x | int 50%, mem 19%, fp32 13%, tensor 8%; 1,048,576 tensor issues | 20 / 1 / 12 / 5 / 5 | The same: two matrix products dominate simple mode. The softmax division also takes the short path (instructions 26.9 M to 21.2 M). |
| conv_f16 | 1.40x | mem 43%, cvt 18%, fp16 18%, int 18% | 0 / 9 / 0 / 0 / 0 | Packed half multiply-adds are 18% of the instructions; the loads around them are 43% and do not change. The same instruction alone in a loop gets 5.0x. |
| attention | 1.02x | mem 48%, fp32 25%, int 23% | 0 / 6 / 15 / 3 / 0 | Dot products: loads, float multiplies and adds. One `__expf` and one division per 256 multiply-adds. |
| gelu | 1.72x | fp32 57%, int 17%, mem 10%, fp16 7% | 0 / 7 / 6 / 0 / 2 | `tanhf` per element plus packed half adds and conversions: three families turbo has kernels for. |
| heat2d | 1.29x | int 66%, mem 12%, fp32 7%, cvt 4% | 0 / 1 / 2 / 0 / 0 | The stencil itself gains nothing. The index arithmetic takes remainders (`%`), which a card computes through its float reciprocal (the 2 `MUFU`): that is the likely source, read from the binary, not profiled. |
| laplace3d | 1.00x | mem 33%, ctrl 28%, int 22%, fp32 13% | 0 / 0 / 0 / 0 / 0 | Loads, branches, float adds and multiplies. Nothing turbo replaces. |
| iso2dfd | 0.99x | int 50%, mem 18%, fp32 15% | 0 / 0 / 0 / 0 / 0 | The same. |
| kalman | 0.99x | fp64 61%, mem 24%, int 11% | 0 / 1 / 4 / 0 / 0 | Double precision. Turbo has no double kernels. |
| lombscargle | 1.00x | fp32 48%, int 27%, ctrl 9% | 0 / 0 / 6 / 4 / 2 | `sincosf` is the library's polynomial with argument reduction: float multiply-adds and integer steps, no `MUFU.SIN`. The `sin`/`cos` kernel speed-up (2.9x) is for the approximate unit, which this program never calls in its loop. |
| matern | 2.21x | int 34%, fp32 31%, ctrl 16% | 0 / 3 / 8 / 3 / 0 | A division per pair: turbo skips the division's slow path, and the executed instructions halve (394 M to 205 M). |
| haccmk | 1.76x | fp32 60%, int 14%, ctrl 13% | 0 / 9 / 15 / 0 / 0 | `1 / (f * sqrtf(f))` per pair: reciprocal and square-root unit in the inner loop. |
| chacha20 | 1.01x | int 61%, mem 13%, ctrl 10% | 0 / 0 / 0 / 0 / 0 | Integer adds, xors, rotates. |
| jenkins-hash | 1.01x | int 73%, ctrl 12%, mem 12% | 0 / 0 / 0 / 0 / 0 | The same. |
| bitonic-sort | 1.35x | int 69%, mem 12%, cvt 6% | 0 / 0 / 2 / 0 / 0 | Integer compare and swap, but every thread divides by a variable twice (`i / seq_len`, `seq_num / two_power`), which a card does through the float reciprocal (the 2 `MUFU`, the conversions). Likely source, as for `heat2d`; not profiled. |

The "reading" column is inference from the two measured columns and the source, except where it cites the profile or the instruction counts.

### Finding: a binary built for another architecture gets nothing (run 44514197682)

The first measured run built the twelve HeCBench programs as the public engine's suite script does, with `nvcc -arch=sm_86`, and ran them on the same
`nvidia/h100` profile. Same runner model, same method, control noise 2.8%. All twelve came out at **0.99x to 1.00x** (`gelu` 0.99x, `matern` 1.00x,
`haccmk` 1.00x, `heat2d` 1.00x, `bitonic-sort` 1.00x), with identical instruction counts in both modes, while the three sm_90 programs of this repository
got 12.8x, 13.0x and 1.40x in the same run. A second, short run of four of them built for sm_86
(run 44533141252, one pair, no control, a busier runner with load 3.6 to 5.3) logged no "running SASS" line for any: the engine's fatbin loader
(`engine/nvidia/src/fatbin_sass.cpp`) finds no machine code for the card in such a binary and runs its PTX. In that run `gelu`, `heat2d` and
`bitonic-sort` were again 1.00x to 1.01x; `matern` read 1.51x on its single pair (18.4 s against 12.2 s) where the five-pair run had 1.00x
(11.6 s both): an unexplained outlier of an uncontrolled single pair, not used.
The turbo kernels are in the SASS executor, so a program gets them only when its binary holds machine code for the simulated card.
Simple mode is also different on the two paths: `gelu` took 9.17 s from PTX and 4.38 s from SASS, `heat2d` 6.71 s and 10.38 s. So a 1.00x from turbo
on a real program should first be checked against `VGPU_SASS_LOG=1`: "running PTX instead of SASS" means the build, not the program, is the reason.

### What this does not show

* One run per table on a shared runner. The control says how much this run moved (0.8%); it does not say what another machine gives. The quiet-host
  kernel numbers above differ between Zen 5 and Sapphire Rapids by up to 2x on the tensor rows.
* No host-GPU offload: there was no card. No frameworks (PyTorch and the like), no multi-GPU program, no program over 14 s.
* The three ML programs with tensor cores are this repository's own. HeCBench has none that uses tensor cores; a framework's matrix multiply goes
  through cuBLAS, which is a different code path here and is not in this table.
* The speed-up is against simple mode on the H100 profile, whose exact tensor sum is the slow part (see "The Hopper rule is expensive"). On a profile
  with the Ampere rule the tensor programs would gain less; that was not run for whole programs.
* Also seen while sizing the set (run 44478916551, one pair, server2, no control, HeCBench built for sm_86): `md5hash` (95% integer) took 299 s and 284 s,
  `f16max` 71 s and 77 s; both were left out for their length, not their result.

### A correction to older tables

`turbo/tools/cpu-bench.py` summed `inst_executed` and `thread_inst_executed` under "warp instructions" until this change (one pattern matched both).
The "instr A / instr B" and "warp-instr/s" columns of the tables above this section are therefore warp plus thread instructions (about 33 times the
warp count where every lane is active). Ratios between the two sides are unaffected. The tables of this section use the corrected count.

### After round 6 (2026-11-23): the two tensor programs, patch 0017

Patch 0017 (`docs/performance.md`, "The tensor-core path") moves `MOVM.16.MT88` into the tier and reads a fragment tile's loads in one pass. It does not change a turbo
kernel, so there is no new row in "Error bounds", and it is on in both modes. Rig: the round 6 c7i.4xlarge (`i-0xxxxxxxxxxxxxxxx`, Xeon Platinum 8488C, Sapphire Rapids),
pinned to CPU 1 with its sibling idle, other agents' jobs on other cores. Run ids are those of the rig runs, which have no GitHub run number: `bench-modes.sh`
on the engine built from `0ebb449d` (before) and on the same plus 0017 (after), SET=programs, 5 pairs, control of 3 pairs; and the alternating before/after run `abprog.sh`
(raw: `docs/data/r6-tensor-path/`).

| program | simple s, before | turbo s, before | speed-up before | simple s, after | turbo s, after | speed-up after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| gemm_f16 | 6.77 | 0.52 | 13.0x | 6.84 | 0.36 | 19.0x |
| attention_f16 | 12.51 | 0.95 | 13.2x | 12.36 | 0.71 | 17.4x |

Noise: the controls of the two `bench-modes` runs moved by at most 1.2% (before, load 1.8 to 2.8) and 1.6% (after, load 3.1). The simple and turbo columns come from separate runs
of the same machine; the alternating run is the better comparison of one build with the other: gemm_f16 turbo 0.525 to 0.337 s (-35.8%), attention_f16 turbo 0.968 to 0.706 s
(-27.1%), simple -3.3% and -2.1%. The other 13 programs changed by -1.9% to +1.3% in that run (noise); the full table is in `docs/data/r6-tensor-path/ab-before-after.md`.
The "13x" of the whole-program table above is now about 17x to 19x for these two. Not measured: other CPUs (this is Sapphire Rapids only), other profiles than `nvidia/h100`.

## On the pulled engine, 2026-12-03 (round 8)

`origin/main` `7d669761`: the engine is the public PantheonSim at `e7eccf1a` (about 110 public pull requests of simple-mode work) with the turbo layer refreshed on it
(patches 0001 to 0008, 0010, 0014 to 0017). Patch 0018 is not in this tree. Measured on the round 8 rig (`i-0xxxxxxxxxxxxxxxx`, c7i.4xlarge, Xeon Platinum 8488C,
Sapphire Rapids, kernel 7.0.0-1018-aws), `scripts/bench-modes.sh` with `SET=all` (kernels, programs, hip), one vCPU (7, its sibling 15 idle), 5 pairs alternating, median,
a control of 3 pairs, the engine built in the CI toolchain image (`scripts/ci-build-engine.sh`, `-DVGPU_LTO=OFF`, CUDA 13.0), HeCBench at the pinned commit, `-arch=sm_90`.
Other jobs: none on the rig; load at the start of the timed passes 1.3 (kernels), 1.0 to 1.3 (programs, hip; the load is the harness's own container).
No GitHub run number (rig run, one container at a time). Raw: `docs/data/r8/new/` (`bench-modes.md`, and `kernels|programs|hip/{control,modes}.{json,md}`).

**Noise of these runs** (control, simple against simple): at most 0.3% (kernels), 0.4% (programs), 1.0% (hip). Every program passed its own check in both modes; no
program was slower in turbo outside the noise.

**The "2026-11-19" columns are another machine** (a shared CI burst runner under load, run 44433266432 for the kernels, 44525158186 for the programs; for `gemm_f16` and
`attention_f16` the round 6 rig run after patch 0017 is 6.84 s / 0.36 s and 12.36 s / 0.71 s). Read the two ratios side by side, the seconds only loosely.
A same-machine comparison of the engine before and after the pull is in the next subsection.

### Whole programs (15)

| program | simple s now / 2026-11-19 | turbo s now / 2026-11-19 | speed-up now (min..max) | speed-up 2026-11-19 | control difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| gemm_f16 | 6.86 / 7.08 | 0.35 / 0.55 | 19.78x (19.31..19.80) | 12.76x | 0.1% |
| attention_f16 | 12.77 / 13.05 | 0.73 / 1.02 | 17.53x (17.47..17.56) | 12.87x | 0.1% |
| conv_f16 | 5.09 / 6.48 | 3.33 / 4.65 | 1.52x (1.52..1.53) | 1.40x | 0.1% |
| attention | 4.17 / 4.77 | 4.05 / 4.64 | 1.03x (1.02..1.04) | 1.02x | 0.4% |
| gelu | 4.44 / 4.38 | 2.55 / 2.55 | 1.74x (1.74..1.76) | 1.72x | 0.0% |
| heat2d | 10.56 / 10.38 | 8.22 / 8.41 | 1.29x (1.28..1.29) | 1.29x | 0.3% |
| laplace3d | 7.92 / 7.86 | 7.92 / 7.98 | 1.00x (1.00..1.00) | 1.00x | 0.4% |
| iso2dfd | 7.02 / 7.31 | 7.03 / 7.38 | 1.00x (1.00..1.00) | 0.99x | 0.3% |
| kalman | 3.48 / 4.14 | 3.49 / 4.20 | 1.00x (0.99..1.00) | 0.99x | 0.3% |
| lombscargle | 3.42 / 3.53 | 3.40 / 3.54 | 1.01x (1.00..1.01) | 1.00x | 0.1% |
| matern | 12.19 / 12.62 | 5.61 / 5.94 | 2.18x (2.17..2.18) | 2.21x | 0.1% |
| haccmk | 13.45 / 13.71 | 7.86 / 7.98 | 1.71x (1.71..1.72) | 1.76x | 0.2% |
| chacha20 | 6.40 / 6.39 | 6.40 / 6.51 | 1.00x (1.00..1.00) | 1.01x | 0.1% |
| jenkins-hash | 6.60 / 6.96 | 6.61 / 7.10 | 1.00x (1.00..1.00) | 1.01x | 0.2% |
| bitonic-sort | 13.38 / 13.58 | 9.59 / 10.07 | 1.40x (1.39..1.40) | 1.35x | 0.1% |

### The 19 kernel loops

| program | simple s | turbo s | speed-up now (min..max) | speed-up 2026-11-19 | control difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| wmma_f16 | 6.84 | 0.11 | 62.10x (61.36..62.28) | 69.57x | 0.0% |
| wmma_bf16 | 6.85 | 0.10 | 66.23x (66.19..66.46) | 74.47x | 0.0% |
| wmma_tf32 | 7.55 | 0.16 | 48.38x (48.15..48.79) | 50.52x | 0.0% |
| mma_f16 | 6.84 | 0.12 | 55.34x (53.87..55.97) | 61.84x | 0.0% |
| mma_bf16 | 6.85 | 0.12 | 59.58x (58.61..59.73) | 64.42x | 0.0% |
| mma_tf32 | 5.78 | 0.11 | 52.66x (52.32..52.93) | 53.52x | 0.0% |
| hfma2_f16 | 5.68 | 1.14 | 5.01x (4.97..5.02) | 4.92x | 0.0% |
| hfma2_bf16 | 6.02 | 0.97 | 6.21x (6.14..6.23) | 6.17x | 0.0% |
| cvt | 5.39 | 3.81 | 1.42x (1.38..1.42) | 1.41x | 0.3% |
| rcp | 6.08 | 2.63 | 2.32x (2.29..2.32) | 2.21x | 0.0% |
| rsqrt | 6.59 | 2.67 | 2.47x (2.45..2.49) | 2.34x | 0.1% |
| sqrt | 6.71 | 2.65 | 2.53x (2.49..2.56) | 2.50x | 0.1% |
| ex2 | 6.87 | 2.66 | 2.59x (2.54..2.59) | 2.38x | 0.0% |
| lg2 | 7.24 | 2.89 | 2.50x (2.49..2.51) | 2.45x | 0.0% |
| sin | 6.11 | 2.13 | 2.86x (2.86..2.91) | 2.83x | 0.1% |
| cos | 6.01 | 2.11 | 2.85x (2.82..2.85) | 2.80x | 0.0% |
| tanh | 7.30 | 3.10 | 2.36x (2.36..2.36) | 2.71x | 0.1% |
| fdiv | 5.84 | 1.59 | 3.67x (3.54..3.69) | 3.70x | 0.1% |
| ml_mix | 6.93 | 0.92 | 7.54x (7.38..7.69) | 7.69x | 0.0% |

Reading: the ratios of the 19 kernel loops are those of 2026-11-19 within the noise of the two machines (tensor 48x to 66x, packed half 5x to 6x, conversions 1.4x,
MUFU 2.3x to 2.9x, `fdiv` 3.7x). The whole-program ratios did not fall for any program; the two tensor programs are higher because of patch 0017 (round 6), not because
of the pull. The ROCm programs (SET=hip) read higher than in round 6 (see the next subsection for why: simple mode got slower, turbo did not).

### What the public simple-mode work changed (same rig, before and after the pull)

Both builds on the same rig, same scripts: `4be49586` (the last `main` before the pull; engine `14b9570a`) and `7d669761` (engine `e7eccf1a`). `bench-modes.sh`, 5 pairs, control of 3
pairs, one vCPU. Control noise: 0.2% (programs), 0.5% (hip), 0.2% (kernels). The old and new runs are minutes to an hour apart, not interleaved, except the second table,
which alternates new, old, new, old. Raw: `docs/data/r8/old/`, `docs/data/r8/ab/`. Change in seconds, new against old (positive = slower now):

| program | simple s old / new | change | turbo s old / new | change | speed-up old / new |
| --- | ---: | ---: | ---: | ---: | ---: |
| gemm_f16 | 6.81 / 6.86 | +0.7% | 0.35 / 0.35 | +0.0% | 19.51x / 19.78x |
| attention_f16 | 12.70 / 12.77 | +0.6% | 0.72 / 0.73 | +1.4% | 17.64x / 17.53x |
| conv_f16 | 5.14 / 5.09 | -1.0% | 3.39 / 3.33 | -1.8% | 1.52x / 1.52x |
| attention | 4.17 / 4.17 | +0.0% | 4.07 / 4.05 | -0.5% | 1.02x / 1.03x |
| gelu | 4.39 / 4.44 | +1.1% | 2.54 / 2.55 | +0.4% | 1.73x / 1.74x |
| heat2d | 10.58 / 10.56 | -0.2% | 8.09 / 8.22 | +1.6% | 1.31x / 1.29x |
| laplace3d | 7.57 / 7.92 | +4.6% | 7.56 / 7.92 | +4.8% | 1.00x / 1.00x |
| iso2dfd | 7.08 / 7.02 | -0.8% | 7.08 / 7.03 | -0.7% | 1.00x / 1.00x |
| kalman | 3.44 / 3.48 | +1.2% | 3.44 / 3.49 | +1.5% | 1.00x / 1.00x |
| lombscargle | 3.40 / 3.42 | +0.6% | 3.39 / 3.40 | +0.3% | 1.00x / 1.01x |
| matern | 12.11 / 12.19 | +0.7% | 5.44 / 5.61 | +3.1% | 2.23x / 2.18x |
| haccmk | 13.39 / 13.45 | +0.4% | 7.97 / 7.86 | -1.4% | 1.68x / 1.71x |
| chacha20 | 6.19 / 6.40 | +3.4% | 6.19 / 6.40 | +3.4% | 1.00x / 1.00x |
| jenkins-hash | 6.58 / 6.60 | +0.3% | 6.59 / 6.61 | +0.3% | 1.00x / 1.00x |
| bitonic-sort | 13.36 / 13.38 | +0.1% | 9.68 / 9.59 | -0.9% | 1.38x / 1.40x |

The 19 kernel loops: simple and turbo seconds within +-0.9% of the old build on 17 of 19 (`ex2` simple +5.9%, `sqrt` turbo +3.1%, `cvt` -2.4%); the ratios agree to 2% (`wmma_tf32` 47.9x to 48.4x, `mma_f16` 56.3x to 55.3x).

Alternating runs of the three programs that moved most (5 pairs each, two rounds, `docs/data/r8/ab/`; no control pass):

| program | simple s old / new | turbo s old / new |
| --- | ---: | ---: |
| laplace3d | 7.57, 7.56 / 7.90, 7.90 (+4.5%) | 7.56, 7.57 / 7.93, 7.93 (+4.8%) |
| chacha20 | 6.22, 6.22 / 6.43, 6.43 (+3.4%) | 6.22, 6.22 / 6.43, 6.43 (+3.4%) |
| matern | 12.12, 12.12 / 12.19, 12.20 (+0.6%) | 5.44, 5.44 / 5.63, 5.63 (+3.5%) |

**Findings.**

1. **No turbo ratio fell on the NVIDIA programs by more than 2.5%, and none by more than the 1% control noise for a reason in the turbo layer.** The two tensor programs keep 17x to 20x, so
   patches 0004 to 0007 and 0017 still take effect on the pulled engine. Warp-instruction counts are identical to the old table for every program.
2. **Simple mode got 3% to 5% slower on three NVIDIA programs, in both modes alike** (`laplace3d` +4.5%, `chacha20` +3.4%, `matern` simple +0.6%, turbo +3.5%). Reading it:
   `chacha20` under `perf stat`, simple mode, pinned: instructions 99.42e9 against 99.05e9 (+0.4%), cycles 22.98e9 against 22.25e9 (+3.3%), `L1-icache-load-misses` 355e6 against 166e6 (2.1x).
   The profile is the same functions in the same order (`blend_m_k`, `step_warp`, `h_imad32`, `shf_k`), no function gained more than 1 point. So the cost is code placement in the
   `libcudart` image (instruction-cache misses), not more work. `matern` turbo: instructions +0.9%, cycles +3.1%, icache misses +2%. **This is the engine's own build, not a turbo patch**: it is
   the same in simple mode and no turbo hook is on the path. Not fixable in `turbo/`; it is a layout effect of the public change set. Not reported as a public issue because it is
   a few percent and no single change was identified.
3. **The ROCm programs got slower in simple mode, by up to 20%, and turbo did not.** Same rig, `bench-modes.sh SET=hip`, simulated MI300X (control 0.5%):

| program | simple s old / new | change | turbo s old / new | change | speed-up old / new |
| --- | ---: | ---: | ---: | ---: | ---: |
| rope_precise | 5.60 / 5.63 | +0.5% | 5.58 / 5.63 | +0.9% | 1.00x / 1.00x |
| rope_fast | 6.07 / 6.38 | +5.1% | 4.12 / 4.13 | +0.2% | 1.47x / 1.54x |
| softmax | 4.89 / 5.39 | +10.2% | 5.02 / 5.17 | +3.0% | 0.98x / 1.04x |
| kernel_sums | 2.32 / 2.66 | +14.7% | 2.22 / 2.22 | +0.0% | 1.05x / 1.20x |
| gelu_tanh | 6.57 / 7.89 | +20.1% | 6.52 / 7.25 | +11.2% | 1.01x / 1.09x |
| stencil | 6.39 / 6.50 | +1.7% | 6.39 / 6.52 | +2.0% | 1.00x / 1.00x |

   Cause (read from the diff of `engine/amd/` between the two pins and `perf record`): the public change that gives the AMD single-precision transcendentals the card's rules
   (`engine/amd/src/transcendental.hpp`: a denormal operand or result is a zero, `v_sin_f32` and `v_cos_f32` keep the fraction of a turn and return the card's exact zeros)
   put a `flush()` (two `fpclassify` calls) around every lane of `v_exp_f32`, `v_log_f32`, `v_rcp_f32`, `v_rsq_f32`, `v_sqrt_f32`, and turns every `v_sin/cos` on every target through
   `turns_trig` (a `trunc`, an `fmod`). In the profile of `kernel_sums` (simple, MI300X) `k_fexp` and `k_flog` are now separate functions at 9.7% and 7.7% of the time where they were
   inlined into the dispatcher before, and `log2f@plt` 2.1%. The speed-ups of `kernel_sums` (1.05x to 1.20x) and `gelu_tanh` (1.01x to 1.09x) therefore rose because **simple mode got slower**, not because turbo got
   faster: turbo seconds are unchanged for `rope_fast` and `kernel_sums`. **The turbo layer is intact**: patch 0010 applies, its kernels are engaged (`rope_fast` 1.54x, `kernel_sums` 1.20x),
   and its adapter hands zero, infinity and NaN lanes back to the engine's kernel, which now flushes, as `turbo/files/tools/turbo-error/cases_amd.cpp` already expects. `gelu_tanh` and `softmax`
   turbo are slower by 11% and 3% because `v_rcp_f32` (not a turbo kernel) is slower in both modes. This is the engine's own code: a public-repo issue ("the AMD transcendental wrappers cost 5% to 20% of
   simple-mode time on programs that use them: `flush()` around every lane keeps `k_fexp`, `k_flog` from vectorizing; a branch-free flush on the whole vector would restore it"), not filed from here.
   What was not checked: that the hand-back lanes of the turbo adapter match the new exact zeros of `v_cos_f32` at odd quarter turns on targets other than gfx1030 (the unit test is `test_turbo_amd`;
   run it with the `turbo` workflow).

### Other NVIDIA profiles with tensor cores (round 8, step 4)

`scripts/bench-modes.sh` with `GPU` and `ARCH` (the variables of `r7-profiles`, commit `64d5a835`, cherry-picked here: a shared-file change, 10 lines of `scripts/bench-modes.sh`),
same rig and method as above (5 pairs, control of 1 pair, pinned vCPU 7), engine `7d669761`. `nvidia/a100` with binaries built `-arch=sm_80`, `nvidia/rtx4090` with `-arch=sm_89`. 19 kernel
loops (all) and 7 whole programs. Controls: kernels 5.4% (A100; `wmma_f16`, a one-pair control, most others 0.1%) and 2.5% (4090); programs 9.6% (`bitonic-sort`, A100) and 9.5% (4090, same program),
so `bitonic-sort` is not readable to better than 10% here; every other program's control was under 1.5%. Every row passed its own check in both modes. Raw: `docs/data/r8/profiles/`.

The H100 column is the table above, for comparison. Ampere and Ada profiles use a different, cheaper tensor-sum rule in simple mode (simple `wmma_f16` 0.44 s, against 6.84 s for Hopper's), so the
tensor speed-up is a smaller number there: **4.2x to 7.5x for the six tensor loops and 1.5x to 1.7x for `gemm_f16` and `attention_f16`, against 48x to 66x and 17x to 20x on H100**. The turbo time of the
tensor programs is the same on all three profiles (`gemm_f16` 0.34 s to 0.35 s, `attention_f16` 0.69 s to 0.73 s). The kernel loops:

| program | H100 simple / turbo s, speed-up | A100 (sm_80) simple / turbo s, speed-up | RTX 4090 (sm_89) simple / turbo s, speed-up |
| --- | --- | --- | --- |
| wmma_f16 | 6.84 / 0.11, 62.10x (61.36..62.28) | 0.44 / 0.10, 4.34x (4.34..4.35) | 0.44 / 0.10, 4.31x (4.29..4.35) |
| wmma_bf16 | 6.85 / 0.10, 66.23x (66.19..66.46) | 0.46 / 0.09, 4.90x (4.88..4.91) | 0.46 / 0.09, 4.88x (4.86..4.90) |
| wmma_tf32 | 7.55 / 0.16, 48.38x (48.15..48.79) | 0.92 / 0.13, 6.96x (6.91..7.32) | 0.92 / 0.13, 6.97x (6.94..7.27) |
| mma_f16 | 6.84 / 0.12, 55.34x (53.87..55.97) | 0.44 / 0.11, 4.16x (4.14..4.17) | 0.44 / 0.11, 4.16x (4.16..4.20) |
| mma_bf16 | 6.85 / 0.12, 59.58x (58.61..59.73) | 0.47 / 0.10, 4.70x (4.66..4.71) | 0.47 / 0.10, 4.68x (4.67..4.69) |
| mma_tf32 | 5.78 / 0.11, 52.66x (52.32..52.93) | 0.67 / 0.09, 7.51x (7.46..7.58) | 0.66 / 0.09, 7.46x (7.44..7.48) |
| hfma2_f16 | 5.68 / 1.14, 5.01x (4.97..5.02) | 5.16 / 0.61, 8.44x (8.43..8.47) | 5.16 / 0.61, 8.43x (8.36..8.47) |
| hfma2_bf16 | 6.02 / 0.97, 6.21x (6.14..6.23) | 5.90 / 0.84, 7.01x (6.78..7.01) | 5.90 / 0.84, 7.01x (6.99..7.02) |
| cvt | 5.39 / 3.81, 1.42x (1.38..1.42) | 4.35 / 3.91, 1.11x (1.11..1.12) | 4.32 / 3.91, 1.10x (1.08..1.13) |
| rcp | 6.08 / 2.63, 2.32x (2.29..2.32) | 4.02 / 0.69, 5.83x (5.71..5.95) | 3.92 / 0.66, 5.97x (5.92..6.10) |
| rsqrt | 6.59 / 2.67, 2.47x (2.45..2.49) | 4.50 / 0.72, 6.26x (6.19..6.27) | 4.43 / 0.68, 6.47x (6.33..6.48) |
| sqrt | 6.71 / 2.65, 2.53x (2.49..2.56) | 4.70 / 0.68, 6.87x (6.39..6.94) | 4.58 / 0.65, 7.10x (6.84..7.19) |
| ex2 | 6.87 / 2.66, 2.59x (2.54..2.59) | 4.79 / 0.72, 6.65x (6.59..6.69) | 4.69 / 0.69, 6.79x (6.72..6.87) |
| lg2 | 7.24 / 2.89, 2.50x (2.49..2.51) | 5.05 / 0.88, 5.74x (5.72..5.78) | 4.94 / 0.82, 6.07x (5.88..6.10) |
| sin | 6.11 / 2.13, 2.86x (2.86..2.91) | 4.82 / 0.93, 5.19x (5.11..5.20) | 4.77 / 0.88, 5.40x (5.36..5.46) |
| cos | 6.01 / 2.11, 2.85x (2.82..2.85) | 4.77 / 0.93, 5.12x (5.10..5.14) | 4.72 / 0.88, 5.37x (5.32..5.39) |
| tanh | 7.30 / 3.10, 2.36x (2.36..2.36) | 5.24 / 1.06, 4.95x (4.91..5.05) | 5.15 / 1.00, 5.12x (5.02..5.14) |
| fdiv | 5.84 / 1.59, 3.67x (3.54..3.69) | 3.42 / 0.67, 5.09x (5.06..5.17) | 3.43 / 0.66, 5.22x (5.15..5.30) |
| ml_mix | 6.93 / 0.92, 7.54x (7.38..7.69) | 4.38 / 0.93, 4.69x (4.67..4.74) | 4.29 / 0.93, 4.63x (4.60..4.66) |

The whole programs:

| program | H100 simple / turbo s, speed-up | A100 (sm_80) simple / turbo s, speed-up | RTX 4090 (sm_89) simple / turbo s, speed-up |
| --- | --- | --- | --- |
| gemm_f16 | 6.86 / 0.35, 19.78x (19.31..19.80) | 0.51 / 0.34, 1.47x (1.47..1.48) | 0.52 / 0.35, 1.46x (1.45..1.47) |
| attention_f16 | 12.77 / 0.73, 17.53x (17.47..17.56) | 1.20 / 0.69, 1.74x (1.74..1.74) | 1.21 / 0.70, 1.73x (1.72..1.73) |
| conv_f16 | 5.09 / 3.33, 1.52x (1.52..1.53) | 4.71 / 2.94, 1.60x (1.59..1.62) | 4.72 / 2.92, 1.62x (1.61..1.63) |
| gelu | 4.44 / 2.55, 1.74x (1.74..1.76) | 4.45 / 2.41, 1.85x (1.85..1.85) | 4.08 / 2.35, 1.73x (1.73..1.73) |
| matern | 12.19 / 5.61, 2.18x (2.17..2.18) | 11.72 / 4.98, 2.36x (2.35..2.37) | 10.92 / 4.93, 2.22x (2.20..2.22) |
| haccmk | 13.45 / 7.86, 1.71x (1.71..1.72) | 12.94 / 7.71, 1.68x (1.67..1.68) | 12.45 / 7.48, 1.66x (1.65..1.67) |
| bitonic-sort | 13.38 / 9.59, 1.40x (1.39..1.40) | 12.05 / 7.64, 1.58x (1.58..1.58) | 12.12 / 7.88, 1.54x (1.54..1.54) |

**Does turbo take the fast paths there? Yes on A100 and RTX 4090; the speed-up of every special-function loop is higher than on H100, and the reason is not turbo.** On the H100 profile
the loops (built `sm_90`) run partly in the interpreter: `VGPU_TIER_STATS=1` on `bench_turbo rcp quick` (turbo, `nvidia/h100`) says "102731 of 119243 warp instructions ran in the tier (86.2%)" and lists
`tier interpreter (straight): VIADD=16512`. `VIADD` is the sm_90 add that `sm_80` and `sm_89` binaries do not use, and the tier has no handler for it. `perf record` of `rcp full` in turbo: on the H100
profile `Runner::exec_int` 50.7% (plus `read32_slow` 9.2%), on A100 the tier's own handlers (`h_mufu`, `h_i2f`, `h_iadd3`, `i2f_k`, the turbo kernel `avx512k::kernel` 11.5%), no interpreter
in the top eight. That is why `rcp` takes 2.63 s in turbo on H100 and 0.69 s on A100 for the same 82.8 million thread-instructions. So **on the H100 profile every program whose SASS has a `VIADD` pays the
interpreter on that instruction in both modes, and the turbo ratio of a special-function loop is held down by it** (2.3x there, 5.8x on A100). The open PR #20 (patch 0018, tile addresses and `VIADD`) is aimed at it; this
round did not include 0018 and does not measure it. A handler for `VIADD` in the public tier is the engine's own work (public-repo issue; not edited here, not filed from here).
`cvt` is the exception (1.10x to 1.11x on A100 and 4090, 1.42x on H100): its time is in `i2f`/`f2f` conversions that turbo does not speed up, and H100's simple mode is slower on the same loop. Not investigated further.
Not measured: Blackwell profiles (`b200`, `rtx5090`), `sm_86`, any other host CPU.

## Round 13, part A (2026-12-05): Ergo-shaped MoE decode, patch 0021 (`turbo/docs/ergo-moe.md`)

Rig `i-0xxxxxxxxxxxxxxxx` (c7i-class, Xeon Platinum 8488C, 16 vCPU), `scripts/bench-programs/moe_ergo.cu`, hidden 4096, ff 4096, 256 experts (8 materialised sets), 4 layers, one vCPU, 5 alternating
pairs, medians. Loop = the program's wall time around the layers; same bits in simple mode (hash, D2H bytes, counters), last-bit differences in turbo (all runs PASS their check).

| program | what | simple loop s | turbo loop s, without 0021 | turbo loop s, with 0021 | speed-up from 0021 (turbo) |
| --- | --- | ---: | ---: | ---: | ---: |
| moe_ergo cublas, per-expert loop (39 `GemmEx`) | decode matrix-vector products through cuBLAS | 2.777 | 2.765 | 0.406 | 6.8x |
| moe_ergo cublas, grouped batched + fused router (7 calls) | same, `cublasGemmGroupedBatchedEx` | 2.775 | 2.763 | 0.423 | 6.5x |
| moe_ergo cublas, fp16 | same, fp16 operands | 2.925 | 2.912 | 0.426 | 6.8x |
| moe_ergo cublas, hidden 8192, nmat 4 | Ergo's hidden size | 5.716 | 5.715 | 0.842 | 6.8x |
| moe_ergo kernels, grouped + fused (5 launches) | hand-written GEMV kernels | 6.173 | 5.607 | 5.594 | 1.00x (turbo 1.10x of simple already) |
| moe_ergo kernels, per-expert (21 launches) | same, one launch per expert | 6.189 | 5.629 | not run | grouping and fusion: no effect (0.3%) |

## Round 15, part 1 (2026-12-05): the decode products in place and on host threads, patch 0024 (`turbo/docs/ergo-mt.md`)

Rig `i-0xxxxxxxxxxxxxxxx` (c7i.4xlarge, Xeon Platinum 8488C, 8 cores / 16 vCPU), turbo, 5 alternating rounds of A (`r14-ergo-fold`, patches to 0023), B (A + 0024) and a control copy of A,
medians, `VGPU_THREADS` with `taskset` (1: vCPU 2; 4: 0-3; 8: 0-7; 16: all). Same bits as 0021 at every thread count (unit test, `scripts/r15/mt_prove.sh` 8 of 8); simple mode identical in bits and time
(B / A 0.987 to 1.005). Raw data `docs/ergo-mt-data/`.

| program | threads | A loop s (0021) | B loop s (0024) | B / A | speed-up | control / A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `moe_ergo` cublas, hidden 4096, grouped + fused, 4 layers | 1 | 0.428 | 0.404 | 0.944 | 1.06x | 1.013 |
| | 4 | 0.429 | 0.118 | 0.275 | 3.6x | 0.998 |
| | 8 | 0.426 | 0.069 | 0.161 | 6.2x | 1.005 |
| | 16 | 0.427 | 0.063 | 0.147 | 6.8x | 1.002 |
| `moe_ergo` cublas, hidden 8192, ff 4096, nmat 4 | 1 | 0.824 | 0.794 | 0.963 | 1.04x | 0.998 |
| | 4 | 0.845 | 0.222 | 0.262 | 3.8x | 0.997 |
| | 8 | 0.833 | 0.125 | 0.150 | 6.7x | 1.006 |
| | 16 | 0.843 | 0.111 | 0.132 | 7.6x | 0.999 |
| `moe_ergo` kernels (not a cuBLAS path: control) | 1 / 4 / 8 / 16 | 5.327 / 1.762 / 0.859 / 0.762 | 5.320 / 1.777 / 0.865 / 0.750 | 0.983 to 1.008 | none | 0.991 to 1.006 |
| `bench_fp4 gemv` (MXFP4, patch 0023; same code in A and B) | 1 / 4 / 8 / 16 | 0.519 / 0.138 / 0.074 / 0.076 | 0.518 / 0.138 / 0.073 / 0.076 | 1.00 | none: already 7.0x on 8 cores | |
| `bench_fp4 gemm` | 1 / 4 / 8 / 16 | 0.205 / 0.055 / 0.029 / 0.028 | 0.205 / 0.064 / 0.029 / 0.028 | 1.00 (noise at 4) | none: already 7.1x | |
| `bench_fp4 gemv`, PTX-only binary | 1 / 4 / 8 / 16 | 1.087 / 0.378 / 0.207 / 0.166 | 1.099 / 0.371 / 0.207 / 0.166 | 1.00 | none: 5.3x on 8 cores | |

The cuBLAS pass now reads matrix at about 80% of the machine's own read rate at every thread count (9.4 of 11.3 GB/s on one thread, 64 of 84.8 on eight): it is bound by memory. The MXFP4 kernels needed
no patch: the engine's block pool already runs them on `VGPU_THREADS` threads. `moe_ergo`'s fp16 rows and runs longer than 6 layers are not claimed (its activations collapse: `turbo/docs/ergo-mt.md`).

## Round 17, part 1 (2026-12-06): the MXFP4 decode kernel on the host, patch 0030 (`turbo/docs/ergo-fp4mt.md`)

c7i.4xlarge (Xeon 8488C, 8 cores x 2), turbo, median of 5 alternating pairs (range), pinned vCPUs, A/A control; before = `r15-ergo-fold`. Synthetic packed tensors of the real
Ergo sizes (`scripts/r17/fp4_layer.cu`: the routed-expert stage of a 4-layer group, 64 products over 32 different experts, 1.07 GiB of weights per group). Same output bits and
`VGPU_COUNTERS` as before the patch and as simple mode. Simple mode unchanged (30.91 -> 30.73 s per group at 1 thread, 3.577 -> 3.576 at 16; same hash). Raw data `docs/ergo-fp4mt-data/`.

| | threads | before | control / before | patch 0030 | speed-up |
| --- | ---: | ---: | ---: | ---: | ---: |
| expert stage of a 4-layer group, s | 1 | 8.303 (8.257 to 8.335) | 0.996 | 0.1416 (0.1409 to 0.1418) | 58.6x |
| | 4 | 2.399 (2.357 to 2.419) | 0.985 | 0.0587 (0.0577 to 0.0599) | 40.9x |
| | 8 | 1.274 (1.265 to 1.290) | 0.988 | 0.0382 (0.0375 to 0.0391) | 33.4x |
| | 16 | 1.305 (1.301 to 1.308) | 0.998 | 0.0425 (0.0413 to 0.0428) | 30.7x |
| the same at AVX2 (`VGPU_TURBO_CPU_LEVEL=avx2` on this host) | 1 / 16 | 8.303 / 1.305 | | 0.2393 / 0.0540 | 34.7x / 24.2x |
| `bench_fp4 gemv full 256`, kernel loop s | 1 | 31.526 | 0.998 | 0.485 | 65x |
| | 16 | 4.549 | 0.999 | 0.083 | 55x |
| `bench_fp4 gemm full` (prefill kernel, not taken) | 1 / 16 | 0.195 / 0.026 | 1.005 / 1.038 | 0.195 / 0.027 | 1.00x |

The first token of a process (two launches run by the simulator and checked) takes 0.407 s at 1 thread and 0.089 s at 16. At 8 and 16 threads a third of what is left is the
stage's other small kernels, still simulated.

## Round 19, part 2 (2026-12-07): the MXFP4 prefill kernel on the host, patch 0038 (`turbo/docs/ergo-fp4pre.md`)

c7i.2xlarge (Xeon 8488C, 4 cores x 2), turbo (`bf16` level unless named), median of 5 alternating pairs (range), pinned vCPUs, A/A control; before = `r15-ergo-fold`.
`scripts/r19/fp4_prefill.cu`: one layer's routed-expert stage (8 experts, up and down) for a batch of tokens through `mxfp4_gemm`, all tokens to the same 8 experts, synthetic
weights. Same output bits as before the patch at every level (every launch checked at real sizes, `mismatched=0`), same `VGPU_COUNTERS`; simple mode unchanged (prefill t32
at 8 threads 27.06 -> 26.93 s, `bench_fp4 gemm full 1` 2.953 -> 2.962 s, same hashes). Raw data `docs/ergo-fp4pre-data/`.

| | threads | before | control / before | patch 0038 | speed-up | patch 0038 at `avx512` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| prefill stage, 32 tokens, s | 1 | 6.379 (6.360 to 6.410) | 1.000 | 0.523 (0.523 to 0.545) | 12.2x | 0.467 |
| | 4 | 1.724 (1.702 to 1.767) | 1.001 | 0.164 (0.160 to 0.167) | 10.5x | 0.146 |
| | 8 | 1.566 (1.546 to 1.577) | 0.991 | 0.158 (0.155 to 0.165) | 9.9x | 0.144 |
| 128 tokens | 1 | 25.72 (25.66 to 25.89) | 1.000 | 1.940 (1.917 to 1.981) | 13.3x | 1.649 |
| | 4 | 6.734 (6.712 to 6.853) | 1.001 | 0.574 (0.567 to 0.584) | 11.7x | 0.498 |
| | 8 | 6.322 (6.287 to 6.370) | 1.000 | 0.565 (0.560 to 0.579) | 11.2x | 0.492 |
| 512 tokens | 1 | 103.30 (103.09 to 104.55) | 1.006 | 7.723 (7.668 to 7.962) | 13.4x | 6.608 |
| | 4 | 26.81 (26.75 to 26.91) | 0.999 | 2.149 (2.127 to 2.214) | 12.5x | 1.826 |
| | 8 | 24.97 (24.89 to 24.98) | 1.001 | 2.120 (2.052 to 2.169) | 11.8x | 1.838 |
| `bench_fp4 gemm full 16`, kernel loop s | 1 | 3.153 | 1.003 | 0.384 | 8.2x | 0.348 |
| | 4 / 8 | 0.828 / 0.778 | 1.000 / 0.987 | 0.118 / 0.111 | 7.0x / 7.0x | 0.105 / 0.102 |
| `bench_fp4 gemm full 1` (first launch: simulated and checked) | 1 / 4 / 8 | 0.197 / 0.053 / 0.049 | 1.00 / 0.98 / 1.00 | 0.211 / 0.059 / 0.056 | 0.93x / 0.90x / 0.88x | |

The first iteration of a process (two launches per key simulated and checked) is not in `stage_s`; it is in the data (`first_stage_s`). `avx2` was checked for bits, not timed.
## Round 19, part 3 (2026-12-07): more of llama.cpp's decode kernels as host code, patch 0039 (`turbo/docs/ergo-llamadec.md`)

c7i.4xlarge (Xeon 8488C, 8 cores x 2), Ollama v0.21.0 (`cuda_v13`), simulated `nvidia/a10g`, every run through `vgpu-enterprise` with its defaults, server
pinned to 14 vCPUs, `VGPU_THREADS=14`, median of 5 runs in rotation (range), A/A controls; before = `r15-ergo-fold` `48eb98f2`, after = `r19-llamadec`
(0031's result-cache rule and patch 0039). Tokens/s. Same result bytes as the interpreter (9,459 launches in check mode, all equal), the same text and
log-probabilities as before at one thread (18 comparisons), simple mode unchanged. Raw data `docs/ergo-llamadec-data/`.

| Model, decode | turbo before (control) | before, `VGPU_MEMO=0` | after, 0031 only | after (control) | after / before | after / 0031 only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| granite3.1-moe:1b, 16 tokens | 0.773 (0.788) | 4.25 | 4.15 | 5.84 (5.83) | 7.56x | 1.41x |
| smollm2:latest, 16 tokens | 0.357 (0.357) | 3.72 | 3.68 | 4.40 (4.42) | 12.3x | 1.20x |
| smollm2:135m, 2 tokens | 1.699 (1.699) | 1.703 | 1.694 | 1.693 (1.684) | 1.00x | 1.00x |

Prefill does not move (1.00x on all three). On `48eb98f2` the wrapper's default `VGPU_MEMO=1` kept every 0031 launch in the interpreter; the rule that
fixes it (the cache keeps the interpreter only while it can record launches) is a separate commit on `r19-memo-0031`. 0039 runs
`flash_attn_stream_k_fixup<64, 4, 2>`, `mul_mat_vec_f<float, float, 1, 256>` and `quantize_q8_1` as host code; `flash_attn_ext_f16` is not done.

## Whole programs, ROCm (round 6, 2026-11-23)

Six fixed-work HIP programs on a simulated MI300X (`SET=hip`, `scripts/bench-programs/hip.txt`; the binaries are checked in because the CI image has no `hipcc`), timed
simple against turbo on the ent-perf rig (Xeon Platinum 8488C, one pinned vCPU, 5 pairs, control noise 1.3%). Every program passed its own check in both modes.
Speed-up of turbo: `rope_fast` (`__sinf`, `__cosf`) **1.46x**, `kernel_sums` (`expf`, `logf`) 1.06x, `gelu_tanh` (`tanhf`) 0.99x, `softmax` (`expf`) 0.94x
(0.93 to 1.00), `rope_precise` (`sinf`, `cosf`) 0.99x, stencil control 1.00x. hipcc emits `v_sin_f32` and `v_cos_f32` only for `__sinf`/`__cosf` or fast math;
`sinf` and `cosf` compile to a library polynomial that patch 0010 does not reach, and `expf` and `logf` emit one `v_exp_f32` or `v_log_f32` among 14 other
instructions, so those programs gain nothing that can be claimed. Method, the table and the instruction inventory: `turbo/docs/turbo-amd.md`, "Whole ROCm programs".

## AMX and AVX512-FP16 on Sapphire Rapids (round 4, 2026-11-19)

The question: would AMX tile kernels (`tdpbf16ps`, `tdpbssd`) or AVX512-FP16 make turbo's tensor and f16 paths faster? Answer: **no. AMX is slower in every form the engine
can call (not built); AVX512-FP16 for packed f16 `HFMA2` is faster as a kernel and under 1% in the engine (built, measured, not kept)**. The decision and its reasons are in `turbo/docs/turbo-cpu.md`, "AMX: measured, not built"; the numbers are here.

Machine: the round 4 rig, c7i.8xlarge (Xeon Platinum 8488C, Sapphire Rapids, KVM, kernel 7.0.0-1017-aws), flags `amx_tile amx_bf16 amx_int8 avx512_fp16`. Every run
pinned to vCPU 8, its sibling (24) idle. Three other agents were building and measuring on their own cores of the same machine (load 4 to 11), so the machine was not
quiet; the repetitions agree to about 1%. Engine: `origin/main` `51778e4f`, `-DVGPU_LTO=OFF`, built in the CI toolchain image.

### Where the tensor path spends time now (`perf record`, turbo, one thread)

Flat profile, share of the process's samples. Turbo is what `vgpu-enterprise --mode turbo` sets (`VGPU_ENTERPRISE_MODE=turbo VGPU_TC_EXACT=0` and the JIT switches).
The kernel workloads ran at `BENCH_TURBO_SCALE=30` (tensor) and 3 (the others) so that a run lasts seconds. The three whole programs are those of the `r3-programs`
branch (`scripts/bench-programs/`), all f16.

| program | tensor kernel (`frag512`) | packed f16 kernel (`hfma2_m`) | the largest other items |
| --- | ---: | ---: | --- |
| `wmma_bf16` (kernel in a loop) | 61.1% | | `step_warp` 19.7%, `h_hmma` 9.8%, `exec_int` 5.1% |
| `mma_bf16` (kernel in a loop) | 58.5% | | `step_warp` 20.6%, `h_hmma` 8.0%, `exec_int` 7.8% |
| `wmma_f16` (kernel in a loop) | 65.6% | | `step_warp` 17.2%, `h_hmma` 9.8% |
| `hfma2_f16` (kernel in a loop) | | 32.4% | `exec_int` 32.8%, `h_hop2` 13.2%, `read32_slow` 6.6% |
| `ml_mix` | 4.0% | 4.7% | MUFU kernel 16.3%, `fast_float` 17.5%, `h_mufu` 5.7%, `h_hop2` 5.4% |
| `gemm_f16 1024 4` (whole program) | 7.5% | | `MemoryManager::load_batch` 19.4%, `exec_mma` 16.4%, `step_warp` 7.9%, `sector_up_k` 7.0% |
| `attention_f16 2048 256` (whole program) | 6.1% | | `load_batch` 17.2%, `sector_up_k` 7.8%, `exec_mma` 7.5%, `step_warp` 6.5%, host `main` 6.0% |
| `conv_f16 32 256` (whole program) | 0 | 4.7% | `load_batch` 20.2%, `h_global` 19.8%, `warp_rows_k` 7.6% |

So after the existing kernels the tensor kernel is still most of a kernel loop, and 6% to 8% of a whole program that is a matrix multiply. In `gemm_f16` the
interpreter's own `exec_mma` (gathering and scattering the fragments around the kernel) costs twice what the kernel does, and loading the operands from device
memory costs more than both: that, not the kernel, is where a whole program's tensor time is now.

### The prototype (`turbo/tools/amx-proto/`): ns for one warp's instruction

A standalone program: the engine's own kernels (the turbo tensor file and `imma_frag.hpp`, compiled in as they are) against AMX forms, on the register-fragment
layout the engine passes (A, B, C and D as the warp's registers). 200,000 calls a repetition, 9 repetitions, median and minimum. "chained": the D of one call is the C of
the next (what a matrix-multiply loop does). AMX forms: *split* loads tiles straight from the registers (8 small tile products, only B is permuted); *packed*
copies the fragments into row-major buffers for one tile product; *pair* puts two warps into one full 16x16x32 tile (block diagonal B). "tiles configured" leaves
`ldtilecfg` out of the timing (the tiles stay configured between calls, which a thread in the engine may not do); "+ setup" has `ldtilecfg` before and `tilerelease`
after, in every call. Tile loads, `tilezero`, the product and the tile stores are always inside the timing.

| shape | kernel | ns per warp instruction, median | min |
| --- | --- | ---: | ---: |
| bf16 m16n8k16 | avx512 fma (level avx512) | 70.9 | 70.4 |
| bf16 m16n8k16 | avx512-bf16 vdpbf16ps (current) | 56.4 | 56.2 |
| bf16 m16n8k16 | avx512-bf16, chained (D is the next C) | 56.5 | 56.4 |
| bf16 m16n8k16 | amx split, tiles configured | 55.9 | 55.5 |
| bf16 m16n8k16 | amx split, no NaN pass | 51.1 | 50.8 |
| bf16 m16n8k16 | amx split, chained | 55.8 | 55.6 |
| bf16 m16n8k16 | amx split + ldtilecfg + tilerelease | 107.2 | 106.9 |
| bf16 m16n8k16 | amx split + setup, chained | 107.3 | 107.0 |
| bf16 m16n8k16 | amx packed, tiles configured | 48.9 | 48.7 |
| bf16 m16n8k16 | amx packed, chained | 48.8 | 48.6 |
| bf16 m16n8k16 | amx packed + ldtilecfg + tilerelease | 100.6 | 100.1 |
| bf16 m16n8k16 | amx packed + setup, chained | 101.4 | 100.6 |
| bf16 m16n8k16 x2 warps | amx pair (full tile), per warp | 37.2 | 36.8 |
| bf16 m16n8k16 x2 warps | amx pair, chained, per warp | 38.6 | 38.6 |
| bf16 m16n8k16 x2 warps | amx pair + setup, per warp | 67.8 | 67.4 |
| bf16 m16n8k16 x2 warps | amx pair + setup, chained, per warp | 68.8 | 68.1 |
| full tile 16x16x32 | amx bare pair tile: tileloadd x3, tdpbf16ps, tilestored only, per warp | 13.9 | 13.8 |
| bf16 m16n8k8 | avx512-bf16 vdpbf16ps (current) | 30.8 | 30.6 |
| bf16 m16n8k8 | avx512-bf16, chained | 30.3 | 30.1 |
| bf16 m16n8k8 | amx split, tiles configured | 46.5 | 46.4 |
| bf16 m16n8k8 | amx split + setup | 98.0 | 98.0 |
| bf16 m16n8k8 | amx split + setup, chained | 98.1 | 97.6 |
| bf16 m16n8k8 | amx packed, tiles configured | 46.2 | 45.9 |
| bf16 m16n8k8 | amx packed + setup | 99.1 | 98.7 |
| bf16 m16n8k8 | amx packed + setup, chained | 98.9 | 98.4 |
| f16 m16n8k16 | avx512 vcvtph2ps + fma (current; no AMX form on this CPU) | 78.1 | 77.6 |
| tf32 m16n8k8 | avx512 fma (current; no AMX form exists) | 38.0 | 37.6 |
| s8 x s8 m16n8k32 | avx512-vnni vpdpbusd (engine, both modes) | 38.9 | 38.8 |
| s8 x s8 m16n8k32 | avx512-vnni, chained | 39.0 | 38.8 |
| s8 x s8 m16n8k32 | amx split tdpbssd, tiles configured | 50.7 | 50.6 |
| s8 x s8 m16n8k32 | amx split + setup | 104.0 | 103.8 |
| s8 x s8 m16n8k32 | amx split + setup, chained | 104.4 | 103.9 |
| s8 x s8 m16n8k32 | amx packed tdpbssd, tiles configured | 46.4 | 46.2 |
| s8 x s8 m16n8k32 | amx packed + setup | 100.5 | 100.3 |
| s8 x s8 m16n8k32 | amx packed + setup, chained | 100.6 | 99.9 |
| s8 x s8 m16n8k32 x2 warps | amx pair tdpbssd, per warp | 38.3 | 38.1 |
| s8 x s8 m16n8k16 | avx512-vnni vpdpbusd (engine) | 23.0 | 22.8 |
| s8 x s8 m16n8k16 | amx split tdpbssd, tiles configured | 41.9 | 41.8 |
| s8 x s8 m16n8k16 | amx split + setup | 95.1 | 94.8 |
| u8 x s8 m16n8k32 | avx512-vnni vpdpbusd (engine) | 38.8 | 38.7 |
| u8 x s8 m16n8k32 | amx split tdpbusd, tiles configured | 50.7 | 50.6 |
| u8 x s8 m16n8k32 | amx split + setup | 104.7 | 104.3 |
| packed f16 HFMA2, 32 lanes x 2 | avx512 vcvtph2ps, fma, vcvtps2ph (current) | 6.4 | 6.2 |
| packed f16 HFMA2, 32 lanes x 2 | avx512-fp16 vfmadd231ph | 4.1 | 4.0 |
| packed f16 HFMA2, chained | avx512 (current) | 8.2 | 8.1 |
| packed f16 HFMA2, chained | avx512-fp16 vfmadd231ph | 4.1 | 4.0 |

Correctness of the prototype (2,000 random warps): the bf16 AMX results are within 0.98 of 2^-23 of the size of the terms of the f64 sum (the AVX512-BF16 kernel: 1.21),
and differ from the AVX512-BF16 kernel in a last bit in 19% of the elements (a different order of the same additions; the split and the packed AMX forms also differ from
each other). The int8 results equal the engine kernel's in every bit. The AVX512-FP16 results equal the current turbo kernel's in all 128,000 halves of that run.

Read:

* **bf16 m16n8k16, one warp, as the engine must call it (+ setup): 100.6 ns against 56.4 ns. AMX is 1.8x slower.** `ldtilecfg` + `tilerelease` cost about 51 ns.
  With the tiles left configured: 48.9 ns, 13% faster. A pair of warps: 37.2 ns a warp configured (1.5x faster), 67.8 ns with setup (slower).
  The instruction alone, on a full tile with its loads and store, is 13.9 ns a warp: the cost is the copying, the configuration and the half-empty tile, not the product.
* **bf16 m16n8k8**: AMX loses in every form (46 ns configured, 98 ns with setup, against 31 ns).
* **f16 and tf32**: no AMX form on this CPU (f16 needs AMX-FP16; tf32 has none).
* **int8** (not a turbo matter: the engine's `vpdpbusd` kernel is bit exact and runs in both modes): `tdpbssd` loses for one warp (46 to 51 ns against 39 ns, K 32;
  42 ns against 23 ns, K 16) and ties for a pair with the tiles configured (38 ns).
* **Packed f16 on AVX512-FP16: 4.1 ns against 6.4 ns (1.6x), chained 4.1 ns against 8.2 ns (2.0x).**

### AMX between stretches of other code

The same kernels with a dependent integer chain between two calls (1.34 ns a step: what interpreter code looks like to the clock). The last column is the round
minus the two parts timed alone: zero means the parts simply add, negative that they overlap in the out-of-order window.

| scalar steps between calls | kernel | ns per round, median | scalar alone | kernel alone | round - scalar - kernel |
| ---: | --- | ---: | ---: | ---: | ---: |
| 30 | avx512-bf16 vdpbf16ps (current) | 80.2 | 39.8 | 56.3 | -16.0 |
| 30 | amx split + ldtilecfg + tilerelease | 141.4 | 39.8 | 107.5 | -5.9 |
| 30 | amx packed + ldtilecfg + tilerelease | 132.7 | 39.8 | 100.9 | -8.0 |
| 30 | amx split, tiles configured | 87.3 | 39.8 | 55.5 | -8.1 |
| 100 | avx512-bf16 vdpbf16ps (current) | 166.7 | 133.6 | 56.6 | -23.5 |
| 100 | amx split + ldtilecfg + tilerelease | 235.3 | 133.6 | 107.3 | -5.6 |
| 100 | amx packed + ldtilecfg + tilerelease | 225.9 | 133.6 | 100.8 | -8.5 |
| 100 | amx split, tiles configured | 181.1 | 133.6 | 55.5 | -8.1 |
| 200 | avx512-bf16 vdpbf16ps (current) | 299.9 | 267.0 | 56.4 | -23.5 |
| 200 | amx split + ldtilecfg + tilerelease | 646.9 | 267.0 | 107.5 | +272.4 |
| 200 | amx packed + ldtilecfg + tilerelease | 646.6 | 267.0 | 100.8 | +278.8 |
| 200 | amx split, tiles configured | 314.9 | 267.0 | 55.7 | -7.8 |
| 300 | avx512-bf16 vdpbf16ps (current) | 434.0 | 400.7 | 56.5 | -23.2 |
| 300 | amx split + ldtilecfg + tilerelease | 777.1 | 400.7 | 107.5 | +268.9 |
| 300 | amx packed + ldtilecfg + tilerelease | 768.6 | 400.7 | 101.0 | +266.8 |
| 300 | amx split, tiles configured | 696.4 | 400.7 | 55.7 | +240.0 |
| 500 | avx512-bf16 vdpbf16ps (current) | 701.2 | 667.8 | 56.6 | -23.2 |
| 500 | amx split + ldtilecfg + tilerelease | 1051.1 | 667.8 | 107.3 | +276.0 |
| 500 | amx packed + ldtilecfg + tilerelease | 1047.3 | 667.8 | 100.7 | +278.8 |
| 500 | amx split, tiles configured | 970.3 | 667.8 | 55.5 | +247.1 |
| 1000 | avx512-bf16 vdpbf16ps (current) | 1368.6 | 1334.9 | 56.6 | -22.8 |
| 1000 | amx split + ldtilecfg + tilerelease | 1707.1 | 1334.9 | 107.5 | +264.8 |
| 1000 | amx packed + ldtilecfg + tilerelease | 1707.1 | 1334.9 | 101.1 | +271.1 |
| 1000 | amx split, tiles configured | 1627.1 | 1334.9 | 55.5 | +236.7 |
| 10000 | avx512-bf16 vdpbf16ps (current) | 13391.7 | 13351.5 | 56.5 | -16.4 |
| 10000 | amx split + ldtilecfg + tilerelease | 13733.2 | 13351.5 | 107.4 | +274.3 |
| 10000 | amx packed + ldtilecfg + tilerelease | 13702.7 | 13351.5 | 100.9 | +250.3 |
| 10000 | amx split, tiles configured | 13635.5 | 13351.5 | 55.2 | +228.7 |

From about 200 steps (0.27 us) of other code with released tiles, and from about 300 steps (0.4 us) with configured tiles, **every AMX call costs about 230 to 280 ns
more**. The AVX-512 kernel never does. In a whole program a tensor instruction comes about once a microsecond, so there the AMX call would cost about 300 ns
against 56 ns. Cause not established.

### Clock and licence effects, context switches

`perf stat` (`cycles` / `ref-cycles`, 2 s loops of one kernel; the ratio is the core's clock against its nominal clock):

| loop | cycles / ref-cycles |
| --- | ---: |
| scalar chain | 1.575 |
| AVX512-BF16 tensor kernel (512-bit `vdpbf16ps`, back to back) | 1.442 |
| AMX packed, tiles configured | 1.573 |
| AMX packed + setup | 1.573 |
| AMX pair | 1.573 |
| packed f16, AVX512-FP16 | 1.573 |
| packed f16, AVX-512 (current) | 1.572 |

The 512-bit tensor kernel run back to back lowers the clock by 8% (its ns figures above include that); the AMX loops and the packed f16 loops do not. In the mixed
test above the AVX-512 kernel leaves the scalar code around it at full speed, so at the engine's duty cycle the 8% is not seen.

Two threads on one CPU handing it to each other with `sched_yield`:

| tile state of the yielding thread | ns per sched_yield round, median | min |
| --- | ---: | ---: |
| released (init state) | 930 | 928 |
| configured and written (16 x 64 bytes x 3 tiles used), not released | 1228 | 1219 |
| released again | 1081 | 1078 |

A thread that leaves tile state live pays about 0.3 us more a round; after `tilerelease` most of it is gone (the second "released" row is 0.15 us above the first;
not investigated).

### The tile permission and alternate signal stacks (kernel 7.0)

`turbo/tools/amx-proto/altstack.c`. `sysconf(_SC_MINSIGSTKSZ)` is 11,952 on this machine.

| order | result |
| --- | --- |
| `sigaltstack` 8 KB, no permission request | works; a handler runs on it |
| permission request, then `sigaltstack` 8 KB | the request succeeds; **`sigaltstack` fails with ENOMEM** |
| permission request, then `sigaltstack` 16 KB | both succeed |
| `sigaltstack` 8 KB, then permission request | **the request fails with ENOSPC**; the stack keeps working |
| `sigaltstack` 16 KB, then permission request | both succeed |
| another thread set an 8 KB stack and has exited, then the request | the request fails with ENOSPC |

Turbo requested the permission in every turbo run on an AMX host (no kernel used it). A customer program that sets an 8 KB alternate stack after the engine
started would have had that call fail. The request is removed.

### What changed in the tree, and how it was checked

Only this: turbo no longer probes AMX or requests the tile permission, and the `amx` level (which ran the AVX512-BF16 kernels) is gone, so `turbo_error --force-level all`
runs three levels on Sapphire Rapids. No kernel changed.

* A turbo run of `bench_turbo wmma_bf16` exits holding the tile permission on `main` and not holding it on the branch (a preloaded destructor reading `ARCH_GET_XCOMP_PERM`);
  `test_turbo_core` (`detection_does_not_request_the_tile_permission`) holds it.
* On the rig, in the CI toolchain image: the eight turbo tests and the fourteen tests of the simple-mode regression set of `turbo.yml` pass (22 of 22);
  `scripts/turbo-error-report.py`: 87 case runs at 3 levels, all within the documented bounds.
* Simple mode, before and after: the output and the instruction counters (`VGPU_COUNTERS`) of the 19 kernel programs and of the three whole programs, timing fields removed,
  have the same SHA-256 on `main` and on the branch (22 of 22). The programs print a result check, not their data, so this proves the counters and the checked error, not
  every bit of every buffer; the change itself touches no code that runs in simple mode (`table_for` returns the exact table before any of it is reached).
* Speed, `main` `51778e4f` (A) against the branch (B), turbo, two builds, vCPU 8, the usual method. Nothing that runs after start-up changed, so the expected answer is
  no difference. The 19 kernel programs (5 pairs): B/A between 0.985 (`ml_mix`) and 1.009 (`ex2`); the control (`main` against itself, 3 pairs) moved by up to 2.7%.
  The three whole programs (5 pairs; control 3 pairs): `gemm_f16 1024 4` 1.005 (0.999..1.007; control 1.002), `attention_f16 2048 256` 1.011 (1.009..1.013; control 0.999),
  `conv_f16 32 256` 1.000 (0.998..1.010; control 1.001). `attention_f16` is 1.1% slower on the branch's build, outside its control and not explained: no changed code
  runs in it after start-up, and the two builds are separate trees (the same comparison with the FP16 kernel in showed changes of up to 3% in programs the kernel cannot touch).

### AVX512-FP16 for packed f16 `HFMA2`: measured in the engine, not kept

The kernel: one `vfmadd231ph` on 32 halves with embedded round-to-nearest, in place of `vcvtph2ps`, `vfmadd231ps`, `vcvtps2ph`. It rounds the exact a * b + c once,
which is the exact kernel's definition: in the unit test 1,225,473 of 1,225,473 random results that are not NaN, and the whole special-value grid, had the exact
kernel's bits (the current kernel: 29 of 1,224,482 one ulp away), and `turbo_error` held it to a bound of 0 ulp over 192,000 samples. It was installed at the `bf16`
level where the CPU has AVX512-FP16 and measured two ways.

**One binary, the kernel switched** (a rig-only environment switch that kept the AVX-512 kernel; `cpu-bench.sh`, turbo, vCPU 8, `--scale 5`, process CPU seconds, alternating pairs):

| program | AVX-512 kernel s | FP16 kernel s | FP16 / AVX-512 (median; min..max), pairs | control (AVX-512 on both sides) |
| --- | ---: | ---: | ---: | ---: |
| `hfma2_f16` (kernel in a loop) | 5.47 | 5.40 | 0.992 (0.982..0.999), 9 | 0.999 (0.989..1.009), 5 |
| `ml_mix` | 4.48 | 4.44 | 0.992 (0.971..1.005), 9 | 1.001 (0.973..1.027), 5 |
| `conv_f16 32 256` (whole program) | 1.971 | 1.957 | 0.993 (0.991..0.994), 7 | 0.999 (0.994..1.007), 7 |

**Two builds** (`origin/main` `51778e4f` against the branch with the kernel; the 19 kernel programs, 5 pairs, and the three whole programs, 5 pairs; control: `main` against itself, 3 pairs).
The control moved by up to 3.0% and programs the kernel cannot touch moved as much between the builds (`tanh` +3.0%, `lg2` +1.8%, `mma_tf32` +1.4%), so this comparison
cannot see an effect under about 3%. `hfma2_f16` 0.999 (0.997 at `--scale 5`), `ml_mix` 0.957 (0.985 at `--scale 5`), `conv_f16` 0.986, `gemm_f16` 1.000,
`attention_f16` 1.006; nothing else outside the control. Every run passed its tolerance.

So the kernel that is 1.6x to 2.0x faster alone makes the engine **0.7% to 0.8% faster** on the three programs that use this instruction most. That is under the 1% this
document calls believable on a quiet rig, and the rig was not quiet. In the profile the kernel's share of `hfma2_f16` went from 32.4% to 28.9% only: most of the samples
on it are not the arithmetic (not investigated further; waiting for operands that the previous instruction has just stored is the likely cause). By the round's rule a
change that does not measurably help is not kept, so the kernel is not in the tree; the form is in `turbo/tools/amx-proto/amx_proto.cpp` (`fp16_hfma2`). The one argument for
it that is not speed: it would make packed f16 `HFMA2` bit exact in turbo on such a CPU.

## Sliding-window attention, cuDNN SDPA (round 13, patch 0022)

Decode of one token through an Ergo-shaped layer group (64 q / 8 kv heads, head dimension 128, fp16, window 512; three local layers and one global), cuDNN
graph-API scaled-dot-product attention, seconds for the group, median of five alternating pairs, one pinned vCPU, nvidia/h100, no card. Before = build
without the patch, after = with it, turbo mode; the output bytes are identical in every setting. Details, limits and the plain-kernel control: `turbo/docs/ergo-swa.md`.

| context | local layers (3) before | after | speedup | four layers before | after | speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 0.0333 | 0.0336 | 0.99x (nothing to skip) | 0.0439 | 0.0444 | 0.99x |
| 4096 | 0.4725 | 0.0364 | 13.0x | 0.6280 | 0.1925 | 3.26x |
| 32768 | 4.0601 | 0.0357 | 114x | 5.4160 | 1.3841 | 3.91x |
| 65536 (one run) | 9.03 | 0.0356 | 254x | 12.07 | 3.10 | 3.89x |
| 131072 (one run) | 19.12 | 0.0348 | 549x | 25.44 | 6.31 | 4.03x |

The group is bounded by 4x because the global layer is a quarter of the layers and is not changed (97% of the group at 32k). Simple and turbo are the
same speed on this program (the cuDNN host path is not touched by turbo's CPU kernels); the patch is on only in turbo. As plain CUDA kernels the same
layers get 1% to 2% from turbo and nothing from the window (a masked kernel computes the whole context).

## Global attention layer, cuDNN SDPA (round 15, patch 0026)

The same program and layer group as above on an 8-vCPU Sapphire Rapids rig; before = `r14-ergo-fold` (patches to 0023), after = with patch 0026, turbo mode,
median of five alternating runs. One thread on one pinned vCPU unless noted. The output is not bit-identical to the exact path (0.17% of output elements
differ in 17 test graphs, nearly all by one unit in the last place); it does not depend on the thread count or the instruction set. Simple mode is unchanged
in time and bits. Details, tests, limits: `turbo/docs/ergo-gattn.md`.

| context | global layer before | after | speedup | after, 8 threads | four layers before | after | speedup | four layers, simple |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4096 | 0.1802 | 0.0086 | 21x | 0.0054 | 0.2237 | 0.0502 | 4.5x | 0.7266 |
| 32768 | 1.5712 | 0.0678 | 23x | 0.0309 | 1.6156 | 0.1108 | 14.6x | 6.2034 |
| 131072 | 7.0332 | 0.2896 | 24x | 0.1337 | 7.0768 | 0.3316 | 21.3x | 28.4453 |

A prefill chunk of 16 query rows at 32768: global layer 4.03 s to 0.79 s on one thread (5.1x), 2.54 s to 0.22 s on eight (11.5x).

## MXFP4 dequantise-and-multiply (round 13, patch 0023)

Hand-written MXFP4 (E2M1 + E8M0 scale per 32) decode GEMV (1 token, 4096 x 8192) and prefill GEMM (128 tokens), `sm_120a` on `nvidia/rtx5090`, Sapphire Rapids rig (c7i.2xlarge), one thread pinned,
5 alternating pairs with a control. Kernel-loop seconds, median. Same bits with and without the patch (output hash and counters, simple and turbo, SASS and PTX-only binaries; 19 `bench_turbo` kernels unchanged).
Method, profile, limits: `turbo/docs/ergo-fp4.md`; raw data `docs/ergo-fp4-data/`.

| Program | simple | turbo, no patch | turbo, patch 0023 | patch / no patch | turbo+patch / simple |
| --- | ---: | ---: | ---: | ---: | ---: |
| `gemv` decode, SASS | 1.937 | 1.933 | 0.593 | 0.306 (3.3x) | 3.3x |
| `gemm` prefill, SASS | 2.783 | 0.362 | 0.209 | 0.576 (1.7x) | 13.3x |
| `gemv` decode, PTX-only binary | 1.658 | 1.664 | 1.021 | 0.616 (1.6x) | 1.6x |
| `gemm` prefill, PTX-only binary (quick) | 0.914 | 0.314 | 0.275 | 0.872 (1.15x) | 3.3x |

## Round 15, part 3 (2026-12-06): per-launch overhead on the mini-Ergo decode, patch 0025 (`turbo/docs/ergo-launch.md`)

Rig `i-0xxxxxxxxxxxxxxxx` (Sapphire Rapids, 8 vCPU), `scripts/ergo-proxy/mini_ergo.py` through PyTorch 2.14.1+cu130 on `nvidia/rtx5090`, 1,210 launches per token. Decode tokens/s, median of
5 alternating pairs, one host thread pinned to one vCPU; before = `r14-ergo-fold` (a1144b51), after = the same with patch 0025. The patch is on in both modes. Same bits: the hash of
the ids and logits is identical in all 196 runs, and `scripts/r6prove` finds 0 of 280 hash and counter files different (sm_120 and sm_90). Raw data `docs/ergo-launch-data/`.

| Program | mode | before | after | after / before |
| --- | --- | ---: | ---: | ---: |
| mini-Ergo config A, decode | simple | 9.497 | 10.064 | 1.060x |
| mini-Ergo config A, decode | turbo | 10.367 | 11.099 | 1.071x |
| mini-Ergo config B', decode | simple | 2.598 | 2.690 | 1.035x |
| mini-Ergo config B', decode | turbo | 2.845 | 2.961 | 1.041x |
| A/A control (config A) | simple / turbo | 9.491 / 10.355 | 9.480 / 10.349 | 0.999x / 0.999x |
| patched build, `VGPU_LAUNCH_SETUP=0` against default (config A) | simple / turbo | 9.713 / 10.628 | 10.071 / 11.076 | 1.037x / 1.042x |

With the default thread count (8 threads on 8 vCPU, noisier): config A 1.070x simple and 1.062x turbo over 7 pairs (control 0.996x and 0.996x), config B' 1.024x and 1.035x.
The gain is small because launch set-up was 13.6% of the decode's time before the patch (11.6% after): 45% is the kernels' own instructions, 26% the one-row `x @ W`
products that PyTorch sends through `cublasGemmEx`, 15% PyTorch and the shim.
## Round 15, part lt (2026-12-06): library matrix products, patch 0027 (`turbo/docs/ergo-lt.md`)

Rig `i-0xxxxxxxxxxxxxxxx` (Xeon Platinum 8488C, 8 vCPU), one vCPU, `VGPU_THREADS=1`, 5 rounds with an A/A control, medians of the program's own wall time around its calls.
Simple mode is the same with and without the patch (19 of 19 configurations: checksum, D2H bytes, counters). Block-scaled products give simple mode's bits in turbo; 16-bit
products may differ in the last bits (every run inside its bound). A dispatch rule keeps wide token batches over operators that fit in cache on the exact path, where it is as fast or faster
(mini-Ergo prefill: 1.00x). Full tables, the rule's grid, the threaded runs and the limits are in `turbo/docs/ergo-lt.md`.

| program | what | turbo s, without 0027 | with 0027 | speed-up | control / without |
| --- | --- | ---: | ---: | ---: | ---: |
| `lt_tn_bias_n1` | `cublasLtMatmul` bf16 4096 x 4096 + bias, 1 column x 32 | 1.147 | 0.1255 | 9.14x | 1.021 |
| `lt_tn_bias_n16` | same, 16 columns x 4 | 0.208 | 0.04331 | 4.80x | 1.014 |
| `lt_tn_bias_n128` | same, 128 columns | 0.1916 | 0.06586 | 2.91x | 1.001 |
| `lt_nn_bias_n1` | same, operator stored by columns, 1 column x 32 | 1.406 | 0.1281 | 10.98x | 1.024 |
| `gemm_tn_n16` | `cublasGemmEx` bf16 4096 x 4096, 16 columns x 4 | 0.1671 | 0.04437 | 3.77x | 1.001 |
| `gemm_nn_n1` | `cublasGemmEx`, operator stored by columns (`x @ W`), 1 column x 32 | 1.123 | 0.1337 | 8.40x | 1.030 |
| `gemm_nn_n16` | same, 16 columns x 4 | 0.1799 | 0.07374 | 2.44x | 0.984 |
| `nvfp4_n1` | `cublasLtMatmul` NVFP4 1024 x 4096, 1 column x 8 | 1.106 | 0.01714 | 64.53x | 1.001 |
| `nvfp4_n16` | same, 16 columns | 2.206 | 0.01148 | 192.16x | 1.000 |
| `mxfp8_n16` | `cublasLtMatmul` MXFP8 1024 x 4096, 16 columns | 2.545 | 0.01435 | 177.35x | 1.000 |
| `moe_tokens1` | moe_ergo cuBLAS, 1 token per expert (0021's shape) | 0.2224 | 0.2209 | 1.01x | 1.030 |
| `moe_tokens2` | same, 2 tokens per expert | 1.781 | 0.2738 | 6.50x | 0.953 |
| `moe_tokens4` | same, 4 | 1.757 | 0.3136 | 5.60x | 1.011 |
| `moe_tokens8` | same, 8 | 1.954 | 0.4424 | 4.42x | 1.006 |
| `moe_tokens16` | same, 16 | 2.322 | 0.675 | 3.44x | 0.994 |
| `linear_bias_decode` | PyTorch `nn.Linear` bf16 4096 with bias, decode (16 steps x 4 layers) | 2.371 | 0.2585 | 9.17x | 0.973 |
| `linear_bias_prefill128` | same, prefill of 128 rows | 0.7563 | 0.2505 | 3.02x | 0.993 |
| `linear_nobias_decode` | `nn.Linear` without bias, decode (0021's shape) | 0.2583 | 0.2571 | 1.00x | 0.991 |
| `linear_nobias_prefill128` | same, prefill of 128 rows | 0.4643 | 0.2579 | 1.80x | 0.995 |
| `linear_gelu_bias_prefill16` | `nn.Linear` + bias + GELU, 16 rows x 4 steps | 0.8667 | 0.1982 | 4.37x | 0.993 |
| `mini_A` decode | mini-Ergo (PyTorch), decode loop | 0.926 | 0.764 | 1.21x | 0.997 |
| `mini_A` prefill | mini-Ergo, prefill (exact path by the rule) | 1.191 | 1.212 | 0.98x | 0.997 |
| `mini_B` decode | mini-Ergo (PyTorch), decode loop | 3.182 | 2.233 | 1.42x | 1.007 |
| `mini_B` prefill | mini-Ergo, prefill (exact path by the rule) | 4.461 | 4.432 | 1.01x | 1.007 |
## Host GPU: weights resident on the card, cuBLAS products there (round 15, patch 0029)

Rig `i-0xxxxxxxxxxxxxxxx` (g5.4xlarge: A10G, EPYC 7R32 with AVX2 only, 16 vCPU, Linux 7.0), 5 alternating rounds, all runs under `taskset -c 0-15`, medians
(lowest to highest). Before = `r14-ergo-fold` in turbo, after = the same with 0029, turbo; "again" is before run a second time (A/A).

| workload | simple | turbo before | turbo before, again | turbo after | after / before |
| --- | ---: | ---: | ---: | ---: | ---: |
| mini-Ergo large (hidden 4096, 2.2 GiB bf16), decode tok/s | 1.849 | 1.879 (1.847 to 1.889) | 1.869 | 8.358 (8.271 to 8.407) | 4.45x |
| same, prefill tok/s, 32 tokens | 1.75 | 9.22 (9.18 to 9.25) | 9.19 | 10.35 (10.32 to 10.43) | 1.12x |
| same, prefill tok/s, 256 tokens | 8.34 | 41.16 (41.05 to 41.30) | 41.13 | 53.09 (52.88 to 53.76) | 1.29x |
| mini-Ergo A, decode tok/s | 8.214 | 9.065 (9.020 to 9.133) | 8.980 | 9.143 (9.013 to 9.195) | 1.01x (A/A spread) |
| mini-Ergo A, prefill tok/s | 24.80 | 25.09 (24.88 to 25.12) | 25.16 | 26.34 (26.33 to 26.49) | 1.05x |
| Ollama smollm2:135m, warm prefill tok/s | 30.17 | 42.93 (41.34 to 43.45) | 42.88 | 47.50 (45.78 to 48.90) | 1.11x |
| Ollama smollm2:135m, warm decode tok/s | 1.159 | 1.157 (1.153 to 1.170) | 1.140 | 1.144 (1.136 to 1.184) | 0.99x (A/A spread) |
| Ollama smollm2:135m, first prefill tok/s (fresh server) | 24.85 | 38.23 (36.37 to 38.80) | 38.45 | 36.06 (35.47 to 36.68) | 0.94x |
| Ollama smollm2:135m, first decode tok/s (fresh server, 2 tokens) | 1.151 | 1.157 (1.147 to 1.167) | 1.147 | 1.032 (1.020 to 1.039) | 0.89x |
| Ollama granite3.1-moe:1b (4-bit weights, no cuBLAS products), warm prefill tok/s | 7.46 | 7.79 (7.36 to 7.83) | 7.90 | 7.78 (7.63 to 8.13) | 1.00x |
| Ollama granite3.1-moe:1b, warm decode tok/s | 0.297 | 0.292 (0.277 to 0.303) | 0.300 | 0.298 (0.285 to 0.310) | 1.02x (A/A spread) |
| Ollama load s, smollm2 / granite | 4.37 / 21.74 | 4.37 / 22.42 | 4.36 / 22.47 | 4.87 / 23.55 | +0.5 s / +1.1 s |

The gain is the cuBLAS shim's half/bfloat16 products on the card with the weights left there; the program's own kernels stay in the simulator as before. The
decode gain is against an AVX2 host (patch 0021's matrix-vector path gives nothing on this CPU); not measured against an AVX-512 host. Ollama loses on the
first requests of a fresh server (the card's start and the first verdict of each kernel) and gains in prefill once warm. Results with products on the
card differ from the host path in the last bits; simple mode and turbo without a card keep their bits (`scripts/r15/prove_card.sh`: 140 files, 0 different).
Details, limits and what was not built: `turbo/docs/ergo-card.md`; raw data `docs/ergo-card-data/`.

## Host GPU: attention, MXFP4 experts and cuBLASLt sums on the card (round 17, patch 0034)

Rig `i-0xxxxxxxxxxxxxxxx` (g5.4xlarge: A10G, EPYC 7R32 with AVX2 only, 16 vCPU), 5 alternating rounds after a warm-up round, all runs under
`taskset -c 0-15`, medians (lowest to highest). One build (`r15-ergo-fold` + 0034): "host" is turbo with no card opened, "again" the same a second time
(A/A), "card29" is the card with 0034 switched off (`VGPU_HOST_GPU_OPS=0`), "cardops" the default.

| workload | simple | turbo host | host again | card29 | cardops | cardops / host |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| attention decode step (cuDNN SDPA, 6 window + 2 global layers), 4,096 keys, s | 5.771 | 0.3797 (0.3787 to 0.3828) | 0.3843 | 0.3832 | 0.0208 (0.0207 to 0.0208) | 18.3x |
| same, 32,768 keys, s | 52.18 | 0.6227 (0.6206 to 0.6236) | 0.6242 | 0.6218 | 0.0722 (0.0721 to 0.0723) | 8.6x |
| attention prefill, 32 rows, 4,096 keys, s | not run | 0.3019 (0.3004 to 0.3050) | 0.3006 | 0.3013 | 0.1929 (0.1911 to 0.1933) | 1.57x |
| MXFP4 decode kernel, `bench_fp4 gemv full 64`, s | 4.417 | 1.389 (1.386 to 1.391) | 1.393 | 1.465 | 0.155 (0.150 to 0.164) | 9.0x |
| MXFP4 experts of Ergo's sizes, 4 layers, s | 4.416 | 1.423 (1.409 to 1.433) | 1.425 | 1.418 | 0.1421 (0.1390 to 0.1478) | 10.0x |
| same, 16 layers, s | not run | 5.653 (5.608 to 5.684) | 5.637 | 5.657 | 0.1951 (0.1826 to 0.2036) | 29.0x |
| cuBLASLt bf16 linear + bias 4096x4096, 1 column, s | not run | 0.1888 (0.1823 to 0.1904) | 0.1836 | 0.1855 | 0.0561 (0.0554 to 0.0570) | 3.4x |
| cuBLASLt half X W + bias + GELU, 16 columns, s | not run | 0.2413 (0.2386 to 0.2416) | 0.2404 | 0.2418 | 0.1170 (0.1164 to 0.1178) | 2.1x |
| MXFP4 prefill kernel, `bench_fp4 gemm full` (not taken), s | not run | 0.056 (0.042 to 0.059) | 0.055 | 0.158 | 0.164 (0.155 to 0.173) | 0.34x (card29: 0.35x) |
| `moe_ergo impl=cublas`, 1 token, s | not run | 0.1305 (0.1295 to 0.1321) | 0.1300 | 0.3579 | 0.3576 (0.3553 to 0.3627) | 0.36x (card29: 0.36x) |
| mini-Ergo large, decode tok/s | not run | 6.087 (6.002 to 6.105) | 5.962 | 8.499 | 8.486 (8.409 to 8.559) | 1.39x (card29: 1.40x) |
| mini-Ergo large, prefill tok/s, 32 tokens | not run | 16.38 (16.30 to 16.39) | 16.32 | 10.44 | 10.45 (10.44 to 10.45) | 0.64x (card29: 0.64x) |

The first eight rows are 0034. The last four are unchanged by it (mini-Ergo does attention by hand and uses bf16 experts; `moe_ergo` uses cuBLAS products
or its own kernels) and show that on this fold the card as 0029 uses it loses to the host alone on three of them. The MXFP4 kernel on the card gives the
simulator's bits (a kernel is trusted after two launches that agreed byte for byte); attention and cuBLASLt sums differ from the host path in the last
bits; simple mode and turbo without a card keep their bits (`scripts/r17/prove_cardops.sh`: 140 files and 24 program runs, 0 different). Not measured:
an AVX-512 host, another card, real Ergo shards, a cache that grows per token, Ollama. Details and limits: `turbo/docs/ergo-cardops.md`; raw data
`docs/ergo-cardops-data/`.
## Host GPU on a bigger card and bigger models (round 17, part 6: measurement, and patch 0035)

Rig `i-0xxxxxxxxxxxxxxxx` (g6e.4xlarge: L40S 48 GB, EPYC 7R13 with AVX2 only, 16 vCPU, Linux 7.0), 5 alternating rounds, all runs under `taskset -c 0-15`,
medians (lowest to highest). The stacked tree `r15-ergo-fold` (0001 to 0029). "no 0029" = the stack without patch 0029 with the card visible ("again": the
A/A control); "no card" = the stacked tree with no card seen; "card" = the stacked tree with the card.

| workload | simple | turbo, no 0029 | again | turbo, no card | turbo, card | card / no card |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| mini-Ergo hidden 1024 (0.18 GiB bf16), decode tok/s | 16.06 | 16.82 (16.66 to 16.87) | 16.84 | 19.45 (19.28 to 19.73) | 16.65 (16.43 to 16.83) | 0.86x |
| mini-Ergo hidden 2048 (0.70 GiB), decode tok/s | 9.692 | 12.39 (12.35 to 12.52) | 12.39 | 13.84 (13.81 to 14.04) | 13.37 (13.14 to 13.52) | 0.97x |
| mini-Ergo hidden 4096 (2.2 GiB), decode tok/s | 2.427 | 7.333 (7.278 to 7.461) | 7.484 | 8.069 (8.040 to 8.162) | 10.80 (10.58 to 10.87) | 1.34x |
| same, 64 new tokens, decode tok/s | 2.457 | 8.111 (8.047 to 8.162) | 8.156 | 8.386 (8.302 to 8.501) | 11.97 (11.92 to 12.04) | 1.43x |
| mini-Ergo hidden 8192 (10.1 GiB), decode tok/s | 0.695 | 3.244 (3.221 to 3.275) | 3.210 | 3.286 (3.244 to 3.322) | 7.251 (7.238 to 7.277) | 2.21x |
| mini-Ergo hidden 8192, 6 layers (30.4 GiB), decode tok/s | 0.232 | 1.615 (1.593 to 1.623) | 1.607 | 1.610 (1.583 to 1.655) | 4.053 (4.016 to 4.067) | 2.52x |
| mini-Ergo hidden 4096, prefill tok/s, 32 tokens, fresh process | 3.60 | 14.08 (13.66 to 14.31) | 14.13 | 28.35 (27.62 to 28.41) | 14.40 (14.07 to 14.43) | 0.51x |
| same, 256 tokens | 13.51 | 58.74 (58.56 to 59.05) | 58.94 | 81.50 (81.20 to 81.87) | 75.00 (74.63 to 75.11) | 0.92x |
| Ollama smollm2:135m, warm prefill tok/s | 37.88 | 75.22 (74.75 to 75.57) | 75.09 | 75.44 (75.04 to 75.61) | 86.78 (84.87 to 87.44) | 1.15x |
| Ollama smollm2:135m, first decode tok/s (fresh server) | 1.458 | 1.731 (1.723 to 1.739) | 1.731 | 1.725 (1.706 to 1.753) | 1.548 (1.545 to 1.554) | 0.90x |
| Ollama smollm2:1.7b fp16 (3.4 GB), warm prefill tok/s, 3 rounds | 6.206 | 21.53 (21.51 to 21.58) | 21.47 | 20.95 (20.85 to 20.98) | 23.07 (23.05 to 23.11) | 1.10x |
| same, warm decode tok/s | 0.1077 | 0.1273 | 0.1273 | 0.1272 | 0.1277 | 1.00x |
| bf16 product 4096 x 1 x 4096, 8 operators in rotation, ms per call | - | 0.910 | - | 0.917 (0.912 to 0.927) | 0.230 (0.228 to 0.230) | 3.99x |
| bf16 product 4096 x 32 x 4096, same | - | 7.125 | - | 7.149 (7.135 to 7.204) | 0.712 (0.711 to 0.713) | 10.0x |

The card pays in decode from hidden 4096 up and more as the model grows; at hidden 2048 it is level and at 1024 it loses. Round 15's 4.45x on the A10G is
1.34x here because the stacked tree's host path is 4 times faster than the one 0029 was first measured against. A process that sees the card pays about
1.1 s on its first pass, with or without 0029. The host is AVX2 only; nothing was measured against an AVX-512 host. The cost rule's host rates are 10 to 300
times below what the stacked tree's host does (not re-fitted here). The cost of a visible card (8 to 13% of decode at small sizes, about 1.5 s per
process) is the host-GPU mode's own and is there without 0029; it was looked at, not removed (`turbo/docs/ergo-bigcard.md` section 9). On the 3.4 GB Ollama model
the largest products are refused by the card path (operands not inside one allocation).

Patch 0035 fixes a crash at start-up found in these runs (the host-GPU runtime's `setenv` on its start thread against `getenv` on the main thread):
4 of 150 fresh card runs died with SIGSEGV before it, 0 of 250 with it; speed unchanged (hidden 4096 decode 10.98 against 10.97 and 11.02 tok/s).
Details: `turbo/docs/ergo-bigcard.md`; raw data `docs/ergo-bigcard-data/`.

## Error bounds (enforced in CI)

How wrong turbo may be, per kernel. The bound of each case is compiled into `turbo/files/tools/turbo-error/cases_*.cpp`; `turbo_error --force-level all`
runs every case at every level the CPU has (AVX2, AVX-512, AVX512-BF16) and exits 1 when a sample is outside its bound or changes class
(a zero, an infinity or a NaN must stay one). The `turbo` workflow runs it through `scripts/turbo-error-report.py`, which also fails when a bound in the
code is not the one in this table (so a bound cannot be loosened quietly) or when nothing was checked, and writes the worst error of every case to the job summary.
Only the ulp column is compared with the code; the other terms are read from the code by hand.

For `sfu.lg2`, `sfu.sin`, `sfu.cos` and `sfu.tanh` the bound is "within the ulp bound, or an absolute error of at most 2^-21": near a zero of the function the
unit is not relative-accurate, and an error of 2^-22 on a result of 1e-9 is millions of ulp. So `turbo_error` prints two numbers: the worst ulp over the
samples whose error is above that floor (the number the ulp bound holds), and the worst absolute error over every sample.

An ulp is one unit in the last place of the result's format (f32: 2^-23 relative, f16: 2^-10, bf16: 2^-7). The reference is the exact engine's kernel
(what simple mode runs) unless stated. Inputs: every special-value class (zeros, subnormals, infinities, NaNs, powers of two and their neighbours,
extreme exponents, large trig arguments, f16 and bf16 ties, overflow edges) plus a seeded random spread (the summary prints the sample count of every case).

`sfu.fdiv`, how far the bound of 0 is checked. The unit test `turbo_sfu_fchk_fast_sequence_every_denominator_significand` runs, at both vector widths,
every one of the 2^23 significands of the denominator in two binades (1, and 2^100 where the kernel scales). The first run of it found one wrong
quotient per binade: 1 / (2 - 2^-23) was one ulp low with the AVX2 kernel (run 44514169232), the known exception of this method. `FCHK` now sends a
denominator whose significand is all ones to the slow path, so the bound stays 0. For each other significand it checks that the reciprocal the
fast sequence refines is the correctly rounded one, and four numerators against the correctly rounded quotient. A denominator whose refined reciprocal is
not the correctly rounded one gets all 2^23 numerator significands. The test fails on any wrong quotient. What is not swept is every numerator of the
other denominators (2^46 pairs): there the result rests on Markstein's theorem (a correctly rounded reciprocal, a fused remainder and one fused
correction give the correctly rounded quotient), which is quoted, not proved again here.

| case | kernel and reference | bound (ulp) | other terms of the bound |
| --- | --- | ---: | --- |
| `sfu.rcp` | `MUFU.RCP` against the card model of the exact engine | 3 | zero for a subnormal result allowed |
| `sfu.rsq` | `MUFU.RSQ`, same | 3 | zero for a subnormal result allowed |
| `sfu.sqrt` | `MUFU.SQRT`, same | 3 | zero for a subnormal result allowed |
| `sfu.ex2` | `MUFU.EX2`, same | 4 | zero for a subnormal result allowed |
| `sfu.lg2` | `MUFU.LG2`, same | 6 | or an absolute error of at most 2^-21; flush allowed |
| `sfu.sin` | `MUFU.SIN`, same | 6 | or an absolute error of at most 2^-21; flush allowed |
| `sfu.cos` | `MUFU.COS`, same | 6 | or an absolute error of at most 2^-21; flush allowed |
| `sfu.tanh` | `MUFU.TANH`, same | 160 | or an absolute error of at most 2^-21; flush allowed. The unit itself is about 2^-18 relative here |
| `half.hfma2` | packed f16 `HFMA2` against the exact kernel (one rounding) | 1 | f16 ulp; zero for the smallest subnormal allowed |
| `half.hadd2` | packed f16 `HADD2`, same kernel | 1 | as above |
| `half.hmul2` | packed f16 `HMUL2`, same kernel | 1 | as above |
| `bf16.hfma2` | packed bf16 `HFMA2.BF16` against the exact kernel | 1 | bf16 ulp; the sign of a zero must match |
| `bf16.f2fp_bf16` | `F2FP.PACK_AB` f32 to bf16 | 0 | bit exact; the sign of a zero must match |
| `bf16.f2fp_f16` | `F2FP.PACK_AB` f32 to f16 | 0 | bit exact; the sign of a zero must match |
| `bf16.f2f_bf16` | `F2F` f32 to bf16, round to nearest even | 0 | bit exact; the sign of a zero must match |
| `bf16.f2f_f16` | `F2F` f32 to f16, round to nearest even | 0 | bit exact; as above |
| `bf16.f2f_bf16_dir` | `F2F` f32 to bf16 in the three directed rounding modes, against the executor's rule | 0 | bit exact; as above |
| `bf16.f2f_f16_dir` | `F2F` f32 to f16, the same | 0 | bit exact; as above |
| `bf16.f2f_widen` | `F2F` f16 to f32, all 65536 halves | 0 | bit exact; as above |
| `sfu.fdiv` | the division idiom under turbo's `FCHK`, against the IEEE quotient | 0 | bit exact; the sign of a zero must match. Sampled here; `test_turbo_sfu.cpp` sweeps every one of the 2^23 denominator significands (below) |
| `amd.exp` | AMD `v_exp_f32` on the turbo `EX2` kernel, against simple mode (libm `exp2f`) | 4 | no floor and no flush: a lane whose result is a zero, an infinity or a NaN is computed by the exact kernel, so the class, the sign of a zero and those bits are simple mode's (`turbo/docs/turbo-amd.md`) |
| `amd.log` | AMD `v_log_f32` on the turbo `LG2` kernel, against simple mode (libm `log2f`) | 4 | as above |
| `amd.sin` | AMD `v_sin_f32` on the turbo `SIN` kernel, against simple mode (libm `sin` of the angle in a double) | 4 | as above; an angle above 256 turns is also the exact kernel's |
| `amd.cos` | AMD `v_cos_f32` on the turbo `COS` kernel, same | 4 | as above |
| `tensor.hmma_f16` | tensor sum, f16 operands, f32 accumulator, against the f64 sum | 18 | the unit is 2^-23 of the size of the terms (sum of abs(a b) plus abs(c)), not of the result: a sum that cancels has no ulp of its own |
| `tensor.hmma_bf16` | the same, bf16 operands | 18 | as above |
| `tensor.hmma_tf32` | the same, tf32 operands | 10 | as above |
| `tensor.hmma_f16_acc16` | tensor sum, f16 accumulator, operands of one sign, against the f16 of the f64 sum | 1 | f16 ulp |
| `tensor.hmma_bf16_acc16` | the same, bf16 operands | 1 | f16 ulp |
| `tensor.tile_f32` | tile sums of 8, 16 and 64 terms on general f32 data (1, 5, 8 and 16 rows), against the f64 sum | 66 | the unit is 2^-23 of the size of the terms |
| `tensor.tile_f32c` | the same, the `tile_f32c` kernel | 66 | as above |
| `gemm16.amx_f16` | the cuBLAS shims' f16 matrix product: the AMX tile product (`VGPU_TURBO_AMX=1`) where the level reaches AMX, else the AVX-512 / AVX2 `gemm_tn` it falls back to, against the f64 sum; an operand with an infinity or a NaN must be refused by the tile product | 2 | the unit is k 2^-23 sum \|a b\| (turbo_gemm16's bound 4 k 2^-24 sum \|a b\|) |
| `gemm16.amx_bf16` | the same, bf16 operands | 2 | as above |
| `gemm16.nn_rows` | `VGPU_TURBO_NN_ROWS`'s `gemm_nn` on 16 threads (rows shared out) against the same product on one thread | 0 | bit exact |
| `smoke.f32_to_f16` | the harness's own check: the conversion table entry, f32 to f16 | 0 | bit exact |
| `smoke.f16_to_f32` | the same, f16 to f32 | 0 | bit exact |

Measured in CI (run 44447183892, a trial of this step through the `turbo` workflow on a scratch branch; a shared burst runner, Sapphire Rapids, levels
`avx2`, `avx512`, `bf16` and the `amx` level of that date, which ran the AVX512-BF16 kernels and was removed in round 4; 100 case runs, all within bounds, no class error). Worst over the four levels:

| cases | bound (ulp) | worst ulp measured |
| --- | ---: | ---: |
| sfu.rcp, sfu.sqrt | 3 | 1 |
| sfu.rsq | 3 | 2 |
| sfu.ex2 | 4 | 2 |
| sfu.lg2 | 6 | 1 (above the absolute floor) |
| sfu.sin, sfu.cos | 6 | 0 above the floor: every error is under it; worst absolute error 3.6e-7 (2^-21.4) |
| sfu.tanh | 160 | 129 |
| half.hfma2 / half.hadd2, half.hmul2 | 1 | 1 / 0 |
| bf16.hfma2 | 1 | 1 |
| bf16.f2fp_*, bf16.f2f_*, smoke.* | 0 | 0 |
| tensor.hmma_f16, tensor.hmma_bf16 | 18 | 3.03, 3.04 |
| tensor.hmma_tf32 | 10 | 2.08 |
| tensor.hmma_f16_acc16, tensor.hmma_bf16_acc16 | 1 | 1 |
| tensor.tile_f32, tensor.tile_f32c | 66 | 5, 4.85 |

An earlier run on server2 (Zen 5, three levels, run 44433266432) gave the same ulp numbers. The tensor and tile bounds are far above what is measured: they are
the worst case of the summation order, not what these inputs reach. Every later run prints this table in its job summary.

What the bounds do not cover: the accepted differences (a) to (e) in `turbo/docs/turbo-cpu.md` (the generators do not reach (a) and (b); (c) is not compared),
host-GPU offload (its tolerances are its own tests'), and the error of a whole program, which is the sum of what its kernels do: the 19 `bench_turbo`
programs each hold their end result to a tolerance (see "What was measured"), and `bench-modes` prints the worst error over tolerance of every turbo run.

## PTX-only binaries: Ollama (round 15, patch 0028)

Ollama v0.21.0 (PTX-only `ggml-cuda`), `nvidia/a10g`, Sapphire Rapids rig, server pinned to 14 vCPUs, 5 runs of each variant in rotation with an A/A control; tokens/s, median.
Before = patches 0001 to 0023. Same text, log-probabilities and per-launch counters with and without the patch in each mode at one host thread. Method, profile, limits: `turbo/docs/ergo-ptx.md`; raw data `docs/ergo-ptx-data/`.

| Model, phase | simple, before | simple, after | turbo, before (and control) | turbo, patch 0028 (and control) | patch / no patch | turbo+patch / simple |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| granite3.1-moe:1b prefill (244 tokens) | 6.87 | 7.28 | 6.92 (7.14) | 11.59 (11.58) | 1.65x | 1.59x |
| granite3.1-moe:1b decode (16 tokens) | 0.291 | 0.313 | 0.278 (0.293) | 0.689 (0.687) | 2.41x | 2.20x |
| smollm2:135m prefill (181 tokens) | 26.8 | 26.3 | 42.6 (41.7) | 68.4 (68.3) | 1.62x | 2.60x |
| smollm2:135m decode (one token) | 1.249 | 1.244 | 1.251 (1.252) | 1.513 (1.512) | 1.21x | 1.22x |

What it is: turbo remembers whole-handle `cuMemMap` mappings in the per-thread look-up memory (llama.cpp allocates through the virtual-memory calls, and every access took the table
lock twice), spaces the host threads' launch counters apart, and pre-decodes `dp4a`, the 32-bit `mov.b32` pack and unpack and `cvt.f32.f16`. Granite decode's profile went from
46% memory / 45% PTX interpreter to 6% / 76%; what is left is the interpreter itself.

## Round 17, part ri (2026-12-06): PyTorch's pure copy kernels as host memory operations, patch 0033 (`turbo/docs/ergo-ri.md`)

Rig `i-0xxxxxxxxxxxxxxxx` (c7i.4xlarge, Xeon Platinum 8488C), PyTorch 2.14.1+cu130 on `nvidia/rtx5090`, `scripts/ergo-proxy/mini_ergo.py`, 5 alternating pairs
against `r15-ergo-fold` (patches 0001 to 0029), one host thread pinned to vCPU 2; medians, tokens/s. Turbo only: TensorIterator's same-dtype copy
(`repeat_interleave`, `expand().clone()`), the index gather `x[idx]` and `torch.cat`'s vectorized kernel are done on the host with the simulator's bytes
(the first two launches of every kernel are simulated and compared; all 5,274 such launches of the four configs compared equal with `VGPU_TURBO_COPY_VERIFY=all`).
The same hash before and after in every row; simple mode 0.985x to 1.012x over 16 rows (control: 1.001x simple decode, 0.998x turbo decode). Eight host
threads, ranges and prefill of every config: `turbo/docs/ergo-ri.md`.

| config | turbo decode, without 0033 | with 0033 | speed-up | turbo prefill | 8 threads, turbo decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| mini-Ergo A | 14.056 | 18.944 | 1.35x | 1.02x | 15.812 to 19.682, 1.25x |
| mini-Ergo B' | 4.310 | 7.049 | 1.64x | 1.03x | 5.914 to 7.195, 1.22x |
| larger (hidden 4096, bf16) | 5.296 | 6.441 | 1.22x | 1.03x | 5.742 to 6.445, 1.12x |
| A with a 512-token context | 4.114 | 7.429 | 1.81x | 1.03x | 8.182 to 10.121, 1.24x |
## Round 19, part torchmoe (2026-12-07): a PyTorch MoE expert loop's routing on the host (patch 0041) and turbo_gemm16 in place (patch 0042) (`turbo/docs/ergo-moe-route.md`)

Rig `i-0xxxxxxxxxxxxxxxx` (c7i.2xlarge, Xeon Platinum 8488C, 4 cores), PyTorch 2.14.1+cu130 on `nvidia/rtx5090`, `scripts/ergo-proxy/mini_ergo.py`, 5
alternating pairs against `r15-ergo-fold` 48eb98f2 (patches 0001 to 0035), one host thread pinned to vCPU 2; medians, tokens/s. Turbo only: `nonzero`'s
cub count, init and one-tile select and `write_indices`, and `index_add_`'s `tma_scatter_add_kernel` and elementwise `ReduceAdd` scatter, are worked out on
the host with the simulator's bytes (all 18,914 such launches of the four configs compared equal with `VGPU_TURBO_ROUTE_VERIFY=all`), and `turbo_gemm16`
reads its operators in place. The same hash before and after in every row; simple mode 0.967x to 1.034x over 16 rows (control: 1.002x simple decode,
1.009x turbo decode). Four host threads, ranges and the split between the two patches: `turbo/docs/ergo-moe-route.md`.

| config | turbo decode, before | after | speed-up | turbo prefill | 4 threads, turbo decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| mini-Ergo A | 16.912 | 22.164 | 1.31x | 1.14x | 16.754 to 22.985, 1.37x |
| mini-Ergo B' | 6.577 | 7.446 | 1.13x | 1.19x | 6.747 to 7.925, 1.17x |
| larger (hidden 4096, bf16) | 5.616 | 7.439 | 1.32x | 1.15x | 5.761 to 7.444, 1.29x |
| A with a 512-token context | 6.639 | 7.193 | 1.08x | 1.15x | 8.809 to 10.312, 1.17x |

## Host GPU: Ollama's own PTX kernels on the card (round 17, patch 0032)

Rig `i-0xxxxxxxxxxxxxxxx` (g5.4xlarge: A10G, EPYC 7R32 with AVX2 only, 16 vCPU, Linux 7.0), Ollama 0.21.0, 5 alternating rounds, each run a fresh server
under `taskset -c 0-15`, medians (lowest to highest). Before = `r15-ergo-fold` in turbo with the card (cuBLAS products there, every PTX kernel in the
simulator), after = the same with 0032; "again" is before run a second time (A/A); "no card" is before on a machine where the wrapper sees no card.
`turbo/docs/ergo-ocard.md` has the method, the text each variant gave and what is not tested.

| workload | simple | turbo, no card | turbo before | turbo before, again | turbo after | after / before | after / no card |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ollama granite3.1-moe:1b (4-bit weights), warm prefill tok/s (263 tokens) | 7.54 | 11.91 (11.71 to 12.11) | 11.80 (11.75 to 11.88) | 11.83 | 864.34 (854.12 to 891.83) | 73.2x | 72.6x |
| Ollama granite3.1-moe:1b, warm decode tok/s (8 tokens) | 0.307 | 0.663 (0.659 to 0.667) | 0.660 (0.656 to 0.666) | 0.663 | 15.392 (14.679 to 15.548) | 23.3x | 23.2x |
| Ollama granite3.1-moe:1b, first prefill tok/s (fresh server, 244 tokens) | 6.60 | 10.18 (9.99 to 10.21) | 9.53 (9.44 to 9.70) | 9.60 | 89.54 (88.82 to 90.44) | 9.39x | 8.80x |
| Ollama granite3.1-moe:1b, first decode tok/s (fresh server, 8 tokens) | 0.307 | 0.663 (0.659 to 0.669) | 0.650 (0.647 to 0.654) | 0.651 | 8.862 (8.798 to 8.952) | 13.6x | 13.4x |
| Ollama smollm2:135m (16-bit weights), warm prefill tok/s (200 tokens) | 30.47 | 62.58 (61.72 to 63.02) | 72.92 (72.56 to 73.90) | 73.83 | 295.33 (292.88 to 299.75) | 4.05x | 4.72x |
| Ollama smollm2:135m, warm decode tok/s (before: 2 tokens, after: 8) | 1.144 | 1.414 (1.405 to 1.418) | 1.412 (1.409 to 1.422) | 1.417 | 29.496 (28.784 to 29.785) | 20.9x | 20.9x |
| Ollama smollm2:135m, first prefill tok/s (fresh server, 181 tokens) | 25.11 | 55.94 (55.08 to 56.21) | 50.42 (49.97 to 50.57) | 50.56 | 90.88 (90.83 to 92.19) | 1.80x | 1.62x |
| Ollama smollm2:135m, first decode tok/s (fresh server) | 1.146 | 1.409 (1.406 to 1.417) | 1.225 (1.218 to 1.239) | 1.236 | 13.084 (12.871 to 13.199) | 10.7x | 9.28x |
| Ollama load s, smollm2 / granite | 4.47 / 21.66 | 3.10 / 14.64 | 4.42 / 17.24 | 4.42 / 17.28 | 3.93 / 5.67 | -0.49 s / -11.57 s | +0.83 s / -8.97 s |

What it is: the PTX the card is given reads the module's variables at the simulator's addresses and records its own stores in a map on the card, so a launch
makes only the chunks it wrote the card's; PTX kernels get an instruction count for the size policy, and a kernel follows one that left its result on the
card. Nearly every launch of both models then runs on the A10G (granite: all 6,015 of a logged run). The numbers are the real card's, not the simulator's
bits: granite's text is the text Ollama gives on the card with no simulator, in all 5 runs. With 0032 built and `VGPU_HOST_GPU_PTX_CARD=0` the numbers are the
before column's (`turbo/docs/ergo-ocard.md`, section 1); simple mode and card-less turbo keep their bits (140 files, 0 different). One "before, again" run of
smollm2 is left out: Ollama found no GPU in it and ran on its CPU back end. The
first time a machine ever loads the rewritten modules the driver compiles them: one smollm2 server with the driver's cache empty took 31.4 s to load
instead of 3.9 s.
## PTX kernels as host code: Ollama decode (round 17, patch 0031)

Same rig type, Ollama build, card and method as the section above (c7i.4xlarge, 14 vCPUs, 5 runs of each variant in rotation, A/A control); tokens/s, median (lowest to highest).
Before = patches 0001 to 0029 (`r15-ergo-fold`). Method, proofs, profile, limits: `turbo/docs/ergo-ptxjit.md`; raw data `docs/ergo-ptxjit-data/`.

| Model, phase | simple, before | simple, after | turbo, before (and control) | turbo, patch 0031 (and control) | patch / no patch | turbo+patch / simple |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| granite3.1-moe:1b prefill (244 tokens) | 7.94 | 7.86 | 13.19 (13.22) | 13.21 (13.25) | 1.00x | 1.68x |
| granite3.1-moe:1b decode (16 tokens) | 0.332 | 0.329 | 0.794 (0.791) | 4.15, 3.93 to 4.20 (4.16) | 5.24x | 12.6x |
| smollm2:latest (1.7B) prefill (180 tokens) | 4.31 | 4.18 | 6.48 (6.46) | 6.50 (6.50) | 1.00x | 1.56x |
| smollm2:latest (1.7B) decode (16 tokens) | 0.115 | 0.109 | 0.368 (0.369) | 3.87, 3.85 to 3.89 (3.85) | 10.5x | 35.6x |
| smollm2:135m prefill (181 tokens) | 32.7 | 31.2 | 80.2 (80.3) | 80.2 (80.2) | 1.00x | 2.57x |
| smollm2:135m decode (2 tokens) | 1.430 | 1.417 | 1.745 (1.748) | 1.748 (1.752) | 1.00x | 1.23x |

What it is: turbo runs llama.cpp's `mul_mat_vec_q` for Q8_0 weights (96% of a granite decode step's warp instructions) as host code instead of interpreting it, when the kernel's
fingerprint is the one of Ollama v0.21.0's `cuda_v13` build and no diagnostic that reads counters is on. Same result bytes as the interpreter: 4,368 launches of the two models run
both ways at 14 threads, none different; same text and log-probabilities at one thread; simple mode equal in text, log-probabilities and counters. A launch that is taken reports no
instruction or memory counters (with `VGPU_COUNTERS` or `vgpu ncu` the interpreter runs and the counters are as before). Prefill (`mul_mat_q`), F16 models (`mul_mat_vec_f`, smollm2:135m)
and other builds of the kernel get nothing. After the patch the interpreter is 51% of granite decode, 62% of its instructions in the two flash-attention kernels.

## Ergo decode attention and the small kernels on host threads (round 19, part 1, patch 0037)

Rig c7i.4xlarge (Sapphire Rapids, 16 vCPUs, AVX-512), `nvidia/b200`, turbo, `scripts/r19/ergo_synth.cu` (a 4-layer Ergo group, synthetic tensors of the real sizes),
decode step, seconds per group, median of 5 alternating pairs (range), A/A control a byte copy of before. Before = `r15-ergo-fold` (patches 0001 to 0035).
Method, proofs, stage tables, limits: `turbo/docs/ergo-attn.md`; raw data `docs/ergo-attn-data/`.

| threads (vCPUs) | context | before | control / before | with 0037 | speed-up | attention stage, before -> after |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 1 (2) | 512 | 0.4701 (0.4687 to 0.4744) | 1.014 | 0.4224 (0.4133 to 0.4232) | 1.11x | 0.0583 -> 0.0219 |
| 8 (0-7) | 512 | 0.1512 (0.1492 to 0.1519) | 0.988 | 0.0799 (0.0789 to 0.0811) | 1.89x | 0.0622 -> 0.0097 |
| 16 (0-15) | 512 | 0.1482 (0.1457 to 0.1508) | 0.989 | 0.0767 (0.0757 to 0.0775) | 1.93x | 0.0672 -> 0.0092 |
| 1 (2) | 32768 | 0.5307 (0.5263 to 0.5327) | 0.990 | 0.4831 (0.4778 to 0.4892) | 1.10x | 0.1171 -> 0.0887 |
| 8 (0-7) | 32768 | 0.1612 (0.1590 to 0.1630) | 0.998 | 0.1055 (0.1034 to 0.1085) | 1.53x | 0.0738 -> 0.0388 |
| 16 (0-15) | 32768 | 0.1596 (0.1555 to 0.1613) | 0.997 | 0.1035 (0.1018 to 0.1066) | 1.54x | 0.0741 -> 0.0388 |

What it is: a cuDNN attention under patch 0026's threshold (every local layer, and the global layer at short context) is computed with `run_sdpa`'s exact bits by
a threaded, vectorised host function instead of `run_sdpa`'s single-threaded vectors of doubles; the small kernels around the experts (RMS norms, q/k norm with
rotary, relu^2, combine) run as host code once the simulator's run of the same code and shape agreed, as patch 0030 does. Same output hashes as before in all 90 runs,
same as simple mode's on 17 cuDNN graphs, simple mode unchanged. `fp4_layer.cu` (expert stage alone): 0.0443 -> 0.0273 s at 16 threads (1.62x), 0.1565 -> 0.1362 at
one. The global layer at 32768 keeps patch 0026's single-precision path (0.033 s at 16 threads); synthetic tensors only, no real model run.
## Triton's mixed-precision PTX: Qwen4's fla kernels (round 19, patch 0043, `turbo/docs/triton-mixed.md`)

Not a turbo speed-up but a gap closed: the Hub's linear-attention kernels (`kernels-community/fla`) could not load before (`fma.rn.f32.bf16`), so the "before" column is
transformers' PyTorch code for the same ops on the simulated GPU. Qwen4-35B-A3B's shapes, g5.xlarge (EPYC 7R32), 4 threads on vCPUs 0-3, 5 alternating pairs, ms per call, median (range):

| op | torch, simple | torch, turbo | fla, simple | fla, turbo |
| --- | ---: | ---: | ---: | ---: |
| `chunk_gated_delta_rule`, 34 tokens | 143.2 (141.8 to 146.7) | 121.1 (119.4 to 122.9) | 309.0 (308.0 to 309.6) | 87.5 (87.1 to 88.3) |
| `fused_recurrent_gated_delta_rule`, 1 token | 55.5 (54.6 to 56.1) | 55.0 (54.3 to 56.2) | 17.4 (17.3 to 17.9) | 17.3 (17.2 to 17.5) |
| `rms_norm_gated`, 34 tokens | 25.2 (24.6 to 25.7) | 25.4 (25.1 to 25.7) | 7.1 (7.0 to 7.6) | 7.0 (6.9 to 7.5) |

The new instructions give the correctly rounded result in both modes (5.2 million cases against a reference rounded to odd); fla in turbo equals fla in simple except the chunked rule's
tensor-core sums (`VGPU_TC_EXACT=1` gives simple's bits). A/A control within 0.1%.

## PTX kernels as host code: Ollama prefill (round 19, patch 0040)

c7i.2xlarge (8 vCPUs, Xeon Platinum 8488C), Ollama v0.21.0 `cuda_v13`, `nvidia/a10g`, server started by `vgpu-enterprise` with its defaults (`VGPU_MEMO=1`), pinned to vCPUs 0-7,
`VGPU_THREADS=8`; 5 runs of each variant in rotation, A/A control; tokens/s, median (lowest to highest). Before = `r15-ergo-fold` at `48eb98f2` (patches 0001 to 0035).
Method, proofs, profiles, limits: `turbo/docs/ergo-ptxpre.md`; raw data `docs/ergo-ptxpre-data/`.

| Model, phase | simple, before | simple, after | turbo, before (and control) | turbo, patch 0040 (and control) | patch / no patch | turbo+patch / simple |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| granite3.1-moe:1b prefill (244 tokens) | 4.24 | 4.56 | 6.90 (6.95) | 39.9, 39.7 to 42.6 (40.2) | 5.76x | 8.75x |
| granite3.1-moe:1b decode (16 tokens) | 0.175 | 0.197 | 0.432 (0.432) | 0.439 (0.448) | 1.02x | 2.23x |
| smollm2:latest (1.7B) prefill (180 tokens) | 2.24 | 2.26 | 3.36 (3.44) | 23.4, 22.9 to 23.7 (23.4) | 6.89x | 10.38x |
| smollm2:latest (1.7B) decode (16 tokens) | 0.063 | 0.063 | 0.194 (0.194) | 0.198 (0.198) | 1.02x | 3.12x |
| smollm2:135m prefill (181 tokens) | 18.66 | 19.47 | 42.6 (42.6) | 54.4, 53.7 to 54.5 (54.2) | 1.28x | 2.79x |
| smollm2:135m decode (2 tokens) | 0.757 | 0.771 | 0.948 (0.954) | 0.961 (0.961) | 1.01x | 1.25x |

What it is: turbo runs llama.cpp's prefill kernels as host code instead of interpreting them, when the kernel's fingerprint is the one of Ollama v0.21.0's `cuda_v13` build and no
diagnostic that reads counters is on: `mul_mat_q` for Q8_0 at every `mmq_x` with its stream-k fixup (VNNI int8 dot products, the kernel's float order), `quantize_mmq_q8_1`,
`k_bin_bcast` mul/add, `rms_norm_f32`, `scale_f32` and the f16/f32 conversions. Same result bytes as the interpreter: 17,500 launches of the three models run both ways at 8 threads,
none different. Under the wrapper's `VGPU_MEMO` it still runs when the memory is virtual-memory mapped (the cache records nothing there); 0031's decode kernel stays off under
`VGPU_MEMO` in both trees, so decode is the interpreter's. Switches `VGPU_TURBO_PTX_PREFILL=0` (all of 0040) and `VGPU_TURBO_PTX_PREFILL_ELEM=0` (element-wise only): with the first
the patched tree runs at the base tree's speed (7.08, 3.48, 42.9), with the second at 32.4, 21.3 and 42.7.
