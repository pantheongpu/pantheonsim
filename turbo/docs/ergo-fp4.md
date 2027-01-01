# MXFP4 dequantise-and-multiply in turbo (round 13, patch 0023)

Why: Ergo's weights are MXFP4 (E2M1 values, one E8M0 power-of-two scale per block of 32; `turbo/docs/ergo-proxy.md`, section 4, listed the dequantising GEMM as "not tested").
A decode step of such a model is a GEMV per weight matrix, and the weights are unpacked by an instruction, not by arithmetic the CPU turbo kernels already cover.
This page measures a hand-written dequantising GEMV and GEMM shaped like that, finds where the simulator spends its time, and adds a fast path. Patch `turbo/patches/0023-fp4-unpack.patch`,
header `turbo/files/include/vgpu/exec/fp4_turbo.hpp`, test `turbo/files/tests/unit/test_turbo_fp4.cpp`, programs `turbo/files/tools/bench/kernels/bench_fp4.cu`.
Raw data: `docs/ergo-fp4-data/`.

**Result in one line: the fast path gives the same bits as the exact engine, makes the decode GEMV's kernel loop 3.3x faster in turbo (SASS; 1.6x for PTX-only binaries),
and the prefill GEMM's 1.7x on top of the tensor path turbo already had (13x against simple mode, 8x before the patch).** What it does not do: make Ergo fast. See "Limits".

## The programs

`bench_fp4 gemv|gemm|unpack [quick|full [reps]]`, built `nvcc -arch=sm_120a` (the Blackwell consumer profile `nvidia/rtx5090`; also run on `nvidia/b200` with an `sm_100a` build). Each prints
`PASS` only inside an error bound, and `checksum=` (FNV-1a of the output bytes copied back), so two modes or two builds can be compared bit for bit.

| | decode, `gemv` | prefill, `gemm` |
| --- | --- | --- |
| Shape | 1 token: y[4096] = W[4096 x 8192] x x[8192] (Ergo's hidden size, an expert-ff-sized output), 4 launches | 128 tokens: Y[128 x 1024] = X[128 x 4096] W^T, 1 launch |
| Kernel | one warp per output row; a lane reads one 16-byte block (32 weights) and its scale, `cvt.rn.f16x2.e2m1x2` per byte, f32 multiply by the bf16 activations, block sum scaled by 2^(s-127) | a block dequantises a 64 x 64 weight tile to bf16 in shared memory (exact: two significant bits) and four warps multiply it with `wmma` bf16 against a 32 x 64 activation tile |
| SASS per 32 weights per lane | 16 `F2FP.F16.E2M1.UNPACK_B`, 32 `HADD2.F32` (half to float), 33 `FFMA`, 30 `LOP3`, 25 `SHF` ... about 1,250 warp instructions per row | `F2FP.E2M1.UNPACK_B` + `F2FP.BF16.F32.PACK_AB` + 16 `HMMA.16816.F32.BF16` per tile step |
| Check | host double reference of the same dequantisation; error bound K x 2^-23 x sum of |terms|; worst measured 8.5e-6 of the bound | same; worst 1.7e-4 (turbo), 3.2e-4 (simple) of the bound |

`unpack` sends every one of the 256 byte values through the conversion at all four byte positions of a register and compares with the format (32,768 values, exact comparison).

## Setup

AWS c7i.2xlarge, Xeon Platinum 8488C (Sapphire Rapids, AVX-512, VNNI, BF16, FP16, AMX), 8 vCPU = 4 cores x 2 threads, kernel 7.0.0-1018-aws, nothing else running.
Engine: origin/main `2a3f1617` of this repository with the turbo patches 0001-0018, built with `scripts/ci-build-engine.sh` in the CI toolchain image (nvcc 13.0, g++ 13.3,
Release, `-DVGPU_LTO=OFF`). "With the patch" is the same tree plus 0023 (incremental build in the same image). Every run: one process, `VGPU_THREADS=1`, `taskset -c 2` (its sibling vCPU 6 idle), `VGPU_QUIET=1`,
`VGPU_GPU=nvidia/rtx5090`, no other `VGPU_` variable; CPU time is user + system from `wait4` and "kernel s" is the program's own wall time around its launches and the synchronise
(the host reference and set-up are outside it). Method: `turbo/tools/ab-builds.py`, 5 rounds, every build once per program per round in a rotating order, median and range over the rounds.
A control (the same build copied to another directory, run as a third build) is in every table; it differs from the base by at most 0.3%, so a difference above about 1% is believable.

## Baseline: simple against turbo, without the patch

Turbo does nothing for the decode GEMV: the conversion that dominates it is not one of the instructions CPU turbo has a kernel for.

| Program (kernel loop, median of 5 pairs) | simple | turbo, no patch | turbo / simple |
| --- | ---: | ---: | ---: |
| `gemv` decode, 4 launches (SASS) | 1.937 s | 1.933 s | 1.00 |
| `gemm` prefill (SASS) | 2.783 s | 0.362 s | 0.130 (7.7x faster: the tensor sums) |
| `gemv`, PTX-only binary, 2 launches | 1.658 s | 1.664 s | 1.00 |
| `gemm`, PTX-only binary, quick size | 0.914 s | 0.314 s | 0.343 |

Profile of the decode GEMV in turbo (`perf record`, `docs/ergo-fp4-data/perf_before.txt`): `exec_float` 29.7%, `double_to_f16` 14.2%, `mx_float_value` 6.2% (+1.8% PLT), `double_to_narrow` 5.7%, `f16_bits` PLT 1.8%:
about 59% of the process is the E2M1 unpack, done lane by lane through doubles. The tier statistics (`VGPU_TIER_STATS=1`) show it is also the one form the pre-decoded tier hands to the interpreter in the middle of a straight run
(`F2FP.F16.E2M1.UNPACK_B=65536` of 640,512 instructions in the quick run). The prefill GEMM has the same unpack in its tile loop (about 32% of its turbo profile, `perf_gemm_before.txt`).

## The patch

A byte holds two E2M1 values, so the whole conversion is a table of 256 entries per output form (f16 or bf16, with or without `.RELU`). `fp4_turbo.hpp` builds the table once from the exact path's own
functions (`mx_float_value`, `f16_bits`, `bf16_bits`) and a warp's conversion becomes 32 table reads. Four hunks use it, all behind the turbo gate (`VGPU_ENTERPRISE_MODE=turbo`; simple mode takes the old path):

1. `Runner::fast_float`, `F2FP`: the `UNPACK_B` E2M1 form (`ins.f[5] == 4 && ins.f[4] == 14`), both halves of the register source, the `.H1` shift, `.RELU`, f16 and bf16 results.
2. `tier.cpp`, `F2FP`: the same form is accepted by the tier as `Form::FltInterp` (the interpreter's code run from the tier), so it no longer ends the straight run it sits in. Worth 2% in the decode GEMV.
3. `interpreter.cpp`, `OpCvtFp8`: the PTX interpreter's `cvt.rn.f16x2.e2m1x2` / `bf16x2` (no scale operand) through the same table, for binaries that carry PTX only (what PyTorch's wheels ship as a fallback).
4. The includes (`exec.cpp`, `tier.cpp`, `interpreter.cpp`).

Tried and dropped: a shortcut for `HADD2.F32 Rd, -RZ, Rs.H0_H0` (the half to float widening, 32 of the ~1,250 instructions) that skips the packing of its two sources and the double sum. It gave the same bits and was **slower**
(0.639 s to 0.707 s for the decode kernel loop, five pairs, a clear difference). The general code is already close to what the widening kernel costs. Not in the patch.

## Result: with and without the patch (5 pairs, pinned vCPU, control pass)

Kernel-loop seconds (median; full tables with ranges and CPU seconds in `docs/ergo-fp4-data/ab2_*.txt` and `ab3_modes.txt`):

| Program | simple | turbo, no patch | turbo, patch 0023 | patch / no patch | turbo+patch / simple | control / base |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gemv` decode (SASS), 4 launches | 1.937 | 1.933 | 0.593 | **0.306 (3.3x)** | 0.306 (3.3x) | 1.001 |
| `gemm` prefill (SASS) | 2.783 | 0.362 | 0.209 | **0.576 (1.7x)** | 0.075 (13.3x) | 1.003 |
| `gemv` decode, PTX-only binary, 2 launches | 1.658 | 1.664 | 1.021 | **0.616 (1.6x)** | 0.616 (1.6x) | 1.002 |
| `gemm` prefill, PTX-only binary (quick) | 0.914 | 0.314 | 0.275 | **0.872 (1.15x)** | 0.301 (3.3x) | 1.000 |

Whole process (includes the program's host reference and set-up, 0.37 s for `gemv`, 0.10 s for `gemm`): `gemv` 2.306 s turbo base, 0.967 s patched (0.418); `gemm` 0.467 s and 0.313 s (0.671).
Simple mode with the patch is unchanged (`simple_patched / simple_base` 0.996 to 1.003 in every row, the gate keeps it on the old path).

Other whole-program checks of the decode kernel on a B200 profile (`sm_100a` build, `VGPU_GPU=nvidia/b200`, turbo, one run each, not paired): `gemv` 0.459 s to 0.125 s (3.7x), `gemm` quick 0.087 s to 0.049 s; checksums equal.

Rate: the decode kernel loop does 33.5 M weights per launch; unpatched turbo 69 M weights per second, patched 226 M weights per second (warp instructions per second 10.6 M to 34.6 M; one pinned vCPU).

What the patched decode loop spends its time on now (`docs/ergo-fp4-data/perf_after.txt`): `fast_float` 17.9% + its operand lambda 11.2% (the unpack table, and the `HADD2.F32` widening, which the tier hands to it),
`exec_int` lambda 11.3% (the loop's `IADD.64` pointer bumps, which the tier does not take), the program's own host reference 11%, global loads 7.5%, `ffma_k` 3.7%. No one item is above 18%.

## Same bits

By construction the table holds the values the exact path computes (it is filled by the exact path's functions), and a unit test checks them independently:

* `test_turbo_fp4` (CI, `turbo` workflow, runs in simple and turbo mode): all 4 x 256 table entries against binary16 and bfloat16 encodings of 0, 0.5, 1, 1.5, 2, 3, 4, 6 written out by hand, with the `.RELU` rule (a negative value
  becomes +0; -0 stays -0); the warp function on random registers at both shifts. 3 of 3 pass in both modes on the rig.
* `bench_fp4 unpack`: all 256 bytes at four positions through the real SASS conversion, against the format: 0 of 32,768 differ, both builds, both modes; the checksum is the same in all four runs (`623515d09d532d83`).
* `scripts/r6prove/prove-fp4.sh` (new, same idea as `prove.sh`: output hash and VGPU_COUNTERS per program and mode), build A (no patch) against B (patch), SASS binary and PTX-only binary, simple and turbo, five programs each:
  **no difference** in any output hash or any counter (`docs/ergo-fp4-data/proof`, `proofp`). The patch changes no instruction count (turbo `FCHK` is the one place where turbo's counters differ from simple's; not involved here).
* `scripts/r6prove/prove.sh` with `KERNELS_ONLY=1` (the 19 `bench_turbo` kernels, simple and turbo, hash of the copied-back data and counters), build A against B: 0 differences in 76 files (`docs/ergo-fp4-data/kernels19`).
* The gemv checksum is the same in simple and in turbo (150821ad226ef9fa), with and without the patch. The gemm checksum differs between simple and turbo (`1c3d01cc774b7b82` against `3b0987457b22ad07`): that is turbo's
  tensor sum (patch 0004, documented, "Known turbo differences" in `turbo/docs/turbo-cpu.md`), not the patch: it is the same with and without it, and the error is 1.7e-4 of the bound against 3.2e-4 in simple.
* `VGPU_TURBO_CPU_LEVEL=avx2`: same decode checksum (the table is not an instruction-set choice).

No new entry for the "Known turbo differences" list: this change makes none. It is a turbo-only path because turbo is where this repository puts engine speed-ups that the public simple mode does not carry,
not because its bits differ.

## Limits

* **This is one conversion, not Ergo.** The rate above is a floor for one thing: one pinned vCPU, the MXFP4 GEMV only. 55 B active parameters at 226 M weights per second is 243 s per token for those matrix products alone
  (against 794 s before the patch), before attention, routing, the 64 layers' other kernels, memory beyond this host's 15 GB, or any multi-thread scaling (not measured here). It makes the earlier ~400 s per token
  estimate of `turbo/docs/ergo-proxy.md` look about right in order of magnitude, not better.
* **Only the hand-written conversion path is faster.** Libraries do not unpack with `F2FP`: cuBLASLt's block-scaled matmul and CUTLASS use the block-scaled tensor instructions (`OMMA`/`QMMA`, `mma.kind::mxf4`), which run the
  engine's own mma code (`engine/nvidia/docs/blackwell.md`). A turbo path for those is a different item and was not built or measured. The MXFP4 dequantise-then-bf16-GEMM kernels of inference engines (llama.cpp's MXFP4 path, TensorRT-LLM) do use a conversion like this one, but they were not run.
* **No VNNI.** The task suggested AVX2/AVX-512 VNNI. VNNI (`vpdpbusd`) is int8 x int8; this kernel's activations are bf16 and its accumulator f32, and a warp's unpack is 32 table reads, not a dot product. A W4A8 scheme (int8
  activations) would fit VNNI; Ergo as described does not use one, and nothing was built or measured for it. A vector table (`vpermb`) in place of the 32 scalar reads was also not tried: the conversion is no longer the largest item.
* **What is left in the decode loop is the generic per-instruction cost** (about 29 ns per warp instruction at one thread), not a conversion. A faster `IADD.64` in the tier and a native `HADD2.F32` form would be generic
  engine changes in the shared tier files; they are left to whoever owns them (the three round-13 workstreams edit the same files, so they would conflict).
* The `.H1` source shift and `.RELU` forms of the SASS conversion are held by the unit test and the code path is the same function, but the compiler never emitted them in these programs, so no whole program exercises them.
* Not measured: `VGPU_THREADS` above 1, a card in the loop (host-GPU offload), other CPUs (Zen 5: nothing in the patch depends on the instruction set), sizes beyond the two shapes, K that is not a multiple of 64.
* Different `HADD2`/`FFMA`/`LOP3` mixes (a kernel that scales with `HMUL2` before the dot, as some do) were not tried: the hand-written kernel here scales the block sum in f32.

## Reproduce

```
nvcc -std=c++17 -O2 -arch=sm_120a -cudart shared -Xcompiler -ffp-contract=off turbo/files/tools/bench/kernels/bench_fp4.cu -o bin/bench_fp4        # -gencode arch=compute_120a,code=compute_120a for the PTX-only binary
scripts/ci-build-engine.sh <image> engine.tar.gz 8        # build A; build B is the same tree built again with 0023 in turbo/patches (cmake applies it)
python3 -I turbo/tools/ab-builds.py --pairs 5 --cpu 2 --prog "gemv=bin/bench_fp4 gemv full" --prog "gemm=bin/bench_fp4 gemm full" \
    simple_base=A/shim:simple turbo_base=A/shim:turbo turbo_patched=B/shim:turbo simple_patched=B/shim:simple
scripts/r6prove/prove-fp4.sh bin/bench_fp4 A/shim proof A 2; scripts/r6prove/prove-fp4.sh bin/bench_fp4 B/shim proof B 2; diff -r proof/A proof/B
```
