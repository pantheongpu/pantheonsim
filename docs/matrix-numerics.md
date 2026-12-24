# Matrix instruction numerics: what is measured, what is published, what is not known

A tensor core or matrix core does not add its products the way `acc += a * b` does, and no two generations do it the same way.
This page says, for every profile, which sum the simulator makes for the floating-point matrix instructions and what that rests
on. Three words are used strictly:

- **measured**: a card of ours ran a program and the simulator reproduces its bits. The card, driver, toolkit and date are given.
- **published**: a paper gives a bit-level model or a feature; no card of ours has checked it.
- **unmeasured**: neither. The simulator then keeps a plain sum that no card is known to make.

Nothing here is a timing model. Integer forms (IMMA, the int8 MFMA forms) are exact wrapping sums everywhere and are not discussed.

## The NVIDIA rule

Every f16, bf16 and tf32 tensor-core form measured so far is one rule with two numbers (`include/vgpu/exec/tc_ampere.hpp`):

- K is cut into chunks of `L` products, in order. A chunk is its exact products and the accumulator, summed in one step: every
  term is aligned to the largest of their frame positions `top` and cut toward zero at `2^(top - G)`, the cut terms are added
  exactly, and the sum is cut toward zero to an f32 (24 significant bits), or rounded to nearest even to f16 when the accumulator
  is f16. The result is the next chunk's accumulator.
- A product's frame position is `exp(a) + exp(b) + 1`, exponents clamped at the format's smallest normal one. The accumulator's
  is its leading bit + 1; a subnormal accumulator counts at the smallest normal exponent of its format. Zero terms take no part,
  except that a chunk starting from a zero accumulator has a floor on `top` (`-106 - G` for an f32 result, `6 - G` for an f16 one).
- An f32 result below 2^-126 is cut onto the subnormal grid. A zero result is +0 whatever the signs. Infinities and NaNs are IEEE
  on exact products, the NaN canonical (0x7fffffff).

| Model (`tc86::SumModel`) | `L` f16, bf16 | `L` tf32 | `G` | In the published models' terms |
|---|---|---|---|---|
| `Ampere` | 8 | 4 | 25 | block 8 / 4, 24 fraction bits, floors -132 / -20 |
| `Hopper` | 16 | 8 (an m16n8k4 is one chunk; a wmma 16x16x8 fragment compiles to two m16n8k4, so chunks of 4) | 26 | block 16 / 8, 25 fraction bits, floors -133 / -21 |
| `Sequential` | 1 | 1 | - | `acc += a * b` in f32, round to nearest even. Not a card's sum. |

Which model a device takes is written in its profile, `numerics.tensor_sum` in `nvidia/profiles/<name>.yaml`, with the numbers of
the model beside it and the class of evidence it rests on (`provenance:`, `evidence:`): **the profile fields are the source of
truth**, and the table below is a summary of them ([nvidia/docs/profiles.md](../nvidia/docs/profiles.md), "Numerics and
provenance", has the schema). `tc86::device_sum_model(profile)` reads the field; the engines ask it and compare no sm number and
no compute capability. (Until the profiles carried it, `tc86::device_sum_model(compute capability)` was the one table from a
device to its model; `test_exec3` keeps that table and holds every profile to it, so the move changed no result.) The device
chooses, not the architecture a cubin was built for (an H100 gives its own bits for sm_75, sm_80, sm_86, sm_89
and sm_90 builds of the same program, and an RTX 3060 its own for sm_75 and sm_80 builds).

## The FP8 forms (`mma.sync` with e4m3 or e5m2 operands)

Until 2026-11-18 these took the sequential f32 sum on every device but sm_120. Recorded vectors (Khattak and Mikaitis, arXiv 2512.07004: 5,000
a file for an RTX 1000 Ada, an L40S, an H100, an H200 and a B200) show three different things, and all three are reproduced bit for bit by both
engines now ([numerics/fp8-vectors.md](numerics/fp8-vectors.md): the files, the fit, the SASS). **The `ada`, `via_f16` and `wgmma` rules are `inferred`
(vectors others recorded); the `sm120` rule is `measured` on the RTX PRO 6000 Blackwell Server Edition, where we recorded 20,000 vectors on 2026-12-08.** Profile key `numerics.tensor_sum_fp8`; `VGPU_TC_EXACT=0` gives the sequential sum back.

| `tensor_sum_fp8` | Devices | What it is | Evidence |
|---|---|---|---|
| `ada` | sm_89: l4, l40, l40s, rtx4080, rtx4090, rtx6000-ada | chunks of 16 products, terms cut toward zero 13 bits below the largest (`grid 14` in the f16 rule's terms), an f32 result cut to 13 fraction bits (an f16 one rounded to nearest even); numbers in the profile | 30,000 of 30,000 recorded Ada and L40S vectors; MMA-Sim's Ada rule |
| `via_f16` | sm_90 and sm_100: the h100, h200 and gh200 profiles, b200, gb200 | ptxas converts to f16 and issues two f16 `HMMA.16816` that start from zero, K split by bit 1 of the index; C is added afterwards by `FADD` (`HADD2` for f16). The device's own f16 rule (`tensor_sum`, Hopper numbers) sums each `HMMA` | 40,000 of 40,000 recorded H100 (f16 accumulator), H200 (f16) and B200 (f32 and f16) vectors; the SASS of both cubins |
| `sm120` | sm_120 (compute capability 12.0): rtx-pro-6000-server (**measured**), rtx-pro-6000, rtx-pro-6000-max-q, rtx-pro-4500, rtx5090 (inferred from the server edition) | one chunk of 32 products and C, each term cut toward zero 25 bits below the largest (`grid 26`), an f32 result cut toward zero (23 bits, `out_bits 23`), an f16 result rounded to nearest even. Plain e4m3 / e5m2 only: the FP4, FP6, mixed and block-scaled forms keep the exact sum cut toward zero (`mma_narrow_sum`, below) | 20,000 of 20,000 vectors recorded on an RTX PRO 6000 Blackwell Server Edition, 2026-12-08 (5,000 each: e4m3, e5m2, f32 and f16 accumulator; [numerics/fp8-vectors.md](numerics/fp8-vectors.md)) |
| (absent: sequential) | b300, vr200, thor: unknown; gb10 (12.1): the narrow-float sum, unknown | | |

The H100 and H200 f32-accumulator files were recorded through `wgmma` and are not `mma.sync` results; a rule fits all 20,000 of them (one chunk of 32, cut
13 bits down, result cut to 13 bits) and is the `wgmma` FP8 rule since 2026-11-19 (profile key `numerics.tensor_sum_wgmma_fp8: hopper`, `inferred`; dense forms; numerics/fp8-vectors.md). The SASS engine runs a cubin as built, so it
had the right chain on sm_90 and sm_100 already; the PTX interpreter had the sequential sum and disagreed with it on a third of the vectors.

## NVIDIA profiles

| Compute capability | Profiles | f16 / bf16 / tf32 sum | Status | Evidence |
|---|---|---|---|---|
| 7.5 (Turing) | t4, rtx2080ti | `Ampere` (f16 only: a Turing card has no bf16 or tf32 form) | measured | Tesla T4 |
| 8.0 (GA100) | a100, a100-80gb-pcie, a100-sxm4-40gb, a30 | `Ampere` | measured | A100-SXM4-40GB |
| 8.6 (GA10x) | rtx3060, rtx3070, rtx3080ti, rtx3090, a10, a10g, a40, rtx-a5000, rtx-a6000 | `Ampere` | measured | RTX 3060, A10G, RTX 3080 Ti |
| 8.9 (Ada) | l4, l40, l40s, rtx4080, rtx4090, rtx6000-ada | `Ampere` | measured | L4, L40S |
| 9.0 (Hopper) | h100, h100-pcie, h100-nvl, h200, h200-nvl, gh200-480gb | `Hopper` | measured | H100 PCIe |
| 10.0 (Blackwell) | b200, gb200 | `Hopper` by default (since 2026-11-16; before: `Sequential`) | **measured on b200** (a B200 of ours, RunPod, driver 595.112.07, nvcc 13.0.48, 2026-12-17: the Hopper rule, chunk 16 (tf32 8), grid 26, cut toward zero, 2,097,152 of 2,097,152 results for each of wmma f16 to f32, f16 to f16, bf16 to f32, tf32 to f32; `nvidia/tests/data/card/b200/fttn/fit.txt`); inferred on gb200 (not run) | before the run: Khattak-Mikaitis's 20,000 B200 vectors (0 mismatches with `Hopper`, 8,020 with `Sequential`) and MMA-Sim; now also the six corners (S1 f16 0x0001, S2 bf16 0x00000042, R3 0x00411fcc: the Hopper model's, not the published Ampere ones) |
| 12.0 (Blackwell) | rtx5090, rtx-pro-4500, rtx-pro-6000, rtx-pro-6000-server, rtx-pro-6000-max-q | `Hopper` by default (since 2026-11-17; before: `Sequential`, with `Hopper` opt-in) | measured on rtx-pro-6000-server (RTX PRO 6000 Blackwell Server Edition) and rtx5090 (Vast, 2026-12-17: `Hopper` rule 8,388,608 of 8,388,608, corners the `Hopper` model's, probes the H100's lines); inferred on the other three | both probes print the H100's lines, FTTN width 16 and 191.875, the six corners and 8,388,608 of 8,388,608 dump results are the `Hopper` rule's; MMA-Sim gives RTX PRO 6000 Blackwell the same numbers |
| 10.3, 10.7, 11.0, 12.1, 8.7 | b300, vr200, thor, gb10 | `Sequential` | unmeasured | no source covers them |
| 7.0 (Volta) | v100 | `Volta` (f16 only: a Volta card has no bf16 or tf32 form; chunks of 4, grid 24) | measured (profile `nvidia/v100`, 2026-12-08) | block 4, no extra bit (`G` 24). A Tesla V100-SXM2-32GB (AWS p3dn.24xlarge, nvcc 12.3) reproduces 4,194,304 of 4,194,304 wmma f16 results (both accumulators) with `chunk=4,grid=24,trunc,rz`; the `Ampere` rule (chunk 8, grid 25) reproduces 4,193,628 and the `Hopper` rule 4,193,134. The profile `nvidia/v100` (new 2026-12-08, `verified: false`: only the sum was run) carries it as `TensorSum::Volta` (`kVoltaSumRule`, the rule `numerics.tensor_sum_m8n8k4: volta` already used); the engines' general form runs it, and the C++ form has not yet been run against the card's dump (no CUDA 13 build of sm_70, and the 4 M results are not in the repository: `tools/fttn/tc_dump_check.cpp <dir> volta` does it where the dump is), only the Python fit that produced the table. cuBLAS on a V100 is **not** measured, so the library shims keep the host sum. **The t4 and rtx2080ti profiles' `Ampere` rule is not the V100's** (they are Turing, whose own card, a T4, was run, so this is a difference between generations, not a fault in either): their `Ampere` wmma f16 rule is not the V100's (3 of 56 `simd_lane_forms` lines differ from `simd_lane_forms.t4.txt`: `wmma_f16_f32acc random`, `wmma_f16_f16acc random`, `wmma_f16_f16acc edges`; vectors in `nvidia/tests/data/card/v100/dump/fit-ampere.txt`) |

For Turing (7.5) the same rule is **measured** for `mma.m8n8k4` (Tesla T4: the 10,000 vectors a V100 recorded, 0 mismatches), `numerics.tensor_sum_m8n8k4`.

The Status column is per compute capability: a card of that capability was run. Per profile the profile says more, in
`provenance:`. `measured` there means a card of **that model** was run; a profile of another model of the same compute capability
is `inferred`; a profile whose capability no card of ours has run is `unknown` and keeps the sequential sum, except b200 and gb200, whose capability (10.0) a B200 *somebody else* recorded 20,000 vectors on: their Hopper rule is `inferred` from that data (`vgpu info --gpu
<id>` prints the class and the evidence):

| Class of `numerics.tensor_sum` in the profile | Profiles |
|---|---|
| `measured` | **rtx-a6000, rtx3090, rtx3070, rtx4090, rtx4080, rtx5090** (2026-12-17: `ampere` on the first five, `hopper` on the RTX 5090), **rtx2080ti** (`ampere`, f16 only; its tf32 chunk is `inferred`), rtx3060, a10g, t4 (its tf32 chunk is `inferred`: no tf32 form on Turing), l4, l40s, a100-sxm4-40gb, rtx3080ti, h100-pcie, **rtx-pro-6000-server** (`hopper`, 2026-11-17), **v100** (`volta`, 2026-12-08; its tf32 chunk and `m8n8k4` are `inferred`) |
| `inferred` | a100, a100-80gb-pcie, a30; a10, a40, rtx-a5000; l40, rtx6000-ada; h100 (the default profile), h100-nvl, h200, h200-nvl, gh200-480gb; **gb200** (`hopper`, from the B200 vectors recorded by Khattak and Mikaitis, 2026-11-16 and the B200 of ours, 2026-12-17: not run on a GB200); **rtx-pro-4500, rtx-pro-6000, rtx-pro-6000-max-q** (`hopper`, 2026-11-17: from the RTX PRO 6000 Blackwell Server Edition that was run; the same compute capability, other models) |
| `unknown` | b300, vr200, thor, gb10 (nothing published, no card, no recorded data) |

Everywhere: the f64 form (DMMA) is a chain of IEEE double fused multiply-adds in the order of K, which is what FTTN's fp64
program prints on every card we ran it on (RTX 3060, A10G, L4, L40S, A100, H100: three extra bits, round to nearest even, sticky
bit, width 1) and what the simulator has always done. The FP8 `mma.sync` forms have rules since 2026-11-18, all `inferred` ("The FP8 forms" above).
Since 2026-11-23 `mma.m8n8k4`, the sparse forms (f16, bf16, tf32), `wgmma` f16, bf16, tf32 and `tcgen05.mma` `.kind::f16` and `.kind::tf32` have rules too, from two card runs
(a Tesla T4 and an A10G) and from MMA-Sim; [numerics/m8n8k4-and-sparse.md](numerics/m8n8k4-and-sparse.md) says what each rests on. `tcgen05.mma` with FP8, FP6, FP4 and
block-scaled operands, sparse `wgmma` and `tcgen05`, and `m8n8k4` with an f16 accumulator on sm_80 and later stay **unmeasured** and keep the sequential sum.

### Card runs behind the table

All built with `-cudart shared`; the two probes are `nvidia/tests/e2e/simd_lane_forms.cu` (60 lines) and `float_half_forms.cu`
(169 lines), whose RTX 3060 lines are `nvidia/tests/data/*.rtx3060.txt`.

| Card | Where | Driver | Toolkit | Date | What it printed |
|---|---|---|---|---|---|
| RTX 3060 (sm_86) | local | - | CUDA 13.0 | before 2026-10 and 2026-11-15 | 106,496 element-by-element results that fixed the rule; both probe files; FTTN; the two corner inputs S1 and S2 |
| Tesla T4 (sm_75) | AWS | 595.112.07 | CUDA 13.0 | 2026-11-15 | simd_lane_forms built `-DNO80`: the RTX 3060's 56 remaining lines, the four wmma f16 lines among them (`simd_lane_forms.t4.txt`); FTTN fp16 |
| Tesla T4 (sm_75) | AWS g4dn.xlarge | 595.112.07 | nvcc 13.0.88 and 13.2.51 | 2026-11-17 | float_half_forms built `-DNO80`: all 156 lines of that build are the RTX 3060's, `half_form_30` (the HMUL2.F32 line) and the f16 `mma_` lines among them; simd_lane_forms 56 of 56 again; FTTN fp16 and the motivating example (0); the corners S1 `0x0000` and R4 `0x0000` (f16 only); all ten approximate-math operations over 2^32 inputs and the 65,536-pattern half forms, the same as the RTX 3060; `mathfn` lines |
| RTX PRO 6000 Blackwell Server Edition (sm_120) | AWS g7e.2xlarge (us-east-2) | 595.112.07 | nvcc 13.0.88 and 13.2.51 | 2026-11-17 | both probes print the **H100's** lines, 60 of 60 and 169 of 169 (`simd_lane_forms.h100.txt`, `float_half_forms.h100.txt`), the same from sm_86, sm_90, sm_100 and sm_120 builds; FTTN fp16 width 16, bf16 width 10 as FTTN prints it (16), tf32 width 4, fp64 as every card, motivating example 191.875, the same from every cubin architecture; the six corners; a dump of 8,388,608 wmma results, every one the `Hopper` rule's (`tc_dump_check`; `fit_tc_model.py` agrees: chunk 16, grid 26, cut trunc, final rz; the `Ampere` rule 8,366,093); the ten approximate-math operations over 2^32 inputs, the same as the RTX 3060; `mathfn` lines |
| RTX PRO 6000 Blackwell Server Edition (sm_120) | AWS g7e.2xlarge Spot (us-east-1) | 620.70.10 | nvcc 13.5.37 | 2026-12-08 | FP8 `mma.sync` m16n8k32 e4m3 and e5m2, 20,000 vectors recorded (`tools/tcpapers/fp8-card-run.sh`): L=32, F=25, cut toward zero, 5,000 of 5,000 f32-accumulator vectors a format, not the exact sum (3,887 and 3,298); FTTN, the six corners and the motivating example (191.875) again the Hopper rule's; the approximate-math hashes again (`numerics/math-functions.md`, "Blackwell measured") |
| H100 80GB HBM3 SXM5 (sm_90) | Lambda gpu_1x_h100_sxm5 | 570.148.08 (CUDA 13.0.88 through cuda-compat-13-0) | nvcc 13.0.88 | 2026-12-15 | both probes print the H100's lines, 60 of 60 and 169 of 169 (`card/h100/probe/rc.txt`); FTTN (`card/h100/fttn/`); the six corners (`card/h100/corners.txt`): S1 `0x0001`, S2 `0x00000042`, R1 `0x006b1f35` (cut), R2 `0x00000000`, R3 `0x00411fcc` (the `Hopper` rule's, not the `Ampere` `0x00411fcd`), R4 `0x0000` (+0); cuBLAS FP16 and BF16 GEMMs and the K sweep byte for byte the H100 PCIe's, six cut products included (`cublas_tc_gemm.h100{,.sweep}.txt`), TF32 differs from the PCIe's and stays on the host sum; wgmma f16, f16h, bf16 and tf32 reproduce the 5,000 H100 vectors of each, no mismatch (`card/h100/native/wgmma_counts.txt`); FP8 `mma.sync` m16n8k32 and `wgmma` m64n8k32 (e4m3, e5m2), 5,000 vectors each, recorded in `nvidia/tests/data/tcpapers/fp8-card/h100.*` (the `mma.sync` outputs differ from the RTX PRO 6000's on 720 to 1,493 of 5,000 vectors a file; not yet held to the profile's rules); cluster occupancy (`card/h100/native/cluster_occupancy.txt`) |
| A10G (sm_86) | AWS | 595.112.07 | CUDA 13.0 | 2026-11-15 | both probes: the RTX 3060's lines, 60 of 60 and 169 of 169; FTTN |
| RTX 3080 Ti (sm_86) | local (server1) | 595.99.02 | nvcc 12.0.140 | 2026-12-07 | both probes: the RTX 3060's lines, 60 of 60 and 169 of 169, byte for byte the A10G's (same sha256, `fttn/cards-probe-sha256.txt`); FTTN fp16 (sm_75, sm_80, sm_86 builds), bf16, tf32, fp64 and the motivating example (0), every row the RTX 3060's; a dump of 8,388,608 wmma results, every one the `Ampere` rule's (`fit_tc_model.py --rule chunk=8,grid=25,cut=trunc,final=rz`; the `Hopper` rule 8,366,093); the six corners, the RTX 3060's and the published Ampere model's (S1 `0x0000`, S2 `0x00000041`, R1 `0x006b1f35`, R2 `0x00000000`, R3 `0x00411fcd`, R4 `0x0000`). Raw: `nvidia/tests/data/card/rtx3080ti/` |
| NVIDIA A10G (sm_86) | AWS g5.xlarge (us-east-1), on demand, 316 s | 595.112.13 | nvcc 13.0.88 | 2026-12-16 | `tools/fttn/card-run.sh` whole: both probes the RTX 3060's lines, 60 of 60 and 169 of 169; FTTN (sm_75, sm_80, sm_86 builds) every row the RTX 3060's, motivating example 0; the six corners the RTX 3060's and the published Ampere model's: S1 `0x0000`, S2 `0x00000041`, R1 `0x006b1f35`, R2 `0x00000000`, R3 `0x00411fcd`, R4 `0x0000`; a dump of 8,388,608 wmma results, **all** reproduced by `chunk=8,grid=25,cut=trunc,final=rz` (the `Hopper` rule 8,366,093). Raw: `nvidia/tests/data/card/a10g/` (the dump is not kept, 65 MB; its sha256 and the fit are in `fttn/`) |
| Tesla T4 (sm_75) | AWS g4dn.xlarge (us-east-1), on demand, 315 s | 595.112.13 | nvcc 13.0.88 | 2026-12-16 | `card-run.sh` whole: simd_lane_forms 56 of 56 and float_half_forms 152 of 152 (`-DNO80`), the RTX 3060's lines; FTTN fp16 and the motivating example (0); S1 `0x0000`, R4 `0x0000` (f16 only); a dump of 4,194,304 wmma f16 results (f32 and f16 accumulator), **all** reproduced by the `Ampere` rule (`chunk=8,grid=25,cut=trunc,final=rz`; the V100's `chunk=4,grid=24` 4,193,628, `Hopper` 4,193,596): Turing and Ampere sum f16 products alike. Raw: `nvidia/tests/data/card/t4/` |
| RTX PRO 6000 Blackwell Server Edition (sm_120) | AWS g7e.2xlarge on demand (us-east-2), 356 s | 595.112.13 | nvcc 13.0.88 | 2026-12-16 | a third full run, same as 2026-11-17 and 2026-12-08: both probes the H100's lines (60 of 60, 169 of 169), the six corners the `Hopper` rule's (S1 `0x0001`, S2 `0x00000042`, R1 `0x006b1f35` cut, R2 `0x00000000`, R3 `0x00411fcc`, R4 `0x0000`), a dump of 8,388,608 results all reproduced by `chunk=16,grid=26,cut=trunc,final=rz` (`Ampere` 8,366,093). Raw: `nvidia/tests/data/card/rtx-pro-6000-server/{fttn,probe,corners.txt}` |
| NVIDIA L40S (sm_89) | AWS g6e.xlarge (us-east-1), on demand, 327 s | 595.112.13 | nvcc 13.0.88 | 2026-12-16 | `card-run.sh` whole (the first Ada card to print S1 and S2): both probes the RTX 3060's lines, 60 of 60 and 169 of 169; FTTN every row the RTX 3060's incl. the sm_89 build; the six corners the `Ampere` model's (S1 `0x0000`, S2 `0x00000041`, R1 `0x006b1f35`, R2 `0x00000000`, R3 `0x00411fcd`, R4 `0x0000`); a dump of 8,388,608 wmma results all reproduced by `chunk=8,grid=25,cut=trunc,final=rz` (`Hopper` 8,366,093). Raw: `nvidia/tests/data/card/l40s/{fttn,probe,corners.txt}` |
| NVIDIA RTX A6000 (sm_86) | Lambda gpu_2x_a6000 (us-south-2), GPU 0 | 580.105.08 | nvcc 12.8.93 | 2026-12-17 | `card-run.sh` whole: both probes the RTX 3060's lines (60 of 60, 169 of 169); FTTN every row the RTX 3060's; six corners the `Ampere` model's (S1 `0x0000`, S2 `0x00000041`, R1 `0x006b1f35`, R2 `0x00000000`, R3 `0x00411fcd`, R4 `0x0000`); 8,388,608 of 8,388,608 dump results by `chunk=8,grid=25` (`Hopper` 8,366,093). Raw: `nvidia/tests/data/card/rtx-a6000/` |
| NVIDIA GeForce RTX 4090 (sm_89) | Vast.ai | 580.126.20 | nvcc 12.8.93 | 2026-12-17 | same run, same result as the RTX A6000: probes the RTX 3060's lines, corners the `Ampere` model's, 8,388,608 of 8,388,608 by `chunk=8,grid=25`. Raw: `card/rtx4090/` |
| NVIDIA GeForce RTX 3090 (sm_86) | Vast.ai | 580.173.02 | nvcc 12.8.93 | 2026-12-17 | same: `Ampere` rule 8,388,608 of 8,388,608, `Ampere` corners, RTX 3060's probe lines. Raw: `card/rtx3090/` |
| NVIDIA GeForce RTX 3070 (sm_86) | Vast.ai | 595.99.02 | nvcc 12.8.93 | 2026-12-17 | same: `Ampere` rule 8,388,608 of 8,388,608, `Ampere` corners, RTX 3060's probe lines. Raw: `card/rtx3070/` |
| NVIDIA GeForce RTX 4080 (sm_89) | Vast.ai | 595.91.07 | nvcc 12.8.93 | 2026-12-17 | same: `Ampere` rule 8,388,608 of 8,388,608, `Ampere` corners, RTX 3060's probe lines. Raw: `card/rtx4080/` |
| NVIDIA GeForce RTX 5090 (sm_120) | Vast.ai | 615.71.09 | nvcc 12.8.93 | 2026-12-17 | probes the H100's lines (60 of 60, 169 of 169); corners the `Hopper` model's (S1 `0x0001`, S2 `0x00000042`, R1 `0x006b1f35`, R2 `0x00000000`, R3 `0x00411fcc`, R4 `0x0000`); 8,388,608 of 8,388,608 by `chunk=16,grid=26` (`Ampere` 8,366,093). Raw: `card/rtx5090/` |
| NVIDIA GeForce RTX 2080 Ti (sm_75) | Vast.ai | 595.71.05 | nvcc 12.8.93 | 2026-12-17 | probes the RTX 3060's lines (56 of 56, 152 of 152, `-DNO80`); S1, R4 `0x0000`; 4,194,304 of 4,194,304 f16 dump results by the `Ampere` rule (`Hopper` 4,193,596). Raw: `card/rtx2080ti/` |
| Tesla V100-SXM2-32GB (sm_70) | AWS p3dn.24xlarge (us-east-1; p3.2xlarge no longer exists) | 570.211.01 | nvcc 12.3.107 (CUDA 13 cannot build sm_70) | 2026-12-07 | `float_half_forms` (built `-DNO80 -DNO75`: no `mma.sync` m16n8k8, no `tanh.approx` on sm_70): the 119 lines that remain are the RTX 3060's (`mma_` lines, `float_form_18`, and the sm_80 lines left out); `simd_lane_forms` (`-DNO80`): 53 of 56 lines are the Tesla T4's and the RTX 3060's, **3 differ**: `wmma_f16_f32acc random` (`ac37930197362353`, T4 `2d1055b6a5b8f10b`), `wmma_f16_f16acc random` (`c77bbd99e5f34055`, T4 `333f183029c4a7b9`), `wmma_f16_f16acc edges` (`525b9c319dce7846`, T4 `bf08f1f8e0848d04`); FTTN fp16 (sm_70 build): yes / 0 / truncate / **1** / RTN, where the paper prints block width 4 for the V100, and the motivating example D = 0 (the paper's V100: 0); a dump of 4,194,304 wmma f16 results (the sm_70 dump has the two f16 forms only), every one the rule `chunk=4,grid=24,cut=trunc,final=rz` (`fit_tc_model.py --rule`; the `Ampere` rule 4,193,628, the `Hopper` rule 4,193,134); the two f16 corners S1 `0x0000` and R4 `0x0000` (the bf16 ones do not exist on sm_70); the 800 + 800 `m8n8k4` vectors of the Tesla T4 (f32 and f16 accumulator) and the 24 + 24 recorded V100 vectors: 0 mismatches (the A10G's vectors: 286 of 800 and 23 of 800 differ). Raw: `nvidia/tests/data/card/v100/` |
| L4, L40S (sm_89) | AWS | 595.112.07 | CUDA 13.0 | 2026-11-15 | both probes, sm_86 and sm_89 builds: the RTX 3060's lines; FTTN |
| A100-SXM4-40GB (sm_80) | Lambda | 570.148.08 | nvcc 12.8.93 | 2026-11-15 | both probes: the RTX 3060's lines; FTTN; a dump of 8,388,608 wmma results, every one the `Ampere` rule's |
| H100 PCIe (sm_90) | Lambda | 570.148.08 | nvcc 12.8.93 | 2026-11-15 | both probes, its own lines (`simd_lane_forms.h100.txt`: 7 tensor lines differ from the RTX 3060's; `float_half_forms.h100.txt`: the 14 `mma_` lines of random operands differ, the 30 `mma_edge` cases and all else are equal), the same from sm_80, sm_86 and sm_89 builds; FTTN; a dump of 8,388,608 wmma results, every one the `Hopper` rule's |

The simulator's own code was run over both dumps (`tools/fttn/tc_dump_check.cpp`, server3, 2026-11-15): H100 dump with the
`Hopper` rule 8,388,608 of 8,388,608; A100 dump with the `Ampere` rule 8,388,608 of 8,388,608; the rules crossed 8,366,093 of
8,388,608 each way, so the data tells them apart. What the dumps can and cannot say: their f16 and bf16 operands are mostly
special values (about 500 results a form and style have only finite operands), so the H100's `G` rests mainly on the tf32 form
(20,773 results separate 26 from 25) and its block of 16 on 100 to 450 results a form; the probe lines (`mma.sync` m16n8k16 and
m16n8k8 in f16, bf16 and tf32 on random registers) and FTTN's block test agree.

File hashes of every card output are in `docs/numerics/fttn/cards-probe-sha256.txt`; FTTN's rows per card and cubin are in
`docs/numerics/fttn/cards-fttn.txt`. The mutants the unit tests were held to (21, all killed once two tests were added) are in
`docs/numerics/fttn/mutants.txt`.

### B200 (sm_100), 2026-12-17: measured, implemented, inferred, unknown

A B200 of ours (RunPod secure pod, driver 595.112.07, nvcc 13.0.48, cuBLAS 13.0 of the toolkit); data in `nvidia/tests/data/card/b200/` and `nvidia/tests/data/tcpapers/fp8-card/b200.*`.

| Item | Measured | In the simulator | Not known |
|---|---|---|---|
| tensor-core sum (wmma, mma.sync, HMMA) | Hopper rule on all four wmma forms, 2,097,152 of 2,097,152 each; every other chunk and grid below 100 percent (best 2,096,9xx) | `nvidia/b200`: `tensor_sum: hopper`, now class `measured` (it was `inferred`); `verified: true` since the same card's limits and CUDA attributes were read (nvidia/tests/data/card/b200/session/) | tcgen05.mma (still `inferred`, no vectors), GB200 |
| subnormal corners | S1 0x0001, S2 0x00000042, R3 0x00411fcc: the Hopper model's | unchanged | |
| FP8 `mma.sync` m16n8k32 | `via_f16` reproduces e4m3 and e5m2 f32 5,000 of 5,000 and the finite f16 vectors 2,720 of 2,720 and 1,164 of 1,164, as on the H100; the paper's `b200` model (3,507 and 3,709 of 5,000), `b200_late` (4,345, 4,435), `h100` (458, 657) and `ada` (459, 659) fit at most 4,435 | `numerics.tensor_sum_fp8: via_f16` (already the value), class `measured`; held by `e2e_fp8_b200_card` (f32 files bit for bit) | the f16-accumulator NaN cases are reported, not enforced |
| int8 m16n8k32 `.satfinite` | hash 78eaef8c79913f66 = the H100's (one clamp after the whole K); the other 122 of 123 `mma_forms` hashes match the RTX 3060 | `numerics.tensor_int_sat_blocks: once` on `nvidia/b200`, held by `e2e_mma_forms` and the cross-architecture groups | int4 m16n8k64 (by analogy), sparse forms |
| cuBLASLt FP8 outer-vector (row-wise) scales | refused (heuristic status 15) in all 576 sweep cells; the tensor-wise control accepted in all 576 | `numerics.cublaslt_outer_vector_refused: true` on `nvidia/b200` (the H100 refuses by alignment instead: `cublaslt_outer_vector_align`); replayed by `e2e_lt_h100_rules_other` | other types, E5M2, block scale modes, cuBLAS 13.3 |
| cuBLAS split-K | 48 cases (all ok) and 240 cases: 221 ok, 19 odd | nothing | the 19 odd cases (`docs/accuracy/followups-h100-native-checks.md`, "B200: unexplained") |
| cuDNN FP8 attention | no candidate formula above 177 of 256 bytes; the closed form for the sink case 256 of 256 | nothing | the formula (documented test FAIL as on the H100) |

### The corners in the subnormal range

Four details of the rule were not reached by the probes that first measured it and were wrong in the simulator until now (the
published models have them; found by comparing the two, pantheonsim issue #664):

| | Corner | Before | Now | Card |
|---|---|---|---|---|
| R1 | an f32 result below 2^-126 | rounded to nearest onto the subnormal grid | cut toward zero onto it | RTX 3060, input S2 (needs R1 and R2): 0x00000041; RTX PRO 6000 Blackwell and H100 SXM5: R1 `0x006b1f35` (cut) |
| R2 | a chunk that starts from a zero accumulator, all products tiny | aligned at the largest product | `top` has a floor | RTX 3060, input S1: 0x0000; Tesla T4 S1 `0x0000`; RTX PRO 6000 Blackwell: S1 `0x0001` and S2 `0x00000042` (the `Hopper` floors), R2 `0x00000000` |
| R3 | a subnormal accumulator | positioned by its own leading bit | counts at 2^-126 (f16: 2^-14) | RTX PRO 6000 Blackwell and H100 SXM5 (the `Hopper` rule): `0x00411fcc`, where the `Ampere` rule gives `0x00411fcd` |
| R4 | a negative sum that rounds to zero | -0 | +0 | Tesla T4, RTX PRO 6000 Blackwell and H100 SXM5: `0x0000` (+0) |

They change results only for operands near the bottom of a format. The vector kernels keep the tiles where none can arise; a
tile with an f16 accumulator, or with bf16 / tf32 operands small enough for a product below 2^-125, goes to the scalar code.
`tools/fttn/tc_corners.cu` prints all six inputs on a card.

### Switches

`VGPU_TC_EXACT`: unset, each device sums by its model. `0`: the sequential f32 sum on every device, as the earliest releases
(bit for bit; pinned by `simd_lane_forms.*.tcseq.txt`). `force`: a device without a measured model takes `Ampere`.
`published`: a device without a model in force takes the published one where there is one (none is left: b200, gb200 and the sm_120 Blackwell profiles have `Hopper` in force, so it changes nothing).
**The way back for b200 and gb200** is `VGPU_TC_EXACT=0`, the existing switch: the earlier sequential sum, bit for bit, on them and on every other device (there is no per-device opt-out and none was added).
In the profile's terms: `0` ignores `numerics.tensor_sum`; `force` and `published` act only on a profile whose `tensor_sum` is
`sequential`, giving it `ampere` or its `numerics.tensor_sum_published`.

Results that changed with this work, all of matrix instructions: the t4, rtx2080ti, a100*, a30, l4, l40, l40s, rtx4080,
rtx4090 and rtx6000-ada profiles (sequential to `Ampere`); the h100*, h200* and gh200 profiles (sequential to `Hopper`); on the
SASS engine an sm_86 cubin on a profile that is not 8.6 (it took the RTX 3060's sum whatever the profile: now the device's, as
the PTX engine always did) and an sm_75 / sm_80 / sm_89 cubin on an 8.6 profile; and the four corners on every `Ampere` profile.
`VGPU_TC_EXACT=0` gives the sequential sums back; the corners have no switch (the earlier answers were wrong on the card).

**2026-11-23: four more forms changed** (profile keys `numerics.tensor_sum_m8n8k4`, `_sparse`, `_wgmma`, `_tcgen05`; `VGPU_TC_EXACT=0` gives the old results back for all). PTX engine `mma.m8n8k4` on t4 and
rtx2080ti (sequential to Volta's step), on the 19 profiles of 8.0, 8.6 and 8.9 with an f32 accumulator (sequential `C + p0 + ...` to `(((p0 + p1) + p2) + p3) + C`, the A10G's results); `mma.sp` and
`HMMA.SP` f16, bf16, tf32 on those 19 (sequential over the expanded matrix to the Ampere rule over the stored products; an infinity or NaN of B at a place A does not store no longer reaches the
sum); dense `wgmma` and `HGMMA` f16, bf16, tf32 on the six sm_90 profiles and dense `tcgen05.mma` `.kind::f16` and `.kind::tf32` on b200 and gb200 (sequential to the Hopper rule, `inferred`).
Evidence and open items: [numerics/m8n8k4-and-sparse.md](numerics/m8n8k4-and-sparse.md).

**2026-11-19: the dense FP8 `wgmma` forms changed** on the sm_90 profiles (h100, h100-pcie, h100-nvl, h200, h200-nvl, gh200-480gb) in both engines (PTX `wgmma`, SASS `QGMMA`):
sequential f32 sum to one chunk of 32 products, terms cut 13 bits below the largest, result cut to 13 bits. e4m3 and e5m2, f32 and f16 accumulators. Evidence: 20,000 vectors recorded
on an H100 and an H200, `inferred` (numerics/fp8-vectors.md). `VGPU_TC_EXACT=0` gives the old results back. The sparse forms, `wgmma` f16, bf16 and tf32, and `tcgen05.mma` are unchanged.

**2026-11-18: the FP8 `mma.sync` forms changed** on the sm_89 profiles (l4, l40, l40s, rtx4080, rtx4090, rtx6000-ada: sequential to `ada`) and, on the PTX engine, on the
sm_90 and sm_100 profiles (h100*, h200*, gh200-480gb, b200, gb200: sequential to `via_f16`; the SASS engine's results are unchanged, they were this already). e4m3 and
e5m2, f32 and f16 accumulators, K = 16 and 32. Evidence: recorded vectors, `inferred` (numerics/fp8-vectors.md). `VGPU_TC_EXACT=0` gives the old results back. `wgmma`,
`tcgen05.mma`, the sparse forms and sm_120 are unchanged.

**2026-11-16: Blackwell b200 and gb200 changed too.** Their tensor-core sums (f16, bf16, tf32: wmma, `mma.sync`, SASS `HMMA`) went from the sequential
f32 sum to the Hopper rule by default, so the outputs of a program that uses those instructions on the b200 or gb200 profile change
(not `tcgen05.mma`, `wgmma`, the sparse, FP8 and f64 forms: unchanged). Evidence: the 20,000 vectors Khattak and Mikaitis recorded on
a B200 are reproduced bit for bit by the Hopper rule and 8,020 of them are not by the sequential sum; class `inferred` (others' data,
not a run of ours). `VGPU_TC_EXACT=0` gives the old results back. b300, vr200, thor, gb10 and (until 2026-11-17, below) the sm_120 profiles were unchanged:
no recorded vectors cover them.

**2026-11-17: the compute capability 12.0 Blackwell profiles changed too** (rtx5090, rtx-pro-4500, rtx-pro-6000, rtx-pro-6000-server,
rtx-pro-6000-max-q). Their tensor-core sums (f16, bf16, tf32: wmma, `mma.sync`, SASS `HMMA`) went from the sequential f32 sum to the Hopper
rule by default, so the outputs of a program that uses those instructions on these profiles change (not `wgmma`, the sparse, FP8 and f64
forms: unchanged; sm_120 has no `tcgen05.mma`). Evidence: an RTX PRO 6000 Blackwell Server Edition of ours (AWS g7e.2xlarge, driver 595.112.07, nvcc
13.0.88 and 13.2.51) prints the H100's lines in both probes, the Hopper rule's FTTN rows, the Hopper rule's answer to all six corners and 8,388,608
of 8,388,608 wmma results; the sequential sum is not the card's (6 of the 60 and 13 of the 169 probe lines differ from it, FTTN's motivating example
gives 0 where the card gives 191.875). `rtx-pro-6000-server` is `measured`, the other four are `inferred` from it. `VGPU_TC_EXACT=0` gives the
old results back. b300, vr200, thor and gb10 are unchanged: nothing covers them.

## AMD profiles

**One card form is measured on the AMD side (2026-12-17, #730): the 16x16x16 binary16 MFMA with a binary32 accumulator of an MI300X (gfx942) and an MI350X (gfx950), rented on RunPod. Everything else on the AMD side is checked against papers only.**
The AMD sums below are in the code (`amd/src/mfma_math.hpp`, `amd/src/mfma_models.hpp`), not in the profiles: no AMD profile has a `numerics:` section, so
none carries a class for its matrix arithmetic. The cards' own words are in `amd/tests/data/card/mi300x/matrix/` and `mi350x/matrix/`. (The `provenance:` sections of
`amd/profiles/rx6800.yaml` and `rx6700xt.yaml` tag device limits read from those two cards, which have no matrix instructions.)

| Target | Profiles | f16 / bf16 MFMA, WMMA | f32 MFMA | f64 MFMA | Status |
|---|---|---|---|---|---|
| gfx90a (CDNA2) | mi250x | default: the K products and C summed in double, in order, rounded once. Opt-in `VGPU_MFMA_CDNA2=fttn`, or `VGPU_MFMA_MODEL=khattak`: see below | double sum of the instruction's K, rounded once | fused multiply-add chain | unmeasured; the two opt-in rules are from papers alone, and disagree |
| gfx942 (CDNA3) | mi300x, mi325x | **every binary16 shape, every bfloat16 shape and both xf32 shapes: the CDNA3 model below, by default (measured)**; the other forms: double sum, rounded once. Opt-in `VGPU_MFMA_MODEL=khattak` (f16, bf16, xf32, fp8) | same | chain | **f16 16x16x16 measured on an MI300X: 3,316 of 3,316 recorded words**; the rest unmeasured (the model is from one paper) |
| gfx950, gfx1250 | mi350x, mi455x | gfx950 **16x16x16 f16: the CDNA3 model, by default (measured)**; other forms: double sum, rounded once | same | chain | every binary16 and bfloat16 shape measured on an MI350X (below): the CDNA3 model by default; OCP fp8 and bf8 by a rule of their own, also measured and the default (below); no published model for gfx950 |
| gfx1100, gfx1201 (RDNA3, RDNA4) | rx7900xtx, rx9070xt | WMMA: double sum, rounded once | - | - | unmeasured |

The published bit-level models (MMA-Sim; Khattak, Mikaitis and Graziani) give CDNA1, CDNA2 and CDNA3 three different sums, none of
them the double sum, and the f32 forms a chain of f32 fused multiply-adds. MMA-Sim's are not implemented (they are transcribed in
`tools/mmasim/`, to compare against). Khattak, Mikaitis and Graziani's are, opt-in, below. No card or recorded hardware vector checks
either, and a paper-only model does not become a default here.

### What an MI300X and an MI350X gave (2026-12-17)

`tools/fttn/card-run-amd.sh` and `tools/fttn/amd_matrix_probe.cpp` ran on a RunPod MI300X (gfx942) and a RunPod MI350X (gfx950), ROCm 7.0 (hipcc
7.0.51831), one `v_mfma_f32_16x16x16_f16` per input, D[0][0] of row 0 of A, column 0 of B and C[0][0] (the other elements zero). Measured:

- **No rule of `block_fma.py`'s family reproduces either card** (140 rules, none survives; `matrix-sum.json`): the double sum of today's default
  differs from the card on 8 of the 16 inputs, on both. The two cards give the same word on all 16.
- **The CDNA3 model of Khattak, Mikaitis and Graziani (`amd/src/mfma_models.hpp`, `tools/mfma-models/model_ref.py`; block of 8 products,
  aligned to the largest exponent, cut, summed as integers, then added to C) gives the card's word on every recorded vector**: MI300X
  16 of 16 and 3,300 of 3,300 (the random and directed inputs of `tools/fttn/gen_amd_model_vectors.py`, eleven classes: subnormal, tiny, huge,
  cancelling and C-dominated among them); MI350X 16 of 16 and 3,300 of 3,300 (the same inputs; its words are byte for byte the MI300X's). The CDNA1 and CDNA2 models give 7 and 8 of the 16, and 1,864 and 1,444 of the 3,300.
- So the model is the default for the binary16 K = 16 form on gfx942 and gfx950 (`VGPU_MFMA_MODEL=double` gives the old sum back). Test
  `test_amd_cdna3_card_matrix` holds the model function to every recorded word; `amd_matrix_probe` (needs ROCm hipcc) runs the probe itself on the simulated cards
  and compares it with the recorded words.

**The other binary16 shapes, MI350X, second session (2026-12-17, `tools/fttn/amd_mfma_probe.cpp`, one build per form, ROCm 7.2.4, vectors `amd/tests/data/card/matrix-forms`, words `amd/tests/data/card/mi350x/matrix/forms`).**
- binary16: 4x4x4 (16 blocks), 16x16x4, 32x32x4, 16x16x16, 32x32x8, 16x16x32 and 32x32x16: the CDNA3 model gives the card's word on **720 of 720** inputs of each
  (random, subnormal, cancelling, zero, infinity and NaN classes; a NaN word is any NaN), CDNA1 gives 365-545 and CDNA2 301-476. Every gfx950 binary16 shape (k = 4, 8, 16, 32) now sums as the model by default; gfx942's other shapes stay unmeasured.
- bfloat16 (16x16x16, 32x32x8, 4x4x4, 16x16x4, 32x32x4 `_1k`, and 16x16x32, 32x32x16): the CDNA3 model gives 690-708 of 720, CDNA1 and CDNA2 far fewer. The misses are two kinds only: a result the card gives as +0 where the model has -0 (bfloat16 subnormal products that sum below the binary32 range; 3-5 a form), and products that overflow the exponent range, where the card gives -infinity or a NaN and the model +infinity (6-20 a form). (Superseded: see the follow-up session below, bfloat16 reproduces 720 of 720 with the row-level overflow rule.)
- fp8 and bf8 (16x16x32, 32x32x16 on gfx950, OCP encodings): neither the FNUZ-coded CDNA3 model nor the same model with OCP decoding fits (332-420 of 720); unchanged. xf32 does not exist on gfx950.

**MI300X, same session (`amd/tests/data/card/mi300x/matrix/forms`, same vectors).**
- binary16 4x4x4, 16x16x4, 32x32x4, 16x16x16, 32x32x8: the CDNA3 model, 720 of 720 each, and the card's words are identical to the MI350X's on the same inputs. The model is now the default for these on gfx942 (as on gfx950).
- fp8 and bf8 (FNUZ codes; 16x16x32, 32x32x16, same format on both operands): the CDNA3 model, 720 of 720 each (CDNA1 and CDNA2: 230-509). Default on gfx942 (the mixed fp8 x bf8 forms were not run and keep the double sum). gfx950's fp8 is OCP-coded and not the same model (332-420 of 720).
- bfloat16 and xf32 (gfx942): 696-708 and 703 of 720 by the model as published. Two differences explain every miss of the K <= 8 forms: the card's infinity on a product of 2^128 or more has the sign of that product (the published MATLAB takes the sign of the largest product), and a sum that underflows to zero is +0 (the model gives -0). With both, bfloat16 4x4x4, 16x16x4, 32x32x4 and 32x32x8 and xf32 32x32x4 reproduce 720 of 720; the K = 16 and K = 32 forms missed 8-20 vectors, all with an overflowing product: the follow-up session below found the rule (the overflow is decided over the whole row), and bfloat16 and xf32 are now defaults.
- binary32 (v_mfma_f32_32x32x2_f32): one fused multiply-add after another in order of k, each rounded to binary32, 660 of 660 finite inputs (the double sum rounded once: 512). Default on gfx942 for the K = 2 and K = 4 forms (VGPU_MFMA_MODEL=double gives the old sum back).

### Follow-up session (2026-12-17, a second RunPod MI350X; the MI300X items wait for stock)

Probes in `tools/amd-session` (kit: `probe.cpp`, `probe64.cpp`, `smfmac.cpp`, `scalar.cpp`, `gen_all.py`, `run.sh`; fits: `fit/*.py`), ROCm 7.2.4, one wave, results below
on an MI350X (gfx950); an MI300X was not in stock for this run (see the SUMMARY of the session for what is still unmeasured).

- **bfloat16: the CDNA3 model with two rules reproduces 720 of 720 on every shape, on both cards.** The earlier misses were the two rules the MI300X note above names
  plus a third that the K >= 16 forms showed: the infinity or NaN of an overflowing product is decided **over the whole row**, not per block of the model (a product of
  2^128 or more is an infinity of its own sign; products of both signs are the NaN `0xffc00000`; the published MATLAB takes the sign of the largest product and settles
  per block). With these (`khattak::dot`: row-level overflow for CDNA3, and a result of zero is +0): MI300X (existing words) 4x4x4, 16x16x4, 32x32x4, 16x16x16, 32x32x8, 720 of 720
  each, xf32 16x16x8 and 32x32x4 720 of 720 each; MI350X (existing words) the same bfloat16 shapes and 16x16x32, 32x32x16, 720 of 720 each, plus 4 x 720 new targeted
  vectors (one product at +-2^127 to 2^129, several that overflow only in the accumulation, infinities, NaN payloads, signalling NaNs, C at the limits): 720 of 720. Every
  NaN word of the card is `0xffc00000`. Default now on gfx942 (bfloat16, xf32) and gfx950 (bfloat16), `VGPU_MFMA_MODEL=double` the escape hatch. Tests: `test_amd_cdna3_card_matrix`.
- **binary32, K = 1 forms (4x4x1_16b, 16x16x1_4b, 32x32x1_2b): one fused multiply-add**, 720 of 720 each on the MI350X (the product rounded first: 522, 521, 548 of 720). Default on gfx950
  for k = 1; gfx942 not measured for these forms. The f32 K = 2 / 4 forms of gfx950 were not run.
- **binary64**: `v_mfma_f64_16x16x4_f64` and `v_mfma_f64_4x4x4_4b_f64` are a fused multiply-add chain in order of k starting from C on the MI350X: all 153,856 + 30,464
  outputs (random and with infinity / NaN inputs, NaN as "a NaN") of the first and 38,400 + 7,680 of the second (the other orders: 103,909; exact single rounding: 112,378).
  The layout of `4x4x4_4b` differs from the guide's: D[b,i,j] is in lane `j + 4b + 16i`, not `j + 4i + 16b` (A: lane `i + 4b + 16k`, B: lane `j + 4b + 16k`, as the guide);
  gfx950 takes the measured layout (`khattak::f64_4x4x4_4b_gfx950_d_position`, test `the_mi350x_f64_4x4x4_4b_output_layout_is_lane_j_plus_4b_plus_16i`). The 16x16x4 layout is the
  simulator's (checked: row 4r + lane/16). gfx942 not measured.
- **OCP fp8 / bf8 on gfx950 (16x16x32, 32x32x16, and the mixed fp8 x bf8 forms): a partial fit then; settled on 2026-12-24 (below).** The structure the directed vectors (one to three products
  at chosen positions, a C at a chosen gap) show: the 32 (16) products are **groups of 8 consecutive k** (one lane's values); each group is aligned to the largest *sum of operand
  exponents* in the group and every product is cut toward zero 13 bits below it (a grid of 2^(emax - 13)); the group sums are added exactly; C is cut toward minus infinity to the grid
  2^(E - 24), E the largest group exponent (or C's); the result is rounded to nearest even. That reproduces 800 of 800 (e4m3, K 32), 794 of 800 (e5m2), 799 of 800 (e4m3, K 16)
  directed vectors, and 555 of 618, 641 of 728, 713 of 726, 557 of 635, 578 of 639, 725 of 739 of the dense random ones (e4m3 K 32, e5m2, e4m3 K 16, fp8 x bf8, bf8 x fp8, e5m2 K 16):
  the dense vectors differ by 1 to 4 units in the last place, so the way the groups and C combine is not fixed yet. No claim; `fit/fp8_950.py`. The FNUZ model of the MI300X is
  unchanged at that time.
- **smfmac (sparse), `v_smfmac_f32_16x16x32_f16` and `32x32x16_f16` on the MI350X: the guide's rule is the card's**, every vector (24 and 16 vectors of full waves, valid and invalid index words,
  each CBSZ 0-3 x ABID 0-3 for the first form, ABID 0-3 for the second): the compressed value j of lane L lands on k = 8 * (L / rows) + 4 * (j / 2) + (index bits 2j+1..2j), the index word
  being the lane's own, **byte ABID when CBSZ is zero and byte 0 otherwise** (the simulator's `(cbsz == 0 ? abid : 0) % sets`); duplicates add. The comparison table's U6
  (rocjitsu disagreeing with ours) is therefore rocjitsu's error on this form (`fit/smfmac_check.py`; the word-for-word replay is in tools/amd-session, not in the tree). The i8, bf16 and fp8 sparse forms: see below.
- **Scalar facts (gfx950):** `v_cvt_rpi_i32_f32` of a NaN is `0x7fffffff` (positive) or `0x80000000` (negative), not 0 (14 NaNs; the 2,008 other inputs are floor(x + 0.5)); `v_cvt_pk_fp8_f32` /
  `bf8_f32` (48,011 inputs each): the overflow test is on the rounded value (448 < x < 464 is `0x7e`, 57344 < x < 61440 is `0x7b`) and a NaN is `0xff` / `0xfe`; both are in `amd/src/card_scalar.hpp`
  with replay files and are the simulator's on gfx950. `v_sqrt_f64` is not correctly rounded (4,015 of 4,017 positive finite inputs differ; relative error up to 2^-25.3; no rule fitted).
  `v_dot2_f32_f16` / `v_dot2c_f32_f16`: **denormal binary16 inputs are not flushed** (1,300 of 1,429 exactly representable results with a denormal input agree with no flush, 86 with a flush)
  but the sum is not an exact-then-rounded one either (an addend 2^-24 below a result of 65504 * 2^-24 is dropped: truncation in the alignment), so no rule and no change. `s_max_*` SCC: the first
  attempt (one wave, lane-0 operands for the whole wave: a probe bug) shows nothing; unmeasured.

### MI300X, third session (2026-12-17, RunPod, `tools/amd-session`; words in `amd/tests/data/card/mi300x/`)

An MI300X (gfx942, ROCm 7.2) was in stock after the MI350X work; the same probes ran on it. Every one of these is held to the recorded words by `test_amd_cdna3_card_matrix`.
- **bfloat16 and xf32: the CDNA3 model with the two card rules reproduces 720 of 720** on the targeted overflow / NaN vectors (K = 16 and K = 8; the repository's C++ model ran on the pod itself) and on both xf32 shapes. Already the default on gfx942.
- **binary32 K = 1 forms (4x4x1_16b, 16x16x1_4b, 32x32x1_2b): one fused multiply-add, 720 of 720 each** (product rounded first: 522, 521, 548). Now the default on gfx942 as on gfx950 (`f32_chain_for`).
- **binary64**: `v_mfma_f64_16x16x4_f64` and `v_mfma_f64_4x4x4_4b_f64` are a fused multiply-add chain in order of k from C, 100% of 153,856 + 30,464 and 38,400 + 7,680 outputs (the other orders 65-73%): the simulator's chain.
  **The 4x4x4_4b D layout is gfx950's (lane j + 4b + 16i), not the guide's, on the MI300X too** (the lanes are identical to the MI350X's): gfx942 now takes it.
- **Mixed fp8 x bf8 forms (fp8_bf8 and bf8_fp8 16x16x32, bf8_bf8 32x32x16): the FNUZ CDNA3 model, 880 of 880 each.** Default on gfx942 (the same-format forms were already).
- **`v_cvt_pk_fp8_f32` / `bf8_f32` (FNUZ, 48,011 inputs each): 100% with the overflow test on the ROUNDED value** (240 < x < 248 gives 0x7f, 248 ties to 256 and overflows to the NaN 0x80; bf8 likewise at 61440), where the simulator tested the unrounded
  value (241 gave the NaN). A NaN and an infinity are 0x80, zero has no negative form. Now gfx942's (`card::f32_to_fnuz8`). The fp8 input values 241-247 therefore convert to the largest value; the simulator's old reading of "past 240" was wrong.
- **`v_cvt_rpi_i32_f32`: a NaN is the saturated value of its sign (0x7fffffff / 0x80000000) on gfx942 too** (14 NaNs; 2,008 other inputs floor(x + 0.5)); now both cards.
- **smfmac f16 (16x16x32, all 16 CBSZ x ABID pairs; 32x32x16, ABID 0-3): the guide's rule is the card's**, 16 of 16 and 4 of 4 configurations No replay in the tree (it needs a kernel object).
  An MI300X (gfx942, 2026-12-17, checked 2026-12-24) gives the same rule: all 384 vectors of the 16 CBSZ x ABID pairs and all 64 of the 4 ABIDs, every lane and register.
- **The other `v_smfmac` forms, MI350X (2026-12-24): the same rule.** i8, bf16, the four fp8 / bf8 pairs, and gfx950's wide forms (f16 included): 26 forms x 5 settings of CBSZ and ABID x 24
  vectors, 3,120 of 3,120. The inputs are whole numbers whose sums are exact, so this settles the indices and the layout, not the rounding. When both indices of a pair name the same place, the
  card adds both values (1,560 of 1,560; the f16 vectors above had such pairs too, on both cards). The simulator kept only the second until 2026-12-24. Test: `amd/tests/hipcc/smfmac.cpp`.
- **`v_dot2_f32_f16` / `dot2c`: as on gfx950, no rule fitted** (4,593 of 6,084 results agree with the unflushed exact sum; flushing the denormals fits 1,600): the simulator's flush is unchanged and unverified. `v_sqrt_f64` is not correctly rounded here either (4,015 of 4,017), no rule.
- `s_max_*` / `s_min_*` SCC on gfx942 (one wave a case, 8 ties): "first source kept" on every non-tie and **0 on a tie** for max and min alike, the words of gfx950: gfx942 now sets SCC = S0 > S1 (the guide says >=); the scalar and the tier handler follow. The test `scalar_bit_fields_shifts_and_comparisons_give_what_the_isa_says` holds it.
- Nothing here is enabled for gfx942 that the MI300X did not reproduce at 100%; where a rule fits gfx950 alone it stays gfx950's (the OCP fp8 forms, the OCP conversions).

Not known: the sparse forms but f16 on gfx942; gfx950's behaviour on
inputs the probe does not reach (one element row and column, K = 16); the probe's NaN and infinity cases; MI325X (the same architecture as the MI300X, not run).

### Offline re-analysis of the saved card words (2026-12-18; no new card time)

Run on the words already in `amd/tests/data/card/` and `tools/amd-session/` only. No rule was added to the simulator: nothing below reproduced 100% of the recorded words.

- **OCP fp8 / bf8 on gfx950 (555-725 of 618-739 dense words).** A grid search over the group width (1, 2, 4, 8, 16, 32 consecutive k), the truncation width of a product below the group
  exponent (6 to 25 bits, toward zero and toward minus infinity), the C grid (2^(E - 22 .. 30), toward zero, toward minus infinity, to nearest, exact) and whether C's exponent joins E,
  scored on the first 150-250 vectors of the random e4m3 K = 32 set and of the directed set: **groups of 8 with 13 bits below the group exponent is the only structure that fits** (136 of
  150 dense; the next best width 95), and the published C rule (cut toward minus infinity at 2^(E - 24)) is the best of the C rules tried (223 of 250 dense, 250 of 250 directed; to nearest 226 and 239).
  A sequential model (C and the four group sums added one after another, each pair aligned to the larger exponent and truncated at 2^(E - 20 .. 28)) fits 175 of 200, no better than the exact sum of
  the groups (about 87 against 90 %). So the open part is not the width of any one stage.
  **A concrete finding the next rule must explain:** dense vectors 75 and 129 of the e4m3 K = 32 set (vectors `o15`, card words of the MI350X) have every product exactly on the
  group grid (nothing is cut), C exactly representable and the exact sum of the products and C exactly representable in binary32, yet the card is **one result-ulp below the exact sum**
  (2^-17 at a result near 100). Dense vectors 180 and 186 (the products' sum close to |C| with the opposite sign, the result an order of magnitude below C) are off by exactly one unit of C's
  grid (2^-35). In all four the model equals the exact sum, so no choice of widths or truncation modes in the family above can reach the card: some other mechanism
  (a one-sided bias in the final add, or another treatment of a cancelling group sum) exists. The probe that would settle it: **dense vectors with all four group exponents equal
  and every product on the group grid, C = 0** (does the one-ulp bias appear without C?), then the same with C of exponent E - 4, E and E + 4, a positive and a negative C each
  (does the bias follow C's sign or the sign of the group sums?), 256 vectors each, K = 32 and K = 16, fp8 and bf8, on an MI350X; with those 6 x 256 words per form the bias can be tabulated
  against sign and exponent. The directed set cannot show it: its products are one to three, so group sums never cancel.
- **smfmac forms other than f16.** There are no saved words for them (only the f16 16x16x32 and 32x32x16 forms were run, on both cards), so nothing can be fitted. Probes needed, on an
  MI350X and an MI300X: `v_smfmac_f32_16x16x32_bf16` and `32x32x16_bf16`, `v_smfmac_i32_16x16x64_i8` and `32x32x32_i8`, `v_smfmac_f32_16x16x64_fp8_fp8` (and the other three fp8 / bf8 pairs) and
  the 32x32x32 forms (FNUZ on gfx942, OCP on gfx950, whose forms are 16x16x128 and 32x32x64), each with 24 full-wave vectors per CBSZ x ABID pair, random index words, and with indices
  arranged so that two products land on the same k (duplicate indices; the f16 form adds them). The numerics of the sparse forms (sum order and truncation, compared with the dense
  forms of the same type) are not covered by the f16 words either: add 720 random dense-value vectors per form.
  The dense bfloat16 forms need nothing more: 720 of 720 on every shape on both cards.

### gfx950 OCP fp8 / bf8: the equal-exponent probe and the rule (2026-12-19 and 2026-12-24, an MI350X)

The probe the previous section asked for was run: 256 dense vectors a class, all four group exponents equal (the sum of operand exponents of the largest product of each group of 8 k is the same), every product within 6 binades
below it (so on the group grid, nothing is cut), and C = 0, or C of random mantissa at exponent E - 4, E, E + 4 with each sign; forms 16x16x32 fp8, 16x16x32 bf8 (K = 32), 32x32x16 fp8, 32x32x16 bf8 (K = 16): 7,168 words in
`amd/tests/data/card/mi350x/fp8-equal-exp/` (generator `gen_fp8.py`; the 7,168 captured words, `equal-exponent-vectors.tgz`, 531 KB, sha256 `85e5cc6eb2740fc7…`, are kept off-repo and regenerate on an MI350X from the generator). Findings (`tools/amd-session/fit/fp8_950_groups.py` is the model):
- **C = 0: the card is the exact sum, rounded to nearest even, in 1,024 of 1,024.** The one-ulp-low words of the earlier dense sets are not a bias of the products; they come with C.
- **K = 32 is two chained steps of K = 16**: the first 16 k and C give an f32 word, which is the C of the second 16 k. With one K = 32 sum the groups-of-8 model scored 210-255 of 256 in every class with C at or below E; chained, 256 of 256 in all 7 classes of both K = 32 forms.
  (Taking the second half first: 225-248 of 256.) This is also what the earlier random sets lacked.
- C: cut toward minus infinity at 2^(E - 24), E the larger of the group exponent and C's exponent (K = 16: 256 of 256 in all seven classes, both formats); toward zero fails (164-167 of 256 for negative C).
- With random exponents (the saved sets): C is dropped when its exponent is more than 25 below E (not floored to -1 grid unit), and each group's sum (after the 13-bit cut of its products) is cut toward minus infinity at 2^(G - 24), G
  the larger group exponent of the step. Result on every saved NaN-free dense and directed word (fp8, bf8, fp8 x bf8, bf8 x fp8, K = 16 and 32) together with the new 7,168: **7,168 of 7,168 new, 6,483 of 6,485 old**
  (before: 555-725 of 618-739 an old set; with only the chain and the C cut: 6,422).
- The two misses (o16 vector 366 and o26 vector 328 of the 2026-12-17 sets, K = 32) are explained (2026-12-24, no new card time): in both, C is far above the products and the first
  step lands within 0.004 of a result-ulp above a tie. The card rounds **the total down (toward minus infinity) to 31 bits below its leading bit** before the final rounding, which makes it the tie. It
  is the step the published CDNA3 model has for the FNUZ forms, and as there it does not apply when the products have the larger exponent. With it: **15,813 of 15,813** recorded words of the MI350X
  (6 forms, the 471 NaN words among them). The recorded words do not separate 31 bits from 30; 32 fails.
- **The rule is the simulator's on gfx950** for `v_mfma_f32_16x16x32` and `32x32x16` with fp8, bf8 and mixed inputs (`khattak::Model::Cdna3Ocp`, `amd/src/mfma_models.hpp`; `VGPU_MFMA_MODEL=double` turns it
  off). Test: `test_amd_cdna3_card_matrix`.
Not run: the smfmac forms other than f16 (raw words for 24 layout vectors x 16 CBSZ/ABID pairs plus 720 numerics vectors per form are some 30 MB before compression, over the 3 MB data budget: an analysis must run on the pod and
keep only a table), and everything on an MI300X (none in stock).

### The opt-in MI250X rule and what the two papers say

`VGPU_MFMA_CDNA2=fttn` makes gfx90a's f16 and bf16 forms with an f32 accumulator sum as the FTTN paper's MI250X row reads
(subnormal inputs and outputs not handled, three extra bits, round to nearest even, block width 1): a subnormal element of A or
B and a subnormal C are read as zero, each product is added to the running f32 sum with one rounding, a subnormal sum becomes
zero (`amd/src/mfma_math.hpp`; test `test_amd_cdna2_matrix`, through rocWMMA code objects). The paper ran the two 16x16x16
forms; the other f16 / bf16 shapes get the rule by extension. Not fixed by the paper and chosen: when a subnormal running sum
is flushed, and NaN payloads.

It is off by default because the summary row does not fix a rule. MMA-Sim's CDNA2 model (products added in pairs, the pairs in
fours, then to the accumulator, every sum rounded and flushed) gives the same FTTN row: FTTN's block test puts two half-ulps
in neighbouring K and concludes "width 1" from either. The two differ on the paper's own motivating example:

| Sum of `D = C - A x B`, K = 2^13 (the paper's section V) | D |
|---|---|
| one f32 rounding a product (the opt-in rule) | 0 |
| pairs, then fours, each rounded (MMA-Sim's CDNA2 model; computed by hand, not by MMA-Sim) | 255.875 |
| exact blocks of 4, one rounding (MMA-Sim's CDNA1 model) | 255.875 |
| double sum of the instruction's 16, one rounding (the simulator's default) | 192 |
| the FTTN paper: MI250X 0, MI100 255.875 | |

So the paper's MI250X value agrees with the opt-in rule and not with MMA-Sim's MI250X model, and its MI100 value agrees with
MMA-Sim's MI100 model. Only an MI250X can say which is right.

FTTN's programs also say less about the f32 and f64 forms than its table suggests: rocWMMA spreads a 16x16x16 f32 or f64
multiply over four instructions of K = 4 with neighbouring K in different instructions, so its "width 1" for FP32 and FP64 on
AMD is about the chain of instructions, not the sum inside one. The simulator prints the paper's FP32 and FP64 rows already.

Adding an MI100 (gfx908, CDNA1) profile would take a profile file, the gfx908 target in the AMD decoder and executor (not
there today), and a sum for its f16 and bf16 forms.

### The opt-in models of Khattak, Mikaitis and Graziani (2026-11-19)

Khattak, Mikaitis and Graziani, "Accurate Models of AMD Matrix Cores", arXiv 2609.14845, give MATLAB models of MI100 (CDNA1), MI210
and MI250 (CDNA2) and MI300A and MI300X (CDNA3), refined until they matched hardware bit for bit on random inputs (their claim; their repository's `model_validation/` holds no AMD
vectors, but section 4 of the paper, read in full on 2026-12-07, gives the directed test vectors it names, with the d the authors
report from the cards). The models are in `north-numerical-computing/MATLAB-tensor-core` (BSD-2-Clause; read at commit 6fd05208, and
at b60e9f6 of 2026-12-06 for CDNA3's second round-down). `VGPU_MFMA_MODEL=khattak` runs them
(`amd/src/mfma_models.hpp`, written from the MATLAB files, not copied; class **published**: no card of ours has run one):

| Model | Form | One block of `fma` products and the running sum |
|---|---|---|
| CDNA1 (MI100) | f16 (`fma` 4), bf16 (2) | exact sum, rounded once to nearest even, subnormals kept. No gfx908 target here: the function is tested, not wired |
| CDNA2 (gfx90a) | f16, bf16 (`fma` 4) | subnormal inputs read as zero, each product rounded to f32, the 4 added as a tree of f32 additions, then the running sum, every sum below 2^-126 flushed |
| CDNA3 (gfx942) | f16, bf16 (8), xf32 (4), fp8 (16) | products aligned to the largest exponent with one extra bit, bits shifted out cut toward zero, summed as integers, then added to the running sum (eight more bits kept when the sum is the bigger; what is shifted out cut toward minus infinity); when the running sum has the larger exponent the result is normalised and rounded down a second time, to 31 fractional bits (the paper's Algorithm 1, steps 12 and 13; 2026-12-07); one rounding to nearest even. fp8: the even-numbered and the odd-numbered products are summed separately, then together |

The blocks of an instruction's K chain through the running sum. On gfx90a the model takes the place of `VGPU_MFMA_CDNA2=fttn`. It
covers the tile path and the reference path; not the sparse, scaled, f32, f64 and integer forms, nor gfx950 (no model). Off by default.

**How it was checked, and what that is not.** MATLAB and Octave were not at hand, so none of it is checked against the paper's own code,
and no card of ours has run it.
(1) `tools/mfma-models/model_ref.py` is a second writing of the MATLAB files in exact rational arithmetic; the C++ agrees with it on
all 840 pinned vectors (`amd/tests/data/mfma_models/`, CTest `test_amd_mfma_models`; 240 of them are built to reach the second round-down, which
random vectors reach once in about six thousand) and on 200,000 more (20,000 for each of the ten groups, seed 7,
`tools/mfma-models/mfma_models_check.cpp`): both are one reader's reading. (2) Three vectors worked out by hand are in the test. (3)
rocWMMA's 16x16x16 f16 and bf16 instructions on gfx90a and gfx942 give the model's answers, on both paths. (4) The paper's own directed
vectors, `amd/tests/data/mfma_models/paper_directed.txt` (279 of its section 4, each tagged with its section, values CC BY 4.0, see
`NOTICE`): 276 give the d the authors report, through the functions and, for K = 16 f16 and bf16 on gfx90a and gfx942 and for the xf32
form with a zero C (including the cut of a binary32 to ten bits), through the instruction on both paths; the three that differ are
marked `known-diff` with the paper's number kept, and the test fails if one of them ever starts to agree (below). fp8 is checked as
functions only: no code object of it is built here. What the paper's vectors are: numbers its authors report from cards, read by us,
not run by us. Where it says "p1 + ... + pK" without operands the split into products is ours (normal operands, the fewest products).

**What the models say, against the other sources:**

| `D = C - A x B`, K = 2^13 (the paper's section V) | D |
|---|---|
| CDNA1 model (MI100) | 255.875: the value the FTTN paper reports for an MI100 |
| CDNA2 model (MI250) | 255.875, as MMA-Sim's CDNA2 model; **the FTTN paper reports 0 for an MI250X** |
| CDNA3 model (MI300) | 191.8125 (the real-number answer is 191.984375; the paper gives 191.875 for an H100; no MI300 value) |

So the CDNA1 model reproduces the paper's MI100 number, and both bit-level models of the CDNA2 card (this one and MMA-Sim's) disagree with
the one MI250X result on record. Two papers about the same hardware say different things, and the models' authors claim a bit-for-bit
match on random inputs while FTTN's GEMM goes through rocWMMA (which may not issue the one instruction the models describe). We cannot
tell which; only an MI250X can. That is why neither is a default.

Against MMA-Sim's transcription (40,000 vectors a form, two seeds: [mmasim-crosscheck.md](numerics/mmasim-crosscheck.md)), the models agree on
the results that are finite: CDNA1 f16 0 mismatches, CDNA2 f16 and bf16 `_1k` 0, **CDNA3 f16, bf16 and xf32 0** (before the second round-down of 2026-12-07
they had 3 to 10, 2 to 5 and 1 to 11 of 40,000, each one unit in the last place; the cause was that step, and for bf16 and xf32 its
second half, 31 and not 32 fractional bits below 2^-126); CDNA2 bf16 without `_1k` about 600 (MMA-Sim sums in pairs there, the model in fours, see below). The other mismatches are at the
overflow edge, with inputs near 2^64: about 2,100 to 3,400 of 40,000 for CDNA2 bf16 and CDNA3 bf16 and xf32, and 5 to 10 for CDNA1 bf16 and CDNA2 f16
(a subnormal times an infinity, below).

**What the MATLAB files do that looks unintended** (followed as written; each is a place a card could show the model wrong):
- CDNA2 bf16 without `_1k`: **a known upstream discrepancy.** The paper (section 4.2.2, Figure 2b) says the group size is 2 for the
  instructions without `_1k` (4 with it), the comment in `MI210MC.m` says `fma = 2` and MMA-Sim has pairs, but the code sets 4 for every
  input format. The model follows the code (4). Two directed vectors built from the paper's rule (`g2-pair-j3`, `g2-pair-j4`; the paper
  gives the group size, not a d) differ for this reason and are `known-diff` in the test.
- CDNA3 `rd_norm_aware = 1` in `MI300AMC.m` never reached the arithmetic in the commit first read (`Generic_BFMA_TC.m` read it only if the
  field `rd_borrow_carry` existed, and nothing set that). **Fixed upstream as of b60e9f6 (2026-12-06)**, which reads the field it names,
  and the model has had the step since 2026-12-07. The code does half of the paper's step 12 and 13: it keeps 32 significant bits of the
  sum; the paper (and MMA-Sim, and three of its own vectors, `expfloor+-i6`, `subc-j4`, `c0exp-i6`) keeps 31 fractional bits, so 32
  significant ones only while the sum is 1 or more, and a sum below 2^-126 (a subnormal or zero accumulator) keeps one bit less. The model
  follows the paper there, not the MATLAB code, which is the one place it does.
- CDNA3, the product 2^-175 next to 2^-150 (`expfloor--i23`): the paper reports -2^-149 for every i from 0 to 23, the model (cutting each
  product at 24 fractional bits, as the code does) gives +0 at i = 23. `known-diff`, not adjusted.
- A product past 2^128: both signs give NaN, one sign gives infinity of the sign of `max(prd)`, which is the wrong one when a negative overflow meets a positive product (about half of the overflow mismatches against MMA-Sim).
- Infinities and NaN are settled over the whole row before subnormal inputs are flushed, so a subnormal times infinity is infinity (MMA-Sim flushes first: NaN).
- The sum of two overflowing partial sums is not an overflow check (MMA-Sim's f32 additions overflow and meet the opposite infinity).
- A result of zero is +0 whatever the signs; `GEMM.m` does not list xf32 with tf32 (its CPFloat rounding of inputs would not apply to it).

## Recreating the FTTN paper on the simulator

The table below is the 2026-11-15 one. The run against the current profiles, every NVIDIA profile with a tensor core on both engines, is
[numerics/fttn-simulators.md](numerics/fttn-simulators.md); which numerics of every profile are measured, published, inferred or unknown is
[numerics/per-profile.md](numerics/per-profile.md).

The paper: X. Li, A. Li, B. Fang, K. Swirydowicz, I. Laguna, G. Gopalakrishnan, "FTTN: Feature-Targeted Testing for Numerical
Properties of NVIDIA & AMD Matrix Accelerators", CCGrid 2024, arXiv 2403.00232; code github.com/LLNL/FTTN (MIT). FTTN's sources
are not in this repository: `tools/fttn/fetch.sh` fetches them at a fixed commit and applies `tools/fttn/fttn.patch` (tile
counts settable on the command line; an sm_75 build without the tf32 and f64 kernels; no test is changed). `motivating.cpp` is
ours: FTTN ships the GEMM of its motivating example but none of its programs calls it.

Its results table against the simulator, per FTTN's own summary row (subnormals / extra bits / rounding / block width):

| Format | Paper | Simulator before | Simulator now | Our card |
|---|---|---|---|---|
| FP16 A100 | yes / 1 / truncate / 8 | a100: yes / 3 / RTN / 1 (different) | same as paper | A100: same as paper |
| FP16 H100 | yes / >= 2 / truncate / >= 16 | h100: yes / 3 / RTN / 1 (different) | yes / 1 / truncate / 16 | H100: yes / 1 / truncate / 16 |
| FP16 V100 | yes / 0 / truncate / 4 | not run (profile from 2026-12-08) | not run (profile from 2026-12-08) | V100-SXM2: yes / 0 / truncate / **1** (2026-12-07; FTTN prints block width 1 against the paper's 4, and the card's own chunk from the dump is 4) |
| FP16 MI250X | no / 3 / RTN-TE / 1 | mi250x: yes / 3 / RTN / 16 (different) | default unchanged; opt-in: same as paper | none |
| FP16 MI100 | yes / 3 / RTN-TE / 4 | no profile | no profile | none |
| BF16 A100 | yes / 1 / truncate / 8 | different | same as paper | same as paper |
| BF16 H100 | yes / >= 2 / truncate / >= 16 | different | yes / 1 / truncate / 16 | the same as the simulator now |
| BF16 MI250X | no / 3 / RTN-TE / 1 | yes / 3 / RTN / 16 (different) | default unchanged; opt-in: same as paper | none |
| TF32 A100 | yes / 1 / **RTN-TE** / 4 | different | yes / 1 / truncate / 4 | A100: yes / 1 / truncate / 4 |
| TF32 H100 | yes / >= 2 / truncate / 4 | different | yes / 1 / truncate / 4 | the same as the simulator now |
| FP32 MI250X | yes / 3 / RTN-TE / 1 | same | same | none |
| FP64 A100, H100 | yes / 3 / RTN-TE / 1 | same | same | same |
| FP64 MI250X | yes / 3 / RTN-TE / 1 | same | same | none |

Where the table and FTTN's own programs disagree, the cards side with neither blindly:

- **TF32 on A100, "RTN-TE"**: FTTN's tf32 program prints "Trucate" on every Ampere-rule card (RTX 3060, RTX 3080 Ti, A10G, A100, L4, L40S)
  and the bits are truncation. The table's cell is not what the program prints.
- **H100, "1 extra bit"**: on our H100 FTTN prints 1 where the paper says two or more. The card has two (the cut is one bit
  lower than Ampere's); FTTN's one-bit test passes and its summary does not report the second.
- **BF16 width "10"**: FTTN prints the width after a hexadecimal dump has left the stream in hex. "10" is 16.

The motivating example (`D = C - A x B`, the real-number answer is 191.984375):

| | Paper | Simulator before | Simulator now | Our card |
|---|---|---|---|---|
| v100 | A100, V100: 0 | not run (profile from 2026-12-08) | not run (profile from 2026-12-08) | 0 (Tesla V100-SXM2-32GB, 2026-12-07) |
| t4, rtx3060, rtx3080ti, a10g, a100, l4, l40s | A100, V100: 0 | 0 | 0 | 0 on all seven (the RTX 3080 Ti: 2026-12-07; the simulator's rtx3080ti profile has the RTX 3060's rule, so the same rows, not rerun) |
| h100 | 191.875 | 0 | 191.875 | 191.875 |
| b200 | - | 0 | 191.875 (from 2026-11-16; 0 with `VGPU_TC_EXACT=0`) | none |
| rtx-pro-6000-server | - | 0 | 191.875 (from 2026-11-17; 0 with `VGPU_TC_EXACT=0`) | 191.875 (RTX PRO 6000 Blackwell Server Edition) |
| rtx-pro-6000, rtx5090, rtx-pro-4500, rtx-pro-6000-max-q | - | 0 | 191.875 (from 2026-11-17; 0 with `VGPU_TC_EXACT=0`) | none of these models (the server edition's card says the same of the compute capability) |
| mi250x | 0 | 192 | 192 (0 with `VGPU_MFMA_CDNA2=fttn`) | none |
| mi300x, mi325x, rx7900xtx, rx9070xt | - | 192 | 192 | none |

Every run's row is in `docs/numerics/fttn/simulator-before.txt`, `simulator-after.txt` and `simulator-after-optin.txt`
(both engines for NVIDIA). What did not run: mi350x and mi455x (rocWMMA 6.4.4 has no gfx950 or gfx1250, and a gfx942 binary has
no kernel image for them, which is right); bf16 and fp16 for gfx1201 (rocWMMA 6.4.4 does not compile them); FP32 and FP64 on
gfx1100 / gfx1201 (RDNA has no f32 or f64 matrix instruction: rocWMMA emits none and FTTN prints a row of failures). No program
failed on the simulator for a missing instruction.

Open, found on the way: an sm_75 build of `float_half_forms` folds `__hmul2` and `__half2float` into one `HMUL2.F32`, and the
SASS executor's answer for that line (`half_form_30`) differs from the PTX engine's and from the RTX 3060's line; no Turing card
has run the program, so it is left out of the sm_75 SASS comparison and not changed.

## Three more papers, run on the RTX 3060 and the simulator

Fasi et al. (PeerJ CS 2021), Khattak and Mikaitis (arXiv 2512.07004, HPEC 2025) and FPRev (Xie et al., USENIX ATC 2025, arXiv
2411.00442) were run the way FTTN was; everything is in [numerics/tcpapers.md](numerics/tcpapers.md) and the programs in
`tools/tcpapers/`. In short: on the RTX 3060 every program prints the same on the card and the simulator (both engines); the
5,000-vector validation sets Khattak and Mikaitis recorded on A100, A2, Ada, L40S, H100 and H200 cards are reproduced bit for bit by
the profile of that card, and a **B200's** by the Hopper rule (0 of 20,000 vectors, against 8,020 mismatches from the sequential sum
the b200 profile had until 2026-11-16, and has again with `VGPU_TC_EXACT=0`), so the b200 and gb200 profiles now use that rule by default
(the sm_120 profiles were on the sequential sum until 2026-11-17, because their data has no RTX PRO 6000; a card of ours has since been run, see the card runs above). FPRev's summation trees of the tensor-core loops are the 9-way (8+1) and 17-way (16+1) fused sums the paper reports
for an A100 and an H100. The one measured disagreement is the simulator's cuBLAS, which adds every product type in one sequential chain
where the card's does not. CI: `e2e_tcpapers` (`nvidia/tests/e2e/run_tcpapers.sh`, pinned files in `nvidia/tests/data/tcpapers/`).

## What a card is still wanted for

`tools/fttn/card-run.sh <out-dir>` runs everything on a rented card (FTTN, both probes against the pinned file of the card's
architecture, the million-result dump, the corners) and makes no cloud call. Then `tools/fttn/fit_tc_model.py <dump>` fits the
rule family, and `tc_dump_check <dump> ampere|hopper` holds the simulator's code to the card. A rule goes into
`device_sum_model` only when that says 100 %: that is, into the profile of the card's model as `numerics.tensor_sum` with the
class `measured` and the run as its evidence, and into the other profiles of its compute capability as `inferred`.

| Card | Why |
|---|---|
| B200 (sm_100) | ran 2026-12-17 (b200 is `measured`: tensor sum, FP8 `mma.sync` via f16, int8 `.satfinite` once). Still wanted: tcgen05.mma (no data), the GB200 itself (`inferred`), the cuBLAS split-K and `cublas` pins (19 of 240 split-K survey cases are odd and unexplained), cuBLAS 13.3 (the run used the toolkit's 13.0), the cuDNN FP8 attention formula (best 177 of 256 bytes), cuSPARSELt (36 attribute failures, status 3) |
| any Ada, Hopper or datacenter Blackwell card | an FP8 `mma.sync` run: `khattak_fp8_vectors` on the card makes the `ada` and `via_f16` rules `measured` (and says whether a driver's own `ptxas` lowers it as ours does) |
| H100 | FP8 `wgmma` with a nonzero accumulator or an f16 accumulator (the rule is implemented from zero-accumulator vectors), and f16, bf16, tf32 `wgmma`: no recorded data |
| V100 (sm_70) | run 2026-12-07 (card table above); the profile `nvidia/v100` has the card's wmma f16 rule since 2026-12-08 (the t4 and rtx2080ti profiles' `Ampere` rule disagrees with it on 676 of 4,194,304 dump results, as expected of another generation). What is open: FTTN's block-width cell (1 on the card, 4 in the paper), the card's limits and memory (not read), cuBLAS and `mma.m8n8k4` on the card, and the simulator's own C++ run against the dump |
| MI210 or MI250X, RX 7900 XTX, RX 9070 XT, MI100 | everything AMD: `tools/fttn/card-run-amd.sh <out-dir>` is the one command ([adversarial-inputs.md](numerics/adversarial-inputs.md)). MI300X and MI350X: f16 16x16x16 done (below); bf16, the other shapes, f32, f64, fp8 and xf32 forms are not |

## The other place bits can differ: math functions

The matrix instructions are not the only arithmetic a card does its own way. The math functions (`sinf`, `expf`, `powf`, ...)
are library code over the `MUFU` instructions (NVIDIA) and `v_exp/v_log/v_sin/v_cos/v_rcp/v_rsq` (AMD), which a card reads
from tables. The simulator computes the NVIDIA ones as an RTX 3060 does, bit for bit over every operand (measured; a Tesla
T4, an L4 and an A10G print the same math-library results, and an A10G and an H100 PCIe the same instruction results over
every operand, and an RTX PRO 6000 Blackwell Server Edition the same on all ten as well; `VGPU_MUFU_EXACT=0` gives the
function at host precision, as before), and the AMD ones at the host's precision (but `v_rcp_f32`, `v_rsq_f32` and `v_sqrt_f32` of gfx1030 and gfx1031, which are an RX 6800's, bit for bit: docs/numerics/math-functions.md). What was compared, against which
published results and which cards, what the simulator's own two engines disagreed on, the probe and the model:
[numerics/math-functions.md](numerics/math-functions.md).

## Sources

- FTTN: arXiv 2403.00232, github.com/LLNL/FTTN (MIT).
- MMA-Sim: Xie, Xu, Wang, Yang, Yang, "Bit-Accurate Modeling of GPU Matrix Multiply-Accumulate Units", arXiv 2511.10909 (MIT).
- Khattak, Mikaitis, "Accurate Models of NVIDIA Tensor Cores", arXiv 2512.07004.
- Fasi, Higham, Mikaitis, Pranesh, "Numerical behavior of NVIDIA tensor cores", PeerJ Computer Science 7:e330, 2021;
  github.com/north-numerical-computing/tensor-cores-numerical-behavior (GPL-2.0; run, not copied).
- Khattak, Mikaitis, HPEC 2025 test methodology (github.com/faiziktk/IEEE_HPEC2025_block_FMA_tests, no licence stated; run, not copied) and
  github.com/north-numerical-computing/MATLAB-tensor-core (BSD-2: models and recorded test vectors).
- Xie, Gao, Wang, Xue, "Revealing Floating-Point Accumulation Orders in Software/Hardware Implementations" (FPRev), USENIX ATC 2025,
  arXiv 2411.00442, github.com/peichenxie/FPRev (MIT).
