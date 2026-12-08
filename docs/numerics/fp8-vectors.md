# The e4m3 and e5m2 `mma.sync` forms against recorded vectors

Issue #664. Khattak and Mikaitis ("Accurate Models of NVIDIA Tensor Cores", arXiv 2512.07004; data in
github.com/north-numerical-computing/MATLAB-tensor-core, `model_validation/`, BSD-2-Clause) recorded 5,000 FP8 dot products a file on an
RTX 1000 Ada and an L40S (e4m3 and e5m2, f32 accumulator; f16 accumulator on the Ada), and on an H100, an H200 and a B200 (f32 and f16
accumulators). Each is a 32-term vector: `mma.sync m16n8k32`, the vector in row 0 of A and column 0 of B. The FP8 files were not run before
([tcpapers.md](tcpapers.md) listed them under "not done"). The Ada, Hopper and B200 rules below were fitted to vectors others recorded and are `inferred`. **The RTX PRO 6000 (sm_120) rule, in the last section, is `measured`:
we recorded it on a card (2026-12-08).**

`tools/tcpapers/khattak_fp8_vectors.cu` is our program (it runs a vector as an `mma.sync` on whatever device the CUDA runtime gives it and
compares bits), `khattak_convert.py` writes the files, `fit_fp8.py` fits the chunk, cut and rounding of the common rule to a file, and
`nvidia/tests/e2e/run_tcpapers.sh` holds 24 vectors a file to the simulator in CI (`VGPU_KHATTAK_VECTORS=<dir>` runs all 5,000).

## Before and after, on the simulator

Mismatches of the 500 first vectors of each file, `main` at 82b0edb0 (before), and of all 5,000 (now), both engines. "PTX" is the PTX
interpreter, "SASS" the SASS executor running the cubin `nvcc` made.

| File (vectors recorded on) | Profile | Before, SASS | Before, PTX | Now, SASS and PTX |
|---|---|---|---|---|
| Ada e4m3, e5m2, f32 accumulator | l40s, rtx6000-ada | 500 | 500 | 0 of 5,000 |
| Ada e4m3 / e5m2, f16 accumulator | l40s, rtx6000-ada | 118 / 138 | 118 / 138 | 0 of 5,000 |
| L40S e4m3, e5m2, f32 accumulator | l40s | 500 | 500 | 0 of 5,000 |
| H100 e4m3 / e5m2, f16 accumulator | h100 | 0 | 179 / 149 | 0 of 5,000 |
| H200 e4m3 / e5m2, f16 accumulator | h100 profile, h200 | 0 | 185 / 176 | 0 of 5,000 |
| B200 e4m3 / e5m2, f32 accumulator | b200 | 0 | 181 / 184 | 0 of 5,000 |
| B200 e4m3 / e5m2, f16 accumulator | b200 | 0 | 183 / 164 | 0 of 5,000 |

(The h200 profile's rows are those of h100; `run_tcpapers.sh` runs the H200 files on h200.) 70,000 vectors, both engines.

The SASS engine was already right on sm_90 and sm_100 and the PTX interpreter was not: they disagreed on a third of the vectors. The cause is
in the cubin. `cuobjdump -sass` of the same `mma.sync` built with nvcc 13.0.88 (the CI image's):

```
sm_89   QMMA ...                                   a native FP8 tensor-core instruction
sm_90   F2FP.F16.E4M3.UNPACK_B  x4   HMMA.16816.F32 R12, R4, R12, RZ    (k = 0 1 4 5 8 9 ..., C = 0)
        F2FP.F16.E4M3.UNPACK_B  x2   HMMA.16816.F32 R4, R4, R16, R12    (k = 2 3 6 7 10 11 ..., C = the first)
                                     FADD R11, R4, R11                  (C added on its own)
sm_100  the same, and HMMA.16816.F16 ... HADD2 for an f16 accumulator
```

So on Hopper and datacenter Blackwell an FP8 `mma.sync` is a conversion to f16, two f16 `HMMA`s starting from zero, K split by bit 1 of the index
(an operand register holds four bytes; the first `HMMA` takes each thread's first two, the second its last two), and then C added by a
separate f32 `FADD` (`HADD2` for an f16 accumulator). The device's f16 rule (chunks of 16, Hopper numbers) sums each `HMMA`; that is
`numerics.tensor_sum_fp8: via_f16`. The PTX interpreter now does the same; the SASS engine always did. Caveats: this is what *our* `ptxas` (nvcc
13.0.88) emits; a card's driver compiles PTX itself, and we have not seen its code. The recorded vectors agree with the lowering above on 40,000 of
40,000 f16- and f32-accumulator vectors of B200, H100 and H200 (the f16-accumulator ones for H100 and H200), which is the evidence for it.

On the sm_90 profiles (h100, h100-pcie, h100-nvl, h200, h200-nvl, gh200-480gb) the f16-accumulator form is checked against vectors recorded on an H100 and an H200; the
f32-accumulator form of `mma.sync` is **inferred, sm_100 data only**: the H100 and H200 f32-accumulator files were recorded through `wgmma` (below), so only the B200 vectors
and the SASS of nvcc 13.0.88 stand behind the `FADD` of C after the two `HMMA`s on Hopper. No rule or number changed.

Ada has a native FP8 instruction and its own sum: chunks of 16 products in order, each term cut toward zero 13 bits below the largest term's
exponent (a product's exponent is the sum of its factors' exponents), the exact sum cut toward zero to a 14-bit significand (f32), or rounded to
nearest even to binary16; the f16 accumulator goes in rounded to binary16, as the paper's own program converts it. This is MMA-Sim's Ada rule
(Xie et al., arXiv 2511.10909: F = 13, block 16, result RZ to e8m13) written out again, and it reproduces the vectors:
`fit_fp8.py` over the first 300 vectors of each Ada and L40S file gives `L=16 F=13 rz13` 300 of 300 (the next best rules: 240 and 239),
over 150 vectors of each f16 file (c rounded to binary16 first) 150 of 150, and the simulator's `ada` sum reproduces all 30,000 Ada and L40S vectors on both engines (table above).
MMA-Sim also gives a zero term the exponent -132 (-20 for an f16 accumulator); with FP8 operands every product's exponent is at least -12 and
an accumulator's at least -126 (f16: -14), so that floor is below every other term and cannot change a result: it is left out.

## `wgmma` with FP8 on Hopper (2026-11-19)

The H100 and H200 f32-accumulator files were recorded with a zero accumulator (the paper's own validation script zeroes C for them: `wgmma`, not
`mma.sync`): neither the Ada nor the `via_f16` rule fits them (the simulator's `mma.sync` gives 500 and 307 mismatches of 500, with and without the
file's C). A rule of the same family does: **one chunk of 32 products, terms cut 13 bits below the largest, result cut to 13 fraction bits**
(`fit_fp8.py ... --zero-c --L 32 --n 5000`: **5,000 of 5,000** vectors of each of H100 e4m3, H100 e5m2, H200 e4m3 and H200 e5m2; the next best grid, 14, gives
4,133, 4,548, 4,133 and 4,548). It is MMA-Sim's Hopper `wgmma` FP8 rule. Since 2026-11-19 the simulator's `wgmma` (PTX engine) and `QGMMA` (SASS engine) use it for the
dense e4m3 and e5m2 forms with an f32 or f16 accumulator, on the sm_90 profiles (`numerics.tensor_sum_wgmma_fp8: hopper`, class **inferred**: the vectors are
others' and no card of ours ran a `wgmma`). It is `fp8_dot` with `kHopperWgmmaFp8Rule` (chunk 32, grid 14, 13 result bits), the accumulator joining the chunk as it
does on Ada. `tests/unit/test_wgmma_fp8.cpp` holds 48 of the recorded vectors (those the sequential sum gets wrong) to the rule and to a real `wgmma.mma_async`, both PTX routes. `nvidia/tests/e2e/run_wgmma_fp8_vectors.sh` runs 24 vectors of each file through a real `wgmma.mma_async` m64n8k32 on both engines (ptxas's `QGMMA` and the PTX engine); with `VGPU_KHATTAK_VECTORS` it runs all 5,000 of each: **0 mismatches of 20,000 on both engines**, 2026-11-19 (the sequential sum, `VGPU_TC_EXACT=0`, misses 9 to 13 of each 24).

What is not known: the rule is checked with a zero accumulator only (a non-zero accumulator joining the chunk is MMA-Sim's model, not something these files show);
an f16 accumulator has no recorded data for `wgmma`; the sparse FP8 forms keep the sequential sum; `wgmma` f16, bf16, tf32 and `tcgen05.mma` have no recorded data at all.

## Khattak and Mikaitis's own B200 FP8 model against the vectors (2026-12-07)

`tools/tcpapers/khattak_fp8_model.py` re-expresses the FP8 branches of the authors' MATLAB models (`B200TC.m`, `H100TC.m`, `AdaTC.m`, with
`GEMM.m` and `Generic_BFMA_TC.m`, commit 79143bd, BSD-2-Clause; read, never run) in exact integer arithmetic, next to our `via_f16` and `ada` sums.
Over all 5,000 vectors of each file (`khattak_convert.py` output; measured here, by a port, not on a card):

| Model | Files | Bit for bit |
|---|---|---|
| `AdaTC.m` / `L40STC.m` FP8 (chunks of 16, 13 bits) | Ada and L40S e4m3, e5m2, f32 | 20,000 of 20,000 |
| `H100TC.m` / `H200TC.m` FP8 (one chunk of 32, 13 bits), c = 0 | H100 and H200 e4m3, e5m2, f32 | 20,000 of 20,000 |
| our `via_f16` | B200 e4m3, e5m2, f32 and f16 accumulator; H100 and H200 f16 accumulator | 20,000 of 20,000 (B200); 20,000 of 20,000 (H100, H200) |
| `B200TC.m` FP8 (one block of 32, c in the alignment, 25 bits, forced f32 output) | B200 e4m3 f32 / e5m2 f32 | 3,207 / 3,236 of 5,000 |
| the same | B200 e4m3 f16 / e5m2 f16 accumulator | 241 / 571 of 5,000 |
| one block of 32, 25 bits, c added last in f32 (the `b200_mma_sync` preset of mmaemu 0.1.0, Apache-2.0) | B200 e4m3, e5m2, f32 | 10,000 of 10,000 |

So the FP8 model that `B200TC.m` carries today (and `RTXPRO6000TC.m`, which forwards to it) is not a model of B200's `mma.sync`: the paper
(arXiv 2512.07004v4, section 4.1.7 and Table 3) gives "N_FMA = 32 with 25 fractional bits" for `tcgen05.mma` `kind::f8f6f4` (UTCQMMA) on B200 and for the
RTX PRO 6000's `mma.sync` (QMMA), and says of B200's `mma.sync` that the vectors are converted to f16, run on HMMA, and "computed in interleaved fashion ... by
alternating pairs of elements", `c` added last with RNE: our `via_f16`. `B200TC.m` had that interleaved form (`fma = 16`, `inter_pattern = 1`) until the refactor of
2026-02-12; its single block of 32 came later. A "25 fraction bits on the B200" therefore holds for the tcgen05 form, for which nobody has published
vectors that we hold; the grid of our `via_f16` is also 25 fraction bits (the Hopper f16 rule, "top - 26"), cut per chunk of 16.

What the vectors cannot do: tell `via_f16` from a single block of 32 with `c` added last. Both reproduce the 20,000 B200 vectors (the recorded operands are all below 8 in magnitude, so
almost every cut is exact), and they are different functions: on random 32-term vectors with all FP8 codes they differ in
26 to 28 percent (e4m3, e5m2, c = 0 or not; none differ when every operand is kept within 1/4..4 or below 1/64). The choice rests on the SASS of
`ptxas` (two f16 `HMMA` and an `FADD`) and on the paper's targeted interleaving probe, not on these vectors. `python3 -I tools/tcpapers/khattak_fp8_model.py --check .`
holds the 24-vector samples in `nvidia/tests/data/tcpapers/` to these counts (`tcpapers_khattak_fp8_model`).

## A Zenodo "D2 / m1_mma" dataset: not found, nothing changed (2026-12-08)

A follow-up asked for the `m1_mma` check of a Zenodo dataset "D2" to tell `via_f16` from a single block of 32 on Blackwell `mma.sync` FP8. No page of this
repository names that record, and a search found none: Zenodo's own search for `m1_mma` returns 0 records; the arXiv pages of MMA-Sim (2511.10909) and of the
Blackwell microbenchmark paper (2512.02189) name no Zenodo dataset (the second has a software record, doi 10.5281/zenodo.18716313, `IPDPS_26_B200_Microbenchmark.zip`,
CC-BY-4.0, which was not opened and is not known to hold vectors). **Nothing was read from any dataset, so no claim here rests on one and the model is unchanged.** If the
record is found: it would have to hold FP8 `mma.sync` operands and results with operands spanning many binades (the B200 vectors above are all below 8 in magnitude, which is why
they cannot tell the two functions apart), and a licence that allows use.

## sm_120: the plain FP8 `mma.sync` rule, measured on a card (`numerics.tensor_sum_fp8: sm120`, 2026-12-08)

- **sm_120.** The B200 vectors do not describe an RTX PRO 6000 Blackwell: the sm_120 profiles give 164 to 183 mismatches of 500 on them. The card
  of ours measured the narrow-float sum there (exact sum cut toward zero: 18 of 27 forms bit for bit, nine not); the plain FP8 forms are replaced by the rule below.
  **Plain `mma.sync` e4m3 / e5m2 on the card, 2026-12-08** (RTX PRO 6000 Blackwell Server Edition, AWS g7e.2xlarge Spot, driver 620.70.10, nvcc 13.5.37; recorded
  by `tools/tcpapers/fp8-card-run.sh`, files `nvidia/tests/data/tcpapers/fp8-card/`, fits in [fp8/rtx-pro-6000-card-fit.txt](fp8/rtx-pro-6000-card-fit.txt)): 5,000 vectors
  a file of `mma.sync.m16n8k32` (four files: e4m3 and e5m2, f32 and f16 accumulator; inputs from `tools/tcpapers/fp8_gen_inputs.py`: wide exponents, one or two binades,
  cancellation with a large C, extremes; nonzero C three times in four). **The card's sum is one chunk of 32 products and C, each term cut toward zero 25 bits below the
  largest (`fit_fp8.py`: L=32, F=25), the f32 result cut toward zero (rz23): 5,000 of 5,000 e4m3 and 5,000 of 5,000 e5m2 f32-accumulator vectors; F=26 gives 4,459 and 4,407.**
  With an f16 accumulator, rounded to nearest even: every finite vector (2,858 e4m3, 1,183 e5m2;
  the others overflow to infinity), F=25 and F=26 both. The rule that was in force on this profile for these forms (`exec::mma_narrow_sum`: the exact sum cut toward zero once) was **not** the
  card's for plain FP8: `tools/tcpapers/fp8_exact_sum.py` (that rule written again, not a simulator run) reproduces 3,887 of 5,000 e4m3 and 3,298 of 5,000 e5m2 f32 vectors, and
  2,853 of 2,858 and 1,061 of 1,183 f16 ones. **Implemented since:** profile key `numerics.tensor_sum_fp8: sm120` (`Fp8Sum::Sm120`, `kSm120Fp8Rule`: chunk 32, grid 26, 23 result bits), `fp8_dot` for the plain e4m3 / e5m2
  `mma.sync` (PTX engine) and `QMMA` (SASS engine, its tile route off) with an f32 or f16 accumulator; `measured` on `rtx-pro-6000-server`, `inferred` on the other compute-capability-12.0 profiles (rtx-pro-6000,
  rtx-pro-6000-max-q, rtx-pro-4500, rtx5090); `gb10` (12.1) keeps the narrow-float sum, unknown. `tests/unit/test_tc_fp8_sm120.cpp` holds all four files (20,000 vectors) to the rule, `run_tcpapers.sh` 24 of each
  through both engines. The block-scaled, FP4 and FP6 forms (`ptx120`) and the mixed forms (an FP8 operand against an FP4 or FP6 one) are different forms and keep `mma_narrow_sum`. A Python replica of the
  `mma_blockscale` probe (`f8f6f4_e4m3_e4m3` and `f8f6f4_e5m2_e4m3`, the two plain FP8 forms of that probe, `.kind::f8f6f4`) gives the card's hashes (`8d9a7e1d4432ae36`, `85a31f0bd72bcef6`) with this rule and not with the exact
  sum, so the 29-hash transcript should go from 18 to 20 reproduced (`tools/tcpapers/ptx120_fp8_replica.py`: a replica, not a simulator run; CI's `run_lowprec.sh ptx120` shows it). The recorded B200 FP8 files give 1,793 (e4m3) and 1,764 (e5m2) mismatches of 5,000 on this card with a nonzero C; `fit_fp8.py` fits the
  first 500 of the B200 e4m3 f32 vectors with 335 at best (L=32, F=25), so the B200 files were not recorded by the same path as the card's `mma.sync` (H100 and H200 were wgmma
  with a zero accumulator; the B200 files' path is not stated in the paper's data).
- **Sparse forms, the FP6 and FP4 forms, block-scaled forms on sm_90 and sm_100:** no recorded data.

## Evidence files

[fp8/before-main-82b0edb0-500-vectors.txt](fp8/before-main-82b0edb0-500-vectors.txt) (the simulator before: the first 500 vectors of each file, both engines, with and
without the file's C), [fp8/run_tcpapers-full-sets.txt](fp8/run_tcpapers-full-sets.txt) (`run_tcpapers.sh` with the full vector sets, after: every line), [fp8/fit_fp8-output.txt](fp8/fit_fp8-output.txt)
(the fits), [fp8/mutants.txt](fp8/mutants.txt).
