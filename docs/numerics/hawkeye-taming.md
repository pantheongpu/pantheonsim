# Hawkeye, "Taming Bitwise Behavior", and the 2025-2026 versions of the Khattak and Valpey papers

Follow-up to [tcpapers.md](tcpapers.md) and [architecture-papers.md](architecture-papers.md). Papers read on 2026-12-08 from their PDFs; **no card
was run and no test was run for this page**. Words as there, and as in the profiles' `provenance:`: **measured** (a card of ours printed it),
**documented** (a paper or its released code says it; no card of ours has printed it), **inferred**, **unknown**.

| Paper | Released code and data, licence | What it gave us |
|---|---|---|
| Badash, Boneh, Komargodski, Srivastava, "Hawkeye: Reproducing GPU-Level Non-Determinism", MLSys 2026, arXiv 2603.20421 v2 (CC BY 4.0) | github.com/badasherez/gpu-simulator, **MIT**: C++/Python simulators for A100 and H100 (f16, bf16) and an H100 FP8 E4M3 one; constants in `utils/utils.h`; no recorded vectors (its tests run against the card they are on). Not copied. | Test vectors with printed results (section 5, 6, 7), and the constants below. Every one agrees with the simulator. |
| Yang, Riasanovsky, Deng, Sarkar, "Taming Bitwise Behavior in GPU Kernels with Tensor Core", arXiv 2609.11356 v1 (arXiv non-exclusive licence) | none linked | Library-level (cuBLAS split-K and tile order on GB300, GB200, H100) and compiler-level; **no tensor-core constants**. Nothing to implement; two statements to note. |
| Khattak and Mikaitis, "Accurate Models of NVIDIA Tensor Cores", arXiv 2512.07004 **v4** (June 2026, CC BY 4.0) | MATLAB-tensor-core (BSD-2), already used | Already read at v4 for [fp8-vectors.md](fp8-vectors.md) (section 4.1.7, 4.1.8, table 3). One rule still not in the simulator: `tcgen05.mma` FP8, below. |
| Valpey, Li, Pai, Gopalakrishnan, "An SMT Formalization of Mixed-Precision Matrix Multiplication", arXiv 2502.15999 v1 | none linked (github.com/pyxis-roc/tensor_core_semantics named in a footnote) | Nothing new: every claim is already in [architecture-papers.md](architecture-papers.md). |
| "Ten-Four", arXiv 2512.00053 | not read (lower priority, not reached) | - |

## Hawkeye against the simulator

The paper's model is the same rule as ours in other words: products exact, not renormalised; the accumulator and the products aligned to the largest
exponent and truncated; one exact sum; truncated to f32.

| Claim (section) | Hawkeye's number | Ours (`tc_ampere.hpp`) | Result |
|---|---|---|---|
| Ampere: accumulator and products 1-8 are one group, added to products 9-16 (5.2, figure 1, algorithms 13-14) | group size 9 (`AMPERE_ACCUMULATOR_GROUP_SIZE`) | chunks of 8 products, C in the first | agrees |
| Hopper: accumulator and all 16 products are one group (6, figure 2) | group size 17 | chunks of 16 | agrees |
| Ampere significand: smallest lost `2^-c` is c = 25 ("24 bits", 5.3) | width 25 | terms cut at `2^(top-25)` | agrees |
| Hopper "25 bits instead of 24" (6) | width 26 | `2^(top-26)` | agrees |
| The shift truncates (5.4, algorithm 6: 0, 0, 2^-24, 0) | - | truncation | agrees |
| Products are not normalised, also not after a subnormal input (5.5, 5.6) | - | frame position `exp(a)+exp(b)+1`, exponents clamped at the format's smallest normal | agrees |
| The final f32 is truncated (5.7) | - | to_f32_rz | agrees |
| bf16: intermediate sums may pass the f32 range, the final value saturates to infinity (7.1) | - | exact integer sum, ldexp to f32 | agrees |
| Smallest product that still counts: 2^-156 on Ampere, "-132 (Hopper -133)" (7.2) | zero exponent -132 / -133 | floor under a zero accumulator `-106 - G`, so cut at 2^-156 / 2^-158 | agrees (this is the floor `matrix-numerics.md` lists as -132 / -133) |
| Hopper FP8 E4M3 (QGMMA, `wgmma`) on an H100, `GPU_reproduction_fp8.py` | width 14 (13 fractional), group size 33 (accumulator and 32 products), zero exponent -139 | `numerics.tensor_sum_wgmma_fp8`: one chunk of 32, grid 14, f32 result cut to 13 fraction bits | agrees (an independent H100 characterisation of the rule that was `inferred` from Khattak's recorded vectors). -139 is far below every FP8 product (at least 2^-32), so it cannot change a result |
| Lovelace follows Ampere (4) | - | l4, l40s, rtx40xx are `ampere` (measured on an L4 and an L40S) | agrees |

The classes in the profiles do not change: the paper ran its own A100 and H100, which is `documented` for us, not `measured`. The `inferred` Hopper
`wgmma` FP8 keys now have a second, independent source; their evidence texts say so (nvidia/profiles/h100.yaml).

`tests/unit/test_tc_hawkeye.cpp` (CTest `test_tc_hawkeye`) runs the paper's own vectors on both rules and fails on any result other than the paper's:
algorithm 3 (exact product), 4 and 13-14 (the group graph, as a small term lost or kept beside a cancelling +-2^20 pair), 5 (the significand, c = 1..26),
6 (truncation), 7 (no renormalisation), 9 (final truncation), 10 (bf16 range), and the 2^-156 / 2^-157 pair of section 7.2. Each line says
`documented` (printed by the paper) or `inferred` (follows from its Hopper rule; the paper prints Ampere only), and the test refuses `measured`.

### Where the paper and we differ in a statement, not in a rule

- **"2.25 * 2^24 - 5" (algorithm 9, test 2).** No f32 is 2.25 * 2^24 - 5: at that magnitude the spacing is 4, so the truncated result of 2.25 * 2^24 - 1 is
  2.25 * 2^24 - 4 = 37748732, which is what we give and what the method (truncation) implies. A typo in the paper; no card needed.
- **The introduction's example** (an A100 gives 0.0020 and an L40S gives 0 for a 4-term f16 product with 65504, -65504 and 0.001). The vector is garbled in the
  PDF text and the paper's section 4 then says "Lovelace followed the same architecture structure as Ampere". Our a100 and l40s profiles are one rule, and
  Khattak and Mikaitis's recorded A100 and L40S sets (5,000 random vectors each) are reproduced by it with 0 mismatches. If the example holds, it comes from
  the shape or order of the operation, not from a different adder. **Needs an A100 and an L40S card to settle**, with the exact operands; we hold none.
- **Overflow sign in algorithm 10, test 2.** The paper prints "infinity". Two stages on Ampere make it +inf (the first stage's 2^128 is already past the f32
  range); Hopper's single group makes it -inf. The test says so (the Hopper line is `inferred`).

## "Taming Bitwise Behavior" (Yang et al.)

No constants for the adder. What it says that touches us:

- **"On GB300 `mma.sync` and `tcgen05.mma` are bitwise equivalent at fp16 and at bf16"** (section 3.2.1, footnote 2); "at fp8 the two are not bitwise
  equivalent". Consistent with our `numerics.tensor_sum_tcgen05: hopper` (= the `mma.sync` rule, `inferred` on b200 and gb200) and with our two different
  FP8 rules (`via_f16` for `mma.sync`, the 25-fraction-bit block of 32 of Khattak and Mikaitis for `tcgen05` `f8f6f4`, below). It is a statement about
  sm_103 (b300), whose profile stays sequential: no number is given, and "bitwise equivalent" does not say which rule. **Unknown, not changed.**
- **cuBLAS order.** Per SM version and cuBLAS version they recover a table from shape to a descriptor (single pass, split-K with a span, per-MMA chunks, a
  three-level chain, GEMV with a butterfly in bit-reversed lane order, ...), and show one example: an fp16 GEMM with K = 576 on GB300 is three split-K parts of
  192. Our cuBLAS emulation adds in one chain, which [tcpapers.md](tcpapers.md) already shows is not what a card's cuBLAS does (on an RTX 3060: two halves of
  32 at K = 64). Their tables are not in the paper and no code is released, so there is no rule to implement; a card (GB300, GB200, H100, RTX 3060) with their
  +L / -L / r probe at each K is what would give one. Not changed.
- A cuBLAS 13 defect they report (nvjet split-K at very deep K drops the tail, 60 of 110,813 GB300 shapes) is a library bug; we make no claim.

## Khattak and Mikaitis v4, and Valpey: what is still not in the simulator

- **`tcgen05.mma` `.kind::f8f6f4` on B200** (section 4.1.7, table 3): N_FMA = 32, 25 fractional bits (nEab = 2), truncation, f32 output; the H100, H200 and
  Ada FP8 cores keep 13. The simulator keeps the sequential sum for it. This is `documented` and there are **no recorded vectors** for it (the FP8 sets they
  recorded on the B200 are `mma.sync`, which ptxas turns into f16 `HMMA`: [fp8-vectors.md](fp8-vectors.md)); whether C is inside the block or added last, and
  whether the f32 result is cut to 24 bits, is not stated in the text (the MATLAB `B200TC.m` puts C inside the alignment). The rule would be one block of 32,
  grid 26, C inside, result to 24 bits, for `tcgen05` dense `e4m3` and `e5m2` only, in both engines (the `UTCQMMA` path and the PTX interpreter's `tcgen05.mma`
  tile paths), behind a new profile key. It was **not implemented** here: it has no recorded data or card behind it, and the change cannot be built or run
  on this machine. **Needs a B200 (one `tcgen05` FP8 kernel with a Tensor Memory harness, 5,000 vectors) before it is worth the code.**
- **RTX PRO 6000 `mma.sync` FP8** (4.1.8): "identical to B200", i.e. the same 25-bit block of 32, through `QMMA`. Our RTX PRO 6000 Blackwell Server Edition
  measured something else (the exact sum cut toward zero; 18 of 27 forms bit for bit: [matrix-numerics.md](../matrix-numerics.md)). Measured data stays; this
  is a **conflict**, listed in [fp8-vectors.md](fp8-vectors.md) and not resolved by this paper. A card's own FP8 vectors, one more 5,000-vector file recorded
  on an RTX PRO 6000, would settle which of the two descriptions fits.
- **Valpey et al.**: no new claim; their Volta/Turing 4-product, no-extra-bit rule is `m8n8k4` (measured on a T4 and a V100), their Ampere 8-product, one-bit
  rule is ours, and their 4-extra-carry-bit claim for 9 terms is "not testable as stated" (an exact sum has no carry to lose).

## Non-determinism sources the papers name, and what the simulator does

| Source | Paper | Simulator |
|---|---|---|
| Order of the products inside one tensor-core instruction | Hawkeye 5.2: none (a group, no sorting); Taming 3.2.1 | none: one exact sum per chunk |
| Chunk boundaries (8 / 16 products, C in the first) | Hawkeye, Khattak | the `Ampere` / `Hopper` rules |
| Accumulation across instructions (`instruction_k`, K loop, `use_fast_accum`) | Taming 3.2.2 | per-instruction rounding in order, as an engine runs the kernel; `use_fast_accum` is not modelled for FP8 beyond the rules in [fp8-vectors.md](fp8-vectors.md) |
| Split-K, tile shape, cuBLAS kernel choice | Taming 4 | **not modelled** (cuBLAS emulation is one chain); needs cards |
| Atomics order in a reduction | not studied by either paper | not a tensor-core matter; [../exact-threads.md](../exact-threads.md) says what order blocks run in |
