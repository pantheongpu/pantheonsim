# Round 3 (branch `xv-int3`, cut from `xv-int2`)

## 1. NaN canonicalisation of plain f32 arithmetic (`--nan canonical|hardware`, default canonical; `XV_NAN` for the shim)

NVIDIA's f32 `add/sub/mul/fma/div.rn/sqrt/rcp/min/max/cvt...` return the canonical NaN 0x7fffffff for every NaN result; AMD keeps a payload (and invents 0xffc00000 for `sqrt(-1)`).
Every f32 result of those ops now goes through `x = |bits| > 0x7f800000 ? 0x7fffffff : bits` on the integer bits (the first attempt, a float-domain `select isnan`, was folded
away by LLVM because NaN payloads are "unspecified"). Cost: 3 integer ops per f32 FP instruction (`--nan hardware` removes it).
**f64 is deliberately left alone**: the first version canonicalised f64 too and made r1's `fp64_ops` WORSE (8 -> 2 identical buffers): on the A10G an invalid f64 operation gives
0xfff8000000000000 and a propagated NaN keeps its payload, exactly what AMD's hardware does.
Result on r1's `fp_ops` buffers (`results/int3_r1_fp.md`): `fp_ops` 26/26 identical (10/26 before this round), `fp64_ops` 9/9 (8 before), `fp_ops_fast` 25/26, `fp_ops_ftz` 25/26;
the one left is `cvt.ftz.f64.f32` of a NaN. Sweeps over 2^32 pseudo-random operand pairs, A10G vs RX 6800 through the shim, all 0 differing blocks: add, sub, mul, div.rn, min, max, fma(3 operands),
`.sat` forms of add/mul/fma (f32).

## 2. Half leftovers (all card-tested with the same hash sweeps; `results/round3_sweeps.txt`)

* `.sat` on f32/f16/f16x2 add/mul/fma: clamp to [0,1], NaN -> +0 (`add.sat.f32`, `mul.sat.f32`, `fma.rn.sat.f32`, `add/mul/fma.rn.sat.f16`, `add.rn.sat.f16x2`): 0 mismatches.
* `setp.{lt,le,gt,ge,eq,ne,ltu,leu,gtu,geu,equ,neu,num,nan}.f16` over ALL 2^32 pairs of 16-bit patterns, results packed in one word: 0 mismatches (selp is the existing integer path).
* `fma.rn.bf16x2`: 0 mismatches (lane-wise exact helper). `add/mul.rn.bf16(x2)` are implemented through the same exact fma (add = fma(a,1,b), mul = fma(a,b,-0)) but are
  **untested on a card**: ptxas 13.2 rejects them for sm_86 ("requires .target sm_90 or higher"), and the only NVIDIA card here is an A10G.
* Contraction of plain half `mul.f16` + `add.f16` (no `.rn`): measured on the A10G by `muladd_plain_f16` (plain pair) against `muladd_rn_f16` (explicit .rn pair, never fused): the plain pair IS fused into an
  FMA by ptxas (the translator without contraction mismatched 3.4M of 4.2M blocks; the .rn pair matches the unfused lowering). The f32/f64 contraction rule (round 1) now covers f16: 0 mismatches. bf16 plain pairs are not measurable on sm_86.

## 3. vprintf leftovers (`cuda_tests/printf_test2.cu`, byte-identical to the A10G)

* `%s` with a device pointer: the call site copies up to 63 bytes of the string into a 64-byte slot of the record (loop in the translated kernel); host prints it.
* `*` as a field width (`%*d`, `%-*d`): the width is an int argument, substituted on the host. NVIDIA does NOT support a `*` precision (`%.*f`, `%*.*f` print literally), so the translator rejects it (one-line error) rather than guess.
* Ordering: the ring is also drained after a synchronous `cudaMemcpy` and `cudaEventSynchronize` (not only `cudaDeviceSynchronize`/`cudaStreamSynchronize`/reset/exit): the test's "after memcpy" and "after event" host lines come out in the same order as on the A10G.
* Ring full: records that do not fit are dropped and the shim prints one notice on stderr (`device printf ring full`); a record that did not fit leaves a gap and later records may be lost with it. **Untested** (no test fills 1 MiB), NVIDIA's own behaviour on overflow (it overwrites) is also unmeasured here.
* The generic-pointer copy needs `flat_load_ubyte`, which was not in the launch-gate vocabulary: added through `host/vocab_seed.hip` (hipcc code with a shared-or-global pointer, run once on the card).

## 4. mma spike: tf32 `m16n8k8` and f16 `m16n8k16` (f32 accumulator), Ampere rule, emulation versus the real tensor core

Spike only (`mma/`): `common.h` has the deterministic case generator and the emulation of pantheonsim's measured Ampere rule (tc_ampere.hpp `chunk_finite`/`chunk_special`) in pure
integer arithmetic: K cut into chunks of 4 (tf32) / 8 (f16) products; per chunk, exact products + accumulator aligned to the largest frame position (`exp(a)+exp(b)+1`, exponents clamped at -14 f16 / -126 tf32, zero terms
excluded, accumulator's own frame = leading bit + 1 with a floor, zero-accumulator floor), terms truncated toward zero at 2^(top-25), summed exactly in a 32-bit integer, truncated toward zero to f32 (subnormal grid, overflow to inf,
zero sum = +0); NaN/Inf decided as IEEE on exact products (canonical NaN 0x7fffffff). `mma_ref.cu` issues the real `mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32` and `m16n8k16...f16.f16.f32` on the A10G with the documented
fragment layouts; `mma_emu.hip` is the emulation as a hipcc kernel for gfx1030 (one thread per output element, direct operand addressing: NOT the warp-fragment mapping, NOT produced by the translator; that is the missing translator work).
Inputs (6 classes x 2 kinds): 0 narrow exponents, 1 wide exponents, 2 cancelling product pairs next to a tiny accumulator, 3 subnormals mixed with normals, 4 specials (inf/NaN/zeros), 5 full exponent range
(f16 1..30, tf32 1..254); random sign/mantissa, accumulators with full 23-bit mantissas. Compared per case (128 outputs hashed).

Result (`results/mma_spike_200k.txt`; first run with 20,000 cases per class gave the same): **12 runs x 200,000 mma = 2,400,000 mma = 307,200,000 output elements, every one byte-identical to the real A10G tensor core**
(tf32 m16n8k8 and f16 m16n8k16, classes 0-5, including cancellation, subnormals, large exponent spread, NaN/Inf/zero operands and accumulators). Caveats: random cases are not a proof; the A10G is the only card;
the f16-accumulator form, bf16, other shapes, `.satfinite`, sparse forms and wmma are not covered; the emulation rule is pantheonsim's (measured on RTX 3060/A100/A10G), so a match also confirms their model on 307M more results.

Cost on gfx1030 (hipcc -O2, `scripts`-less static count of the fully unrolled per-output kernel, finite and special paths together): tf32 m16n8k8 about 1,150 VALU/SALU instructions per output element,
f16 m16n8k16 about 2,100. One wave32 produces 4 outputs per lane per m16n8 tile, so roughly 4.6k (tf32) and 8.3k (f16) wave instructions upper bound per mma (the special-value path is skipped at run time when no NaN/Inf is present).
Measured throughput of the spike kernel on the RX 6800 (kernel + sync, 200,000 cases per launch): about 50-60 M tf32 mma/s and 32-36 M f16 mma/s (m16n8k16) (at 20,000 cases per launch 14-30 M/s; a real tensor core does tens of billions per second). The
sequential f32 sum (`acc += a*b`) matches the card on 0 of 20,000 mma in class 1 for both kinds, so the test discriminates.
Next steps if wanted (each ~1 round): lowering `mma.sync` in the translator (fragment layouts into per-lane registers + cross-lane exchange or LDS staging), the other shapes (k4, k16 tf32, bf16, f16 accumulator with round-to-nearest-even), Hopper numbers as an option, and a faster formulation (sort of the 8 products by frame position once per row).

## 5. Regression on the final tree

Fresh stage of the shim, all of it re-run: r1 `tools/xvrun.py` 23/23 (fp_ops 26/26, fp64_ops 9/9, fp_ops_fast and fp_ops_ftz 25/26 + 1 NaN-payload buffer); r2 74-case matrix text identical to the previous rounds;
M1 11/11 comparisons and `probe_run` 15 of 15 byte-identical; benchmarks (canonical zero-heap 3-way pass, `results/bench_3way.md`) unchanged: everything identical except srad_v2 (out-of-bounds read in the benchmark);
all 61 MUFU/half/NaN/sat/setp sweep forms of rounds 2 and 3 re-run on the final tree (`results/round3_sweeps.txt`): 0 differing blocks each; text unit tests 44.
