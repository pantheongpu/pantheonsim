# SFU-Sim (arXiv 2611.13879) against our MUFU model

Haozhi Xie and Tao Su, "SFU-Sim: Bit-Exact Reverse Engineering of NVIDIA MUFU and Validation of PTX Paths", arXiv:2611.13879, 2026-11-10.
Read in full on 2026-12-08 (PDF text), with the files of https://github.com/hzX40000000/SFU-Sim (MIT) listed below. Words as in
[architecture-papers.md](architecture-papers.md): **measured** (a card of ours printed it), **documented** (a paper or data set says it),
**inferred**, **unknown**. The model is [mufu_model.hpp](../../include/vgpu/exec/mufu_model.hpp), fitted to an RTX 3060 and described in
[math-functions.md](math-functions.md).

arXiv 2606.00279 (N. Cankaya, "Bit-Exact AI Inference Verification Without Performance Tradeoffs", CC BY 4.0) is cited by SFU-Sim as the work
that stored MUFU outputs of whole input ranges as GB-scale lookup tables. It makes no ULP claim about MUFU and gives no rule we could take; its
code is https://github.com/NaciCankaya/hardware_rounding_error_predictor. Nothing was taken from it.

## What the paper claims

Bit-exact models of 12 MUFU forms (EX2, LG2, RCP, RSQ, SQRT, SIN, COS, TANH f32; EX2, TANH f16; RCP64H, RSQ64H) and, on sm_120 only, EX2.BF16 and
TANH.BF16, with **zero mismatches over every input** of each PTX path on an A100 (sm_80), an RTX 4060 Laptop (sm_89) and an RTX PRO 5000
Blackwell (sm_120), **with the same coefficients on all three** ("no per-device refitting"). The model is a table of quadratics
(`c + b*l + a*S15(v)`, 64 or 128 segments), not a table of outputs. The coefficients are not in the paper and not in the repository's sources
(only prebuilt `lib/*.a`, `lib/*.lib`); the repository's recorded data is the A100 file below. No data for sm_89 or sm_120 is released.

## Claim by claim

| Paper (Table I, IV, Section III-IV) | Ours | Result |
|---|---|---|
| Same numerical core on Ampere, Ada, Blackwell | one model for all, **measured** on sm_75, sm_86, sm_89 (cards), **inferred** for sm_80, sm_90, sm_100, sm_120 | **new evidence once CI runs it** for sm_80: the A100's recorded rows and both half hashes are held to our model by `test_mufu_sfu_sim` (documented; result not known yet, see below). sm_120 (and sm_89) rest on the paper's statement only; their rows are not published |
| SIN/COS: 25-bit phase, top 2 bits quadrant, mirror by bitwise inversion (not 2^23 - p), COS advances the quadrant, 6+17 bit split, 64 segments, truncated square with partial products m+n >= 14 of a 15-bit `v = l >> 2` | the same: 25 fraction bits, `z ^ 0x7fffff`, `+ 0x800000`, `z[22:17]` / `z[16:0]`, `sq19` of the 17-bit x | agrees (their column 14 on `v` is our column 19 on `x`: `v = x >> 2`, weight 2^(m+n+4); both reproduce their respective cards) |
| Fixed point Q37 for SIN/COS | Y with 40 fraction bits, rows multiples of 2^-37 | same arithmetic (Q37 is the smallest scale that works; ours is a wider datapath holding the same values) |
| FMUL.RZ prescale by 0x3e22f983 before MUFU.SIN/COS | `FMUL.RZ x, 0.15915494` (the same float) | agrees in structure; the new test implements the multiply (cut toward zero, `.ftz`) and holds the model to all 80 A100 SIN/COS rows |
| 64 segments (6+17) for EX2, LG2, SIN, COS; 128 (7+16) for RCP; RSQ and SQRT two tables of 64 chosen by exponent parity | 64, 64, 64, 128, 2 x 64 | agrees |
| TANH: 11 binades from 2^-8 to 8, 51 coefficient sets, 17 to 21 index+x mantissa bits, `x` below, 1 from 8 | 11 binades, 51 rows, `kTanhBits` 0..4 index bits + 17 x bits | agrees (51 = our 51; 1+1+1+2+2+4+4+4+8+16+8) |
| "|x| <= 2^-8 -> x" | below 2^-8 the argument; at 2^-8 the table | same bits: our row 0 gives 2^-8 exactly (c0 = 2^32 at Q40), and the RTX 3060 and the A100 both return 2^-8 for 2^-8 (`3b800000`, half `1c00`) |
| FP32 results truncated, **except RCP and RSQ, which round to nearest even** | every result cut; RCP, RSQ, SQRT, EX2 carry a per-operation constant in c0 (`RCP 0x1f9c`, `RSQ 0x7ffe`, `SQRT 0x7fff`, `EX2 0x5f88` in 2^-17 ulp) | **different description, same bits on the cards we have**: our constants are not half an ulp (0x10000), they are a fitted bias with a cut, and the model matches the 3060 on all 2^32 operands. The A100 rows (rcp, rsqrt, 40 each) are in the new test. We cannot say whether their RNE form and our bias-and-cut form are equal on every operand without their coefficients; nothing was changed |
| EX2: x >= 128 -> +inf, x <= -128 -> +0, zero/subnormal -> 1 | `|x| >= 256` bypass, the 128 case falls out of the exponent arithmetic | agrees (checked in the test: 128, -128, 3.4e38, subnormals) |
| Subnormal results of EX2 and RCP flushed | flushed (`pack`) | agrees; TANH keeps a subnormal argument (paper: `x` below 2^-8 returned) as we do |
| NaN output is always `0x7fffffff` | `kNaN` | agrees |
| Special values (RCP, RSQ, SQRT, LG2, SIN, COS) | same table | agrees on each entry (test lists them) |
| FP16: widen to FP32, truncate the result toward zero; NaN is `0x7fff`; BF16: widen by shift, keep the high 16 bits, NaN `0x7fff`; the high 16 bits of the register are zero | `eval_f16`, `eval_bf16`: the same | agrees. BF16 was **measured on an H100** by us; the paper's sm_120 result is the first statement for Blackwell |
| RCP64H / RSQ64H: pad the 20 mantissa bits with three zeros, run the FP32 model, keep the top 20, low word zero | `rcp64h`, `rsq64h` on `m << 3`, result `>> 3` | agrees in structure; the A100's 19 rows an operation (`0x4008... -> 0x3fd55555`) are in the new test |
| ex2.approx.f32 (not `.ftz`) below -126: `x * 0.5`, MUFU, square | same (math-functions.md, PTX forms) | agrees |
| lg2.approx.f32 on a subnormal: `x * 2^24`, MUFU, -24 | same | agrees |
| rcp.approx.f32: scale in {2^24, 2^-2, 1} applied before and after | `s = 2^24` / `0.25` / `1`: `s * MUFU.RCP(x * s)` | agrees |
| rsqrt.approx.f32 subnormal: `x * 2^24`, result `* 2^12`; sqrt.approx.f32: `x * 2^24`, `* 2^-12` | `4096`, `2^-12` | agrees |
| `rcp.rn/rz/rm/rp.f32`, `sqrt.rn/rz/rm/rp.f32` (non-`.ftz`): SASS takes an initial MUFU estimate and refines it, the result is the correctly rounded one | IEEE-correct division and square root with the rounding mode | agrees in effect (the final result is by definition the exactly rounded one); the paper only validates the final bits on the A100 (the intermediate MUFU is not independently checked) |
| f16x2: two independent MUFU.F16 packed | two of `eval_f16` | agrees |

## What changed

* `nvidia/tests/data/mufu/sfu-sim.a100.vectors.txt` (new, 90 KB, MIT, notice in [THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md)): the paper repository's
  A100 rows, reduced by [tools/numerics/sfu_sim_import.py](../../tools/numerics/sfu_sim_import.py): all 40 operands of each of eight f32 paths, 19 of each f64 path,
  every 16th half pattern of ex2.approx.f16 and tanh.approx.f16, and the FNV-1a hash of all 65,536 results of each. **documented**, not measured:
  we did not run an A100 for it (the A100 of 2026-11-15 ran the matrix probes only).
* `tests/unit/test_mufu_sfu_sim.cpp` (new, no framework, `ctest` name `test_mufu_sfu_sim`): the model against those rows and hashes, and the paper's special-value
  statements. It was written but **not run** (no tests on the WSL machine; CI runs it).
* The model is **unchanged**. No statement of the paper contradicts a measured value of ours, and the paper gives no table, coefficient or rule we lack.

## What could not be verified

* Whether the test passes: not run here. Every vector was read against the model's code by hand (special values, the prescale), but the 64 sin/cos rows, 40 rows an
  operation and two 65,536-entry hashes were not computed. A failure is information about sm_80, not about the test's wiring: if the f16 hash differs, the
  A100 half units differ from the 3060's and `docs/numerics/math-functions.md` is wrong to say the architectures agree.
* The A100's rows are 40 operands an f32 path. They check the structure (index, constants, special values) but not every segment; the paper's "zero mismatches over 2^32"
  is a claim we cannot reproduce without their library (a binary). Running `lib/libmufu_model.a` was not done: it is a prebuilt binary from an unverified source.
* sm_89 and sm_120: no rows published. Our L4 (sm_89) agrees with the 3060 on `mathfn` lines (math-functions.md), which is weaker than all inputs.

## What needs a real card

* An A100 (or any sm_80 part) with `tools/numerics/mufu-card-run.sh`: the full 2^32 hashes would turn "documented, 40 rows" into measured for sm_80.
* A Blackwell card (sm_100 or sm_120) with the same script and the half and BF16 hashes (`tools/numerics/mufu_probe.cu --f16 --hash16`): the paper says BF16 on sm_120 and
  the f32 core are the same; our Hopper and Blackwell profiles still say inferred.
* Not new, but the paper does not settle it: Hopper (sm_90) FP32 MUFU. We measured BF16 there, and the f32 core was never hashed on an H100.
