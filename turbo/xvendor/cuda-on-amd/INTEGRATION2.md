# Follow-up round (branch `xv-int2`, cut from `xv-integrate`)

Order of work as asked: (1) approximate transcendentals bit-exact, (2) f16/bf16, (3) %smid/%clock/%globaltimer, (4) vprintf; mma/wmma: note only.
Everything below was run on the A10G (reference) and on the RX 6800 through the shim; nothing pushed.

## 1. PTX `.approx` math, bit-exact (`ptxtrans/mufu.py`, `--mufu exact|fast`, default exact)

pantheonsim already has a bit-exact model of NVIDIA's MUFU unit (`include/vgpu/exec/mufu_model.hpp`, `mufu_tables.inc`, study in
`docs/numerics/math-functions.md`): second-degree polynomials per interval, fitted to an RTX 3060 over all 2^32 inputs of each instruction (A10G,
T4 and L4 print the same). I shallow-cloned the repo (`/home/user/.cache/pantheonsim-xvendor/psim/src`) and ported it:
`mufu_tables.inc` is copied unchanged; `ptxtrans/mufu.py` is a line-by-line port of the header to LLVM IR (integer arithmetic, tables as
`addrspace(4)` constants), and `emit_llvm.py` wraps each PTX form the way ptxas expands it around the one instruction (the table in the same
study: `rcp.approx.f32` = `s * MUFU.RCP(x*s)`, `sin.approx` = `FMUL.RZ x, 0.15915494` then `MUFU.SIN`, `ex2.approx` squares `MUFU.EX2(x/2)` below -126,
`div.approx/div.full` = `a * MUFU.RCP(b)` with the scalings, ...). `--mufu fast` keeps the AMD hardware instructions (`v_rcp_f32`, `v_exp_f32`, ...).
Forms: `rcp/rsqrt/sqrt/ex2/lg2` `.approx` with and without `.ftz`, `sin/cos/tanh.approx.f32`, `div.approx[.ftz]`, `div.full[.ftz]`, `rcp.approx.ftz.f64`,
`rsqrt.approx.ftz.f64` (MUFU.RCP64H/RSQ64H), `ex2/tanh.approx.f16[x2]`. The translator did not know `tanh` at all before.

Verification (`cuda_tests/mufu_sweep.cu`, `scripts/run_mufu.sh`): the program runs each PTX form (inline asm, so the exact PTX form is what runs) over
ALL 2^32 input bit patterns and writes one FNV hash per 1024 consecutive inputs; the A10G and the RX 6800 (through the shim, translated PTX) must agree on every hash.
Two-operand forms (`div`) use 2^32 deterministic pseudo-random operand pairs, not all 2^64.

| | before (`--mufu fast`) | after (exact) |
|---|---|---|
| 1024-input blocks that differ, per form (of 4,194,304) | see `results/mufu_before_fast.txt`: 4.1M of 4.19M for rcp/rsq/sqrt/lg2 (ftz and not), 0.37M ex2, 2.5M sin, 0.66M cos, all for tanh (not translated), all for div | **0 for all 19 forms** (`results/mufu_exhaustive_after.txt`) |
| mismatching inputs in 262,144 evenly spread inputs, max ulp (`results/mufu_before_fast_sample.txt`) | rcp 45k (1 ulp ftz; far more in the subnormal scaling of the non-ftz form), rsq 20k, sqrt 10k, ex2 9.7k (2 ulp), lg2 66k (2 ulp), sin 203k (huge near zeros), cos 38k, div 58k, rcp64 16k | 0 |

So every one of the 19 forms matches the A10G on every one of 2^32 inputs (the two-operand ones on 2^32 sampled pairs). Residual honesty: the
reference is one A10G (the study says T4/L4/3060 agree; Hopper/Blackwell were not measured by anyone); a hash match is a match with probability 1 - 2^-32 per block
of 1024; NaN results: the unit returns 0x7fffffff, the division's final multiply is canonicalised the same way (without that, div differed only in NaN payloads).
Cost: the model is table driven, about 100-300 integer instructions per call instead of one; fine for correctness, not for speed (use `--mufu fast` for speed).
`.approx.f64` non-ftz forms and `rsqrt.approx.f64` (RSQ64H + a correction step the study describes only loosely) keep the old lowering.

## 2. f16 / bf16 on gfx1030

Types `f16`, `bf16`, `f16x2`, `bf16x2` (LLVM `half`, `bfloat`, `<2 x half>`, `<2 x bfloat>`; gfx1030 has v_pk_*_f16 but no bf16, the backend legalises). Added:
`add/sub/mul/fma/neg/abs/min/max` (.f16, .f16x2, `fma.rn.bf16`), `cvt` f32 <-> f16/bf16, `cvt.rn.f16x2.f32`/`bf16x2` (packed), `cvt.f32.bf16`,
`ld/st .b16`, `mov.b32 {a,b}` (already), `ex2/tanh.approx.f16[x2]` through the MUFU model (widen, f32 unit, cut toward zero, mufu_model.hpp `eval_f16`).
Two NVIDIA behaviours had to be copied: every NaN result of half arithmetic is the canonical 0x7fff (AMD keeps a payload; `cvt.f32.f16` of a NaN gives 0x7fffffff,
`cvt.f32.bf16` is a shift and keeps the payload), and `fma.rn.bf16` has no AMD instruction: LLVM's f32 promotion double-rounds (1 ulp off in 5 of 1024 inputs of
one block), so it is computed as exact product + TwoSum + round-to-odd + one rounding.
Verification, same method (exhaustive/sampled hash sweeps, `results/half_exhaustive_after.txt`): 23 forms, 0 differing blocks: scalar one- and two-operand
forms over ALL 2^32 operand pairs / all 2^32 float patterns for the cvts; `fma.f16` and `fma.bf16` over 2^32 samples of the 2^48 triples; packed forms over 2^32 pseudo-random register pairs.
Not done: `add/mul.bf16` (sm_90 only PTX), `.ftz`/`.sat` variants, `fma.rn.bf16x2`, `ex2.approx.ftz.bf16` (sm_90), half comparisons/selp (the `setp.f16` path was not tested on card), contraction of half mul+add.

## 3. %smid, %nsmid, %clock, %clock64, %globaltimer

`%nsmid` = 30 (the WGP count the shim reports), `%smid` = linear workgroup id mod 30, `%clock/%clock64` = `s_memtime` (what hipcc's `clock64()` uses),
`%globaltimer[_lo/_hi]` = `s_memrealtime` (100 MHz) x 10 ns. All are nondeterministic on the card too; `%gridid` and the rest stay unsupported. Test
`cuda_tests/timers.cu` prints invariants only (smid < nsmid, clocks advance by plausible amounts, globaltimer monotonic and consistent between its 64- and 32-bit forms):
byte-identical on both (`all-lanes-invariants=0xff`).

## 4. vprintf (device printf)

The call site appends a record to a 1 MiB module global ring (`xv_printf_buf`) with an atomic add; the format string is a PTX constant, so the translator
copies it into the record and computes the argument block size from it (vprintf ABI: arguments aligned to their size). The shim drains every loaded module's ring after
`cudaDeviceSynchronize`, `cudaStreamSynchronize`, `cudaDeviceReset` and at exit, and formats the records with `snprintf` on the host. `cuda_tests/printf_test.cu`
(ints in all bases and widths, long long, double with %f/%e/%g/%a, float promoted, %c, %%, mixed order, several blocks) is byte-identical to the A10G.
Not done: `%s` (device strings), `*` widths, `%zu` (NVIDIA prints it literally), a full ring (records are dropped; NVIDIA's buffer is 1 MiB by default and also drops/overwrites), draining on
plain synchronous `cudaMemcpy` and events (output then appears at the next sync), ordering between different threads (not defined on the card either), printf from kernels in a module that is
translated whole with `--keep-going` (works: the ring is per code object).

## 5. mma / wmma: what a software version would have to reproduce (no code)

gfx1030 has no matrix cores (WMMA/MFMA start at gfx11/gfx90a), and NVIDIA's tensor-core sums are not IEEE-sequential `acc += a*b`. pantheonsim measured the rule on cards
(`docs/matrix-numerics.md`, `include/vgpu/exec/tc_ampere.hpp`): K is cut into chunks of L products (Ampere: 8 for f16/bf16, 4 for tf32; Hopper 16/8); a chunk's exact
products and the accumulator are aligned to the largest exponent `top` among them, each term truncated (toward zero) at 2^(top-G) (G = 25 Ampere, 26 Hopper), the truncated terms are summed
exactly, and the chunk sum is cut toward zero to f32 (round-to-nearest-even if the accumulator is f16); that is the next chunk's accumulator; product frame position = exp(a)+exp(b)+1
with exponents clamped at the smallest normal; zero terms take no part (but a chunk starting from a zero accumulator has an exponent floor); f32 results below 2^-126 are cut onto the
subnormal grid; zero result is +0; NaN canonical. A software mma on RDNA2 therefore needs: the fragment layouts of mma.m16n8k16 (and k8, tf32 k4/k8, and the wmma shapes that compile to them),
a per-chunk integer alignment-and-truncate summation (not an FMA chain: FMA rounds every step), the per-architecture (L, G) pair (the A10G is sm_86 = Ampere), f16 and bf16 and tf32 input
decoding with subnormals, and the NaN/inf rules. The same chunked sum can be done with 64-bit integer adds per chunk (about 8 products), so it is exact but slow (an m16n8k16 is 16*8*16 = 2048 products
per warp); 8-bit/4-bit integer mma forms are exact wrapping sums and easy. Open question before any code: whether to match Ampere or Hopper (the card decides, so the translator would need the target card's rule as an option).

## 6. Regression on the final tree (A10G reference, RX 6800 through the shim; nothing weakened)

* r1 `tools/xvrun.py`, 23 tests: 23/23. The `fp_ops`, `fp_ops_ftz`, `fp_ops_fast` tests had 6, 6 and 9 buffers that were only "within the ULP policy" (the approximate math); now all are IDENTICAL or
  differ only in NaN payloads (`results/int_r1_tests.md`; identical 4 -> 10, 3 -> 9, 3 -> 12; ULP-policy buffers 6/6/9 -> 0). The remaining NaN-payload cases are plain f32 `add/mul` of a NaN
  operand (NVIDIA returns 0x7fffffff, AMD keeps the payload): a switch that canonicalises every f32 arithmetic NaN is a small follow-up (one select per FP op; not done, it costs ALU time everywhere).
* r2 warp matrix, 74 cases: text identical to r2's and to the previous round's (strict 65 + the 4 documented strict rejections, trust/check/wave64 69/69; only the 2 informational warpid cases differ).
* M1 (`scripts/run_m1.sh`): the 9 old regression comparisons plus `printf_test` and `timers`: 11/11 byte-identical; `probe_run` (the 15 typical nvcc kernels): **15 of 15** byte-identical
  (was 13: `k_math` is bit-exact now, `k_printf` runs). The same `probe_run` built with `-use_fast_math` is byte-identical too (`results/`-less manual run, both outputs equal).
  The translator probe translates 15/15 (`results/translator_probe.txt`).
* Benchmarks (`bench/run_z.sh`, canonical zero-heap pass): same as the previous round: all PolyBench and Rodinia programs identical to the A10G except `srad_v2` (out-of-bounds read in the benchmark).
* Text unit tests: 44.
* One regression found and fixed on the way: a new emitter helper named `_sel` shadowed `WarpOps._sel` in warp.py (whole r2 matrix failed to assemble with `'%t57' defined with type 'i32' but expected 'float'`); renamed `_fsel`. The text tests did not catch it (they never run `opt`), the matrix did.

## 7. What is left

* NaN payloads of plain f32/f64 arithmetic (see above): 0.5 round with a switch; would make all of r1's `fp_ops` buffers IDENTICAL.
* MUFU: `rsqrt.approx.f64` non-ftz, `.approx.f64` division helpers, `ex2/tanh.approx.ftz.bf16(x2)` (sm_90+), `tanh.approx.bf16`: 0.5 round (the model has bf16 forms: `eval_bf16`). Other cards (Hopper/Blackwell MUFU): nobody has measured them; if they differ, the table is per-profile in pantheonsim.
  Speed: the exact forms are 100-300 integer instructions each; a faster implementation of the same table is possible (1 round) if a program is dominated by `expf`.
* Half: `add/mul.bf16` (sm_90), `.sat`/`.ftz` variants, half `setp/selp`, `fma.rn.bf16x2`, half contraction rules (not measured on ptxas), `wmma` (see section 5).
* vprintf: `%s`, `*`, draining on plain sync memcpy/events, an overflowing ring (dropped); 0.5 round.
* mma/wmma: section 5; 3-4 rounds for a first correct version (layouts + chunked truncating sum + the Ampere/Hopper rule as an option), more for speed.
* All the items of INTEGRATION.md section 8 that this round did not touch (launch-gate vocabulary growth, wave64 through the shim, library forwarding, other boards).
