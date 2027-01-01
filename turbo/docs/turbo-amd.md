# CPU turbo on the AMD (ROCm/HIP) path

Status (2026-11-23): **inventory done; one target built (patch `0010`); the rest is already native or is listed below with the reason it was left. Whole ROCm programs measured in round 6 (below): only a program that calls `__sinf` or `__cosf` gains, 1.46x; programs that call `expf`, `logf` or `tanhf` are within 6% of simple, and `sinf`/`cosf` programs gain nothing.**
Companion of `turbo/docs/turbo-cpu.md`, which covers the NVIDIA (SASS) executor. Supported ROCm releases are 6.4 and 7.x.

## Short answer

Before this work `--mode turbo` changed nothing for a ROCm program on a CPU. That was checked in the code, not assumed: the AMD tier
(`engine/amd/src/gcn_tier.cpp`) reads only `simd::enabled()` and `simd::level()`, and no file under `engine/amd/` includes `tc_ampere.hpp`,
`mufu_model.hpp` or reads a kernel from the `simd::Kernels` table that turbo replaces.

The reason turbo has much less to do here than on the NVIDIA path is the arithmetic itself. AMD's instructions are IEEE operations (a fused
multiply-add is one rounding, a matrix sum is a plain sum), so the engine already runs them as the host's own instructions and gets the same bits.
The NVIDIA engine models units that are not IEEE (the tensor-core sum, the `MUFU` unit, the `FCHK` division idiom), and that modelling is what turbo
removes there. On the AMD path only one group of instructions was not native: the four transcendental functions, which simple mode computes with
64 libm calls a wave. Turbo now runs them on the special-function kernels it already had.

## Where the time goes (ranked by cost x frequency)

Costs are for one execution of a 64-lane instruction on one host thread. They are the engine's own measurements (Ryzen 9 9950X, shared host), from
`engine/docs/perf-design/rounds/04-speedup-branches-tier2-amd-tier.md` unless another file is named. An ordinary vector instruction costs 190 to 300 ns
there. "Exact" means the same bits as simple mode.

| # | Place | How it runs now | What it costs now | Native replacement | Evidence | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `v_sin_f32`, `v_cos_f32` | **Not native.** libm `sin`/`cos` of the angle in a double, one call a lane (`gcn_tier_kernels.inc`, `k_fsin_*`, `k_fcos_*`) | 1504 ns, 5 to 8 times an ordinary instruction; glibc's `sin` is 11.9 ns a lane | The turbo `SIN`/`COS` kernels (8 or 16 lanes an instruction; the angle is already in turns in both instruction sets) | 35% of the time of the Pantheon workload `rope_stress`. A bit-exact vector sine was tried upstream and was slower than glibc (18.7 against 11.9 ns a lane), so no exact fix exists | **Built** |
| 2 | `v_exp_f32`, `v_log_f32` | **Not native.** libm `exp2f`/`log2f`, one call a lane (`k_fexp`, `k_flog`) | Not measured upstream as an instruction | The turbo `EX2`/`LG2` kernels | Low frequency in the measured programs: 6 profile samples in HeCBench `bilateral`, "no program of the set spends measurable time there" (`rounds/10-rounds-sp19-sp27.md`). Upstream left it because a bit-exact port must reproduce glibc on every CPU | **Built** (same adapter as #1, no extra kernel) |
| 3 | Matrix: `v_mfma_*` (CDNA), `v_wmma_*` (RDNA3/4, gfx1250), sparse and scaled forms | **Native.** Operands decoded to doubles eight lanes at a time (F16C), the whole tile summed in k order with AVX2 multiply and add, four doubles wide (`gcn_matrix_kernels.cpp`, `mfma_math.hpp`). The f64 form is one hardware FMA a term | 348 to 1855 ns for the common MFMA forms (`16x16x16_f16` 582 ns: 4096 multiply-adds), 1242 ns for RDNA3 WMMA | A fused or 512-bit sum would save part of the kernel only | The most frequent expensive instruction: 61% of hipBLASLt's time, 84 to 93% of the tensor workloads. But it is already one host multiply and one add a term. On the NVIDIA side the fused 256-bit tile kernel measured 0.73x to 1.0x of the unfused one on Zen 5 (`turbo/docs/turbo-cpu.md`), because the sums are chains of dependent additions | **Not built.** No gain is shown; see "Not built" |
| 4 | Packed f16: `v_pk_fma_f16`, `v_pk_add_f16`, `v_pk_mul_f16`, `v_dot2_f32_f16` | **Native.** F16C conversions and the FMA unit, eight lanes at a time (`packed_math.hpp`) | 148 to 261 ns (was 2304 to 3103 before that work) | none needed | 69 to 77% of three Pantheon workloads before the upstream fix, which was bit exact | Nothing to do |
| 5 | f32 and f64 add, multiply, FMA, min, max, rounding, `v_rcp`, `v_sqrt`, `v_rsq` | **Native.** One IEEE instruction a lane, compiled for AVX2 + FMA (`gcn_tier_kernels.inc`: `vfmadd`, `vdivps`, `vsqrtps`) | an ordinary instruction | none | These are most of every float workload (`v_fma_f32` 72 to 95% of three workloads, `v_fma_f64` 88% of one) and already cost what a host instruction costs plus dispatch | Nothing to do |
| 6 | Division: `v_div_scale`, `v_div_fmas`, `v_div_fixup` (f32, f64) | **Native where it matters.** A row with no special lane is bit arithmetic and one FMA (`gcn_divide.hpp`, tier rows); a row with one goes lane by lane | 800 to 1200 ns before the tier rows; 0.24% of all the time then | Collapsing the compiler's whole sequence into one `vdivps` | It is about ten instructions, most of them ordinary multiply-adds. Collapsing them needs an idiom recogniser over several instructions and would change the instruction counters, for a quarter of a percent | Not built |
| 7 | Conversions: int to float and back, f32 to f64 and back, `v_cvt_f16_f32`, `v_cvt_f32_f16` | **Native or integer.** The integer and f64 forms are host conversions; the f16 ones are exact integer code a lane | 243 to 293 ns for the f16 forms | F16C | Already near an ordinary instruction. An F16C version would be bit exact, so it is a simple-mode speed-up for the public engine, not a turbo item | Not a turbo item |
| 8 | Scalar f16 arithmetic (`v_add_f16`, `v_mul_f16`, `v_fma_f16`, `v_rcp_f16`, ...) | **Not native, but exact work.** The interpreter, a lane at a time, through the compiler's software `_Float16` conversions (the baseline x86-64 build has no F16C) | 1182 ns for `v_add_f16` | F16C + FMA, as #4 | The fix would be bit exact (these are IEEE operations), so it belongs in the public engine as a simple-mode speed-up. Turbo's licence to differ buys nothing here | Not a turbo item; reported upstream-worthy |
| 9 | Packed bf16 (`v_pk_*_bf16`, gfx1250 only) | **Not native, but exact work.** The interpreter, a lane at a time, in double | Not measured | AVX512-BF16 or integer rounding, as the NVIDIA `HFMA2.BF16` kernel | gfx1250 only; no workload in the measured sets executes it. The exact result is one rounding of an exact double, so a faster exact version is possible | Not built: no evidence of use |
| 10 | FP8 / f8f6f4 matrix operands | Table lookup into doubles, then #3 | 1133 to 6116 ns | none | The decode is a 256-entry table; the sum is #3 | Nothing to do |
| 11 | f16 transcendentals (`v_sin_f16`, `v_exp_f16`, ...), the forms the tier refuses (an output modifier on gfx9 to gfx11, `v_sin_f32` and `v_cos_f32` on gfx1030 and, since round 37, gfx950) | The interpreter, libm a lane | Not measured | the same kernels as #1 | Rare: no measured program spends time there | Stay exact in turbo (known difference below) |

Float atomics and memory instructions are not arithmetic and are not in the table.

## What was built

Patch `turbo/patches/0010-cpu-turbo-amd.patch` and three new files. No new arithmetic kernel: the four functions run on the special-function kernels
of `turbo/files/src/simd/lanes_turbo_sfu.cpp` (the ones `MUFU` uses under turbo), through the same `Kernels::mufu` slot of the turbo table, at the width
`install_sfu` chose once at startup (AVX-512, or AVX2 + FMA; the choice honours `VGPU_TURBO_CPU_LEVEL`).

| File | What |
| --- | --- |
| `turbo/files/include/vgpu/simd/turbo_amd.hpp`, `src/simd/lanes_turbo_amd.cpp` | The adapter: calls the turbo kernel on 32 lanes at a time, then hands some lanes to the exact kernel (rule below). `amd_f32_kernel()` is what the tier asks; it answers null unless turbo is on. |
| `turbo/patches/0010-cpu-turbo-amd.patch` | `amd/src/gcn_tier.cpp`: where the tier picks the lane kernel of an f32 instruction when it decodes it, the four functions take the turbo kernel if `amd_f32_kernel()` gives one (one include, eight lines). `CMakeLists.txt`: the two turbo registrations of the unit test. |
| `turbo/files/tools/turbo-error/cases_amd.cpp` | Cases `amd.exp`, `amd.log`, `amd.sin`, `amd.cos`. |
| `turbo/files/tests/unit/test_turbo_amd.cpp` | The unit test, registered three times (simple, turbo, turbo at AVX2). |

**When it is on.** Only when the process was started by `vgpu-enterprise --mode turbo` (`VGPU_ENTERPRISE_MODE=turbo`, read once by
`turbo::cpu_turbo_enabled()`), the CPU has AVX2, FMA and F16C, and the tier uses its vector kernels (not `VGPU_SIMD=base` or `off`). The choice is made
when an instruction is decoded and is the same for the whole process; nothing is tested per executed instruction. On any other CPU, and in simple mode,
`amd_f32_kernel()` returns null and the tier keeps the exact kernel, so the patch changes no bit there. `VGPU_MUFU_EXACT=1` keeps the exact functions
under turbo for the AMD path too (it is the same gate as `MUFU`).

**Class preservation.** The turbo kernels follow the NVIDIA unit on special values (a subnormal is a zero, the NaN is `0x7fffffff`, a sine within 2^-25
turn of a zero crossing is a zero). The AMD instructions in simple mode are libm's. So the adapter does not use the kernel's answer for:

* any lane whose turbo result is a zero, an infinity or a NaN (this includes a result below the smallest normal number, which the kernels flush);
* for the sine and cosine, any lane whose angle is above 256 turns in magnitude (the range the ISA guides give for these instructions).

Those lanes are computed by the exact kernel, one lane at a time. Their class, the sign of a zero and the bits of a NaN are therefore simple mode's,
and the tier's NaN handling (hand the instruction back to the interpreter, or pass the kernel's NaN) is unchanged. Every other lane is a normal number
in both modes and within 4 units of the last place of simple mode's result.

## Known turbo differences on the AMD path

* The four instructions differ from simple mode by at most 4 ulp on lanes with an ordinary result (bound held in CI, below). Simple mode itself is
  not the card: an RX 6800 is up to 1 ulp from the correctly rounded result on these instructions and differs from it on 1.4% to 95% of inputs
  (`engine/docs/numerics/math-functions.md`). Turbo is neither closer to nor further from a card in any way that was measured.
* Instruction counters do not change: one instruction is still one instruction.
* Stay exact in turbo: the interpreter's copies of these instructions (a form the tier does not take: an output modifier on gfx9 to gfx11,
  `VGPU_AMD_TIER=0`), `v_sin_f32` and `v_cos_f32` on gfx1030 and gfx950 (the card's
  measured functions; gfx950 since round 37, `turbo/docs/engine-r37.md`), the f16 forms, and everything else in the table above.

## Results and verification

Run on the shared CI runners (`turbo` workflow, run ids in the pull request). Nothing was built or run on a developer machine, and no AMD card was used.

* **Error** (`turbo_error --force-level all`, cases `amd.*`, about 300,000 operands a case: every special-value class and a random spread): see the
  "Error bounds" table of `turbo/docs/turbo-cpu-results.md`; the measured worst errors are in the job summary of each run.
  Measured in run 44471445362 (a runner with AVX-512: every level) and again after the rebase in run 44514222961 (an AVX2-only runner), the same numbers: worst 1 ulp for `amd.exp`, 2 ulp for `amd.log`, `amd.sin` and `amd.cos`, no class change, 303,714 samples a case.
* **Unit test** `test_turbo_amd` (simple, turbo, turbo at AVX2): the tier runs the turbo kernel in turbo mode and never otherwise; in simple mode the
  four instructions give libm's bits; in turbo an inactive lane is not written and a special lane has simple mode's bits, at every kernel width.
* **Simple-mode regression**: `test_amd_gcn_tier_same_bits` restricted to the four instructions (tier against interpreter over the ISA corpora), built
  from the patched tree with no mode set.
* **Speed**: one 64-lane instruction through the tier's handler, timed by `test_turbo_amd` on the CI runner of run 44471445362 (a burst runner, an AWS x86-64 instance with AVX-512 and AMX; best of 5 runs of 20,000, a shared machine, one run): `v_sin_f32` 528 ns in simple and 129 ns in turbo (4.1x), `v_cos_f32` 542 and 127 ns (4.3x), `v_exp_f32` 178 and 119 ns (1.5x), `v_log_f32` 178 and 132 ns (1.35x). The exponential and logarithm gain little because glibc's `exp2f` and `log2f` are already under 3 ns a lane; what is left in turbo is mostly the handler. The same test on an AVX2-only runner (run 44514222961): sine 479 and 108 ns (4.4x), cosine 477 and 105 ns (4.5x), exponential 160 and 90 ns (1.8x), logarithm 161 and 97 ns (1.7x).
* **Whole programs, checked-in HIP programs**: the `hip` job of the `workloads` workflow runs the checked-in HIP programs of ROCm 6.4, 7.0, 7.1 and 7.2 in both modes. Runs 44475957458 and 44514227719: 24 programs ok and none failed in simple, the same in turbo. These programs are not known to execute the four instructions, so this shows that nothing else broke, not that the kernels ran.

## Whole ROCm programs (round 6, 2026-11-23)

### What hipcc emits (ROCm 7.2 and 6.4, measured by reading the assembly)

Each function was compiled alone in a kernel (`hipcc -O2 --offload-arch=gfx942 --cuda-device-only -S`; gfx90a and gfx1030 give the same picture) and its
vector instructions were counted. ROCm 6.4 and 7.2 differ by at most one instruction.

| Source | Instructions of patch 0010 emitted | Rest of the code | Reached by turbo? |
| --- | --- | --- | --- |
| `expf(x)` | one `v_exp_f32` | about 14 others: split `x * log2(e)` in two products, `v_rndne`, `v_ldexp`, two range checks | yes, that one instruction |
| `exp2f(x)`, `__expf(x)` | one `v_exp_f32` | 8 and 2 others | yes |
| `logf(x)` | one `v_log_f32` | about 13 others | yes |
| `log2f(x)`, `__logf(x)` | one `v_log_f32` | 7 and 13 others | yes |
| `tanhf`, `powf`, `erff` | one `v_exp_f32` each (`powf` also `v_rcp_f32`; with `-ffast-math` it has both `v_exp_f32` and `v_log_f32`) | 25 to 170 others | yes, one instruction among many |
| **`sinf(x)`, `cosf(x)`** | **none** | **110 to 120 vector instructions**: the library's range reduction and a polynomial, three or four branches | **no** |
| `sincosf`, `sinpif` | none | 38 to 125 instructions | no |
| `__sinf(x)`, `__cosf(x)` | one `v_sin_f32` or `v_cos_f32` | 2 others | yes |
| `sinf`, `cosf` under `-ffast-math` or `-fgpu-approx-transcendentals` | one `v_sin_f32` or `v_cos_f32` | 2 others | yes |
| `sqrtf`, `rsqrtf`, `1.0f/x`, `x/y` | `v_sqrt_f32`, `v_rsq_f32`, `v_rcp_f32` and the `v_div_scale`, `v_div_fmas`, `v_div_fixup` sequence | | native in both modes (rows 5 and 6) |
| `__half` fma, `__half2` fma, bf16 multiply | `v_fma_f16`, `v_pk_fma_f16`; bf16 is integer and float code (gfx942 has no bf16 arithmetic) | | native or exact work (rows 4, 8, 9) |

So a program built with the default flags and calling `sinf` or `cosf` (rotary embeddings, FFTs, Lomb-Scargle) never executes `v_sin_f32` or `v_cos_f32`:
patch 0010 does nothing for it. Only `__sinf`, `__cosf`, or a build with `-ffast-math` reaches the sine and cosine kernels. (The 35% of
`rope_stress` quoted above was measured on the NVIDIA path, where `MUFU.SIN` is what the CUDA library emits; it has no ROCm counterpart.)
A WMMA/MFMA program was not compiled in this inventory; the matrix instructions are native (row 3).

None of the checked-in HIP programs of `engine/amd/tests/hipcc/rocm/` (chevron, cooperative, pointers, printf, runtime, textures; ROCm 6.4, 7.0, 7.1,
7.2) contains any of the four instructions (their code objects were disassembled with `llvm-objdump`: 0 `v_exp_f32`, `v_log_f32`, `v_sin_f32`,
`v_cos_f32` in all 24), so the `hip` job of `workloads` shows that nothing broke, and nothing about speed. The CI toolchain image has no ROCm
(`hipcc`); the programs below are therefore built once on a developer machine with ROCm 7.2's hipcc and checked in
(`scripts/bench-programs/hip/bin/`, rebuild with `hip/build.sh`), as the engine does for its own HIP tests.

### The programs and the speed-up

`scripts/bench-modes.sh` with `SET=hip` (`scripts/bench-programs/hip.txt`): six programs, fixed work, each checks its own result against a double-precision host
reference, simple and turbo timed in alternating pairs (5 pairs, median), with a control pass (simple against simple, 3 pairs). Machine: the ent-perf
AWS rig, c7i.4xlarge, Xeon Platinum 8488C (Sapphire Rapids, AVX-512), one process pinned to one vCPU with its sibling idle, one simulator thread, a simulated
MI300X (gfx942). The kernel lanes run in AVX-512 (`install_sfu` chose it). Process CPU seconds of the whole program, host reference included.
Load average at the start of the timed pass 5.5 (other agents' jobs on other cores of the same instance); control noise (largest difference) 1.3%.

| Program | Calls | In its code object | Simple s | Turbo s | Speed-up (min..max) | Check in turbo |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `rope_fast` | `__sinf`, `__cosf`, rotary embedding, 17M pairs x 40 | 1 `v_sin_f32`, 1 `v_cos_f32` | 6.21 | 4.26 | **1.46x** (1.45..1.49) | PASS |
| `kernel_sums` | `expf` and `logf` per pair, Gaussian and log-distance sums | 1 `v_exp_f32`, 1 `v_log_f32` of 52 | 2.46 | 2.34 | 1.06x (1.02..1.07) | PASS |
| `gelu_tanh` | `tanhf` per element | 1 `v_exp_f32` of 44 | 6.68 | 6.70 | 0.99x (0.99..1.01) | PASS |
| `softmax` | `expf`, division, shared-memory reductions | 4 `v_exp_f32` of 149 | 5.06 | 5.36 | 0.94x (0.93..1.00) | PASS |
| `rope_precise` | `sinf`, `cosf`, the same rotary embedding | none, of 257 | 5.84 | 5.82 | 0.99x (0.98..1.01) | PASS |
| `stencil` (control) | none | none, of 27 | 6.45 | 6.44 | 1.00x (0.99..1.01) | PASS |

Every program passed its own check in both modes (worst error over its bound: 0.38 for `rope_precise`, 0.01 to 0.06 for the others, 0.00 for the
control). No turbo run failed. Raw table: the `bench-modes` summary format; command `SET=hip PAIRS=5 CONTROL_PAIRS=3 scripts/bench-modes.sh build/engine-build <dir>`
on the rig (no CI run id: the artifact quota of the repository was hit, and the rig is the quiet host). A first run on a CI runner
(`bench-modes` run 45260949211, Ryzen 9950X shared with other jobs, load 3.3, control noise 1.8%, work 10x smaller so 0.1 to 0.8 s a program,
5 pairs) agrees in order: `rope_fast` 1.72x, `kernel_sums` 1.11x, `gelu_tanh` 1.07x, `softmax` 1.03x, `rope_precise` 1.02x, control 1.02x. The
small programs are dominated by start-up and the host reference, so the rig numbers above are the ones to quote.

What the table says:

* **A ROCm program gains when it calls `__sinf`/`__cosf` (or is built with fast math): 1.46x here.** The sine and cosine instructions are the
  expensive ones of a short kernel in simple mode (one libm call a lane); in turbo they run on the vector kernel, and what remains is the tier's own dispatch, memory and
  address arithmetic. (A `perf` profile of the two runs was taken but its per-function shares are of different totals and were not used to split the saving.)
* **A program that calls `sinf`/`cosf` gains nothing, by construction** (`rope_precise` 0.99x): there is no instruction to speed up. `perf` of that program
  shows the tier's dispatch loop (`run_groups`, `h_f32_avx2`) and ordinary lane kernels; no libm.
* **`expf`, `logf`, `tanhf` programs: between 0.94x and 1.06x, i.e. nothing that can be claimed.** The instruction is one of 15 to 45 in the function, and
  glibc's `exp2f` and `log2f` are already about 3 ns a lane, so the turbo kernel has little to save (per instruction 1.35 to 1.8x in the unit timing
  above; with the other 14 instructions around it the share is 2 to 5% of the program). `perf` of `softmax` and `gelu_tanh`: `exp` is 1.8% of the simple run
  and the turbo kernel plus adapter 4.7% of the turbo run.
* An experiment that keeps the exact kernel for some of the functions (an environment variable added to the adapter for the experiment only, built on the rig, not kept;
  5 pairs, same rig, one process per run) put `softmax` at 0.97x with turbo exp and log, 0.99x with exp exact and 1.00x with both exact; `kernel_sums` at 1.05x with both turbo,
  1.04x with log turbo and exp exact, 1.02x with exp turbo and log exact, 1.01x with both exact; `gelu_tanh` at 1.00x to 1.01x in all four. Differences of 2 to 3% sit
  inside the pair-to-pair spread (up to 8% for `softmax`), so this shows the exponential is not worth its adapter, but not that removing it is worth a
  change. Patch 0010 is left as it is.
* The control is 1.00x and the three programs with no covered instruction are within 1% of it: turbo costs nothing where it has nothing to do.

### What would help, and was not built

The instruction that is missing from the patch's reach is not an instruction: it is `sinf`/`cosf` as hipcc's default library (the polynomial
described above, about 50 to 120 instructions a call). Two ways to cover it, both unbuilt: (1) recognise the library function in a code object by its
body (a hash of the function's machine code per ROCm release, 6.4 and 7.0 to 7.2) and run it as one kernel; this skips instruction counters for those
instructions, depends on four releases' code, and needs an error-bound row; (2) nothing at the instruction level can do it. The size of the prize is
unknown: this engine has no dynamic instruction counter for AMD programs (`VGPU_COUNTERS` prints nothing for gfx942), so the number of instructions a `sinf`
call executes was not counted. As a rough guide only: `rope_precise` takes 1.2x the time per element that `rope_fast` takes in simple mode, where `rope_fast`'s
two libm-based instructions cost several ordinary ones each, so the library path that runs for these angles is short (tens of instructions, not the 110 to 120
of the whole function). A hand replacement would save at most that, and turbo would still pay the dispatch of everything around it. It was not built because
nothing in the table says it would pay.

## Not built, and why

1. **Matrix sums (#3).** They are the largest share of time in tensor programs, but they are not an emulation: a 16x16x16 tile is 4096 host
   multiply-adds in about 0.6 microseconds, operand decode and write-back included. What is left to try is a fused or 512-bit kernel. The one
   measurement there is (the NVIDIA tile kernel on Zen 5) says the fused 256-bit form is no faster, and the AMD path would also need its operand
   decode rewritten from doubles to floats to gain from wider lanes. That is a speed experiment with an unknown result, and it cannot be measured
   without a quiet host. If it is wanted, the first step is a measurement, not a kernel: `amd_matrix_bench` (`engine/amd/tools/matrix-bench.cpp`) with
   `mfma_tile_f` swapped for the existing `mfma_tile_fma` on the f32 forms, on Zen 5 and on Sapphire Rapids.
2. **Scalar f16 and f16 conversions (#7, #8).** Their slowness is the baseline build's lack of F16C, not bit-exactness. A fix gives the same bits,
   so it should go to the public engine where simple mode gets it too.
3. **Division (#6).** A quarter of a percent of the time, and collapsing the sequence changes counters.
4. **Packed bf16 (#9).** No program in the measured sets runs it.

## Open questions

* Which ROCm programs customers run in turbo. The inventory's frequencies are from the engine's benchmark sets (Pantheon workloads, rocBLAS,
  hipBLASLt, MIOpen, HeCBench), not from a customer.
* Whether a 512-bit matrix kernel wins on a CPU with full-width AVX-512 (item 1 above). Unknown.
* Answered in round 6 (above): `expf` and `logf` emit `v_exp_f32` and `v_log_f32` among 14 other instructions; `sinf` and `cosf` emit a library polynomial and
  no `v_sin_f32` or `v_cos_f32` unless fast math is on.
