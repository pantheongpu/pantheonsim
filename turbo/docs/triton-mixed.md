# Triton's mixed-precision PTX: `fma.rn.f32.bf16` and its siblings (round 19, part triton, patch 0043)

> **Raw logs removed (2026-12-18, round 34 cleanup).** The `*.log`, `*.out` and `*.err` files this page cites were deleted from the repository; the tables' data (`.tsv`, `.jsonl`, `.csv`, `.json`, `.md`, proof `.diff`/`.counters` files) stays. The logs remain in git history at commit `d4c8350a6` (`git show d4c8350a6:<path>`, or `git checkout d4c8350a6 -- <dir>`).

Branch `r19-triton` off `r15-ergo-fold` 48eb98f2. Patch `turbo/patches/0043-ptx-mixed-f32.patch`. Scripts `scripts/r19/`. Raw data `docs/triton-mixed-data/`.

## The gap

`turbo/docs/real-models.md` part B: with transformers' defaults, Qwen4-35B-A3B's linear-attention layers call the Hub's Triton kernels (`kernels-community/fla`),
and Triton compiles fla's `l2norm_fwd_kernel` for sm_120 to

```
fma.rn.f32.bf16 %r19, %rs1, %rs1, %r18
```

which the PTX front end refused (`half-precision modifier '.f32'`). The runs had to use `use_kernels=False`. Reproduced here on the base build
(`triton-mixed-data/runs/base-simple.log`): `l2norm` and `chunk_gated_delta_rule` fail to load; `fused_recurrent_gated_delta_rule` and `rms_norm_gated`
do not contain the form and ran.

The instruction is PTX ISA 9.7.5 "Mixed precision floating-point" (PTX 8.6, sm_100 and later):
`add{.rnd}{.sat}.f32.{f16,bf16} d, a, c`, `sub{.rnd}{.sat}.f32.{f16,bf16} d, a, c`, `fma.rnd{.sat}.f32.{f16,bf16} d, a, b, c`:
the 16-bit operands are converted to f32 (exact), then one f32 add, sub or fused multiply-add rounded once by `.rnd`; subnormals are kept (no `.ftz`
form exists); `.sat` clamps to [0, 1] with a NaN to +0. PTX 9.4 adds packed forms (`.f32x2` with `.f16x2`/`.bf16x2` operands, `mul` with packed
outputs) for sm_107f only; Triton does not emit them and they are not implemented.

## Which forms Triton emits (the audit)

`scripts/r19/triton_forms.py` compiles 27 small kernels (x*x summed in f32, the l2 norm of a 16-bit row, 16-bit + f32, f32 - 16-bit, a*b + c with
16-bit a and b, casts f32 to 16-bit with both roundings, fp8 e4m3 and e5m2 casts from f32/f16/bf16, sigmoid/abs/max on 16-bit values, a `tl.dot`),
each for bf16 and f16, for sm_90, sm_100 and sm_120, with Triton 3.8.0 and no GPU, and lists every opcode with a 16-bit or narrower type
(`triton-mixed-data/forms-census.json`). For sm_100 and sm_120 (and not sm_90) LLVM's NVPTX back end fuses `fpext` into the arithmetic:

| form | kernels that have it (sm_100 and sm_120) |
| --- | --- |
| `fma.rn.f32.bf16`, `fma.rn.f32.f16` | x*x summed (`sumsq`), `l2norm`, a*b + c |
| `add.rn.f32.bf16`, `add.rn.f32.f16` | 16-bit + f32, `half_math` |
| `sub.rn.f32.bf16`, `sub.rn.f32.f16` | 16-bit - f32 (f32 - 16-bit stays `cvt.f32.bf16` + `sub.f32`) |

Every other narrow form in the census (`cvt.f32.{bf16,f16}`, `cvt.{rn,rz}.{bf16,f16}.f32`, `cvt.rn.satfinite.{e4m3x2,e5m2x2}.{f32,f16x2}`,
`cvt.rn.f16x2.{e4m3x2,e5m2x2}`, `mul/abs.{bf16,f16}`) the front end already took. Loading all 63 modules with `cuModuleLoadData` on the matching
profile (`scripts/r19/load_ptx.py`; sm_90 on `nvidia/h100`, sm_100 on `nvidia/b200`, sm_120 on `nvidia/rtx-pro-6000`; `triton-mixed-data/load/`):

| | sm_90 | sm_100 | sm_120 |
| --- | ---: | ---: | ---: |
| base (48eb98f2), simple and turbo | 21 of 21 | 9 of 21 | 9 of 21 |
| after (0043), simple and turbo | 21 of 21 | 21 of 21 | 21 of 21 |

Base refused exactly the 12 modules per target that hold one of the six forms above (`grep` of the PTX: 12 for sm_100, 12 for sm_120), and nothing else. So the six forms are the whole gap this audit finds.

What ptxas 13.5 makes of them for sm_120a (`triton-mixed-data/runs/ptxas-probe.ptx`, `ptxas-sm120a-sass.txt`): native instructions,
`FHFMA.BF16`, `FHFMA.RZ.SAT`, `FHADD.BF16`, `FHADD.RM` (the sub as an add of `-c`), `FHADD.BF16.RP.SAT`. ptxas refuses `fma` without a rounding
modifier, `.ftz`, `.relu`, `mul.f32.bf16` and any of them for sm_90; the front end now refuses the same (`.sat` before or after the types is accepted by
both). nvcc 13.5 does not emit these forms for the equivalent CUDA C++ (it writes `cvt.f32.bf16` + `fma.rn.f32`), so today they come from LLVM-based
compilers (Triton) and hand-written PTX.

## The change (simple mode; turbo runs the same code)

* `include/vgpu/ptx/ast.hpp`: `OpMixedF32 {op, fma, bf16, sat, round, dst, a, b, c}`, appended to the `Op` variant (no existing alternative moves).
* `src/ptx/parser.cpp`: a branch before the half-precision one, taken only for `add`/`sub`/`fma` with `.f32` followed by `.f16` or `.bf16`, all of
  which the old code refused. Refuses `.ftz`, `.relu` and other modifiers, `fma` without `.rnd`, a type order other than `.f32` then the 16-bit type,
  and a module target before sm_100.
* `src/exec/interpreter.cpp`: the general path (no fast path): the low 16 bits of `a` (and `b`) widened to f32 exactly (bf16 by a shift, f16 through
  the engine's own decode), one host `fmaf`, `+` or `-` with the rounding mode set around it as `OpFma` and `OpFloatBin` do, the canonical NaN
  `0x7fffffff`, then `.sat` by the engine's `float_sat`; instruction class Fp32.
* `CMakeLists.txt`: `vgpu_unit_test(test_ptx_mixed_f32)` and (enterprise only) the twin `test_ptx_mixed_f32_turbo` under `VGPU_ENTERPRISE_MODE=turbo`.

**It belongs in the public engine.** It is a fidelity fix in simple mode, no turbo code depends on it, and turbo has no faster path for it (the kernels
that use it are short: fla's `l2norm` is 1.3 ms). `triton-mixed-data/upstream-ptx-mixed-f32.patch` is the same change against `engine/` as pulled
(applies with `git apply` to e7eccf1a without the enterprise CMake twin); the public tree with it built and passed `test_ptx_mixed_f32`, `test_ptx`,
`test_ptx_forms` and `test_exec3` on the rig (see the end of this page). Nothing was filed upstream (not asked for this round).

### Exactness

`tests/unit/test_ptx_mixed_f32.cpp`, 40 forms (add/sub with no `.rnd`, `.rn`, `.rz`, `.rm`, `.rp`, `.rn.sat`, `.rz.sat`; fma the same without the
`.rnd`-less one; each for f16 and bf16) over 131,072 elements: every 16-bit pattern as `a` twice, with `b` and `c` chosen for cancellation, near
cancellation, ties of the add and the fma, subnormals, zeros, infinities, NaNs and overflow. The reference does not use the interpreter's arithmetic:
the 16-bit values decoded from their fields, the exact product in double, the sum rounded to odd in double (round toward zero, last bit set when
inexact) and then rounded to f32 in the instruction's mode, which is the correctly rounded result (53 >= 24 + 2); an exact zero gets the mode's
sign. Hand-worked values: a tie at 24 bits under `.rn` and `.rp`, an exact cancellation, and 2^-75 squared plus 2^-149 (0x00000002 fused;
mul then add would give 0x00000001). Result on the rig: 4 of 4 tests pass in simple mode and in turbo, 5.2 million results equal to the reference.

The test was checked against four mutants of the interpreter (`triton-mixed-data/runs/mutants.txt`): fma computed as an f32 multiply then add,
f16 subnormal inputs flushed, `.sat` dropped, the rounding mode ignored. Each one fails it; the restored code passes.

Not checked against a card: the rig's A10G is sm_86, and these forms need sm_100 or later; no sm_100/sm_120 card was available. The semantics are the
ISA's text, and ptxas maps them to single native instructions (`FHFMA`, `FHADD`), so there is no ptxas expansion to model.

## Qwen4's linear-attention kernels on the simulated GPU

`scripts/r19/fla_qwen4.py` under `vgpu run --gpu nvidia/rtx-pro-6000 --preload python`, `kernels-community/fla` version 3 (snapshot 6f22fa65),
Qwen4-35B-A3B's shapes (16 query/key heads and 32 value heads of 128, gated norm over 128 with a sigmoid gate, eps 1e-6), random inputs from a fixed
seed, batch 1: `l2norm` alone on the key rows (34 x 16 rows of 128, the kernel with `fma.rn.f32.bf16`), `chunk_gated_delta_rule` over 34 tokens
(the part B prompt length; q/k l2-normed in the kernel, final state kept), `fused_recurrent_gated_delta_rule` for one decode token from that state,
`rms_norm_gated` over 34 tokens. "torch" is transformers' own PyTorch code for the same ops on the simulated GPU (what `use_kernels=False` runs, the
only choice before this patch); "fla" is the Hub's Triton kernels. Both are checked against transformers' PyTorch code on the CPU in float32.

Rig: g5.xlarge (AMD EPYC 7R32, 4 vCPU, 16 GiB; the A10G unused), us-west-2. Triton 3.8.0, PyTorch 2.14.1+cu130, transformers 5.27.0.dev0 (fbdb715c).
`VGPU_PTXAS_VERSION=13.0` (see "Found on the way"). Each setting: one process, warm Triton cache, `taskset -c 0-3`, `VGPU_THREADS=4`; per op the median
of 5 calls after a first call; 5 alternating pairs with the order rotated, an A/A twin of fla-simple. All runs on the after build; the torch path's
results are byte-identical on the base build (below).

**ms per call, median of 5 pairs (range):**

| op | torch, simple | torch, turbo | fla, simple | fla, simple (A/A) | fla, turbo |
| --- | ---: | ---: | ---: | ---: | ---: |
| `l2norm` (34 x 16 rows) | 3.2 (3.2 to 3.4) | 3.7 (3.7 to 3.8) | 1.4 (1.4 to 1.4) | 1.4 (1.4 to 1.4) | 1.3 (1.3 to 1.3) |
| `chunk_gated_delta_rule`, 34 tokens | 143.2 (141.8 to 146.7) | 121.1 (119.4 to 122.9) | 309.0 (308.0 to 309.6) | 308.7 (308.4 to 309.4) | **87.5** (87.1 to 88.3) |
| `fused_recurrent_gated_delta_rule`, 1 token | 55.5 (54.6 to 56.1) | 55.0 (54.3 to 56.2) | **17.4** (17.3 to 17.9) | 17.5 (17.3 to 17.7) | **17.3** (17.2 to 17.5) |
| `rms_norm_gated`, 34 tokens | 25.2 (24.6 to 25.7) | 25.4 (25.1 to 25.7) | **7.1** (7.0 to 7.6) | 7.1 (7.1 to 7.2) | **7.0** (6.9 to 7.5) |

Per linear-attention layer (sums of the measured ops, the projections and the convolution not included):

| | torch | fla | fla against torch |
| --- | ---: | ---: | ---: |
| prefill, 34 tokens (chunk + gated norm), simple | 168.4 ms | 316.1 ms | 0.53x (slower) |
| prefill, 34 tokens, turbo | 146.5 ms | 94.5 ms | 1.55x |
| decode, 1 token (recurrent), simple | 55.5 ms | 17.4 ms | 3.19x |
| decode, 1 token (recurrent), turbo | 55.0 ms | 17.3 ms | 3.18x |

The A/A control (fla simple twice) agrees to 0.1% on every op. First calls (`triton-mixed-data/runs/ab-tables.md`; the Triton cache was warm, so this
is the module load and the first launch): 0.42 s for `l2norm` and `chunk` in simple, 0.20 s for `chunk` in turbo, 0.03 s or less for the others.
fla's chunked rule in simple mode is slower than transformers' loop: its `tl.dot` tiles run on the exact tensor-core model; turbo's tensor-core sums
(`VGPU_TC_EXACT=0`) make it the fastest of the four. Gated norm and the decode step are 3.2 to 3.6x faster with fla in both modes.

Not measured: a whole Qwen4 run with the Hub kernels (the model needs the 128 GiB r7i rig of round 16; this g5.xlarge has 16 GiB). By arithmetic only,
not measured: Qwen4 has 30 linear-attention layers, so the decode-step saving of the recurrent rule is about 30 x 38 ms = 1.1 s per token against
part B's 12.0 to 14.6 s per token.

### Bits

Result hashes (`triton-mixed-data/runs/ab-tables.md`, last table): every setting gave one hash per op over its 5 runs and 25 timed calls.

* fla, simple = fla, simple at `VGPU_THREADS=1` = fla, turbo with `VGPU_TC_EXACT=1`, for all four ops.
* fla, turbo = fla, simple for `l2norm`, `fused_recurrent` and `rms_norm_gated`; `chunk_gated_delta_rule` differs (turbo's tensor-core sums: with
  `VGPU_TC_EXACT=1` it is simple's hash again), and the same in turbo at 1 and 4 threads. Its relative RMS against the CPU float32 reference is
  4.01e-3 in both modes (fla's output is bf16).
* Against the CPU float32 reference the worst relative RMS is 1.7e-3 (`l2norm`, `recurrent`, `rms_norm_gated`) and 4.0e-3 (`chunk`) for fla,
  1.6e-3 to 2.9e-3 for the torch path: bf16 rounding of the outputs, both implementations.

### Simple mode keeps its bits

* The parser change only takes opcodes the old code refused (it sits before the half-precision branch and requires `.f32` with `.f16`/`.bf16` on
  `add`/`sub`/`fma`; every such opcode went to that branch and was refused as "half-precision modifier '.f32'"). The variant alternative is appended.
* Measured: the torch path (all four ops, simple) gives the same four hashes on the base and the after build (`runs/ctl-base-torch-simple.json`,
  `runs/ctl-after-torch-simple.json`); fla's `fused_recurrent` and `rms_norm_gated` (no mixed form) give the same hashes on base and after
  (`runs/base-simple.json`, `runs/after-simple.json`); `test_ptx`, `test_ptx_forms`, `test_ptx_approx_forms`, `test_exec3`, `test_turbo_ptx_ops`
  and `test_turbo_ptx_ops_on` pass on the after build. The other engine tests were not run here (the turbo workflow runs its set).

## Found on the way (not fixed)

* **PTX 9.4/9.5.** With CUDA 13.5's ptxas on the PATH, `vgpu-ptxas --version` reports 13.5 and Triton 3.8 writes `.version 9.5`, which the front end
  refuses (`Unsupported .version 9.5; current version is '9.3'`, `runs/base-simple-ptx95.log`), on every Triton kernel. The runs here set
  `VGPU_PTXAS_VERSION=13.0` (`.version 9.0`; the r16 rig had CUDA 13.0 and did not see it). A public-engine version bump, separate from this patch.
* **SASS `FHFMA` / `FHADD`.** The SASS executor has no `FHFMA`/`FHADD`. A cubin from real ptxas for PTX with these forms (an ahead-of-time compiled
  Triton kernel, say) would not run. Under `vgpu run` Triton's PTX goes through `vgpu-ptxas` and is interpreted, so not on this path. Not tested.
* The packed PTX 9.4 forms (`add/sub/fma .f32x2` with `.f16x2`/`.bf16x2`, mixed `mul`) are refused (sm_107f only; Triton does not emit them).

## Not tested

* No card with sm_100 or later: the semantics come from the ISA text and are not compared with hardware.
* The whole Qwen4 model with the Hub kernels (memory); the projections, the causal convolution (`kernels-community/causal-conv1d`, a compiled CUDA
  library) and a full layer were not run. Contexts other than 34 prefill tokens and one decode token.
* f16 forms in a real model (only in the census kernels and the unit test); `.rz`/`.rm`/`.rp`/`.sat` in a real kernel (Triton emits only `.rn`).

## Public tree check

The upstream patch applied to `engine/` alone (no turbo layer), built on the rig with `cmake -B build -DVGPU_LTO=OFF`: `test_ptx_mixed_f32`, `test_ptx`,
`test_ptx_forms` and `test_exec3` pass (`triton-mixed-data/runs/pub-ctest.log`). The public engine's own CI (its other ~450 tests) was not run.
