# PTX coverage of PolyBench/GPU and Rodinia: which PTX ops block translation

Dry run of the real benchmark kernels through the translator (no execution). Method:

- Sources: PolyBench/GPU (21 `.cu`) and Rodinia (87 `.cu` in the CUDA dirs) compiled on the A10G box with nvcc 13.2, `-O3 -arch=sm_86 -ptx` (default flags), plus a second corpus built with `-use_fast_math` (so the `.ftz`, `.approx` and `div.full` forms fast-math builds emit are counted too). Each `.cu` is compiled on its own; files that are `#include`d fragments, use the removed `texture<>` reference API (kmeans, leukocyte, mummergpu, hybridsort, parts of bfs/heartwall) or need missing host headers are not in the corpus (listed at the end). A few host-only stubs (timers, a `cudaThreadSynchronize` define; `scripts/ptx_corpus/`) were needed to get PTX; no kernel code was changed. The PTX itself is not committed (third-party sources).
- Each kernel and device function goes through the emitter in *collect* mode (`tools/coverage.py`): an instruction the translator rejects is a "blocker", keyed by its full opcode. "Blocked alone" = fixing only that opcode would make the kernel translatable.
- Baseline = the M0 emitter (commit ec4c799, kept verbatim in `tools/m0_emitter.py`) driven by the new tolerant parser; "after r1" = this branch.
- "Assembles" = the generated LLVM IR also passes `opt` + `llc -mcpu=gfx1030` on the AMD box (`scripts/assemble_corpus.sh`, which denies any `ds_*_b96`/`ds_*_dwordx3`). That checks the translation is well-formed AMDGCN, not that it is correct; correctness is what results/r1_tests.md measures on the card.

## Headline

| corpus | translator | .ptx files (with kernels) | kernels | instructions | kernels with no blocker | assemble on gfx1030 |
|---|---|---|---|---|---|---|
| default flags | M0 baseline | 66 (56) | 130 | 58265 | 79 of 130 (60%) | n/a |
| default flags | after r1 | 66 (56) | 130 | 58265 | 129 of 130 (99%) | 56 of 56 modules |
| `-use_fast_math` | M0 baseline | 45 (35) | 84 | 50029 | 17 of 84 (20%) | n/a |
| `-use_fast_math` | after r1 | 45 (35) | 84 | 50029 | 83 of 84 (98%) | 35 of 35 modules |

(The assemble column covers one generated module per `.ptx` file that has at least one translatable kernel.)

## Ranked blocking ops at baseline (M0), default flags

| rank | op (full opcode) | kernels containing it | kernels blocked by it alone | occurrences |
|---|---|---|---|---|
| 1 | `abs.s32` | 13 | 0 | 164 |
| 2 | `mov.pred` | 13 | 1 | 92 |
| 3 | `ld.global.s32` | 10 | 2 | 36 |
| 4 | `sqrt.rn.f32` | 8 | 5 | 44 |
| 5 | `rcp.rn.f64` | 7 | 3 | 35 |
| 6 | `abs.f32` | 5 | 0 | 130 |
| 7 | `ld.const.f32` | 5 | 2 | 131 |
| 8 | `ld.shared.u8` | 5 | 4 | 12 |
| 9 | `sqrt.rn.f64` | 5 | 2 | 36 |
| 10 | `abs.f64` | 4 | 0 | 60 |
| 11 | `ld.const.f64` | 4 | 2 | 130 |
| 12 | `ld.param.f64` | 4 | 0 | 67 |
| 13 | `mov.b64` | 4 | 0 | 889 |
| 14 | `call.uni` | 3 | 0 | 66 |
| 15 | `ex2.approx.ftz.f32` | 3 | 0 | 17 |
| 16 | `fma.rm.f32` | 3 | 0 | 17 |
| 17 | `func.definition` | 3 | 0 | 4 |
| 18 | `ld.global.u8` | 3 | 0 | 9 |
| 19 | `rcp.approx.ftz.f64` | 3 | 0 | 5 |
| 20 | `rcp.rn.f32` | 3 | 1 | 7 |
| 21 | `st.global.u8` | 3 | 0 | 7 |
| 22 | `st.param.f64` | 3 | 0 | 122 |
| 23 | `copysign.f32` | 2 | 0 | 2 |
| 24 | `div.approx.f32` | 2 | 0 | 2 |
| 25 | `fma.rz.f32` | 2 | 0 | 2 |
| 26 | `mov.u64` | 2 | 0 | 5 |
| 27 | `rcp.approx.ftz.f32` | 2 | 0 | 16 |
| 28 | `add.cc.u32` | 1 | 0 | 1 |
| 29 | `addc.cc.u32` | 1 | 0 | 2 |
| 30 | `addc.u32` | 1 | 0 | 3 |

## Ranked blocking ops at baseline (M0), `-use_fast_math`

| rank | op (full opcode) | kernels containing it | kernels blocked by it alone | occurrences |
|---|---|---|---|---|
| 1 | `mul.ftz.f32` | 31 | 1 | 1818 |
| 2 | `fma.rn.ftz.f32` | 26 | 1 | 1361 |
| 3 | `add.ftz.f32` | 23 | 0 | 1605 |
| 4 | `sub.ftz.f32` | 22 | 0 | 1027 |
| 5 | `div.approx.ftz.f32` | 19 | 1 | 270 |
| 6 | `abs.s32` | 13 | 0 | 164 |
| 7 | `mov.pred` | 13 | 0 | 92 |
| 8 | `cvt.ftz.f64.f32` | 11 | 0 | 479 |
| 9 | `cvt.rn.ftz.f32.f64` | 11 | 0 | 337 |
| 10 | `ld.global.s32` | 10 | 2 | 36 |
| 11 | `setp.lt.ftz.f32` | 8 | 0 | 82 |
| 12 | `rcp.rn.f64` | 7 | 0 | 35 |
| 13 | `ex2.approx.ftz.f32` | 5 | 0 | 43 |
| 14 | `ld.shared.u8` | 5 | 2 | 12 |
| 15 | `lg2.approx.ftz.f32` | 5 | 0 | 43 |
| 16 | `sqrt.approx.ftz.f32` | 5 | 0 | 35 |
| 17 | `sqrt.rn.f64` | 5 | 2 | 36 |
| 18 | `abs.f64` | 4 | 0 | 60 |
| 19 | `abs.ftz.f32` | 4 | 0 | 92 |
| 20 | `ld.const.f32` | 4 | 2 | 130 |
| 21 | `ld.const.f64` | 4 | 2 | 130 |
| 22 | `ld.param.f64` | 4 | 0 | 67 |
| 23 | `mov.b64` | 4 | 0 | 889 |
| 24 | `setp.ge.ftz.f32` | 4 | 0 | 4 |
| 25 | `setp.geu.ftz.f32` | 4 | 0 | 74 |
| 26 | `setp.gt.ftz.f32` | 4 | 0 | 16 |
| 27 | `setp.ltu.ftz.f32` | 4 | 0 | 6 |
| 28 | `call.uni` | 3 | 0 | 66 |
| 29 | `cvt.rzi.ftz.s32.f32` | 3 | 0 | 4 |
| 30 | `func.definition` | 3 | 0 | 4 |

## Op families at baseline

| family | kernels blocked (default) | kernels blocked (fast-math) |
|---|---|---|
| `ld` | 23 | 22 |
| `mov` | 18 | 17 |
| `abs` | 18 | 17 |
| `mul` | 0 | 31 |
| `fma` | 3 | 26 |
| `add` | 1 | 24 |
| `sub` | 1 | 23 |
| `sqrt` | 13 | 10 |
| `div` | 2 | 19 |
| `cvt` | 3 | 16 |
| `rcp` | 8 | 8 |
| `st` | 6 | 6 |
| `setp` | 0 | 10 |
| `ex2` | 3 | 5 |
| `call` | 3 | 3 |
| `func` | 3 | 3 |
| `lg2` | 0 | 5 |
| `copysign` | 2 | 2 |
| `atom` | 2 | 2 |
| `madc` | 1 | 1 |
| `addc` | 1 | 1 |
| `clz` | 1 | 1 |
| `mad` | 1 | 1 |
| `subc` | 1 | 1 |
| `param` | 1 | 1 |
| `min` | 0 | 1 |

## What remains blocked after r1

| rank | op (full opcode) | kernels containing it | kernels blocked by it alone | occurrences |
|---|---|---|---|---|
| 1 | `call.uni` | 1 | 0 | 2 |
| 2 | `func.aggregate-return` | 1 | 0 | 1 |

The single remaining kernel is in `particlefilter` (float_seq): its double-precision `sin`/`cos` argument-reduction slow path is a `.func` that returns a 16-byte aggregate through `.param .align 16 .b8 retval0[16]`. Every other kernel in both corpora translates and assembles.

## Per-kernel tables

`results/coverage_kernels_{m0,r1}_{normal,fastmath}.md` list every kernel with its blockers.

## Files that produced no PTX

Not compilable standalone with nvcc 13.2 (kernel sources `#include`d by a main file that is in the corpus instead, removed texture-reference API, or unavailable host libraries): leukocyte (matrix.h, texture), kmeans (texture), mummergpu (texture), hybridsort/mergesort/bucketsort (texture, GL), huffman main/hist (removed `deviceOverlap`), myocyte fragments, srad_v1 fragments (the `main` files that include them are in the corpus), bfs/kernel*.cu and heartwall/kernel.cu fragments.

