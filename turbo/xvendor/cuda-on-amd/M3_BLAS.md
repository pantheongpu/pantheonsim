# M3 step 1: cuBLAS on hipBLAS (CUDA program on the RX 6800 calls cublasSgemm and friends)

Branch `m3-cublas`, on top of `xv-integrate` (the translator, the cudart/driver shim and the runtime table are called, not edited).
New: `libcublas.so.13` over hipBLAS/rocBLAS (ROCm 7.2, `libhipblas.so.3`, rocBLAS 5 with the gfx1030 kernels), `libcublasLt.so.13` (cublasLtMatmul lowered onto hipBLAS, see round 2),
and `table/xv_blas.tsv` that drives them. Nothing pushed.

## What it is

| file | what |
|---|---|
| `table/xv_blas.tsv` | the table (direction-neutral): 799 `func` rows (every cuBLAS/cublasXt/cublasLt/legacy function the 13.2 headers declare), 52 `enum` rows (status, operation, fill, side, diag, pointer mode, atomics, math mode, compute type, algo, data type: the value on each side), 9 `semantic` rows (handle, stream, pointer mode, workspace, math mode, version, int64, batched, numerics). `impl` is `direct` (generated forwarder), `custom` (hand written, `notes` says what it does) or `stub`; `argmap` lists the conversion of every argument; `tests` names the programs that call it |
| `table/xvblas.py` | `build` (headers + curated tables -> tsv), `gen` (tsv -> C++), `report` (gap table), `tests` (fills the tests column from a traced run). The reverse direction (hipBLAS on cuBLAS) reads the same rows: the enum rows are two-sided, `-` marks a value one side lacks |
| `shim/xv_blas.cpp`, `xv_gen_blas.inc` | `libcublas.so.13`: 420 generated forwarders + 24 custom functions + 303 loud stubs (generated), 748 exports |
| `shim/xv_blaslt.cpp`, `xv_gen_blaslt.inc` | `libcublasLt.so.13`: plain-GEMM lowering (round 2), 32 other calls are loud stubs (a program that links Lt loads and fails per call instead of at load) |
| `shim/xv_blas_legacy.inc` | the legacy `cublas.h` subset (round 2) |
| `scripts/blas_gate.sh`, `blas_gate.py` | the numeric gate (round 2) |
| `scripts/build_blas.sh`, `scripts/run_blas.sh` | build on server2; the whole run from WSL (headers, table, build, A10G builds+runs, server2 runs, compare, trace). `DET=1` runs the A10G numeric test twice, `STATIC=1` adds the static-cudart check |
| `scripts/blas_compare.py` | the numerical comparison |
| `cuda_tests/blas_*.cu` | plain CUDA C++ host programs (no kernels) |
| `results/blas_*` | outputs |

Unmodified binaries are built on the A10G (`nvcc -O2 -cudart shared -gencode arch=compute_86,code=sm_86 x.cu -lcublas`), copied byte for byte to server2 and run with
`LD_LIBRARY_PATH` = the shim directory (libcudart.so.13 from xv-integrate, libcublas.so.13, libcublasLt.so.13), `HIP_VISIBLE_DEVICES=0`, under `flock` + `timeout -s KILL 60` + `nice`.
No program contains a kernel: only rocBLAS/hipBLAS code that ROCm ships ran on the card (the translator is not involved).
Streams, events and device memory come from the cudart shim; cuBLAS and the shim share one HIP runtime in the process.

    scripts/run_blas.sh                  # needs the A10G (aws profile pantheon) and server2
    DET=1 STATIC=1 scripts/run_blas.sh   # + A10G rerun, + static cudart

## Round 2 (gap closing, same branch)

What changed after the first report. All of it is exercised by new A10G-vs-RX 6800 programs; the strict gate is `scripts/blas_gate.sh` (below). Outputs: `results/blas_{more,lt_gemm,legacy}_*`, diffs in `results/*.diff`, the allowed differences in `results/expected/`.

| item | what is done | evidence (A10G vs RX 6800) |
|---|---|---|
| `Cgemm3m`/`Zgemm3m`, `Cgemm3mBatched`, `Cgemm3mStridedBatched` (+`_64`) | forwarded to the plain complex gemm (hipBLAS has no 3M algorithm; same result up to rounding) | `blas_more`: identical on integer data |
| `?tpttr`, `?trttp` (S D C Z) | packed <-> triangular as one device-to-device copy per column on the handle stream (no GPU code of ours) | `blas_more`: 16 calls identical, both fill modes, garbage kept outside the triangle |
| Ex family | `CopyEx`, `SwapEx`, `AsumEx`, `IamaxEx`, `IaminEx` (+`_64`) dispatch on R_32F, R_64F, C_32F, C_64F. `AsumEx` with complex data returns NOT_SUPPORTED, because cuBLAS 13.3 does (measured). `RotgEx`, `RotmEx`, `RotmgEx` stay stubs | `blas_more`: identical |
| GemmEx / SgemmEx on f16, bf16, int8 | everything that is not fp32/fp64 goes to `hipblasGemmEx_64` (checked against the A10G on integer data first): f16,f16->f16 compute 16F; f16->f32; bf16->f32; int8,int8->int32 compute 32I; `SgemmEx` f16->f32 | `blas_more`: all 5 identical hashes |
| grouped gemm | `Sgemm/DgemmGroupedBatched` (+`_64`) as a loop of hipBLAS batched gemms (host arrays, host pointer mode; device mode NOT_SUPPORTED) | `blas_more`: identical (3 groups, mixed ops, group sizes 2/1/3) |
| complex nrm2 and device-pointer-mode guard | `Scnrm2`, `Dznrm2` use the same scale-guard as `Snrm2`/`Dnrm2`; in device pointer mode the call runs in host mode into a local and is copied to the caller pointer on the handle stream (the stream is synchronised once: the only synchronous behaviour the shim adds) | `blas_more`: {3e30+4e30i} -> 5e30, {3e-30,...} -> 5e-30, Dznrm2 5e200, Snrm2/Dnrm2 in device mode 5e30/5e200: all identical to cuBLAS |
| iamax NaN rule | `Isamax`/`Idamax` (host mode): one `asum` afterwards; if it is NaN the vector is read back and the first largest |x| ignoring NaN is returned (`XV_IAMAX_NAN=0` turns it off; costs one extra call per iamax) | `blas_more`: 6 NaN patterns x S/D plus incx=2, all identical, including all-NaN |
| `gemv` negative sizes | m<0 or n<0 returns SUCCESS for S D C Z (what cuBLAS does, measured) | `blas_more`, `blas_api`: identical |
| error statuses | `dot` with a NULL result in host mode returns MAPPING_ERROR like cuBLAS; `cublasSetWorkspace` etc. unchanged; xerbla-style stderr text is not emulated | `blas_api` |
| cublasLt | `libcublasLt.so.13` lowers `cublasLtMatmul` onto `hipblasGemmEx`: handle, matmul descriptor (compute and scale type, transa/transb, pointer mode, epilogue DEFAULT or BIAS (fp32/fp64), bias pointer), matrix layouts (type, order COL or ROW, rows, cols, ld), preference (accepted, ignored), `AlgoGetHeuristic` (one algorithm, no workspace; the result struct layout checked against the real header: 96 bytes, workspaceSize at 64, state at 72, wavesCount at 76), `Matmul` with C != D (copy then in-place gemm), host and device alpha/beta | `blas_lt_gemm`: 15 GEMMs (fp32 NN/NT/TN/TT col, ld padding, row-major incl. padding, bias, device-pointer alpha/beta; fp64; f16 with compute 32F) all identical on integer data; differences only where the shim refuses: epilogue RELU and batch count 2 (cuBLAS accepts). cuBLAS itself refuses BIAS on row-major layouts and the shim copies that |
| legacy `cublas.h` | subset only: `Init`, `Shutdown`, `GetError`, `Alloc`, `Free`, S/D `gemm gemv axpy dot scal nrm2 asum` and `Isamax`/`Idamax`: scalars by value, char transposes, result by value, one global handle created implicitly (cuBLAS 13.3 initialises implicitly too: measured) and a global error state; `Set/GetVector/Matrix` share names with the forwarded helpers | `blas_legacy`: identical except the xerbla text. The other 136 legacy names remain loud stubs |
| cublasXt | on one device: `Create`, `Destroy`, `DeviceSelect` (one device; a nonexistent device is INVALID_VALUE like cuBLAS, two real devices NOT_SUPPORTED), `Set/GetBlockDim` (stored), `Sgemm`, `Dgemm` on host matrices (whole matrices copied to the device, hipBLAS gemm, copied back: no tiling, so the problem must fit in device memory; no multi-GPU). The other 44 Xt functions are loud stubs | `blas_xt`: 4 transpose pairs x S/D with ld padding, identical hashes |

| complex level 2/3 coverage | new `blas_cplx`: C and Z `hemv her her2 syr symv herk her2k syr2k hemm trmv trsv tbmv tbsv tpmv tpsv hbmv hpmv gerc` over both fill modes and all ops (136 calls, integer data) | identical, 0 differences |

Also: `-0.0` and `+0.0` are now canonicalised before hashing, so `blas_extra` is 126 of 126 identical (the earlier `strsv U C` difference was a signed zero).

### The gate: `scripts/blas_gate.sh`

`scripts/blas_gate.sh` runs `scripts/run_blas.sh` (A10G + server2, the machine rules in its header) and then `scripts/blas_gate.py`. `--no-run` judges the existing `results/`. Deterministic (fixed seeds, no tolerance in the strict part); exit status 0 = pass.

* **Strict 1**: every integer-valued case of `blas_num` (and the perfect-square nrm2 inputs) must be bit-identical (by value) to the exact result on the RX 6800 and to the A10G. One allowed exception: `snrm2_exact_*`, where cuBLAS itself is inexact; there only the RX 6800 must be exact. 368 cases, 0 failures.
* **Strict 2**: for `blas_api`, `blas_extra`, `blas_variants`, `blas_trsv`, `blas_more`, `blas_lt_gemm`, `blas_legacy`, `blas_cplx`, `blas_xt` the A10G/RX 6800 diff must equal `results/expected/NAME.diff` exactly: a new difference fails, and a documented difference that disappeared fails too (refresh the expected file on purpose). The expected differences are: the xerbla-style error text (6 lines), the `snrm2 1000 x 1e25` value that is 1.1e-7 apart, cuBLAS's acceptance of epilogue RELU and batched Lt layouts, and the legacy xerbla line. Everything else, over about 850 hashed calls, is identical.
* **Report only**: the random-float table (bit-identical cases, worst nrm on each side, and how many cases exceed the proposed bound of 8 eps-units for fp32 and 2 for fp64; TF32-mode rows are excluded from that count). Nothing in it fails the gate.
* Verified: `scripts/blas_gate.sh` end to end (both machines) and `--no-run` on the stored results both print `GATE PASSED`.

## What runs (all outputs in `results/`)

Seven test programs, each built once on the A10G (CUDA 13.2, cuBLAS 13.3.0.5), run there and on the RX 6800 through the shim; `scripts/run_blas.sh` redoes all of it.

| program | what it covers | A10G (cuBLAS) vs RX 6800 (shim) |
|---|---|---|
| `blas_num` | 746 numeric cases: sgemm/dgemm (sizes 1x1x1, 4x3x2, 64, 256, 257x129x65 with ld = rows+3, 1024 / 512; NN NT TN TT and OP_C; alpha/beta = 1,0 / 1,1 / other / 0,1 / 0,0), sgemv/dgemv (inc 1 and 2,3), dot, nrm2, asum, axpy, scal (n = 1 ... 100000; host and device pointer mode), isamax, sgemmStridedBatched, sgemmBatched, GemmEx fp32/fp64, Hgemm, math modes; inputs small integers or random floats; long double CPU reference | see the numerical section: 746 of 746 A10G reruns identical, 746 of 746 RX 6800 reruns identical |
| `blas_api` | handle/stream/pointer-mode/atomics/math-mode/workspace semantics, argument errors, NaN/Inf, negative increments, Hgemm, `_64` names, Set/GetVector/Matrix, GemmEx type matrix, status strings (107 lines) | all lines identical except the ones listed under "differences" below |
| `blas_extra` | enum conversion: ssymv ssyr ssyr2 strmv strsv sger sgbmv ssymm strmm strsm ssyrk ssyr2k dsyrk sgeam sdgmm cgemm zgemm (all fill modes, sides, ops, diag types), strided batched with T,T and unequal strides, device-pointer alpha/beta; integer data, output hashed (126 calls) | 125 identical; 1 differs: `strsv U C nonunit` returns -0.0 in one element on the A10G and +0.0 on the RX 6800 (every value equal) |
| `blas_variants` | S/D/C/Z twins of gemm gemv dot(u) axpy scal copy swap asum iamax ger(u) syrk symm trsm trmm geam gemmStridedBatched, and the `_64` names of gemm gemv dot asum nrm2 axpy scal syrk trsm gemmStridedBatched (S and D); integer data, hashed (273 calls) | 273 of 273 identical; the `_64` result equals the 32-bit call on the same shim (8 of 8) |
| `blas_trsv` | strsv against a host solve, all fill/op/diag, garbage in the unreferenced triangle (240 configurations) | 0 wrong on the A10G, 0 wrong on the RX 6800 |
| `blas_unsup` | calls Cgemm3m, XtCreate, Stpttr, SetEmulationStrategy, SetSmCountTarget | each returns 15 and names itself once on stderr (second Cgemm3m call: silent); an Sdot afterwards still works |
| `blas_lt` | links `-lcublasLt`: cublasLtGetVersion, cublasLtCreate | version 130300, `cublasLtCreate` returns 15 and says so once |

Static cudart (nvcc's default, no `-cudart shared`): `blas_num` and `blas_api` rebuilt that way run on the RX 6800 with the M1b libcuda shim (`m1-static-cudart`) next to the new libcublas.so.13, and
the output is byte-identical to the dynamic build on the shim (`out.bin` `cmp`, API text `diff`). The A10G static build is identical to its dynamic build too. No translator is involved
(host code only), so the M1b limits (kernels, symbols) do not apply here.

### Differences, A10G vs shim, on `blas_api` (everything else in the file is identical)

| observation | A10G (real cuBLAS) | shim | verdict |
|---|---|---|---|
| `** On entry to SGEMM parameter number 3 had an illegal value` text (xerbla-style) on invalid arguments | printed (6 cases) | nothing printed | status codes are identical; text not emulated |
| `cublasSgemv` with m = -1 | SUCCESS (quick return) | INVALID_VALUE | rocBLAS validates; not emulated |
| `cublasIsamax` on {1, NaN, 3, 4} | 4 | 3 | NaN is skipped by cuBLAS; rocBLAS gives a different index; NaN input only |
| `cublasSnrm2` on 1000 x 1e25 (squares overflow) | 3.16227774e+26 | 3.16227738e+26 | both finite; 1.1e-7 relative apart (the shim computes it on a scaled copy) |
| `cublasSgemmEx` f16 in, f32 out; `cublasGemmEx` f16/16F and f16/32F | SUCCESS | NOT_SUPPORTED (named once) | gap: only fp32/fp64 data forwarded |
| `cublasSdot` with result = NULL, host mode | MAPPING_ERROR | INVALID_VALUE | different error code for a bad call |

Everything else matched, including: the NULL handle (NOT_INITIALIZED), `m=0`/`k=0` quick returns, NULL A/C and alpha (INVALID_VALUE), `lda<m` (INVALID_VALUE), op=7 and CUBLAS_OP_CONJG (INVALID_VALUE),
batch count -1 (INVALID_VALUE) and 0 (SUCCESS), `SetMathMode(99)` (INVALID_VALUE), `SetPointerMode(5)`, `SetAtomicsMode(7)`, `GetVersion` (130300), `GetProperty` (13.3.0), the 10 status names and texts and the unknown-code text,
`n=0` and `incx=0` results left untouched (r stays 7), `beta=0` with NaN in C (C not read: 16), `alpha=0` with NaN in A (A not read), NaN propagated for `alpha=1`, negative increments for dot/axpy,
Hgemm on integers (0 wrong of 256), the stream round trip (created, per-thread, legacy, NULL all read back as set), async copy + sgemm + async copy ordering on a created stream (0 wrong of 16384),
two handles on two streams (0 wrong), a 32 KiB user workspace (all four routines SUCCESS).

## Numerical comparison

Rules. Inputs are generated by a fixed LCG; the reference is a long double CPU computation from the same inputs (stored as double). Per case: number of elements that differ bit for bit between the two machines; for each machine max abs error,
max relative error (ref != 0), max ulp (ref != 0; large near cancellations, so the next measure is the one to read), and **nrm = max |result - ref| / (eps * sum of |terms|)** (eps = 2^-24 float, 2^-53 double; 1.0 = one rounding of the
unavoidable size; a dot of length k stays below about k/2).

| routine | comparison rule used here |
|---|---|
| gemm, gemv, dot, asum, axpy, scal, geam, symm/syrk/trsm/trmm, batched, GemmEx, Hgemm, copy, swap, iamax, ger | integer-valued inputs in [-4,4] (every partial sum exactly representable): **bit-identical to the exact result on both machines and to each other** (pass/fail). Random floats: tolerance report only (columns below) |
| nrm2 | never exact (sqrt): tolerance only, except for inputs whose sum of squares is a perfect square, where the exact answer is expected; the A10G itself fails that (below) |
| isamax | index must be identical when the data has no NaN; ties pick the first index on both |
| any `-0.0` vs `+0.0` | counted as a bit difference by the hash tests, as equal by value in `blas_num` |

Worst case over all sizes, transposes and alpha/beta, per routine (`results/blas_numerics_summary.md` has the same by size, `results/blas_numerics_cases.tsv` every case):

| routine | inputs | cases | identical A10G=RX6800 | worst differing fraction of elements | A10G worst err/(eps*scale) | RX6800 worst err/(eps*scale) | A10G worst ulp | RX6800 worst ulp | worst rel diff between them |
|---|---|---|---|---|---|---|---|---|---|
| sgemm | int | 107 | 107 | 0 | 0 | 0 | 0 | 0 | 0 |
| dgemm | int | 102 | 102 | 0 | 0 | 0 | 0 | 0 | 0 |
| sgemv | int | 20 | 20 | 0 | 0 | 0 | 0 | 0 | 0 |
| dgemv | int | 6 | 6 | 0 | 0 | 0 | 0 | 0 | 0 |
| sdot | int | 7 | 7 | 0 | 0 | 0 | 0 | 0 | 0 |
| snrm2 | int | 7 | 6 | 1 | 1.2 | 0.763 | 0.957 | 0.493 | 7.5e-08 |
| sasum | int | 7 | 7 | 0 | 0 | 0 | 0 | 0 | 0 |
| saxpy | int | 18 | 18 | 0 | 0 | 0 | 0 | 0 | 0 |
| sscal | int | 18 | 18 | 0 | 0 | 0 | 0 | 0 | 0 |
| ddot | int | 7 | 7 | 0 | 0 | 0 | 0 | 0 | 0 |
| dnrm2 | int | 7 | 7 | 0 | 0 | 0 | 0 | 0 | 0 |
| dasum | int | 7 | 7 | 0 | 0 | 0 | 0 | 0 | 0 |
| daxpy | int | 18 | 18 | 0 | 0 | 0 | 0 | 0 | 0 |
| dscal | int | 18 | 18 | 0 | 0 | 0 | 0 | 0 | 0 |
| sgemmStridedBatched | int | 2 | 2 | 0 | 0 | 0 | 0 | 0 | 0 |
| sgemmBatched | int | 2 | 2 | 0 | 0 | 0 | 0 | 0 | 0 |
| gemmex_f32_c32f | int | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| gemmex_f64_c64f | int | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| sgemm | rnd | 107 | 60 | 0.953 | 3.67 | 4.69 | 4.07e+06 | 3.23e+06 | 0.24 |
| dgemm | rnd | 102 | 101 | 1 | 0.785 | 0.21 | 27 | 27 | 1.3e-16 |
| sgemv | rnd | 20 | 3 | 1 | 1.06 | 1.09 | 2.9e+03 | 1.59e+03 | 0.00023 |
| dgemv | rnd | 6 | 3 | 0.117 | 0.161 | 0.00514 | 94 | 1 | 1.1e-14 |
| sdot | rnd | 7 | 3 | 1 | 0.593 | 0.593 | 19.6 | 3.56 | 1.2e-06 |
| snrm2 | rnd | 7 | 5 | 1 | 0.727 | 0.988 | 0.424 | 0.605 | 1e-07 |
| sasum | rnd | 7 | 4 | 1 | 1.18 | 1.43 | 1 | 1 | 1.2e-07 |
| saxpy | rnd | 18 | 18 | 0 | 1.2 | 1.2 | 6.55e+03 | 6.55e+03 | 0 |
| sscal | rnd | 18 | 18 | 0 | 1.2 | 1.2 | 0.6 | 0.6 | 0 |
| ddot | rnd | 7 | 6 | 1 | 0 | 0.00513 | 0 | 1 | 1.3e-16 |
| dnrm2 | rnd | 7 | 6 | 1 | 1.41 | 0 | 1 | 0 | 1.6e-16 |
| dasum | rnd | 7 | 7 | 0 | 0 | 0 | 0 | 0 | 0 |
| daxpy | rnd | 18 | 18 | 0 | 1.9 | 1.9 | 4 | 4 | 0 |
| dscal | rnd | 18 | 18 | 0 | 1.91 | 1.91 | 1 | 1 | 0 |
| sgemmStridedBatched | rnd | 2 | 2 | 0 | 3.09 | 3.09 | 9.39e+03 | 9.39e+03 | 0 |
| sgemmBatched | rnd | 2 | 2 | 0 | 3.18 | 3.18 | 3.01e+05 | 3.01e+05 | 0 |
| gemmex_f32_c32f | rnd | 1 | 0 | 0.909 | 1.28 | 3.96 | 6.34e+04 | 3.85e+04 | 0.0065 |
| gemmex_f64_c64f | rnd | 1 | 1 | 0 | 0.725 | 0.725 | 1.01e+03 | 1.01e+03 | 0 |
| hgemm | int | 3 | 3 | 0 | 0 | 0 | 0 | 0 | 0 |
| hgemm | rnd | 3 | 0 | 0.897 | 1.54 | 4.43 | 6.13e+04 | 1.73e+05 | 29 |
| snrm2 | other | 4 | 1 | 1 | 1.33 | 0 | 1 | 0 | 7.9e-08 |
| isamax | other | 16 | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| sgemm[math=default] | rnd | 1 | 0 | 0.911 | 1.46 | 3.57 | 7.29e+05 | 2.74e+05 | 0.039 |
| sgemm[math=default] | int | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| sgemm[math=tf32] | rnd | 1 | 0 | 1 | 1.9e+03 | 3.57 | 1.17e+09 | 2.74e+05 | 12 |
| sgemm[math=tf32] | int | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| sgemm[math=pedantic] | rnd | 1 | 0 | 0.911 | 1.46 | 3.57 | 7.29e+05 | 2.74e+05 | 0.039 |
| sgemm[math=pedantic] | int | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| sgemm[math=tensorop] | rnd | 1 | 0 | 1 | 1.9e+03 | 3.57 | 1.17e+09 | 2.74e+05 | 11 |
| sgemm[math=tensorop] | int | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| gemmex_f32_fasttf32 | rnd | 1 | 0 | 1 | 1.61e+03 | 3.96 | 3.43e+08 | 3.85e+04 | 50 |
| gemmex_f32_c32fped | rnd | 1 | 0 | 0.909 | 1.28 | 3.96 | 6.34e+04 | 3.85e+04 | 0.0065 |

Reading the table:

* **Integer-valued inputs: 365 of 368 cases bit-identical on both machines and to the exact result** (`blas_num`: sgemm 107, dgemm 102, sgemv 20, dgemv 6, sdot, ddot, sasum, dasum, axpy, scal, dnrm2, batched, GemmEx, Hgemm, isamax 16). The 3 exceptions are `snrm2` of {3,3,...,3} (n = 4, 16, 1024: exact norms 6, 12, 96): the **A10G returns 5.9999995, 11.999999, 95.99999**, the RX 6800 returns the exact value. So the exactness rule fails on the A10G, not on the shim.
  `snrm2` on non-square integer sums: 6 of 7 identical (n = 100000 differs by 7.5e-8 relative).
* **Random floats are not bit-identical in general.** dgemm: 101 of 102 identical (all sizes and transposes; the exception is 1x1x1 with alpha,beta = 0.75,-1.3: the A10G rounds `alpha*p + beta*c` once more than rocBLAS, 1 ulp). daxpy, dscal, saxpy, sscal, dasum, batched sgemm (4 cases), sdot n <= 64: identical.
  **sgemm: 60 of 107 identical, and the identical ones are the trivial ones** (every 1x1x1, every alpha = 0, 64x64x64 NN, a few 4x3x2); at 256 and above 85 to 95 percent of the elements differ, in all four transpose pairs and for every nonzero alpha (breakdown below).
  sgemv 3 of 20, dgemv 3 of 6 (differences of a few ulp), sdot/snrm2/sasum differ in the last bit or two for n >= 257; hgemm differs in 90 percent of the elements.
* **Accuracy against the reference.** sgemm at 256 to 1024: A10G 1.2 to 1.7 eps-units at 256 and 1024 (up to 3.2 for 257x129x65 NN), RX 6800 (rocBLAS) 2.8 to 4.7: both far inside k*eps/2, but rocBLAS is about 2.5 times less accurate than cuBLAS on large fp32 gemm. dgemm: both the same (0.02 to 0.2). Everything else within 1.5 on both sides, except `sgemm 64x64x64` where both are 3.67.
  No tolerance gate was agreed, so nothing here is a pass/fail except the exact-input rule. Proposal: err/(eps*scale) <= 8 for fp32 and <= 2 for fp64 against the long double reference (worst non-TF32 value seen: 4.69 fp32, 0.79 fp64).
* `hgemm` (half in/out; the accumulation internals of neither library were inspected): worst over n = 16, 64, 256, A10G 1.54 and RX 6800 4.43 (units of 2^-11 times the sum of |terms|).

Breakdown for sgemm/dgemm (`scripts/blas_breakdown.py`, `results/blas_numerics_gemm_breakdown.md`):

sgemm / dgemm, random inputs: by size, then by transpose and alpha/beta (nrm = max error / (eps * sum|a b|), 1.0 = one rounding of the sum; A10G and RX6800 columns are against the long double reference)

| routine | size | cases | identical A10G=RX6800 | differing elements (worst case) | A10G nrm | RX6800 nrm | A10G ulp | RX6800 ulp |
|---|---|---|---|---|---|---|---|---|
| sgemm | 1x1x1 | 20 | 20 | 0 of 1 | 0.779 | 0.779 | 2.59 | 2.59 |
| dgemm | 1x1x1 | 20 | 19 | 1 of 1 | 0.785 | 0 | 1 | 0 |
| sgemm | 4x3x2 | 20 | 11 | 5 of 12 | 1.21 | 1.18 | 20.8 | 19 |
| dgemm | 4x3x2 | 20 | 20 | 0 of 12 | 0 | 0 | 0 | 0 |
| sgemm | 64x64x64 | 20 | 11 | 3408 of 4096 | 3.67 | 3.67 | 2.91e+04 | 2.36e+04 |
| dgemm | 64x64x64 | 20 | 20 | 0 of 4096 | 0.146 | 0.146 | 2 | 2 |
| sgemm | 256x256x256 | 20 | 8 | 59708 of 65536 | 1.47 | 3.94 | 2.39e+06 | 1.6e+06 |
| dgemm | 256x256x256 | 20 | 20 | 0 of 65536 | 0.0464 | 0.0464 | 5 | 5 |
| sgemm | 257x129x65 | 22 | 8 | 27563 of 33153 | 3.16 | 4.14 | 1.22e+05 | 1.22e+05 |
| dgemm | 257x129x65 | 20 | 20 | 0 of 33153 | 0.21 | 0.21 | 27 | 27 |
| sgemm | 33x17x9 | 2 | 2 | 0 of 561 | 2.24 | 2.24 | 397 | 397 |
| sgemm | 1024x1024x1024 | 3 | 0 | 999052 of 1048576 | 1.46 | 4.69 | 4.07e+06 | 3.23e+06 |
| dgemm | 512x512x512 | 2 | 2 | 0 of 262144 | 0.0223 | 0.0223 | 5 | 5 |

sgemm 256x256x256 and 257x129x65 (lda=ldb=rows+3), per transpose pair and alpha/beta: differing elements / n, then nrm A10G | RX6800 (alpha,beta = 1,0 | 1,1 | 0.75,-1.3 | 0,1 | 0,0):

| size | ops | a1b0 | a1b1 | aXbY | a0b1 | a0b0 |
|---|---|---|---|---|---|---|
| 256x256x256 | NN | 59708/65536 nrm 1.46\|3.57 | 58058/65536 nrm 1.47\|3.40 | 58477/65536 nrm 1.46\|3.60 | 0/65536 nrm 0.00\|0.00 | 0/65536 nrm 0.00\|0.00 |
| 256x256x256 | NT | 59550/65536 nrm 1.20\|3.13 | 57848/65536 nrm 1.22\|3.14 | 58368/65536 nrm 1.28\|3.12 | 0/65536 nrm 0.00\|0.00 | 0/65536 nrm 0.00\|0.00 |
| 256x256x256 | TN | 59259/65536 nrm 1.20\|3.90 | 57400/65536 nrm 1.44\|3.94 | 57185/65536 nrm 1.44\|3.93 | 0/65536 nrm 0.00\|0.00 | 0/65536 nrm 0.00\|0.00 |
| 256x256x256 | TT | 59607/65536 nrm 1.26\|3.53 | 57900/65536 nrm 1.17\|3.64 | 58421/65536 nrm 1.21\|3.47 | 0/65536 nrm 0.00\|0.00 | 0/65536 nrm 0.00\|0.00 |
| 257x129x65 | NN | 13881/33153 nrm 3.16\|4.14 | 13018/33153 nrm 3.11\|4.11 | 12896/33153 nrm 3.08\|3.46 | 0/33153 nrm 0.00\|0.00 | 0/33153 nrm 0.00\|0.00 |
| 257x129x65 | NT | 27232/33153 nrm 1.42\|2.93 | 25224/33153 nrm 1.33\|3.06 | 25510/33153 nrm 1.70\|2.99 | 0/33153 nrm 0.00\|0.00 | 0/33153 nrm 0.00\|0.00 |
| 257x129x65 | TN | 27418/33153 nrm 1.31\|2.97 | 25332/33153 nrm 1.44\|2.81 | 25624/33153 nrm 1.50\|2.97 | 0/33153 nrm 0.00\|0.00 | 0/33153 nrm 0.00\|0.00 |
| 257x129x65 | TT | 27491/33153 nrm 1.46\|3.01 | 25430/33153 nrm 1.61\|3.17 | 25713/33153 nrm 1.54\|2.94 | 0/33153 nrm 0.00\|0.00 | 0/33153 nrm 0.00\|0.00 |


### TF32 and `cublasSetMathMode`

Measured on the A10G with `cublasSgemm` 256^3 random (`sgemm_rnd_NN_256x256x256_<mode>`):

| math mode set on the handle | A10G error vs reference (eps units) | shim |
|---|---|---|
| CUBLAS_DEFAULT_MATH (the default on a new handle) | 1.46: **plain fp32, no TF32** | plain fp32 (3.57) |
| CUBLAS_PEDANTIC_MATH | 1.46 (same error as the default) | plain fp32 |
| CUBLAS_TF32_TENSOR_OP_MATH | 1900 (TF32 inputs: relative error about 2^-11) | plain fp32; one notice on stderr |
| CUBLAS_TENSOR_OP_MATH (deprecated) | 1900 (same as TF32) | plain fp32; one notice |
| `cublasGemmEx` fp32 with COMPUTE_32F_FAST_TF32 | 1610 | plain fp32; one notice (`cublasGemmEx fast-compute type ...`) |
| `cublasGemmEx` fp32 with COMPUTE_32F_PEDANTIC | 1.28 | plain fp32 |

So on the A10G **`cublasSgemm` does not use TF32 unless the program asks** (CUBLAS_TF32_TENSOR_OP_MATH or a FAST_TF32 compute type); a program that does ask gets a result off by about 1e-3 relative that the shim does not reproduce:
the shim stores the mode (`GetMathMode` returns what was set, `SetMathMode(99)` is rejected like cuBLAS) and computes full fp32 on gfx1030, which has no TF32. The shim result is therefore *more* accurate than the A10G's TF32 result, and
a bit-for-bit comparison in TF32 mode is not possible. Integer-valued data is exact in TF32 too (small integers fit in 11 mantissa bits): the integer cases of every mode are identical on both machines.

## Semantics that needed decisions (all in the table's `semantic` rows)

* **Handle**: the hipBLAS handle is returned as the cuBLAS handle; a side record (CUDA-side stream value, stored math mode) is kept per handle. A new handle uses the null/legacy stream like cuBLAS. cuBLAS: any call with a NULL handle returns NOT_INITIALIZED; `cublasGetVersion(NULL)` succeeds (measured) and the shim copies that.
* **Stream**: `cudaStream_t` of the cudart shim is the HIP stream except the two sentinels (legacy = 1 -> HIP null stream, per-thread = 2 -> `hipStreamPerThread`); `cublasGetStream` returns the value that was set (all four round-trip, tested).
* **Pointer mode**: same numbers, forwarded; alpha/beta and scalar results honour it (device mode tested for sgemm alpha/beta and for dot/nrm2/asum results). Default HOST on both.
* **Atomics mode**: cuBLAS default is NOT_ALLOWED, rocBLAS default is ALLOWED: the shim sets NOT_ALLOWED on every handle it creates (determinism).
* **Workspace**: `cublasSetWorkspace` is forwarded to `hipblasSetWorkspace` (rocBLAS then uses the caller buffer); a 32 KiB buffer works for sgemm, sdot, sgemv and batched sgemm.
* **Math mode / TF32**: above. **Version**: 130300 (cuBLAS 13.3.0, what the 13.2 toolkit ships), `GetProperty` 13.3.0.
* **Enums that differ numerically**: operation (0,1,2 vs 111,112,113), fill (LOWER/UPPER swapped: 0,1 vs 122,121), side (0,1 vs 141,142), diag (0,1 vs 131,132), status (7 values renumbered, three hip values folded: NULL handle -> NOT_INITIALIZED, INVALID_ENUM -> INVALID_VALUE, UNKNOWN -> INTERNAL_ERROR), compute type (68 -> 2, 70 -> 7, ...), GemmAlgo (every algorithm number -> the one hipBLAS default). Pointer mode, atomics and the common data types are the same numbers.
* **`_v2` / `_64`**: nvcc's headers rename `cublasSgemm` to `cublasSgemm_v2` (`#define`); the `_64` names are only emitted when the program calls them (`cublasSgemm_64` -> `cublasSgemm_v2_64`). Both are exported and forwarded (the `_64` ones to hipBLAS's `_64` twins).
* **Loud failure**: every function not implemented is exported and returns CUBLAS_STATUS_NOT_SUPPORTED (15), printing `xvendor: unsupported cuBLAS call NAME` once (once per reason for GemmEx/SgemmEx). Nothing silently succeeds; there is one deliberate approximation, the fast-compute/TF32 notice above, and it is printed.

## Gap, by area (cuBLAS 13.2 headers: 799 functions, after round 2)

| area | cuBLAS functions | direct | custom | stub (NOT_SUPPORTED) | of the stubs: hipBLAS has a function | forwarded and exercised by a test | forwarded, never run |
|---|---|---|---|---|---|---|---|
| LEVEL1 | 102 | 90 | 12 | 0 | 0 | 46 | 56 |
| LEVEL2 | 144 | 144 | 0 | 0 | 0 | 44 | 100 |
| LEVEL3 | 102 | 94 | 8 | 0 | 0 | 51 | 51 |
| BATCHED | 98 | 72 | 4 | 22 | 0 | 10 | 66 |
| EX | 42 | 12 | 14 | 16 | 0 | 7 | 19 |
| HELPER | 49 | 8 | 16 | 25 | 0 | 19 | 5 |
| XT | 51 | 0 | 7 | 44 | 0 | 7 | 0 |
| LT | 52 | 0 | 20 | 32 | 0 | 10 | 10 |
| LEGACY | 157 | 0 | 21 | 136 | 0 | 19 | 2 |
| OTHER | 2 | 0 | 0 | 2 | 0 | 0 | 0 |
| total | 799 | 420 | 102 | 277 | 0 | 213 | 309 |

* **Never called**: 309 of 522 forwarded functions have still not been run by any test (they come out of the same generators, compile and link; nothing more is claimed). The numbers in "forwarded and exercised" come from `XV_TRACE` of the shim over all test programs (`results/blas_traced_calls.tsv`).
* Level 1/2/3: all functions of the headers are forwarded. Level 1: 12 custom (nrm2 and iamax S/D/C/Z and their `_64`), level 3: 8 custom (tpttr/trttp).
* Batched (22 stubs left): the mixed-type gemv batched (`HSH/HSS/TST/TSS`, 16), `GemmGroupedBatchedEx` (2), `?matinvBatched` (4). Ex (16 stubs left): `RotgEx`, `RotmEx`, `RotmgEx` (4) and the complex mixed-type `Cgemm3mEx`, `CgemmEx`, `Csyrk/Cherk(3m)Ex` (12).
* Helper (25 stubs): logger (3), SM-count target (2), emulation (12), `_64` copy helpers (8), `Xerbla`, `Uint8gemmBias`.
* XT: 7 of 51 implemented (one device, Sgemm/Dgemm), 44 stubs. Lt: 20 of 52 implemented (see round 2), 32 stubs (init/transform/emulation/logger/algo-config calls and the `_internal` initialisers). Legacy: 21 of 157 implemented, 136 stubs.

## Surprises

1. **rocBLAS nrm2 is not overflow-safe, cuBLAS is.** `nrm2({3e30, 4e30})`: cuBLAS 5e30, rocBLAS inf; `{3e-30, 4e-30}`: 5e-30 vs 0. The shim redoes the call on a copy scaled by 1/max|x| when the plain result is outside [4e-19, 1e19] (float) or [4e-154, 1e154] (double); results then agree to a few ulp. Round 2 extended it to `Scnrm2`/`Dznrm2` and to device pointer mode (computed in host mode into a local, copied to the caller's device pointer).
2. **The A10G's snrm2 is not exact on a perfect square** (6 -> 5.9999995) while rocBLAS is; the "exact inputs must match" rule cannot be applied to nrm2.
3. **TF32 is opt-in on the A10G** (above): the default sgemm is plain fp32, so a CUDA program that never calls `cublasSetMathMode` computes the same arithmetic on both machines (different summation order, not different precision).
4. **A bad call can poison the A10G handle's device**: after `cublasSdot(..., result = NULL)` in host mode (MAPPING_ERROR) a later `cublasIsamax` hung until the 60 s kill; moved to the end of `blas_api`. Separately a `cublasSgemm_64` with m = 3e9 and garbage pointers launched and corrupted the context (error 700): my test bug, removed. The shim returns INVALID_VALUE for the NULL result and never launched.
5. rocBLAS validates what cuBLAS accepts silently (`gemv m = -1`), the other way round for nothing else we found; cuBLAS prints xerbla-style text, hipBLAS prints nothing.
6. `GetVersion(NULL)` succeeds in cuBLAS; `cublasGetStatusString` texts are cuBLAS's own and had to be copied from the A10G (the first guess was hipBLAS-flavoured).
7. The enum maps are where silent bugs would hide (fill mode LOWER/UPPER swapped, diag/side/op renumbered): `blas_extra` and `blas_variants` hash 400 calls over every combination and all match, including the one place where the matrix half that must not be read held 99.
8. **No kernel ran**: by the machine rules only ROCm's own code ran on the card; cuBLAS calls next to translated kernels in one program are untested (they share the HIP runtime and pointers, nothing suggests a problem).

## Honest limits

* One RX 6800 (gfx1030, wave32), one A10G, ROCm 7.2.0, hipBLAS 3.2 / rocBLAS 5.2, CUDA 13.2; the A10G was shared with other sessions during the runs. Fixed seeds, one problem per (size, op, alpha/beta); a rerun of each machine reproduces every byte (A10G 746/746 cases, RX 6800 checked).
* Random-input comparisons exist for S and D (and Hgemm); complex types were compared on integer data only. No performance measurement. hipBLASLt is not exercised (no gfx1030 kernels). cuBLAS fp16/bf16/int8 GemmEx and everything Lt is the gap.
* `-0.0` versus `+0.0` and NaN index choices are real bit differences even on exact inputs; the exactness rule is "equal by value" for `blas_num`, "equal hash" for `blas_extra`/`blas_variants` (one -0 case reported).

## Next steps (rounds of about one agent-day)

1. **More of the same, cheap (about 1 round)**: the 16 mixed-type batched gemv, `RotgEx/RotmEx/RotmgEx`, complex `CgemmEx`/`CherkEx` families, `matinvBatched`, `GemmGroupedBatchedEx`; the rest of the legacy S/D/C/Z names (136) as generated thin wrappers (scalars by value, char arguments; about 0.5 round once the generator knows by-value scalars); the rest of cublasXt (tiling for problems larger than device memory, the other 44 routines: 0.5 round) or keep it loud.
2. **cublasLt beyond plain GEMM (1 to 2 rounds)**: batched layouts (strided batched gemm), epilogues RELU/GELU/bias with aux output (needs device code shipped by ROCm, e.g. hipBLASLt-free elementwise via rocPRIM/hipCUB, not our own GCN), transform descriptors, algorithm search/config calls, FP8 (no gfx1030 hardware).
3. **Tests for the 309 never-called forwarders (1 round)**: a table-driven integer-data test generated from the same argmap (call every direct function once with exact data, hash, compare with the A10G) is the efficient way; the generator already knows every argument kind.
4. **Reverse direction (1 round)**: hipBLAS on cuBLAS reads `xv_blas.tsv` the other way (inverse enum maps, status folding in the other direction), reuse `blas_gate.py` with the roles swapped.
5. **sgemm accuracy (0.5 round, optional)** and the xerbla text (cheap but cosmetic).
6. **M3 exit (PyTorch inference smoke test)** needs cuBLAS + cuBLASLt (done for plain GEMM) + cuDNN/MIOpen + translated kernels running next to the libraries: 2 to 3 rounds beyond this step.
