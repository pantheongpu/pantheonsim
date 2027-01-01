#!/usr/bin/env python3
"""xvblas: build the cuBLAS <-> hipBLAS forwarding table and the shim's generated forwarders.

Same idea as xvtable.py (the runtime table), for the BLAS library.  table/xv_blas.tsv is direction-neutral:
every row pairs a cuBLAS name with a hipBLAS name and says, per argument, how a value of one side becomes a value
of the other.  The direction-A shim (cuBLAS program on an AMD GPU, shim/xv_blas.cpp) reads it "cuda -> hip"; a
direction-B shim (hipBLAS program on an NVIDIA GPU) reads the same rows "hip -> cuda" (the enum rows are bijective
where both sides have the value; one-sided values are listed with '-').

  xvblas.py build --cuda-hdr DIR --hip-hdr DIR   headers + CURATED below  -> table/xv_blas.tsv
  xvblas.py gen   -o shim/xv_gen_blas.inc        table                    -> C++ forwarders and stubs
  xvblas.py report                               gap list, counts by area

Columns of xv_blas.tsv (tab separated):
  kind    func | enum | semantic
  area    LEVEL1 LEVEL2 LEVEL3 BATCHED EX HELPER XT LT LEGACY OTHER   (func rows)
  cuda    cuBLAS name (function, enum constant or concept)
  hip     hipBLAS name, '-' when hipBLAS has none
  impl    direct  generated forwarder; every argument converted by its argmap entry, status mapped
          custom  hand written in shim/xv_blas.cpp (see notes)
          stub    exported; returns CUBLAS_STATUS_NOT_SUPPORTED (15) and names itself once on stderr
  argmap  func rows: comma list "param:kind" over the cuBLAS parameters (kinds below)
  cuda_val/hip_val  enum rows: numeric values on each side ('-' = no such value)
  sig     cuBLAS prototype
  notes   semantics
  tests   which test program exercises the row ('' = never run)

argmap kinds: handle (opaque, passed through), op/fill/side/diag (enum renumbering), ptrmode (same values),
atomics (same), dtype (cudaDataType == hipDataType numbering for the types used), compute (cublasComputeType_t ->
hipblasComputeType_t, see enum rows), algo (every cuBLAS algo hint becomes HIPBLAS_GEMM_DEFAULT), stream (legacy and
per-thread sentinels mapped), ptr (device or host pointer, passed through; scalars alpha/beta follow the handle's
pointer mode), int, i64, float, double, out_ptr.
"""
import argparse, os, re, sys
from collections import Counter, OrderedDict

HERE = os.path.dirname(os.path.abspath(__file__))
TABLE = os.path.join(HERE, 'xv_blas.tsv')
COLS = ['kind', 'area', 'cuda', 'hip', 'impl', 'argmap', 'cuda_val', 'hip_val', 'sig', 'notes', 'tests']

# ------------------------------------------------------------------ header parsing
def strip_comments(t):
    t = re.sub(r'/\*.*?\*/', lambda m: '\n' * m.group(0).count('\n'), t, flags=re.S)
    return re.sub(r'//[^\n]*', '', t)

def parse_cuda(path, kind_hint=None):
    """[(ret, name, [(type, pname)], sig)] for every `... CUBLASWINAPI name(...)` / `cublasXt...(` declaration."""
    t = strip_comments(open(path).read())
    out = []
    for m in re.finditer(r'(?m)^[ \t]*([\w \t\*]+?)[ \t\n]+(?:CUBLASWINAPI|CUBLASLTAPI|CUBLASAPI)?[ \t\n]*(cublas\w+)[ \t\n]*\(([^;{}]*?)\)[ \t\n]*;', t):
        ret, name, args = m.group(1).strip(), m.group(2), m.group(3)
        if 'typedef' in ret or ret.startswith('return') or 'CUBLASWINAPI' not in m.group(0) and not name.startswith('cublasXt'):
            continue
        ret = re.sub(r'\b(CUBLASWINAPI|CUBLASAPI|CUBLASLTAPI|extern)\b', '', ret).strip()
        params = []
        a = args.strip()
        if a and a != 'void':
            for p in a.split(','):
                p = ' '.join(p.split())
                mm = re.match(r'(.*?)(\w+)(\[\d*\])?$', p)
                ty, pn = (mm.group(1).strip(), mm.group(2)) if mm else (p, '')
                if mm and mm.group(3):
                    ty += '*'
                if ty == '':                      # parameter without a name (type only)
                    ty, pn = p, ''
                params.append((ty, pn))
        out.append((ret, name, params, ' '.join(m.group(0).split())))
    return out

def parse_hip(path):
    t = strip_comments(open(path).read())
    out = {}
    for m in re.finditer(r'HIPBLAS_EXPORT\s+([\w\* ]+?)\s+(hipblas\w+)\s*\(([^;{}]*?)\)\s*;', t):
        a = m.group(3).strip()
        params = []
        if a and a != 'void':
            depth = 0; cur = ''
            for ch in a:
                if ch == ',' and depth == 0:
                    params.append(cur); cur = ''
                    continue
                depth += ch in '(<'; depth -= ch in ')>'
                cur += ch
            params.append(cur)
        ps = []
        for p in params:
            p = ' '.join(p.split())
            mm = re.match(r'(.*?)(\w+)(\[\d*\])?$', p)
            ps.append((mm.group(1).strip() if mm else p, mm.group(2) if mm else ''))
        out[m.group(2)] = (m.group(1).strip(), ps)
    return out

# ------------------------------------------------------------------ argument kinds
def ckind(ty):
    t = ty.replace('const', '').replace('  ', ' ').strip()
    t = t.replace(' *', '*').replace('* ', '*').strip()
    base = {'cublasHandle_t': 'handle', 'cublasOperation_t': 'op', 'cublasFillMode_t': 'fill', 'cublasSideMode_t': 'side',
            'cublasDiagType_t': 'diag', 'cublasPointerMode_t': 'ptrmode', 'cublasAtomicsMode_t': 'atomics',
            'cublasMath_t': 'math', 'cublasComputeType_t': 'compute', 'cublasGemmAlgo_t': 'algo', 'cudaDataType': 'dtype',
            'cudaDataType_t': 'dtype', 'cudaStream_t': 'stream', 'int': 'int', 'int64_t': 'i64', 'long long int': 'i64',
            'float': 'float', 'double': 'double', 'size_t': 'size', 'cublasStatus_t': 'status', 'libraryPropertyType': 'int',
            'cublasHandle_t*': 'out_handle', 'cublasPointerMode_t*': 'out_ptrmode', 'cublasAtomicsMode_t*': 'out_atomics',
            'cublasMath_t*': 'out_math', 'cudaStream_t*': 'out_stream', 'const char*': 'str', 'int*': 'ptr'}.get(t)
    if base:
        return base
    if '*' in t or t.endswith('Callback'):
        return 'ptr'
    return 'other'

def hkind(ty):
    t = ty.replace('const', '').replace('  ', ' ').strip().replace(' *', '*')
    return {'hipblasHandle_t': 'handle', 'hipblasOperation_t': 'op', 'hipblasFillMode_t': 'fill', 'hipblasSideMode_t': 'side',
            'hipblasDiagType_t': 'diag', 'hipblasPointerMode_t': 'ptrmode', 'hipblasAtomicsMode_t': 'atomics',
            'hipblasMath_t': 'math', 'hipblasComputeType_t': 'compute', 'hipblasGemmAlgo_t': 'algo', 'hipDataType': 'dtype',
            'hipblasDatatype_t': 'dtype', 'hipStream_t': 'stream', 'int': 'int', 'int64_t': 'i64', 'float': 'float',
            'double': 'double', 'size_t': 'size', 'hipblasStride': 'i64', 'long long': 'i64', 'long long int': 'i64', 'hipblasHandle_t*': 'out_handle',
            'hipblasPointerMode_t*': 'out_ptrmode', 'hipblasAtomicsMode_t*': 'out_atomics', 'hipblasMath_t*': 'out_math',
            'hipStream_t*': 'out_stream'}.get(t) or ('ptr' if '*' in t else 'other')

COMPAT = {('handle', 'handle'), ('op', 'op'), ('fill', 'fill'), ('side', 'side'), ('diag', 'diag'), ('ptrmode', 'ptrmode'),
          ('atomics', 'atomics'), ('dtype', 'dtype'), ('compute', 'compute'), ('algo', 'algo'), ('stream', 'stream'),
          ('int', 'int'), ('i64', 'i64'), ('i64', 'int'), ('float', 'float'), ('double', 'double'), ('ptr', 'ptr'),
          ('size', 'size'), ('out_ptrmode', 'out_ptrmode'), ('out_atomics', 'out_atomics'), ('out_stream', 'out_stream')}

def area_of(name, ret, params):
    n = name
    if n.startswith('cublasXt'):
        return 'XT'
    if n.startswith('cublasLt'):
        return 'LT'
    core = re.sub(r'^cublas', '', n)
    core = re.sub(r'(_v2)?(_64)?$', '', core)
    if re.search(r'(Set|Get)(Vector|Matrix)', core) or core in (
            'Create', 'Destroy', 'GetVersion', 'GetProperty', 'GetCudartVersion', 'SetWorkspace', 'SetStream', 'GetStream',
            'GetPointerMode', 'SetPointerMode', 'GetAtomicsMode', 'SetAtomicsMode', 'GetMathMode', 'SetMathMode',
            'GetSmCountTarget', 'SetSmCountTarget', 'GetStatusName', 'GetStatusString', 'LoggerConfigure', 'SetLoggerCallback',
            'GetLoggerCallback', 'GetEmulationStrategy', 'SetEmulationStrategy', 'GetEmulationSpecialValuesSupport',
            'SetEmulationSpecialValuesSupport', 'GetFixedPointEmulationMantissaControl', 'SetFixedPointEmulationMantissaControl',
            'GetFixedPointEmulationMaxMantissaBitCount', 'SetFixedPointEmulationMaxMantissaBitCount',
            'GetFixedPointEmulationMantissaBitOffset', 'SetFixedPointEmulationMantissaBitOffset',
            'GetFixedPointEmulationMantissaBitCountPointer', 'SetFixedPointEmulationMantissaBitCountPointer', 'MigrateComputeType'):
        return 'HELPER'
    if 'Batched' in core:
        return 'BATCHED'
    if re.search(r'Ex$|Ex_|Ex$', core) or core.startswith(('GemmEx', 'GemmGroupedBatched')) or 'Ex' in core[1:] and core[1:].find('Ex') >= 0 and not core.endswith('Ex') and core[core.find('Ex'):] in ('Ex',):
        return 'EX'
    if re.match(r'^[SDCZ]?[sd]?(axpy|copy|dot|dotu|dotc|nrm2|asum|scal|swap|rot|rotg|rotm|rotmg|amax|amin|axpby)$', core) or re.match(r'^(Is|Id|Ic|Iz)(amax|amin)$', core) or re.match(r'^(Sc|Dz)(nrm2|asum)$', core) or re.match(r'^(Cs|Zd)(scal|rot)$', core) or core in ('AxpyEx', 'DotEx', 'DotcEx', 'Nrm2Ex', 'ScalEx', 'RotEx', 'IamaxEx', 'IaminEx', 'CopyEx', 'SwapEx', 'AsumEx'):
        return 'LEVEL1'
    if re.match(r'^[SDCZ](gemv|gbmv|symv|hemv|sbmv|hbmv|spmv|hpmv|trmv|tbmv|tpmv|trsv|tbsv|tpsv|ger|geru|gerc|syr|her|spr|hpr|syr2|her2|spr2|hpr2)$', core):
        return 'LEVEL2'
    if re.match(r'^[SDCZH](gemm|symm|hemm|syrk|herk|syr2k|her2k|syrkx|herkx|trmm|trsm|geam|dgmm|getrf|getrs|getri|geqrf|gels|matinv|tpttr|trttp|gemm3m)', core) or core.startswith(('Gemm', 'Cgemm3m')):
        return 'LEVEL3'
    return 'OTHER'

# ------------------------------------------------------------------ curated knowledge
# enum rows: (cuda const, cuda value, hip const, hip value, note)
ENUMS = [
 ('cublasStatus_t', [('CUBLAS_STATUS_SUCCESS', 0, 'HIPBLAS_STATUS_SUCCESS', 0), ('CUBLAS_STATUS_NOT_INITIALIZED', 1, 'HIPBLAS_STATUS_NOT_INITIALIZED', 1),
   ('CUBLAS_STATUS_ALLOC_FAILED', 3, 'HIPBLAS_STATUS_ALLOC_FAILED', 2), ('CUBLAS_STATUS_INVALID_VALUE', 7, 'HIPBLAS_STATUS_INVALID_VALUE', 3),
   ('CUBLAS_STATUS_ARCH_MISMATCH', 8, 'HIPBLAS_STATUS_ARCH_MISMATCH', 8), ('CUBLAS_STATUS_MAPPING_ERROR', 11, 'HIPBLAS_STATUS_MAPPING_ERROR', 4),
   ('CUBLAS_STATUS_EXECUTION_FAILED', 13, 'HIPBLAS_STATUS_EXECUTION_FAILED', 5), ('CUBLAS_STATUS_INTERNAL_ERROR', 14, 'HIPBLAS_STATUS_INTERNAL_ERROR', 6),
   ('CUBLAS_STATUS_NOT_SUPPORTED', 15, 'HIPBLAS_STATUS_NOT_SUPPORTED', 7), ('CUBLAS_STATUS_LICENSE_ERROR', 16, '-', '-'),
   ('-', '-', 'HIPBLAS_STATUS_HANDLE_IS_NULLPTR', 9), ('-', '-', 'HIPBLAS_STATUS_INVALID_ENUM', 10), ('-', '-', 'HIPBLAS_STATUS_UNKNOWN', 11)],
   'hip->cuda: HANDLE_IS_NULLPTR becomes NOT_INITIALIZED (what cuBLAS returns for a null handle), INVALID_ENUM becomes INVALID_VALUE, UNKNOWN becomes INTERNAL_ERROR; cuda->hip LICENSE_ERROR has no hip value'),
 ('cublasOperation_t', [('CUBLAS_OP_N', 0, 'HIPBLAS_OP_N', 111), ('CUBLAS_OP_T', 1, 'HIPBLAS_OP_T', 112), ('CUBLAS_OP_C', 2, 'HIPBLAS_OP_C', 113), ('CUBLAS_OP_CONJG', 3, '-', '-')],
   'values differ; CUBLAS_OP_CONJG is a placeholder in cuBLAS ("not supported in the current release") and has no hip value: INVALID_VALUE'),
 ('cublasFillMode_t', [('CUBLAS_FILL_MODE_LOWER', 0, 'HIPBLAS_FILL_MODE_LOWER', 122), ('CUBLAS_FILL_MODE_UPPER', 1, 'HIPBLAS_FILL_MODE_UPPER', 121), ('CUBLAS_FILL_MODE_FULL', 2, 'HIPBLAS_FILL_MODE_FULL', 123)],
   'LOWER and UPPER are swapped in numbering'),
 ('cublasSideMode_t', [('CUBLAS_SIDE_LEFT', 0, 'HIPBLAS_SIDE_LEFT', 141), ('CUBLAS_SIDE_RIGHT', 1, 'HIPBLAS_SIDE_RIGHT', 142), ('-', '-', 'HIPBLAS_SIDE_BOTH', 143)], ''),
 ('cublasDiagType_t', [('CUBLAS_DIAG_NON_UNIT', 0, 'HIPBLAS_DIAG_NON_UNIT', 131), ('CUBLAS_DIAG_UNIT', 1, 'HIPBLAS_DIAG_UNIT', 132)], ''),
 ('cublasPointerMode_t', [('CUBLAS_POINTER_MODE_HOST', 0, 'HIPBLAS_POINTER_MODE_HOST', 0), ('CUBLAS_POINTER_MODE_DEVICE', 1, 'HIPBLAS_POINTER_MODE_DEVICE', 1)],
   'same numbers; both default to HOST on a new handle; the mode lives on the handle and applies to alpha/beta and to scalar results (dot, nrm2, asum, iamax)'),
 ('cublasAtomicsMode_t', [('CUBLAS_ATOMICS_NOT_ALLOWED', 0, 'HIPBLAS_ATOMICS_NOT_ALLOWED', 0), ('CUBLAS_ATOMICS_ALLOWED', 1, 'HIPBLAS_ATOMICS_ALLOWED', 1)],
   'cuBLAS default is NOT_ALLOWED; rocBLAS default is ALLOWED: the shim sets NOT_ALLOWED on every handle it creates'),
 ('cublasMath_t', [('CUBLAS_DEFAULT_MATH', 0, 'HIPBLAS_DEFAULT_MATH', 0), ('CUBLAS_TENSOR_OP_MATH', 1, 'HIPBLAS_TENSOR_OP_MATH', 5), ('CUBLAS_PEDANTIC_MATH', 2, 'HIPBLAS_PEDANTIC_MATH', 2),
   ('CUBLAS_TF32_TENSOR_OP_MATH', 3, 'HIPBLAS_TF32_TENSOR_OP_MATH', 3), ('CUBLAS_FP32_EMULATED_BF16X9_MATH', 4, '-', '-'), ('CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH', 8, '-', '-'), ('CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION', 16, 'HIPBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION', 4), ('-', '-', 'HIPBLAS_XF32_XDL_MATH', 1)],
   'direction A: the shim STORES the mode on its own handle record and does not forward it (hipBLAS on rocBLAS rejects TF32 / tensor-op modes); the number on the cuda side is what GetMathMode returns. TF32 is not available on gfx1030: fp32 gemm stays fp32, one notice on stderr'),
 ('cublasComputeType_t', [('CUBLAS_COMPUTE_16F', 64, 'HIPBLAS_COMPUTE_16F', 0), ('CUBLAS_COMPUTE_16F_PEDANTIC', 65, 'HIPBLAS_COMPUTE_16F_PEDANTIC', 1),
   ('CUBLAS_COMPUTE_32F', 68, 'HIPBLAS_COMPUTE_32F', 2), ('CUBLAS_COMPUTE_32F_PEDANTIC', 69, 'HIPBLAS_COMPUTE_32F_PEDANTIC', 3),
   ('CUBLAS_COMPUTE_32F_FAST_16F', 74, 'HIPBLAS_COMPUTE_32F_FAST_16F', 4), ('CUBLAS_COMPUTE_32F_FAST_16BF', 75, 'HIPBLAS_COMPUTE_32F_FAST_16BF', 5),
   ('CUBLAS_COMPUTE_32F_FAST_TF32', 77, '-', '-'), ('CUBLAS_COMPUTE_32F_EMULATED_16BFX9', 78, '-', '-'), ('CUBLAS_COMPUTE_64F', 70, 'HIPBLAS_COMPUTE_64F', 7),
   ('CUBLAS_COMPUTE_64F_PEDANTIC', 71, 'HIPBLAS_COMPUTE_64F_PEDANTIC', 8), ('CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT', 79, '-', '-'),
   ('CUBLAS_COMPUTE_32I', 72, 'HIPBLAS_COMPUTE_32I', 9), ('CUBLAS_COMPUTE_32I_PEDANTIC', 73, 'HIPBLAS_COMPUTE_32I_PEDANTIC', 10)],
   'values differ. Direction A, GemmEx on fp32/fp64 data only: 32F, 32F_PEDANTIC, 64F, 64F_PEDANTIC accepted; 32F_FAST_TF32/16F/16BF on fp32 data run as plain fp32 with a one-time notice; anything else: NOT_SUPPORTED'),
 ('cublasGemmAlgo_t', [('CUBLAS_GEMM_DEFAULT', -1, 'HIPBLAS_GEMM_DEFAULT', 160), ('CUBLAS_GEMM_DEFAULT_TENSOR_OP', 99, 'HIPBLAS_GEMM_DEFAULT', 160), ('CUBLAS_GEMM_ALGO0..23, ALGO0..15_TENSOR_OP, AUTOTUNE', '0..23,100..115,999', 'HIPBLAS_GEMM_DEFAULT', 160)],
   'algorithm numbers are cuBLAS-internal hints: every one becomes the single hipBLAS default'),
 ('cudaDataType', [('CUDA_R_32F', 0, 'HIP_R_32F', 0), ('CUDA_R_64F', 1, 'HIP_R_64F', 1), ('CUDA_R_16F', 2, 'HIP_R_16F', 2), ('CUDA_R_8I', 3, 'HIP_R_8I', 3),
   ('CUDA_C_32F', 4, 'HIP_C_32F', 4), ('CUDA_C_64F', 5, 'HIP_C_64F', 5), ('CUDA_R_16BF', 14, 'HIP_R_16BF', 14)],
   'same numbers (HIP copies CUDA) for the types listed; the shim passes the others through unchanged and lets the backend reject them'),
]

SEMANTICS = [
 ('handle', 'cublasHandle_t', 'hipblasHandle_t', 'opaque pointer on both sides. direction A: the shim returns the hipBLAS handle itself and keeps a side record keyed by it (the CUDA-side stream value, the stored math mode). A new handle uses the null (legacy default) stream like cuBLAS'),
 ('stream', 'cublasSetStream(handle, stream)', 'hipblasSetStream', 'cudaStream_t == hipStream_t in the cudart shim except the two sentinels: CUDA legacy stream (1) -> hip null stream, per-thread (2) -> hipStreamPerThread. cublasGetStream returns the CUDA-side value that was set (so 1 and 2 round-trip)'),
 ('pointer_mode', 'cublasSetPointerMode', 'hipblasSetPointerMode', 'alpha, beta and scalar results (dot, nrm2, asum, iamax, rotg ...) are read or written through host or device pointers per the handle mode; same on both sides, forwarded one to one'),
 ('workspace', 'cublasSetWorkspace(handle, ptr, bytes)', 'hipblasSetWorkspace(handle, ptr, bytes)', 'forwarded one to one; rocBLAS then takes its scratch memory from the caller buffer. Sizes differ: cuBLAS needs a few tens of KiB at least, rocBLAS asks more for some routines (see results/blas_api.diff for what a 32 KiB buffer does). A handle without SetWorkspace lets rocBLAS allocate on demand (cuBLAS: a pool per handle)'),
 ('math_mode', 'cublasSetMathMode / cublasGetMathMode', '(hipblasSetMathMode)', 'stored and returned by the shim; not forwarded. On the A10G the default math mode already allows no TF32 for sgemm (measured: results/blas_tf32_*.txt); TF32 and tensor-op modes cannot be honoured on gfx1030'),
 ('version', 'cublasGetVersion_v2, cublasGetProperty', '-', 'the shim reports the cuBLAS number it mimics (CUBLAS_VERSION of the CUDA 13.2 headers = 130300, major*10000+minor*100+patch), not the hipBLAS version'),
 ('int64', 'cublas*_64', 'hipblas*_64', 'ILP64 variants: hipBLAS 3.x has a _64 twin for the level 1/2/3 and batched functions, forwarded one to one; where hipBLAS lacks the twin the shim returns NOT_SUPPORTED'),
 ('batched', 'cublas*Batched / *StridedBatched', 'hipblas*Batched / *StridedBatched', 'pointer arrays are device arrays on both sides; stride type is long long int (cuBLAS) / hipblasStride=int64_t'),
 ('numerics', 'all float routines', 'rocBLAS kernels', 'accumulation order, tiling and FMA use differ from cuBLAS: results are NOT bit-identical in general. They are identical when every input and every partial sum is exactly representable (small integers). Measured per routine in results/blas_numerics.md'),
]

# overrides: cuBLAS name -> (impl, note)
CUSTOM = {
 'cublasCreate_v2': ('custom', 'hipblasCreate, then sets atomics NOT_ALLOWED (cuBLAS default) and records the handle'),
 'cublasDestroy_v2': ('custom', 'hipblasDestroy and drops the side record'),
 'cublasSetStream_v2': ('custom', 'stream sentinel mapping, see semantic row "stream"'),
 'cublasSetStream_v2_64': ('custom', 'same as cublasSetStream_v2'),
 'cublasGetStream_v2': ('custom', 'returns the CUDA-side stream value stored by cublasSetStream'),
 'cublasGetVersion_v2': ('custom', 'constant 130300 (cuBLAS 13.3.0, the library shipped with CUDA 13.2)'),
 'cublasGetProperty': ('custom', 'MAJOR 13, MINOR 3, PATCH 0 (the version of the cuBLAS API mimicked)'),
 'cublasGetCudartVersion': ('custom', 'returns 13020'),
 'cublasSetMathMode': ('custom', 'stored, see semantic row "math_mode"'),
 'cublasGetMathMode': ('custom', 'returns the stored value'),
 'cublasSetWorkspace_v2': ('custom', 'forwarded to hipblasSetWorkspace (rocBLAS then uses the caller buffer); see semantic row "workspace"'),
 'cublasGetStatusName': ('custom', 'cuBLAS spelling of the status names, as libcublas.so.13.3.0.5 prints them'),
 'cublasLtGetVersion': ('custom', 'constant 130300'),
 'cublasLtGetCudartVersion': ('custom', 'constant 13020'),
 'cublasLtGetStatusName': ('custom', 'same texts as cublasGetStatusName'),
 'cublasLtGetStatusString': ('custom', 'same texts as cublasGetStatusString'),
 'cublasGetStatusString': ('custom', 'cuBLAS spelling of the status texts'),
 'cublasSetPointerMode_v2': ('custom', 'forwarded, same numbering'),
 'cublasGetPointerMode_v2': ('custom', 'forwarded, same numbering'),
 'cublasSetAtomicsMode': ('custom', 'forwarded, same numbering'),
 'cublasGetAtomicsMode': ('custom', 'forwarded, same numbering'),
 'cublasSnrm2_v2': ('custom', 'hipBLAS nrm2, then, in host pointer mode, if the result is outside [4e-19, 1e19] (sum of squares may have overflowed or underflowed) redone on a copy scaled by 1/max|x|: cuBLAS is overflow-safe, rocBLAS is not (measured). Device pointer mode and complex variants (Scnrm2, Dznrm2) are NOT protected'),
 'cublasSnrm2_v2_64': ('custom', 'as cublasSnrm2_v2'),
 'cublasDnrm2_v2': ('custom', 'as cublasSnrm2_v2 with window [4e-154, 1e154]'),
 'cublasDnrm2_v2_64': ('custom', 'as cublasDnrm2_v2'),
 'cublasGemmEx': ('custom', 'fp32 and fp64 data (types equal, compute 32F/64F/PEDANTIC, FAST_* as fp32 with a notice) go to Sgemm/Dgemm; every other combination goes to hipblasGemmEx (f16, bf16, int8->int32, complex) and gets whatever rocBLAS says'),
 'cublasGemmEx_64': ('custom', 'as cublasGemmEx, int64 sizes'),
 'cublasSgemmEx': ('custom', 'as GemmEx with compute type 32F (R_32F data: hipblasSgemm; f16/bf16 data: hipblasGemmEx)'),
 'cublasSgemmEx_64': ('custom', 'as cublasSgemmEx, int64 sizes'),
}

_NEW_CUSTOM = {}
for _p, _t, _w in (('S', 'float', ''), ('D', 'double', ''), ('Sc', 'complex float', ''), ('Dz', 'complex double', '')):
    for _suf in ('_v2', '_v2_64'):
        _NEW_CUSTOM['cublas%snrm2%s' % (_p, _suf)] = ('custom', 'hipBLAS nrm2, then, if the result is outside the safe window ([4e-19,1e19] float, [4e-154,1e154] double) redone on a copy scaled by 1/max|x|: cuBLAS is overflow-safe, rocBLAS is not (measured). Device pointer mode: computed in host mode into a local and copied to the caller pointer on the stream, then the stream is synchronised')
for _n in ('Isamax', 'Idamax'):
    for _suf in ('_v2', '_v2_64'):
        _NEW_CUSTOM['cublas%s%s' % (_n, _suf)] = ('custom', 'hipBLAS iamax; host pointer mode: one asum call afterwards, and if it is NaN the vector is read back and the first largest |x| ignoring NaN is returned (cuBLAS skips NaN, rocBLAS does not). XV_IAMAX_NAN=0 turns the guard off')
for _n in ('CopyEx', 'SwapEx', 'AsumEx', 'IamaxEx', 'IaminEx'):
    for _suf in ('', '_64'):
        _NEW_CUSTOM['cublas%s%s' % (_n, _suf)] = ('custom', 'dispatch on the element type (R_32F, R_64F, C_32F, C_64F) to the typed hipBLAS function; other types NOT_SUPPORTED')
for _n in ('Sgemm', 'Dgemm'):
    for _suf in ('', '_64'):
        _NEW_CUSTOM['cublas%sGroupedBatched%s' % (_n, _suf)] = ('custom', 'loop over the groups, one hipBLAS batched gemm per group; host arrays and host pointer mode only (device mode NOT_SUPPORTED)')
for _P in 'SDCZ':
    _NEW_CUSTOM['cublas%stpttr' % _P] = ('custom', 'packed to triangular: one device-to-device copy per column on the handle stream (no GPU code of ours)')
    _NEW_CUSTOM['cublas%strttp' % _P] = ('custom', 'triangular to packed: one device-to-device copy per column on the handle stream')
for _n in ('Create', 'Destroy', 'MatmulDescCreate', 'MatmulDescDestroy', 'MatmulDescSetAttribute', 'MatmulDescGetAttribute', 'MatrixLayoutCreate', 'MatrixLayoutDestroy',
           'MatrixLayoutSetAttribute', 'MatrixLayoutGetAttribute', 'MatmulPreferenceCreate', 'MatmulPreferenceDestroy', 'MatmulPreferenceSetAttribute', 'MatmulPreferenceGetAttribute',
           'MatmulAlgoGetHeuristic', 'Matmul'):
    _NEW_CUSTOM['cublasLt' + _n] = ('custom', 'cublasLt lowered onto hipBLAS (shim/xv_blaslt.cpp): plain GEMM only (see M3_BLAS.md): col or row major layouts, no batch, epilogue DEFAULT or BIAS (fp32/fp64), host or device pointer mode; every other descriptor attribute is NOT_SUPPORTED')
for _n in ('Init', 'Shutdown', 'GetError', 'Alloc', 'Free'):
    _NEW_CUSTOM['cublas' + _n] = ('custom', 'legacy cublas.h: one global handle (cublasInit), a global error state (cublasGetError), see shim/xv_blas_legacy.inc')
for _P in 'SD':
    for _o in ('gemm', 'gemv', 'axpy', 'dot', 'scal', 'nrm2', 'asum'):
        _NEW_CUSTOM['cublas%s%s' % (_P, _o)] = ('custom', 'legacy cublas.h: scalars by value, transposes as chars, result by value; calls the v2 forwarder on the global handle and records the status for cublasGetError')
    _NEW_CUSTOM['cublasI%samax' % _P.lower()] = ('custom', 'legacy cublas.h: as the other legacy S/D calls')
for _n in ('Create', 'Destroy', 'DeviceSelect', 'SetBlockDim', 'GetBlockDim', 'Sgemm', 'Dgemm'):
    _NEW_CUSTOM['cublasXt' + _n] = ('custom', 'cublasXt on ONE device (shim/xv_blas_xt.inc): host matrices copied to the device, hipBLAS gemm, copied back; whole matrices, no tiling, no multi-GPU; block dimension stored')
CUSTOM.update(_NEW_CUSTOM)
HIP_ALIAS = {'cublasCgemm3m': 'hipblasCgemm', 'cublasZgemm3m': 'hipblasZgemm', 'cublasCgemm3mBatched': 'hipblasCgemmBatched', 'cublasCgemm3mStridedBatched': 'hipblasCgemmStridedBatched'}

# direct rows whose hip function needs a documented caveat
NOTES = {
 'cublasHgemm': 'half in/out; rocBLAS computes in fp32 and rounds (cuBLAS: fp16 tensor cores): results are tolerance-only except for exact small-integer cases',
 'cublasSgemm_v2': 'rocBLAS Tensile kernels: different tile and accumulation order than cuBLAS (see semantic row "numerics")',
 'cublasDgemm_v2': 'as Sgemm',
 'cublasSdot_v2': 'rocBLAS reduces in a different tree: tolerance-only',
 
 'cublasSasum_v2': 'summation order differs; for exact (integer) inputs identical',
 'cublasIsamax_v2': 'index of the first maximum |x|, 1-based, both sides; ties pick the same (first) index',
}

# ------------------------------------------------------------------ build

def hip_name_for(name, hip):
    base = name[:-3] if name.endswith('_64') else name
    if base in HIP_ALIAS:
        h = HIP_ALIAS[base] + ('_64' if name.endswith('_64') else '')
        if h in hip:
            return h
    cands = []
    n = name
    cands.append(re.sub(r'_v2(_64)?$', lambda m: m.group(1) or '', n).replace('cublas', 'hipblas', 1))
    cands.append(n.replace('cublas', 'hipblas', 1))
    for c in cands:
        if c in hip:
            return c
    return None

def build(cuda_dir, hip_dir):
    hip = parse_hip(os.path.join(hip_dir, 'hipblas.h'))
    rows = []
    seen = set()
    sources = [('cublas_api.h', None), ('cublasXt.h', 'XT'), ('cublasLt.h', 'LT'), ('cublas.h', 'LEGACY')]
    for fn, forced in sources:
        p = os.path.join(cuda_dir, fn)
        if not os.path.exists(p):
            continue
        decl = parse_cuda(p)
        for ret, name, params, sig in decl:
            if name in seen:
                continue
            seen.add(name)
            area = forced or area_of(name, ret, params)
            if fn == 'cublasLt.h' and not name.startswith('cublasLt'):
                continue
            ck = [ckind(t) for t, _ in params]
            argmap = ','.join('%s:%s' % (pn or '_', k) for (t, pn), k in zip(params, ck))
            hn = '-'
            impl = 'stub'
            note = ''
            if name in CUSTOM and area in ('LT', 'LEGACY', 'XT'):
                impl, note = CUSTOM[name]
            elif area in ('XT', 'LT', 'LEGACY'):
                note = {'XT': 'cublasXt multi-GPU host API: not implemented (libcublas.so.13 exports it; the shim stubs it)',
                        'LT': 'cublasLt is a separate library: shim/xv_blaslt.cpp builds libcublasLt.so.13 where every call is a loud NOT_SUPPORTED stub (version and status-text calls work), so a program that links it loads and fails per call',
                        'LEGACY': 'legacy non-_v2 API (cublas.h): global implicit handle, error state in cublasGetError: not implemented'}[area]
                if area == 'LT':
                    impl = 'stub'
            elif name in CUSTOM:
                impl, note = CUSTOM[name]
                hn = hip_name_for(name, hip) or '-'
                if name in ('cublasGemmEx', 'cublasGemmEx_64'):
                    hn = hip_name_for(name, hip) or 'hipblasGemmEx'
                if name in ('cublasSgemmEx', 'cublasSgemmEx_64'):
                    hn = 'hipblasSgemm' + ('_64' if name.endswith('_64') else '')
                if name.endswith('_v2') or name.endswith('_v2_64'):
                    pass
            else:
                h = hip_name_for(name, hip)
                if h:
                    hret, hp = hip[h]
                    if len(hp) == len(params) and all((c, hkind(t)) in COMPAT for c, (t, _) in zip(ck, hp)):
                        impl, hn = 'direct', h
                        note = NOTES.get(name, '')
                        if (name[:-3] if name.endswith('_64') else name) in HIP_ALIAS:
                            note = 'no 3M algorithm in hipBLAS: forwarded to the plain complex gemm (%s), same result up to rounding' % h
                    else:
                        hn = h
                        note = 'hipBLAS has the function but the signature does not map one to one (%d vs %d parameters or incompatible kinds)' % (len(params), len(hp))
                else:
                    note = 'no hipBLAS function of this name'
            rows.append(dict(kind='func', area=area, cuda=name, hip=hn, impl=impl, argmap=argmap, cuda_val='', hip_val='', sig=sig, notes=note, tests=''))
    return rows, hip

def enum_rows():
    rows = []
    for ety, items, note in ENUMS:
        first = True
        for c, cv, h, hv in items:
            rows.append(dict(kind='enum', area=ety, cuda=c, hip=h, impl='map', argmap='', cuda_val=str(cv), hip_val=str(hv), sig='', notes=note if first else '', tests=''))
            first = False
    for k, c, h, note in SEMANTICS:
        rows.append(dict(kind='semantic', area=k, cuda=c, hip=h, impl='', argmap='', cuda_val='', hip_val='', sig='', notes=note, tests=''))
    return rows

def apply_tests(calls_tsv):
    """fill the tests column from results/blas_traced_calls.tsv (program<TAB>cuBLAS name, from XV_TRACE and the unsupported-call notices of a shim run)"""
    seen = {}
    for l in open(calls_tsv):
        prog, name = l.rstrip('\n').split('\t')
        seen.setdefault(name, set()).add(prog)
    rows = read()
    for r in rows:
        if r['kind'] == 'func':
            r['tests'] = ','.join(sorted(seen.get(r['cuda'], [])))
    with open(TABLE, 'w') as f:
        f.write('# generated by table/xvblas.py build from the CUDA 13.2 cuBLAS headers and ROCm 7.2 hipblas.h + the curated tables in the script; the tests column is preserved across builds\n')
        f.write('\t'.join(COLS) + '\n')
        for r in rows:
            f.write('\t'.join(r[c].replace('\t', ' ') for c in COLS) + '\n')

def load_tests(path):
    t = {}
    if os.path.exists(path):
        for l in open(path):
            if l.startswith('#') or l.startswith('kind\t'):
                continue
            f = l.rstrip('\n').split('\t')
            if len(f) == len(COLS) and f[10]:
                t[(f[0], f[2])] = f[10]
    return t

def write(rows, path):
    old = load_tests(path)
    with open(path, 'w') as f:
        f.write('# generated by table/xvblas.py build from the CUDA 13.2 cuBLAS headers and ROCm 7.2 hipblas.h + the curated tables in the script; the tests column is preserved across builds\n')
        f.write('\t'.join(COLS) + '\n')
        for r in rows:
            r['tests'] = old.get((r['kind'], r['cuda']), r['tests'])
            f.write('\t'.join(r[c].replace('\t', ' ') for c in COLS) + '\n')

def read(path=TABLE):
    rows = []
    for l in open(path):
        if l.startswith('#') or l.startswith('kind\t') or not l.strip():
            continue
        f = l.rstrip('\n').split('\t')
        f += [''] * (len(COLS) - len(f))
        rows.append(dict(zip(COLS, f)))
    return rows

# ------------------------------------------------------------------ gen
ABI = {'handle': 'void*', 'op': 'int', 'fill': 'int', 'side': 'int', 'diag': 'int', 'ptrmode': 'int', 'atomics': 'int', 'math': 'int',
       'compute': 'int', 'algo': 'int', 'dtype': 'int', 'stream': 'void*', 'int': 'int', 'i64': 'long long', 'float': 'float',
       'double': 'double', 'size': 'size_t', 'status': 'int', 'out_handle': 'void**', 'out_ptrmode': 'int*', 'out_atomics': 'int*',
       'out_math': 'int*', 'out_stream': 'void**', 'str': 'const char*', 'ptr': 'void*', 'other': 'void*'}
CONV = {'handle': '(hipblasHandle_t)%s', 'op': 'xv_op(%s)', 'fill': 'xv_fill(%s)', 'side': 'xv_side(%s)', 'diag': 'xv_diag(%s)',
        'ptrmode': '(hipblasPointerMode_t)%s', 'atomics': '(hipblasAtomicsMode_t)%s', 'dtype': '(hipDataType)%s', 'compute': 'xv_compute(%s)',
        'algo': 'xv_algo(%s)', 'stream': 'xv_stream(%s)', 'int': '(int)%s', 'i64': '(int64_t)%s', 'float': '%s', 'double': '%s', 'size': '%s'}

def gen(out, lt_out=None):
    rows = [r for r in read() if r['kind'] == 'func']
    lt_lines = ['// generated by table/xvblas.py gen from table/xv_blas.tsv: do not edit', '']
    rows_lt = [r for r in rows if r['area'] == 'LT']
    rows = [r for r in rows if r['area'] != 'LT']
    for r in rows_lt:
        if r['impl'] == 'stub':
            lt_lines.append('extern "C" XV_EXPORT int %s() { return xv_unsupported("%s"); }' % (r['cuda'], r['cuda']))
    if lt_out:
        open(lt_out, 'w').write('\n'.join(lt_lines) + '\n')
    hip = None
    L = ['// generated by table/xvblas.py gen from table/xv_blas.tsv: do not edit', '']
    n_direct = n_stub = n_custom = 0
    for r in rows:
        name, impl = r['cuda'], r['impl']
        pm = [tuple(x.split(':')) for x in r['argmap'].split(',')] if r['argmap'] else []
        if impl == 'direct':
            sigs = []
            for i, (pn, k) in enumerate(pm):
                sigs.append('%s a%d' % (ABI[k], i))
            call = []
            hk = r['_hipkinds'] if '_hipkinds' in r else None
            L.append('extern "C" XV_EXPORT int %s(%s) {' % (name, ', '.join(sigs) or 'void'))
            L.append('  XV_TRACE("%s");' % name)
            if re.match(r'cublas[SDCZ]gemv(_v2)?(_64)?$', name):
                L.append('  if (a2 < 0 || a3 < 0) return XB_OK;   // cuBLAS quick-returns SUCCESS for a negative m or n (measured); rocBLAS says INVALID_VALUE')
            if re.match(r'cublas[SDCZ]dot[uc]?(_v2)?(_64)?$', name):
                L.append('  { hipblasPointerMode_t pm_; if (!a6 && hipblasGetPointerMode((hipblasHandle_t)a0, &pm_) == HIPBLAS_STATUS_SUCCESS && pm_ == HIPBLAS_POINTER_MODE_HOST) return XB_MAPPING_ERROR; }   // cuBLAS: MAPPING_ERROR for a NULL host result (measured)')
            args = []
            for i, (pn, k) in enumerate(pm):
                if k == 'ptr':
                    args.append('xv_any{a%d}' % i)
                else:
                    args.append(CONV[k] % ('a%d' % i))
            L.append('  return xv_status(%s(%s));' % (r['hip'], ', '.join(args)))
            L.append('}')
            n_direct += 1
        elif impl == 'stub':
            L.append('extern "C" XV_EXPORT int %s() { return xv_unsupported("%s"); }' % (name, name))
            n_stub += 1
        else:
            n_custom += 1
    L.append('// %d direct, %d custom (hand written in xv_blas.cpp), %d stub' % (n_direct, n_custom, n_stub))
    open(out, 'w').write('\n'.join(L) + '\n')
    print('direct %d custom %d stub %d' % (n_direct, n_custom, n_stub))

def report():
    rows = [r for r in read() if r['kind'] == 'func']
    areas = ['LEVEL1', 'LEVEL2', 'LEVEL3', 'BATCHED', 'EX', 'HELPER', 'XT', 'LT', 'LEGACY', 'OTHER']
    c = Counter((r['area'], r['impl']) for r in rows)
    print('| area | cuBLAS functions | direct | custom | stub (NOT_SUPPORTED) | of the stubs: hipBLAS has a function | forwarded and exercised by a test | forwarded, never run |')
    print('|---|---|---|---|---|---|---|---|')
    tot = [0, 0, 0, 0, 0, 0, 0]
    for a in areas:
        rs = [r for r in rows if r['area'] == a]
        if not rs:
            continue
        has = sum(1 for r in rs if r['impl'] == 'stub' and r['hip'] != '-')
        fw = [r for r in rs if r['impl'] in ('direct', 'custom')]
        ex = sum(1 for r in fw if r['tests'])
        v = [len(rs), c[(a, 'direct')], c[(a, 'custom')], c[(a, 'stub')], has, ex, len(fw) - ex]
        tot = [x + y for x, y in zip(tot, v)]
        print('| %s | %d | %d | %d | %d | %d | %d | %d |' % ((a,) + tuple(v)))
    print('| total | %d | %d | %d | %d | %d | %d | %d |' % tuple(tot))

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['build', 'gen', 'report', 'stubs', 'tests'])
    ap.add_argument('--cuda-hdr'); ap.add_argument('--hip-hdr'); ap.add_argument('-o'); ap.add_argument('--lt')
    a = ap.parse_args()
    if a.cmd == 'build':
        rows, hip = build(a.cuda_hdr, a.hip_hdr)
        write(rows + enum_rows(), TABLE)
        print(len(rows), 'functions')
    elif a.cmd == 'gen':
        gen(a.o, a.lt)
    elif a.cmd == 'tests':
        apply_tests(a.o)
    elif a.cmd == 'report':
        report()
