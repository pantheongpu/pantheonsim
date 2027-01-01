// libcublas.so.13 on top of libhipblas.so.3 (rocBLAS): the cuBLAS (v2 and _64) entry points an nvcc-built program calls.
// The forwarders and the NOT_SUPPORTED stubs are generated from table/xv_blas.tsv (xv_gen_blas.inc, table/xvblas.py);
// this file holds the helper conversions (enums, status, streams) and the calls that need real mapping work (handle
// life cycle, stream, math mode, GemmEx/SgemmEx type checks, version and status strings).
#define __HIP_PLATFORM_AMD__ 1
#include <hip/hip_runtime_api.h>
#include <hipblas/hipblas.h>

#include <cmath>
#include <map>
#include <vector>
#include <mutex>
#include <set>
#include <string>

#include "xv_core.hpp"
#include "xv_types.h"

using namespace xv;

#define XV_TRACE(name) do { if (xv::trace_on()) xv::logf("%s", name); } while (0)

enum { XB_OK = 0, XB_NOT_INITIALIZED = 1, XB_ALLOC_FAILED = 3, XB_INVALID_VALUE = 7, XB_ARCH_MISMATCH = 8, XB_MAPPING_ERROR = 11,
       XB_EXECUTION_FAILED = 13, XB_INTERNAL_ERROR = 14, XB_NOT_SUPPORTED = 15 };

// A void* that converts to any pointer type: the generated forwarders pass pointers through without naming the element type.
struct xv_any {
  void* p;
  template <class T> operator T*() const { return (T*)p; }
};

static int xv_status(hipblasStatus_t s) {
  switch ((int)s) {
    case 0: return XB_OK;
    case 1: return XB_NOT_INITIALIZED;
    case 2: return XB_ALLOC_FAILED;
    case 3: return XB_INVALID_VALUE;
    case 4: return XB_MAPPING_ERROR;
    case 5: return XB_EXECUTION_FAILED;
    case 6: return XB_INTERNAL_ERROR;
    case 7: return XB_NOT_SUPPORTED;
    case 8: return XB_ARCH_MISMATCH;
    case 9: return XB_NOT_INITIALIZED;   // hipBLAS handle is nullptr: cuBLAS says NOT_INITIALIZED
    case 10: return XB_INVALID_VALUE;    // invalid enum
    default: return XB_INTERNAL_ERROR;
  }
}

// each unsupported name once on stderr (the cuBLAS twin of note_unsupported in xv_core.hpp)
static int xv_unsupported(const char* name, const char* why = nullptr) {
  static std::mutex m;
  static std::set<std::string> seen;
  std::lock_guard<std::mutex> g(m);
  std::string key = std::string(name) + (why ? why : "");
  if (seen.insert(key).second)
    logf("unsupported cuBLAS call %s%s%s: returning CUBLAS_STATUS_NOT_SUPPORTED (15)", name, why ? ": " : "", why ? why : "");
  return XB_NOT_SUPPORTED;
}
static void xv_note_once(const char* key, const char* text) {
  static std::mutex m;
  static std::set<std::string> seen;
  std::lock_guard<std::mutex> g(m);
  if (seen.insert(key).second) logf("%s", text);
}

static hipblasOperation_t xv_op(int o) {
  switch (o) {
    case 0: return HIPBLAS_OP_N;
    case 1: return HIPBLAS_OP_T;
    case 2: return HIPBLAS_OP_C;
    default: return (hipblasOperation_t)0;   // CUBLAS_OP_CONJG (3) and garbage: hipBLAS rejects 0 -> INVALID_VALUE
  }
}
static hipblasFillMode_t xv_fill(int f) {
  switch (f) {
    case 0: return HIPBLAS_FILL_MODE_LOWER;
    case 1: return HIPBLAS_FILL_MODE_UPPER;
    case 2: return HIPBLAS_FILL_MODE_FULL;
    default: return (hipblasFillMode_t)0;
  }
}
static hipblasSideMode_t xv_side(int s) {
  switch (s) {
    case 0: return HIPBLAS_SIDE_LEFT;
    case 1: return HIPBLAS_SIDE_RIGHT;
    default: return (hipblasSideMode_t)0;
  }
}
static hipblasDiagType_t xv_diag(int d) {
  switch (d) {
    case 0: return HIPBLAS_DIAG_NON_UNIT;
    case 1: return HIPBLAS_DIAG_UNIT;
    default: return (hipblasDiagType_t)0;
  }
}
static hipblasComputeType_t xv_compute(int c) {
  switch (c) {
    case 64: return HIPBLAS_COMPUTE_16F;
    case 65: return HIPBLAS_COMPUTE_16F_PEDANTIC;
    case 68: return HIPBLAS_COMPUTE_32F;
    case 69: return HIPBLAS_COMPUTE_32F_PEDANTIC;
    case 74: return HIPBLAS_COMPUTE_32F_FAST_16F;
    case 75: return HIPBLAS_COMPUTE_32F_FAST_16BF;
    case 77:
      xv_note_once("fast_tf32", "CUBLAS_COMPUTE_32F_FAST_TF32 requested: gfx1030 has no TF32, computing in plain fp32");
      return HIPBLAS_COMPUTE_32F;
    case 70: return HIPBLAS_COMPUTE_64F;
    case 71: return HIPBLAS_COMPUTE_64F_PEDANTIC;
    case 72: return HIPBLAS_COMPUTE_32I;
    case 73: return HIPBLAS_COMPUTE_32I_PEDANTIC;
    default: return (hipblasComputeType_t)-1;   // 78, 79 (emulated) and garbage: the backend rejects it
  }
}
static hipblasGemmAlgo_t xv_algo(int) { return HIPBLAS_GEMM_DEFAULT; }   // every cuBLAS algorithm number is only a hint
static hipStream_t xv_stream(void* s) {
  switch ((uintptr_t)s) {
    case XV_STREAM_LEGACY: return nullptr;               // the legacy default stream is HIP's null stream
    case XV_STREAM_PER_THREAD: return hipStreamPerThread;
    default: return (hipStream_t)s;
  }
}

// ------------------------------------------------------------------ handle records
struct HandleRec { void* cuda_stream = nullptr; int math = 0; };
static std::mutex g_mu;
static std::map<void*, HandleRec>& recs() { static std::map<void*, HandleRec> m; return m; }

#include "xv_gen_blas.inc"

extern "C" XV_EXPORT int cublasCreate_v2(void** handle) { XV_TRACE("cublasCreate_v2");
  if (!handle) return XB_INVALID_VALUE;
  hipblasHandle_t h = nullptr;
  hipblasStatus_t s = hipblasCreate(&h);
  if (s != HIPBLAS_STATUS_SUCCESS) return xv_status(s);
  hipblasSetAtomicsMode(h, HIPBLAS_ATOMICS_NOT_ALLOWED);   // cuBLAS default; rocBLAS defaults to ALLOWED
  { std::lock_guard<std::mutex> g(g_mu); recs()[(void*)h] = HandleRec(); }
  *handle = (void*)h;
  return XB_OK;
}
extern "C" XV_EXPORT int cublasDestroy_v2(void* handle) { XV_TRACE("cublasDestroy_v2");
  { std::lock_guard<std::mutex> g(g_mu); recs().erase(handle); }
  return xv_status(hipblasDestroy((hipblasHandle_t)handle));
}
extern "C" XV_EXPORT int cublasSetStream_v2(void* handle, void* stream) { XV_TRACE("cublasSetStream_v2");
  int r = xv_status(hipblasSetStream((hipblasHandle_t)handle, xv_stream(stream)));
  if (r == XB_OK) { std::lock_guard<std::mutex> g(g_mu); recs()[handle].cuda_stream = stream; }
  return r;
}
extern "C" XV_EXPORT int cublasSetStream_v2_64(void* handle, void* stream) { return cublasSetStream_v2(handle, stream); }
extern "C" XV_EXPORT int cublasGetStream_v2(void* handle, void** stream) { XV_TRACE("cublasGetStream_v2");
  if (!stream) return XB_INVALID_VALUE;
  std::lock_guard<std::mutex> g(g_mu);
  auto it = recs().find(handle);
  if (it == recs().end()) return XB_NOT_INITIALIZED;
  *stream = it->second.cuda_stream;
  return XB_OK;
}
extern "C" XV_EXPORT int cublasGetVersion_v2(void* handle, int* version) { XV_TRACE("cublasGetVersion_v2");
  if (!version) return XB_INVALID_VALUE;
  (void)handle;   // the real library does not look at the handle either (measured: a NULL handle succeeds)
  *version = 130300;
  return XB_OK;
}
extern "C" XV_EXPORT int cublasGetProperty(int type, int* value) { XV_TRACE("cublasGetProperty");
  if (!value) return XB_INVALID_VALUE;
  switch (type) {   // libraryPropertyType: MAJOR_VERSION 0, MINOR_VERSION 1, PATCH_LEVEL 2
    case 0: *value = 13; return XB_OK;
    case 1: *value = 3; return XB_OK;
    case 2: *value = 0; return XB_OK;
    default: return XB_INVALID_VALUE;
  }
}
extern "C" XV_EXPORT size_t cublasGetCudartVersion(void) { return 13020; }

extern "C" XV_EXPORT int cublasSetMathMode(void* handle, int mode) { XV_TRACE("cublasSetMathMode");
  if (mode < 0 || mode > 31) return XB_INVALID_VALUE;   // the real library rejects e.g. 99 (valid: the enum 0..4 or'ed with the flags 8 and 16)
  { std::lock_guard<std::mutex> g(g_mu); auto it = recs().find(handle); if (it == recs().end()) return XB_NOT_INITIALIZED; it->second.math = mode; }
  if ((mode & 7) == 3 || (mode & 7) == 1 || (mode & 7) == 4 || (mode & 8))
    xv_note_once("mathmode", "cublasSetMathMode TF32/tensor-op/emulation mode: stored; gfx1030 has no TF32, fp32 and fp64 routines stay plain fp32/fp64");
  return XB_OK;
}
extern "C" XV_EXPORT int cublasGetMathMode(void* handle, int* mode) { XV_TRACE("cublasGetMathMode");
  if (!mode) return XB_INVALID_VALUE;
  std::lock_guard<std::mutex> g(g_mu);
  auto it = recs().find(handle);
  if (it == recs().end()) return XB_NOT_INITIALIZED;
  *mode = it->second.math;
  return XB_OK;
}
extern "C" XV_EXPORT int cublasSetWorkspace_v2(void* handle, void* ws, size_t bytes) { XV_TRACE("cublasSetWorkspace_v2");
  { std::lock_guard<std::mutex> g(g_mu); if (!recs().count(handle)) return XB_NOT_INITIALIZED; }
  return xv_status(hipblasSetWorkspace((hipblasHandle_t)handle, ws, bytes));   // rocBLAS uses the user buffer instead of its own allocation
}
extern "C" XV_EXPORT int cublasSetPointerMode_v2(void* handle, int mode) { XV_TRACE("cublasSetPointerMode_v2");
  if (mode != 0 && mode != 1) return XB_INVALID_VALUE;
  return xv_status(hipblasSetPointerMode((hipblasHandle_t)handle, (hipblasPointerMode_t)mode));
}
extern "C" XV_EXPORT int cublasGetPointerMode_v2(void* handle, int* mode) { XV_TRACE("cublasGetPointerMode_v2");
  if (!mode) return XB_INVALID_VALUE;
  hipblasPointerMode_t m = HIPBLAS_POINTER_MODE_HOST;
  int r = xv_status(hipblasGetPointerMode((hipblasHandle_t)handle, &m));
  if (r == XB_OK) *mode = (int)m;
  return r;
}
extern "C" XV_EXPORT int cublasSetAtomicsMode(void* handle, int mode) { XV_TRACE("cublasSetAtomicsMode");
  if (mode != 0 && mode != 1) return XB_INVALID_VALUE;
  return xv_status(hipblasSetAtomicsMode((hipblasHandle_t)handle, (hipblasAtomicsMode_t)mode));
}
extern "C" XV_EXPORT int cublasGetAtomicsMode(void* handle, int* mode) { XV_TRACE("cublasGetAtomicsMode");
  if (!mode) return XB_INVALID_VALUE;
  hipblasAtomicsMode_t m = HIPBLAS_ATOMICS_NOT_ALLOWED;
  int r = xv_status(hipblasGetAtomicsMode((hipblasHandle_t)handle, &m));
  if (r == XB_OK) *mode = (int)m;
  return r;
}

#define XVNAME cublasGetStatusName
#define XVSTRING cublasGetStatusString
#include "xv_blas_status.inc"
#undef XVNAME
#undef XVSTRING

// ------------------------------------------------------------------ helpers shared by the custom functions below
struct xv_c32 { float re, im; };
struct xv_c64 { double re, im; };
static double xv_mag(float v) { return v < 0 ? -(double)v : (double)v; }
static double xv_mag(double v) { return v < 0 ? -v : v; }
static double xv_mag(xv_c32 v) { return xv_mag(v.re) + xv_mag(v.im); }   // |re|+|im|, what icamax uses: enough to scale by
static double xv_mag(xv_c64 v) { return xv_mag(v.re) + xv_mag(v.im); }
static hipStream_t xv_hstream(hipblasHandle_t hh) { hipStream_t s = nullptr; hipblasGetStream(hh, &s); return s; }
static bool xv_env_on(const char* name) { const char* e = getenv(name); return !(e && e[0] == '0'); }

// ------------------------------------------------------------------ nrm2: overflow/underflow-safe, real and complex, host and device pointer mode
// cuBLAS scales internally (measured on the A10G: nrm2 of {3e30, 4e30} is 5e30, of {3e-30, 4e-30} is 5e-30). rocBLAS squares and adds in the
// working type: inf and 0 for the same inputs. When the plain result is outside the window where the sum of squares is safe, the shim redoes the
// call on a copy scaled by 1/max|x|. In device pointer mode the call is made in host mode into a local, the result is copied to the caller's
// device pointer on the handle's stream and the stream is synchronised (the only synchronous behaviour the shim adds).
typedef hipblasStatus_t (*xv_nrm2_fn)(hipblasHandle_t, int64_t, const void*, int64_t, void*);
typedef hipblasStatus_t (*xv_iamax_fn)(hipblasHandle_t, int64_t, const void*, int64_t, int64_t*);
typedef hipblasStatus_t (*xv_copy_fn)(hipblasHandle_t, int64_t, const void*, int64_t, void*, int64_t);
typedef hipblasStatus_t (*xv_rscal_fn)(hipblasHandle_t, int64_t, const void*, void*, int64_t);
template <class T, class R>
static int xv_nrm2_host(hipblasHandle_t hh, long long n, const T* x, long long incx, R* res, xv_nrm2_fn nrm2, xv_iamax_fn iamax, xv_copy_fn copy, xv_rscal_fn rscal, double lo, double hi) {
  int st = xv_status(nrm2(hh, n, x, incx, res));
  if (st != XB_OK || n <= 0 || incx <= 0) return st;
  double r = (double)*res;
  if (r != r || (r > lo && r < hi)) return st;                 // NaN stays NaN; the sum of squares was safe
  int64_t idx = 0;
  if (iamax(hh, n, x, incx, &idx) != HIPBLAS_STATUS_SUCCESS || idx < 1) return st;
  hipStream_t stream = xv_hstream(hh);
  T amax;
  if (hipMemcpyAsync(&amax, x + (idx - 1) * incx, sizeof(T), hipMemcpyDeviceToHost, stream) != hipSuccess || hipStreamSynchronize(stream) != hipSuccess) return st;
  double a = xv_mag(amax);
  if (a == 0) return st;
  if (a != a || a > 1e308 || (sizeof(R) == 4 && a > 3.4e38)) { *res = (R)a; return st; }   // Inf (or NaN) in the input: the norm is Inf (NaN)
  T* tmp = nullptr;
  if (hipMalloc((void**)&tmp, (size_t)n * sizeof(T)) != hipSuccess) return st;
  R inv = (R)(1.0 / a);
  int st2 = xv_status(copy(hh, n, x, incx, tmp, 1));
  if (st2 == XB_OK) st2 = xv_status(rscal(hh, n, &inv, tmp, 1));
  if (st2 == XB_OK) st2 = xv_status(nrm2(hh, n, tmp, 1, res));
  (void)hipStreamSynchronize(stream);
  (void)hipFree(tmp);
  if (st2 != XB_OK) return st2;
  *res = (R)((double)*res * a);
  return XB_OK;
}
template <class T, class R>
static int xv_nrm2_safe(void* h, long long n, const T* x, long long incx, R* res, xv_nrm2_fn nrm2, xv_iamax_fn iamax, xv_copy_fn copy, xv_rscal_fn rscal, double lo, double hi) {
  hipblasHandle_t hh = (hipblasHandle_t)h;
  hipblasPointerMode_t pm = HIPBLAS_POINTER_MODE_HOST;
  if (hipblasGetPointerMode(hh, &pm) != HIPBLAS_STATUS_SUCCESS) return XB_NOT_INITIALIZED;
  if (pm == HIPBLAS_POINTER_MODE_HOST) return xv_nrm2_host(hh, n, x, incx, res, nrm2, iamax, copy, rscal, lo, hi);
  R local = 0;
  hipblasSetPointerMode(hh, HIPBLAS_POINTER_MODE_HOST);
  int st = xv_nrm2_host(hh, n, x, incx, &local, nrm2, iamax, copy, rscal, lo, hi);
  hipblasSetPointerMode(hh, HIPBLAS_POINTER_MODE_DEVICE);
  if (st == XB_OK) {
    hipStream_t s = xv_hstream(hh);
    if (hipMemcpyAsync(res, &local, sizeof(R), hipMemcpyHostToDevice, s) != hipSuccess || hipStreamSynchronize(s) != hipSuccess) return XB_MAPPING_ERROR;
  }
  return st;
}
#define XV_NRM2(NAME, T, R, HN, HI, HC, HS, LO, HI_) \
extern "C" XV_EXPORT int NAME##_64(void* h, long long n, const T* x, long long incx, R* r) { XV_TRACE(#NAME "_64"); \
  return xv_nrm2_safe<T, R>(h, n, x, incx, r, (xv_nrm2_fn)HN##_64, (xv_iamax_fn)HI##_64, (xv_copy_fn)HC##_64, (xv_rscal_fn)HS##_64, LO, HI_); } \
extern "C" XV_EXPORT int NAME(void* h, int n, const T* x, int incx, R* r) { XV_TRACE(#NAME); return NAME##_64(h, n, x, incx, r); }
XV_NRM2(cublasSnrm2_v2, float, float, hipblasSnrm2, hipblasIsamax, hipblasScopy, hipblasSscal, 4e-19, 1e19)
XV_NRM2(cublasDnrm2_v2, double, double, hipblasDnrm2, hipblasIdamax, hipblasDcopy, hipblasDscal, 4e-154, 1e154)
XV_NRM2(cublasScnrm2_v2, xv_c32, float, hipblasScnrm2, hipblasIcamax, hipblasCcopy, hipblasCsscal, 4e-19, 1e19)
XV_NRM2(cublasDznrm2_v2, xv_c64, double, hipblasDznrm2, hipblasIzamax, hipblasZcopy, hipblasZdscal, 4e-154, 1e154)

// ------------------------------------------------------------------ iamax: NaN rule of cuBLAS
// cuBLAS skips NaN ({1, NaN, 3, 4} -> 4); rocBLAS returns another index. In host pointer mode the shim asks asum (NaN if any element is NaN, one extra
// call per iamax; XV_IAMAX_NAN=0 turns it off) and only then reads the vector back and picks the first largest |x| ignoring NaN. Device mode: not guarded.
template <class T>
static int xv_iamax_safe(void* h, long long n, const T* x, long long incx, int64_t* res64, int* res32, int (*plain)(hipblasHandle_t, long long, const T*, long long, void*), hipblasStatus_t (*asum)(hipblasHandle_t, int64_t, const T*, int64_t, T*)) {
  hipblasHandle_t hh = (hipblasHandle_t)h;
  void* res = res64 ? (void*)res64 : (void*)res32;
  int st = plain(hh, n, x, incx, res);
  hipblasPointerMode_t pm = HIPBLAS_POINTER_MODE_HOST;
  if (st != XB_OK || n <= 0 || incx <= 0 || !xv_env_on("XV_IAMAX_NAN") || hipblasGetPointerMode(hh, &pm) != HIPBLAS_STATUS_SUCCESS || pm != HIPBLAS_POINTER_MODE_HOST) return st;
  T s = 0;
  if (asum(hh, n, x, incx, &s) != HIPBLAS_STATUS_SUCCESS || s == s) return st;
  hipStream_t stream = xv_hstream(hh);
  std::vector<T> hv((size_t)n);
  if (hipMemcpy2DAsync(hv.data(), sizeof(T), x, (size_t)incx * sizeof(T), sizeof(T), (size_t)n, hipMemcpyDeviceToHost, stream) != hipSuccess || hipStreamSynchronize(stream) != hipSuccess) return st;
  long long best = -1; double bv = -1;
  for (long long i = 0; i < n; i++) { double v = (double)hv[i]; if (v != v) continue; v = v < 0 ? -v : v; if (v > bv) { bv = v; best = i; } }
  long long idx = best < 0 ? 1 : best + 1;
  if (res64) *res64 = idx; else *res32 = (int)idx;
  return XB_OK;
}
#define XV_IAMAX(P, T, HI, HA) \
static int xv_plain_##P(hipblasHandle_t hh, long long n, const T* x, long long incx, void* r) { return xv_status(HI##_64(hh, n, x, incx, (int64_t*)r)); } \
static int xv_plain32_##P(hipblasHandle_t hh, long long n, const T* x, long long incx, void* r) { return xv_status(HI(hh, (int)n, x, (int)incx, (int*)r)); } \
extern "C" XV_EXPORT int cublasI##P##amax_v2_64(void* h, long long n, const T* x, long long incx, long long* r) { XV_TRACE("cublasI" #P "amax_v2_64"); return xv_iamax_safe<T>(h, n, x, incx, (int64_t*)r, nullptr, xv_plain_##P, HA##_64); } \
extern "C" XV_EXPORT int cublasI##P##amax_v2(void* h, int n, const T* x, int incx, int* r) { XV_TRACE("cublasI" #P "amax_v2"); return xv_iamax_safe<T>(h, n, x, incx, nullptr, r, xv_plain32_##P, HA##_64); }
XV_IAMAX(s, float, hipblasIsamax, hipblasSasum)
XV_IAMAX(d, double, hipblasIdamax, hipblasDasum)

// ------------------------------------------------------------------ GemmEx / SgemmEx: fp32/fp64 through Sgemm/Dgemm, every other type through hipblasGemmEx
static bool xv_gemmex_plain(int at, int bt, int ct, int comp, int* kind) {
  if (at == 0 && bt == 0 && ct == 0 && (comp == 68 || comp == 69 || comp == 74 || comp == 75 || comp == 77)) {
    if (comp == 74 || comp == 75 || comp == 77) xv_note_once("gemmex_fast", "cublasGemmEx fast-compute type on fp32 data: running plain fp32 (no TF32/half rounding of the inputs)");
    *kind = 0; return true;
  }
  if (at == 1 && bt == 1 && ct == 1 && (comp == 70 || comp == 71)) { *kind = 1; return true; }
  return false;
}
static int xv_gemmex64(void* h, int ta, int tb, long long m, long long n, long long k, const void* alpha, const void* A, int at, long long lda,
                       const void* B, int bt, long long ldb, const void* beta, void* C, int ct, long long ldc, int comp, const char* name) {
  hipblasHandle_t hh = (hipblasHandle_t)h; int kind = 0;
  if (xv_gemmex_plain(at, bt, ct, comp, &kind))
    return kind == 0 ? xv_status(hipblasSgemm_64(hh, xv_op(ta), xv_op(tb), m, n, k, (const float*)alpha, (const float*)A, lda, (const float*)B, ldb, (const float*)beta, (float*)C, ldc))
                     : xv_status(hipblasDgemm_64(hh, xv_op(ta), xv_op(tb), m, n, k, (const double*)alpha, (const double*)A, lda, (const double*)B, ldb, (const double*)beta, (double*)C, ldc));
  hipblasComputeType_t ct2 = xv_compute(comp);
  if ((int)ct2 < 0) return xv_unsupported(name, "compute type has no hipBLAS equivalent");
  return xv_status(hipblasGemmEx_64(hh, xv_op(ta), xv_op(tb), m, n, k, alpha, A, (hipDataType)at, lda, B, (hipDataType)bt, ldb, beta, C, (hipDataType)ct, ldc, ct2, HIPBLAS_GEMM_DEFAULT));
}
extern "C" XV_EXPORT int cublasGemmEx_64(void* h, int ta, int tb, long long m, long long n, long long k, const void* alpha, const void* A, int at, long long lda,
                                         const void* B, int bt, long long ldb, const void* beta, void* C, int ct, long long ldc, int comp, int algo) {
  XV_TRACE("cublasGemmEx_64"); (void)algo; return xv_gemmex64(h, ta, tb, m, n, k, alpha, A, at, lda, B, bt, ldb, beta, C, ct, ldc, comp, "cublasGemmEx_64");
}
extern "C" XV_EXPORT int cublasGemmEx(void* h, int ta, int tb, int m, int n, int k, const void* alpha, const void* A, int at, int lda,
                                      const void* B, int bt, int ldb, const void* beta, void* C, int ct, int ldc, int comp, int algo) {
  XV_TRACE("cublasGemmEx"); (void)algo; return xv_gemmex64(h, ta, tb, m, n, k, alpha, A, at, lda, B, bt, ldb, beta, C, ct, ldc, comp, "cublasGemmEx");
}
extern "C" XV_EXPORT int cublasSgemmEx_64(void* h, int ta, int tb, long long m, long long n, long long k, const float* alpha, const void* A, int at, long long lda,
                                          const void* B, int bt, long long ldb, const float* beta, void* C, int ct, long long ldc) {
  XV_TRACE("cublasSgemmEx_64"); return xv_gemmex64(h, ta, tb, m, n, k, alpha, A, at, lda, B, bt, ldb, beta, C, ct, ldc, 68, "cublasSgemmEx_64");
}
extern "C" XV_EXPORT int cublasSgemmEx(void* h, int ta, int tb, int m, int n, int k, const float* alpha, const void* A, int at, int lda,
                                       const void* B, int bt, int ldb, const float* beta, void* C, int ct, int ldc) {
  XV_TRACE("cublasSgemmEx"); return xv_gemmex64(h, ta, tb, m, n, k, alpha, A, at, lda, B, bt, ldb, beta, C, ct, ldc, 68, "cublasSgemmEx");
}

// ------------------------------------------------------------------ Ex family by element type: Copy, Swap, Asum, Iamax, Iamin (R_32F, R_64F, C_32F, C_64F)
#define XV_EX_COPYSWAP(NAME, FN) \
static int xv_##NAME(void* h, long long n, void* x, int xt, long long incx, void* y, int yt, long long incy, const char* nm) { \
  hipblasHandle_t hh = (hipblasHandle_t)h; if (xt != yt) return xv_unsupported(nm, "x and y types differ"); \
  switch (xt) { \
    case 0: return xv_status(hipblasS##FN##_64(hh, n, (float*)x, incx, (float*)y, incy)); \
    case 1: return xv_status(hipblasD##FN##_64(hh, n, (double*)x, incx, (double*)y, incy)); \
    case 4: return xv_status(hipblasC##FN##_64(hh, n, (hipComplex*)x, incx, (hipComplex*)y, incy)); \
    case 5: return xv_status(hipblasZ##FN##_64(hh, n, (hipDoubleComplex*)x, incx, (hipDoubleComplex*)y, incy)); \
    default: return xv_unsupported(nm, "element type is not fp32/fp64/complex"); } } \
extern "C" XV_EXPORT int cublas##NAME##Ex_64(void* h, long long n, void* x, int xt, long long incx, void* y, int yt, long long incy) { XV_TRACE("cublas" #NAME "Ex_64"); return xv_##NAME(h, n, x, xt, incx, y, yt, incy, "cublas" #NAME "Ex_64"); } \
extern "C" XV_EXPORT int cublas##NAME##Ex(void* h, int n, void* x, int xt, int incx, void* y, int yt, int incy) { XV_TRACE("cublas" #NAME "Ex"); return xv_##NAME(h, n, x, xt, incx, y, yt, incy, "cublas" #NAME "Ex"); }
XV_EX_COPYSWAP(Copy, copy)
XV_EX_COPYSWAP(Swap, swap)
static int xv_AsumEx(void* h, long long n, const void* x, int xt, long long incx, void* r, int rt, const char* nm) {
  hipblasHandle_t hh = (hipblasHandle_t)h;
  switch (xt) {
    case 0: if (rt != 0) break; return xv_status(hipblasSasum_64(hh, n, (const float*)x, incx, (float*)r));
    case 1: if (rt != 1) break; return xv_status(hipblasDasum_64(hh, n, (const double*)x, incx, (double*)r));
    case 4: case 5: return xv_unsupported(nm, "cuBLAS 13.3 itself returns NOT_SUPPORTED for complex AsumEx (measured); use cublasScasum");
    default: return xv_unsupported(nm, "element type is not fp32/fp64/complex");
  }
  return xv_unsupported(nm, "result type is not the real type of x");
}
extern "C" XV_EXPORT int cublasAsumEx_64(void* h, long long n, const void* x, int xt, long long incx, void* r, int rt, int et) { XV_TRACE("cublasAsumEx_64"); (void)et; return xv_AsumEx(h, n, x, xt, incx, r, rt, "cublasAsumEx_64"); }
extern "C" XV_EXPORT int cublasAsumEx(void* h, int n, const void* x, int xt, int incx, void* r, int rt, int et) { XV_TRACE("cublasAsumEx"); (void)et; return xv_AsumEx(h, n, x, xt, incx, r, rt, "cublasAsumEx"); }
#define XV_EX_IAM(NAME, FN) \
extern "C" XV_EXPORT int cublas##NAME##Ex_64(void* h, long long n, const void* x, int xt, long long incx, long long* r) { XV_TRACE("cublas" #NAME "Ex_64"); hipblasHandle_t hh = (hipblasHandle_t)h; \
  switch (xt) { case 0: return xv_status(hipblasIs##FN##_64(hh, n, (const float*)x, incx, (int64_t*)r)); case 1: return xv_status(hipblasId##FN##_64(hh, n, (const double*)x, incx, (int64_t*)r)); \
    case 4: return xv_status(hipblasIc##FN##_64(hh, n, (const hipComplex*)x, incx, (int64_t*)r)); case 5: return xv_status(hipblasIz##FN##_64(hh, n, (const hipDoubleComplex*)x, incx, (int64_t*)r)); \
    default: return xv_unsupported("cublas" #NAME "Ex_64", "element type is not fp32/fp64/complex"); } } \
extern "C" XV_EXPORT int cublas##NAME##Ex(void* h, int n, const void* x, int xt, int incx, int* r) { XV_TRACE("cublas" #NAME "Ex"); hipblasHandle_t hh = (hipblasHandle_t)h; \
  switch (xt) { case 0: return xv_status(hipblasIs##FN(hh, n, (const float*)x, incx, r)); case 1: return xv_status(hipblasId##FN(hh, n, (const double*)x, incx, r)); \
    case 4: return xv_status(hipblasIc##FN(hh, n, (const hipComplex*)x, incx, r)); case 5: return xv_status(hipblasIz##FN(hh, n, (const hipDoubleComplex*)x, incx, r)); \
    default: return xv_unsupported("cublas" #NAME "Ex", "element type is not fp32/fp64/complex"); } }
XV_EX_IAM(Iamax, amax)
XV_EX_IAM(Iamin, amin)

// ------------------------------------------------------------------ grouped gemm as a loop over hipBLAS batched gemm (host arrays, host pointer mode)
template <class T, class Idx, class F>
static int xv_grouped(void* h, const int* ta, const int* tb, const Idx* m, const Idx* n, const Idx* k, const T* alpha, const T* const* A, const Idx* lda, const T* const* B,
                      const Idx* ldb, const T* beta, T* const* C, const Idx* ldc, Idx groups, const Idx* gsize, F fn, const char* nm) {
  hipblasHandle_t hh = (hipblasHandle_t)h; hipblasPointerMode_t pm = HIPBLAS_POINTER_MODE_HOST;
  if (hipblasGetPointerMode(hh, &pm) != HIPBLAS_STATUS_SUCCESS) return XB_NOT_INITIALIZED;
  if (pm != HIPBLAS_POINTER_MODE_HOST) return xv_unsupported(nm, "device pointer mode");
  if (groups < 0 || !ta || !tb || !m || !n || !k || !alpha || !beta || !lda || !ldb || !ldc || !gsize) return XB_INVALID_VALUE;
  long long off = 0;
  for (Idx g = 0; g < groups; g++) {
    if (gsize[g] > 0) { int st = xv_status(fn(hh, xv_op(ta[g]), xv_op(tb[g]), m[g], n[g], k[g], &alpha[g], A + off, lda[g], B + off, ldb[g], &beta[g], C + off, ldc[g], gsize[g])); if (st != XB_OK) return st; }
    off += gsize[g];
  }
  return XB_OK;
}
#define XV_GROUPED(NAME, T, HFN) \
extern "C" XV_EXPORT int NAME(void* h, const int* ta, const int* tb, const int* m, const int* n, const int* k, const T* al, const T* const* A, const int* lda, const T* const* B, const int* ldb, const T* be, T* const* C, const int* ldc, int gc, const int* gs) { \
  XV_TRACE(#NAME); return xv_grouped<T, int>(h, ta, tb, m, n, k, al, A, lda, B, ldb, be, C, ldc, gc, gs, [](hipblasHandle_t hh, hipblasOperation_t a, hipblasOperation_t b, int m_, int n_, int k_, const T* a_, const T* const* A_, int la, const T* const* B_, int lb, const T* b_, T* const* C_, int lc, int bc) { return HFN(hh, a, b, m_, n_, k_, a_, A_, la, B_, lb, b_, C_, lc, bc); }, #NAME); } \
extern "C" XV_EXPORT int NAME##_64(void* h, const int* ta, const int* tb, const int64_t* m, const int64_t* n, const int64_t* k, const T* al, const T* const* A, const int64_t* lda, const T* const* B, const int64_t* ldb, const T* be, T* const* C, const int64_t* ldc, int64_t gc, const int64_t* gs) { \
  XV_TRACE(#NAME "_64"); return xv_grouped<T, int64_t>(h, ta, tb, m, n, k, al, A, lda, B, ldb, be, C, ldc, gc, gs, [](hipblasHandle_t hh, hipblasOperation_t a, hipblasOperation_t b, int64_t m_, int64_t n_, int64_t k_, const T* a_, const T* const* A_, int64_t la, const T* const* B_, int64_t lb, const T* b_, T* const* C_, int64_t lc, int64_t bc) { return HFN##_64(hh, a, b, m_, n_, k_, a_, A_, la, B_, lb, b_, C_, lc, bc); }, #NAME "_64"); }
XV_GROUPED(cublasSgemmGroupedBatched, float, hipblasSgemmBatched)
XV_GROUPED(cublasDgemmGroupedBatched, double, hipblasDgemmBatched)

// ------------------------------------------------------------------ packed <-> triangular copies (tpttr, trttp): device-to-device copies column by column
static int xv_tp(void* h, int uplo, long long n, const char* src, char* dst, long long ld, size_t es, bool packed_to_full) {
  hipblasHandle_t hh = (hipblasHandle_t)h;
  if (uplo != 0 && uplo != 1) return XB_INVALID_VALUE;
  if (n < 0 || ld < (n > 1 ? n : 1)) return XB_INVALID_VALUE;
  if (n == 0) return XB_OK;
  if (!src || !dst) return XB_INVALID_VALUE;
  hipStream_t s = xv_hstream(hh); long long p = 0;
  for (long long j = 0; j < n; j++) {
    long long cnt = uplo == 0 ? n - j : j + 1, full = uplo == 0 ? j * ld + j : j * ld;
    hipError_t e = packed_to_full ? hipMemcpyAsync(dst + full * es, src + p * es, cnt * es, hipMemcpyDeviceToDevice, s)
                                  : hipMemcpyAsync(dst + p * es, src + full * es, cnt * es, hipMemcpyDeviceToDevice, s);
    if (e != hipSuccess) return XB_EXECUTION_FAILED;
    p += cnt;
  }
  return XB_OK;
}
#define XV_TP(P, T) \
extern "C" XV_EXPORT int cublas##P##tpttr(void* h, int uplo, int n, const T* AP, T* A, int lda) { XV_TRACE("cublas" #P "tpttr"); return xv_tp(h, uplo, n, (const char*)AP, (char*)A, lda, sizeof(T), true); } \
extern "C" XV_EXPORT int cublas##P##trttp(void* h, int uplo, int n, const T* A, int lda, T* AP) { XV_TRACE("cublas" #P "trttp"); return xv_tp(h, uplo, n, (const char*)A, (char*)AP, lda, sizeof(T), false); }
XV_TP(S, float)
XV_TP(D, double)
XV_TP(C, xv_c32)
XV_TP(Z, xv_c64)

#include "xv_blas_legacy.inc"
#include "xv_blas_xt.inc"
