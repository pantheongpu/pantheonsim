// libcublasLt.so.13 on top of hipBLAS: cublasLtMatmul lowered onto hipblasGemmEx (hipBLASLt ships no gfx1030 kernels).
// Supported: handle, matmul descriptor (compute/scale type, transa/transb, pointer mode, epilogue DEFAULT or BIAS, bias pointer), matrix layouts (type, order col or
// row, rows, cols, ld; batch count 1 only), preference (accepted, ignored), heuristic (returns one algorithm, no workspace), cublasLtMatmul. Everything else
// is a loud NOT_SUPPORTED stub (generated from table/xv_blas.tsv, area LT). No epilogues beyond DEFAULT and BIAS; BIAS only for fp32/fp64 data.
#define __HIP_PLATFORM_AMD__ 1
#include <hip/hip_runtime_api.h>
#include <hipblas/hipblas.h>

#include <cstddef>
#include <cstring>
#include <vector>

#include "xv_core.hpp"
#include "xv_types.h"
using namespace xv;

#define XV_TRACE(name) do { if (xv::trace_on()) xv::logf("%s", name); } while (0)
enum { XB_OK = 0, XB_NOT_INITIALIZED = 1, XB_ALLOC_FAILED = 3, XB_INVALID_VALUE = 7, XB_MAPPING_ERROR = 11, XB_EXECUTION_FAILED = 13, XB_INTERNAL_ERROR = 14, XB_NOT_SUPPORTED = 15 };

static int xv_unsupported(const char* name, const char* why = nullptr) {
  static std::mutex m;
  static std::set<std::string> seen;
  std::lock_guard<std::mutex> g(m);
  std::string key = std::string(name) + (why ? why : "");
  if (seen.insert(key).second) logf("unsupported cuBLASLt call %s%s%s: returning CUBLAS_STATUS_NOT_SUPPORTED (15)", name, why ? ": " : "", why ? why : "");
  return XB_NOT_SUPPORTED;
}
static int xv_status(hipblasStatus_t s) {
  switch ((int)s) {
    case 0: return XB_OK; case 1: return XB_NOT_INITIALIZED; case 2: return XB_ALLOC_FAILED; case 3: return XB_INVALID_VALUE; case 4: return XB_MAPPING_ERROR;
    case 5: return XB_EXECUTION_FAILED; case 6: return XB_INTERNAL_ERROR; case 7: return XB_NOT_SUPPORTED; case 9: return XB_NOT_INITIALIZED; case 10: return XB_INVALID_VALUE;
    default: return XB_INTERNAL_ERROR;
  }
}
static hipblasOperation_t xv_op(int o) { return o == 0 ? HIPBLAS_OP_N : o == 1 ? HIPBLAS_OP_T : o == 2 ? HIPBLAS_OP_C : (hipblasOperation_t)0; }
static hipStream_t xv_stream(void* s) {
  switch ((uintptr_t)s) { case XV_STREAM_LEGACY: return nullptr; case XV_STREAM_PER_THREAD: return hipStreamPerThread; default: return (hipStream_t)s; }
}
static hipblasComputeType_t xv_compute(int c) {
  switch (c) {
    case 64: return HIPBLAS_COMPUTE_16F; case 65: return HIPBLAS_COMPUTE_16F_PEDANTIC; case 68: case 77: return HIPBLAS_COMPUTE_32F; case 69: return HIPBLAS_COMPUTE_32F_PEDANTIC;
    case 74: return HIPBLAS_COMPUTE_32F_FAST_16F; case 75: return HIPBLAS_COMPUTE_32F_FAST_16BF; case 70: return HIPBLAS_COMPUTE_64F; case 71: return HIPBLAS_COMPUTE_64F_PEDANTIC;
    case 72: return HIPBLAS_COMPUTE_32I; case 73: return HIPBLAS_COMPUTE_32I_PEDANTIC; default: return (hipblasComputeType_t)-1;
  }
}
#define XVNAME cublasLtGetStatusName
#define XVSTRING cublasLtGetStatusString
#include "xv_blas_status.inc"
extern "C" XV_EXPORT size_t cublasLtGetVersion(void) { return 130300; }
extern "C" XV_EXPORT size_t cublasLtGetCudartVersion(void) { return 13020; }

struct LtHandle { hipblasHandle_t h; };
struct LtDesc { int compute = 68, scale = 0, pm = 0, ta = 0, tb = 0, tc = 0; unsigned epilogue = 1; void* bias = nullptr; };
struct LtLayout { int type = 0, order = 0, batch = 1; uint64_t rows = 0, cols = 0; int64_t ld = 0, stride = 0; };
struct LtPref { int dummy = 0; };

extern "C" XV_EXPORT int cublasLtCreate(void** lt) { XV_TRACE("cublasLtCreate");
  if (!lt) return XB_INVALID_VALUE;
  hipblasHandle_t h = nullptr; int st = xv_status(hipblasCreate(&h)); if (st) return st;
  hipblasSetAtomicsMode(h, HIPBLAS_ATOMICS_NOT_ALLOWED);
  *lt = new LtHandle{h}; return XB_OK;
}
extern "C" XV_EXPORT int cublasLtDestroy(void* lt) { XV_TRACE("cublasLtDestroy"); if (!lt) return XB_INVALID_VALUE; int st = xv_status(hipblasDestroy(((LtHandle*)lt)->h)); delete (LtHandle*)lt; return st; }

extern "C" XV_EXPORT int cublasLtMatmulDescCreate(void** d, int compute, int scale) { XV_TRACE("cublasLtMatmulDescCreate");
  if (!d) return XB_INVALID_VALUE; auto* x = new LtDesc; x->compute = compute; x->scale = scale; *d = x; return XB_OK; }
extern "C" XV_EXPORT int cublasLtMatmulDescDestroy(void* d) { XV_TRACE("cublasLtMatmulDescDestroy"); delete (LtDesc*)d; return XB_OK; }
extern "C" XV_EXPORT int cublasLtMatmulDescSetAttribute(void* d, int attr, const void* buf, size_t size) { XV_TRACE("cublasLtMatmulDescSetAttribute");
  LtDesc* x = (LtDesc*)d; if (!x || !buf) return XB_INVALID_VALUE;
  switch (attr) {   // CUBLASLT_MATMUL_DESC_*: COMPUTE_TYPE 0, SCALE_TYPE 1, POINTER_MODE 2, TRANSA 3, TRANSB 4, TRANSC 5, EPILOGUE 7, BIAS_POINTER 8
    case 0: if (size != 4) return XB_INVALID_VALUE; x->compute = *(const int*)buf; return XB_OK;
    case 1: if (size != 4) return XB_INVALID_VALUE; x->scale = *(const int*)buf; return XB_OK;
    case 2: if (size != 4) return XB_INVALID_VALUE; x->pm = *(const int*)buf; return (x->pm == 0 || x->pm == 1) ? XB_OK : xv_unsupported("cublasLtMatmulDescSetAttribute", "pointer mode other than HOST/DEVICE");
    case 3: if (size != 4) return XB_INVALID_VALUE; x->ta = *(const int*)buf; return XB_OK;
    case 4: if (size != 4) return XB_INVALID_VALUE; x->tb = *(const int*)buf; return XB_OK;
    case 5: if (size != 4) return XB_INVALID_VALUE; x->tc = *(const int*)buf; return XB_OK;
    case 7: if (size != 4) return XB_INVALID_VALUE; x->epilogue = *(const unsigned*)buf; return (x->epilogue == 1 || x->epilogue == 4) ? XB_OK : xv_unsupported("cublasLtMatmulDescSetAttribute", "epilogue other than DEFAULT and BIAS");
    case 8: if (size != sizeof(void*)) return XB_INVALID_VALUE; x->bias = *(void* const*)buf; return XB_OK;
    default: { char w[64]; snprintf(w, sizeof w, "matmul descriptor attribute %d", attr); return xv_unsupported("cublasLtMatmulDescSetAttribute", w); }
  }
}
extern "C" XV_EXPORT int cublasLtMatmulDescGetAttribute(void* d, int attr, void* buf, size_t size, size_t* written) { XV_TRACE("cublasLtMatmulDescGetAttribute");
  LtDesc* x = (LtDesc*)d; if (!x) return XB_INVALID_VALUE;
  int v; size_t n = 4; void* p = nullptr; void* bp;
  switch (attr) { case 0: v = x->compute; break; case 1: v = x->scale; break; case 2: v = x->pm; break; case 3: v = x->ta; break; case 4: v = x->tb; break; case 5: v = x->tc; break;
    case 7: v = (int)x->epilogue; break; case 8: bp = x->bias; p = &bp; n = sizeof(void*); break;
    default: { char w[64]; snprintf(w, sizeof w, "matmul descriptor attribute %d", attr); return xv_unsupported("cublasLtMatmulDescGetAttribute", w); } }
  if (!p) p = &v;
  if (written) *written = n;
  if (!buf) return size == 0 ? XB_OK : XB_INVALID_VALUE;
  if (size < n) return XB_INVALID_VALUE;
  memcpy(buf, p, n); return XB_OK;
}

extern "C" XV_EXPORT int cublasLtMatrixLayoutCreate(void** l, int type, uint64_t rows, uint64_t cols, int64_t ld) { XV_TRACE("cublasLtMatrixLayoutCreate");
  if (!l) return XB_INVALID_VALUE; auto* x = new LtLayout; x->type = type; x->rows = rows; x->cols = cols; x->ld = ld; *l = x; return XB_OK; }
extern "C" XV_EXPORT int cublasLtMatrixLayoutDestroy(void* l) { XV_TRACE("cublasLtMatrixLayoutDestroy"); delete (LtLayout*)l; return XB_OK; }
extern "C" XV_EXPORT int cublasLtMatrixLayoutSetAttribute(void* l, int attr, const void* buf, size_t size) { XV_TRACE("cublasLtMatrixLayoutSetAttribute");
  LtLayout* x = (LtLayout*)l; if (!x || !buf) return XB_INVALID_VALUE;
  switch (attr) {   // CUBLASLT_MATRIX_LAYOUT_*: TYPE 0, ORDER 1, ROWS 2, COLS 3, LD 4, BATCH_COUNT 5, STRIDED_BATCH_OFFSET 6
    case 0: if (size != 4) return XB_INVALID_VALUE; x->type = *(const int*)buf; return XB_OK;
    case 1: if (size != 4) return XB_INVALID_VALUE; x->order = *(const int*)buf; return (x->order == 0 || x->order == 1) ? XB_OK : xv_unsupported("cublasLtMatrixLayoutSetAttribute", "layout order other than COL and ROW");
    case 2: if (size != 8) return XB_INVALID_VALUE; x->rows = *(const uint64_t*)buf; return XB_OK;
    case 3: if (size != 8) return XB_INVALID_VALUE; x->cols = *(const uint64_t*)buf; return XB_OK;
    case 4: if (size != 8) return XB_INVALID_VALUE; x->ld = *(const int64_t*)buf; return XB_OK;
    case 5: if (size != 4) return XB_INVALID_VALUE; x->batch = *(const int*)buf; return x->batch == 1 ? XB_OK : xv_unsupported("cublasLtMatrixLayoutSetAttribute", "batch count other than 1");
    case 6: if (size != 8) return XB_INVALID_VALUE; x->stride = *(const int64_t*)buf; return XB_OK;
    default: { char w[64]; snprintf(w, sizeof w, "layout attribute %d", attr); return xv_unsupported("cublasLtMatrixLayoutSetAttribute", w); }
  }
}
extern "C" XV_EXPORT int cublasLtMatrixLayoutGetAttribute(void* l, int attr, void* buf, size_t size, size_t* written) { XV_TRACE("cublasLtMatrixLayoutGetAttribute");
  LtLayout* x = (LtLayout*)l; if (!x) return XB_INVALID_VALUE;
  long long v = 0; size_t n = 4;
  switch (attr) { case 0: v = x->type; break; case 1: v = x->order; break; case 2: v = (long long)x->rows; n = 8; break; case 3: v = (long long)x->cols; n = 8; break; case 4: v = x->ld; n = 8; break;
    case 5: v = x->batch; break; case 6: v = x->stride; n = 8; break;
    default: { char w[64]; snprintf(w, sizeof w, "layout attribute %d", attr); return xv_unsupported("cublasLtMatrixLayoutGetAttribute", w); } }
  if (written) *written = n;
  if (!buf) return size == 0 ? XB_OK : XB_INVALID_VALUE;
  if (size < n) return XB_INVALID_VALUE;
  if (n == 4) { int t = (int)v; memcpy(buf, &t, 4); } else memcpy(buf, &v, 8);
  return XB_OK;
}

extern "C" XV_EXPORT int cublasLtMatmulPreferenceCreate(void** p) { XV_TRACE("cublasLtMatmulPreferenceCreate"); if (!p) return XB_INVALID_VALUE; *p = new LtPref; return XB_OK; }
extern "C" XV_EXPORT int cublasLtMatmulPreferenceDestroy(void* p) { XV_TRACE("cublasLtMatmulPreferenceDestroy"); delete (LtPref*)p; return XB_OK; }
extern "C" XV_EXPORT int cublasLtMatmulPreferenceSetAttribute(void* p, int attr, const void* buf, size_t size) { XV_TRACE("cublasLtMatmulPreferenceSetAttribute");
  (void)attr; (void)buf; (void)size; return p ? XB_OK : XB_INVALID_VALUE; }   // search mode, workspace limit, alignments: hints, there is one algorithm and no workspace
extern "C" XV_EXPORT int cublasLtMatmulPreferenceGetAttribute(void* p, int attr, void* buf, size_t size, size_t* written) { (void)p; (void)attr; (void)buf; (void)size; (void)written; return xv_unsupported("cublasLtMatmulPreferenceGetAttribute"); }

// cublasLtMatmulHeuristicResult_t: algo (64 bytes), workspaceSize (size_t) at 64, state (int) at 72, wavesCount (float) at 76, reserved[4] to 96 (checked against the real header by blas_lt_gemm.cu)
extern "C" XV_EXPORT int cublasLtMatmulAlgoGetHeuristic(void* lt, void* op, void* a, void* b, void* c, void* d, void* pref, int requested, void* results, int* returned) { XV_TRACE("cublasLtMatmulAlgoGetHeuristic");
  (void)b; (void)c; (void)d; (void)pref;
  if (!lt || !op || !results || !returned || requested <= 0) return XB_INVALID_VALUE;
  if (((LtDesc*)op)->epilogue == 4 && a && ((LtLayout*)a)->order == 1) { *returned = 0; return xv_unsupported("cublasLtMatmulAlgoGetHeuristic", "BIAS epilogue on row-major layouts (cuBLAS 13.3 refuses it too: measured)"); }
  char* r = (char*)results; memset(r, 0, 96);
  *(size_t*)(r + 64) = 0; *(int*)(r + 72) = XB_OK; *(float*)(r + 76) = 1.0f;
  *returned = 1; return XB_OK;
}

static size_t xv_esz(int t) { switch (t) { case 0: return 4; case 1: return 8; case 2: return 2; case 14: return 2; case 3: return 1; case 4: return 8; case 5: return 16; case 10: return 4; default: return 0; } }
extern "C" XV_EXPORT int cublasLtMatmul(void* lt, void* op, const void* alpha, const void* A, void* Ad, const void* B, void* Bd, const void* beta, const void* C, void* Cd,
                                        void* D, void* Dd, const void* algo, void* ws, size_t wsSize, void* stream) { XV_TRACE("cublasLtMatmul");
  (void)algo; (void)ws; (void)wsSize;
  LtHandle* L = (LtHandle*)lt; LtDesc* o = (LtDesc*)op; LtLayout *la = (LtLayout*)Ad, *lb = (LtLayout*)Bd, *lc = (LtLayout*)Cd, *ld = (LtLayout*)Dd;
  if (!L || !o || !la || !lb || !lc || !ld || !alpha || !A || !B || !D) return XB_INVALID_VALUE;
  if (la->batch != 1 || lb->batch != 1 || lc->batch != 1 || ld->batch != 1) return xv_unsupported("cublasLtMatmul", "batched layouts");
  if (o->tc != 0) return xv_unsupported("cublasLtMatmul", "TRANSC");
  if (la->order != lb->order || la->order != ld->order || lc->order != ld->order) return xv_unsupported("cublasLtMatmul", "mixed layout orders");
  if (lc->type != ld->type || la->type != lb->type) return xv_unsupported("cublasLtMatmul", "A/B or C/D types differ");
  bool row = ld->order == 1;
  if (row && o->epilogue == 4) return xv_unsupported("cublasLtMatmul", "BIAS epilogue on row-major layouts (cuBLAS 13.3 refuses it too: measured)");
  // D is m x n; op(A) is m x k, op(B) is k x n (logical sizes, whatever the storage order)
  long long m = (long long)ld->rows, n = (long long)ld->cols, k = o->ta == 0 ? (long long)la->cols : (long long)la->rows;
  long long arows = o->ta == 0 ? m : k, acols = o->ta == 0 ? k : m, brows = o->tb == 0 ? k : n, bcols = o->tb == 0 ? n : k;
  if ((long long)la->rows != arows || (long long)la->cols != acols || (long long)lb->rows != brows || (long long)lb->cols != bcols) return XB_INVALID_VALUE;
  hipblasHandle_t hh = L->h; hipStream_t s = xv_stream(stream); hipblasSetStream(hh, s);
  hipblasSetPointerMode(hh, o->pm ? HIPBLAS_POINTER_MODE_DEVICE : HIPBLAS_POINTER_MODE_HOST);
  size_t es = xv_esz(ld->type); if (!es) return xv_unsupported("cublasLtMatmul", "data type size unknown");
  // C -> D copy when they differ and beta may be nonzero (D = alpha A B + beta C is computed in place on D)
  bool copyc = C && C != D;
  if (copyc && !o->pm && beta) { double bv = 0; if (ld->type == 0) bv = *(const float*)beta; else if (ld->type == 1) bv = *(const double*)beta; else bv = 1; if (bv == 0) copyc = false; }
  if (copyc) {
    size_t w = (row ? ld->cols : ld->rows) * es, hgt = row ? ld->rows : ld->cols;
    if (hipMemcpy2DAsync(D, ld->ld * es, C, lc->ld * es, w, hgt, hipMemcpyDeviceToDevice, s) != hipSuccess) return XB_EXECUTION_FAILED;
  }
  const void* beta2 = beta; double zero = 0; if (!beta2) beta2 = &zero;
  hipblasComputeType_t ct = xv_compute(o->compute); if ((int)ct < 0) return xv_unsupported("cublasLtMatmul", "compute type");
  int st;
  if (!row) st = xv_status(hipblasGemmEx_64(hh, xv_op(o->ta), xv_op(o->tb), m, n, k, alpha, A, (hipDataType)la->type, la->ld, B, (hipDataType)lb->type, lb->ld, beta2, D, (hipDataType)ld->type, ld->ld, ct, HIPBLAS_GEMM_DEFAULT));
  else st = xv_status(hipblasGemmEx_64(hh, xv_op(o->tb), xv_op(o->ta), n, m, k, alpha, B, (hipDataType)lb->type, lb->ld, A, (hipDataType)la->type, la->ld, beta2, D, (hipDataType)ld->type, ld->ld, ct, HIPBLAS_GEMM_DEFAULT));
  if (st != XB_OK) return st;
  if (o->epilogue == 4) {   // BIAS: D += bias (length m) broadcast along the columns of D; rank-1 update with a vector of ones
    if (!o->bias) return XB_INVALID_VALUE;
    if (ld->type != 0 && ld->type != 1) return xv_unsupported("cublasLtMatmul", "BIAS epilogue on a type other than fp32/fp64");
    long long rows_cm = row ? n : m, cols_cm = row ? m : n;       // D as stored, column-major view
    std::vector<char> ones(es * (size_t)(row ? n : n)); long long nones = n;
    ones.assign(es * (size_t)nones, 0); for (long long i = 0; i < nones; i++) { if (ld->type == 0) ((float*)ones.data())[i] = 1.f; else ((double*)ones.data())[i] = 1.0; }
    void* dones = nullptr; if (hipMalloc(&dones, es * (size_t)nones) != hipSuccess) return XB_ALLOC_FAILED;
    if (hipMemcpyAsync(dones, ones.data(), es * (size_t)nones, hipMemcpyHostToDevice, s) != hipSuccess) { (void)hipFree(dones); return XB_MAPPING_ERROR; }
    (void)hipStreamSynchronize(s);
    hipblasSetPointerMode(hh, HIPBLAS_POINTER_MODE_HOST);
    float f1 = 1; double d1 = 1; const void* one = ld->type == 0 ? (const void*)&f1 : (const void*)&d1;
    const void* x = row ? dones : o->bias; const void* y = row ? o->bias : dones;   // col-major view: D(i,j) += x(i) y(j)
    if (ld->type == 0) st = xv_status(hipblasSger(hh, (int)rows_cm, (int)cols_cm, (const float*)one, (const float*)x, 1, (const float*)y, 1, (float*)D, (int)ld->ld));
    else st = xv_status(hipblasDger(hh, (int)rows_cm, (int)cols_cm, (const double*)one, (const double*)x, 1, (const double*)y, 1, (double*)D, (int)ld->ld));
    (void)hipStreamSynchronize(s); (void)hipFree(dones);
  }
  hipblasSetPointerMode(hh, HIPBLAS_POINTER_MODE_HOST);
  return st;
}
#include "xv_gen_blaslt.inc"
