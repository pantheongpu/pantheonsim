// cublasXt on ONE device: handle, device select (one device), block dimension (stored), Sgemm and Dgemm on host matrices (copy to the device, hipBLAS gemm, copy back,
// whole matrices at once: no tiling, so a problem has to fit in device memory; no multi-GPU). The rest of cublasXt stays loud stubs.
struct XtH { void* h; int block = 1024; };
static std::mutex g_xmu; static std::set<void*>& xt_live() { static std::set<void*> s; return s; }
extern "C" XV_EXPORT int cublasXtCreate(void** x) { XV_TRACE("cublasXtCreate"); if (!x) return XB_INVALID_VALUE; void* h = nullptr; int st = cublasCreate_v2(&h); if (st) return st; auto* p = new XtH{h}; { std::lock_guard<std::mutex> g(g_xmu); xt_live().insert(p); } *x = p; return XB_OK; }
extern "C" XV_EXPORT int cublasXtDestroy(void* x) { XV_TRACE("cublasXtDestroy"); { std::lock_guard<std::mutex> g(g_xmu); if (!xt_live().erase(x)) return XB_NOT_INITIALIZED; } XtH* p = (XtH*)x; int st = cublasDestroy_v2(p->h); delete p; return st; }
extern "C" XV_EXPORT int cublasXtDeviceSelect(void* x, int n, int* ids) { XV_TRACE("cublasXtDeviceSelect"); if (!x || !ids || n < 1) return XB_INVALID_VALUE; int cnt = 0; (void)hipGetDeviceCount(&cnt); for (int i = 0; i < n; i++) if (ids[i] < 0 || ids[i] >= cnt) return XB_INVALID_VALUE;   // as cuBLAS: a device that does not exist
  if (n != 1) return xv_unsupported("cublasXtDeviceSelect", "more than one device"); int cur = 0; (void)hipGetDevice(&cur); if (ids[0] != cur && ids[0] != 0) return xv_unsupported("cublasXtDeviceSelect", "device other than the current one"); return XB_OK; }
extern "C" XV_EXPORT int cublasXtSetBlockDim(void* x, int b) { XV_TRACE("cublasXtSetBlockDim"); if (!x || b <= 0) return XB_INVALID_VALUE; ((XtH*)x)->block = b; return XB_OK; }
extern "C" XV_EXPORT int cublasXtGetBlockDim(void* x, int* b) { XV_TRACE("cublasXtGetBlockDim"); if (!x || !b) return XB_INVALID_VALUE; *b = ((XtH*)x)->block; return XB_OK; }
template <class T, class F>
static int xv_xt_gemm(void* x, int ta, int tb, size_t m, size_t n, size_t k, const T* al, const T* A, size_t lda, const T* B, size_t ldb, const T* be, T* C, size_t ldc, F gemm) {
  { std::lock_guard<std::mutex> g(g_xmu); if (!x || !xt_live().count(x)) return XB_NOT_INITIALIZED; }
  if (m > 0x7fffffff || n > 0x7fffffff || k > 0x7fffffff) return xv_unsupported("cublasXtGemm", "dimension above INT_MAX");
  size_t ar = ta == 0 ? m : k, ac = ta == 0 ? k : m, br = tb == 0 ? k : n, bc = tb == 0 ? n : k;
  if (lda < (ar ? ar : 1) || ldb < (br ? br : 1) || ldc < (m ? m : 1)) return XB_INVALID_VALUE;
  void *dA = nullptr, *dB = nullptr, *dC = nullptr; int st = XB_OK;
  size_t sa = lda * ac * sizeof(T), sb = ldb * bc * sizeof(T), sc = ldc * n * sizeof(T);
  if (hipMalloc(&dA, sa + 16) || hipMalloc(&dB, sb + 16) || hipMalloc(&dC, sc + 16)) st = XB_ALLOC_FAILED;
  if (st == XB_OK && (hipMemcpy(dA, A, sa, hipMemcpyHostToDevice) || hipMemcpy(dB, B, sb, hipMemcpyHostToDevice) || hipMemcpy(dC, C, sc, hipMemcpyHostToDevice))) st = XB_MAPPING_ERROR;
  if (st == XB_OK) st = gemm(((XtH*)x)->h, ta, tb, (int)m, (int)n, (int)k, al, dA, (int)lda, dB, (int)ldb, be, dC, (int)ldc);
  if (st == XB_OK && hipMemcpy(C, dC, sc, hipMemcpyDeviceToHost)) st = XB_MAPPING_ERROR;
  if (dA) (void)hipFree(dA); if (dB) (void)hipFree(dB); if (dC) (void)hipFree(dC);
  return st;
}
extern "C" XV_EXPORT int cublasXtSgemm(void* x, int ta, int tb, size_t m, size_t n, size_t k, const float* al, const float* A, size_t lda, const float* B, size_t ldb, const float* be, float* C, size_t ldc) { XV_TRACE("cublasXtSgemm");
  return xv_xt_gemm<float>(x, ta, tb, m, n, k, al, A, lda, B, ldb, be, C, ldc, [](void* h, int a, int b, int m_, int n_, int k_, const float* a_, const void* A_, int la, const void* B_, int lb, const float* b_, void* C_, int lc) { return cublasSgemm_v2(h, a, b, m_, n_, k_, (void*)a_, (void*)A_, la, (void*)B_, lb, (void*)b_, C_, lc); }); }
extern "C" XV_EXPORT int cublasXtDgemm(void* x, int ta, int tb, size_t m, size_t n, size_t k, const double* al, const double* A, size_t lda, const double* B, size_t ldb, const double* be, double* C, size_t ldc) { XV_TRACE("cublasXtDgemm");
  return xv_xt_gemm<double>(x, ta, tb, m, n, k, al, A, lda, B, ldb, be, C, ldc, [](void* h, int a, int b, int m_, int n_, int k_, const double* a_, const void* A_, int la, const void* B_, int lb, const double* b_, void* C_, int lc) { return cublasDgemm_v2(h, a, b, m_, n_, k_, (void*)a_, (void*)A_, la, (void*)B_, lb, (void*)b_, C_, lc); }); }
