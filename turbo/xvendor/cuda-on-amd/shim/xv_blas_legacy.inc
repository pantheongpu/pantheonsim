// The legacy cublas.h API (non-_v2 names): a thin layer over the v2 forwarders. One global handle made by cublasInit, one global error state read and cleared by
// cublasGetError, scalars by value, results returned by value, transposes as chars. Covered: Init, Shutdown, GetError, Alloc, Free and the S/D gemm, gemv, axpy, dot,
// scal, nrm2, asum, iamax. The other 140 legacy names stay loud stubs. (SetVector/GetVector/SetMatrix/GetMatrix share their names with the v2-era helpers and are forwarded.)
static void* g_lh = nullptr; static int g_lerr = 0; static std::mutex g_lmu;
static void* xv_lh() { std::lock_guard<std::mutex> g(g_lmu); if (!g_lh) { int st = cublasCreate_v2(&g_lh); if (st) { g_lh = nullptr; g_lerr = st; } } return g_lh; }   // cuBLAS 13.3 initialises implicitly (measured: a legacy call before cublasInit works)
static void xv_lset(int st) { if (st) { std::lock_guard<std::mutex> g(g_lmu); g_lerr = st; } }
static int xv_lop(char c) { switch (c | 0x20) { case 'n': return 0; case 't': return 1; case 'c': return 2; default: return 99; } }
extern "C" XV_EXPORT int cublasInit(void) { XV_TRACE("cublasInit"); std::lock_guard<std::mutex> g(g_lmu); if (g_lh) return XB_OK; int st = cublasCreate_v2(&g_lh); if (st) g_lh = nullptr; return st; }
extern "C" XV_EXPORT int cublasShutdown(void) { XV_TRACE("cublasShutdown"); std::lock_guard<std::mutex> g(g_lmu); if (!g_lh) return XB_NOT_INITIALIZED; int st = cublasDestroy_v2(g_lh); g_lh = nullptr; return st; }
extern "C" XV_EXPORT int cublasGetError(void) { XV_TRACE("cublasGetError"); std::lock_guard<std::mutex> g(g_lmu); int e = g_lerr; g_lerr = 0; return e; }
extern "C" XV_EXPORT int cublasAlloc(int n, int es, void** p) { XV_TRACE("cublasAlloc"); if (n < 0 || es <= 0 || !p) return XB_INVALID_VALUE; return hipMalloc(p, (size_t)n * es) == hipSuccess ? XB_OK : XB_ALLOC_FAILED; }
extern "C" XV_EXPORT int cublasFree(void* p) { XV_TRACE("cublasFree"); return hipFree(p) == hipSuccess ? XB_OK : XB_INTERNAL_ERROR; }
#define XV_LEG(P, T, LP) \
extern "C" XV_EXPORT void cublas##P##gemm(char ta, char tb, int m, int n, int k, T al, const T* A, int lda, const T* B, int ldb, T be, T* C, int ldc) { XV_TRACE("cublas" #P "gemm (legacy)"); void* h = xv_lh(); if (!h) return; xv_lset(cublas##P##gemm_v2(h, xv_lop(ta), xv_lop(tb), m, n, k, &al, (void*)A, lda, (void*)B, ldb, &be, C, ldc)); } \
extern "C" XV_EXPORT void cublas##P##gemv(char t, int m, int n, T al, const T* A, int lda, const T* x, int ix, T be, T* y, int iy) { XV_TRACE("cublas" #P "gemv (legacy)"); void* h = xv_lh(); if (!h) return; xv_lset(cublas##P##gemv_v2(h, xv_lop(t), m, n, &al, (void*)A, lda, (void*)x, ix, &be, y, iy)); } \
extern "C" XV_EXPORT void cublas##P##axpy(int n, T al, const T* x, int ix, T* y, int iy) { XV_TRACE("cublas" #P "axpy (legacy)"); void* h = xv_lh(); if (!h) return; xv_lset(cublas##P##axpy_v2(h, n, &al, (void*)x, ix, y, iy)); } \
extern "C" XV_EXPORT T cublas##P##dot(int n, const T* x, int ix, const T* y, int iy) { XV_TRACE("cublas" #P "dot (legacy)"); void* h = xv_lh(); T r = 0; if (!h) return r; xv_lset(cublas##P##dot_v2(h, n, (void*)x, ix, (void*)y, iy, &r)); return r; } \
extern "C" XV_EXPORT void cublas##P##scal(int n, T al, T* x, int ix) { XV_TRACE("cublas" #P "scal (legacy)"); void* h = xv_lh(); if (!h) return; xv_lset(cublas##P##scal_v2(h, n, &al, x, ix)); } \
extern "C" XV_EXPORT T cublas##P##nrm2(int n, const T* x, int ix) { XV_TRACE("cublas" #P "nrm2 (legacy)"); void* h = xv_lh(); T r = 0; if (!h) return r; xv_lset(cublas##P##nrm2_v2(h, n, x, ix, &r)); return r; } \
extern "C" XV_EXPORT T cublas##P##asum(int n, const T* x, int ix) { XV_TRACE("cublas" #P "asum (legacy)"); void* h = xv_lh(); T r = 0; if (!h) return r; xv_lset(cublas##P##asum_v2(h, n, (void*)x, ix, &r)); return r; } \
extern "C" XV_EXPORT int cublasI##LP##amax(int n, const T* x, int ix) { XV_TRACE("cublasI" #LP "amax (legacy)"); void* h = xv_lh(); int r = 0; if (!h) return r; xv_lset(cublasI##LP##amax_v2(h, n, x, ix, &r)); return r; }
XV_LEG(S, float, s)
XV_LEG(D, double, d)
