/* A stand-in for the card's cuBLAS and cuBLASLt (libcublas.so.13, libcublasLt.so.13) for run_host_gpu_warm_exit_stub.sh: patch 0061 loads them from
 * VGPU_HOST_GPU_LIBS_DIR next to the stand-in driver (host_gpu_stub_driver.c) and warms a new shape on a thread of its own. Built once and copied under
 * both names. Each product takes STUB_BLAS_MS milliseconds, as the real library's first call of a shape does while it loads its kernel. At exit, when the
 * C library runs this copy's finalizer (as it ran libcublasLt's static destructors), a product still running or started after it ends the process
 * (abort, status 134): what the real library did, "free(): invalid pointer" inside a warm, round 28 part M (docs/bigcard-r28.md). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static volatile int g_finalized;
static void ms_sleep(int ms) {
  struct timespec t = {ms / 1000, (long)(ms % 1000) * 1000000L};
  while (nanosleep(&t, &t)) {}
}
static int env_int(const char* n, int d) { const char* v = getenv(n); return v && *v ? atoi(v) : d; }
static void note(const char* what) {
  const char* f = getenv("STUB_BLAS_LOG");
  if (!f) return;
  FILE* o = fopen(f, "a");
  if (!o) return;
  fprintf(o, "%s\n", what);
  fclose(o);
}
__attribute__((destructor)) static void finalize(void) {
  g_finalized = 1;
  note("finalized");
  ms_sleep(2 * env_int("STUB_BLAS_MS", 0));   /* (a finalizer that takes a while, so that a product still running sees it) */
}
static int product(void) {
  if (g_finalized) { fprintf(stderr, "stub cuBLAS: a product after the library's finalizer\n"); abort(); }
  note("product");
  ms_sleep(env_int("STUB_BLAS_MS", 0));
  if (g_finalized) { fprintf(stderr, "stub cuBLAS: the library's finalizer ran during a product\n"); abort(); }
  return 0;
}
static int g_handle;
int cublasCreate_v2(void** h) { *h = &g_handle; return 0; }
int cublasSetMathMode(void* h, int m) { (void)h; (void)m; return 0; }
int cublasSetPointerMode_v2(void* h, int m) { (void)h; (void)m; return 0; }
int cublasSetWorkspace_v2(void* h, void* w, size_t n) { (void)h; (void)w; (void)n; return 0; }
int cublasGemmEx(void) { return product(); }
int cublasGemmStridedBatchedEx(void) { return product(); }
int cublasGemmBatchedEx(void) { return product(); }
int cublasLtCreate(void** h) { *h = &g_handle; return 0; }
int cublasLtMatmulDescCreate(void** d, int a, int b) { (void)a; (void)b; *d = &g_handle; return 0; }
int cublasLtMatmulDescSetAttribute(void) { return 0; }
int cublasLtMatmulDescDestroy(void* d) { (void)d; return 0; }
int cublasLtMatrixLayoutCreate(void** l, int t, unsigned long long r, unsigned long long c, long long ld) { (void)t; (void)r; (void)c; (void)ld; *l = &g_handle; return 0; }
int cublasLtMatrixLayoutSetAttribute(void) { return 0; }
int cublasLtMatrixLayoutDestroy(void* l) { (void)l; return 0; }
int cublasLtMatmulPreferenceCreate(void** p) { *p = &g_handle; return 0; }
int cublasLtMatmulPreferenceSetAttribute(void) { return 0; }
int cublasLtMatmulPreferenceDestroy(void* p) { (void)p; return 0; }
int cublasLtMatmulAlgoGetHeuristic(void) { return 15; }   /* (CUBLAS_STATUS_NOT_SUPPORTED: no Lt call in this test) */
int cublasLtMatmul(void) { return product(); }
