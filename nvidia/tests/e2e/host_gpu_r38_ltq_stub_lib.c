/* Round 38 part Z (patch 0235), for run_host_gpu_r38_ltq_stub.sh: host_gpu_r28_libs2_stub_lib.c with a cublasLtMatmul that computes, for single precision, no transpose and host scalars, as its
 * cublasGemmEx does with STUB_BLAS_GEMM=1 (in the stand-in driver's card memory, noted in STUB_LOG as "blas gemm"; STUB_BLAS_GEMM_FAIL=1: it writes its result and then fails). */
#define cublasLtMatrixLayoutCreate r38_unused_layout_create
#define cublasLtMatrixLayoutDestroy r38_unused_layout_destroy
#define cublasLtMatmulDescCreate r38_unused_desc_create
#define cublasLtMatmulPreferenceCreate r38_unused_pref_create
#define cublasLtMatmulAlgoGetHeuristic r38_unused_heuristic
#define cublasLtMatmul r38_unused_matmul
#include "host_gpu_r28_libs2_stub_lib.c"
#undef cublasLtMatrixLayoutCreate
#undef cublasLtMatrixLayoutDestroy
#undef cublasLtMatmulDescCreate
#undef cublasLtMatmulPreferenceCreate
#undef cublasLtMatmulAlgoGetHeuristic
#undef cublasLtMatmul
struct layout { int type; long long rows, cols, ld; };
int cublasLtMatrixLayoutCreate(void** l, int type, unsigned long long rows, unsigned long long cols, long long ld) {
  struct layout* x = (struct layout*)malloc(sizeof *x);
  x->type = type, x->rows = (long long)rows, x->cols = (long long)cols, x->ld = ld;
  *l = x;
  return 0;
}
int cublasLtMatrixLayoutDestroy(void* l) { free(l); return 0; }
int cublasLtMatmulDescCreate(void** d, int compute, int scale) { (void)compute; (void)scale; *d = g_handle; return 0; }
int cublasLtMatmulPreferenceCreate(void** p) { *p = g_handle; return 0; }
int cublasLtMatmulAlgoGetHeuristic(void* h, void* d, void* a, void* b, void* c, void* dd, void* pref, int want, void* results, int* got) {
  (void)h; (void)d; (void)a; (void)b; (void)c; (void)dd; (void)pref; (void)want;
  memset(results, 0, 64);
  *got = 1;
  return 0;
}
int cublasLtMatmul(void* h, void* desc, const void* alpha, const void* A, void* la, const void* B, void* lb, const void* beta, const void* C, void* lc, void* D, void* ld, const void* algo,
                   void* ws, size_t ws_bytes, void* stream) {
  const struct layout *a = (const struct layout*)la, *b = (const struct layout*)lb, *d = (const struct layout*)ld;
  (void)h; (void)desc; (void)C; (void)lc; (void)algo; (void)ws; (void)ws_bytes; (void)stream;
  return gemm_blas(0, 0, (int)d->rows, (int)d->cols, (int)a->cols, alpha, A, a->type, (int)a->ld, B, b->type, (int)b->ld, beta, D, d->type, (int)d->ld);
}
