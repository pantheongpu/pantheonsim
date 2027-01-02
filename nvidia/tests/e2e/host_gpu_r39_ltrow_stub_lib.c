/* Round 39 part f (patch 0246), for run_host_gpu_r39_ltrow_stub.sh: host_gpu_r28_libs2_stub_lib.c with a cublasLtMatmul that computes in the stand-in driver's card memory for single precision,
 * each operand in the order and with the transpose the caller set (noted in STUB_LOG as "lt matmul orders <A> <B>"). */
#define cublasLtMatrixLayoutCreate r39_unused_layout_create
#define cublasLtMatrixLayoutSetAttribute r39_unused_layout_set
#define cublasLtMatrixLayoutDestroy r39_unused_layout_destroy
#define cublasLtMatmulDescCreate r39_unused_desc_create
#define cublasLtMatmulDescSetAttribute r39_unused_desc_set
#define cublasLtMatmulDescDestroy r39_unused_desc_destroy
#define cublasLtMatmulPreferenceCreate r39_unused_pref_create
#define cublasLtMatmulAlgoGetHeuristic r39_unused_heuristic
#define cublasLtMatmul r39_unused_matmul
#include "host_gpu_r28_libs2_stub_lib.c"
#undef cublasLtMatrixLayoutCreate
#undef cublasLtMatrixLayoutSetAttribute
#undef cublasLtMatrixLayoutDestroy
#undef cublasLtMatmulDescCreate
#undef cublasLtMatmulDescSetAttribute
#undef cublasLtMatmulDescDestroy
#undef cublasLtMatmulPreferenceCreate
#undef cublasLtMatmulAlgoGetHeuristic
#undef cublasLtMatmul
struct layout { int type, order; long long rows, cols, ld; };
struct desc { int trans[2]; };
int cublasLtMatrixLayoutCreate(void** l, int type, unsigned long long rows, unsigned long long cols, long long ld) {
  struct layout* x = (struct layout*)calloc(1, sizeof *x);
  x->type = type, x->rows = (long long)rows, x->cols = (long long)cols, x->ld = ld;
  *l = x;
  return 0;
}
int cublasLtMatrixLayoutSetAttribute(void* l, int attr, const void* v, size_t n) {
  if (attr == 1 && n == 4) memcpy(&((struct layout*)l)->order, v, 4);   /* (CUBLASLT_MATRIX_LAYOUT_ORDER) */
  return 0;
}
int cublasLtMatrixLayoutDestroy(void* l) { free(l); return 0; }
int cublasLtMatmulDescCreate(void** d, int compute, int scale) { (void)compute; (void)scale; *d = calloc(1, sizeof(struct desc)); return 0; }
int cublasLtMatmulDescSetAttribute(void* d, int attr, const void* v, size_t n) {
  if ((attr == 3 || attr == 4) && n == 4) memcpy(&((struct desc*)d)->trans[attr - 3], v, 4);   /* (CUBLASLT_MATMUL_DESC_TRANSA, _TRANSB) */
  return 0;
}
int cublasLtMatmulDescDestroy(void* d) { free(d); return 0; }
int cublasLtMatmulPreferenceCreate(void** p) { *p = g_handle; return 0; }
int cublasLtMatmulAlgoGetHeuristic(void* h, void* d, void* a, void* b, void* c, void* dd, void* pref, int want, void* results, int* got) {
  (void)h; (void)d; (void)a; (void)b; (void)c; (void)dd; (void)pref; (void)want;
  memset(results, 0, 64);
  *got = 1;
  return 0;
}
static float* bring(const void* p, const struct layout* l, int* bad) {
  const size_t n = (size_t)l->ld * (size_t)(l->order ? l->rows : l->cols) * 4 - (size_t)(l->ld - (l->order ? l->cols : l->rows)) * 4;
  float* x = (float*)malloc(n);
  if (!x || g_dtoh(x, (uint64_t)(uintptr_t)p, n)) *bad = 1;
  return x;
}
static float at(const float* x, const struct layout* l, int trans, long long r, long long c) {
  if (trans) { const long long t = r; r = c; c = t; }
  return l->order ? x[r * l->ld + c] : x[c * l->ld + r];
}
int cublasLtMatmul(void* h, void* desc, const void* alpha, const void* A, void* la, const void* B, void* lb, const void* beta, const void* C, void* lc, void* D, void* ld, const void* algo,
                   void* ws, size_t ws_bytes, void* stream) {
  const struct layout *a = (const struct layout*)la, *b = (const struct layout*)lb, *d = (const struct layout*)ld;
  const struct desc* t = (const struct desc*)desc;
  char line[64];
  int bad = 0;
  (void)h; (void)C; (void)lc; (void)algo; (void)ws; (void)ws_bytes; (void)stream; (void)beta;
  if (a->type || b->type || d->type || d->order || driver()) return 15;
  float *x = bring(A, a, &bad), *y = bring(B, b, &bad), *z = bring(D, d, &bad);
  const long long k = t->trans[0] ? a->rows : a->cols;
  if (!bad)
    for (long long j = 0; j < d->cols; ++j)
      for (long long i = 0; i < d->rows; ++i) {
        float s = 0.0f;
        for (long long p = 0; p < k; ++p) s += at(x, a, t->trans[0], i, p) * at(y, b, t->trans[1], p, j);
        z[j * d->ld + i] = *(const float*)alpha * s;
      }
  if (!bad) bad = g_htod((uint64_t)(uintptr_t)D, z, ((size_t)d->ld * (size_t)(d->cols - 1) + (size_t)d->rows) * 4);
  free(x); free(y); free(z);
  snprintf(line, sizeof line, "lt matmul orders %d %d", a->order, b->order);
  blas_note(line);
  return bad ? 13 : 0;
}
