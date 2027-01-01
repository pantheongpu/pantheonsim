/* Round 28 part Q (patch 0073, docs/libs2-r28.md): stand-in card libraries for run_host_gpu_r28_libs2_stub.sh. One source, built three times: as
 * libcublasLt.so.13 and libcublas.so.13 (the entry points patch 0061's loader asks for, which do nothing) and as libcufft.so.12, whose "transform" is
 * out[i] = in[i] + 1 over the floats of the plan, computed in the stand-in driver's card memory (STUB_KEEP_MEMORY=1) through the driver's own copies. So a
 * program's output shows which side computed a transform, with no card. STUB_LIBS2_PLAN_FAIL=<status>: the plan is refused with that status.
 * STUB_LIBS2_EXEC_FAIL=<status> (round 28 part W, patch 0079): the transform writes its output and then fails with that status, as a library that
 * gives up part of the way through a call; STUB_LIBS2_EXEC_FAIL_FROM=<n>: only from the n-th transform of the process on (counted from 1). */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void* g_handle = (void*)0x1;
#define NOP(name) int name(void) { return 0; }
int cublasCreate_v2(void** h) { *h = g_handle; return 0; }
int cublasLtCreate(void** h) { *h = g_handle; return 0; }
NOP(cublasSetMathMode) NOP(cublasSetPointerMode_v2) NOP(cublasSetWorkspace_v2) NOP(cublasGemmStridedBatchedEx) NOP(cublasGemmBatchedEx)
NOP(cublasLtMatmulDescCreate) NOP(cublasLtMatmulDescSetAttribute) NOP(cublasLtMatmulDescDestroy) NOP(cublasLtMatrixLayoutCreate)
NOP(cublasLtMatrixLayoutSetAttribute) NOP(cublasLtMatrixLayoutDestroy) NOP(cublasLtMatmulPreferenceCreate) NOP(cublasLtMatmulPreferenceSetAttribute)
NOP(cublasLtMatmulPreferenceDestroy) NOP(cublasLtMatmulAlgoGetHeuristic) NOP(cublasLtMatmul)

/* The driver of this namespace: the stand-in driver, by the path the test gave the simulator (already loaded here, so this is the same object). */
static int (*g_dtoh)(void*, uint64_t, size_t);
static int (*g_htod)(uint64_t, const void*, size_t);
static int driver(void) {
  if (g_dtoh && g_htod) return 0;
  const char* path = getenv("VGPU_HOST_GPU_LIBCUDA");
  void* d = path ? dlopen(path, RTLD_NOW | RTLD_LOCAL) : 0;
  if (!d) return 1;
  g_dtoh = (int (*)(void*, uint64_t, size_t))dlsym(d, "cuMemcpyDtoH_v2");
  g_htod = (int (*)(uint64_t, const void*, size_t))dlsym(d, "cuMemcpyHtoD_v2");
  return g_dtoh && g_htod ? 0 : 1;
}
/* Round 30 part B (patch 0101, run_host_gpu_r28_libs2_stub.sh step 8): cublasGemmEx does nothing (as before) unless STUB_GEMM_F32=1; then a float
 * product with float scalars (host pointer mode) is computed in the stand-in driver's card memory, C = alpha op(A) op(B) + beta C, in double;
 * STUB_GEMM_MARK=1 adds 1000000 to every element of C. Other types: CUBLAS_STATUS_NOT_SUPPORTED. */
static int driver(void);
static int gemm_f32(int ta, int tb, int m, int n, int k, const void* alpha, const void* a, int at, int lda, const void* b, int bt, int ldb, const void* beta,
                    void* c, int ct, int ldc) {
  if (at != 0 || bt != 0 || ct != 0 || m <= 0 || n <= 0 || k <= 0) return 15;
  if (driver()) return 14;
  const size_t an = (size_t)lda * (ta ? m : k), bn = (size_t)ldb * (tb ? k : n), cn = (size_t)ldc * n;
  float* A = (float*)malloc(an * 4);
  float* B = (float*)malloc(bn * 4);
  float* C = (float*)malloc(cn * 4);
  int r = !A || !B || !C;
  if (!r) r = g_dtoh(A, (uint64_t)(uintptr_t)a, an * 4) || g_dtoh(B, (uint64_t)(uintptr_t)b, bn * 4) || g_dtoh(C, (uint64_t)(uintptr_t)c, cn * 4);
  const float al = *(const float*)alpha, be = *(const float*)beta;
  const int mark = getenv("STUB_GEMM_MARK") && !strcmp(getenv("STUB_GEMM_MARK"), "1");
  for (int j = 0; !r && j < n; ++j)
    for (int i = 0; i < m; ++i) {
      double s = 0;
      for (int p = 0; p < k; ++p) s += (double)(ta ? A[(size_t)i * lda + p] : A[(size_t)p * lda + i]) * (double)(tb ? B[(size_t)p * ldb + j] : B[(size_t)j * ldb + p]);
      float* o = &C[(size_t)j * ldc + i];
      *o = (float)(al * s + (be != 0.0f ? be * *o : 0.0)) + (mark ? 1000000.0f : 0.0f);
    }
  if (!r) r = g_htod((uint64_t)(uintptr_t)c, C, cn * 4);
  free(A);
  free(B);
  free(C);
  return r ? 14 : 0;
}

/* Round 30 part F (patch 0105, run_host_gpu_r30_libq_stub.sh): with STUB_BLAS_GEMM=1 the product computes, for single precision (CUDA_R_32F operands
 * and result, host scalars, no transpose), in the stand-in driver's card memory through its copies; otherwise (and for any other type) it does nothing,
 * as before. Each product is noted in STUB_LOG ("blas gemm"), so a test sees where it ran among the driver's calls. STUB_BLAS_GEMM_FAIL=1: the product
 * writes its result and then fails (CUBLAS_STATUS_EXECUTION_FAILED), as a library that gives up part of the way through a call.
 * (Round 30 fold: one cublasGemmEx for both parts. STUB_BLAS_GEMM=1 takes part F's product, else STUB_GEMM_F32=1 part B's, else nothing.) */
static void blas_note(const char* what) {
  const char* f = getenv("STUB_LOG");
  FILE* o = f ? fopen(f, "a") : 0;
  if (!o) return;
  fprintf(o, "%s\n", what);
  fclose(o);
}
static int gemm_blas(int ta, int tb, int m, int n, int k, const void* alpha, const void* a, int at, int lda, const void* b, int bt, int ldb, const void* beta,
                     void* c, int ct, int ldc) {
  if (at != 0 || bt != 0 || ct != 0 || ta != 0 || tb != 0 || m <= 0 || n <= 0 || k <= 0 || driver()) return 15;   /* (CUBLAS_STATUS_NOT_SUPPORTED) */
  float* A = (float*)malloc((size_t)lda * k * sizeof(float));
  float* B = (float*)malloc((size_t)ldb * n * sizeof(float));
  float* C = (float*)malloc((size_t)ldc * n * sizeof(float));
  int r = !A || !B || !C || g_dtoh(A, (uint64_t)(uintptr_t)a, (size_t)lda * k * sizeof(float)) || g_dtoh(B, (uint64_t)(uintptr_t)b, (size_t)ldb * n * sizeof(float)) ||
          g_dtoh(C, (uint64_t)(uintptr_t)c, (size_t)ldc * n * sizeof(float));
  if (!r) {
    const float al = *(const float*)alpha, be = *(const float*)beta;
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < m; ++i) {
        float s = 0.0f;
        for (int p = 0; p < k; ++p) s += A[i + (size_t)p * lda] * B[p + (size_t)j * ldb];
        C[i + (size_t)j * ldc] = al * s + (be != 0.0f ? be * C[i + (size_t)j * ldc] : 0.0f);
      }
    r = g_htod((uint64_t)(uintptr_t)c, C, (size_t)ldc * n * sizeof(float));
  }
  free(A); free(B); free(C);
  blas_note("blas gemm");
  const char* fail = getenv("STUB_BLAS_GEMM_FAIL");
  return r || (fail && *fail == '1') ? 13 : 0;   /* (CUBLAS_STATUS_EXECUTION_FAILED) */
}
int cublasGemmEx(void* h, int ta, int tb, int m, int n, int k, const void* alpha, const void* a, int at, int lda, const void* b, int bt, int ldb, const void* beta,
                 void* c, int ct, int ldc, int compute, int algo) {
  (void)h; (void)compute; (void)algo;
  const char* blas = getenv("STUB_BLAS_GEMM");
  if (blas && *blas == '1') return gemm_blas(ta, tb, m, n, k, alpha, a, at, lda, b, bt, ldb, beta, c, ct, ldc);
  const char* f32 = getenv("STUB_GEMM_F32");
  if (f32 && !strcmp(f32, "1")) return gemm_f32(ta, tb, m, n, k, alpha, a, at, lda, b, bt, ldb, beta, c, ct, ldc);
  return 0;
}

static struct { long long floats; } g_plans[16];
static int g_nplans;
int cufftCreate(int* plan) {
  if (g_nplans == 16) return 2;
  *plan = g_nplans++;
  return 0;
}
int cufftMakePlanMany64(int plan, int rank, long long* n, long long* inembed, long long istride, long long idist, long long* onembed, long long ostride, long long odist,
                        int type, long long batch, size_t* work) {
  (void)inembed; (void)istride; (void)idist; (void)onembed; (void)ostride; (void)odist;
  const char* f = getenv("STUB_LIBS2_PLAN_FAIL");
  if (f && *f) return atoi(f);
  if (plan < 0 || plan >= g_nplans || type != 0x29) return 3;   /* CUFFT_C2C only */
  long long pts = batch;
  for (int i = 0; i < rank; ++i) pts *= n[i];
  g_plans[plan].floats = 2 * pts;
  if (work) *work = 0;
  return 0;
}
int cufftXtExec(int plan, void* in, void* out, int direction) {
  (void)direction;
  if (plan < 0 || plan >= g_nplans || driver()) return 11;
  const size_t bytes = (size_t)g_plans[plan].floats * sizeof(float);
  float* v = (float*)malloc(bytes);
  if (!v || g_dtoh(v, (uint64_t)(uintptr_t)in, bytes)) { free(v); return 11; }
  for (long long i = 0; i < g_plans[plan].floats; ++i) v[i] += 1.0f;
  const int r = g_htod((uint64_t)(uintptr_t)out, v, bytes);
  free(v);
  {
    static int calls;
    const char* f = getenv("STUB_LIBS2_EXEC_FAIL");
    const char* from = getenv("STUB_LIBS2_EXEC_FAIL_FROM");
    ++calls;
    if (f && *f && calls >= (from && *from ? atoi(from) : 1)) return atoi(f);
  }
  return r ? 11 : 0;
}
int cufftDestroy(int plan) { (void)plan; return 0; }

/* Round 29 part B (patch 0092, docs/qwen4prefill-r29.md): the triangular solves VGPU_HOST_GPU_PREFILL4 hands to the card's cuBLAS, side left only (side
 * right answers CUBLAS_STATUS_NOT_SUPPORTED: the shim computes it), solved in double through the stand-in driver's copies. STUB_TRSM_MARK=1 adds 1000 to
 * every solution, so a program's output shows that the stand-in's result reached it. */
static int trsm_left(int uplo, int trans, int diag, int m, int n, double alpha, uint64_t a, int lda, uint64_t b, int ldb) {
  float* A = (float*)malloc((size_t)lda * m * sizeof(float));
  float* B = (float*)malloc((size_t)ldb * n * sizeof(float));
  int r = !A || !B || g_dtoh(A, a, (size_t)lda * m * sizeof(float)) || g_dtoh(B, b, (size_t)ldb * n * sizeof(float));
  const int mark = getenv("STUB_TRSM_MARK") && atoi(getenv("STUB_TRSM_MARK"));
  for (int j = 0; !r && j < n; ++j) {
    double x[64];
    if (m > 64) { r = 1; break; }
    const int lower_op = (uplo == 0) != (trans != 0);   /* op(A) is lower triangular (CUBLAS_FILL_MODE_LOWER = 0): forward */
    for (int s = 0; s < m; ++s) {
      const int i = lower_op ? s : m - 1 - s;
      double v = alpha * B[(size_t)j * ldb + i];
      for (int t = 0; t < s; ++t) {
        const int k = lower_op ? t : m - 1 - t;
        const double aik = trans ? A[(size_t)i * lda + k] : A[(size_t)k * lda + i];
        v -= aik * x[k];
      }
      x[i] = diag ? v : v / (double)A[(size_t)i * lda + i];
    }
    for (int i = 0; i < m; ++i) B[(size_t)j * ldb + i] = (float)(x[i] + (mark ? 1000.0 : 0.0));
  }
  if (!r) r = g_htod(b, B, (size_t)ldb * n * sizeof(float));
  free(A);
  free(B);
  return r ? 14 : 0;   /* (CUBLAS_STATUS_INTERNAL_ERROR) */
}
int cublasStrsm_v2(void* h, int side, int uplo, int trans, int diag, int m, int n, const float* alpha, const float* a, int lda, float* b, int ldb) {
  (void)h;
  if (side != 0) return 15;
  if (driver()) return 14;
  return trsm_left(uplo, trans, diag, m, n, *alpha, (uint64_t)(uintptr_t)a, lda, (uint64_t)(uintptr_t)b, ldb);
}
int cublasStrsmBatched(void* h, int side, int uplo, int trans, int diag, int m, int n, const float* alpha, const float* const* a, int lda, float* const* b, int ldb,
                       int batch) {
  (void)h;
  if (side != 0) return 15;
  if (driver() || batch <= 0 || batch > 1024) return 14;
  uint64_t pa[1024], pb[1024];
  if (g_dtoh(pa, (uint64_t)(uintptr_t)a, (size_t)batch * 8) || g_dtoh(pb, (uint64_t)(uintptr_t)b, (size_t)batch * 8)) return 14;
  for (int i = 0; i < batch; ++i)
    if (trsm_left(uplo, trans, diag, m, n, *alpha, pa[i], lda, pb[i], ldb)) return 14;
  return 0;
}
