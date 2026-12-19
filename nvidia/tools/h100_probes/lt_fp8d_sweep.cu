// Which condition makes cublasLtMatmul return 15 (NOT_SUPPORTED) for the E4M3-output matmul of lt_paths.cu (D = E4M3 with a D scale and an amax pointer,
// tensor-wise A and B scales, C layout BF16 with a null C pointer, algorithm nullptr, m 4 n 6 k 8, leading dimension of A and B 8 bytes)?
// The grid of lt_rowwise_sweep.cu (m 4..64, n 3..32, k 8..32, A/B leading dimension k, k+8, k+16, ldc/ldd m or m rounded up to 8), one row per cell:
//   heur  = cublasLtMatmulAlgoGetHeuristic status, found = algorithms returned
//   mm_h  = cublasLtMatmul with the heuristic's algorithm        mm_n = cublasLtMatmul with algo nullptr (what lt_paths.cu does)
// columns for D = E4M3 ("f8") and, as a control with the same scales and layouts, D = BF16 ("bf"). Every status is printed raw (-1 = not run).
//   nvcc -std=c++17 -arch=sm_90a lt_fp8d_sweep.cu -o lt_fp8d_sweep -lcublasLt && ./lt_fp8d_sweep
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>

struct R { int heur, found, mm_h, mm_n; };

static R cell(cublasLtHandle_t lt, void* ws, int m, int n, int k, int lda, int ldb, int ldc, bool d8, uint8_t* da, uint8_t* db, void* dd,
              float* s1, float* dscale, float* damax) {
  R r{-1, 0, -1, -1};
  cublasLtMatmulDesc_t desc;
  cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  const cublasOperation_t T = CUBLAS_OP_T;
  cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &T, sizeof T);
  cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &s1, sizeof s1);
  cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &s1, sizeof s1);
  cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_D_SCALE_POINTER, &dscale, sizeof dscale);
  cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_AMAX_D_POINTER, &damax, sizeof damax);
  cublasLtMatrixLayout_t a, b, c, d;
  cublasLtMatrixLayoutCreate(&a, CUDA_R_8F_E4M3, k, m, lda);
  cublasLtMatrixLayoutCreate(&b, CUDA_R_8F_E4M3, k, n, ldb);
  cublasLtMatrixLayoutCreate(&c, CUDA_R_16BF, m, n, ldc);
  cublasLtMatrixLayoutCreate(&d, d8 ? CUDA_R_8F_E4M3 : CUDA_R_16BF, m, n, ldc);
  cublasLtMatmulPreference_t pref;
  cublasLtMatmulPreferenceCreate(&pref);
  size_t wsz = 1 << 22;
  cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsz, sizeof wsz);
  cublasLtMatmulHeuristicResult_t heur;
  r.heur = (int)cublasLtMatmulAlgoGetHeuristic(lt, desc, a, b, c, d, pref, 1, &heur, &r.found);
  const float alpha = 1.f, beta = 0.f;
  if (r.heur == 0 && r.found > 0) {
    r.mm_h = (int)cublasLtMatmul(lt, desc, &alpha, da, a, db, b, &beta, nullptr, c, dd, d, &heur.algo, ws, wsz, 0);
    cudaDeviceSynchronize();
  }
  r.mm_n = (int)cublasLtMatmul(lt, desc, &alpha, da, a, db, b, &beta, nullptr, c, dd, d, nullptr, nullptr, 0, 0);
  cudaDeviceSynchronize();
  cublasLtMatmulPreferenceDestroy(pref);
  cublasLtMatrixLayoutDestroy(a); cublasLtMatrixLayoutDestroy(b); cublasLtMatrixLayoutDestroy(c); cublasLtMatrixLayoutDestroy(d);
  cublasLtMatmulDescDestroy(desc);
  return r;
}

int main() {
  cublasLtHandle_t lt;
  cublasLtCreate(&lt);
  cudaDeviceProp p{};
  cudaGetDeviceProperties(&p, 0);
  std::printf("# device %s sm_%d%d cublasLt %zu\n", p.name, p.major, p.minor, cublasLtGetVersion());
  uint8_t *da, *db; void* dd; float *s1, *dscale, *damax; void* ws;
  cudaMalloc(&da, 1 << 16); cudaMalloc(&db, 1 << 16); cudaMalloc(&dd, 1 << 18); cudaMalloc(&ws, 1 << 22);
  cudaMemset(da, 0x38, 1 << 16); cudaMemset(db, 0x38, 1 << 16); cudaMemset(dd, 0, 1 << 18);
  const float one = 1.0f, forty = 40.0f, neg = -1.0f;
  cudaMalloc(&s1, 4); cudaMalloc(&dscale, 4); cudaMalloc(&damax, 4);
  cudaMemcpy(s1, &one, 4, cudaMemcpyHostToDevice); cudaMemcpy(dscale, &forty, 4, cudaMemcpyHostToDevice); cudaMemcpy(damax, &neg, 4, cudaMemcpyHostToDevice);
  int ms[] = {4, 8, 12, 16, 32, 64}, ns[] = {3, 4, 6, 8, 16, 32}, ks[] = {8, 16, 32};
  int f8_ok = 0, f8_bad = 0, bf_ok = 0, bf_bad = 0, total = 0;
  for (int m : ms) for (int n : ns) for (int k : ks)
    for (int pad : {0, 8, 16}) {
      const int lda = k + pad, ldb = k + pad;
      for (int ldc : {m, (m + 7) / 8 * 8}) {
        if (ldc != m && pad) continue;
        const R f = cell(lt, ws, m, n, k, lda, ldb, ldc, true, da, db, dd, s1, dscale, damax);
        const R g = cell(lt, ws, m, n, k, lda, ldb, ldc, false, da, db, dd, s1, dscale, damax);
        std::printf("m %2d n %2d k %2d lda %2d ldb %2d ldc %2d | f8: heur %d found %d mm_h %d mm_n %d | bf: heur %d found %d mm_h %d mm_n %d\n", m, n, k, lda,
                    ldb, ldc, f.heur, f.found, f.mm_h, f.mm_n, g.heur, g.found, g.mm_h, g.mm_n);
        ++total;
        (f.mm_n == 0 ? f8_ok : f8_bad)++;
        (g.mm_n == 0 ? bf_ok : bf_bad)++;
      }
    }
  std::printf("# cells %d: E4M3 D (null algo) ok %d refused %d; BF16 D control ok %d refused %d\n", total, f8_ok, f8_bad, bf_ok, bf_bad);
  return 0;
}
