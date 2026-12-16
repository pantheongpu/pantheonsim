// Which condition makes cublasLtMatmul refuse the E4M3 row-wise (outer-vector) scaled matmul on cc 9.0 (status 15 at m 4, n 6, k 8, A and B
// leading dimension 8 bytes)? The same call is made for a grid of m, n, k and leading dimensions, once with tensor-wise scales (control) and once
// with CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F for A and B, and the status of the heuristic and of the matmul is printed for every cell.
//   nvcc -std=c++17 -arch=sm_90a lt_rowwise_sweep.cu -o lt_rowwise_sweep -lcublasLt && ./lt_rowwise_sweep
// Output: one line per cell, "m n k lda ldb ldc | tensor: heur found mm | outer: heur found mm", then a summary by cause.
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>

struct R { int heur, found, mm; };

static R cell(cublasLtHandle_t lt, void* ws, int m, int n, int k, int lda, int ldb, int ldc, bool outer, uint8_t* da, uint8_t* db,
              __nv_bfloat16* dd, float* s1, float* sa, float* sb) {
  R r{-1, 0, -1};
  cublasLtMatmulDesc_t desc;
  cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  const cublasOperation_t T = CUBLAS_OP_T;
  const int8_t fast = 1;
  cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &T, sizeof T);
  cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast, sizeof fast);
  if (outer) {
    const int32_t mode = 3;  // CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F
    cublasLtMatmulDescSetAttribute(desc, (cublasLtMatmulDescAttributes_t)31, &mode, sizeof mode);
    cublasLtMatmulDescSetAttribute(desc, (cublasLtMatmulDescAttributes_t)32, &mode, sizeof mode);
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sa, sizeof sa);
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sb, sizeof sb);
  } else {
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &s1, sizeof s1);
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &s1, sizeof s1);
  }
  cublasLtMatrixLayout_t a, b, c;
  cublasLtMatrixLayoutCreate(&a, CUDA_R_8F_E4M3, k, m, lda);
  cublasLtMatrixLayoutCreate(&b, CUDA_R_8F_E4M3, k, n, ldb);
  cublasLtMatrixLayoutCreate(&c, CUDA_R_16BF, m, n, ldc);
  cublasLtMatmulPreference_t pref;
  cublasLtMatmulPreferenceCreate(&pref);
  size_t wsz = 1 << 22;
  cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsz, sizeof wsz);
  cublasLtMatmulHeuristicResult_t heur;
  r.heur = (int)cublasLtMatmulAlgoGetHeuristic(lt, desc, a, b, c, c, pref, 1, &heur, &r.found);
  if (r.heur == 0 && r.found > 0) {
    const float alpha = 1.f, beta = 0.f;
    r.mm = (int)cublasLtMatmul(lt, desc, &alpha, da, a, db, b, &beta, dd, c, dd, c, &heur.algo, ws, wsz, 0);
    cudaDeviceSynchronize();
  }
  cublasLtMatmulPreferenceDestroy(pref);
  cublasLtMatrixLayoutDestroy(a); cublasLtMatrixLayoutDestroy(b); cublasLtMatrixLayoutDestroy(c);
  cublasLtMatmulDescDestroy(desc);
  return r;
}

int main() {
  cublasLtHandle_t lt;
  cublasLtCreate(&lt);
  cudaDeviceProp p{};
  cudaGetDeviceProperties(&p, 0);
  std::printf("# device %s sm_%d%d cublasLt %zu\n", p.name, p.major, p.minor, cublasLtGetVersion());
  uint8_t *da, *db; __nv_bfloat16* dd; float *s1, *sa, *sb; void* ws;
  cudaMalloc(&da, 1 << 16); cudaMalloc(&db, 1 << 16); cudaMalloc(&dd, 1 << 18); cudaMalloc(&ws, 1 << 22);
  cudaMemset(da, 0x38, 1 << 16); cudaMemset(db, 0x38, 1 << 16); cudaMemset(dd, 0, 1 << 18);
  std::vector<float> h(256, 1.0f);
  cudaMalloc(&s1, 4); cudaMalloc(&sa, 1024); cudaMalloc(&sb, 1024);
  cudaMemcpy(s1, h.data(), 4, cudaMemcpyHostToDevice); cudaMemcpy(sa, h.data(), 1024, cudaMemcpyHostToDevice); cudaMemcpy(sb, h.data(), 1024, cudaMemcpyHostToDevice);
  int ms[] = {4, 8, 12, 16, 32, 64}, ns[] = {3, 4, 6, 8, 16, 32}, ks[] = {8, 16, 32};
  int tens_ok = 0, tens_bad = 0, out_ok = 0, out_bad = 0, total = 0;
  for (int m : ms) for (int n : ns) for (int k : ks)
    for (int pad : {0, 8, 16}) {            // leading dimension of A and B: k, k+8, k+16 bytes (e4m3 is one byte)
      const int lda = k + pad, ldb = k + pad;
      for (int ldc : {m, (m + 7) / 8 * 8}) {   // C and D: m elements, or m rounded up to 16 bytes of bf16
        if (ldc != m && pad) continue;
        const R t = cell(lt, ws, m, n, k, lda, ldb, ldc, false, da, db, dd, s1, sa, sb);
        const R o = cell(lt, ws, m, n, k, lda, ldb, ldc, true, da, db, dd, s1, sa, sb);
        std::printf("m %2d n %2d k %2d lda %2d ldb %2d ldc %2d | tensor: heur %d found %d mm %d | outer: heur %d found %d mm %d\n", m, n, k, lda,
                    ldb, ldc, t.heur, t.found, t.mm, o.heur, o.found, o.mm);
        ++total;
        (t.heur == 0 && t.found > 0 && t.mm == 0 ? tens_ok : tens_bad)++;
        (o.heur == 0 && o.found > 0 && o.mm == 0 ? out_ok : out_bad)++;
      }
    }
  std::printf("# cells %d: tensor-wise ok %d refused %d; outer-vector ok %d refused %d\n", total, tens_ok, tens_bad, out_ok, out_bad);
  return 0;
}
