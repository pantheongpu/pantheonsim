// Round 29 part B (patch 0092, docs/qwen4prefill-r29.md): cuBLAS triangular solves for run_host_gpu_r28_libs2_stub.sh's step 7 (VGPU_HOST_GPU_PREFILL4).
// A pointer-batched solve (4 entries, side left, lower, no transpose, alpha 2), a single one (side left, upper, transposed, unit diagonal) and a single one
// side right (which the stand-in card library refuses). Prints each result's sum to 3 decimals (the host and the stand-in solve in double: the same to
// that many), and marked=1 when the solutions are over 500 (the stand-in's STUB_TRSM_MARK).
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <vector>

int main() {
  const int m = 8, n = 3, lda = 10, ldb = 9, batch = 4;
  std::vector<float> ha((size_t)lda * m * batch), hb((size_t)ldb * n * batch);
  for (int e = 0; e < batch; ++e)
    for (int c = 0; c < m; ++c)
      for (int r = 0; r < lda; ++r) ha[(size_t)e * lda * m + (size_t)c * lda + r] = r == c ? 4.0f + e + 0.25f * r : 0.125f * ((r * 7 + c * 3 + e) % 9) - 0.5f;
  for (size_t i = 0; i < hb.size(); ++i) hb[i] = 0.1f * (float)(i % 17) - 0.7f;
  float *da, *db, *dr, *ds;
  cudaMalloc(&da, ha.size() * 4);
  cudaMalloc(&db, hb.size() * 4);
  cudaMalloc(&dr, (size_t)n * ldb * 4);
  cudaMalloc(&ds, (size_t)m * m * 4);
  cudaMemcpy(da, ha.data(), ha.size() * 4, cudaMemcpyHostToDevice);
  cudaMemcpy(db, hb.data(), hb.size() * 4, cudaMemcpyHostToDevice);
  cudaMemcpy(dr, hb.data(), (size_t)n * ldb * 4, cudaMemcpyHostToDevice);
  cudaMemcpy(ds, hb.data(), (size_t)m * m * 4, cudaMemcpyHostToDevice);
  std::vector<const float*> pa(batch);
  std::vector<float*> pb(batch);
  for (int e = 0; e < batch; ++e) {
    pa[e] = da + (size_t)e * lda * m;
    pb[e] = db + (size_t)e * ldb * n;
  }
  const float** dpa;
  float** dpb;
  cudaMalloc(&dpa, batch * sizeof(float*));
  cudaMalloc(&dpb, batch * sizeof(float*));
  cudaMemcpy(dpa, pa.data(), batch * sizeof(float*), cudaMemcpyHostToDevice);
  cudaMemcpy(dpb, pb.data(), batch * sizeof(float*), cudaMemcpyHostToDevice);
  cublasHandle_t h;
  if (cublasCreate(&h)) return 2;
  const float two = 2.0f, one = 1.0f;
  int st = cublasStrsmBatched(h, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, m, n, &two, dpa, lda, dpb, ldb, batch);
  st |= cublasStrsm(h, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_T, CUBLAS_DIAG_UNIT, m, n, &one, da, lda, dr, ldb);
  // side right: X A = B with B n x m... (B is n rows here: 3 x 8, ld 3 would do; ds holds 8 x 8 values, rows 3 used with ld 8)
  st |= cublasStrsm(h, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, m, &one, da, lda, ds, m);
  cudaDeviceSynchronize();
  std::vector<float> ob(hb.size()), orr((size_t)n * ldb), os((size_t)m * m);
  cudaMemcpy(ob.data(), db, ob.size() * 4, cudaMemcpyDeviceToHost);
  cudaMemcpy(orr.data(), dr, orr.size() * 4, cudaMemcpyDeviceToHost);
  cudaMemcpy(os.data(), ds, os.size() * 4, cudaMemcpyDeviceToHost);
  bool marked = false;
  for (int e = 0; e < batch; ++e) {
    double s = 0;
    for (int c = 0; c < n; ++c)
      for (int r = 0; r < m; ++r) {
        const float v = ob[(size_t)e * ldb * n + (size_t)c * ldb + r];
        s += v;
        marked = marked || v > 500.0f;
      }
    std::printf("batched[%d] sum=%.3f\n", e, s);
  }
  double s = 0, t = 0;
  for (int c = 0; c < n; ++c)
    for (int r = 0; r < m; ++r) s += orr[(size_t)c * ldb + r];
  for (float v : os) t += v;
  std::printf("single sum=%.3f right sum=%.3f status=%d marked=%d\n", s, t, st, marked ? 1 : 0);
  return 0;
}
