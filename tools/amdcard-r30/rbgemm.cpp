// rocBLAS sgemm n x n, reps times; checks a sample against a double host reference.
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
int main(int argc, char** argv) {
  int n = argc > 1 ? atoi(argv[1]) : 1024, reps = argc > 2 ? atoi(argv[2]) : 1;
  std::vector<float> A(size_t(n) * n), B(size_t(n) * n), C(size_t(n) * n);
  for (size_t i = 0; i < A.size(); ++i) { A[i] = float((i * 7) % 13) / 13.f - 0.5f; B[i] = float((i * 5) % 11) / 11.f - 0.5f; }
  float *dA, *dB, *dC; size_t bytes = A.size() * 4;
  hipMalloc(&dA, bytes); hipMalloc(&dB, bytes); hipMalloc(&dC, bytes);
  hipMemcpy(dA, A.data(), bytes, hipMemcpyHostToDevice); hipMemcpy(dB, B.data(), bytes, hipMemcpyHostToDevice);
  rocblas_handle h; rocblas_create_handle(&h);
  const float one = 1.f, zero = 0.f;
  auto t0 = std::chrono::steady_clock::now();
  rocblas_status st = rocblas_status_success;
  for (int r = 0; r < reps; ++r)   // column-major: C^T = B^T A^T gives row-major C = A B
    st = rocblas_sgemm(h, rocblas_operation_none, rocblas_operation_none, n, n, n, &one, dB, n, dA, n, &zero, dC, n);
  hipDeviceSynchronize();
  double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  hipMemcpy(C.data(), dC, bytes, hipMemcpyDeviceToHost);
  double worst = 0;
  for (int s = 0; s < 64; ++s) {
    int i = (s * 977) % n, j = (s * 331) % n; double ref = 0;
    for (int k = 0; k < n; ++k) ref += double(A[size_t(i) * n + k]) * B[size_t(k) * n + j];
    worst = std::fmax(worst, std::fabs(ref - C[size_t(i) * n + j]) / (std::fabs(ref) + 1e-3));
  }
  printf("rocblas_sgemm n=%d reps=%d status=%d gemm_ms=%.3f worst_rel=%.2e %s\n", n, reps, int(st), ms, worst, worst < 1e-3 ? "PASS" : "FAIL");
  rocblas_destroy_handle(h);
  return worst >= 1e-3;
}
