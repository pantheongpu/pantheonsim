// Tiled SGEMM C = A*B (n x n), shared-memory tiles of 16x16; checks a sample of C against a double host reference. Times the kernels with hipEvents
// and the whole process with the caller's clock.
#include <hip/hip_runtime.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define T 16
__global__ void sgemm(const float* A, const float* B, float* C, int n) {
  __shared__ float a[T][T], b[T][T];
  int r = blockIdx.y * T + threadIdx.y, c = blockIdx.x * T + threadIdx.x;
  float acc = 0.f;
  for (int k0 = 0; k0 < n; k0 += T) {
    a[threadIdx.y][threadIdx.x] = A[r * n + k0 + threadIdx.x];
    b[threadIdx.y][threadIdx.x] = B[(k0 + threadIdx.y) * n + c];
    __syncthreads();
    for (int k = 0; k < T; ++k) acc += a[threadIdx.y][k] * b[k][threadIdx.x];
    __syncthreads();
  }
  C[r * n + c] = acc;
}
int main(int argc, char** argv) {
  int n = argc > 1 ? atoi(argv[1]) : 1024, reps = argc > 2 ? atoi(argv[2]) : 1;
  std::vector<float> A(size_t(n) * n), B(size_t(n) * n), C(size_t(n) * n);
  for (size_t i = 0; i < A.size(); ++i) { A[i] = float((i * 7) % 13) / 13.f - 0.5f; B[i] = float((i * 5) % 11) / 11.f - 0.5f; }
  float *dA, *dB, *dC; size_t bytes = A.size() * 4;
  hipMalloc(&dA, bytes); hipMalloc(&dB, bytes); hipMalloc(&dC, bytes);
  hipMemcpy(dA, A.data(), bytes, hipMemcpyHostToDevice); hipMemcpy(dB, B.data(), bytes, hipMemcpyHostToDevice);
  auto t0 = std::chrono::steady_clock::now();
  for (int r = 0; r < reps; ++r) hipLaunchKernelGGL(sgemm, dim3(n / T, n / T), dim3(T, T), 0, 0, dA, dB, dC, n);
  hipDeviceSynchronize();
  double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  hipMemcpy(C.data(), dC, bytes, hipMemcpyDeviceToHost);
  double worst = 0;
  for (int s = 0; s < 64; ++s) {
    int i = (s * 977) % n, j = (s * 331) % n; double ref = 0;
    for (int k = 0; k < n; ++k) ref += double(A[size_t(i) * n + k]) * B[size_t(k) * n + j];
    worst = std::fmax(worst, std::fabs(ref - C[size_t(i) * n + j]) / (std::fabs(ref) + 1e-3));
  }
  printf("sgemm n=%d reps=%d kernels_ms=%.3f worst_rel=%.2e %s\n", n, reps, ms, worst, worst < 1e-3 ? "PASS" : "FAIL");
  return worst >= 1e-3;
}
