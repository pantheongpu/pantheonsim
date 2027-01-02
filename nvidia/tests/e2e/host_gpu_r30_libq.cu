// Round 30 part F (patch 0105, docs/torchk-r30.md), for run_host_gpu_r30_libq_stub.sh: single-precision products through cuBLAS between the program's own
// launches, with no wait of the program's between them, as a decode step makes them. A (64 x 64, small integers) and a permutation P go to the card
// through launches of a kernel that leaves every float as it found it (host_gpu_r28_settle.cu's rotation), then C1 = A * B, C2 = C1 * P, C3 = C2 * P,
// C4 = C3 * P (every sum exact in float), one more launch on C4, and C4 read back. The line printed says whether C4 is the product the program computed
// itself, so the output is the same whichever side (the simulator, the stand-in card library: STUB_BLAS_GEMM=1 in host_gpu_r28_libs2_stub_lib.c)
// computed each product.
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <vector>

__global__ void libq_touch(float* p, int n, int turns) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  unsigned u = __float_as_uint(p[i]);
  for (int k = 0; k < turns; ++k) u = (u << 1) | (u >> 31);
  p[i] = __uint_as_float(u);
}
static bool touch(void* p, size_t floats) {
  libq_touch<<<static_cast<unsigned>((floats + 255) / 256), 256>>>(static_cast<float*>(p), static_cast<int>(floats), 32);
  return cudaGetLastError() == cudaSuccess;
}

int main() {
  const int n = 64;
  const size_t fl = size_t{n} * n, by = size_t{1} << 18;
  std::vector<float> a(fl), b(fl), p(fl, 0.0f), want(fl), got(fl, -1.0f), byv(by, 0.5f);
  for (size_t i = 0; i < fl; ++i) {
    a[i] = static_cast<float>((i * 7 + 3) % 4);
    b[i] = static_cast<float>((i * 5 + 1) % 3);
  }
  for (int j = 0; j < n; ++j) p[size_t((j * 17 + 5) % n) + size_t(j) * n] = 1.0f;   // (column j of P has its one in row (17 j + 5) mod 64)
  // The program's own product, column-major: C = X * Y.
  const auto mul = [&](const std::vector<float>& x, const std::vector<float>& y) {
    std::vector<float> c(fl, 0.0f);
    for (int j = 0; j < n; ++j)
      for (int k = 0; k < n; ++k)
        for (int i = 0; i < n; ++i) c[size_t(i) + size_t(j) * n] += x[size_t(i) + size_t(k) * n] * y[size_t(k) + size_t(j) * n];
    return c;
  };
  want = mul(mul(mul(mul(a, b), p), p), p);
  float *da, *db, *dp, *dc[4], *dby;
  if (cudaMalloc(&da, fl * 4) || cudaMalloc(&db, fl * 4) || cudaMalloc(&dp, fl * 4) || cudaMalloc(&dby, by * 4)) return 1;
  for (auto& c : dc)
    if (cudaMalloc(&c, fl * 4)) return 1;
  if (cudaMemcpy(da, a.data(), fl * 4, cudaMemcpyHostToDevice) || cudaMemcpy(db, b.data(), fl * 4, cudaMemcpyHostToDevice) ||
      cudaMemcpy(dp, p.data(), fl * 4, cudaMemcpyHostToDevice) || cudaMemcpy(dby, byv.data(), by * 4, cudaMemcpyHostToDevice))
    return 1;
  for (auto& c : dc)
    if (cudaMemset(c, 0, fl * 4)) return 1;
  cublasHandle_t h;
  if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) { std::printf("cublasCreate failed\n"); return 1; }
  // (the driver starts beside the program: a few launches and a wait first, as host_gpu_r28_settle.cu)
  for (int k = 0; k < 8; ++k)
    if (!touch(dby, by) || cudaDeviceSynchronize()) { std::printf("launch failed\n"); return 1; }
  if (!touch(da, fl) || !touch(db, fl) || !touch(dp, fl)) { std::printf("launch failed\n"); return 1; }
  for (auto& c : dc)
    if (!touch(c, fl)) { std::printf("launch failed\n"); return 1; }
  const float one = 1.0f, zero = 0.0f;
  const float* x[4] = {da, dc[0], dc[1], dc[2]};
  const float* y[4] = {db, dp, dp, dp};
  for (int s = 0; s < 4; ++s)
    if (cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, x[s], n, y[s], n, &zero, dc[s], n) != CUBLAS_STATUS_SUCCESS) { std::printf("sgemm failed\n"); return 1; }
  if (!touch(dc[3], fl)) { std::printf("launch failed\n"); return 1; }
  if (cudaMemcpy(got.data(), dc[3], fl * 4, cudaMemcpyDeviceToHost)) return 1;
  double sum = 0;
  bool same = true;
  for (size_t i = 0; i < fl; ++i) {
    sum += got[i];
    same = same && got[i] == want[i];
  }
  std::printf("libq products_right=%d sum=%.1f\n", same ? 1 : 0, sum);
  cublasDestroy(h);
  return 0;
}
