// Round 38 part Z (patch 0235, docs/firstreq-r38.md), for run_host_gpu_r38_ltq_stub.sh: host_gpu_r30_libq.cu's program with its four products made by cublasLtMatmul, as PyTorch's linear
// layers make them: A and a permutation P go to the card through launches that leave every float as it was, then C1 = A * B, C2 = C1 * P, C3 = C2 * P, C4 = C3 * P (every sum exact in
// float), one more launch on C4, and C4 read back. The line printed says whether C4 is the product the program computed itself, whichever side made each product.
#include <cublasLt.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <vector>

__global__ void ltq_touch(float* p, int n, int turns) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  unsigned u = __float_as_uint(p[i]);
  for (int k = 0; k < turns; ++k) u = (u << 1) | (u >> 31);
  p[i] = __uint_as_float(u);
}
static bool touch(void* p, size_t floats) {
  ltq_touch<<<static_cast<unsigned>((floats + 255) / 256), 256>>>(static_cast<float*>(p), static_cast<int>(floats), 32);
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
  cublasLtHandle_t h;
  cublasLtMatmulDesc_t desc;
  cublasLtMatrixLayout_t lay;
  if (cublasLtCreate(&h) || cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) || cublasLtMatrixLayoutCreate(&lay, CUDA_R_32F, n, n, n)) { std::printf("cublasLtCreate failed\n"); return 1; }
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
    if (cublasLtMatmul(h, desc, &one, x[s], lay, y[s], lay, &zero, nullptr, nullptr, dc[s], lay, nullptr, nullptr, 0, nullptr) != CUBLAS_STATUS_SUCCESS) { std::printf("matmul failed\n"); return 1; }
  if (!touch(dc[3], fl)) { std::printf("launch failed\n"); return 1; }
  if (cudaMemcpy(got.data(), dc[3], fl * 4, cudaMemcpyDeviceToHost)) return 1;
  double sum = 0;
  bool same = true;
  for (size_t i = 0; i < fl; ++i) {
    sum += got[i];
    same = same && got[i] == want[i];
  }
  std::printf("ltq products_right=%d sum=%.1f\n", same ? 1 : 0, sum);
  cublasLtMatrixLayoutDestroy(lay);
  cublasLtMatmulDescDestroy(desc);
  cublasLtDestroy(h);
  return 0;
}
