// run_host_gpu_r36_cardstay_stub.sh's program (round 36 part C4, patch 0166): launches that leave memory as it was, one 16 x 16 x 16 half product (under
// VGPU_HOST_GPU_LIBS_MIN_WORK), device-to-device copies and a small host-to-device copy. Prints what the memory holds.
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>

__global__ void touch(volatile int* p, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) p[i] = p[i];
}

int main() {
  const int n = 1 << 17, m = 16;   // (512 KiB each: several chunks)
  int *x, *y;
  __half *a, *b, *c;
  if (cudaMalloc(&x, n * 4) || cudaMalloc(&y, n * 4) || cudaMalloc(&a, 1 << 16) || cudaMalloc(&b, 1 << 16) || cudaMalloc(&c, 1 << 16)) return 2;
  std::vector<int> h(n);
  for (int i = 0; i < n; ++i) h[i] = i * 7 + 3;
  std::vector<__half> one(m * m, __float2half(1.0f)), two(m * m, __float2half(2.0f)), nine(m * m, __float2half(9.0f));
  cudaMemcpy(x, h.data(), n * 4, cudaMemcpyHostToDevice);
  cudaMemset(y, 0, n * 4);
  cudaMemcpy(a, one.data(), m * m * 2, cudaMemcpyHostToDevice);
  cudaMemcpy(b, two.data(), m * m * 2, cudaMemcpyHostToDevice);
  cudaMemcpy(c, nine.data(), m * m * 2, cudaMemcpyHostToDevice);
  const auto all = [&] {
    for (int* p : {x, y}) touch<<<n / 256, 256>>>(p, n);
    for (__half* p : {a, b, c}) touch<<<1, 256>>>(reinterpret_cast<int*>(p), m * m / 2);
  };
  for (int i = 0; i < 4; ++i) all();
  cublasHandle_t bl;
  if (cublasCreate(&bl)) return 3;
  const float alpha = 1.0f, beta = 0.0f;
  if (cublasGemmEx(bl, CUBLAS_OP_N, CUBLAS_OP_N, m, m, m, &alpha, a, CUDA_R_16F, m, b, CUDA_R_16F, m, &beta, c, CUDA_R_16F, m, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT)) return 4;
  all();
  for (int i = 0; i < 8; ++i) {
    if (cudaMemcpy(y, x, n * 4, cudaMemcpyDeviceToDevice)) return 5;
    const int v[4] = {i, i + 1, i + 2, i + 3};
    if (cudaMemcpy(y + 5000, v, sizeof v, cudaMemcpyHostToDevice)) return 6;
    all();
  }
  std::vector<int> back(n);
  std::vector<__half> prod(m * m);
  if (cudaMemcpy(back.data(), y, n * 4, cudaMemcpyDeviceToHost) || cudaMemcpy(prod.data(), c, m * m * 2, cudaMemcpyDeviceToHost)) return 7;
  long long sum = 0;
  for (int v : back) sum += v;
  std::printf("copy sum=%lld at=%d,%d\n", sum, back[5000], back[5003]);
  std::printf("product first=%g last=%g\n", __half2float(prod[0]), __half2float(prod[m * m - 1]));
  return 0;
}
