// run_host_gpu_r38_bigroute_stub.sh's program (round 38 part A, patch 0217): <matrices> float matrices of 4 MiB each, more than the stand-in card holds, and products of them with one vector.
// Every value is a small integer, so a product is exact however it is summed. The kernel changes a matrix now and then: its next product must see the new values.
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

constexpr int N = 1024;
__global__ void fill(float* a, int s) { a[blockIdx.x * blockDim.x + threadIdx.x] = static_cast<float>((blockIdx.x * 7 + threadIdx.x + s) % 5); }
__global__ void bump(float* a, float* r) {
  a[blockIdx.x * blockDim.x + threadIdx.x] += 1.0f;
  if (blockIdx.x * blockDim.x + threadIdx.x < N) r[blockIdx.x * blockDim.x + threadIdx.x] += 1.0f;
}

int main(int argc, char** argv) {
  const int count = argc > 1 ? std::atoi(argv[1]) : 96, rounds = argc > 2 ? std::atoi(argv[2]) : 3, freed = argc > 3 ? std::atoi(argv[3]) : 0;
  std::vector<float*> a(count);
  float *x = nullptr, *y = nullptr;
  if (cudaMalloc(&x, 4 * N) || cudaMalloc(&y, 4 * N)) return 2;
  fill<<<4, 256>>>(x, 1);
  fill<<<4, 256>>>(y, 2);
  for (int i = 0; i < count; ++i) {
    if (cudaMalloc(&a[i], 4ull * N * N)) return 2;
    fill<<<4096, 256>>>(a[i], i);
  }
  cublasHandle_t h;
  if (cublasCreate(&h)) return 3;
  const float one = 1.0f, zero = 0.0f;
  std::vector<float> out(N);
  const auto products = [&](int r, int from, int to) {
    for (int i = from; i < to; ++i) {
      if (cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, N, 1, N, &one, a[i], N, x, N, &zero, y, N)) std::exit(4);
      if (i % 8 == r % 8) bump<<<4096, 256>>>(a[i], y);   // (writes the matrix, and reads and writes the product, which the card alone may hold)
      if (cudaMemcpy(out.data(), y, 4 * N, cudaMemcpyDeviceToHost)) std::exit(5);
      double s = 0;
      for (int k = 0; k < N; ++k) s += out[k] * (k % 13 + 1);
      std::printf("%d %d %.0f\n", r, i, s);
    }
  };
  for (int r = 0; r < rounds; ++r) products(r, 0, count);
  for (int i = freed; i-- > 0;) cudaFree(a[i]);   // (the rest fits again)
  for (int r = rounds; r < 2 * rounds; ++r) products(r, freed ? freed : count * 3 / 4, count);
  return 0;
}
