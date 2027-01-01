// A small CUDA program for the card run of the ported turbo (docs/turbo-card-run.md). Four kinds of launch:
//   k_int   integer arithmetic: in the exact set, goes to the card in exact mode and in turbo mode, same bits.
//   k_expf  expf and __sinf: MUFU, kept in the simulator by exact mode, sent to the card by turbo mode (the card's own values).
//   k_hmma  half-precision tensor-core math through wmma: turbo only.
//   k_big   150 KiB of dynamic shared memory, which a simulated H100 allows and an A10G card does not: turbo must keep it in the simulator.
// It prints checksums to 6 significant digits; "big" runs only when asked, because it cannot run on the A10G natively.
#include <cuda_fp16.h>
#include <mma.h>
#include <cmath>
#include <cstdio>
#include <cstring>
using namespace nvcuda;

__global__ void k_int(const int* a, int* b, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) b[i] = (a[i] * 3 + 1) ^ (a[i] >> 3);
}
__global__ void k_expf(const float* x, float* y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = expf(x[i] * 0.001f) + __sinf(x[i]) * 0.5f;
}
__global__ void k_hmma(const half* a, const half* b, float* c) {
  wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
  wmma::fill_fragment(fc, 0.0f);
  wmma::load_matrix_sync(fa, a, 16);
  wmma::load_matrix_sync(fb, b, 16);
  wmma::mma_sync(fc, fa, fb, fc);
  wmma::store_matrix_sync(c, fc, 16, wmma::mem_row_major);
}
__global__ void k_big(float* out, int bytes) {
  extern __shared__ float s[];
  int words = bytes / 4;
  for (int i = threadIdx.x; i < words; i += blockDim.x) s[i] = (float)(i % 97);
  __syncthreads();
  float acc = 0;
  for (int i = threadIdx.x; i < words; i += blockDim.x) acc += s[i];
  out[threadIdx.x] = acc;
}

int main(int argc, char** argv) {
  const bool big = argc > 1 && !strcmp(argv[1], "big");
  const int n = 1 << 20, reps = 12;
  int *ia, *ib; float *fx, *fy;
  cudaMalloc(&ia, n * 4); cudaMalloc(&ib, n * 4); cudaMalloc(&fx, n * 4); cudaMalloc(&fy, n * 4);
  int* h = new int[n]; float* hx = new float[n];
  for (int i = 0; i < n; ++i) { h[i] = i * 7 + 3; hx[i] = (float)(i % 1000) * 0.37f - 100.f; }
  cudaMemcpy(ia, h, n * 4, cudaMemcpyHostToDevice); cudaMemcpy(fx, hx, n * 4, cudaMemcpyHostToDevice);
  for (int r = 0; r < reps; ++r) { k_int<<<n / 256, 256>>>(ia, ib, n); k_expf<<<n / 256, 256>>>(fx, fy, n); }
  cudaDeviceSynchronize();
  cudaMemcpy(h, ib, n * 4, cudaMemcpyDeviceToHost); cudaMemcpy(hx, fy, n * 4, cudaMemcpyDeviceToHost);
  long long si = 0; double sf = 0;
  for (int i = 0; i < n; ++i) { si += h[i]; sf += hx[i]; }
  printf("int checksum %lld\n", si);
  printf("expf checksum %.6e\n", sf);

  half *ha, *hb; float* hc; cudaMalloc(&ha, 512); cudaMalloc(&hb, 512); cudaMalloc(&hc, 1024);
  half th[256], tb[256];
  for (int i = 0; i < 256; ++i) { th[i] = __float2half((float)(i % 13) * 0.25f); tb[i] = __float2half((float)(i % 7) * 0.125f); }
  cudaMemcpy(ha, th, 512, cudaMemcpyHostToDevice); cudaMemcpy(hb, tb, 512, cudaMemcpyHostToDevice);
  k_hmma<<<1, 32>>>(ha, hb, hc);
  float tc[256]; cudaMemcpy(tc, hc, 1024, cudaMemcpyDeviceToHost);
  double st = 0; for (int i = 0; i < 256; ++i) st += tc[i];
  printf("hmma checksum %.6e\n", st);

  if (big) {
    const int bytes = 150 * 1024; float* d; cudaMalloc(&d, 1024 * 4);
    cudaFuncSetAttribute(k_big, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    k_big<<<1, 1024, bytes>>>(d, bytes);
    cudaError_t e = cudaDeviceSynchronize();
    float o[1024]; cudaMemcpy(o, d, 4096, cudaMemcpyDeviceToHost);
    double sb = 0; for (int i = 0; i < 1024; ++i) sb += o[i];
    printf("big checksum %.6e (%s)\n", sb, cudaGetErrorString(e));
  }
  printf("done\n");
  return 0;
}
