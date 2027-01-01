// block-reduction kernel of spike-a (256 shared floats, __syncthreads loop)
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cuda_runtime.h>

__global__ void reduce(const float *in, float *out, int n) {
  __shared__ float sdata[256];
  int tid = threadIdx.x;
  int i = blockIdx.x * blockDim.x + tid;
  sdata[tid] = (i < n) ? in[i] : 0.0f;
  __syncthreads();
  for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) sdata[tid] += sdata[tid + s];
    __syncthreads();
  }
  if (tid == 0) out[blockIdx.x] = sdata[0];
}

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s (%d) at %s:%d: %s\n", cudaGetErrorName(e_), (int)e_, __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1);} } while (0)

int main(int argc, char **argv) {
  const int n = 100000, block = argc > 1 ? atoi(argv[1]) : 256;
  if (block < 2 || block > 256 || (block & (block - 1))) { fprintf(stderr, "block must be a power of two <= 256\n"); return 2; }
  const int blocks = (n + block - 1) / block;
  float *h_in = (float *)malloc(n * sizeof(float)), *h_out = (float *)malloc(blocks * sizeof(float));
  // small integers: every partial sum is exact, so the result is order independent
  for (int i = 0; i < n; i++) h_in[i] = (float)((i * 7) % 13 - 6);
  float *d_in, *d_out;
  CK(cudaMalloc((void **)&d_in, n * sizeof(float)));
  CK(cudaMalloc((void **)&d_out, blocks * sizeof(float)));
  CK(cudaMemcpy(d_in, h_in, n * sizeof(float), cudaMemcpyHostToDevice));
  CK(cudaMemset(d_out, 0, blocks * sizeof(float)));
  reduce<<<blocks, block>>>(d_in, d_out, n);
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
  CK(cudaMemcpy(h_out, d_out, blocks * sizeof(float), cudaMemcpyDeviceToHost));
  double dev = 0, ref = 0;
  for (int b = 0; b < blocks; b++) dev += h_out[b];
  for (int i = 0; i < n; i++) ref += h_in[i];
  printf("block=%d blocks=%d device_sum=%.1f reference_sum=%.1f\n", block, blocks, dev, ref);
  printf(dev == ref ? "Test PASSED\n" : "Test FAILED\n");
  return dev != ref;
}
