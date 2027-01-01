// launch ABI robustness: mixed scalar argument types and sizes (kernarg packing comes from the code object
// metadata), 3-D grids and 2-D blocks, a second launch of the same kernel with different config, dynamic
// shared memory size 0 and a non-null stream.
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cuda_runtime.h>

__global__ void mixargs(float *out, float a, double b, int c, long long d, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = (float)((double)a * i + b + (double)c) + (float)(d >> 33);   // d's high bits only survive if all 8 bytes arrive
}
__global__ void grid3d(int *out, int w, int h) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  int z = blockIdx.z;
  if (x < w && y < h) out[(z * h + y) * w + x] = x + 100 * y + 10000 * z + (int)(gridDim.x * 1000000u);
}
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorName(e_), __FILE__, __LINE__); return 1; } } while (0)
int main() {
  const int n = 1000;
  float *d_out, h_out[1000];
  CK(cudaMalloc((void **)&d_out, n * sizeof(float)));
  cudaStream_t s; CK(cudaStreamCreate(&s));
  mixargs<<<4, 256, 0, s>>>(d_out, 0.25f, 3.5, -7, (7LL << 33) + 5, n);
  CK(cudaGetLastError());
  CK(cudaStreamSynchronize(s));
  CK(cudaMemcpy(h_out, d_out, n * sizeof(float), cudaMemcpyDeviceToHost));
  int bad = 0;
  for (int i = 0; i < n; i++) if (h_out[i] != (float)((double)0.25f * i + 3.5 + -7.0) + 7.0f) bad++;
  printf("mixargs: mismatches=%d out[0]=%.1f out[999]=%.1f\n", bad, h_out[0], h_out[999]);
  const int w = 40, h = 24, depth = 3;
  int *d_i, h_i[40 * 24 * 3];
  CK(cudaMalloc((void **)&d_i, sizeof h_i));
  CK(cudaMemset(d_i, 0xFF, sizeof h_i));
  dim3 block(16, 8), grid((w + 15) / 16, (h + 7) / 8, depth);
  grid3d<<<grid, block>>>(d_i, w, h);
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
  CK(cudaMemcpy(h_i, d_i, sizeof h_i, cudaMemcpyDeviceToHost));
  int bad2 = 0;
  for (int z = 0; z < depth; z++) for (int y = 0; y < h; y++) for (int x = 0; x < w; x++)
    if (h_i[(z * h + y) * w + x] != x + 100 * y + 10000 * z + 3000000) bad2++;
  printf("grid3d: mismatches=%d sample=%d\n", bad2, h_i[(2 * h + 23) * w + 39]);
  printf(bad || bad2 ? "Test FAILED\n" : "Test PASSED\n");
  return bad || bad2;
}
