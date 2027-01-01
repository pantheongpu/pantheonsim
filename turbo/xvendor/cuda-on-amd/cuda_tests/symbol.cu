// cudaMemcpyToSymbol with a __constant__ array and a kernel reading it. Expected to NOT work: the translator has no
// .const/.global support (NEEDS.md), and the static runtime reaches the symbol through cuLibraryGetGlobal. Output on the
// shim must be an error, not a wrong answer.
#include <cstdio>
#include <cuda_runtime.h>
__constant__ float coef[4];
__global__ void scale(float* y, const float* x, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) y[i] = x[i] * coef[i & 3]; }
int main() {
  float h[4] = {1, 2, 3, 4}, x[64], y[64];
  for (int i = 0; i < 64; i++) x[i] = (float)i;
  cudaError_t e = cudaMemcpyToSymbol(coef, h, sizeof h);
  printf("cudaMemcpyToSymbol: %s\n", cudaGetErrorName(e));
  float *dx, *dy;
  cudaMalloc(&dx, sizeof x); cudaMalloc(&dy, sizeof y);
  cudaMemcpy(dx, x, sizeof x, cudaMemcpyHostToDevice);
  scale<<<1, 64>>>(dy, dx, 64);
  e = cudaGetLastError();
  printf("launch: %s\n", cudaGetErrorName(e));
  e = cudaDeviceSynchronize();
  printf("sync: %s\n", cudaGetErrorName(e));
  cudaMemcpy(y, dy, sizeof y, cudaMemcpyDeviceToHost);
  int bad = 0;
  for (int i = 0; i < 64; i++) if (y[i] != x[i] * h[i & 3]) bad++;
  printf("mismatches=%d\n", bad);
  return 0;
}
