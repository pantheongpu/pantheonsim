// The program of pantheonsim #785: launches the library's kernel through its C entry point.
#include <cstdio>
#include <cuda_runtime.h>
extern "C" cudaError_t run_addone(int *d, int n);
int main() {
  const int n = 256; int h[n], *d;
  for (int i = 0; i < n; i++) h[i] = i;
  cudaMalloc(&d, sizeof h); cudaMemcpy(d, h, sizeof h, cudaMemcpyHostToDevice);
  cudaError_t e = run_addone(d, n);
  if (e == cudaSuccess) e = cudaDeviceSynchronize();
  if (e != cudaSuccess) { printf("FAIL: %s\n", cudaGetErrorString(e)); return 1; }
  cudaMemcpy(h, d, sizeof h, cudaMemcpyDeviceToHost);
  for (int i = 0; i < n; i++) if (h[i] != i + 1) { printf("FAIL: wrong value at %d\n", i); return 1; }
  cudaFree(d);
  printf("PASS\n"); return 0;
}
