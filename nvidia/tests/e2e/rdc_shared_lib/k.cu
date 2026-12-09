// The library of pantheonsim #785: a kernel defined in a shared library built with -rdc=true.
#include <cuda_runtime.h>
__global__ void addone(int *p, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) p[i] += 1; }
extern "C" cudaError_t run_addone(int *d, int n) {
  addone<<<(n + 63) / 64, 64>>>(d, n);
  return cudaGetLastError();
}
