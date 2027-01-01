// One module, two kernels: vadd translates, the %gridid one does not (no AMD counterpart; the translator rejects it).
// The shim must run vadd, and report the other kernel's launch as an error naming the reason; it must not
// silently succeed and must not lose vadd. (Before the merge with r1/r2 the second kernel was an atomicAdd; atomics now translate.)
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
__global__ void vadd(const float *a, const float *b, float *c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}
__global__ void counter(int *c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned smid;  // (%gridid: no AMD counterpart)
  asm volatile("mov.u32 %0, %%gridid;" : "=r"(smid));
  if (i < n) atomicAdd(c, 1 + (smid >> 20));   // smid < 2^20: adds 1; the %gridid read is what the translator cannot do
}
int main() {
  const int n = 1024;
  float *a, *b, *c; int *cnt;
  cudaMallocManaged(&a, n * 4); cudaMallocManaged(&b, n * 4); cudaMallocManaged(&c, n * 4); cudaMallocManaged(&cnt, 4);
  for (int i = 0; i < n; i++) { a[i] = i; b[i] = 2 * i; }
  *cnt = 0;
  vadd<<<n / 256, 256>>>(a, b, c, n);
  cudaError_t e1 = cudaGetLastError();
  cudaError_t e2 = cudaDeviceSynchronize();
  int bad = 0; for (int i = 0; i < n; i++) if (c[i] != 3.0f * i) bad++;
  printf("vadd: launch=%d sync=%d mismatches=%d\n", (int)e1, (int)e2, bad);
  counter<<<n / 256, 256>>>(cnt, n);
  cudaError_t e3 = cudaGetLastError();
  cudaDeviceSynchronize();
  printf("counter: launch error=%d (0 = ran, 801 = not supported) count=%d\n", (int)e3, e3 == cudaSuccess ? *cnt : -1);
  printf(bad == 0 ? "vadd PASSED\n" : "vadd FAILED\n");
  return bad != 0;
}
