// false-dependency pattern: A(s0) ; s1 waits for A then B ; C(s2) independent, issued last.
#include <cstdio>
#include <cstdlib>
__global__ void spin(long long cycles, int *out) {
  long long t0 = clock64();
  while (clock64() - t0 < cycles) {}
  if (threadIdx.x == 0) out[blockIdx.x] = blockIdx.x + 1;
}
int main() {
  int clk; cudaDeviceGetAttribute(&clk, cudaDevAttrClockRate, 0);
  int *d; cudaMalloc(&d, 256); cudaMemset(d, 0, 256);
  cudaStream_t s0, s1, s2; cudaStreamCreate(&s0); cudaStreamCreate(&s1); cudaStreamCreate(&s2);
  cudaEvent_t e, a, b; cudaEventCreate(&e); cudaEventCreate(&a); cudaEventCreate(&b);
  cudaDeviceSynchronize();
  cudaEventRecord(a);
  spin<<<1, 32, 0, s0>>>((long long)clk * 100, d + 0);
  cudaEventRecord(e, s0);
  cudaStreamWaitEvent(s1, e, 0);
  spin<<<1, 32, 0, s1>>>((long long)clk * 100, d + 1);
  spin<<<1, 32, 0, s2>>>((long long)clk * 150, d + 2);
  cudaDeviceSynchronize();
  cudaEventRecord(b); cudaEventSynchronize(b);
  float t; cudaEventElapsedTime(&t, a, b);
  int h[3]; cudaMemcpy(h, d, 12, cudaMemcpyDeviceToHost);
  printf("elapsed_ms=%.1f checksum=%d (ideal 200 with concurrency, 250 if C waits behind B)\n", t, h[0] + h[1] + h[2]);
}
