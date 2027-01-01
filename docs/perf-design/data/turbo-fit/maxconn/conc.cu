// N streams, each launches one tiny-grid spin kernel of ~MS ms; prints wall ms and checksum.
#include <cstdio>
#include <cstdlib>
__global__ void spin(long long cycles, int *out) {
  long long t0 = clock64();
  while (clock64() - t0 < cycles) {}
  if (threadIdx.x == 0) out[blockIdx.x] = blockIdx.x + 1;
}
int main(int argc, char** argv) {
  int N = argc > 1 ? atoi(argv[1]) : 4; int ms = argc > 2 ? atoi(argv[2]) : 100;
  int clk; cudaDeviceGetAttribute(&clk, cudaDevAttrClockRate, 0);
  long long cyc = (long long)clk * ms;
  int *d; cudaMalloc(&d, 64 * sizeof(int)); cudaMemset(d, 0, 64 * sizeof(int));
  cudaStream_t s[16]; for (int i = 0; i < N; i++) cudaStreamCreate(&s[i]);
  cudaDeviceSynchronize();
  cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
  cudaEventRecord(a);
  for (int i = 0; i < N; i++) spin<<<1, 32, 0, s[i]>>>(cyc, d + i);
  cudaDeviceSynchronize();
  cudaEventRecord(b); cudaEventSynchronize(b);
  float t; cudaEventElapsedTime(&t, a, b);
  int h[64]; cudaMemcpy(h, d, sizeof h, cudaMemcpyDeviceToHost);
  int sum = 0; for (int i = 0; i < N; i++) sum += h[i];
  printf("streams=%d kernel_ms=%d elapsed_ms=%.1f checksum=%d\n", N, ms, t, sum);
  return 0;
}
