// device printf: formats, argument kinds, several threads (output sorted by line on the host side of the comparison is not needed: one thread each),
// byte-compared with the A10G.
#include <cstdio>
#include <cuda_runtime.h>
__global__ void k(int a, long long b, double d, float f, unsigned u, char c) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    printf("hello from the device\n");
    printf("ints: %d %i %u %x %X %o|%5d|%-5d|%05d\n", a, -a, u, u, u, u, a, a, a);
    printf("wide: %lld %llu %ld\n", b, (unsigned long long)b, (long)b);
    printf("floats: %f %.3f %e %g %10.2f %a\n", d, d, d, d, d, d);
    printf("float arg %f and %.1f, char %c, pct %%\n", f, f * 2.0f, c);
    printf("mixed: %d %f %lld %d\n", 1, 2.5, 3LL, 4);
  }
}
__global__ void k2() { if (threadIdx.x == 5 && blockIdx.x == 1) printf("block %d thread %d value %f\n", blockIdx.x, threadIdx.x, 1.0 + threadIdx.x); }
int main() {
  printf("host line before\n");
  k<<<1, 32>>>(42, -1234567890123LL, 3.14159265358979, 2.5f, 3000000000u, 'Z');
  cudaDeviceSynchronize();
  printf("host line between\n");
  k2<<<2, 32>>>();
  cudaDeviceSynchronize();
  printf("host line after\n");
  return 0;
}
