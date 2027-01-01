// %smid, %nsmid, %clock, %clock64, %globaltimer: nondeterministic on the card too, so the test prints invariants only (they are byte-compared).
#include <cstdio>
#include <cstdint>
#include <cuda_runtime.h>
__global__ void k(unsigned* ok, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  unsigned smid, nsmid, c0, c1; unsigned long long g0, g1, cc0, cc1;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(smid)); asm volatile("mov.u32 %0, %%nsmid;" : "=r"(nsmid));
  asm volatile("mov.u32 %0, %%clock;" : "=r"(c0)); asm volatile("mov.u64 %0, %%clock64;" : "=l"(cc0)); asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g0));
  unsigned long long t = cc0; while (clock64() - t < 20000) { }                               // spin some cycles
  asm volatile("mov.u32 %0, %%clock;" : "=r"(c1)); asm volatile("mov.u64 %0, %%clock64;" : "=l"(cc1)); asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g1));
  unsigned lo, hi; asm volatile("mov.u32 %0, %%globaltimer_lo;" : "=r"(lo)); asm volatile("mov.u32 %0, %%globaltimer_hi;" : "=r"(hi));
  unsigned f = 0;
  f |= (smid < nsmid) << 0; f |= (nsmid > 0) << 1; f |= ((c1 - c0) > 1000) << 2; f |= ((cc1 - cc0) > 1000 && (cc1 - cc0) < 100000000ull) << 3;
  f |= (g1 > g0) << 4; f |= ((g1 - g0) < 1000000000ull) << 5; f |= (((unsigned long long)hi << 32 | lo) >= g0) << 6; f |= (g0 > 1000000ull) << 7;
  ok[i] = f;
}
int main() {
  const int n = 4096; unsigned *d, h[n]; cudaMalloc(&d, n * 4); k<<<n / 128, 128>>>(d, n); cudaError_t e = cudaDeviceSynchronize();
  cudaMemcpy(h, d, n * 4, cudaMemcpyDeviceToHost); unsigned all = 0xffu, any = 0; for (int i = 0; i < n; i++) { all &= h[i]; any |= h[i]; }
  printf("err=%d all-lanes-invariants=0x%02x any=0x%02x\n", (int)e, all, any); return 0;
}
