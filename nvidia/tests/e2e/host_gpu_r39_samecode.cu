// Round 39 part c (patch 0253): two kernels of one module, so that FIRSTFWD cuts it; one makes an mbarrier (SYNCS), a form BIGCARD admits only on the simulator's own image
// (run_host_gpu_r39_samecode_stub.sh). SAMECODE_SYNCS: with it (sm_90 and newer; an elect.sync of a whole warp is folded away for sm_120).
#include <cstdio>
#include <vector>

constexpr int kN = 1 << 16;

__global__ void mix(unsigned* p) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x, one = 1;
#ifdef SAMECODE_SYNCS
  __shared__ unsigned long long bar;   // (SYNCS.EXCH.64 and SYNCS.CCTL.IV: an mbarrier of the block, made and given up)
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "l"(&bar) : "memory");
    asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "l"(&bar) : "memory");
  }
  __syncthreads();
#endif
  unsigned v = p[i];
  for (int k = 0; k < 64; ++k) v = v * 1664525u + 1013904223u + one;
  p[i] = v;
}
__global__ void add(unsigned* p, unsigned c) { p[blockIdx.x * blockDim.x + threadIdx.x] += c; }

int main() {
  unsigned* p;
  cudaMalloc(&p, kN * sizeof *p);
  cudaMemset(p, 0, kN * sizeof *p);
  for (int i = 0; i < 4; ++i) {
    mix<<<kN / 256, 256>>>(p);
    add<<<kN / 256, 256>>>(p, i);
  }
  std::vector<unsigned> h(kN);
  cudaMemcpy(h.data(), p, kN * sizeof *p, cudaMemcpyDeviceToHost);
  unsigned s = 0;
  for (unsigned v : h) s = s * 31 + v;
  std::printf("sum=%08x error=%d\n", s, static_cast<int>(cudaGetLastError()));
  return cudaPeekAtLastError() != cudaSuccess;
}
