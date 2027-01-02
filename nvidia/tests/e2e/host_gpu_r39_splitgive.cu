// Round 39 part b (patch 0242, docs/splitgive-r39.md): host_gpu_r38_split.cu with a second kernel, `held`, which the run keeps from the card (VGPU_HOST_GPU_SIM_NAMES=held: what a kernel the
// card cannot take does), launched after every launch of `bump`: the memory changes sides twice a pair. Both add 1 to the first four ints at an address (what the stand-in driver's
// STUB_CARD_BUMP computes, run_host_gpu_r39_splitgive_stub.sh). GIVE_PAIRS (120) pairs over one allocation of 512 MiB; prints a hash of all of it.
// GIVE_GROW=<MiB>: two thirds of the way it allocates as much more (the program outgrows the card after the router's first checkpoint, at 64 launches).
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuda_runtime.h>

__global__ void bump(int* p) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < 4) p[i] += 1;
}
__global__ void held(int* p) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < 4) p[i] += 1;
}

int main() {
  const char* n = getenv("GIVE_PAIRS");
  const int pairs = n ? atoi(n) : 120;
  const size_t bytes = 512ull << 20, words = bytes / 8;
  std::vector<uint64_t> h(words);
  for (size_t i = 0; i < words; ++i) h[i] = i * 0x9E3779B97F4A7C15ull;
  char* a = nullptr;
  if (cudaMalloc(&a, bytes) || cudaMemcpy(a, h.data(), bytes, cudaMemcpyHostToDevice)) return 2;
  const size_t from = bytes / 8 * 7, step = bytes / 8 / 16;
  const char* grow = getenv("GIVE_GROW");
  char* more = nullptr;
  for (int k = 0; k < pairs; ++k) {
    if (grow && k == pairs * 2 / 3 && cudaMalloc(&more, strtoull(grow, nullptr, 10) << 20)) return 2;
    bump<<<1024, 256>>>(reinterpret_cast<int*>(a + from + step * (k % 16)));
    held<<<1024, 256>>>(reinterpret_cast<int*>(a + from + step * ((k + 5) % 16)));
    if (cudaGetLastError() || cudaDeviceSynchronize()) return 3;
  }
  if (cudaMemcpy(h.data(), a, bytes, cudaMemcpyDeviceToHost)) return 2;
  uint64_t x = 0;
  for (size_t i = 0; i < words; ++i) x = (x ^ h[i]) * 0x100000001B3ull;
  printf("hash %016llx\n", static_cast<unsigned long long>(x));
  return 0;
}
