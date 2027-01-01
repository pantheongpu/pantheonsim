// Round 38 part B (patch 0218, docs/split-r38.md): one allocation of SPLIT_MIB (512) MiB, filled by the host, whose last eighth the launches use: each adds 1 to the first four ints
// at an address there (what the stand-in driver's STUB_CARD_BUMP computes, run_host_gpu_r38_split_stub.sh; the same by hand on a card). SPLIT_GROW=<MiB>: half way it allocates as much more. Prints a hash of all of it.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuda_runtime.h>

__global__ void bump(int* p) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < 4) p[i] += 1;
}

int main() {
  const char* mib = getenv("SPLIT_MIB");
  const size_t bytes = (mib ? strtoull(mib, nullptr, 10) : 512ull) << 20, words = bytes / 8;
  std::vector<uint64_t> h(words);
  for (size_t i = 0; i < words; ++i) h[i] = i * 0x9E3779B97F4A7C15ull;
  char* a = nullptr;
  if (cudaMalloc(&a, bytes) || cudaMemcpy(a, h.data(), bytes, cudaMemcpyHostToDevice)) return 2;
  const size_t from = bytes / 8 * 7, step = bytes / 8 / 16;
  const char* grow = getenv("SPLIT_GROW");
  char* more = nullptr;
  for (int k = 0; k < 96; ++k) {
    if (k == 48 && grow && cudaMalloc(&more, strtoull(grow, nullptr, 10) << 20)) return 2;
    bump<<<1024, 256>>>(reinterpret_cast<int*>(a + from + step * (k % 16)));
    if (cudaGetLastError() || cudaDeviceSynchronize()) return 3;
  }
  if (cudaMemcpy(h.data(), a, bytes, cudaMemcpyDeviceToHost)) return 2;
  uint64_t x = 0;
  for (size_t i = 0; i < words; ++i) x = (x ^ h[i]) * 0x100000001B3ull;
  printf("hash %016llx\n", static_cast<unsigned long long>(x));
  return 0;
}
