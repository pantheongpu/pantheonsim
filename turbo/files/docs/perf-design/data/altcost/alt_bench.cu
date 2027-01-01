// A program that alternates between a kernel the card can run and one the simulator keeps (section 29): `card_k` is integer arithmetic, `sim_k` goes through MUFU
// (VGPU_HOST_GPU_TURBO_OFF=mufu keeps it in the simulator). Both read the first 4 KiB of `live`, a buffer of argv[1] MiB the program filled first and never writes again
// (read-only live memory), and update a small array `d`. argv[2] = rounds of (card_k, sim_k). Prints a checksum of `d`.
#include <cuda_runtime.h>
#include <cstdio>
#include <algorithm>
#include <cstdlib>
#include <vector>

__global__ void card_k(int* d, const int* live, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) d[i] = d[i] * 3 + live[i & 1023] + 1;
}
__global__ void sim_k(int* d, const int* live, int n, float zero) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) d[i] = d[i] + live[(i + 7) & 1023] + static_cast<int>(__expf(zero) + 0.25f);   // exp(0) = 1
}

int main(int argc, char** argv) {
  const size_t mib = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 64;
  const int rounds = argc > 2 ? std::atoi(argv[2]) : 100;
  const int n = 4096;
  cudaFree(0);
  int *d = nullptr, *live = nullptr;
  cudaMalloc(&d, n * sizeof(int));
  cudaMalloc(&live, mib << 20);
  std::vector<int> pat(1 << 18);
  for (size_t i = 0; i < pat.size(); ++i) pat[i] = static_cast<int>(i * 7 + 3);
  for (size_t off = 0; off < (mib << 20); off += pat.size() * sizeof(int)) {
    const size_t len = std::min(pat.size() * sizeof(int), (mib << 20) - off);
    cudaMemcpy(reinterpret_cast<char*>(live) + off, pat.data(), len, cudaMemcpyHostToDevice);
  }
  cudaMemset(d, 0, n * sizeof(int));
  for (int r = 0; r < rounds; ++r) {
    card_k<<<16, 256>>>(d, live, n);
    sim_k<<<16, 256>>>(d, live, n, 0.0f);
  }
  std::vector<int> h(n);
  cudaDeviceSynchronize();
  cudaMemcpy(h.data(), d, n * sizeof(int), cudaMemcpyDeviceToHost);
  unsigned long long sum = 0;
  for (int v : h) sum = sum * 1000003ull + static_cast<unsigned>(v);
  std::printf("checksum %llu\n", sum);
  return 0;
}
