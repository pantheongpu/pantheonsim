// Round 38 part D (patch 0220, docs/ptdecode-r38.md): small reads behind launches, as PyTorch's item() makes them: cudaMemcpyAsync into pageable memory, then cudaStreamSynchronize.
//   host_gpu_r38_readq [rounds] [check: 1 on a card]
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
__global__ void add(unsigned* p, unsigned a) { p[blockIdx.x * blockDim.x + threadIdx.x] += a; }
int main(int argc, char** argv) {
  const int rounds = argc > 1 ? std::atoi(argv[1]) : 200, check = argc > 2 && std::atoi(argv[2]);
  constexpr int n = 64 * 1024;   // (four 64 KiB chunks)
  std::vector<unsigned> h(n);
  for (int i = 0; i < n; ++i) h[i] = i * 2654435761u;
  unsigned* d = nullptr;
  unsigned sum = 0, wrong = 0;
  int errors = 0;
  cudaMalloc(&d, n * 4);
  cudaMemcpy(d, h.data(), n * 4, cudaMemcpyHostToDevice);
  const std::vector<unsigned> first = h;
  for (int r = 0; r < rounds; ++r) {
    for (int l = 0; l < 1 + r % 5; ++l) {
      add<<<n / 256, 256>>>(d, r + l);
      for (unsigned& x : h) x += r + l;
    }
    for (int k = 0; k < 1 + r % 7; ++k) {   // (more reads of one chunk than the card answers one by one)
      unsigned v[5] = {};
      const int at = (r * 7919 + k * (r % 2 ? 1 : 16384)) % (n - 4), words = 1 + (r + k) % 4;
      errors += cudaMemcpyAsync(v, d + at, words * 4, cudaMemcpyDeviceToHost, 0) != cudaSuccess;
      errors += cudaStreamSynchronize(0) != cudaSuccess;
      for (int i = 0; i < words; ++i) {
        sum = sum * 31 + v[i];
        wrong += v[i] != (check ? h[at + i] : first[at + i]);   // (the stand-in card's launches compute nothing)
      }
      wrong += v[words] != 0;   // (nothing past the bytes asked for)
    }
    if (r % 50 == 49) {   // the program writes where it then reads
      cudaMemcpy(d + r, &r, 4, cudaMemcpyHostToDevice);
      unsigned v = 0;
      cudaMemcpy(&v, d + r, 4, cudaMemcpyDeviceToHost);
      wrong += v != unsigned(r);
      h[r] = r;
      const_cast<unsigned&>(first[r]) = r;
    }
  }
  std::vector<unsigned> all(n);
  errors += cudaMemcpy(all.data(), d, n * 4, cudaMemcpyDeviceToHost) != cudaSuccess;
  for (int i = 0; i < n; ++i) wrong += all[i] != (check ? h[i] : first[i]);
  std::printf("sum %08x wrong %u errors %d last %d\n", sum, wrong, errors, int(cudaGetLastError()));
  cudaFree(d);
  return wrong || errors;
}
