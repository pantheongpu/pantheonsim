// Turbo mode with launches that alternate between the card and the simulator while much memory is live (docs/perf-design/12-host-gpu-turbo.md section 29,
// nvidia/tests/e2e/run_host_gpu_alt_stub.sh). `bump` adds 1 to four ints; `bump2` does the same through an MUFU instruction (the script keeps it in the simulator with
// VGPU_HOST_GPU_TURBO_OFF=mufu). The stand-in card "computes" `bump` for any kernel it is sent (STUB_CARD_BUMP=1: +1 on the first four ints of the first pointer), so the
// program prints the same lines whether a launch ran on the card or in the simulator, and memory the mode did not send, or did not bring back, changes them.
//   argv[1] = live MiB held next to the four ints (a buffer the program fills with a pattern first), argv[2] = rounds of (bump, bump2).
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

__global__ void bump(int* p, int n) {
  const int i = threadIdx.x;
  if (i < n) p[i] += 1;
}
__global__ void bump2(int* p, int n, float zero) {
  const int i = threadIdx.x;
  if (i < n) p[i] += static_cast<int>(__expf(zero) + 0.25f);   // exp(0) = 1
}

int main(int argc, char** argv) {
  const size_t mib = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 80;
  const int rounds = argc > 2 ? std::atoi(argv[2]) : 12;
  cudaFree(0);
  int* d = nullptr;
  int* big = nullptr;
  cudaMalloc(&d, 1 << 20);
  cudaMalloc(&big, mib << 20);
  const int h[4] = {10, 20, 30, 40};
  cudaMemcpy(d, h, sizeof h, cudaMemcpyHostToDevice);
  std::vector<int> pat(1 << 18);
  for (size_t i = 0; i < pat.size(); ++i) pat[i] = static_cast<int>(i * 7 + 3);
  for (size_t off = 0; off < (mib << 20); off += pat.size() * sizeof(int))
    cudaMemcpy(reinterpret_cast<char*>(big) + off, pat.data(), pat.size() * sizeof(int) < (mib << 20) - off ? pat.size() * sizeof(int) : (mib << 20) - off, cudaMemcpyHostToDevice);
  for (int r = 0; r < rounds; ++r) {
    bump<<<1, 32>>>(d, 4);
    bump2<<<1, 32>>>(d, 4, 0.0f);
  }
  int o[4] = {}, b[4] = {};
  cudaDeviceSynchronize();
  cudaMemcpy(o, d, sizeof o, cudaMemcpyDeviceToHost);
  cudaMemcpy(b, big, sizeof b, cudaMemcpyDeviceToHost);
  std::printf("small: %d %d %d %d\nbig head: %d %d %d %d\n", o[0], o[1], o[2], o[3], b[0], b[1], b[2], b[3]);
  return 0;
}
