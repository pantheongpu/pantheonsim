// Round 39 part G (patches 0247, 0252 and 0254, docs/route-r39.md), for run_host_gpu_r39_firstrun_stub.sh: a first run of a few long launches under the size floor.
//   host_gpu_r39_firstrun [launches] [turns] [the host's own milliseconds between launches]
// 256 threads with a loop whose length the code does not say. The kernel leaves the memory as it found it (a rotation by a multiple of 32 bits), so the answer is the
// same whether the simulator ran it or a stand-in card that computes nothing.
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
__global__ void spin(unsigned* p, int turns) {
  unsigned u = p[threadIdx.x];
  for (int k = 0; k < turns; ++k) u = (u << 1) | (u >> 31);
  p[threadIdx.x] = u;
}
int main(int argc, char** argv) {
  const int launches = argc > 1 ? std::atoi(argv[1]) : 20, turns = argc > 2 ? std::atoi(argv[2]) : 1 << 20, host = argc > 3 ? std::atoi(argv[3]) : 0;
  unsigned* d = nullptr;
  unsigned h[256], back[256];
  for (unsigned i = 0; i < 256; ++i) h[i] = i * 2654435761u;
  int errors = cudaMalloc(&d, sizeof h) != cudaSuccess;
  errors += cudaMemcpy(d, h, sizeof h, cudaMemcpyHostToDevice) != cudaSuccess;
  for (int i = 0; i < launches; ++i) {
    spin<<<1, 256>>>(d, turns);
    errors += cudaDeviceSynchronize() != cudaSuccess;
    for (const auto t = std::chrono::steady_clock::now(); std::chrono::steady_clock::now() - t < std::chrono::milliseconds(host);) {}
  }
  errors += cudaMemcpy(back, d, sizeof h, cudaMemcpyDeviceToHost) != cudaSuccess;
  for (int i = 0; i < 256; ++i) errors += back[i] != h[i];
  std::printf("errors %d\n", errors);
  return errors != 0;
}
