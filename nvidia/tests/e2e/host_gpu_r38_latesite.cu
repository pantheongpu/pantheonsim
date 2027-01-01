// Round 38 part D (patch 0220, docs/ptdecode-r38.md): a program that opens its data file after its first launch, as a model loader does.
//   host_gpu_r38_latesite <data file, or -> [launches] [every: one launch in so many is of a kernel VGPU_HOST_GPU_ATOMICS=0 keeps off the card]
#include <cuda_runtime.h>
#include <fcntl.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
__global__ void step(unsigned* p, unsigned a) { p[blockIdx.x * blockDim.x + threadIdx.x] += a; }
__global__ void refused(unsigned* p, unsigned a) { atomicCAS(p + blockIdx.x * blockDim.x + threadIdx.x, a, a + 1); }
int main(int argc, char** argv) {
  const int launches = argc > 2 ? std::atoi(argv[2]) : 6000, every = argc > 3 ? std::atoi(argv[3]) : 0;
  const bool file = argc > 1 && std::strcmp(argv[1], "-") != 0;
  const int n = every ? 4 << 20 : 1 << 20;   // (the rule leaves the card for changes of side of 8 MiB or more)
  unsigned* d = nullptr;
  int errors = cudaMalloc(&d, n * 4) != cudaSuccess;
  errors += cudaMemset(d, 0, n * 4) != cudaSuccess;
  step<<<n / 256, 256>>>(d, 1);
  const int fd = file ? open(argv[1], O_RDONLY) : -1;
  for (int i = 0; i < launches; ++i) {
    if (every && i % every == every - 1) refused<<<n / 256, 256>>>(d, i);
    else step<<<n / 256, 256>>>(d, i);
  }
  errors += cudaDeviceSynchronize() != cudaSuccess;
  std::printf("errors %d file %d\n", errors, fd >= 0);
  cudaFree(d);
  return errors || (file && fd < 0);
}
