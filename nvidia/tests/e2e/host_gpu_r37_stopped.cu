// Round 37 part I (patch 0203, docs/coldrun-r37.md): a program the engine stops in the middle (run_host_gpu_r37_stopped_stub.sh; or by hand on a card, with a host-memory
// reserve). STOP_LAUNCHES (200) launches, each writing the next part of an allocation of STOP_MIB (64) MiB. What it does is in the environment: the router knows a program by its command line.
//   STOP_MODE=fault    launch 120 of them writes to an address nothing is mapped at
//   STOP_MODE=recover  after an error it frees the allocation, takes one of 1 MiB and does three times as many launches there (a program that catches out-of-memory)
// Status: 0 done, 3 stopped by an error.
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <cuda_runtime.h>

__global__ void step(unsigned* a, size_t from, size_t n, unsigned k) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) a[from + i] = static_cast<unsigned>(i) * 2654435761u + k;
}

static cudaError_t run(unsigned* a, size_t words, int launches, int bad) {
  const size_t part = words / launches;
  for (int k = 0; k < launches; ++k) {
    step<<<16, 256>>>(k == bad ? reinterpret_cast<unsigned*>(size_t{0x10}) : a, part * k, part, k);
    if (const cudaError_t e = cudaGetLastError()) return e;
    if (const cudaError_t e = cudaDeviceSynchronize()) return e;
  }
  return cudaSuccess;
}

int main() {
  const char* mode = getenv("STOP_MODE");
  const char* mib = getenv("STOP_MIB");
  const char* count = getenv("STOP_LAUNCHES");
  const int launches = count ? atoi(count) : 200;
  size_t bytes = (mib ? strtoull(mib, nullptr, 10) : 64ull) << 20;
  unsigned* a = nullptr;
  if (cudaMalloc(&a, bytes)) return 2;
  cudaError_t e = run(a, bytes / 4, launches, mode && !strcmp(mode, "fault") ? 120 : -1);
  if (e && mode && !strcmp(mode, "recover")) {
    printf("caught %s\n", cudaGetErrorName(e));
    cudaFree(a);
    bytes = 1 << 20;
    if (cudaMalloc(&a, bytes)) return 2;
    e = run(a, bytes / 4, 3 * launches, -1);
  }
  if (e) {
    printf("stopped by %s\n", cudaGetErrorName(e));
    return 3;
  }
  unsigned last = 0;
  if (cudaMemcpy(&last, a, sizeof last, cudaMemcpyDeviceToHost)) return 2;
  printf("done %u\n", last);
  return 0;
}
