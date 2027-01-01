// A program that keeps its working memory in a VMM pool the way ggml's CUDA backend does (reserve address space, map 2 MiB granules into it as the pool grows,
// grant access), and runs integer kernels over it, so that the output is exact in every mode. `n` ints (default 8 Mi) in the pool, `reps` rounds (default 40).
// docs/perf-design/12-host-gpu-turbo.md section 25. Build: nvcc -arch=sm_86 -cudart shared vmm_pool.cu -lcuda
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { std::printf("FAIL %s -> %d\n", #x, static_cast<int>(r_)); return 1; } } while (0)

__global__ void step(unsigned* p, unsigned n, unsigned k) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  unsigned v = p[i] + i * 2654435761u + k;
  for (int j = 0; j < 64; ++j) v = v * 1664525u + 1013904223u;
  p[i] = v;
}
__global__ void fold(const unsigned* p, unsigned n, unsigned long long* out) {
  unsigned long long s = 0;
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) s += p[i];
  atomicAdd(out, s);
}

int main(int argc, char** argv) {
  const unsigned n = argc > 1 ? static_cast<unsigned>(std::atoll(argv[1])) : (8u << 20);
  const int reps = argc > 2 ? std::atoi(argv[2]) : 40;
  const size_t G = 2u << 20, bytes = (static_cast<size_t>(n) * 4 + G - 1) / G * G;
  cudaFree(0);
  CUmemAllocationProp prop = {};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = 0;
  CUdeviceptr va = 0;
  CK(cuMemAddressReserve(&va, 16ull << 30, 0, 0, 0));   // (ggml reserves 32 GiB)
  CUmemAccessDesc rw = {};
  rw.location = prop.location;
  rw.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  for (size_t off = 0; off < bytes; off += G) {   // the pool grows a granule at a time
    CUmemGenericAllocationHandle h;
    CK(cuMemCreate(&h, G, &prop, 0));
    CK(cuMemMap(va + off, G, 0, h, 0));
    CK(cuMemSetAccess(va + off, G, &rw, 1));
  }
  unsigned* p = reinterpret_cast<unsigned*>(va);
  cudaMemset(p, 0, bytes);
  unsigned long long* sum = nullptr;
  cudaMalloc(&sum, 8);
  const unsigned blocks = (n + 255) / 256;
  unsigned long long total = 0;
  for (int r = 0; r < reps; ++r) {
    step<<<blocks, 256>>>(p, n, static_cast<unsigned>(r));
    cudaMemset(sum, 0, 8);
    fold<<<256, 256>>>(p, n, sum);
    unsigned long long h = 0;
    cudaMemcpy(&h, sum, 8, cudaMemcpyDeviceToHost);   // the host reads between launches, as a framework does
    total += h;
  }
  std::vector<unsigned> head(8);
  cudaMemcpy(head.data(), p, 32, cudaMemcpyDeviceToHost);
  std::printf("total=%llu head=%u %u %u %u\n", total, head[0], head[1], head[2], head[3]);
  return 0;
}
