// Round 37 part D (patch 0199, docs/torchfirst-a10g-r37.md), run by run_host_gpu_r37_archtile_stub.sh: built for two architectures, one kernel a mode.
//   plain   the same source for both: may run on a card of the other architecture
//   thrustarg  the same, with a thrust type in its name
//   cub     in the namespace cub: its tile is a constant of the image's architecture and nothing in the image's tables shows it
//   cubinit  cub's compact init by its name, which takes no policy: may run
//   bounds  __launch_bounds__ by architecture
//   shared  a static shared array by architecture
// The host passes the tile of the architecture the runtime reports (cudaFuncGetAttributes), as cub does. Every kernel writes each element's index plus one.
#include <cstdio>
#include <cstring>
#include <cuda_runtime.h>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 860
#define TILE 8
#else
#define TILE 4
#endif
namespace thrust { template <class T> struct tag { T v; }; }
namespace cub { namespace detail {
template <class T> __global__ void SweepKernel(T* d) { for (int i = 0; i < TILE; ++i) d[(blockIdx.x * blockDim.x + threadIdx.x) * TILE + i] = (blockIdx.x * blockDim.x + threadIdx.x) * TILE + i + 1; }
} }
namespace cub { namespace detail { namespace scan {
template <class T> __global__ void DeviceCompactInitKernel(T* d) { int i = blockIdx.x * blockDim.x + threadIdx.x; d[i] = i + 1; }
} } }
__global__ void plain(int* d) { int i = blockIdx.x * blockDim.x + threadIdx.x; d[i] = i + 1; }
template <class T> __global__ void thrustarg(int* d) { int i = blockIdx.x * blockDim.x + threadIdx.x; d[i] = i + 1; }
__global__ __launch_bounds__(32 * TILE) void bounds(int* d) { int i = blockIdx.x * blockDim.x + threadIdx.x; d[i] = i + 1; }
__global__ void shared(int* d) {
  __shared__ int s[32 * TILE];
  int t = threadIdx.x, i = blockIdx.x * blockDim.x + t;
  s[t] = i + 1;
  __syncthreads();
  d[i] = s[t];
}
int main(int argc, char** argv) {
  const int n = 32 * 64;
  const char* m = argc > 1 ? argv[1] : "plain";
  int* d;
  cudaFuncAttributes a{};
  if (cudaMalloc(&d, n * sizeof(int)) || cudaMemset(d, 0, n * sizeof(int)) || cudaFuncGetAttributes(&a, plain)) return 1;
  const int tile = a.ptxVersion >= 86 ? 8 : 4;
  for (int k = 0; k < 4; ++k) {
    if (!std::strcmp(m, "cub")) cub::detail::SweepKernel<int><<<n / 32 / tile, 32>>>(d);
    else if (!std::strcmp(m, "cubinit")) cub::detail::scan::DeviceCompactInitKernel<int><<<n / 32, 32>>>(d);
    else if (!std::strcmp(m, "bounds")) bounds<<<n / 32, 32>>>(d);
    else if (!std::strcmp(m, "shared")) shared<<<n / 32, 32>>>(d);
    else if (!std::strcmp(m, "thrustarg")) thrustarg<thrust::tag<int>><<<n / 32, 32>>>(d);
    else plain<<<n / 32, 32>>>(d);
  }
  static int h[32 * 64];
  if (cudaMemcpy(h, d, sizeof h, cudaMemcpyDeviceToHost)) return 1;
  int bad = 0;
  for (int i = 0; i < n; ++i) bad += h[i] != i + 1;
  std::printf("%s arch=%d wrong=%d\n", m, a.ptxVersion, bad);
  return 0;
}
