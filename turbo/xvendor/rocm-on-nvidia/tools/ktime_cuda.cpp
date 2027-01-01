// LD_PRELOAD interposer for CUDA runtime programs (built -cudart shared): sums the GPU time of every <<<>>> launch with events, like HIP_SHIM_KTIME.
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <cstdio>
static double g_ms = 0; static long g_n = 0;
struct P { ~P() { fprintf(stderr, "KTIME_MS=%.4f LAUNCHES=%ld\n", g_ms, g_n); } } g_p;
extern "C" cudaError_t cudaLaunchKernel(const void* f, dim3 g, dim3 b, void** a, size_t sh, cudaStream_t s) {
  typedef cudaError_t (*fn_t)(const void*, dim3, dim3, void**, size_t, cudaStream_t);
  static fn_t real = (fn_t)dlsym(RTLD_NEXT, "cudaLaunchKernel"); static cudaEvent_t e0 = nullptr, e1 = nullptr;
  if (!e0) { cudaEventCreate(&e0); cudaEventCreate(&e1); }
  cudaEventRecord(e0, s); cudaError_t r = real(f, g, b, a, sh, s); cudaEventRecord(e1, s); cudaEventSynchronize(e1);
  float ms = 0; if (cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess) { g_ms += ms; g_n++; } return r;
}
// CUDA 13 compiles <<<>>> to __cudaLaunchKernel(cudaKernel_t, ...)
extern "C" cudaError_t __cudaLaunchKernel(void* k, dim3 g, dim3 b, void** a, size_t sh, cudaStream_t s) {
  typedef cudaError_t (*fn_t)(void*, dim3, dim3, void**, size_t, cudaStream_t);
  static fn_t real = (fn_t)dlsym(RTLD_NEXT, "__cudaLaunchKernel"); static cudaEvent_t e0 = nullptr, e1 = nullptr;
  if (!e0) { cudaEventCreate(&e0); cudaEventCreate(&e1); }
  cudaEventRecord(e0, s); cudaError_t r = real(k, g, b, a, sh, s); cudaEventRecord(e1, s); cudaEventSynchronize(e1);
  float ms = 0; if (cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess) { g_ms += ms; g_n++; } return r;
}
