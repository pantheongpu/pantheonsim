// Round 38 part H (patch 0225, docs/pttrain-r38.md), run by run_host_gpu_r38_sibling_stub.sh: kernels that PyTorch compiles for a range of architectures only, by the names and
// with the shape of PyTorch's own, each writing its index plus one. In an image outside its range a kernel is a stub that names itself in an assert or a message.
//   vec8   vectorized_elementwise_kernel<8, ..., false>: sm_90 and sm_10x; width 4 is for every card
//   vec8w  the form with 128 bytes a thread: no sibling
//   attn   fmha_cutlassF_f32_aligned_64x64_rf_sm75, launched with PyTorch's shared memory for it: sm_75 to sm_79; its sibling is the _sm80 one
//   attnx  the same with another amount of shared memory: no sibling is known
// Built with -DEVEN, a program of its own (one message per image, both as long, so the two builds lay their strings out alike):
//   even   a kernel for sm_75 to sm_79, with no sibling
#include <array>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <cuda_runtime.h>
#ifndef ATTN_ASKED
#define ATTN_ASKED 1024
#endif
#if defined(__CUDA_ARCH__)
#define ARCH (__CUDA_ARCH__ / 10)
#else
#define ARCH 0
#endif
#ifdef EVEN
constexpr int kEven = 128 * 16;
__global__ void even_a(unsigned* out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
#if ARCH >= 75 && ARCH < 80
  if (i < n) out[i] = i + 1;
#else
  if (i < n) printf("FATAL: kernel `even_a` is for sm75-sm79, but was built for sm%d\n", ARCH);
#endif
}
__global__ void even_b(unsigned* out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
#if ARCH >= 80 && ARCH < 90
  if (i < n) out[i] = i + 1;
#else
  if (i < n) printf("FATAL: kernel `even_b` is for sm80-sm89, but was built for sm%d\n", ARCH);
#endif
}
int main() {
  unsigned* d;
  static unsigned h[kEven];
  if (cudaMalloc(&d, sizeof h) || cudaMemset(d, 0, sizeof h)) return 1;
  for (int k = 0; k < 4; ++k) even_a<<<kEven / 128, 128>>>(d, kEven);
  if (cudaMemcpy(h, d, sizeof h, cudaMemcpyDeviceToHost) || cudaFree(d)) return 1;
  int bad = 0;
  for (int i = 0; i < kEven; ++i) bad += h[i] != unsigned(i + 1);
  std::printf("even wrong=%d\n", bad);
  return 0;
}
#else
namespace at { namespace native {
template <class T> struct FillFunctor { T v; };
template <int V, class F, class A, bool W = false> __global__ void vectorized_elementwise_kernel(int n, F f, A a) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (V == 8 && W && ARCH / 10 != 9 && ARCH / 10 != 10) assert(false && "Fatal! <8,...> with 128-byte-per-thread work size supports only sm_10x");
  else if (V == 8 && ARCH / 10 != 9 && ARCH / 10 != 10) assert(false && "Fatal! vectorized_elementwise_kernel<8,...> supports only sm_90 and sm_10x");
  else if (i < n) reinterpret_cast<unsigned*>(a[0])[i] = i + f.v;
}
} }
namespace cutlass { namespace arch { struct Sm75 {}; struct Sm80 {}; } }
namespace PyTorchMemEffAttention {
template <class T, class Arch, bool A, int Q, int K, int D, bool R, bool S> struct AttentionKernel { struct Params { unsigned* out; int n; }; };
}
template <class P> __device__ void attend(const P& p) {
  extern __shared__ unsigned s[];
  const int t = threadIdx.x, i = blockIdx.x * blockDim.x + t;
  s[t] = i + 1;
  __syncthreads();
  if (i < p.n) p.out[i] = s[t];
}
using P75 = PyTorchMemEffAttention::AttentionKernel<float, cutlass::arch::Sm75, true, 64, 64, 64, true, true>::Params;
using P80 = PyTorchMemEffAttention::AttentionKernel<float, cutlass::arch::Sm80, true, 64, 64, 64, true, true>::Params;
__global__ __launch_bounds__(128) void fmha_cutlassF_f32_aligned_64x64_rf_sm75(P75 p) {
#if ARCH >= 75 && ARCH < 80
  attend(p);
#else
  printf("FATAL: kernel `fmha_cutlassF_f32_aligned_64x64_rf_sm75` is for sm75-sm79, but was built for sm%d\n", ARCH);
#endif
}
__global__ __launch_bounds__(128) void fmha_cutlassF_f32_aligned_64x64_rf_sm80(P80 p) {
#if ARCH >= 80
  attend(p);
#else
  printf("FATAL: kernel `fmha_cutlassF_f32_aligned_64x64_rf_sm80` is for sm80-sm121, but was built for sm%d\n", ARCH);
#endif
}
int main(int argc, char** argv) {
  using A = std::array<char*, 1>;
  using F = at::native::FillFunctor<unsigned>;
  const int n = 128 * 16;
  const char* m = argc > 1 ? argv[1] : "vec8";
  unsigned* d;
  if (cudaMalloc(&d, n * 4) || cudaMemset(d, 0, n * 4)) return 1;
  A a{reinterpret_cast<char*>(d)};
  for (int k = 0; k < 4; ++k) {
    if (!std::strcmp(m, "vec8")) at::native::vectorized_elementwise_kernel<8, F, A><<<n / 128, 128>>>(n, F{1}, a);
    else if (!std::strcmp(m, "vec8w")) at::native::vectorized_elementwise_kernel<8, F, A, true><<<n / 128, 128>>>(n, F{1}, a);
    else if (!std::strcmp(m, "never")) at::native::vectorized_elementwise_kernel<4, F, A><<<n / 128, 128>>>(n, F{1}, a), fmha_cutlassF_f32_aligned_64x64_rf_sm80<<<n / 128, 128, 1024>>>({d, n});
    else fmha_cutlassF_f32_aligned_64x64_rf_sm75<<<n / 128, 128, std::strcmp(m, "attn") ? ATTN_ASKED + 256 : ATTN_ASKED>>>({d, n});
  }
  static unsigned h[128 * 16];
  if (cudaMemcpy(h, d, sizeof h, cudaMemcpyDeviceToHost) || cudaFree(d)) return 1;
  int bad = 0;
  for (int i = 0; i < n; ++i) bad += h[i] != unsigned(i + 1);
  std::printf("%s wrong=%d\n", m, bad);
  return 0;
}
#endif
