// Decoder probe: two packed-half min or max operations in a row, which ptxas makes one VHMNMX of from sm_90 (f16x2 and bf16x2,
// .NAN, |x|, -x, an immediate pair, and the swizzled halves of a reduction over a vector, the shape a Triton FP8 matmul kernel
// compiled for sm_90 has). Before sm_90, two HMNMX2. sm_80 and later.
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#define CHAIN2(name, op)                                                                \
  __global__ void name(const unsigned* a, unsigned* o) {                               \
    const int i = threadIdx.x;                                                          \
    unsigned t, r;                                                                      \
    asm volatile(op " %0, %1, %2;" : "=r"(t) : "r"(a[i]), "r"(a[i + 32]));             \
    asm volatile(op " %0, %1, %2;" : "=r"(r) : "r"(t), "r"(a[i + 64]));                \
    o[i] = r;                                                                           \
  }
CHAIN2(k_max_f16x2, "max.f16x2")
CHAIN2(k_min_NaN_f16x2, "min.NaN.f16x2")
CHAIN2(k_max_bf16x2, "max.bf16x2")
CHAIN2(k_min_NaN_bf16x2, "min.NaN.bf16x2")

__global__ void k_abs(const __half2* a, const __nv_bfloat162* b, __half2* o, __nv_bfloat162* p) {
  const int i = threadIdx.x;
  o[i] = __hmax2(__hmax2(__habs2(a[i]), __habs2(a[i + 32])), __habs2(a[i + 64]));
  p[i] = __hmin2(__hmin2(b[i], __hneg2(b[i + 32])), b[i + 64]);
}

__global__ void k_imm(const unsigned* a, unsigned* o) {
  const int i = threadIdx.x;
  unsigned t, r;
  asm volatile("max.f16x2 %0, %1, %2;" : "=r"(t) : "r"(a[i]), "r"(0xB8004200u));
  asm volatile("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(t), "r"(a[i + 32]));
  o[i] = r;
}

// A reduction over a vector of halves: |x| of each, then the largest.
__global__ void k_reduce(const __nv_bfloat16* b, const __half* h, float* o, int n) {
  __nv_bfloat16 mb = __habs(b[threadIdx.x]);
  __half mh = __habs(h[threadIdx.x]);
  for (int j = 1; j < n; ++j) {
    mb = __hmax(mb, __habs(b[threadIdx.x + 32 * j]));
    mh = __hmax(mh, __habs(h[threadIdx.x + 32 * j]));
  }
  o[threadIdx.x] = __bfloat162float(mb) + __half2float(mh);
}
