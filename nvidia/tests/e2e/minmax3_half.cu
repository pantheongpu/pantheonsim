// Two packed-half min (or max) operations in a row, against an NVIDIA L4's bytes.
//
// From sm_90, ptxas makes one three-input instruction, VHMNMX, of two consecutive PTX min or max operations on f16x2 or
// bf16x2 values (and of the same chain on halves picked out of registers, which is what a Triton reduction such as
// tl.max(tl.abs(x)) over bf16 or f16 values compiles to: the swizzled .H0_H0 / .H1_H1 operands). Before sm_90 the same
// PTX is two HMNMX2 instructions. ptxas's rewrite keeps the PTX's meaning, so every architecture must print what the PTX
// means, and the card defines that: each form below runs over a spread of operands (zeros of both signs, infinities, quiet
// and signalling NaNs with payloads, subnormals, the largest finite values, ties) and a fixed pseudo-random set, and the
// FNV-1a hash of its results is compared with the hash an L4 (sm_89, driver 620.70.10, nvcc 13.5) gave for the same
// program on 2026-12-10. The L4 runs the two-instruction form; an H100 was not run, so VHMNMX is held to the PTX's
// meaning as the L4 computes it, not to a Hopper card's own output.
//
// Run by e2e_minmax3_half on sm_80 to sm_120, on the SASS (VHMNMX from sm_90) and on the PTX. Prints PASS on the last line.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

// ---- the forms ------------------------------------------------------------------------------------------------
// Each kernel computes o[i] from a[i], b[i] and c[i], 32-bit registers holding two halves.
#define CHAIN2(name, op)                                                                                     \
  __global__ void name(const unsigned* a, const unsigned* b, const unsigned* c, unsigned* o, int n) {      \
    const int i = blockIdx.x * blockDim.x + threadIdx.x;                                                    \
    if (i >= n) return;                                                                                     \
    unsigned t, r;                                                                                          \
    asm volatile(op " %0, %1, %2;" : "=r"(t) : "r"(a[i]), "r"(b[i]));                                       \
    asm volatile(op " %0, %1, %2;" : "=r"(r) : "r"(t), "r"(c[i]));                                          \
    o[i] = r;                                                                                               \
  }
CHAIN2(k_max_f16x2, "max.f16x2")
CHAIN2(k_min_f16x2, "min.f16x2")
CHAIN2(k_max_NaN_f16x2, "max.NaN.f16x2")
CHAIN2(k_min_NaN_f16x2, "min.NaN.f16x2")
CHAIN2(k_max_ftz_f16x2, "max.ftz.f16x2")
CHAIN2(k_min_ftz_NaN_f16x2, "min.ftz.NaN.f16x2")
CHAIN2(k_max_bf16x2, "max.bf16x2")
CHAIN2(k_min_bf16x2, "min.bf16x2")
CHAIN2(k_max_NaN_bf16x2, "max.NaN.bf16x2")
CHAIN2(k_min_NaN_bf16x2, "min.NaN.bf16x2")

// |a|, |b| and |c| first (abs.f16x2 / abs.bf16x2 fold into the operands' |.|).
#define CHAIN2_ABS(name, op, absop)                                                                          \
  __global__ void name(const unsigned* a, const unsigned* b, const unsigned* c, unsigned* o, int n) {      \
    const int i = blockIdx.x * blockDim.x + threadIdx.x;                                                    \
    if (i >= n) return;                                                                                     \
    unsigned x, y, z, t, r;                                                                                 \
    asm volatile(absop " %0, %1;" : "=r"(x) : "r"(a[i]));                                                   \
    asm volatile(absop " %0, %1;" : "=r"(y) : "r"(b[i]));                                                   \
    asm volatile(absop " %0, %1;" : "=r"(z) : "r"(c[i]));                                                   \
    asm volatile(op " %0, %1, %2;" : "=r"(t) : "r"(x), "r"(y));                                             \
    asm volatile(op " %0, %1, %2;" : "=r"(r) : "r"(t), "r"(z));                                             \
    o[i] = r;                                                                                               \
  }
CHAIN2_ABS(k_max_abs_f16x2, "max.f16x2", "abs.f16x2")
CHAIN2_ABS(k_max_abs_bf16x2, "max.bf16x2", "abs.bf16x2")

// A constant second operand (the immediate form): max(max(a, {3, -0.5}), c).
__global__ void k_max_imm_f16x2(const unsigned* a, const unsigned*, const unsigned* c, unsigned* o, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  unsigned t, r;
  asm volatile("max.f16x2 %0, %1, %2;" : "=r"(t) : "r"(a[i]), "r"(0xB8004200u));
  asm volatile("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(t), "r"(c[i]));
  o[i] = r;
}

// On single halves picked out of the registers: the shape of a reduction over a vector of halves (.H0_H0 / .H1_H1).
#define CHAIN_SCALAR(name, op, absop)                                                                        \
  __global__ void name(const unsigned* a, const unsigned* b, const unsigned* c, unsigned* o, int n) {      \
    const int i = blockIdx.x * blockDim.x + threadIdx.x;                                                    \
    if (i >= n) return;                                                                                     \
    unsigned short al = a[i], ah = a[i] >> 16, bl = b[i], ch = c[i] >> 16, t, u, r;                         \
    asm volatile(absop " %0, %1;" : "=h"(al) : "h"(al));                                                    \
    asm volatile(absop " %0, %1;" : "=h"(ah) : "h"(ah));                                                    \
    asm volatile(op " %0, %1, %2;" : "=h"(t) : "h"(al), "h"(ah));                                           \
    asm volatile(op " %0, %1, %2;" : "=h"(u) : "h"(t), "h"(bl));                                            \
    asm volatile(op " %0, %1, %2;" : "=h"(r) : "h"(u), "h"(ch));                                            \
    o[i] = r | static_cast<unsigned>(t) << 16;                                                              \
  }
CHAIN_SCALAR(k_max_abs_f16, "max.f16", "abs.f16")
CHAIN_SCALAR(k_max_abs_bf16, "max.bf16", "abs.bf16")
CHAIN_SCALAR(k_min_NaN_bf16, "min.NaN.bf16", "neg.bf16")

typedef void (*Kernel)(const unsigned*, const unsigned*, const unsigned*, unsigned*, int);
struct Form { const char* name; Kernel k; bool bf; uint64_t l4; };
// The L4's hashes (sm_89, driver 620.70.10, nvcc 13.5, 2026-12-10).
static const Form kForms[] = {
    {"max.f16x2", k_max_f16x2, false, 0x238f5a617305fc3bull},
    {"min.f16x2", k_min_f16x2, false, 0xe2c7ff5256a3fe4full},
    {"max.NaN.f16x2", k_max_NaN_f16x2, false, 0x4c9fbd96f3098ba7ull},
    {"min.NaN.f16x2", k_min_NaN_f16x2, false, 0x2c391b92231e4d24ull},
    {"max.ftz.f16x2", k_max_ftz_f16x2, false, 0xec0a30b98b17a720ull},
    {"min.ftz.NaN.f16x2", k_min_ftz_NaN_f16x2, false, 0xb8c3ab52f9131a8eull},
    {"max.bf16x2", k_max_bf16x2, true, 0x1b2890a83fd593bdull},
    {"min.bf16x2", k_min_bf16x2, true, 0x0bdfaf08cd922762ull},
    {"max.NaN.bf16x2", k_max_NaN_bf16x2, true, 0x55cb81a5db3c8819ull},
    {"min.NaN.bf16x2", k_min_NaN_bf16x2, true, 0x082b3548284dd0ccull},
    {"max.abs.f16x2", k_max_abs_f16x2, false, 0xc522a4889bc8c2cdull},
    {"max.abs.bf16x2", k_max_abs_bf16x2, true, 0xfc2d895d44b025d9ull},
    {"max.imm.f16x2", k_max_imm_f16x2, false, 0x8e920a5526122601ull},
    {"max.abs.f16 halves", k_max_abs_f16, false, 0x995efc7a55172c45ull},
    {"max.abs.bf16 halves", k_max_abs_bf16, true, 0xa4d9018cbacf21b3ull},
    {"min.NaN.neg.bf16 halves", k_min_NaN_bf16, true, 0x117493a5152f962dull},
};

// ---- operands ---------------------------------------------------------------------------------------------------
static std::vector<uint16_t> specials(bool bf) {
  // zero, 1, 2, largest finite, smallest normal, smallest and largest subnormal, infinity, a quiet NaN, a signalling NaN
  // with a payload, 1 + 3 ulp; each with both signs.
  const uint16_t f16[] = {0x0000, 0x3c00, 0x4000, 0x7bff, 0x0400, 0x0001, 0x03ff, 0x7c00, 0x7e00, 0x7d01, 0x3c03};
  const uint16_t b16[] = {0x0000, 0x3f80, 0x4000, 0x7f7f, 0x0080, 0x0001, 0x007f, 0x7f80, 0x7fc0, 0x7fa1, 0x3f83};
  std::vector<uint16_t> v;
  for (uint16_t x : bf ? b16 : f16) { v.push_back(x); v.push_back(x | 0x8000); }
  return v;
}

int main() {
  int failed = 0, run = 0;
  for (const Form& f : kForms) {
    const std::vector<uint16_t> s = specials(f.bf);
    const size_t ns = s.size();
    std::vector<unsigned> a, b, c;
    // Every triple of special values in the low halves, rotated triples in the high halves.
    for (size_t i = 0; i < ns; ++i)
      for (size_t j = 0; j < ns; ++j)
        for (size_t k = 0; k < ns; ++k) {
          a.push_back(s[i] | static_cast<unsigned>(s[(i + 5) % ns]) << 16);
          b.push_back(s[j] | static_cast<unsigned>(s[(j + 11) % ns]) << 16);
          c.push_back(s[k] | static_cast<unsigned>(s[(k + 3) % ns]) << 16);
        }
    // And random patterns.
    uint64_t x = 0x9e3779b97f4a7c15ull;
    const auto next = [&]() { x ^= x << 13; x ^= x >> 7; x ^= x << 17; return static_cast<unsigned>(x >> 16); };
    for (int i = 0; i < 16384; ++i) { a.push_back(next()); b.push_back(next()); c.push_back(next()); }
    const int n = static_cast<int>(a.size());
    unsigned *da, *db, *dc, *dout;
    cudaMalloc(&da, n * 4); cudaMalloc(&db, n * 4); cudaMalloc(&dc, n * 4); cudaMalloc(&dout, n * 4);
    cudaMemcpy(da, a.data(), n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(db, b.data(), n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dc, c.data(), n * 4, cudaMemcpyHostToDevice);
    cudaMemset(dout, 0, n * 4);
    f.k<<<(n + 255) / 256, 256>>>(da, db, dc, dout, n);
    const cudaError_t e = cudaDeviceSynchronize();
    std::vector<unsigned> out(n);
    cudaMemcpy(out.data(), dout, n * 4, cudaMemcpyDeviceToHost);
    cudaFree(da); cudaFree(db); cudaFree(dc); cudaFree(dout);
    if (e != cudaSuccess) {
      std::printf("FAIL %s: %s\n", f.name, cudaGetErrorString(e));
      ++failed;
      continue;
    }
    uint64_t h = 0xcbf29ce484222325ull;
    for (unsigned r : out) h = (h ^ r) * 0x100000001b3ull;
    ++run;
    if (h != f.l4) {
      std::printf("FAIL %s: hash 0x%016llxull, the L4 gave 0x%016llxull\n", f.name, static_cast<unsigned long long>(h),
                  static_cast<unsigned long long>(f.l4));
      ++failed;
    } else {
      std::printf("ok   %s\n", f.name);
    }
  }
  std::printf("%d forms run, %d failed\n", run, failed);
  std::printf(failed ? "FAIL\n" : "PASS\n");
  return failed != 0;
}
