// The Hopper rule's vector kernels (include/vgpu/exec/tc_ampere.hpp: mma_avx2_chunked_f and mma_avx512_chunked_f with the cut at 2^(top - 26) and
// chunks of 16, the f32 accumulator) and the tiles of the host product that uses them (nvidia/src/gemm_tensor_sum.hpp: product(), cuBLAS's FP16 and
// BF16 GemmEx on compute capability 9.0 and 12.0), against the general scalar form of the rule (mma_wide), bit for bit:
//   * the kernels called directly, on every tile shape they take, over random operands (f16 and bf16, wide and narrow exponent ranges) and
//     adversarial ones (zeros of both signs, f16 and float subnormals, infinities and NaNs, the largest finite values, powers of two, cancelling
//     pairs, any 32-bit pattern) with accumulators at, above and below the products' size, subnormal, zero, infinite and NaN. A call they decline
//     must have written nothing; on ordinary operands they must take it (or this test checks nothing);
//   * the chunk whose sixteen terms and accumulator pass 2^31 (the reason the scalar form's sums are 64 bits wide): each lane of a tile of them;
//   * tc86::mma with the Hopper rule (the dispatcher) at whatever SIMD level the process runs (ctest runs it again with VGPU_SIMD=avx2 and avx512);
//   * product() for both rules, every transpose, padded leading dimensions, shapes that are not multiples of the tiles, and cuBLAS's slices, against
//     each output's own chain made one element at a time by mma_wide.
// These replaced a scalar-only path that made simple-mode PyTorch prefill on the rtx5090 profile 12x to 33x slower (nvidia/docs/cublas.md); a speed-up
// must not move a bit.
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "gemm_tensor_sum.hpp"
#include "vgpu/exec/tc_ampere.hpp"
#include "vgpu/simd/fp16.hpp"
#include "vtest.hpp"

namespace {

namespace tc86 = vgpu::exec::tc86;
using vgpu::simd::f16_to_f32;

float f(uint32_t u) { return std::bit_cast<float>(u); }
uint32_t bits(float x) { return std::bit_cast<uint32_t>(x); }

float g_operand_normal_f16(uint32_t h, uint32_t sign) {
  return f16_to_f32(static_cast<uint16_t>((sign >> 16) | ((10 + (h >> 8) % 10) << 10) | ((h >> 20) & 0x3ffu)));
}

struct Gen {
  std::mt19937_64 rng;
  explicit Gen(uint64_t seed) : rng(seed) {}
  uint32_t u() { return static_cast<uint32_t>(rng()); }
  // One operand of format fmt (0 f16, 1 bf16) of class cls.
  float operand(int fmt, int cls, bool wide) {
    const uint32_t h = u();
    const uint32_t sign = h & 0x80000000u;
    switch (cls) {
      case 0:
      case 1:
      case 2: {   // a normal number, any exponent (wide) or a window around 1 (narrow)
        if (fmt == 0) {
          const uint32_t e = wide ? 1 + (h >> 8) % 30 : 10 + (h >> 8) % 10;
          return f16_to_f32(static_cast<uint16_t>((sign >> 16) | (e << 10) | ((h >> 20) & 0x3ffu)));
        }
        const uint32_t e = wide ? 1 + (h >> 8) % 254 : 112 + (h >> 8) % 32;
        return f(sign | (e << 23) | (((h >> 20) & 0x7fu) << 16));
      }
      case 3: return sign ? -0.0f : 0.0f;
      case 4: {   // a subnormal of the format (f16: a half subnormal; bf16: a float subnormal)
        if (fmt == 0) return f16_to_f32(static_cast<uint16_t>((sign >> 16) | ((h >> 8) & 0x3ffu)));
        return f(sign | (((h >> 8) & 0x7fu) << 16));
      }
      case 5: {   // an infinity or a NaN
        static const uint32_t sp[] = {0x7f800000u, 0xff800000u, 0x7fc00000u, 0xffc00001u};
        return f(sp[(h >> 8) % 4]);
      }
      case 6: return fmt == 0 ? (sign ? -65504.0f : 65504.0f) : f(sign | 0x7f7f0000u);   // the largest finite
      case 7: return f(sign | ((127u + (h >> 8) % 41 - 20) << 23));                     // +-2^k
      case 8: return f((h & 0xffff0000u));                                                // any bf16 pattern (f16: below)
      case 10:   // bf16 between 2^-64 and 2^-55: products low enough that 2^-g is past the float range (the lanes the scalar rule finishes)
        if (fmt == 0) return g_operand_normal_f16(h, sign);
        return f(sign | ((63u + (h >> 8) % 9) << 23) | (((h >> 20) & 0x7fu) << 16));
      default: return f(sign | (127u << 23)) * (2047.0f / 1024.0f);                       // +-(2 - 2^-10): the top of a frame
    }
  }
  float acc(int cls) {
    const uint32_t h = u();
    switch (cls) {
      case 0: return 0.0f;
      case 1: return -0.0f;
      case 2: return f(h & 0x807fffffu);   // a float subnormal
      case 3: return f(0x7f800000u | (h & 0x80000000u));
      case 4: return f(0x7fc00000u | (h & 0x803fffffu));
      case 5: return f((h & 0x80000000u) | ((100u + (h >> 8) % 60) << 23) | (h & 0x7fffffu));   // around the products' size and far from it
      default: return f((h & 0x80000000u) | ((120u + (h >> 8) % 16) << 23) | (h & 0x7fffffu));
    }
  }
};

// The operand classes of a case: `mix` 0 is ordinary numbers only, the others add one adversarial class in a share of the places.
float pick(Gen& g, int fmt, int mix, bool wide) {
  if (mix == 10) return g.operand(fmt, 10, wide);   // (every operand: a chunk is low only if all of it is)
  if (mix == 0 || g.u() % 4 != 0) return g.operand(fmt, 0, wide);
  const int cls = mix;
  float v = g.operand(fmt, cls, wide);
  if (fmt == 0 && cls == 8) v = f16_to_f32(static_cast<uint16_t>(g.u()));   // any f16 pattern
  return v;
}

struct Shape {
  unsigned M, N, K;
};
// (one K block of 16: the most an mma call holds, as for mma_wide; product() below chains the blocks)
constexpr Shape kShapes[] = {{16, 8, 16}, {16, 16, 16}, {32, 32, 16}, {32, 8, 16}, {8, 24, 16}, {1, 8, 16}, {3, 16, 16}, {31, 32, 16}, {7, 24, 16}, {32, 16, 16}};

// One tile through `run` (a kernel, or the dispatcher) against mma_wide; returns whether the kernel took it. A declined call must leave D as it was.
template <class Run>
bool one_tile(const Shape& sh, int fmt, const std::vector<float>& A, const std::vector<float>& B, const std::vector<float>& C, Run&& run, const std::string& what) {
  const int emin = fmt == 0 ? tc86::kEminF16 : tc86::kEminWide;
  std::vector<float> want(sh.M * sh.N), got(sh.M * sh.N, f(0x7fbadbadu));
  tc86::mma_wide(sh.M, sh.N, sh.K, 16, 26, emin, false, A.data(), sh.K, B.data(), sh.N, C.data(), sh.N, want.data(), sh.N);
  const bool took = run(sh, emin, A.data(), B.data(), C.data(), got.data());
  for (size_t i = 0; i < want.size(); ++i) {
    const uint32_t g = bits(got[i]);
    if (took ? g != bits(want[i]) : g != 0x7fbadbadu) {
      char buf[256];
      std::snprintf(buf, sizeof buf, "%s: %ux%ux%u fmt %d element %zu: got %08x, the scalar rule %08x (took %d)", what.c_str(), sh.M, sh.N, sh.K, fmt, i, g,
                    bits(want[i]), took);
      throw vtest::Failure(buf);
    }
  }
  return took;
}

#ifdef VGPU_TC86_AVX2
[[maybe_unused]] void kernel_cases(const char* name, bool avx512) {
  Gen g(avx512 ? 0x512u : 0x256u);
  unsigned took_ordinary = 0, cases = 0;
  for (const Shape& sh : kShapes) {
    if (!avx512 && sh.N % 8) continue;
    if (avx512 && !tc86::mma_avx512_f_shape(sh.M, sh.N)) continue;
    for (int fmt = 0; fmt < 2; ++fmt)
      for (int mix = 0; mix <= 10; ++mix)
        for (int ac = 0; ac <= 6; ++ac)
          for (int rep = 0; rep < 3; ++rep) {
            const bool wide = rep == 2;
            std::vector<float> A(sh.M * sh.K), B(sh.K * sh.N), C(sh.M * sh.N);
            for (auto& x : A) x = pick(g, fmt, mix, wide);
            for (auto& x : B) x = pick(g, fmt, mix, wide);
            for (auto& x : C) x = g.u() % 3 ? g.acc(ac) : g.acc(6);
            const bool took = one_tile(sh, fmt, A, B, C, [&](const Shape& s, int emin, const float* a, const float* b, const float* c, float* d) {
              return avx512 ? tc86::mma_avx512_chunked_f<16, false, 26>(s.M, s.N, s.K, emin, a, s.K, b, s.N, c, s.N, d, s.N)
                            : tc86::mma_avx2_chunked_f<16, false, 26>(s.M, s.N, s.K, emin, a, s.K, b, s.N, c, s.N, d, s.N);
            }, name);
            ++cases;
            if (took && mix == 0 && !wide) ++took_ordinary;
          }
  }
  std::printf("  %s: %u cases, %u of the ordinary ones taken by the kernel\n", name, cases, took_ordinary);
  VCHECK(took_ordinary > 0);
}
#endif

[[maybe_unused]] bool cpu_has_avx512() {
#if defined(__x86_64__) && defined(__GNUC__)
  __builtin_cpu_init();
  return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl");
#else
  return false;
#endif
}
[[maybe_unused]] bool cpu_has_avx2() {
#if defined(__x86_64__) && defined(__GNUC__)
  __builtin_cpu_init();
  return __builtin_cpu_supports("avx2");
#else
  return false;
#endif
}

}  // namespace

VTEST(the_256_bit_kernel_is_the_scalar_rule) {
#ifdef VGPU_TC86_AVX2
  if (!cpu_has_avx2()) { std::printf("  (no AVX2 on this CPU: nothing to check)\n"); return; }
  kernel_cases("mma_avx2_chunked_f<16, f32, 26>", false);
#endif
}

VTEST(the_512_bit_kernel_is_the_scalar_rule) {
#ifdef VGPU_TC86_AVX2
  if (!cpu_has_avx512()) { std::printf("  (no AVX-512 on this CPU: nothing to check)\n"); return; }
  kernel_cases("mma_avx512_chunked_f<16, f32, 26>", true);
#endif
}

// Every lane of a tile of chunks whose terms add up past 2^31, of both signs and with the accumulator at the top of the frame or not: the lanes that wrap
// are finished by the scalar rule, the others not, and every one is the scalar rule's answer (which is the real-number sum cut to 24 bits).
VTEST(sums_past_two_to_the_31_in_a_tile) {
  const float big = 2047.0f / 1024.0f;
  for (int variant = 0; variant < 4; ++variant) {
    const Shape sh{16, 16, 16};
    std::vector<float> A(sh.M * sh.K), B(sh.K * sh.N), C(sh.M * sh.N);
    for (unsigned i = 0; i < sh.M; ++i)
      for (unsigned k = 0; k < sh.K; ++k) A[i * sh.K + k] = (variant & 1) && i % 2 ? -big : big;
    for (unsigned k = 0; k < sh.K; ++k)
      for (unsigned j = 0; j < sh.N; ++j) B[k * sh.N + j] = j % 3 == 2 && k == 0 ? 1.0f : big;   // (column 2, 5, ...: a little short of the top)
    for (unsigned i = 0; i < sh.M; ++i)
      for (unsigned j = 0; j < sh.N; ++j) C[i * sh.N + j] = (variant & 2) ? (A[i * sh.K] < 0 ? -1.9f : 1.9f) * (j % 2 ? 1.0f : 0.5f) : 0.0f;
    const auto dispatch = [](const Shape& s, int emin, const float* a, const float* b, const float* c, float* d) {
      tc86::mma(tc86::kHopperRule, false, s.M, s.N, s.K, emin, false, a, s.K, b, s.N, c, s.N, d, s.N);
      return true;
    };
    one_tile(sh, 0, A, B, C, dispatch, "tc86::mma, sums past 2^31");
#ifdef VGPU_TC86_AVX2
    if (cpu_has_avx2()) {
      const bool t2 = one_tile(sh, 0, A, B, C, [](const Shape& s, int emin, const float* a, const float* b, const float* c, float* d) {
        return tc86::mma_avx2_chunked_f<16, false, 26>(s.M, s.N, s.K, emin, a, s.K, b, s.N, c, s.N, d, s.N);
      }, "avx2, sums past 2^31");
      VCHECK(t2);   // (ordinary numbers: the kernel takes the call and finishes the lanes that wrap by the scalar rule)
    }
    if (cpu_has_avx512()) {
      const bool t5 = one_tile(sh, 0, A, B, C, [](const Shape& s, int emin, const float* a, const float* b, const float* c, float* d) {
        return tc86::mma_avx512_chunked_f<16, false, 26>(s.M, s.N, s.K, emin, a, s.K, b, s.N, c, s.N, d, s.N);
      }, "avx512, sums past 2^31");
      VCHECK(t5);
    }
#endif
    // (the case is what it says: with the accumulator, the lanes of full columns are past 2^31 units of the cut, 2^-25 here; without it, and in the
    // columns with a 1 in them, they are not)
    const double full = 16.0 * static_cast<double>(big) * big, short_col = 15.0 * static_cast<double>(big) * big + big;
    if (variant & 2) VCHECK((full + 0.95) * 0x1p25 > 0x1p31 && (short_col + 1.9) * 0x1p25 < 0x1p31);
    else VCHECK(full * 0x1p25 < 0x1p31);
  }
}

// The dispatcher with the Hopper rule, on everything the kernels test above saw, at the level the process runs.
VTEST(the_dispatcher_is_the_scalar_rule) {
  Gen g(0xd15);
  for (const Shape& sh : kShapes)
    for (int fmt = 0; fmt < 2; ++fmt)
      for (int mix = 0; mix <= 10; ++mix)
        for (int ac = 0; ac <= 6; ++ac) {
          std::vector<float> A(sh.M * sh.K), B(sh.K * sh.N), C(sh.M * sh.N);
          for (auto& x : A) x = pick(g, fmt, mix, ac % 2);
          for (auto& x : B) x = pick(g, fmt, mix, ac % 2);
          for (auto& x : C) x = g.acc(ac);
          one_tile(sh, fmt, A, B, C, [](const Shape& s, int emin, const float* a, const float* b, const float* c, float* d) {
            tc86::mma(tc86::kHopperRule, false, s.M, s.N, s.K, emin, false, a, s.K, b, s.N, c, s.N, d, s.N);
            return true;
          }, "tc86::mma (Hopper rule)");
        }
}

// ---- product(): the tiles are a matter of speed only ---------------------------------------------------------------------------------------------

namespace {

using namespace vgpu::gemmtc;

// Each output's chain alone: element (i, j) of op(A) x op(B), K in blocks of 16 from a zero accumulator through the scalar form of the rule.
std::vector<float> chain_by_element(const Model& md, Format fm, bool ta, bool tb, int m, int n, int k, const float* A, int lda, const float* B, int ldb) {
  const int emin = fm == Format::F16 ? tc86::kEminF16 : tc86::kEminWide;
  std::vector<float> P(static_cast<size_t>(m) * n), a(k), b(k);
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j) {
      for (int p = 0; p < k; ++p) {
        a[p] = ta ? A[p + static_cast<size_t>(i) * lda] : A[i + static_cast<size_t>(p) * lda];
        b[p] = tb ? B[j + static_cast<size_t>(p) * ldb] : B[p + static_cast<size_t>(j) * ldb];
      }
      float acc = 0.0f;
      for (int k0 = 0; k0 < k; k0 += 16) {
        const unsigned kk = static_cast<unsigned>(std::min(16, k - k0));
        tc86::mma_wide(1, 1, kk, md.chunk, md.grid, emin, false, &a[k0], kk, &b[k0], 1, &acc, 1, &acc, 1);
      }
      P[i + static_cast<size_t>(j) * m] = acc;
    }
  return P;
}

void product_cases(const Model& md, const char* name) {
  Gen g(0x9e3779b97f4a7c15ull ^ static_cast<uint64_t>(md.grid));
  struct S {
    int m, n, k;
  };
  const S shapes[] = {{64, 64, 64}, {37, 45, 70}, {128, 40, 33}, {16, 8, 16}, {4, 2, 512}, {96, 13, 48}, {33, 100, 17}, {512, 64, 32}};
  unsigned n_cases = 0;
  for (const S& s : shapes)
    for (int fm = 0; fm < 2; ++fm)
      for (int tr = 0; tr < 4; ++tr)
        for (int mix : {0, 3, 4, 7, 9, 10}) {
          const bool ta = tr & 1, tb = tr & 2;
          const int pad = (tr + mix) % 3;
          const int lda = (ta ? s.k : s.m) + pad, ldb = (tb ? s.n : s.k) + pad;
          std::vector<float> A(static_cast<size_t>(lda) * (ta ? s.m : s.k)), B(static_cast<size_t>(ldb) * (tb ? s.k : s.n));
          for (auto& x : A) x = pick(g, fm, mix, mix == 9);
          for (auto& x : B) x = pick(g, fm, mix, mix == 9);
          const Format fmt = fm == 0 ? Format::F16 : Format::Bf16;
          std::vector<float> P;
          product(md, fmt, ta, tb, s.m, s.n, s.k, A.data(), lda, B.data(), ldb, P);
          const auto want = chain_by_element(md, fmt, ta, tb, s.m, s.n, s.k, A.data(), lda, B.data(), ldb);
          for (size_t i = 0; i < want.size(); ++i)
            if (bits(P[i]) != bits(want[i])) {
              char buf[256];
              std::snprintf(buf, sizeof buf, "%s product %dx%dx%d fmt %d ta %d tb %d mix %d: element %zu is %08x, its own chain %08x", name, s.m, s.n, s.k, fm,
                            ta, tb, mix, i, bits(P[i]), bits(want[i]));
              throw vtest::Failure(buf);
            }
          ++n_cases;
          // cuBLAS's slices (cublas_splitk.hpp): each slice's chain from zero, added in order in f32
          if (mix == 0 && s.k >= 32) {
            const int slice = s.k / 2 + 3;
            product(md, fmt, ta, tb, s.m, s.n, s.k, A.data(), lda, B.data(), ldb, P, slice);
            const float* A2 = ta ? A.data() + slice : A.data() + static_cast<size_t>(slice) * lda;
            const float* B2 = tb ? B.data() + static_cast<size_t>(slice) * ldb : B.data() + slice;
            const auto p0 = chain_by_element(md, fmt, ta, tb, s.m, s.n, slice, A.data(), lda, B.data(), ldb);
            const auto p1 = chain_by_element(md, fmt, ta, tb, s.m, s.n, s.k - slice, A2, lda, B2, ldb);
            for (size_t i = 0; i < p0.size(); ++i) VCHECK_EQ(bits(P[i]), bits(p0[i] + p1[i]));
          }
        }
  std::printf("  %s: %u products\n", name, n_cases);
}

}  // namespace

VTEST(product_on_the_hopper_rule_is_each_outputs_chain) {
  Model md;
  md.kind = 2, md.chunk = 16, md.chunk_tf32 = 8, md.grid = tc86::kHopperRule.grid, md.cc = 120;
  VCHECK(md.takes(Format::F16) && md.takes(Format::Bf16));
  product_cases(md, "cc 12.0 (Hopper rule)");
}

VTEST(product_on_the_ampere_rule_is_each_outputs_chain) {
  Model md;
  md.kind = 1, md.chunk = 8, md.chunk_tf32 = 4, md.grid = tc86::kAmpereRule.grid, md.cc = 86;
  VCHECK(md.takes(Format::F16) && md.takes(Format::Bf16));
  product_cases(md, "cc 8.6 (Ampere rule)");
}

VTEST_MAIN
