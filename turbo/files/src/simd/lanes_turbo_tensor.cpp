// CPU turbo: the tensor-core sums on the host's fused multiply-add (docs/turbo-cpu.md, item 1 and 2).
//
// What the exact table does, and what this replaces:
//   * Kernels::hmma with bit 4 or 5 of `kind` (the RTX 3060's and the H100's tensor-core sums, vgpu/exec/tc_ampere.hpp) sums each chunk of
//     products as scalar 64-bit aligned truncated integers: the default H100 profile therefore pays that for every HMMA and mma.sync.
//     Turbo takes the plain sequential f32 sum whatever the profile says (kind bit kKindTurbo, set by tc86::kernel_kind_bits when
//     CPU turbo is on; a call without the bit goes to the exact kernel unchanged). A VGPU_TC_EXACT the user set to keep a model (1, force,
//     published) wins: the bit is then not set, and the tile entries below hand the call to the exact table's (tc86::user_keeps_model).
//   * The sequential kernel (kernels.inc hmma_k) rounds every product and then every sum (the build is -ffp-contract=off) after about twenty
//     permute and convert steps that make row-major matrices of the register fragments. Here the fragments are used where they are:
//       - AVX-512: no repack at all. Lane (g, t) of a 16-lane vector (four lane groups g, four t) holds an element of C/D (row g + 8h, column
//         2t + e), and for the k-th product needs A[g + 8h][k] (one word of the group's A registers, a within-lane permute) and B[k][2t + e] (a
//         fixed cross-lane permute of a B register, independent of g). C and D are used in the layout the registers have.
//       - AVX2: A is converted straight into rows, B into columns in the order 0, 2, 4, 6, 1, 3, 5, 7, which is the order a C row's two
//         registers hold them in, so C and D cross no shuffle either.
//       - bf16 where AVX512-BF16 exists: vdpbf16ps takes the words (bf16 pairs) as they are.
//   * tile_f32 and tile_f32c (the m8n8, wgmma and wide mma forms): the same blocks with vfmadd231ps, at the AVX-512 level only (the 256-bit form
//     measured slower than the exact one on Zen 5, see install_tensor).
//
// Accuracy, all dispatch targets (tests/unit/test_turbo_tensor.cpp holds these, tools/turbo-error/cases_tensor.cpp measures them):
//   * f16, tf32 and (without vdpbf16ps) bf16: every term is the product of two operands of at most 11 significant bits, exact in f32, so an
//     fma (one rounding of acc + product) is the exact kernel's mul then add whenever the product is exact in f32: the same bits as the
//     sequential exact kernel, k in order. They differ in two places, both where the exact kernel rounds a product that the fma does not:
//       - a denormal operand (bf16, tf32) makes a product inexact in f32: at most 2^-149 per term, which can flip the final rounding (one f32 ulp);
//       - a bf16 or tf32 product past the largest f32 (2^64 * 2^64) is an infinity in the sequential kernel; fused with an accumulator that brings
//         it back (-2^127) it is a number (2^127), which is also what the card's models give (they sum a chunk exactly).
//   * Against the card's models (simple mode), not the sequential kernel: a sum in k order overflows on the way where a chunk's exact sum does not
//     (2^127 + 2^127 - 2^127 is an infinity here and finite there). docs/turbo-cpu.md, known differences (a) and (g).
//   * bf16 with vdpbf16ps: the same sums, each pair of products added high element first and denormal operands and products flushed to zero
//     (an instruction rule, not MXCSR): the result differs from the sequential sum by rounding order, at most K * 2^-24 * sum |a b| (relative
//     to the f64 sum of the absolute products), plus 2^-126 per term where a denormal was flushed.
//   * Otherwise zeros, infinities and NaN keep their class (inf * 0 and inf - inf are NaN, as in the exact kernel); a NaN result is canonical (0x7fffffff,
//     an f16 accumulator's 0x7fff) as the exact kernel writes it. The f16 accumulator is rounded to nearest even once, from the f32 sum.
#include <immintrin.h>

#include <atomic>
#include <cstdint>
#include <cstring>

#include "vgpu/exec/tc_ampere.hpp"
#include "vgpu/simd/turbo.hpp"

namespace vgpu::simd::turbo {
namespace {

// Bit 6 of Kernels::hmma's `kind`: the sequential sum, on the turbo kernels (tc86::kKindTurbo in vgpu/exec/tc_ampere.hpp, which test_turbo_tensor.cpp
// checks against this).
constexpr unsigned kKindTurbo = 64;

#define TURBO_T256 __attribute__((target("avx2,fma,f16c")))
#define TURBO_T512 __attribute__((target("avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512dq")))
#define TURBO_TBF16 __attribute__((target("avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512dq,avx512bf16")))

constexpr int kNearest = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;
constexpr uint32_t kCanonNaN = 0x7fffffffu;

using HmmaFn = decltype(Kernels::hmma);
// (Atomic: the final table is installed by whichever thread makes the first F16C call, while other threads may already run kernels of the lazy one.)
std::atomic<HmmaFn> g_exact_hmma{nullptr};   // the table's own hmma, taken when a call has no turbo bit or a shape this file does not do
using TileFn = decltype(Kernels::tile_f32);
std::atomic<TileFn> g_exact_tile[2] = {{nullptr}, {nullptr}};   // the table's own tile_f32 and tile_f32c, taken when the user's VGPU_TC_EXACT keeps the card's model
inline HmmaFn exact_hmma() { return g_exact_hmma.load(std::memory_order_relaxed); }

// ---- AVX-512: the fragment kernel ------------------------------------------------------------------------------------------------------
//
// A register is 32 words, lane 4g + t. A 16-lane vector of one register is four lane groups (gh selects g = 4 gh .. 4 gh + 3), so a 128-bit lane of
// it is one group. With p elements to a word (f16, bf16: 2; tf32: 1) and kc chunks of 4 p elements per group word set:
//   A, register 2c + h:  word (g, t') = A[g + 8h][4 p c + p t' + u]
//   B, register c:       word (g, t') = B[4 p c + p t' + u][column g]
//   C and D, f32: register 2h + e, word (g, t) = row g + 8h, column 2t + e; f16: register h, word (g, t) = the halves e = 0 (low) and 1 (high).
// The accumulator vector (h, e, gh) has lane (g, t) and needs, for k = 4 p c + p t' + u, A[g + 8h][k] = lane (g, t') of A's register 2c + h
// (a permute within each 128-bit lane: vpermilps with t' in every lane), and B[k][2t + e] = word (2t + e, t') of B's register c: the same 16 words
// for every g, so one two-source permute with a constant index (kIdx) of the register's 32 words.
struct Idx {
  alignas(64) int32_t v[4][2][16];
  constexpr Idx() : v{} {
    for (int tp = 0; tp < 4; ++tp)
      for (int e = 0; e < 2; ++e)
        for (int l = 0; l < 16; ++l) v[tp][e][l] = 8 * (l & 3) + 4 * e + tp;   // word 4 (2t + e) + t' of the B register, for lane (g, t = l & 3)
  }
};
constexpr Idx kIdx;

// A word vector as the one or two float vectors of the elements in it, k order (KIND 0 f16, 1 bf16, 2 tf32: one).
template <int KIND>
TURBO_T512 inline void split16(__m512i w, __m512& lo, __m512& hi) {
  if constexpr (KIND == 0) {
    lo = _mm512_cvtph_ps(_mm512_cvtepi32_epi16(w));
    hi = _mm512_cvtph_ps(_mm512_cvtepi32_epi16(_mm512_srli_epi32(w, 16)));
  } else if constexpr (KIND == 1) {
    lo = _mm512_castsi512_ps(_mm512_slli_epi32(w, 16));
    hi = _mm512_castsi512_ps(_mm512_and_si512(w, _mm512_set1_epi32(static_cast<int>(0xffff0000u))));
  } else {
    lo = hi = _mm512_castsi512_ps(_mm512_and_si512(w, _mm512_set1_epi32(static_cast<int>(0xffffe000u))));   // the top 19 bits of an f32
  }
}

// D = C + A x B for one warp's m16n8, NC chunks of K (K = 8 NC for f16 and bf16, 4 NC for tf32). `c` may be null. Two functions, so that only the
// one that uses vdpbf16ps is compiled for AVX512-BF16: frag512 also runs on hosts with AVX-512 and no BF16.
// The accumulators [h][e][gh], from C and to the registers (a NaN the canonical one).
TURBO_T512 inline __attribute__((always_inline)) void frag_acc_load(bool acc16, const uint32_t* c, __m512 (&acc)[2][2][2]) {
  if (!c) {
    for (int h = 0; h < 2; ++h)
      for (int e = 0; e < 2; ++e)
        for (int gh = 0; gh < 2; ++gh) acc[h][e][gh] = _mm512_setzero_ps();
  } else if (acc16) {
    for (int h = 0; h < 2; ++h)
      for (int gh = 0; gh < 2; ++gh) {
        const __m512i w = _mm512_loadu_si512(c + h * 32 + 16 * gh);
        acc[h][0][gh] = _mm512_cvtph_ps(_mm512_cvtepi32_epi16(w));
        acc[h][1][gh] = _mm512_cvtph_ps(_mm512_cvtepi32_epi16(_mm512_srli_epi32(w, 16)));
      }
  } else {
    for (int h = 0; h < 2; ++h)
      for (int e = 0; e < 2; ++e)
        for (int gh = 0; gh < 2; ++gh) acc[h][e][gh] = _mm512_loadu_ps(c + (2 * h + e) * 32 + 16 * gh);
  }
}
TURBO_T512 inline __attribute__((always_inline)) void frag_acc_store(bool acc16, __m512 (&acc)[2][2][2], uint32_t* out) {
  for (int h = 0; h < 2; ++h)
    for (int e = 0; e < 2; ++e)
      for (int gh = 0; gh < 2; ++gh) {   // a NaN is the canonical one
        const __mmask16 nan = _mm512_cmp_ps_mask(acc[h][e][gh], acc[h][e][gh], _CMP_UNORD_Q);
        acc[h][e][gh] = _mm512_mask_mov_ps(acc[h][e][gh], nan, _mm512_castsi512_ps(_mm512_set1_epi32(static_cast<int>(kCanonNaN))));
      }
  if (acc16) {
    for (int h = 0; h < 2; ++h)
      for (int gh = 0; gh < 2; ++gh) {
        const __m512i lo = _mm512_cvtepu16_epi32(_mm512_cvtps_ph(acc[h][0][gh], kNearest)),
                      hi = _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_cvtps_ph(acc[h][1][gh], kNearest)), 16);
        _mm512_storeu_si512(out + h * 32 + 16 * gh, _mm512_or_si512(lo, hi));
      }
  } else {
    for (int h = 0; h < 2; ++h)
      for (int e = 0; e < 2; ++e)
        for (int gh = 0; gh < 2; ++gh) _mm512_storeu_ps(reinterpret_cast<float*>(out + (2 * h + e) * 32 + 16 * gh), acc[h][e][gh]);
  }
}

template <int KIND, int NC>
TURBO_T512 inline void frag512(bool acc16, const uint32_t* a, const uint32_t* b, const uint32_t* c, uint32_t* out) {
  constexpr int U = KIND == 2 ? 1 : 2;   // elements of a word
  __m512 acc[2][2][2];                   // [h][e][gh]
  frag_acc_load(acc16, c, acc);
  __m512 av[NC][2][2][U], bf[NC][2][U];   // A's elements [c][h][gh][u]; B's [c][half][u]
  for (int ch = 0; ch < NC; ++ch) {
    for (int h = 0; h < 2; ++h)
      for (int gh = 0; gh < 2; ++gh) split16<KIND>(_mm512_loadu_si512(a + (2 * ch + h) * 32 + 16 * gh), av[ch][h][gh][0], av[ch][h][gh][U - 1]);
    for (int half = 0; half < 2; ++half) split16<KIND>(_mm512_loadu_si512(b + ch * 32 + 16 * half), bf[ch][half][0], bf[ch][half][U - 1]);
  }
#pragma GCC unroll 2
  for (int ch = 0; ch < NC; ++ch)
#pragma GCC unroll 4
    for (int tp = 0; tp < 4; ++tp)
#pragma GCC unroll 2
      for (int u = 0; u < U; ++u) {   // k = 4 U ch + U t' + u, in order
        __m512 bv[2];
        for (int e = 0; e < 2; ++e) bv[e] = _mm512_permutex2var_ps(bf[ch][0][u], _mm512_load_si512(kIdx.v[tp][e]), bf[ch][1][u]);
        for (int h = 0; h < 2; ++h)
          for (int gh = 0; gh < 2; ++gh) {
            const __m512 ab = _mm512_permutevar_ps(av[ch][h][gh][u], _mm512_set1_epi32(tp));
            for (int e = 0; e < 2; ++e) acc[h][e][gh] = _mm512_fmadd_ps(ab, bv[e], acc[h][e][gh]);
          }
      }
  frag_acc_store(acc16, acc, out);
}

// bf16 by vdpbf16ps.
template <int NC>
TURBO_TBF16 inline void frag512_dp(bool acc16, const uint32_t* a, const uint32_t* b, const uint32_t* c, uint32_t* out) {
  __m512 acc[2][2][2];                   // [h][e][gh]
  frag_acc_load(acc16, c, acc);
  __m512i aw[NC][2][2], bw[NC][2];   // A's words [c][h][gh]; B's two halves of the register's words
  for (int ch = 0; ch < NC; ++ch) {
    for (int h = 0; h < 2; ++h)
      for (int gh = 0; gh < 2; ++gh) aw[ch][h][gh] = _mm512_loadu_si512(a + (2 * ch + h) * 32 + 16 * gh);
    for (int half = 0; half < 2; ++half) bw[ch][half] = _mm512_loadu_si512(b + ch * 32 + 16 * half);
  }
#pragma GCC unroll 2
  for (int ch = 0; ch < NC; ++ch)
#pragma GCC unroll 4
    for (int tp = 0; tp < 4; ++tp) {
      __m512i bv[2];
      for (int e = 0; e < 2; ++e) bv[e] = _mm512_permutex2var_epi32(bw[ch][0], _mm512_load_si512(kIdx.v[tp][e]), bw[ch][1]);
      for (int h = 0; h < 2; ++h)
        for (int gh = 0; gh < 2; ++gh) {
          const __m512i ab = _mm512_castps_si512(_mm512_permutevar_ps(_mm512_castsi512_ps(aw[ch][h][gh]), _mm512_set1_epi32(tp)));
          for (int e = 0; e < 2; ++e) acc[h][e][gh] = _mm512_dpbf16_ps(acc[h][e][gh], (__m512bh)ab, (__m512bh)bv[e]);
        }
    }
  frag_acc_store(acc16, acc, out);
}

// ---- AVX2: A as rows, B as columns in the order of a C row's registers ---------------------------------------------------------------------
// A (16 x K) row-major floats straight from the fragments (the group g of register 2c + h is the 8 (tf32: 4) columns 8c.. of row g + 8h, one 128-bit
// load and conversion); B as K rows of the eight columns in the order 0, 2, 4, 6, 1, 3, 5, 7, so that a row of C, whose even columns are
// register 2h and odd columns register 2h + 1 (word 4g + t, column 2t + e), is the two 128-bit halves of one vector, loaded and stored as they are.

template <int KIND>
TURBO_T256 inline __m256 conv8(__m128i w) {   // eight halves, or (tf32) four words as floats and zeros
  if constexpr (KIND == 0) return _mm256_cvtph_ps(w);
  else return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(w), 16));
}

TURBO_T256 inline void transpose8x8(__m256 (&r)[8]) {   // r[j] becomes column j: out[j][g] = in[g][j]
  const __m256 t0 = _mm256_unpacklo_ps(r[0], r[1]), t1 = _mm256_unpackhi_ps(r[0], r[1]), t2 = _mm256_unpacklo_ps(r[2], r[3]),
               t3 = _mm256_unpackhi_ps(r[2], r[3]), t4 = _mm256_unpacklo_ps(r[4], r[5]), t5 = _mm256_unpackhi_ps(r[4], r[5]),
               t6 = _mm256_unpacklo_ps(r[6], r[7]), t7 = _mm256_unpackhi_ps(r[6], r[7]);
  const __m256 u0 = _mm256_shuffle_ps(t0, t2, 0x44), u1 = _mm256_shuffle_ps(t0, t2, 0xEE), u2 = _mm256_shuffle_ps(t1, t3, 0x44),
               u3 = _mm256_shuffle_ps(t1, t3, 0xEE), u4 = _mm256_shuffle_ps(t4, t6, 0x44), u5 = _mm256_shuffle_ps(t4, t6, 0xEE),
               u6 = _mm256_shuffle_ps(t5, t7, 0x44), u7 = _mm256_shuffle_ps(t5, t7, 0xEE);
  r[0] = _mm256_permute2f128_ps(u0, u4, 0x20);
  r[1] = _mm256_permute2f128_ps(u1, u5, 0x20);
  r[2] = _mm256_permute2f128_ps(u2, u6, 0x20);
  r[3] = _mm256_permute2f128_ps(u3, u7, 0x20);
  r[4] = _mm256_permute2f128_ps(u0, u4, 0x31);
  r[5] = _mm256_permute2f128_ps(u1, u5, 0x31);
  r[6] = _mm256_permute2f128_ps(u2, u6, 0x31);
  r[7] = _mm256_permute2f128_ps(u3, u7, 0x31);
}

template <int KIND>
TURBO_T256 void hmma_avx2(unsigned K, bool acc16, const uint32_t* a, const uint32_t* b, const uint32_t* c, uint32_t* out) {
  constexpr unsigned kCols[8] = {0, 2, 4, 6, 1, 3, 5, 7};   // column of B in position 0 .. 7
  alignas(32) float A[16 * 16], Bm[16 * 8];
  if constexpr (KIND == 2) {
    const __m128 mask = _mm_castsi128_ps(_mm_set1_epi32(static_cast<int>(0xffffe000u)));
    for (unsigned r = 0; r < K / 2; ++r)
      for (unsigned g = 0; g < 8; ++g)
        _mm_store_ps(&A[(g + 8 * (r & 1)) * K + (r >> 1) * 4], _mm_and_ps(_mm_loadu_ps(reinterpret_cast<const float*>(a + r * 32 + 4 * g)), mask));
    for (unsigned ch = 0; ch < K / 4; ++ch) {   // group g of register ch: column g, rows 4 ch .. 4 ch + 3
      __m128 lo[4], hi[4];
      for (unsigned p = 0; p < 4; ++p) {
        lo[p] = _mm_and_ps(_mm_loadu_ps(reinterpret_cast<const float*>(b + ch * 32 + 4 * kCols[p])), mask);
        hi[p] = _mm_and_ps(_mm_loadu_ps(reinterpret_cast<const float*>(b + ch * 32 + 4 * kCols[p + 4])), mask);
      }
      _MM_TRANSPOSE4_PS(lo[0], lo[1], lo[2], lo[3]);
      _MM_TRANSPOSE4_PS(hi[0], hi[1], hi[2], hi[3]);
      for (unsigned j = 0; j < 4; ++j) _mm256_store_ps(&Bm[(4 * ch + j) * 8], _mm256_set_m128(hi[j], lo[j]));
    }
  } else {
    for (unsigned r = 0; r < K / 4; ++r)
      for (unsigned g = 0; g < 8; ++g)
        _mm256_store_ps(&A[(g + 8 * (r & 1)) * K + (r >> 1) * 8], conv8<KIND>(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + r * 32 + 4 * g))));
    for (unsigned ch = 0; ch < K / 8; ++ch) {   // group g of register ch: column g, rows 8 ch .. 8 ch + 7
      __m256 col[8];
      for (unsigned p = 0; p < 8; ++p) col[p] = conv8<KIND>(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + ch * 32 + 4 * kCols[p])));
      transpose8x8(col);
      for (unsigned j = 0; j < 8; ++j) _mm256_store_ps(&Bm[(8 * ch + j) * 8], col[j]);
    }
  }
  const __m256i even_odd = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7), interleave = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
  const __m256 nanv = _mm256_castsi256_ps(_mm256_set1_epi32(static_cast<int>(kCanonNaN)));
  for (unsigned h = 0; h < 2; ++h) {
    __m256 acc[8];
    for (unsigned g = 0; g < 8; ++g) {
      if (!c) acc[g] = _mm256_setzero_ps();
      else if (acc16)   // word (g, t): low half column 2t, high half column 2t + 1
        acc[g] = _mm256_permutevar8x32_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(c + h * 32 + 4 * g))), even_odd);
      else
        acc[g] = _mm256_set_m128(_mm_loadu_ps(reinterpret_cast<const float*>(c + (2 * h + 1) * 32 + 4 * g)),
                                 _mm_loadu_ps(reinterpret_cast<const float*>(c + (2 * h) * 32 + 4 * g)));
    }
    for (unsigned k = 0; k < K; ++k) {
      const __m256 bv = _mm256_load_ps(&Bm[k * 8]);
#pragma GCC unroll 8
      for (unsigned g = 0; g < 8; ++g) acc[g] = _mm256_fmadd_ps(_mm256_broadcast_ss(&A[(g + 8 * h) * K + k]), bv, acc[g]);
    }
    for (unsigned g = 0; g < 8; ++g) {
      const __m256 v = _mm256_blendv_ps(acc[g], nanv, _mm256_cmp_ps(acc[g], acc[g], _CMP_UNORD_Q));
      if (acc16) _mm_storeu_si128(reinterpret_cast<__m128i*>(out + h * 32 + 4 * g), _mm256_cvtps_ph(_mm256_permutevar8x32_ps(v, interleave), kNearest));
      else {
        _mm_storeu_ps(reinterpret_cast<float*>(out + (2 * h) * 32 + 4 * g), _mm256_castps256_ps128(v));
        _mm_storeu_ps(reinterpret_cast<float*>(out + (2 * h + 1) * 32 + 4 * g), _mm256_extractf128_ps(v, 1));
      }
    }
  }
}

// ---- the table entries --------------------------------------------------------------------------------------------------------------------

// `kind` 0 f16, 1 bf16, 2 tf32 and the shapes the fragment kernels know (m16n8 with K 8 or 16, tf32 4 or 8): else the exact kernel, whose result for
// kind & 3 is the sequential sum.
#define TURBO_HMMA_DISPATCH(AVX512, DPBF16)                                                                        \
  if (!(kind & kKindTurbo)) return exact_hmma()(kind, K, acc16, a, b, c, out);                                  \
  const unsigned t = kind & 3;                                                                                     \
  if (t == 0 && K == 8) return AVX512 ? frag512<0, 1>(acc16, a, b, c, out) : hmma_avx2<0>(K, acc16, a, b, c, out);   \
  if (t == 0 && K == 16) return AVX512 ? frag512<0, 2>(acc16, a, b, c, out) : hmma_avx2<0>(K, acc16, a, b, c, out); \
  if (t == 1 && K == 8) return AVX512 ? (DPBF16 ? frag512_dp<1>(acc16, a, b, c, out) : frag512<1, 1>(acc16, a, b, c, out)) : hmma_avx2<1>(K, acc16, a, b, c, out); \
  if (t == 1 && K == 16) return AVX512 ? (DPBF16 ? frag512_dp<2>(acc16, a, b, c, out) : frag512<1, 2>(acc16, a, b, c, out)) : hmma_avx2<1>(K, acc16, a, b, c, out); \
  if (t == 2 && K == 4) return AVX512 ? frag512<2, 1>(acc16, a, b, c, out) : hmma_avx2<2>(K, acc16, a, b, c, out); \
  if (t == 2 && K == 8) return AVX512 ? frag512<2, 2>(acc16, a, b, c, out) : hmma_avx2<2>(K, acc16, a, b, c, out); \
  return exact_hmma()(kind & 3u, K, acc16, a, b, c, out)

void hmma_avx2_entry(unsigned kind, unsigned K, bool acc16, const uint32_t* a, const uint32_t* b, const uint32_t* c, uint32_t* out) {
  TURBO_HMMA_DISPATCH(false, false);
}
TURBO_T512 void hmma_avx512_entry(unsigned kind, unsigned K, bool acc16, const uint32_t* a, const uint32_t* b, const uint32_t* c, uint32_t* out) {
  TURBO_HMMA_DISPATCH(true, false);
}
TURBO_TBF16 void hmma_bf16_entry(unsigned kind, unsigned K, bool acc16, const uint32_t* a, const uint32_t* b, const uint32_t* c, uint32_t* out) {
  TURBO_HMMA_DISPATCH(true, true);
}

// ---- tile_f32 / tile_f32c: the blocks of kernels.inc and kernels512.inc, fused ------------------------------------------------------------
// R rows by V vectors of D = C + A x B (A is M x K, row stride K; B K x N, row stride N; C and D row strides ldc and ldd; C null: zeros), k in order.
// N is a multiple of 8. A NaN in D is the canonical one when `canon`.
#define TURBO_TILE(SUFFIX, ATTR, VT, L, LOAD, STORE, SET1, FMA, SETZERO, CANON)                                                            \
  template <unsigned R, unsigned V, bool Canon>                                                                                            \
  ATTR inline void tile_block_##SUFFIX(unsigned i0, unsigned j0, unsigned N, unsigned K, const float* A, const float* B, const float* C,   \
                                       size_t ldc, float* D, size_t ldd) {                                                                 \
    VT acc[R][V];                                                                                                                          \
    for (unsigned r = 0; r < R; ++r)                                                                                                       \
      for (unsigned v = 0; v < V; ++v) acc[r][v] = C ? LOAD(C + size_t{i0 + r} * ldc + j0 + L * v) : SETZERO();                           \
    for (unsigned k = 0; k < K; ++k) {                                                                                                     \
      VT b[V];                                                                                                                             \
      for (unsigned v = 0; v < V; ++v) b[v] = LOAD(B + size_t{k} * N + j0 + L * v);                                                        \
      for (unsigned r = 0; r < R; ++r) {                                                                                                   \
        const VT a = SET1(A[size_t{i0 + r} * K + k]);                                                                                      \
        for (unsigned v = 0; v < V; ++v) acc[r][v] = FMA(a, b[v], acc[r][v]);                                                              \
      }                                                                                                                                    \
    }                                                                                                                                      \
    for (unsigned r = 0; r < R; ++r)                                                                                                       \
      for (unsigned v = 0; v < V; ++v) STORE(D + size_t{i0 + r} * ldd + j0 + L * v, Canon ? CANON(acc[r][v]) : acc[r][v]);                \
  }

TURBO_T256 inline __m256 canon256(__m256 x) {
  return _mm256_blendv_ps(x, _mm256_castsi256_ps(_mm256_set1_epi32(static_cast<int>(kCanonNaN))), _mm256_cmp_ps(x, x, _CMP_UNORD_Q));
}
TURBO_T512 inline __m512 canon512(__m512 x) {
  return _mm512_mask_mov_ps(x, _mm512_cmp_ps_mask(x, x, _CMP_UNORD_Q), _mm512_castsi512_ps(_mm512_set1_epi32(static_cast<int>(kCanonNaN))));
}
TURBO_T256 inline __m256 load256(const float* p) { return _mm256_loadu_ps(p); }
TURBO_T256 inline void store256(float* p, __m256 v) { _mm256_storeu_ps(p, v); }
TURBO_T512 inline __m512 load512(const float* p) { return _mm512_loadu_ps(p); }
TURBO_T512 inline void store512(float* p, __m512 v) { _mm512_storeu_ps(p, v); }

TURBO_TILE(y, TURBO_T256, __m256, 8, load256, store256, _mm256_set1_ps, _mm256_fmadd_ps, _mm256_setzero_ps, canon256)
TURBO_TILE(z, TURBO_T512, __m512, 16, load512, store512, _mm512_set1_ps, _mm512_fmadd_ps, _mm512_setzero_ps, canon512)

template <bool Canon>
TURBO_T512 void tile_f32_avx512(unsigned M, unsigned N, unsigned K, const float* A, const float* B, const float* C, size_t ldc, float* D, size_t ldd) {
  if (vgpu::exec::tc86::user_keeps_model()) return g_exact_tile[Canon].load(std::memory_order_relaxed)(M, N, K, A, B, C, ldc, D, ldd);
  unsigned i0 = 0;
  for (; i0 + 4 <= M; i0 += 4) {
    unsigned j0 = 0;
    for (; j0 + 32 <= N; j0 += 32) tile_block_z<4, 2, Canon>(i0, j0, N, K, A, B, C, ldc, D, ldd);
    for (; j0 + 16 <= N; j0 += 16) tile_block_z<4, 1, Canon>(i0, j0, N, K, A, B, C, ldc, D, ldd);
    for (; j0 + 8 <= N; j0 += 8) tile_block_y<4, 1, Canon>(i0, j0, N, K, A, B, C, ldc, D, ldd);
  }
  for (; i0 < M; ++i0) {
    unsigned j0 = 0;
    for (; j0 + 32 <= N; j0 += 32) tile_block_z<1, 2, Canon>(i0, j0, N, K, A, B, C, ldc, D, ldd);
    for (; j0 + 16 <= N; j0 += 16) tile_block_z<1, 1, Canon>(i0, j0, N, K, A, B, C, ldc, D, ldd);
    for (; j0 + 8 <= N; j0 += 8) tile_block_y<1, 1, Canon>(i0, j0, N, K, A, B, C, ldc, D, ldd);
  }
}

}  // namespace

void install_tensor(Kernels& k, const Caps& caps) {
  // (Installing twice on one table must not make the exact kernel the turbo one.)
  if (k.hmma != hmma_avx2_entry && k.hmma != hmma_avx512_entry && k.hmma != hmma_bf16_entry) g_exact_hmma.store(k.hmma, std::memory_order_relaxed);
  if (caps.avx512f && caps.avx512bw && caps.avx512vl && caps.avx512dq) {
    k.hmma = caps.avx512bf16 ? hmma_bf16_entry : hmma_avx512_entry;
    if (k.tile_f32 != tile_f32_avx512<false>) g_exact_tile[0].store(k.tile_f32, std::memory_order_relaxed), g_exact_tile[1].store(k.tile_f32c, std::memory_order_relaxed);
    k.tile_f32 = tile_f32_avx512<false>;
    k.tile_f32c = tile_f32_avx512<true>;
  } else {
    // The 256-bit tile blocks are not installed: on Zen 5 (separate multiply and add pipes) the fused form measured 0.73x to 1.0x of the exact one
    // (tile_f32c 16x64x16: 270 ns against 198 ns), so the exact table's tile kernels stay. Not measured on Intel, where a multiply and an add each
    // take an FMA port and the fused form may win.
    k.hmma = hmma_avx2_entry;
  }
}

}  // namespace vgpu::simd::turbo
