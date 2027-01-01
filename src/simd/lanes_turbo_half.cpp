// CPU turbo: packed binary16 multiply-add (HADD2, HMUL2 and HFMA2 all reach Kernels::hfma2_m as a * b + c) on F16C and FMA.
//
// The exact kernel (kernels.inc hfma2_m_k) widens each half to f32, then to f64, fuses there, and rounds the double to binary16 with a
// hand-written integer routine (about 30 AVX2 operations for four values) so that the result is the one rounding of the exact a * b + c.
// Here: vcvtph2ps, one vfmadd231ps, vcvtps2ph (to nearest even), 8 or 16 words (16 or 32 halves) per step.
//
// Bound (the same in every dispatch target; tests/unit/test_turbo_half.cpp holds it, tools/turbo-error/cases_half.cpp measures it):
//   * the product of two halves has at most 22 significant bits, so it is exact in f32 and the f32 fma is one rounding of the exact a * b + c;
//     rounding that to binary16 a second time can differ from the exact kernel by one binary16 ulp (a result that the f32 rounding put on
//     a tie of the half grid, rounded to even instead of to the side the exact value is on). Never more: the result is within 1 ulp of
//     the exact kernel's, and also at the finite/infinity edge (a value just under 65520 can come out as infinity).
//   * zeros, infinities and NaN keep their class: the sign of an exact zero is the exact kernel's (round to nearest: +0 unless both
//     terms are -0); inf and NaN follow IEEE (inf * 0 and inf - inf are NaN). A NaN has the payload the host leaves (quiet), not 0x7fff.
//   * not affected by MXCSR.DAZ/FTZ or the rounding-control field for the conversions (vcvtph2ps is exact, vcvtps2ph takes an immediate);
//     the f32 fma follows MXCSR, which the engine leaves at round to nearest for this kernel.
#include <cstdint>
#include <cstring>
#include <immintrin.h>

#include "vgpu/simd/turbo.hpp"

namespace vgpu::simd::turbo {
namespace {

#define TURBO_T256 __attribute__((target("avx2,fma,f16c")))
#define TURBO_T512 __attribute__((target("avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512dq")))

constexpr int kNearest = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;

// Eight halves (one 128-bit load per operand) as one fused step; the result as eight halves.
TURBO_T256 inline __m128i fma_h8(__m128i a, __m128i b, __m128i c) {
  return _mm256_cvtps_ph(_mm256_fmadd_ps(_mm256_cvtph_ps(a), _mm256_cvtph_ps(b), _mm256_cvtph_ps(c)), kNearest);
}

// Lanes of `mask` get r[l]; the others of d keep their value (d may be a source: a chunk is written only after it was read).
TURBO_T256 void hfma2_m_avx2(uint32_t* d, const uint32_t* a, const uint32_t* b, const uint32_t* c, uint64_t mask, unsigned n, unsigned halves) {
  const __m256i lane_bit = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128), low16 = _mm256_set1_epi32(0xffff);
  for (unsigned i = 0; i < n; i += 8) {
    __m256i r;
    if (i + 8 <= n) {   // eight words: sixteen halves in two steps of 128 bits
      const __m128i lo = fma_h8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i)), _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i)),
                                _mm_loadu_si128(reinterpret_cast<const __m128i*>(c + i))),
                    hi = fma_h8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i + 4)), _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i + 4)),
                                _mm_loadu_si128(reinterpret_cast<const __m128i*>(c + i + 4)));
      r = _mm256_set_m128i(hi, lo);
    } else {            // n is a multiple of 4: four words left
      r = _mm256_castsi128_si256(fma_h8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i)), _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i)),
                                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(c + i))));
    }
    if (halves == 1) r = _mm256_and_si256(r, low16);
    const unsigned live = i + 8 <= n ? 0xffu : 0xfu;   // (lanes past n are not the caller's)
    const __m256i sel = _mm256_and_si256(_mm256_set1_epi32(static_cast<int>((mask >> i) & live)), lane_bit);
    _mm256_maskstore_epi32(reinterpret_cast<int*>(d + i), _mm256_cmpeq_epi32(sel, lane_bit), r);
  }
}

// Sixteen halves (eight words) of a * b + c in 512-bit float arithmetic.
TURBO_T512 inline __m256i fma_h16(const uint32_t* pa, const uint32_t* pb, const uint32_t* pc) {
  return _mm512_cvtps_ph(_mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pa))),
                                         _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pb))),
                                         _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pc)))),
                         kNearest);
}

TURBO_T512 void hfma2_m_avx512(uint32_t* d, const uint32_t* a, const uint32_t* b, const uint32_t* c, uint64_t mask, unsigned n, unsigned halves) {
  const __m512i low16 = _mm512_set1_epi32(0xffff);
  unsigned i = 0;
  for (; i + 16 <= n; i += 16) {   // sixteen words: thirty-two halves, two conversions of sixteen
    const __m256i lo = fma_h16(a + i, b + i, c + i), hi = fma_h16(a + i + 8, b + i + 8, c + i + 8);
    __m512i r = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
    if (halves == 1) r = _mm512_and_si512(r, low16);
    _mm512_mask_storeu_epi32(d + i, static_cast<__mmask16>(mask >> i), r);
  }
  for (; i < n; i += 4) {          // a multiple of 4 words is left: a 128-bit step each, as the 256-bit kernel does
    __m128i r = fma_h8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i)), _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i)),
                       _mm_loadu_si128(reinterpret_cast<const __m128i*>(c + i)));
    if (halves == 1) r = _mm_and_si128(r, _mm_set1_epi32(0xffff));
    _mm_mask_storeu_epi32(d + i, static_cast<__mmask8>((mask >> i) & 0xf), r);
  }
}

}  // namespace

void install_half(Kernels& k, const Caps& caps) {
  // (make_turbo has checked avx2, fma and f16c.) The wide kernel is only a win where the host runs 512-bit operations at full rate;
  // Zen 4 and later and Sapphire Rapids do, and the caps already say AVX-512 BW/VL/DQ are enabled by the operating system.
  if (caps.avx512f && caps.avx512bw && caps.avx512vl && caps.avx512dq) k.hfma2_m = hfma2_m_avx512;
  else k.hfma2_m = hfma2_m_avx2;
}

}  // namespace vgpu::simd::turbo
