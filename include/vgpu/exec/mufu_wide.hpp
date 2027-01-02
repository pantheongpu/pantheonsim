// Turbo (patch 0248, docs/cpuollama-r39.md): MUFU.EX2 and MUFU.RCP of the unit model (mufu_model.hpp), eight lanes at a time with the model's own
// integers, so the bits are eval()'s for every operand. (The host-precision units of lanes_turbo_sfu.cpp have other bits.) What costs time in the
// model is the folded square's bit loop; that and the polynomial are wide here, the operand's classes are the model's code.
// test_turbo_elem40.cpp compares them with eval() over every mantissa.
#pragma once
#include "vgpu/exec/mufu_model.hpp"
#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>

namespace vgpu::mufu::wide {

// poly(table[idx[l]], x[l]) >> 17, l < 8; x below 2^17
__attribute__((target("avx2"))) inline void poly8(const Coef* table, const uint32_t* idx, const uint32_t* x, uint32_t* out) {
  static_assert(sizeof(Coef) == 16 && offsetof(Coef, c1) == 8 && offsetof(Coef, c2) == 12);
  const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x)), one = _mm256_set1_epi32(1), zero = _mm256_setzero_si256();
  // sq19's dropped products: below 2^23 together, so 32-bit lanes hold them
  __m256i d = zero;
  for (int i = 0; i <= 9; ++i) {
    const __m256i bit = _mm256_and_si256(_mm256_srl_epi32(v, _mm_cvtsi32_si128(i)), one);
    d = _mm256_add_epi32(d, _mm256_sll_epi32(bit, _mm_cvtsi32_si128(2 * i)));
    if (i > 8) break;
    const __m256i with = _mm256_and_si256(_mm256_srl_epi32(v, _mm_cvtsi32_si128(i + 1)), _mm256_set1_epi32((1 << (17 - 2 * i)) - 1));
    d = _mm256_add_epi32(d, _mm256_sll_epi32(_mm256_and_si256(with, _mm256_sub_epi32(zero, bit)), _mm_cvtsi32_si128(2 * i + 2)));
  }
  const __m256i low = _mm256_set1_epi64x(0xFFFFFFFFll);
  const auto* const base = reinterpret_cast<const long long*>(table);
  const __m256i id = _mm256_slli_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(idx)), 1);
  __m256i half[2];
  for (int h = 0; h < 2; ++h) {
    const __m128i i4 = h ? _mm256_extracti128_si256(id, 1) : _mm256_castsi256_si128(id);
    const __m256i x4 = _mm256_cvtepu32_epi64(h ? _mm256_extracti128_si256(v, 1) : _mm256_castsi256_si128(v));
    const __m256i d4 = _mm256_cvtepu32_epi64(h ? _mm256_extracti128_si256(d, 1) : _mm256_castsi256_si128(d));
    const __m256i sq = _mm256_and_si256(_mm256_srli_epi64(_mm256_sub_epi64(_mm256_mul_epu32(x4, x4), d4), 19), low);
    const __m256i c0 = _mm256_i32gather_epi64(base, i4, 8), c12 = _mm256_i32gather_epi64(base + 1, i4, 8);
    const __m256i s = _mm256_add_epi64(c0, _mm256_add_epi64(_mm256_mul_epi32(c12, x4), _mm256_mul_epi32(_mm256_srli_epi64(c12, 32), sq)));
    half[h] = _mm256_srli_epi64(s, 17);   // (the low 32 bits are kept, so the shift's sign does not matter)
  }
  const __m256i pick = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
  const __m128i a = _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(half[0], pick)), b = _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(half[1], pick));
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(out), _mm256_set_m128i(b, a));
}

// v[l] = eval(OpRcp, v[l]), l < 8
__attribute__((target("avx2"))) inline void rcp8(uint32_t* v) {
  uint32_t i[8], x[8], p[8];
  for (int l = 0; l < 8; ++l) i[l] = (v[l] & 0x7fffffu) >> 16, x[l] = (v[l] & 0xffffu) << 1;
  poly8(kRcp, i, x, p);
  for (int l = 0; l < 8; ++l) {
    const uint32_t e = (v[l] >> 23) & 0xff;
    v[l] = e == 0xff || e == 0 ? rcp(v[l]) : pack(v[l] & 0x80000000u, 253 - static_cast<int64_t>(e), p[l]);
  }
}

// v[l] = eval(OpEx2, v[l]), l < 8
__attribute__((target("avx2"))) inline void ex2_8(uint32_t* v) {
  uint32_t i[8], x[8], p[8];
  int32_t t[8];   // |x| below 256: below 2^31
  for (int l = 0; l < 8; ++l) {
    const uint32_t m = v[l] & 0x7fffffu;
    const int sh = static_cast<int>((v[l] >> 23) & 0xff) - 127;
    int32_t k = 0;
    if (sh < 8 && sh > -24) {
      const uint32_t sig = 0x800000u | m;
      k = static_cast<int32_t>(sh >= 0 ? sig << sh : sig >> -sh);
      if (v[l] >> 31) k = (k & 0x7fffff) ? ~k : -k;
    }
    t[l] = k, i[l] = (static_cast<uint32_t>(k) & 0x7fffffu) >> 17, x[l] = static_cast<uint32_t>(k) & 0x1ffffu;
  }
  poly8(kEx2, i, x, p);
  for (int l = 0; l < 8; ++l) v[l] = ((v[l] >> 23) & 0xff) >= 127 + 8 ? ex2(v[l]) : pack(0, 127 + (t[l] >> 23), p[l]);
}

}  // namespace vgpu::mufu::wide
#endif
