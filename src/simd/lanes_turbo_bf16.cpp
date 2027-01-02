// CPU turbo, bf16: packed bfloat16 HFMA2 (and HADD2/HMUL2, which the executor turns into it) and the conversions between f32 and
// f16/bf16 (F2FP.PACK_AB, F2F both ways) on the host's own float instructions instead of the exact engine's binary64 arithmetic.
//
// What the exact engine does (hfma2_bf_m_k): the product and the sum in binary64 with a round-to-odd step, then one rounding to bf16,
// 60 to 100 host instructions per element. Turbo: widen each bf16 half by a 16-bit shift (a bf16 is the top half of an f32), one f32
// FMA, then round to bf16.
//
// Accuracy, hfma2_bf_m. The product of two bf16 values has 16 significant bits, so the f32 FMA is the exact a * b + c rounded once to
// binary32; the bf16 rounding after it is a second rounding (double rounding). Bound: the result is within 1 bf16 ulp of the exact
// engine's (it is the same, or the neighbour of it, and the neighbour only when the f32 rounding lands exactly on a bf16 tie).
// Class: zeros (and their signs), infinities and NaN stay themselves; a finite result is a NaN or an infinity only where the exact one
// is. The one place a finite exact result can become an infinity is at the top of the range: an exact value within 2^-24 relative of
// the overflow threshold (bf16 max + half an ulp) may round to the threshold in f32 and then, being a tie, to the infinity.
// Subnormals are kept (the host's MXCSR is not touched, and the AVX512-BF16 path, whose conversion flushes them, hands any block with
// one to the integer path). A NaN is 0x7fff (the engine's), or on the AVX512-BF16 path the host's quiet NaN with the payload kept.
//
// Conversions: bit for bit the interpreter's, with the one exception its header (vgpu/simd/turbo_bf16.hpp) states: a bf16 NaN of
// F2FP.PACK_AB on AVX512-BF16 hosts keeps its payload. F2F (f32 to f16/bf16 in the four rounding modes, f16 to f32) has no exception:
// vcvtps2ph takes the rounding mode as an immediate, the bf16 rounding is integer arithmetic on the f32's bits, and vcvtph2ps is exact.
// The F2F kernels are 256-bit on every host: a warp is four steps, and the instruction is under 0.04% of run time (docs/turbo-cpu.md #7).
//
// Three targets, chosen once in install_bf16 from the host's features (never per call): AVX2 (8 lanes), AVX-512 (16 lanes, integer
// rounding) and AVX512-BF16 (16 lanes, vcvtne2ps2bf16). The wide ones have the 256-bit one as their sibling.
#include <immintrin.h>

#include <cstdint>
#include <cstring>

#include "vgpu/simd/simd.hpp"
#include "vgpu/simd/turbo.hpp"
#include "vgpu/simd/turbo_bf16.hpp"

namespace vgpu::simd::turbo {

F2fpPackFn f2fp_pack = nullptr;
F2fNarrowFn f2f_narrow32 = nullptr;
F2fWidenFn f2f_widen16 = nullptr;

namespace {

// (target pragmas, not attributes: the lambdas below must be compiled for the same target as the function around them)
#define VGPU_T_INLINE inline __attribute__((always_inline))

#if defined(__clang__)   // (Clang takes no #pragma GCC target: the fuzz build is the Clang build; as in simd.cpp)
#pragma clang attribute push(__attribute__((target("avx2,fma,f16c"))), apply_to = function)
#else
#pragma GCC push_options
#pragma GCC target("avx2,fma,f16c")
#endif
// ---- AVX2 -----------------------------------------------------------------------------------------------------

// The f32 `v` rounded to nearest even to bf16, left in the top half of the word (the low half 0). The integer form of the rounding:
// add 0x7fff and the lowest kept bit, cut. A NaN would carry into the exponent or the sign on the way, so it is replaced: 0x7fff.
VGPU_T_INLINE __m256i rne_hi(__m256 v) {
  __m256i u = _mm256_castps_si256(v);
  const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), _mm256_set1_epi32(1));
  u = _mm256_add_epi32(u, _mm256_add_epi32(lsb, _mm256_set1_epi32(0x7fff)));
  u = _mm256_and_si256(u, _mm256_set1_epi32(static_cast<int>(0xffff0000u)));
  const __m256i nan = _mm256_castps_si256(_mm256_cmp_ps(v, v, _CMP_UNORD_Q));
  return _mm256_blendv_epi8(u, _mm256_set1_epi32(0x7fff0000), nan);
}

VGPU_T_INLINE __m256 f(__m256i x) { return _mm256_castsi256_ps(x); }

void hfma2_bf_avx2(uint32_t* d, const uint32_t* a, const uint32_t* b, const uint32_t* c, uint64_t mask, unsigned n) {
  const __m256i top = _mm256_set1_epi32(static_cast<int>(0xffff0000u));
  const __m256i iota = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
  const __m256i bit = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
  for (unsigned i = 0; i < n; i += 8) {
    const unsigned left = n - i;   // (n is a multiple of 4: the last vector may have 4 words)
    const __m256i live = left >= 8 ? _mm256_set1_epi32(-1) : _mm256_cmpgt_epi32(_mm256_set1_epi32(static_cast<int>(left)), iota);
    const __m256i A = _mm256_maskload_epi32(reinterpret_cast<const int*>(a + i), live);
    const __m256i B = _mm256_maskload_epi32(reinterpret_cast<const int*>(b + i), live);
    const __m256i C = _mm256_maskload_epi32(reinterpret_cast<const int*>(c + i), live);
    const __m256 hi = _mm256_fmadd_ps(f(_mm256_and_si256(A, top)), f(_mm256_and_si256(B, top)), f(_mm256_and_si256(C, top)));
    const __m256 lo = _mm256_fmadd_ps(f(_mm256_slli_epi32(A, 16)), f(_mm256_slli_epi32(B, 16)), f(_mm256_slli_epi32(C, 16)));
    const __m256i out = _mm256_or_si256(rne_hi(hi), _mm256_srli_epi32(rne_hi(lo), 16));
    // Only the lanes of `mask` are written; d may be a source (each vector is read before it is written).
    const unsigned bits = static_cast<unsigned>(mask >> i) & 0xffu;
    const __m256i sel = _mm256_and_si256(_mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(static_cast<int>(bits)), bit), bit), live);
    if (bits == 0xffu && left >= 8) _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + i), out);
    else if (bits) _mm256_maskstore_epi32(reinterpret_cast<int*>(d + i), sel, out);
  }
}

// F2FP.PACK_AB, 32 lanes, 8 at a time.
void f2fp_pack_avx2(uint32_t* r, const uint32_t* a, const uint32_t* b, bool bf16, bool relu) {
  const __m256i sign = _mm256_set1_epi32(static_cast<int>(0x80000000u));
  const auto prep = [&](const uint32_t* p) {
    __m256 v = _mm256_loadu_ps(reinterpret_cast<const float*>(p));
    if (relu) {   // a negative value or -0 becomes +0; a NaN stays one
      const __m256i negative = _mm256_srai_epi32(_mm256_and_si256(_mm256_castps_si256(v), sign), 31);
      const __m256i kill = _mm256_and_si256(negative, _mm256_castps_si256(_mm256_cmp_ps(v, v, _CMP_ORD_Q)));
      v = _mm256_andnot_ps(f(kill), v);
    }
    return v;
  };
  for (unsigned i = 0; i < 32; i += 8) {
    const __m256 va = prep(a + i), vb = prep(b + i);
    __m256i out;
    if (bf16) {
      out = _mm256_or_si256(rne_hi(va), _mm256_srli_epi32(rne_hi(vb), 16));
    } else {
      // vcvtps2ph rounds to nearest even; a NaN is 0x7fff in each half.
      const auto half = [&](__m256 v) {
        const __m256i h = _mm256_cvtepu16_epi32(_mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        return _mm256_blendv_epi8(h, _mm256_set1_epi32(0x7fff), _mm256_castps_si256(_mm256_cmp_ps(v, v, _CMP_UNORD_Q)));
      };
      out = _mm256_or_si256(_mm256_slli_epi32(half(va), 16), half(vb));
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(r + i), out);
  }
}

// The f32 `v` to bf16 in a directed mode (1 toward -inf, 2 toward +inf, 3 toward zero), left in the top half of the word: the low half
// is cut, after 0xffff is added where the mode rounds this sign away from zero (the carry into the exponent is the next binade, or the
// infinity past the largest number, which is what the mode gives there). A NaN is 0x7fff.
VGPU_T_INLINE __m256i dir_hi(__m256 v, unsigned rnd) {
  const __m256i u = _mm256_castps_si256(v), negative = _mm256_srai_epi32(u, 31);
  const __m256i away = rnd == 1 ? negative : rnd == 2 ? _mm256_xor_si256(negative, _mm256_set1_epi32(-1)) : _mm256_setzero_si256();
  const __m256i cut = _mm256_and_si256(_mm256_add_epi32(u, _mm256_and_si256(away, _mm256_set1_epi32(0xffff))), _mm256_set1_epi32(static_cast<int>(0xffff0000u)));
  return _mm256_blendv_epi8(cut, _mm256_set1_epi32(0x7fff0000), _mm256_castps_si256(_mm256_cmp_ps(v, v, _CMP_UNORD_Q)));
}

// Eight f32 to eight f16 in mode `rnd` (vcvtps2ph's immediate must be a constant; its two low bits are SASS's field).
VGPU_T_INLINE __m128i to_half(__m256 v, unsigned rnd) {
  switch (rnd) {
    case 1: return _mm256_cvtps_ph(v, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
    case 2: return _mm256_cvtps_ph(v, _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC);
    case 3: return _mm256_cvtps_ph(v, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
    default: return _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  }
}

// F2F f32 to f16/bf16, 32 lanes, in mode `rnd`. |x| and -x first (a NaN is 0x7fff whatever they do).
void f2f_narrow32_avx2(uint32_t* r, const uint32_t* x, unsigned mods, bool bf16, unsigned rnd) {
  const __m256i abs_m = _mm256_set1_epi32(mods & 1 ? 0x7fffffff : -1);
  const __m256i neg_m = _mm256_set1_epi32(mods & 2 ? static_cast<int>(0x80000000u) : 0);
  for (unsigned i = 0; i < 32; i += 8) {
    const __m256i u = _mm256_xor_si256(_mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i)), abs_m), neg_m);
    const __m256 v = f(u);
    __m256i out;
    if (bf16) {
      out = _mm256_srli_epi32(rnd ? dir_hi(v, rnd) : rne_hi(v), 16);
    } else {
      out = _mm256_cvtepu16_epi32(to_half(v, rnd));
      out = _mm256_blendv_epi8(out, _mm256_set1_epi32(0x7fff), _mm256_castps_si256(_mm256_cmp_ps(v, v, _CMP_UNORD_Q)));
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(r + i), out);
  }
}

// F2F f16 to f32, 32 lanes: the half `part` selects, through vcvtph2ps (exact, subnormals included), then |x| and -x; a NaN is 0x7fffffff.
void f2f_widen16_avx2(uint32_t* r, const uint32_t* x, unsigned part, unsigned mods) {
  const __m256i abs_m = _mm256_set1_epi32(mods & 1 ? 0x7fffffff : -1);
  const __m256i neg_m = _mm256_set1_epi32(mods & 2 ? static_cast<int>(0x80000000u) : 0);
  const __m128i shift = _mm_cvtsi32_si128(part ? 16 : 0);
  for (unsigned i = 0; i < 32; i += 8) {
    const __m256i w = _mm256_and_si256(_mm256_srl_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i)), shift), _mm256_set1_epi32(0xffff));
    const __m256 v = _mm256_cvtph_ps(_mm_packus_epi32(_mm256_castsi256_si128(w), _mm256_extracti128_si256(w, 1)));
    const __m256i u = _mm256_xor_si256(_mm256_and_si256(_mm256_castps_si256(v), abs_m), neg_m);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(r + i),
                        _mm256_blendv_epi8(u, _mm256_set1_epi32(0x7fffffff), _mm256_castps_si256(_mm256_cmp_ps(v, v, _CMP_UNORD_Q))));
  }
}

#if defined(__clang__)
#pragma clang attribute pop
#else
#pragma GCC pop_options
#endif

#if defined(__clang__)   // (Clang takes no #pragma GCC target: the fuzz build is the Clang build; as in simd.cpp)
#pragma clang attribute push(__attribute__((target("avx2,fma,f16c,avx512f,avx512bw,avx512vl"))), apply_to = function)
#else
#pragma GCC push_options
#pragma GCC target("avx2,fma,f16c,avx512f,avx512bw,avx512vl")
#endif
// ---- AVX-512 (integer rounding) -------------------------------------------------------------------------------

VGPU_T_INLINE __m512i rne_hi512(__m512 v) {
  __m512i u = _mm512_castps_si512(v);
  const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
  u = _mm512_add_epi32(u, _mm512_add_epi32(lsb, _mm512_set1_epi32(0x7fff)));
  u = _mm512_and_si512(u, _mm512_set1_epi32(static_cast<int>(0xffff0000u)));
  return _mm512_mask_mov_epi32(u, _mm512_cmp_ps_mask(v, v, _CMP_UNORD_Q), _mm512_set1_epi32(0x7fff0000));
}

VGPU_T_INLINE __m512 f(__m512i x) { return _mm512_castsi512_ps(x); }

void hfma2_bf_avx512(uint32_t* d, const uint32_t* a, const uint32_t* b, const uint32_t* c, uint64_t mask, unsigned n) {
  const __m512i top = _mm512_set1_epi32(static_cast<int>(0xffff0000u));
  for (unsigned i = 0; i < n; i += 16) {
    const unsigned left = n - i;
    const __mmask16 live = left >= 16 ? __mmask16{0xffff} : static_cast<__mmask16>((1u << left) - 1);
    const __mmask16 wr = live & static_cast<__mmask16>(mask >> i);
    if (!wr) continue;
    const __m512i A = _mm512_maskz_loadu_epi32(live, a + i), B = _mm512_maskz_loadu_epi32(live, b + i), C = _mm512_maskz_loadu_epi32(live, c + i);
    const __m512 hi = _mm512_fmadd_ps(f(_mm512_and_si512(A, top)), f(_mm512_and_si512(B, top)), f(_mm512_and_si512(C, top)));
    const __m512 lo = _mm512_fmadd_ps(f(_mm512_slli_epi32(A, 16)), f(_mm512_slli_epi32(B, 16)), f(_mm512_slli_epi32(C, 16)));
    _mm512_mask_storeu_epi32(d + i, wr, _mm512_or_si512(rne_hi512(hi), _mm512_srli_epi32(rne_hi512(lo), 16)));
  }
}

#if defined(__clang__)
#pragma clang attribute pop
#else
#pragma GCC pop_options
#endif

#if defined(__clang__)   // (Clang takes no #pragma GCC target: the fuzz build is the Clang build; as in simd.cpp)
#pragma clang attribute push(__attribute__((target("avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512bf16"))), apply_to = function)
#else
#pragma GCC push_options
#pragma GCC target("avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512bf16")
#endif
// ---- AVX512-BF16 ----------------------------------------------------------------------------------------------

// vcvtne2ps2bf16 flushes a subnormal input to zero (its DAZ is always on). Nonzero values below the smallest normal f32 in either
// vector: those blocks take the integer path, which keeps them.
VGPU_T_INLINE bool has_subnormal(__m512 x, __m512 y) {
  const __m512 minnorm = _mm512_set1_ps(0x1p-126f), zero = _mm512_setzero_ps();
  const __m512i abs_m = _mm512_set1_epi32(0x7fffffff);
  const __m512 ax = f(_mm512_and_si512(_mm512_castps_si512(x), abs_m)), ay = f(_mm512_and_si512(_mm512_castps_si512(y), abs_m));
  const __mmask16 kx = _mm512_mask_cmp_ps_mask(_mm512_cmp_ps_mask(ax, minnorm, _CMP_LT_OQ), ax, zero, _CMP_NEQ_UQ);
  const __mmask16 ky = _mm512_mask_cmp_ps_mask(_mm512_cmp_ps_mask(ay, minnorm, _CMP_LT_OQ), ay, zero, _CMP_NEQ_UQ);
  return (kx | ky) != 0;
}

// Two f32 vectors to one vector of 16 words, each word the bf16 of `lo_src` in its low half and of `hi_src` in its high half:
// vcvtne2ps2bf16 puts the 16 bf16 of its second operand below those of its first, vpermw interleaves them. A NaN keeps its payload.
VGPU_T_INLINE __m512i pack_bf16(__m512 hi_src, __m512 lo_src) {
  alignas(64) static const uint16_t idx[32] = {0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23,
                                               8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31};
  const __m512bh both = _mm512_cvtne2ps_pbh(hi_src, lo_src);
  return _mm512_permutexvar_epi16(_mm512_load_si512(idx), (__m512i)both);
}

void hfma2_bf_bf16(uint32_t* d, const uint32_t* a, const uint32_t* b, const uint32_t* c, uint64_t mask, unsigned n) {
  const __m512i top = _mm512_set1_epi32(static_cast<int>(0xffff0000u));
  for (unsigned i = 0; i < n; i += 16) {
    const unsigned left = n - i;
    const __mmask16 live = left >= 16 ? __mmask16{0xffff} : static_cast<__mmask16>((1u << left) - 1);
    const __mmask16 wr = live & static_cast<__mmask16>(mask >> i);
    if (!wr) continue;
    const __m512i A = _mm512_maskz_loadu_epi32(live, a + i), B = _mm512_maskz_loadu_epi32(live, b + i), C = _mm512_maskz_loadu_epi32(live, c + i);
    const __m512 hi = _mm512_fmadd_ps(f(_mm512_and_si512(A, top)), f(_mm512_and_si512(B, top)), f(_mm512_and_si512(C, top)));
    const __m512 lo = _mm512_fmadd_ps(f(_mm512_slli_epi32(A, 16)), f(_mm512_slli_epi32(B, 16)), f(_mm512_slli_epi32(C, 16)));
    const __m512i out = has_subnormal(hi, lo) ? _mm512_or_si512(rne_hi512(hi), _mm512_srli_epi32(rne_hi512(lo), 16)) : pack_bf16(hi, lo);
    _mm512_mask_storeu_epi32(d + i, wr, out);
  }
}

// F2FP.PACK_AB: the bf16 form 16 lanes at a time; the f16 form is the AVX2 one (vcvtps2ph is already one instruction).
void f2fp_pack_bf16(uint32_t* r, const uint32_t* a, const uint32_t* b, bool bf16, bool relu) {
  if (!bf16) return f2fp_pack_avx2(r, a, b, false, relu);
  const __m512i sign = _mm512_set1_epi32(static_cast<int>(0x80000000u));
  const auto prep = [&](const uint32_t* p) {
    __m512 v = _mm512_loadu_ps(reinterpret_cast<const float*>(p));
    if (relu) {
      const __mmask16 kill = _mm512_test_epi32_mask(_mm512_castps_si512(v), sign) & _mm512_cmp_ps_mask(v, v, _CMP_ORD_Q);
      v = _mm512_mask_mov_ps(v, kill, _mm512_setzero_ps());
    }
    return v;
  };
  for (unsigned i = 0; i < 32; i += 16) {
    const __m512 va = prep(a + i), vb = prep(b + i);
    const __m512i out = has_subnormal(va, vb) ? _mm512_or_si512(rne_hi512(va), _mm512_srli_epi32(rne_hi512(vb), 16)) : pack_bf16(va, vb);
    _mm512_storeu_si512(r + i, out);
  }
}

#if defined(__clang__)
#pragma clang attribute pop
#else
#pragma GCC pop_options
#endif

}  // namespace

// The hook (turbo.hpp): the bf16 slot of the kernel table and the conversion entry points, from the host's features.
void install_bf16(Kernels& k, const Caps& caps) {
  if (!(caps.avx2 && caps.fma && caps.f16c)) return;   // the exact kernels stay
  const bool w512 = caps.avx512f && caps.avx512bw && caps.avx512vl;
  k.hfma2_bf_m = w512 && caps.avx512bf16 ? hfma2_bf_bf16 : w512 ? hfma2_bf_avx512 : hfma2_bf_avx2;
  // Written only when the value changes: the process builds its tables from one set of caps (the lazy table when the library loads, the final one
  // from whichever thread makes the first F16C call), so after the first install no kernel thread sees a write.
  const F2fpPackFn pack = w512 && caps.avx512bf16 ? f2fp_pack_bf16 : f2fp_pack_avx2;
  if (f2fp_pack != pack) f2fp_pack = pack;
  if (f2f_narrow32 != f2f_narrow32_avx2) f2f_narrow32 = f2f_narrow32_avx2;
  if (f2f_widen16 != f2f_widen16_avx2) f2f_widen16 = f2f_widen16_avx2;
}

}  // namespace vgpu::simd::turbo
