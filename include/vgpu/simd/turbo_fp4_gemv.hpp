// CPU turbo, the MXFP4 dequantise-and-multiply decode product on the host (round 17, patch 0030, docs/ergo-fp4mt.md).
//
// The kernel this stands in for (turbo/files/tools/bench/kernels/bench_fp4.cu, `mxfp4_gemv`; scripts/r16/ergo_real.cu runs the same one for the
// routed experts of an Ergo layer) gives one warp to an output row. With nb = K / 32 blocks of 32 weights in a row, lane L of the warp takes
// the blocks L, L + 32, L + 64, ... and for each of them
//     s = 0;  for j = 0 .. 31:  s = fma(w[32 b + j], x[32 b + j], s);        acc[L] = fma(s, 2^(scale[b] - 127), acc[L]);
// in single precision, the weights unpacked from nibbles (E2M1, the low nibble of a byte first) and the activations widened from bfloat16.
// The 32 lane sums are then added pairwise by five shuffles (lane L with lane L ^ 16, then ^ 8, 4, 2, 1) and lane 0 stores the row.
//
// Same bits, not "a few ulp": every operation above is an IEEE single-precision fused multiply-add or add with operands that are fixed by the
// formula, so the host can do the very same operations in the very same order and gets the same result. Here a vector register holds the
// same step of 16 (AVX-512) or 8 (AVX2) lanes, which are that many consecutive blocks of the row, and several such groups run interleaved
// (their chains do not depend on one another), but no sum is reordered and no product is rounded on its own. tests/unit/test_turbo_fp4_gemv.cpp
// holds every target to a scalar transcription of the formula, bit for bit, and include/vgpu/sass/fp4_direct.hpp never uses this for a kernel before the
// simulator's own run of that kernel has given the same bits.
//
// What is not reproduced is the bit pattern of a NaN (a card's and a host's differ): row_has_nan() says when a result is one and the caller
// then lets the simulator run the launch.
#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#endif

#include "vgpu/simd/turbo.hpp"
#include "vgpu/simd/turbo_gemv_mt.hpp"   // Piece, Pool

namespace vgpu::turbo_fp4 {

// The 16 E2M1 values by nibble: bit 3 is the sign (so nibble 8 is -0), bits 2..0 pick 0, 0.5, 1, 1.5, 2, 3, 4, 6.
alignas(64) inline constexpr float kE2M1[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

inline float bf16_to_f32(uint16_t b) {
  const uint32_t u = uint32_t(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
inline float scale_of(uint8_t s) {   // 2^(s - 127) as the kernel makes it: the byte put in the exponent field (0 gives +0, 255 infinity)
  const uint32_t u = uint32_t(s) << 23;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

// The five shuffle-and-add steps, for lane 0: a[L] += a[L ^ o] for o = 16, 8, 4, 2, 1 (only the lanes lane 0 still depends on are kept).
inline float tree32(float* a) {
  for (int o = 16; o > 0; o >>= 1)
    for (int l = 0; l < o; ++l) a[l] = a[l] + a[l + o];
  return a[0];
}

// The formula itself, one operation at a time (the reference the tests compare with, and the path of a host without AVX2 and FMA in the tests;
// the simulator's launch path does not use it).
inline float row_scalar(const uint8_t* w, const uint8_t* s, const uint16_t* x, int64_t nb) {
  float acc[32] = {};
  for (int64_t b = 0; b < nb; ++b) {
    float sum = 0.f;
    for (int j = 0; j < 32; ++j) {
      const unsigned nib = (w[b * 16 + j / 2] >> (4 * (j & 1))) & 15u;
      sum = std::fma(kE2M1[nib], bf16_to_f32(x[b * 32 + j]), sum);
    }
    acc[b & 31] = std::fma(sum, scale_of(s[b]), acc[b & 31]);
  }
  return tree32(acc);
}

// The activations laid out for a lane width `lw` (16 or 8): group g holds the blocks lw * g .. lw * g + lw - 1, and its step j is the lw
// floats at (g * 32 + j) * lw. Blocks past nb are zeros (never used: the last group's missing lanes are masked).
inline void transpose_x(const uint16_t* x, int64_t nb, int lw, float* xt) {
  const int64_t groups = (nb + lw - 1) / lw;
  std::memset(xt, 0, size_t(groups) * 32 * size_t(lw) * sizeof(float));
  for (int64_t b = 0; b < nb; ++b) {
    float* const g = xt + (b / lw) * 32 * lw + (b % lw);
    for (int j = 0; j < 32; ++j) g[j * lw] = bf16_to_f32(x[b * 32 + j]);
  }
}

using RowFn = float (*)(const uint8_t* w, const uint8_t* s, const float* xt, int64_t nb);

#if defined(__x86_64__) && defined(__GNUC__)
namespace detail {

#ifndef VGPU_FP4_AHEAD
#define VGPU_FP4_AHEAD 2048
#endif
inline constexpr uintptr_t kAhead = VGPU_FP4_AHEAD;   // how far ahead of the bytes being read the next ones are asked for (measured: docs/ergo-fp4mt.md)

// ---- AVX-512: 16 lanes to a register --------------------------------------------------------------------------------------------------
// The 256 bytes of 16 blocks become four vectors: vector q holds dword q (bytes 4q .. 4q + 3) of each block (sums16, two at a time). The
// bytes 2 KiB ahead are asked for as they are read: a row of the Ergo shapes is one or half a 4 KiB page, and the processor's own
// prefetcher stops at a page's end, so without this every row began with a wait for memory (a prefetch reads nothing and cannot fault).

// G groups of 16 blocks at once (G is 1 to 8): their 32-step chains side by side, each chain's sum in a register of its own (named
// variables, not an array: the compiler kept an array in memory and every step then waited for a store). sum[i] is group i's block sums.
// (Round 23, patch 0052: the dwords of a group are made two at a time, q = 0 and 1 from one pair of permutations and q = 2 and 3 from the
// other, just before their steps, instead of all 32 vectors of eight groups first: with the eight sums and the table that was more than the
// 32 vector registers, and the compiler spilled them. Each chain's steps are in the same order: q, then t, then the low nibble, then the high.)
#define VGPU_FP4_EACH(M, q, t) M(0, q, t) M(1, q, t) M(2, q, t) M(3, q, t) M(4, q, t) M(5, q, t) M(6, q, t) M(7, q, t)
template <int G>
__attribute__((target("avx512f,fma"), always_inline)) inline void sums16(const uint8_t* w, const float* xt, __m512* sum) {
  const __m512 tab = _mm512_load_ps(kE2M1);
  const __m512i ia = _mm512_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28, 1, 5, 9, 13, 17, 21, 25, 29);
  const __m512i ib = _mm512_setr_epi32(2, 6, 10, 14, 18, 22, 26, 30, 3, 7, 11, 15, 19, 23, 27, 31);
  __m512 s0 = _mm512_setzero_ps(), s1 = s0, s2 = s0, s3 = s0, s4 = s0, s5 = s0, s6 = s0, s7 = s0;
  __m512i d0[8], d1[8];   // the dwords q = qp and qp + 1 of each group
#define VGPU_FP4_STEP16(i, q, t)                                                                                                       \
  if (i < G) {                                                                                                                         \
    const float* const xp = xt + (i * 32 + (q) * 8 + (t) * 2) * 16;                                                                    \
    const __m512i dd = ((q) & 1) ? d1[i] : d0[i];                                                                                      \
    s##i = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(dd, 8 * (t)), tab), _mm512_loadu_ps(xp), s##i);                     \
    s##i = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(dd, 8 * (t) + 4), tab), _mm512_loadu_ps(xp + 16), s##i);            \
  }
#define VGPU_FP4_Q16(q) VGPU_FP4_EACH(VGPU_FP4_STEP16, q, 0) VGPU_FP4_EACH(VGPU_FP4_STEP16, q, 1) VGPU_FP4_EACH(VGPU_FP4_STEP16, q, 2) VGPU_FP4_EACH(VGPU_FP4_STEP16, q, 3)
  // q = 0 and 1: the bytes 0..7 of each block (what dwords16 made of `ia`); the bytes 2 KiB ahead are asked for here, once per group
#pragma GCC unroll 8
  for (int i = 0; i < G; ++i) {
    const uint8_t* wi = w + i * 256;
    const __m512i z0 = _mm512_loadu_si512(wi), z1 = _mm512_loadu_si512(wi + 64), z2 = _mm512_loadu_si512(wi + 128), z3 = _mm512_loadu_si512(wi + 192);
    const char* const ahead = reinterpret_cast<const char*>(reinterpret_cast<uintptr_t>(wi) + kAhead);   // (an address, not an access)
    _mm_prefetch(ahead, _MM_HINT_T0);
    _mm_prefetch(ahead + 64, _MM_HINT_T0);
    _mm_prefetch(ahead + 128, _MM_HINT_T0);
    _mm_prefetch(ahead + 192, _MM_HINT_T0);
    const __m512i a = _mm512_permutex2var_epi32(z0, ia, z1), c = _mm512_permutex2var_epi32(z2, ia, z3);
    d0[i] = _mm512_shuffle_i64x2(a, c, 0x44);
    d1[i] = _mm512_shuffle_i64x2(a, c, 0xEE);
  }
  VGPU_FP4_Q16(0)
  VGPU_FP4_Q16(1)
  // q = 2 and 3 (`ib`)
#pragma GCC unroll 8
  for (int i = 0; i < G; ++i) {
    const uint8_t* wi = w + i * 256;
    const __m512i z0 = _mm512_loadu_si512(wi), z1 = _mm512_loadu_si512(wi + 64), z2 = _mm512_loadu_si512(wi + 128), z3 = _mm512_loadu_si512(wi + 192);
    const __m512i b = _mm512_permutex2var_epi32(z0, ib, z1), e = _mm512_permutex2var_epi32(z2, ib, z3);
    d0[i] = _mm512_shuffle_i64x2(b, e, 0x44);
    d1[i] = _mm512_shuffle_i64x2(b, e, 0xEE);
  }
  VGPU_FP4_Q16(2)
  VGPU_FP4_Q16(3)
#undef VGPU_FP4_Q16
#undef VGPU_FP4_STEP16
#define VGPU_FP4_OUT(i, q, t) \
  if (i < G) sum[i] = s##i;
  VGPU_FP4_EACH(VGPU_FP4_OUT, 0, 0)
#undef VGPU_FP4_OUT
}

__attribute__((target("avx512f,fma"), always_inline)) inline __m512 scales16(const uint8_t* s) {
  return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s))), 23));
}

// (Round 24, patch 0054: the two lane sums are named registers, not an array the compiler kept on the stack, so each scale step no longer
// waits for a store and a load; and the butterfly is the vector reduction, whose steps add the same pairs, a[L] + a[L ^ o] for the lanes lane
// 0 depends on: an addition gives the same bits with its operands either way round, and a NaN result, whose payload could differ, never
// leaves this file (has_nan sends the launch to the simulator).)
__attribute__((target("avx512f,fma"))) inline float row_avx512(const uint8_t* w, const uint8_t* s, const float* xt, int64_t nb) {
  __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();   // lanes 0..15 (even groups), lanes 16..31 (odd groups)
  const int64_t full = nb / 16;
  int64_t g = 0;
  __m512 sum[8];
  for (; g + 8 <= full; g += 8) {
    sums16<8>(w + g * 256, xt + g * 512, sum);
    acc0 = _mm512_fmadd_ps(sum[0], scales16(s + (g + 0) * 16), acc0);
    acc1 = _mm512_fmadd_ps(sum[1], scales16(s + (g + 1) * 16), acc1);
    acc0 = _mm512_fmadd_ps(sum[2], scales16(s + (g + 2) * 16), acc0);
    acc1 = _mm512_fmadd_ps(sum[3], scales16(s + (g + 3) * 16), acc1);
    acc0 = _mm512_fmadd_ps(sum[4], scales16(s + (g + 4) * 16), acc0);
    acc1 = _mm512_fmadd_ps(sum[5], scales16(s + (g + 5) * 16), acc1);
    acc0 = _mm512_fmadd_ps(sum[6], scales16(s + (g + 6) * 16), acc0);
    acc1 = _mm512_fmadd_ps(sum[7], scales16(s + (g + 7) * 16), acc1);
  }
  if (g + 4 <= full) {
    sums16<4>(w + g * 256, xt + g * 512, sum);
    acc0 = _mm512_fmadd_ps(sum[0], scales16(s + (g + 0) * 16), acc0);
    acc1 = _mm512_fmadd_ps(sum[1], scales16(s + (g + 1) * 16), acc1);
    acc0 = _mm512_fmadd_ps(sum[2], scales16(s + (g + 2) * 16), acc0);
    acc1 = _mm512_fmadd_ps(sum[3], scales16(s + (g + 3) * 16), acc1);
    g += 4;
  }
  for (; g < full; ++g) {   // (g is even here: full - g < 4 groups after whole runs of 8 and 4 from 0)
    sums16<1>(w + g * 256, xt + g * 512, sum);
    if (g & 1) acc1 = _mm512_fmadd_ps(sum[0], scales16(s + g * 16), acc1);
    else acc0 = _mm512_fmadd_ps(sum[0], scales16(s + g * 16), acc0);
  }
  if (const int rest = int(nb - full * 16)) {   // the last blocks: the lanes that have none keep their sum as it is
    alignas(64) uint8_t wb[256] = {};
    alignas(16) uint8_t sb[16] = {};
    std::memcpy(wb, w + g * 256, size_t(rest) * 16);
    std::memcpy(sb, s + g * 16, size_t(rest));
    sums16<1>(wb, xt + g * 512, sum);
    if (g & 1) acc1 = _mm512_mask3_fmadd_ps(sum[0], scales16(sb), acc1, __mmask16((1u << rest) - 1u));
    else acc0 = _mm512_mask3_fmadd_ps(sum[0], scales16(sb), acc0, __mmask16((1u << rest) - 1u));
  }
  // tree32: o = 16 is acc0 + acc1 lane by lane; o = 8, 4, 2, 1 are the halving steps of the reduction
  const __m512 v = _mm512_add_ps(acc0, acc1);
  const __m256 h8 = _mm256_add_ps(_mm512_castps512_ps256(v), _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(v), 1)));
  const __m128 h4 = _mm_add_ps(_mm256_castps256_ps128(h8), _mm256_extractf128_ps(h8, 1));
  const __m128 h2 = _mm_add_ps(h4, _mm_movehl_ps(h4, h4));
  const __m128 h1 = _mm_add_ss(h2, _mm_shuffle_ps(h2, h2, 1));
  return _mm_cvtss_f32(h1);
}

// ---- AVX2 and FMA: 8 lanes to a register ----------------------------------------------------------------------------------------------
// The table is the eight magnitudes (vpermps ymm takes three index bits); the sign is the nibble's bit 3 moved to bit 31.
template <int G>
__attribute__((target("avx2,fma"), always_inline)) inline void sums8(const uint8_t* w, const float* xt, __m256* sum) {
  const __m256 tab = _mm256_load_ps(kE2M1);
  const __m256i sign = _mm256_set1_epi32(int(0x80000000u));
  alignas(32) uint32_t d[8][4][8];
  for (int i = 0; i < G; ++i)
    for (int l = 0; l < 8; ++l)
      for (int q = 0; q < 4; ++q) std::memcpy(&d[i][q][l], w + (i * 8 + l) * 16 + q * 4, 4);
  __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0, s4 = s0, s5 = s0, s6 = s0, s7 = s0;
#define VGPU_FP4_VAL8(v, lo, up) \
  _mm256_or_ps(_mm256_permutevar8x32_ps(tab, _mm256_srli_epi32(v, lo)), _mm256_castsi256_ps(_mm256_and_si256(_mm256_slli_epi32(v, up), sign)))
#define VGPU_FP4_STEP8(i, q, t)                                                                          \
  if (i < G) {                                                                                           \
    const float* const xp = xt + (i * 32 + (q) * 8 + (t) * 2) * 8;                                       \
    const __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(d[i][q]));                     \
    s##i = _mm256_fmadd_ps(VGPU_FP4_VAL8(v, 8 * (t), 28 - 8 * (t)), _mm256_loadu_ps(xp), s##i);          \
    s##i = _mm256_fmadd_ps(VGPU_FP4_VAL8(v, 8 * (t) + 4, 24 - 8 * (t)), _mm256_loadu_ps(xp + 8), s##i);  \
  }
#define VGPU_FP4_Q8(q) VGPU_FP4_EACH(VGPU_FP4_STEP8, q, 0) VGPU_FP4_EACH(VGPU_FP4_STEP8, q, 1) VGPU_FP4_EACH(VGPU_FP4_STEP8, q, 2) VGPU_FP4_EACH(VGPU_FP4_STEP8, q, 3)
  VGPU_FP4_Q8(0)
  VGPU_FP4_Q8(1)
  VGPU_FP4_Q8(2)
  VGPU_FP4_Q8(3)
#undef VGPU_FP4_Q8
#undef VGPU_FP4_STEP8
#undef VGPU_FP4_VAL8
#define VGPU_FP4_OUT(i, q, t) \
  if (i < G) sum[i] = s##i;
  VGPU_FP4_EACH(VGPU_FP4_OUT, 0, 0)
#undef VGPU_FP4_OUT
}

__attribute__((target("avx2,fma"), always_inline)) inline __m256 scales8(const uint8_t* s) {
  return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(s))), 23));
}

__attribute__((target("avx2,fma"))) inline float row_avx2(const uint8_t* w, const uint8_t* s, const float* xt, int64_t nb) {
  __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};   // lanes 8 (g & 3) .. + 7
  const int64_t full = nb / 8;
  int64_t g = 0;
  __m256 sum[8];
  for (; g + 8 <= full; g += 8) {
    sums8<8>(w + g * 128, xt + g * 256, sum);
    for (int i = 0; i < 8; ++i) acc[i & 3] = _mm256_fmadd_ps(sum[i], scales8(s + (g + i) * 8), acc[i & 3]);
  }
  for (; g < full; ++g) {
    sums8<1>(w + g * 128, xt + g * 256, sum);
    acc[g & 3] = _mm256_fmadd_ps(sum[0], scales8(s + g * 8), acc[g & 3]);
  }
  alignas(32) float a[32];
  for (int i = 0; i < 4; ++i) _mm256_store_ps(a + 8 * i, acc[i]);
  if (const int rest = int(nb - full * 8)) {   // the last blocks, one lane at a time from the group's vector of sums
    alignas(32) uint8_t wb[128] = {};
    std::memcpy(wb, w + g * 128, size_t(rest) * 16);
    sums8<1>(wb, xt + g * 256, sum);
    alignas(32) float sv[8];
    _mm256_store_ps(sv, sum[0]);
    for (int l = 0; l < rest; ++l) {
      float& t = a[8 * (g & 3) + l];
      t = _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(sv[l]), _mm_set_ss(scale_of(s[g * 8 + l])), _mm_set_ss(t)));
    }
  }
  return tree32(a);
}

#undef VGPU_FP4_EACH
}  // namespace detail

// The row function for the caps and the lane width it wants of transpose_x; null on a host with neither AVX-512F nor AVX2 with FMA.
inline RowFn pick(const vgpu::simd::turbo::Caps& caps, int* lane_width) {
  if (caps.avx512f && caps.fma) return *lane_width = 16, &detail::row_avx512;
  if (caps.avx2 && caps.fma) return *lane_width = 8, &detail::row_avx2;
  return nullptr;
}
inline void default_mxcsr(unsigned* saved) {
  *saved = _mm_getcsr();
  _mm_setcsr(0x1F80u);   // round to nearest, no flush to zero, no denormals-are-zero, every exception masked: what the formula assumes
}
inline void restore_mxcsr(unsigned saved) { _mm_setcsr(saved); }
#else
inline RowFn pick(const vgpu::simd::turbo::Caps&, int*) { return nullptr; }
inline void default_mxcsr(unsigned*) {}
inline void restore_mxcsr(unsigned) {}
#endif

// The bytes of an operand as MemoryManager::view_run describes them (one piece per 64 KiB chunk), with the pieces that follow one another in
// host memory joined: a matrix written by one copy lies in one arena, so its rows are then read where they are. A row that does cross two
// runs, or lies in a run without bytes (untouched memory reads as zero, a filled chunk as its byte), is put together in the caller's buffer.
class Rows {
 public:
  Rows(const turbo_gemv::Piece* pieces, size_t n) {
    uint64_t at = 0;
    for (size_t i = 0; i < n; ++i) {
      const turbo_gemv::Piece& p = pieces[i];
      if (!runs_.empty()) {
        Run& r = runs_.back();
        if ((r.host && p.host == r.host + r.len) || (!r.host && !p.host && r.fill == p.fill)) {
          r.len += p.len;
          at += p.len;
          continue;
        }
      }
      runs_.push_back(Run{at, p.len, p.host, p.fill});
      at += p.len;
    }
    total_ = at;
  }
  uint64_t bytes() const { return total_; }
  size_t runs() const { return runs_.size(); }
  // `len` bytes from byte `off`: a pointer into the operand, or `buf` filled. `hint` is the caller's own cursor (start it at 0).
  const uint8_t* at(uint64_t off, uint64_t len, uint8_t* buf, size_t* hint) const {
    size_t i = *hint < runs_.size() ? *hint : 0;
    if (runs_[i].start > off) i = 0;
    while (runs_[i].start + runs_[i].len <= off) ++i;
    *hint = i;
    const Run& r = runs_[i];
    if (r.host && off + len <= r.start + r.len) return r.host + (off - r.start);
    uint8_t* d = buf;
    for (uint64_t o = off, left = len; left > 0; ++i) {
      const Run& q = runs_[i];
      const uint64_t n = std::min(left, q.start + q.len - o);
      if (q.host) std::memcpy(d, q.host + (o - q.start), n);
      else std::memset(d, q.fill, n);
      d += n;
      o += n;
      left -= n;
    }
    return buf;
  }

 private:
  struct Run {
    uint64_t start, len;
    const uint8_t* host;
    uint8_t fill;
  };
  std::vector<Run> runs_;
  uint64_t total_ = 0;
};

// y[r] for the rows 0 .. rows - 1 of an [N, K / 2] packed matrix with [N, K / 32] scales (row r at byte r * K / 2 of `w` and r * K / 32 of
// `s`), on up to `threads` host threads. K must be a multiple of 32. Returns false, with `y` unspecified, when the host has no row function
// or an operand is shorter than the rows need.
inline bool gemv(const Rows& w, const Rows& s, const uint16_t* x, int64_t rows, int64_t k, float* y, const vgpu::simd::turbo::Caps& caps,
                 unsigned threads) {
  int lw = 0;
  const RowFn fn = pick(caps, &lw);
  if (!fn || rows <= 0 || k <= 0 || (k & 31)) return false;
  const int64_t nb = k / 32;
  const uint64_t wrow = uint64_t(k) / 2, srow = uint64_t(nb);
  if (w.bytes() < uint64_t(rows) * wrow || s.bytes() < uint64_t(rows) * srow) return false;
  const int64_t groups = (nb + lw - 1) / lw;
  // (64 more floats: a row function reads whole groups of the last, partly filled one)
  std::unique_ptr<float[]> xt(new float[size_t(groups) * 32 * size_t(lw) + 64]);
  transpose_x(x, nb, lw, xt.get());
  // Rows are handed out in runs of about 128 KiB of packed weights: the threads stay evenly loaded and the counter is not what they do.
  const int64_t run_rows = std::max<int64_t>(1, int64_t((128 * 1024) / wrow));
  const int64_t runs = (rows + run_rows - 1) / run_rows;
  std::atomic<int64_t> next{0};
  const auto body = [&] {
    unsigned csr;
    default_mxcsr(&csr);
    std::unique_ptr<uint8_t[]> wb, sb;   // one row put together, made on first need
    size_t wh = 0, sh = 0;
    for (;;) {
      const int64_t t = next.fetch_add(1, std::memory_order_relaxed);
      if (t >= runs) break;
      const int64_t r1 = std::min(rows, (t + 1) * run_rows);
      for (int64_t r = t * run_rows; r < r1; ++r) {
        if (!wb) wb.reset(new uint8_t[wrow + 64]), sb.reset(new uint8_t[srow + 64]);
        y[r] = fn(w.at(uint64_t(r) * wrow, wrow, wb.get(), &wh), s.at(uint64_t(r) * srow, srow, sb.get(), &sh), xt.get(), nb);
      }
    }
    restore_mxcsr(csr);
  };
  const unsigned want = static_cast<unsigned>(std::min<int64_t>(std::max(1u, threads), runs));
  turbo_gemv::Pool::instance().run(want, body);
  return true;
}

inline bool has_nan(const float* y, int64_t n) {
  bool any = false;
  for (int64_t i = 0; i < n; ++i) any |= (y[i] != y[i]);
  return any;
}

}  // namespace vgpu::turbo_fp4
