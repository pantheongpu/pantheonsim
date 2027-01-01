// CPU turbo, the MXFP4 dequantise-and-multiply PREFILL product on the host (round 19, patch 0038, docs/ergo-fp4pre.md).
//
// The kernel this stands in for (turbo/files/tools/bench/kernels/bench_fp4.cu and scripts/r17/fp4_kernel.cuh, `mxfp4_gemm`) computes
// Y[m][n] = sum_k X[m][k] W[n][k] for M tokens: a block of 128 threads dequantises a 64 x 64 tile of W to bfloat16 in shared memory
// (value = bf16_rn(e2m1(nibble) * 2^(scale - 127)), the product in f32, the low nibble of a byte first) and four warps multiply it with
// `wmma` m16n16k16 bf16 against a 32 x 64 tile of X, accumulating in f32 across the whole of K, 16 k at a time. On the simulator a
// `wmma::mma_sync` is two HMMA.16816.F32.BF16, and in turbo an HMMA is the kernel of turbo/files/src/simd/lanes_turbo_tensor.cpp:
//
//   * AVX512-BF16 hosts (frag512_dp): for each element, the 16 products of the instruction in pairs (k = 2i, 2i + 1), each pair through
//     vdpbf16ps: acc = acc + x[2i+1] w[2i+1], then + x[2i] w[2i], each rounded to nearest even, with the instruction's own denormal rule
//     (operands and results flushed). Pairs in k order.
//   * Other hosts and VGPU_TURBO_CPU_LEVEL=avx512 or avx2 (frag512, hmma_avx2): acc = fma(x[k], w[k], acc), k in order.
//
// Either way an output element's sum depends on nothing but its own row of X and column of W, in k order from +0 (the accumulator starts
// as a fill of zeros and is chained from one HMMA to the next in registers), so the tile shapes and the warp split do not enter it. This
// file does the same operations in the same order: the dequantised weights of 64 columns as bf16 pairs ("words", the layout an HMMA B
// register has) in k-pair-major order, and per k pair one vdpbf16ps (or two FMAs) of a broadcast activation word against 16 (8) columns.
// The vdpbf16ps path uses the very instruction the simulator's turbo kernel uses, with the operands in the same pairs, so its denormal
// and rounding behaviour is the simulator's by construction; the FMA path is the plain fused sum. A NaN result's bit pattern is not
// reproduced (has_nan(): the caller then lets the simulator run). tests/unit/test_turbo_fp4_gemm.cpp holds every target to the engine's own
// turbo HMMA kernel chained over K, bit for bit; include/vgpu/sass/fp4_gemm_direct.hpp never uses this before the simulator's own run of a
// launch has given the same bits.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#endif

#include "vgpu/simd/turbo.hpp"
#include "vgpu/simd/turbo_fp4_gemv.hpp"   // Rows, kE2M1, scale_of, bf16_to_f32, default_mxcsr
#include "vgpu/simd/turbo_gemv_mt.hpp"    // Pool

namespace vgpu::turbo_fp4 {

// Which turbo HMMA kernel the simulator runs on these caps (lanes_turbo_tensor.cpp, install_tensor): 0 none this file reproduces.
enum TcKind : int { kTcNone = 0, kTcDp = 1, kTcFma512 = 2, kTcFma256 = 3 };
inline int tc_kind(const vgpu::simd::turbo::Caps& c) {
  if (c.avx512f && c.avx512bw && c.avx512vl && c.avx512dq) return c.avx512bf16 ? kTcDp : kTcFma512;
  if (c.avx2 && c.fma && c.f16c) return kTcFma256;
  return kTcNone;
}

// f32 to bf16, to nearest even, a NaN as 0x7fff: the engine's F2FP.PACK_AB (and turbo's, which keeps subnormals) for the values that occur here.
inline uint16_t f32_to_bf16_rne(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fff;
  u += 0x7fffu + ((u >> 16) & 1u);
  return uint16_t(u >> 16);
}

// The word (bf16 pair: low half the low nibble's value) the kernel puts in shared memory for byte `b` of a block with scale byte `s`.
inline uint32_t weight_word(uint8_t b, uint8_t s) {
  const float sc = scale_of(s);
  const float lo = kE2M1[b & 15] * sc, hi = kE2M1[b >> 4] * sc;   // (f32 products, as the kernel's FMUL: exact but for overflow)
  return uint32_t(f32_to_bf16_rne(lo)) | uint32_t(f32_to_bf16_rne(hi)) << 16;
}
// All 256 x 256 of them, [scale][byte], built once (64 Ki words).
inline const uint32_t* word_table() {
  static const std::unique_ptr<uint32_t[]> t = [] {
    std::unique_ptr<uint32_t[]> v(new uint32_t[65536]);
    for (int s = 0; s < 256; ++s)
      for (int b = 0; b < 256; ++b) v[size_t(s) * 256 + size_t(b)] = weight_word(uint8_t(b), uint8_t(s));
    return v;
  }();
  return t.get();
}

inline constexpr int kPanel = 64;   // columns of W a task dequantises and multiplies (the kernel's BN; any multiple of 16 would give the same bits)

// One panel of 64 columns as words: wt[i * 64 + j] = the pair (2i, 2i + 1) of column n0 + j.
inline bool dequant_panel(const Rows& w, const Rows& s, int64_t n0, int64_t k, uint32_t* wt, uint8_t* wbuf, uint8_t* sbuf, size_t* wh, size_t* sh) {
  const uint32_t* tab = word_table();
  const int64_t nb = k / 32;
  const uint64_t wrow = uint64_t(k) / 2;
  for (int j = 0; j < kPanel; ++j) {
    const uint8_t* wr = w.at(uint64_t(n0 + j) * wrow, wrow, wbuf, wh);
    const uint8_t* sr = s.at(uint64_t(n0 + j) * uint64_t(nb), uint64_t(nb), sbuf, sh);
    for (int64_t b = 0; b < nb; ++b) {
      const uint32_t* t = tab + size_t(sr[b]) * 256;
      uint32_t* d = wt + size_t(b) * 16 * kPanel + j;
      for (int q = 0; q < 16; ++q) d[size_t(q) * kPanel] = t[wr[b * 16 + q]];
    }
  }
  return true;
}

#if defined(__x86_64__) && defined(__GNUC__)
namespace gemm_detail {

// (The loops over rows and vectors are unrolled by pragma: left to itself GCC kept the accumulator array in memory, a load and a store per
// vdpbf16ps, and ran at a third of the speed.)

#define VGPU_FP4G_T512 __attribute__((target("avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512dq")))
#define VGPU_FP4G_TBF16 __attribute__((target("avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512dq,avx512bf16")))
#define VGPU_FP4G_T256 __attribute__((target("avx2,fma,f16c")))

// Rows m0 .. m0 + R - 1 of X (as words, xw[m * kw + i]) against the panel: y[m][n0 + 0..63], k pairs i0 .. i1 - 1, accumulators in/out of y
// (first: start from +0).
template <int R>
VGPU_FP4G_TBF16 inline void block_dp(const uint32_t* xw, int64_t kw, const uint32_t* wt, int64_t i0, int64_t i1, float* y, int64_t ldy, bool first) {
  __m512 acc[R][4];
  #pragma GCC unroll 8
  for (int r = 0; r < R; ++r)
    #pragma GCC unroll 8
    for (int v = 0; v < 4; ++v) acc[r][v] = first ? _mm512_setzero_ps() : _mm512_loadu_ps(y + r * ldy + 16 * v);
  for (int64_t i = i0; i < i1; ++i) {
    const uint32_t* p = wt + i * kPanel;
    const __m512i b0 = _mm512_load_si512(p), b1 = _mm512_load_si512(p + 16), b2 = _mm512_load_si512(p + 32), b3 = _mm512_load_si512(p + 48);
    #pragma GCC unroll 8
    for (int r = 0; r < R; ++r) {
      const __m512i a = _mm512_set1_epi32(int(xw[r * kw + i]));
      acc[r][0] = _mm512_dpbf16_ps(acc[r][0], (__m512bh)a, (__m512bh)b0);
      acc[r][1] = _mm512_dpbf16_ps(acc[r][1], (__m512bh)a, (__m512bh)b1);
      acc[r][2] = _mm512_dpbf16_ps(acc[r][2], (__m512bh)a, (__m512bh)b2);
      acc[r][3] = _mm512_dpbf16_ps(acc[r][3], (__m512bh)a, (__m512bh)b3);
    }
  }
  #pragma GCC unroll 8
  for (int r = 0; r < R; ++r)
    #pragma GCC unroll 8
    for (int v = 0; v < 4; ++v) _mm512_storeu_ps(y + r * ldy + 16 * v, acc[r][v]);
}

template <int R>
VGPU_FP4G_T512 inline void block_fma512(const uint32_t* xw, int64_t kw, const uint32_t* wt, int64_t i0, int64_t i1, float* y, int64_t ldy, bool first) {
  __m512 acc[R][4];
  #pragma GCC unroll 8
  for (int r = 0; r < R; ++r)
    #pragma GCC unroll 8
    for (int v = 0; v < 4; ++v) acc[r][v] = first ? _mm512_setzero_ps() : _mm512_loadu_ps(y + r * ldy + 16 * v);
  const __m512i hi_mask = _mm512_set1_epi32(int(0xffff0000u));
  for (int64_t i = i0; i < i1; ++i) {
    const uint32_t* p = wt + i * kPanel;
    __m512 lo[4], hi[4];
    #pragma GCC unroll 8
    for (int v = 0; v < 4; ++v) {
      const __m512i b = _mm512_load_si512(p + 16 * v);
      lo[v] = _mm512_castsi512_ps(_mm512_slli_epi32(b, 16));
      hi[v] = _mm512_castsi512_ps(_mm512_and_si512(b, hi_mask));
    }
    #pragma GCC unroll 8
    for (int r = 0; r < R; ++r) {
      const uint32_t a = xw[r * kw + i];
      const __m512 alo = _mm512_castsi512_ps(_mm512_set1_epi32(int(a << 16))), ahi = _mm512_castsi512_ps(_mm512_set1_epi32(int(a & 0xffff0000u)));
      #pragma GCC unroll 8
      for (int v = 0; v < 4; ++v) acc[r][v] = _mm512_fmadd_ps(alo, lo[v], acc[r][v]);
      #pragma GCC unroll 8
      for (int v = 0; v < 4; ++v) acc[r][v] = _mm512_fmadd_ps(ahi, hi[v], acc[r][v]);
    }
  }
  #pragma GCC unroll 8
  for (int r = 0; r < R; ++r)
    #pragma GCC unroll 8
    for (int v = 0; v < 4; ++v) _mm512_storeu_ps(y + r * ldy + 16 * v, acc[r][v]);
}

// AVX2: half a panel (32 columns, four vectors) at a time.
template <int R>
VGPU_FP4G_T256 inline void block_fma256(const uint32_t* xw, int64_t kw, const uint32_t* wt, int64_t i0, int64_t i1, float* y, int64_t ldy, bool first,
                                        int half) {
  __m256 acc[R][4];
  #pragma GCC unroll 8
  for (int r = 0; r < R; ++r)
    #pragma GCC unroll 8
    for (int v = 0; v < 4; ++v) acc[r][v] = first ? _mm256_setzero_ps() : _mm256_loadu_ps(y + r * ldy + 32 * half + 8 * v);
  const __m256i hi_mask = _mm256_set1_epi32(int(0xffff0000u));
  for (int64_t i = i0; i < i1; ++i) {
    const uint32_t* p = wt + i * kPanel + 32 * half;
    __m256 lo[4], hi[4];
    #pragma GCC unroll 8
    for (int v = 0; v < 4; ++v) {
      const __m256i b = _mm256_load_si256(reinterpret_cast<const __m256i*>(p + 8 * v));
      lo[v] = _mm256_castsi256_ps(_mm256_slli_epi32(b, 16));
      hi[v] = _mm256_castsi256_ps(_mm256_and_si256(b, hi_mask));
    }
    #pragma GCC unroll 8
    for (int r = 0; r < R; ++r) {
      const uint32_t a = xw[r * kw + i];
      const __m256 alo = _mm256_castsi256_ps(_mm256_set1_epi32(int(a << 16))), ahi = _mm256_castsi256_ps(_mm256_set1_epi32(int(a & 0xffff0000u)));
      #pragma GCC unroll 8
      for (int v = 0; v < 4; ++v) acc[r][v] = _mm256_fmadd_ps(alo, lo[v], acc[r][v]);
      #pragma GCC unroll 8
      for (int v = 0; v < 4; ++v) acc[r][v] = _mm256_fmadd_ps(ahi, hi[v], acc[r][v]);
    }
  }
  #pragma GCC unroll 8
  for (int r = 0; r < R; ++r)
    #pragma GCC unroll 8
    for (int v = 0; v < 4; ++v) _mm256_storeu_ps(y + r * ldy + 32 * half + 8 * v, acc[r][v]);
}

// The panel's words with AVX-512, 16 columns at a time: a column's 16 bytes of a block become 16 words (the nibbles through a 16-entry table of
// the unscaled values' bf16 bits, the scale added to the exponent field of every nonzero value), and a 16 x 16 transposition makes them 16
// rows of the panel. Exact only where no scaled value leaves the normal range: scale bytes 2 to 252 (0.5 x 2^(2 - 127) is the smallest
// normal number, 6 x 2^(252 - 127) under the largest). A block of 16 columns with any other scale byte takes weight_word's table instead.
alignas(64) inline constexpr uint32_t kE2M1Bf16[16] = {0x0000, 0x3f00, 0x3f80, 0x3fc0, 0x4000, 0x4040, 0x4080, 0x40c0,
                                                       0x8000, 0xbf00, 0xbf80, 0xbfc0, 0xc000, 0xc040, 0xc080, 0xc0c0};
VGPU_FP4G_T512 inline void transpose16(__m512i (&r)[16]) {
  __m512i t[16];
  for (int i = 0; i < 16; i += 2) t[i] = _mm512_unpacklo_epi32(r[i], r[i + 1]), t[i + 1] = _mm512_unpackhi_epi32(r[i], r[i + 1]);
  for (int i = 0; i < 16; i += 4) {
    r[i] = _mm512_unpacklo_epi64(t[i], t[i + 2]);
    r[i + 1] = _mm512_unpackhi_epi64(t[i], t[i + 2]);
    r[i + 2] = _mm512_unpacklo_epi64(t[i + 1], t[i + 3]);
    r[i + 3] = _mm512_unpackhi_epi64(t[i + 1], t[i + 3]);
  }
  // Now r[4a + c], 128-bit lane L, holds rows 4a .. 4a + 3 of column 4L + c; row q of the result is lane q / 4 of r[0 + c], r[4 + c],
  // r[8 + c], r[12 + c] with c = q % 4.
  for (int c = 0; c < 4; ++c) {
    const __m512i a0 = _mm512_shuffle_i32x4(r[c], r[4 + c], 0x88), a1 = _mm512_shuffle_i32x4(r[c], r[4 + c], 0xdd);
    const __m512i b0 = _mm512_shuffle_i32x4(r[8 + c], r[12 + c], 0x88), b1 = _mm512_shuffle_i32x4(r[8 + c], r[12 + c], 0xdd);
    t[c] = _mm512_shuffle_i32x4(a0, b0, 0x88);
    t[8 + c] = _mm512_shuffle_i32x4(a0, b0, 0xdd);
    t[4 + c] = _mm512_shuffle_i32x4(a1, b1, 0x88);
    t[12 + c] = _mm512_shuffle_i32x4(a1, b1, 0xdd);
  }
  for (int i = 0; i < 16; ++i) r[i] = t[i];
}
VGPU_FP4G_T512 inline void dequant_panel512(const Rows& w, const Rows& s, int64_t n0, int64_t k, uint32_t* wt, uint8_t* wbuf, uint8_t* sbuf, size_t* wh,
                                            size_t* sh) {
  const uint32_t* tab = word_table();
  const int64_t nb = k / 32;
  const uint64_t wrow = uint64_t(k) / 2;
  const __m512i table = _mm512_load_si512(kE2M1Bf16), low4 = _mm512_set1_epi32(15), mag = _mm512_set1_epi32(0x7fff);
  for (int jb = 0; jb < kPanel; jb += 16) {
    const uint8_t* wr[16];
    const uint8_t* sr[16];
    for (int j = 0; j < 16; ++j) {
      wr[j] = w.at(uint64_t(n0 + jb + j) * wrow, wrow, wbuf + size_t(j) * (wrow + 64), wh);
      sr[j] = s.at(uint64_t(n0 + jb + j) * uint64_t(nb), uint64_t(nb), sbuf + size_t(j) * (uint64_t(nb) + 64), sh);
    }
    for (int64_t b = 0; b < nb; ++b) {
      uint32_t* d = wt + size_t(b) * 16 * kPanel + jb;
      bool plain = true;
      for (int j = 0; j < 16; ++j) plain &= sr[j][b] >= 2 && sr[j][b] <= 252;
      if (!plain) {
        for (int j = 0; j < 16; ++j) {
          const uint32_t* t = tab + size_t(sr[j][b]) * 256;
          for (int q = 0; q < 16; ++q) d[size_t(q) * kPanel + j] = t[wr[j][b * 16 + q]];
        }
        continue;
      }
      __m512i r[16];
#pragma GCC unroll 16
      for (int j = 0; j < 16; ++j) {
        const __m512i bytes = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wr[j] + b * 16)));
        const __m512i e = _mm512_set1_epi32((int(sr[j][b]) - 127) << 7);
        __m512i lo = _mm512_permutexvar_epi32(_mm512_and_si512(bytes, low4), table);
        __m512i hi = _mm512_permutexvar_epi32(_mm512_srli_epi32(bytes, 4), table);
        lo = _mm512_mask_add_epi32(lo, _mm512_test_epi32_mask(lo, mag), lo, e);
        hi = _mm512_mask_add_epi32(hi, _mm512_test_epi32_mask(hi, mag), hi, e);
        r[j] = _mm512_or_si512(lo, _mm512_slli_epi32(hi, 16));
      }
      transpose16(r);
#pragma GCC unroll 16
      for (int q = 0; q < 16; ++q) _mm512_storeu_si512(d + size_t(q) * kPanel, r[q]);
    }
  }
}

#ifndef VGPU_FP4G_KBLOCK
#define VGPU_FP4G_KBLOCK 512
#endif
inline constexpr int64_t kKBlock = VGPU_FP4G_KBLOCK;   // k pairs per pass over a panel (128 KiB of words): the panel's slice stays in L2

// Rows [m0, m1) of the panel, all of K. y points at Y[0][n0] (row stride ldy).
inline void panel_rows(int kind, const uint32_t* xw, int64_t kw, const uint32_t* wt, int64_t m0, int64_t m1, float* y, int64_t ldy) {
  for (int64_t i0 = 0; i0 < kw; i0 += kKBlock) {
    const int64_t i1 = std::min(kw, i0 + kKBlock);
    const bool first = i0 == 0;
    int64_t m = m0;
#ifndef VGPU_FP4G_R6
#define VGPU_FP4G_R6 1
#endif
    if (VGPU_FP4G_R6 && kind != kTcFma256)   // six rows at a time: 24 accumulators and the four weight vectors in registers
      for (; m + 6 <= m1; m += 6) {
        const uint32_t* xr = xw + m * kw;
        float* yr = y + m * ldy;
        if (kind == kTcDp) block_dp<6>(xr, kw, wt, i0, i1, yr, ldy, first);
        else block_fma512<6>(xr, kw, wt, i0, i1, yr, ldy, first);
      }
    for (; m + 4 <= m1; m += 4) {
      const uint32_t* xr = xw + m * kw;
      float* yr = y + m * ldy;
      if (kind == kTcDp) block_dp<4>(xr, kw, wt, i0, i1, yr, ldy, first);
      else if (kind == kTcFma512) block_fma512<4>(xr, kw, wt, i0, i1, yr, ldy, first);
      else block_fma256<2>(xr, kw, wt, i0, i1, yr, ldy, first, 0), block_fma256<2>(xr + 2 * kw, kw, wt, i0, i1, yr + 2 * ldy, ldy, first, 0),
           block_fma256<2>(xr, kw, wt, i0, i1, yr, ldy, first, 1), block_fma256<2>(xr + 2 * kw, kw, wt, i0, i1, yr + 2 * ldy, ldy, first, 1);
    }
    for (; m < m1; ++m) {
      const uint32_t* xr = xw + m * kw;
      float* yr = y + m * ldy;
      if (kind == kTcDp) block_dp<1>(xr, kw, wt, i0, i1, yr, ldy, first);
      else if (kind == kTcFma512) block_fma512<1>(xr, kw, wt, i0, i1, yr, ldy, first);
      else block_fma256<1>(xr, kw, wt, i0, i1, yr, ldy, first, 0), block_fma256<1>(xr, kw, wt, i0, i1, yr, ldy, first, 1);
    }
  }
}

}  // namespace gemm_detail

// ---- Round 24 (patch 0054, docs/ergo-prefill-r24.md): the vdpbf16ps product done with FMAs, where that gives the same bits ---------------
//
// vdpbf16ps (zmm) issues at one every two cycles on Sapphire Rapids, a 512-bit FMA at two a cycle (scripts/r24/dp_peak.cpp on the rig): an
// FMA does half a vdpbf16ps's multiply-adds, so the FMAs do the same products in half the time. Per lane, vdpbf16ps is
//   acc = fma(x.hi, w.hi, acc); acc = fma(x.lo, w.lo, acc)     (round to nearest even; denormal operands read as zero, denormal results flushed)
// with x.hi, w.hi the odd (high) halves of the bf16 pairs: scripts/r24/dp_order_probe.cpp compared the two on 60 million lanes with normal
// operands, exact cancellations and zeros of both signs and found no difference (the other order differs in 23%). The only differences can
// come from the denormal rule and from a product that overflows, so the FMA form is used only where neither can occur, which is decided per
// launch and per panel before anything is computed (fma_twin_ok):
//   * every nonzero x is a normal bf16 (biased exponent E in 1..254: no denormal, infinity or NaN), every scale byte s of the panel is in
//     2..252 (normal, finite weights);
//   * E_min + s_min >= 136: x is a multiple of 2^(E - 134), a weight of 2^(s - 128) (E2M1 values are multiples of 0.5), so every product is a
//     multiple of 2^(E + s - 262) >= 2^-126; by induction so is every partial sum (a sum of such multiples, rounded to a float, is one: below
//     2^24 times the quantum it is exact, above it the float's own spacing is a multiple of the quantum), and a nonzero multiple of 2^-126
//     is a normal number: no denormal anywhere, so the flush rule never acts;
//   * E_max + s_max <= 378: |x| < 2^(E - 126), |w| <= 6 x 2^(s - 127) < 2^(s - 124), so every product is below 2^128 and exact (10 significant
//     bits): no product overflows. (A sum that overflows rounds to infinity in both.)
// Real Ergo prefill: E 107..140, s 117..128 or so; the conditions hold with a margin of about 80 binades. A launch or panel that fails them
// takes the vdpbf16ps path above. VGPU_TURBO_FP4_GEMM_FMA=0 always takes it.
//
// The FMA path also keeps the dequantised panel as floats (the weight's value, exactly the bf16 word's value: E2M1 times 2^(s - 127) has at
// most two significant bits) in chunks of kTwinPairs k pairs that stay in the first-level cache, high halves and low halves apart, and the
// activations as floats. Per chunk and run of R <= 5 rows: 4R accumulators (64 columns), loaded from Y and stored back between chunks (exact),
// the chain of each output in k order as before.

#ifndef VGPU_FP4T_PAIRS
#define VGPU_FP4T_PAIRS 32
#endif
inline constexpr int64_t kTwinPairs = VGPU_FP4T_PAIRS;   // k pairs per chunk: 32 x 128 floats = 16 KiB (two hardware threads share a 48 KiB L1)

// Biased exponent range of the nonzero elements of x (bf16); false when one is denormal, infinite or NaN. (The scalar form: the tests'
// reference; the launch path uses expand_x below, which also widens.)
inline bool x_exponents(const uint16_t* x, int64_t n, int* emin, int* emax) {
  int lo = 255, hi = 0;
  bool bad = false;
  for (int64_t i = 0; i < n; ++i) {
    const int e = (x[i] >> 7) & 0xff;
    if (!(x[i] & 0x7fff)) continue;
    bad |= e == 0 || e == 255;
    lo = std::min(lo, e);
    hi = std::max(hi, e);
  }
  *emin = lo;
  *emax = hi;
  return !bad;
}
// The conditions above for x's range (emin > emax: x is all zeros) and a panel's scale bytes.
inline bool fma_twin_ok(int emin, int emax, int smin, int smax) {
  if (smin < 2 || smax > 252) return false;
  if (emin > emax) return true;   // every product is a zero
  return emin + smin >= 136 && emax + smax <= 378;
}

// x_exponents of M rows of K values, and the rows widened to floats at xf + m * ldx (exact: a bf16 is the high half of its float).
VGPU_FP4G_T512 inline bool expand_x(const uint16_t* x, int64_t M, int64_t K, float* xf, int64_t ldx, int* emin, int* emax) {
  __m512i lo = _mm512_set1_epi16(255), hi = _mm512_setzero_si512();
  __mmask32 bad = 0;
  const __m512i mag = _mm512_set1_epi16(0x7fff), e255 = _mm512_set1_epi16(255);
  for (int64_t m = 0; m < M; ++m) {
    const uint16_t* xs = x + m * K;
    float* xd = xf + m * ldx;
    int64_t i = 0;
    for (; i + 32 <= K; i += 32) {
      const __m512i v = _mm512_loadu_si512(xs + i);
      const __mmask32 nz = _mm512_test_epi16_mask(v, mag);
      const __m512i e = _mm512_and_si512(_mm512_srli_epi16(v, 7), e255);
      bad |= _mm512_mask_cmpeq_epi16_mask(nz, e, _mm512_setzero_si512()) | _mm512_mask_cmpeq_epi16_mask(nz, e, e255);
      lo = _mm512_mask_min_epu16(lo, nz, lo, e);
      hi = _mm512_mask_max_epu16(hi, nz, hi, e);
      _mm512_storeu_ps(xd + i, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_castsi512_si256(v)), 16)));
      _mm512_storeu_ps(xd + i + 16, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(v, 1)), 16)));
    }
    for (; i < K; ++i) {
      const uint32_t u = uint32_t(xs[i]) << 16;
      std::memcpy(xd + i, &u, 4);
    }
  }
  alignas(64) uint16_t l[32], h[32];
  _mm512_store_si512(l, lo);
  _mm512_store_si512(h, hi);
  int a = 255, b = 0;
  for (int j = 0; j < 32; ++j) a = std::min<int>(a, l[j]), b = std::max<int>(b, h[j]);
  int ta = 255, tb = 0;   // the tail columns (K % 32), scalar
  bool tail_ok = true;
  if (K % 32)
    for (int64_t m = 0; m < M; ++m) tail_ok &= x_exponents(x + m * K + (K / 32) * 32, K % 32, &ta, &tb), a = std::min(a, ta), b = std::max(b, tb);
  *emin = a;
  *emax = b;
  return !bad && tail_ok;
}

struct TwinSwitch {
  bool on = true;
  TwinSwitch() {
    if (const char* v = std::getenv("VGPU_TURBO_FP4_GEMM_FMA"); v && v[0] == '0' && !v[1]) on = false;
  }
};
inline bool twin_enabled() {
  static const TwinSwitch s;
  return s.on;
}
// Tasks (a panel and a run of rows) computed in the FMA form and with vdpbf16ps since the process started (for the trace line and the tests).
inline std::atomic<uint64_t>& twin_panels() {
  static std::atomic<uint64_t> n{0};
  return n;
}
inline std::atomic<uint64_t>& dp_panels() {
  static std::atomic<uint64_t> n{0};
  return n;
}

namespace gemm_detail {

#ifndef VGPU_FP4T_AHEAD
#define VGPU_FP4T_AHEAD 0
#endif
#ifndef VGPU_FP4T_HINT
#define VGPU_FP4T_HINT _MM_HINT_T0
#endif
alignas(64) inline constexpr int32_t kTwinIdxA[16] = {0, 4, 8, 12, 16, 20, 24, 28, 0, 4, 8, 12, 16, 20, 24, 28};

// One chunk of a panel as floats: wf[i * 128 + j] = the high half (k = 2 (i0 + i) + 1) of column n0 + j, wf[i * 128 + 64 + j] the low half,
// for i < np (a multiple of 16: whole scale blocks). cols[j] = the packed bytes of column n0 + j (all of K); st + j * nbp = its scale bytes.
// Per 16 columns and block: the 16 x 16 bytes are cut into dwords (dword t of each column: k pairs 4t .. 4t + 3) by two two-source
// permutations, and each pair's nibbles go through vpermps (the low four index bits) on the E2M1 table, times the column's scale.
VGPU_FP4G_T512 inline void twin_chunk(const uint8_t* const* cols, const uint8_t* st, int64_t nbp, int64_t i0, int64_t np, float* wf) {
  const __m512 tab = _mm512_load_ps(kE2M1);
  const __m512i ia = _mm512_load_si512(kTwinIdxA);
  const __m512i soff = _mm512_mullo_epi32(_mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), _mm512_set1_epi32(int(nbp)));
  for (int jb = 0; jb < kPanel; jb += 16) {   // (16 columns through all the chunk's blocks: a column's line holds four blocks)
    for (int64_t ib = 0; ib < np; ib += 16) {
      const int64_t b = (i0 + ib) / 16;   // scale block
#if VGPU_FP4T_AHEAD
      if ((b & 3) == 0)
        for (int j = 0; j < 16; ++j) _mm_prefetch(reinterpret_cast<const char*>(cols[jb + j] + b * 16 + VGPU_FP4T_AHEAD), VGPU_FP4T_HINT);
#endif
      __m512i z[4];
      for (int g = 0; g < 4; ++g) {
        const uint8_t* const* c = cols + jb + 4 * g;
        __m512i v = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(c[0] + b * 16)));
        v = _mm512_mask_broadcast_i32x4(v, 0x00f0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(c[1] + b * 16)));
        v = _mm512_mask_broadcast_i32x4(v, 0x0f00, _mm_loadu_si128(reinterpret_cast<const __m128i*>(c[2] + b * 16)));
        z[g] = _mm512_mask_broadcast_i32x4(v, 0xf000, _mm_loadu_si128(reinterpret_cast<const __m128i*>(c[3] + b * 16)));
      }
      // the 16 columns' scale bytes of block b (a dword gather: st has three bytes of slack at its end), as 2^(s - 127)
      const __m512i sb = _mm512_and_si512(_mm512_i32gather_epi32(soff, st + jb * nbp + b, 1), _mm512_set1_epi32(0xff));
      const __m512 sc = _mm512_castsi512_ps(_mm512_slli_epi32(sb, 23));
      // d[t], lane j: dword t of column jb + j (columns 0..7 from z[0], z[1], 8..15 from z[2], z[3])
      __m512i d[4];
      for (int t = 0; t < 4; ++t) {
        const __m512i idx = _mm512_add_epi32(ia, _mm512_set1_epi32(t));
        const __m512i lo8 = _mm512_permutex2var_epi32(z[0], idx, z[1]), hi8 = _mm512_permutex2var_epi32(z[2], idx, z[3]);
        d[t] = _mm512_mask_blend_epi32(0xff00, lo8, hi8);
      }
      float* o = wf + ib * 128 + jb;
#pragma GCC unroll 16
      for (int q = 0; q < 16; ++q) {
        const __m512i v = (q % 4) ? _mm512_srli_epi32(d[q / 4], 8 * (q % 4)) : d[q / 4];
        _mm512_store_ps(o + q * 128 + 64, _mm512_mul_ps(_mm512_permutexvar_ps(v, tab), sc));                          // low nibble: k even
        _mm512_store_ps(o + q * 128, _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(v, 4), tab), sc));      // high nibble: k odd
      }
    }
  }
}

// Rows m .. m + R - 1 (xf: the activations as floats, row stride ldx) against a chunk: pairs i0 .. i0 + np - 1, Y[m][n0 .. n0 + 63] as the
// accumulators (first: from +0).
template <int R>
VGPU_FP4G_T512 inline void twin_block(const float* xf, int64_t ldx, const float* wf, int64_t i0, int64_t np, float* y, int64_t ldy, bool first) {
  __m512 acc[R][4];
#pragma GCC unroll 8
  for (int r = 0; r < R; ++r)
#pragma GCC unroll 8
    for (int v = 0; v < 4; ++v) acc[r][v] = first ? _mm512_setzero_ps() : _mm512_loadu_ps(y + r * ldy + 16 * v);
  const float* xp = xf + 2 * i0;
  for (int64_t i = 0; i < np; ++i, xp += 2) {
    const float* p = wf + i * 128;
    const __m512 h0 = _mm512_load_ps(p), h1 = _mm512_load_ps(p + 16), h2 = _mm512_load_ps(p + 32), h3 = _mm512_load_ps(p + 48);
    const __m512 l0 = _mm512_load_ps(p + 64), l1 = _mm512_load_ps(p + 80), l2 = _mm512_load_ps(p + 96), l3 = _mm512_load_ps(p + 112);
#pragma GCC unroll 8
    for (int r = 0; r < R; ++r) {
      const __m512 xh = _mm512_set1_ps(xp[r * ldx + 1]), xl = _mm512_set1_ps(xp[r * ldx]);
      acc[r][0] = _mm512_fmadd_ps(xh, h0, acc[r][0]);
      acc[r][1] = _mm512_fmadd_ps(xh, h1, acc[r][1]);
      acc[r][2] = _mm512_fmadd_ps(xh, h2, acc[r][2]);
      acc[r][3] = _mm512_fmadd_ps(xh, h3, acc[r][3]);
      acc[r][0] = _mm512_fmadd_ps(xl, l0, acc[r][0]);
      acc[r][1] = _mm512_fmadd_ps(xl, l1, acc[r][1]);
      acc[r][2] = _mm512_fmadd_ps(xl, l2, acc[r][2]);
      acc[r][3] = _mm512_fmadd_ps(xl, l3, acc[r][3]);
    }
  }
#pragma GCC unroll 8
  for (int r = 0; r < R; ++r)
#pragma GCC unroll 8
    for (int v = 0; v < 4; ++v) _mm512_storeu_ps(y + r * ldy + 16 * v, acc[r][v]);
}

// The smallest and largest of n bytes.
VGPU_FP4G_T512 inline void byte_range(const uint8_t* p, size_t n, int* lo, int* hi) {
  __m512i a = _mm512_set1_epi8(-1), z = _mm512_setzero_si512();
  size_t i = 0;
  for (; i + 64 <= n; i += 64) {
    const __m512i v = _mm512_loadu_si512(p + i);
    a = _mm512_min_epu8(a, v);
    z = _mm512_max_epu8(z, v);
  }
  alignas(64) uint8_t l[64], h[64];
  _mm512_store_si512(l, a);
  _mm512_store_si512(h, z);
  int x = 255, y = 0;
  for (int j = 0; j < 64; ++j) x = std::min<int>(x, l[j]), y = std::max<int>(y, h[j]);
  for (; i < n; ++i) x = std::min<int>(x, p[i]), y = std::max<int>(y, p[i]);
  *lo = x;
  *hi = y;
}

// Rows [m0, m1) of a chunk, in runs of five (the last run 1 to 5 rows).
VGPU_FP4G_T512 inline void twin_rows(const float* xf, int64_t ldx, const float* wf, int64_t i0, int64_t np, int64_t m0, int64_t m1, float* y,
                                     int64_t ldy, bool first) {
  for (int64_t m = m0; m < m1;) {
    const int64_t r = std::min<int64_t>(5, m1 - m);
    const float* xr = xf + m * ldx;
    float* yr = y + m * ldy;
    switch (r) {
      case 5: twin_block<5>(xr, ldx, wf, i0, np, yr, ldy, first); break;
      case 4: twin_block<4>(xr, ldx, wf, i0, np, yr, ldy, first); break;
      case 3: twin_block<3>(xr, ldx, wf, i0, np, yr, ldy, first); break;
      case 2: twin_block<2>(xr, ldx, wf, i0, np, yr, ldy, first); break;
      default: twin_block<1>(xr, ldx, wf, i0, np, yr, ldy, first); break;
    }
    m += r;
  }
}

}  // namespace gemm_detail

// A buffer of at least `bytes` bytes, 64-byte aligned, kept by the calling thread (slot 0 .. 7) and reused by its next call: contents unspecified.
inline void* scratch(int slot, size_t bytes) {
  struct Slot {
    void* p = nullptr;
    size_t n = 0;
  };
  struct Slots {
    Slot s[8];
    ~Slots() {
      for (Slot& x : s) std::free(x.p);
    }
  };
  thread_local Slots slots;
  Slot& s = slots.s[slot];
  if (s.n < bytes) {
    std::free(s.p);
    s.n = (bytes + 4095) / 4096 * 4096;
    s.p = std::aligned_alloc(64, s.n);
  }
  return s.p;
}

// Every row of X, as the kernel's tiles do (gemm() below is the entry point). twin: the FMA form of the vdpbf16ps product where it keeps the
// bits (round 24, above; only for kind kTcDp, and only on panels that pass fma_twin_ok).
inline bool gemm_all_rows(const Rows& w, const Rows& s, const uint16_t* x, int64_t M, int64_t N, int64_t K, float* y, int kind, unsigned threads,
                          bool twin = true) {
  if (kind == kTcNone || M <= 0 || N <= 0 || K <= 0 || (N % kPanel) || (K & 31)) return false;
  if (w.bytes() < uint64_t(N) * uint64_t(K / 2) || s.bytes() < uint64_t(N) * uint64_t(K / 32)) return false;
  const int64_t kw = K / 2, panels = N / kPanel;
  const uint32_t* xw = reinterpret_cast<const uint32_t*>(x);   // (x is 4-byte aligned: the caller's buffer)
  (void)word_table();
  int emin = 255, emax = 0;
  // The activations as floats, rows ldx floats apart: one cache line more than K, so that the rows of a run do not all fall in the same sets of
  // the first-level cache (K is a multiple of 1024 in the Ergo shapes). Kept per calling thread between launches (no page faults per launch).
  const int64_t ldx = K + 16;
  twin = twin && kind == kTcDp && twin_enabled();
  float* const xfp = twin ? static_cast<float*>(scratch(7, size_t(M * ldx) * 4)) : nullptr;
  if (twin) twin = expand_x(x, M, K, xfp, ldx, &emin, &emax);
  // Tasks: a panel and a run of up to `mrun` rows. With few panels for the threads the rows are split too (each task then dequantises its
  // panel again: a sixty-fourth of the work of 64 rows).
  int64_t mrun = M;
  while (mrun > 32 && panels * ((M + mrun - 1) / mrun) < int64_t(threads) * 2) mrun = (mrun + 1) / 2;
  const int64_t mruns = (M + mrun - 1) / mrun, tasks = panels * mruns;
  std::atomic<int64_t> next{0};
  const int64_t nb = K / 32;
  const auto body = [&] {
    unsigned csr;
    default_mxcsr(&csr);
    // (every buffer is kept per thread between launches, round 24: allocated per launch, the large ones were fresh mappings each time, their
    // first touch a page fault and their release a TLB shootdown on every core the process runs on)
    uint32_t* const wt = static_cast<uint32_t*>(scratch(0, size_t(kw) * kPanel * 4));
    float* const wf = static_cast<float*>(scratch(1, size_t(kTwinPairs) * 2 * kPanel * 4));
    float* const yb = static_cast<float*>(scratch(2, size_t(mrun) * kPanel * 4));
    uint8_t* const wb = static_cast<uint8_t*>(scratch(3, 16 * (size_t(kw) + 64)));
    uint8_t* const sb = static_cast<uint8_t*>(scratch(4, 16 * (size_t(K / 32) + 64)));
    uint8_t* const wb64 = static_cast<uint8_t*>(scratch(5, size_t(kPanel) * (size_t(kw) + 64)));
    uint8_t* const st = static_cast<uint8_t*>(scratch(6, size_t(nb) * kPanel + 64));
    size_t wh = 0, sh = 0;
    for (;;) {
      const int64_t t = next.fetch_add(1, std::memory_order_relaxed);
      if (t >= tasks) break;
      const int64_t p = t / mruns, mr = t % mruns, m0 = mr * mrun, m1 = std::min(M, (mr + 1) * mrun);
      if (twin) {   // the panel's scale bytes (column j at st + j * nb) and their range: the FMA form or not, for the whole panel
        for (int j = 0; j < kPanel; ++j)
          std::memcpy(st + size_t(j) * size_t(nb), s.at(uint64_t(p * kPanel + j) * uint64_t(nb), uint64_t(nb), sb, &sh), size_t(nb));
        int smin = 255, smax = 0;
        gemm_detail::byte_range(st, size_t(nb) * kPanel, &smin, &smax);
        if (fma_twin_ok(emin, emax, smin, smax)) {
          twin_panels().fetch_add(1, std::memory_order_relaxed);
          const uint8_t* cols[kPanel];
          for (int j = 0; j < kPanel; ++j) cols[j] = w.at(uint64_t(p * kPanel + j) * uint64_t(kw), uint64_t(kw), wb64 + size_t(j) * (size_t(kw) + 64), &wh);
          // (the accumulators of the rows live in a contiguous buffer between chunks: Y's rows are N floats apart, a multiple of 4 KiB in the
          // Ergo shapes, and its lines then all fall in the same few sets of the first-level cache)
          for (int64_t i0 = 0; i0 < kw; i0 += kTwinPairs) {
            const int64_t np = std::min(kTwinPairs, kw - i0);
            gemm_detail::twin_chunk(cols, st, nb, i0, np, wf);
            gemm_detail::twin_rows(xfp + m0 * ldx, ldx, wf, i0, np, 0, m1 - m0, yb, kPanel, i0 == 0);
          }
          for (int64_t m = m0; m < m1; ++m) std::memcpy(y + m * N + p * kPanel, yb + (m - m0) * kPanel, kPanel * 4);
          continue;
        }
      }
      if (kind == kTcDp) dp_panels().fetch_add(1, std::memory_order_relaxed);
      if (kind == kTcFma256) dequant_panel(w, s, p * kPanel, K, wt, wb, sb, &wh, &sh);
      else gemm_detail::dequant_panel512(w, s, p * kPanel, K, wt, wb, sb, &wh, &sh);
      gemm_detail::panel_rows(kind, xw, kw, wt, m0, m1, y + p * kPanel, N);
    }
    restore_mxcsr(csr);
  };
  const unsigned want = static_cast<unsigned>(std::min<int64_t>(std::max(1u, threads), tasks));
  turbo_gemv::Pool::instance().run(want, body);
  return true;
}

// Round 23 (docs/ergo-profile-r23.md, "Patch 0052"): rows of X whose bits are all zero. A prefill launch pads each expert's rows with zero
// rows up to the kernel's 32-row tile (the real Ergo prefill: about 18 real rows of 32, so at least 43% of the rows). An output element
// depends on nothing but its own row of X and column of W (above), so every all-zero row of X has the same output row: it is computed once,
// for one zero row put after the others, by the same code, and copied to every zero row. That keeps the bits in every case, including the
// ones where a zero row's output is not +0 (an infinite weight word, scale byte 255 or a product over the bf16 range: 0 x inf is a NaN, which
// the caller then sends back to the simulator as before). Only the other rows and the one zero row are multiplied.
inline bool gemm(const Rows& w, const Rows& s, const uint16_t* x, int64_t M, int64_t N, int64_t K, float* y, int kind, unsigned threads,
                 bool skip_zero_rows = true) {
  if (!skip_zero_rows || M <= 1 || K <= 0 || (K & 31)) return gemm_all_rows(w, s, x, M, N, K, y, kind, threads);
  std::vector<int64_t> keep;   // the rows with a nonzero bit, in order
  keep.reserve(size_t(M));
  const int64_t kw = K / 2;   // words (bf16 pairs) of a row
  const uint32_t* xw = reinterpret_cast<const uint32_t*>(x);
  for (int64_t m = 0; m < M; ++m) {
    const uint32_t* r = xw + m * kw;
    uint32_t any = 0;
    for (int64_t i = 0; i < kw; ++i) any |= r[i];
    if (any) keep.push_back(m);
  }
  const int64_t nz = int64_t(keep.size());
  if (nz == M || nz + 1 >= M) return gemm_all_rows(w, s, x, M, N, K, y, kind, threads);   // nothing to gain
  // the kept rows, then one zero row (buffers kept per calling thread: round 24, no page faults per launch)
  thread_local std::vector<uint16_t> tl_xc;
  thread_local std::vector<float> tl_yc;
  std::vector<uint16_t>& xc = tl_xc;
  std::vector<float>& yc = tl_yc;
  if (xc.size() < size_t(nz + 1) * size_t(K) + 32) xc.resize(size_t(nz + 1) * size_t(K) + 32);
  if (yc.size() < size_t(nz + 1) * size_t(N)) yc.resize(size_t(nz + 1) * size_t(N));
  for (int64_t i = 0; i < nz; ++i) std::memcpy(&xc[size_t(i) * size_t(K)], x + keep[size_t(i)] * K, size_t(K) * 2);
  std::memset(&xc[size_t(nz) * size_t(K)], 0, size_t(K) * 2);
  if (!gemm_all_rows(w, s, xc.data(), nz + 1, N, K, yc.data(), kind, threads)) return false;
  const float* zr = &yc[size_t(nz) * size_t(N)];
  int64_t i = 0;
  for (int64_t m = 0; m < M; ++m) {
    const bool kept = i < nz && keep[size_t(i)] == m;
    std::memcpy(y + m * N, kept ? &yc[size_t(i) * size_t(N)] : zr, size_t(N) * 4);
    i += kept;
  }
  return true;
}
#else
inline bool gemm(const Rows&, const Rows&, const uint16_t*, int64_t, int64_t, int64_t, float*, int, unsigned, bool = true) { return false; }
#endif

}  // namespace vgpu::turbo_fp4
