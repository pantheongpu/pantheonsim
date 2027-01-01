// CPU turbo, scaled-dot-product attention over 16-bit operands (patch 0026, docs/ergo-gattn.md): one attention operation with half or bfloat16
// Q, K and V, grouped-query heads, any number of query rows, every key of the context (or the band of keys a mask keeps). Enterprise only; the
// cuDNN shim calls it under `--mode turbo` for the graph API's SDPA node when the work is large enough.
//
// What it replaces: the exact host path copies K and V out of device memory whole, turns every element into a double, and computes the scores,
// the softmax and the product with V as strict double chains on one thread per (batch, head). Here K and V are streamed out of device memory in
// chunks that are copied once, widened to float a block of 256 keys at a time (a block stays in the second-level cache and serves every query
// head of its key/value head), and the two products are single-precision FMAs, 16 lanes wide, over the host's threads.
//
// The arithmetic, exactly (it is a fixed function of the shapes: the same bits at every instruction-set level, thread count and chunk size):
//   score(i, j) = float(double(dot(q_i, k_j)) * scale), dot = the 16-lane sum below (lane l of accumulator v mod 4 takes element 16 v + l, the
//                 accumulators are added as (a0 + a1) + (a2 + a3) and the 16 lanes as halves: 8 + 8, 4 + 4, 2 + 2, 1 + 1);
//   p(i, j)     = the exact path's softmax on those scores (double max, double exp, a double sum in key order, a double division), rounded to
//                 the I/O type through float as the exact path rounds it;
//   out(i, e)   = the double sum, over the blocks of 256 keys in key order (blocks start at multiples of 256 of the key index), of the float
//                 chain  acc = acc + p(i, j) * v(j, e)  over the block's keys in order, each chain starting at +0.
// Every product above is exact in float (two operands of at most 11 significant bits), so a fused multiply-add and a multiply followed by an add
// give the same bits, and the scalar definition (detail::*_ref) is what every target computes.
//
// Against the exact path: the scores differ in the last bits of a float (a 16-lane float sum for a double chain), which moves a probability
// across a rounding boundary of the I/O type now and then, and the product with V is a blocked float/double sum for a double chain. An output
// element can therefore differ in its last bit (docs/ergo-gattn.md has the measured counts). Values never change class: an operand that is not
// finite (a NaN or an infinity anywhere in Q, or in the keys read of K or V) makes attention() return false, and the caller runs the exact path.
//
// Targets (from vgpu::simd::turbo::detect(), never per call): AVX-512 (F, BW, VL, DQ) or AVX2 + FMA + F16C. A host below that gets no functions
// (pick() returns null) and the caller keeps the exact path.
#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <vector>

#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#endif
#if defined(__linux__)
#include <sys/mman.h>
#endif

#include "vgpu/simd/fp16.hpp"
#include "vgpu/simd/turbo.hpp"
#include "vgpu/simd/turbo_vexp.hpp"

namespace vgpu::turbo_sdpa {

enum class Fmt { Bf16, F16 };

// Keys per block: the unit of the widening, and of the float chains of the product with V. Part of the arithmetic (do not change it without
// docs/ergo-gattn.md): 256 keys of head dimension 128 are 128 KiB of floats.
constexpr int64_t kKeyBlock = 256;

// A head dimension rounded up to whole 16-lane vectors; the widened rows are zero beyond the dimension.
inline int64_t padded(int64_t d) { return (d + 15) / 16 * 16; }

struct Fns {
  const char* name;
  // n 16-bit elements to floats (exact). Returns whether every element is finite.
  bool (*widen)(const uint16_t* src, float* dst, int64_t n);
  // out[j] = dot(q, k + j * dp) for j < nk; q and the rows of k are dp floats (dp a multiple of 16).
  void (*dots)(const float* q, const float* k, int64_t dp, int64_t nk, float* out);
  // acc[e] = (((acc[e] + p[0] * v[e]) + p[1] * v[dp + e]) + ...) over j < nk, for e < dp.
  void (*mix)(const float* p, const float* v, int64_t dp, int64_t nk, float* acc);
  // out[j] = e[j] / z rounded to float and then to the I/O type (to nearest even, as the exact path rounds a probability), as a float; j < n.
  void (*probs)(const double* e, double z, int64_t n, float* out);
  // Round 25 (docs/ergo-prefill-r25.md; AVX-512 only, null elsewhere): the same arithmetic as dots and mix, with fewer passes over the cache.
  //   kt_pack(k, dp, nk, kt)   the nk rows of k (dp floats each) as tiles of 16 keys: tile t, element e, lane l = k[(16 t + l) dp + e]
  //                            (0 for keys past nk); ceil(nk / 16) * 16 * dp floats
  //   dots_rows(q, o, rows, kt, dp, nk, scale)   o[r][j] = float(double(dots(q[r], key j)) * scale) for r < rows, j < nk, from the packed
  //                            keys (rows in groups that stay in L1 with a tile of keys)
  //   mix_rows(p, rows, v, dp, nk, acc)   for r < rows: acc[r][e] = mix(p[r], v, dp, nk) from a zeroed accumulator, e < dp
  void (*kt_pack)(const float* k, int64_t dp, int64_t nk, float* kt) = nullptr;
  void (*dots_rows)(const float* const* q, float* const* o, int64_t rows, const float* kt, int64_t dp, int64_t nk, double scale) = nullptr;
  void (*mix_rows)(const float* const* p, int rows, const float* v, int64_t dp, int64_t nk, float* const* acc) = nullptr;
};

namespace detail {

// ---- the definition of the arithmetic (also what the unit test holds every target to, bit for bit) ----

template <Fmt F>
inline bool widen_ref(const uint16_t* src, float* dst, int64_t n) {
  bool finite = true;
  for (int64_t i = 0; i < n; ++i) {
    const uint16_t h = src[i];
    if constexpr (F == Fmt::F16) {
      dst[i] = vgpu::simd::f16_to_f32(h);
      finite = finite && (h & 0x7C00u) != 0x7C00u;
    } else {
      dst[i] = vgpu::simd::bf16_to_f32(h);
      finite = finite && (h & 0x7F80u) != 0x7F80u;
    }
  }
  return finite;
}

inline void dots_ref(const float* q, const float* k, int64_t dp, int64_t nk, float* out) {
  const int64_t nv = dp / 16;
  for (int64_t j = 0; j < nk; ++j) {
    const float* kr = k + j * dp;
    float a[4][16] = {};
    for (int64_t v = 0; v < nv; ++v)
      for (int l = 0; l < 16; ++l) a[v & 3][l] = a[v & 3][l] + q[16 * v + l] * kr[16 * v + l];
    float t[16], u[8], w[4];
    for (int l = 0; l < 16; ++l) t[l] = (a[0][l] + a[1][l]) + (a[2][l] + a[3][l]);
    for (int l = 0; l < 8; ++l) u[l] = t[l] + t[l + 8];
    for (int l = 0; l < 4; ++l) w[l] = u[l] + u[l + 4];
    out[j] = (w[0] + w[2]) + (w[1] + w[3]);
  }
}

inline void mix_ref(const float* p, const float* v, int64_t dp, int64_t nk, float* acc) {
  for (int64_t e = 0; e < dp; ++e) {
    float a = acc[e];
    for (int64_t j = 0; j < nk; ++j) a = a + p[j] * v[j * dp + e];
    acc[e] = a;
  }
}

// A probability rounded to the I/O type and read back, as the exact path does it (nvidia/src/cudnn_common.cpp, encode: through float).
inline float p_io(Fmt f, double y) {
  const float x = static_cast<float>(y);
  return f == Fmt::F16 ? vgpu::simd::f16_to_f32(vgpu::simd::f32_to_f16_bits(x)) : vgpu::simd::bf16_to_f32(vgpu::simd::f32_to_bf16_bits(x));
}
template <Fmt F>
inline void probs_ref(const double* e, double z, int64_t n, float* out) {
  for (int64_t j = 0; j < n; ++j) out[j] = p_io(F, e[j] / z);
}

#if defined(__x86_64__) && defined(__GNUC__)

#define VGPU_SDPA_T512 __attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,fma,f16c")))
#define VGPU_SDPA_T256 __attribute__((target("avx2,fma,f16c")))

// ---- AVX-512 ----

template <Fmt F>
VGPU_SDPA_T512 bool widen_avx512(const uint16_t* src, float* dst, int64_t n) {
  const __m256i em = _mm256_set1_epi16(F == Fmt::F16 ? short(0x7C00) : short(0x7F80));
  __m256i bad = _mm256_setzero_si256();
  int64_t i = 0;
  for (; i + 16 <= n; i += 16) {
    const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
    bad = _mm256_or_si256(bad, _mm256_cmpeq_epi16(_mm256_and_si256(raw, em), em));
    if constexpr (F == Fmt::F16) _mm512_storeu_ps(dst + i, _mm512_cvtph_ps(raw));
    else _mm512_storeu_ps(dst + i, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(raw), 16)));
  }
  bool finite = _mm256_testz_si256(bad, bad) != 0;
  if (i < n) finite = widen_ref<F>(src + i, dst + i, n - i) && finite;
  return finite;
}

VGPU_SDPA_T512 inline float lanes_sum512(__m512 t) {
  const __m256 u = _mm256_add_ps(_mm512_castps512_ps256(t), _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(t), 1)));
  __m128 h = _mm_add_ps(_mm256_castps256_ps128(u), _mm256_extractf128_ps(u, 1));
  h = _mm_add_ps(h, _mm_movehl_ps(h, h));
  h = _mm_add_ss(h, _mm_shuffle_ps(h, h, 1));
  return _mm_cvtss_f32(h);
}

VGPU_SDPA_T512 void dots_avx512(const float* q, const float* k, int64_t dp, int64_t nk, float* out) {
  const int64_t nv = dp / 16;
  if (nv == 8) {   // head dimension 113 to 128: the query stays in registers
    const __m512 q0 = _mm512_loadu_ps(q), q1 = _mm512_loadu_ps(q + 16), q2 = _mm512_loadu_ps(q + 32), q3 = _mm512_loadu_ps(q + 48),
                 q4 = _mm512_loadu_ps(q + 64), q5 = _mm512_loadu_ps(q + 80), q6 = _mm512_loadu_ps(q + 96), q7 = _mm512_loadu_ps(q + 112);
    for (int64_t j = 0; j < nk; ++j) {
      const float* kr = k + j * 128;
      // (from +0, as the definition: a product that is -0 leaves the accumulator +0)
      const __m512 z = _mm512_setzero_ps();
      __m512 a0 = _mm512_fmadd_ps(q0, _mm512_loadu_ps(kr), z), a1 = _mm512_fmadd_ps(q1, _mm512_loadu_ps(kr + 16), z);
      __m512 a2 = _mm512_fmadd_ps(q2, _mm512_loadu_ps(kr + 32), z), a3 = _mm512_fmadd_ps(q3, _mm512_loadu_ps(kr + 48), z);
      a0 = _mm512_fmadd_ps(q4, _mm512_loadu_ps(kr + 64), a0);
      a1 = _mm512_fmadd_ps(q5, _mm512_loadu_ps(kr + 80), a1);
      a2 = _mm512_fmadd_ps(q6, _mm512_loadu_ps(kr + 96), a2);
      a3 = _mm512_fmadd_ps(q7, _mm512_loadu_ps(kr + 112), a3);
      out[j] = lanes_sum512(_mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3)));
    }
    return;
  }
  for (int64_t j = 0; j < nk; ++j) {
    const float* kr = k + j * dp;
    __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    int64_t v = 0;
    for (; v + 4 <= nv; v += 4) {
      a0 = _mm512_fmadd_ps(_mm512_loadu_ps(q + 16 * v), _mm512_loadu_ps(kr + 16 * v), a0);
      a1 = _mm512_fmadd_ps(_mm512_loadu_ps(q + 16 * v + 16), _mm512_loadu_ps(kr + 16 * v + 16), a1);
      a2 = _mm512_fmadd_ps(_mm512_loadu_ps(q + 16 * v + 32), _mm512_loadu_ps(kr + 16 * v + 32), a2);
      a3 = _mm512_fmadd_ps(_mm512_loadu_ps(q + 16 * v + 48), _mm512_loadu_ps(kr + 16 * v + 48), a3);
    }
    if (v < nv) a0 = _mm512_fmadd_ps(_mm512_loadu_ps(q + 16 * v), _mm512_loadu_ps(kr + 16 * v), a0);
    if (v + 1 < nv) a1 = _mm512_fmadd_ps(_mm512_loadu_ps(q + 16 * v + 16), _mm512_loadu_ps(kr + 16 * v + 16), a1);
    if (v + 2 < nv) a2 = _mm512_fmadd_ps(_mm512_loadu_ps(q + 16 * v + 32), _mm512_loadu_ps(kr + 16 * v + 32), a2);
    out[j] = lanes_sum512(_mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3)));
  }
}

VGPU_SDPA_T512 void mix_avx512(const float* p, const float* v, int64_t dp, int64_t nk, float* acc) {
  const int64_t nv = dp / 16;
  int64_t c = 0;
  for (; c + 8 <= nv; c += 8) {
    float* a = acc + 16 * c;
    __m512 a0 = _mm512_loadu_ps(a), a1 = _mm512_loadu_ps(a + 16), a2 = _mm512_loadu_ps(a + 32), a3 = _mm512_loadu_ps(a + 48),
           a4 = _mm512_loadu_ps(a + 64), a5 = _mm512_loadu_ps(a + 80), a6 = _mm512_loadu_ps(a + 96), a7 = _mm512_loadu_ps(a + 112);
    const float* r = v + 16 * c;
    for (int64_t j = 0; j < nk; ++j, r += dp) {
      const __m512 pj = _mm512_set1_ps(p[j]);
      a0 = _mm512_fmadd_ps(pj, _mm512_loadu_ps(r), a0);
      a1 = _mm512_fmadd_ps(pj, _mm512_loadu_ps(r + 16), a1);
      a2 = _mm512_fmadd_ps(pj, _mm512_loadu_ps(r + 32), a2);
      a3 = _mm512_fmadd_ps(pj, _mm512_loadu_ps(r + 48), a3);
      a4 = _mm512_fmadd_ps(pj, _mm512_loadu_ps(r + 64), a4);
      a5 = _mm512_fmadd_ps(pj, _mm512_loadu_ps(r + 80), a5);
      a6 = _mm512_fmadd_ps(pj, _mm512_loadu_ps(r + 96), a6);
      a7 = _mm512_fmadd_ps(pj, _mm512_loadu_ps(r + 112), a7);
    }
    _mm512_storeu_ps(a, a0), _mm512_storeu_ps(a + 16, a1), _mm512_storeu_ps(a + 32, a2), _mm512_storeu_ps(a + 48, a3);
    _mm512_storeu_ps(a + 64, a4), _mm512_storeu_ps(a + 80, a5), _mm512_storeu_ps(a + 96, a6), _mm512_storeu_ps(a + 112, a7);
  }
  for (; c < nv; ++c) {
    __m512 a0 = _mm512_loadu_ps(acc + 16 * c);
    const float* r = v + 16 * c;
    for (int64_t j = 0; j < nk; ++j, r += dp) a0 = _mm512_fmadd_ps(_mm512_set1_ps(p[j]), _mm512_loadu_ps(r), a0);
    _mm512_storeu_ps(acc + 16 * c, a0);
  }
}

template <Fmt F>
VGPU_SDPA_T512 void probs_avx512(const double* e, double z, int64_t n, float* out) {
  const __m512d zv = _mm512_set1_pd(z);
  int64_t j = 0;
  for (; j + 8 <= n; j += 8) {
    const __m256 x = _mm512_cvtpd_ps(_mm512_div_pd(_mm512_loadu_pd(e + j), zv));
    if constexpr (F == Fmt::F16) {
      _mm256_storeu_ps(out + j, _mm256_cvtph_ps(_mm256_cvtps_ph(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
    } else {
      __m256i b = _mm256_castps_si256(x);
      b = _mm256_add_epi32(b, _mm256_add_epi32(_mm256_set1_epi32(0x7FFF), _mm256_and_si256(_mm256_srli_epi32(b, 16), _mm256_set1_epi32(1))));
      _mm256_storeu_ps(out + j, _mm256_castsi256_ps(_mm256_and_si256(b, _mm256_set1_epi32(int(0xFFFF0000u)))));
    }
  }
  if (j < n) probs_ref<F>(e + j, z, n - j, out + j);
}

// ---- Round 25 (docs/ergo-prefill-r25.md): the definition's dots and mix again, laid out for a prefill chunk ----
// The scores of a 512-row prefill chunk read each key block once per query row (128 KiB of floats, from the second-level cache) and reduce
// every score across lanes; the product with V reads the V block once per query row. Here the keys are packed 16 to a tile so that the 16
// lanes of a vector are 16 keys: lane l of the definition's four accumulators becomes the four vectors A0..A3 of step l, whose lanes are the
// 16 keys, and the definition's reduction (t = (a0 + a1) + (a2 + a3) lane by lane, then u = t[l] + t[l + 8], w = u[l] + u[l + 4],
// (w0 + w2) + (w1 + w3)) becomes additions of whole vectors in the same pairs; a tile (8 KiB at d 128) stays in L1 while the rows pass it.
// The product with V keeps up to twelve rows' chains in registers over 32 columns of the block at a time, so each element of V read serves
// twelve rows. Every chain is the definition's, operand for operand and in order; only which values share a register changes.

VGPU_SDPA_T512 void kt_pack_avx512(const float* k, int64_t dp, int64_t nk, float* kt) {
  const int64_t tiles = (nk + 15) / 16;
  for (int64_t t = 0; t < tiles; ++t) {
    const int64_t n = std::min<int64_t>(16, nk - 16 * t);
    const __mmask16 m = static_cast<__mmask16>((1u << n) - 1u);
    const __m512i idx = _mm512_mullo_epi32(_mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), _mm512_set1_epi32(int(dp)));
    const float* src = k + 16 * t * dp;
    float* dst = kt + t * dp * 16;
    for (int64_t e = 0; e < dp; ++e) _mm512_storeu_ps(dst + e * 16, _mm512_mask_i32gather_ps(_mm512_setzero_ps(), m, idx, src + e, 4));
  }
}

// Lane l of the definition for R rows at once: its four accumulators per row, one vector of 16 keys each, over the steps v of the head
// dimension (accumulator v mod 4, from +0, in order of v), then (a0 + a1) + (a2 + a3), the definition's t[l]. Each packed key vector is
// loaded once for the R rows.
template <int R>
struct Rows {
  __m512 x[R];
};
template <int NV, int R>
__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,fma,f16c"), always_inline)) inline Rows<R> lane_r(const float* const* q, const float* T,
                                                                                                             int64_t nv_rt, int l) {
  const int64_t nv = NV ? NV : nv_rt;
  __m512 a[R][4];
#pragma GCC unroll 4
  for (int r = 0; r < R; ++r)
#pragma GCC unroll 4
    for (int c = 0; c < 4; ++c) a[r][c] = _mm512_setzero_ps();
#pragma GCC unroll 16
  for (int64_t v = 0; v < nv; ++v) {
    const __m512 kv = _mm512_loadu_ps(T + (16 * v + l) * 16);
#pragma GCC unroll 4
    for (int r = 0; r < R; ++r) a[r][v & 3] = _mm512_fmadd_ps(_mm512_set1_ps(q[r][16 * v + l]), kv, a[r][v & 3]);
  }
  Rows<R> out;
#pragma GCC unroll 4
  for (int r = 0; r < R; ++r) out.x[r] = _mm512_add_ps(_mm512_add_ps(a[r][0], a[r][1]), _mm512_add_ps(a[r][2], a[r][3]));
  return out;
}

VGPU_SDPA_T512 inline void store_scaled(__m512 o, double scale, int64_t n, float* out) {
  const __m512d sc = _mm512_set1_pd(scale);
  const __m256 lo = _mm512_cvtpd_ps(_mm512_mul_pd(_mm512_cvtps_pd(_mm512_castps512_ps256(o)), sc));
  const __m256 hi = _mm512_cvtpd_ps(_mm512_mul_pd(_mm512_cvtps_pd(_mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(o), 1))), sc));
  const __m512 r = _mm512_insertf32x8(_mm512_castps256_ps512(lo), hi, 1);
  _mm512_mask_storeu_ps(out, static_cast<__mmask16>(n >= 16 ? 0xffffu : (1u << n) - 1u), r);
}

// The definition's reduction of the sixteen t[l] in its pairs: w[l] = (t[l] + t[l + 8]) + (t[l + 4] + t[l + 12]) for l < 4 (u[l] + u[l + 4]),
// then (w0 + w2) + (w1 + w3); taken lane by lane in the order l, l + 8, l + 4, l + 12 so that only the w stay live.
// The definition's reduction of the sixteen t[l] in its pairs: w[l] = (t[l] + t[l + 8]) + (t[l + 4] + t[l + 12]) for l < 4 (u[l] + u[l + 4]),
// then (w0 + w2) + (w1 + w3); taken in the order l, l + 8, l + 4, l + 12 so that only the w stay live. R rows (1 to 4) against one tile.
template <int NV, int R>
VGPU_SDPA_T512 void tile_r(const float* const* q, const float* T, int64_t nv, int64_t n, double scale, float* const* o, int64_t off) {
  __m512 w[4][R];
#pragma GCC unroll 1   // (one l at a time: unrolled, the compiler interleaves all sixteen lanes and spills most of them)
  for (int l = 0; l < 4; ++l) {
    const Rows<R> x = lane_r<NV, R>(q, T, nv, l), y = lane_r<NV, R>(q, T, nv, l + 8);
    __m512 u[R];
#pragma GCC unroll 4
    for (int r = 0; r < R; ++r) u[r] = _mm512_add_ps(x.x[r], y.x[r]);
    const Rows<R> x2 = lane_r<NV, R>(q, T, nv, l + 4), y2 = lane_r<NV, R>(q, T, nv, l + 12);
#pragma GCC unroll 4
    for (int r = 0; r < R; ++r) w[l][r] = _mm512_add_ps(u[r], _mm512_add_ps(x2.x[r], y2.x[r]));
  }
#pragma GCC unroll 4
  for (int r = 0; r < R; ++r) store_scaled(_mm512_add_ps(_mm512_add_ps(w[0][r], w[2][r]), _mm512_add_ps(w[1][r], w[3][r])), scale, n, o[r] + off);
}

// Rows in groups of kDotRows (16 KiB of queries at d 128) and, inside a group, a tile of 16 keys (8 KiB) at a time against every row of the
// group, four rows at a time: the tile and the group's queries stay in L1 (with room for the core's other hardware thread).
constexpr int64_t kDotRows = 32;
template <int NV>
VGPU_SDPA_T512 void dots_rows_t(const float* const* q, float* const* o, int64_t rows, const float* kt, int64_t dp, int64_t nk, double scale) {
  const int64_t nv = dp / 16, tiles = (nk + 15) / 16;
  for (int64_t g0 = 0; g0 < rows; g0 += kDotRows) {
    const int64_t g1 = std::min(rows, g0 + kDotRows);
    for (int64_t t = 0; t < tiles; ++t) {
      const float* T = kt + t * dp * 16;
      const int64_t n = std::min<int64_t>(16, nk - 16 * t);
      int64_t r = g0;
      for (; r + 4 <= g1; r += 4) tile_r<NV, 4>(q + r, T, nv, n, scale, o + r, 16 * t);
      switch (g1 - r) {
        case 3: tile_r<NV, 3>(q + r, T, nv, n, scale, o + r, 16 * t); break;
        case 2: tile_r<NV, 2>(q + r, T, nv, n, scale, o + r, 16 * t); break;
        case 1: tile_r<NV, 1>(q + r, T, nv, n, scale, o + r, 16 * t); break;
        default: break;
      }
    }
  }
}

VGPU_SDPA_T512 void dots_rows_avx512(const float* const* q, float* const* o, int64_t rows, const float* kt, int64_t dp, int64_t nk, double scale) {
  if (dp == 128) return dots_rows_t<8>(q, o, rows, kt, dp, nk, scale);
  if (dp == 64) return dots_rows_t<4>(q, o, rows, kt, dp, nk, scale);
  dots_rows_t<0>(q, o, rows, kt, dp, nk, scale);
}

// R rows' chains over NC (1 or 2) vectors of columns from column c0, keys j0 .. j1 - 1 of the block, continuing the sums in acc (from +0
// when j0 is 0).
template <int R, int NC>
VGPU_SDPA_T512 inline void mix_cols(const float* const* p, const float* v, int64_t dp, int64_t j0, int64_t j1, int64_t c0, float* const* acc) {
  __m512 a[R][NC];
#pragma GCC unroll 12
  for (int r = 0; r < R; ++r)
#pragma GCC unroll 2
    for (int c = 0; c < NC; ++c) a[r][c] = j0 == 0 ? _mm512_setzero_ps() : _mm512_loadu_ps(acc[r] + c0 + 16 * c);
  const float* vr = v + j0 * dp + c0;
  for (int64_t j = j0; j < j1; ++j, vr += dp) {
    const __m512 v0 = _mm512_loadu_ps(vr), v1 = NC > 1 ? _mm512_loadu_ps(vr + 16) : v0;
#pragma GCC unroll 12
    for (int r = 0; r < R; ++r) {
      const __m512 pj = _mm512_set1_ps(p[r][j]);
      a[r][0] = _mm512_fmadd_ps(pj, v0, a[r][0]);
      if constexpr (NC > 1) a[r][1] = _mm512_fmadd_ps(pj, v1, a[r][1]);
    }
  }
#pragma GCC unroll 12
  for (int r = 0; r < R; ++r)
#pragma GCC unroll 2
    for (int c = 0; c < NC; ++c) _mm512_storeu_ps(acc[r] + c0 + 16 * c, a[r][c]);
}

// Keys in runs of kMixKeys: a run's 32 columns of V (16 KiB) and the twelve rows' probabilities (6 KiB) stay in L1 with room for the other
// hardware thread of the core; the sums go to acc between runs (a float stored and loaded is the same float).
constexpr int64_t kMixKeys = 128;
template <int R>
VGPU_SDPA_T512 void mix_r(const float* const* p, const float* v, int64_t dp, int64_t nk, float* const* acc) {
  for (int64_t j0 = 0; j0 < nk; j0 += kMixKeys) {
    const int64_t j1 = std::min(nk, j0 + kMixKeys);
    int64_t c = 0;
    for (; c + 32 <= dp; c += 32) mix_cols<R, 2>(p, v, dp, j0, j1, c, acc);
    if (c < dp) mix_cols<R, 1>(p, v, dp, j0, j1, c, acc);
  }
}

VGPU_SDPA_T512 void mix_rows_avx512(const float* const* p, int rows, const float* v, int64_t dp, int64_t nk, float* const* acc) {
  for (int r0 = 0; r0 < rows; r0 += 12) {
    const float* const* pp = p + r0;
    float* const* aa = acc + r0;
    switch (std::min(12, rows - r0)) {
      case 12: mix_r<12>(pp, v, dp, nk, aa); break;
      case 11: mix_r<11>(pp, v, dp, nk, aa); break;
      case 10: mix_r<10>(pp, v, dp, nk, aa); break;
      case 9: mix_r<9>(pp, v, dp, nk, aa); break;
      case 8: mix_r<8>(pp, v, dp, nk, aa); break;
      case 7: mix_r<7>(pp, v, dp, nk, aa); break;
      case 6: mix_r<6>(pp, v, dp, nk, aa); break;
      case 5: mix_r<5>(pp, v, dp, nk, aa); break;
      case 4: mix_r<4>(pp, v, dp, nk, aa); break;
      case 3: mix_r<3>(pp, v, dp, nk, aa); break;
      case 2: mix_r<2>(pp, v, dp, nk, aa); break;
      default: mix_r<1>(pp, v, dp, nk, aa); break;
    }
  }
}

// The largest of n floats (n >= 1) where that is a nonzero finite number (then every way of taking it gives the same bits); else NaN, and
// the caller takes it one element at a time as the definition does (a +0/-0 maximum depends on the order, an infinity or NaN is kept as the
// scalar loop keeps it).
VGPU_SDPA_T512 inline float max_or_nan_avx512(const float* x, int64_t n) {
  __m512 m = _mm512_set1_ps(-std::numeric_limits<float>::infinity());
  __mmask16 nan = 0;   // (vmaxps drops a NaN its first operand holds: any NaN sends the row to the scalar loop)
  int64_t j = 0;
  for (; j + 16 <= n; j += 16) {
    const __m512 v = _mm512_loadu_ps(x + j);
    nan |= _mm512_cmp_ps_mask(v, v, _CMP_UNORD_Q);
    m = _mm512_max_ps(m, v);
  }
  if (j < n) {
    const __mmask16 t = static_cast<__mmask16>((1u << (n - j)) - 1u);
    const __m512 v = _mm512_maskz_loadu_ps(t, x + j);
    nan |= _mm512_mask_cmp_ps_mask(t, v, v, _CMP_UNORD_Q);
    m = _mm512_mask_max_ps(m, t, m, v);
  }
  const float r = _mm512_reduce_max_ps(m);
  if (nan) return std::numeric_limits<float>::quiet_NaN();
  return (r != 0.0f && std::isfinite(r)) ? r : std::numeric_limits<float>::quiet_NaN();
}

// ---- AVX2 + FMA + F16C: the same lanes, a 16-lane vector as two halves ----

template <Fmt F>
VGPU_SDPA_T256 void probs_avx2(const double* e, double z, int64_t n, float* out) {
  const __m256d zv = _mm256_set1_pd(z);
  int64_t j = 0;
  for (; j + 4 <= n; j += 4) {
    const __m128 x = _mm256_cvtpd_ps(_mm256_div_pd(_mm256_loadu_pd(e + j), zv));
    if constexpr (F == Fmt::F16) {
      _mm_storeu_ps(out + j, _mm_cvtph_ps(_mm_cvtps_ph(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
    } else {
      __m128i b = _mm_castps_si128(x);
      b = _mm_add_epi32(b, _mm_add_epi32(_mm_set1_epi32(0x7FFF), _mm_and_si128(_mm_srli_epi32(b, 16), _mm_set1_epi32(1))));
      _mm_storeu_ps(out + j, _mm_castsi128_ps(_mm_and_si128(b, _mm_set1_epi32(int(0xFFFF0000u)))));
    }
  }
  if (j < n) probs_ref<F>(e + j, z, n - j, out + j);
}

template <Fmt F>
VGPU_SDPA_T256 bool widen_avx2(const uint16_t* src, float* dst, int64_t n) {
  const __m128i em = _mm_set1_epi16(F == Fmt::F16 ? short(0x7C00) : short(0x7F80));
  __m128i bad = _mm_setzero_si128();
  int64_t i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
    bad = _mm_or_si128(bad, _mm_cmpeq_epi16(_mm_and_si128(raw, em), em));
    if constexpr (F == Fmt::F16) _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(raw));
    else _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw), 16)));
  }
  bool finite = _mm_testz_si128(bad, bad) != 0;
  if (i < n) finite = widen_ref<F>(src + i, dst + i, n - i) && finite;
  return finite;
}

VGPU_SDPA_T256 void dots_avx2(const float* q, const float* k, int64_t dp, int64_t nk, float* out) {
  const int64_t nv = dp / 16;
  for (int64_t j = 0; j < nk; ++j) {
    const float* kr = k + j * dp;
    __m256 lo[4], hi[4];
    for (int a = 0; a < 4; ++a) lo[a] = hi[a] = _mm256_setzero_ps();
    for (int64_t v = 0; v < nv; ++v) {
      lo[v & 3] = _mm256_fmadd_ps(_mm256_loadu_ps(q + 16 * v), _mm256_loadu_ps(kr + 16 * v), lo[v & 3]);
      hi[v & 3] = _mm256_fmadd_ps(_mm256_loadu_ps(q + 16 * v + 8), _mm256_loadu_ps(kr + 16 * v + 8), hi[v & 3]);
    }
    const __m256 tl = _mm256_add_ps(_mm256_add_ps(lo[0], lo[1]), _mm256_add_ps(lo[2], lo[3]));
    const __m256 th = _mm256_add_ps(_mm256_add_ps(hi[0], hi[1]), _mm256_add_ps(hi[2], hi[3]));
    const __m256 u = _mm256_add_ps(tl, th);
    __m128 h = _mm_add_ps(_mm256_castps256_ps128(u), _mm256_extractf128_ps(u, 1));
    h = _mm_add_ps(h, _mm_movehl_ps(h, h));
    h = _mm_add_ss(h, _mm_shuffle_ps(h, h, 1));
    out[j] = _mm_cvtss_f32(h);
  }
}

VGPU_SDPA_T256 void mix_avx2(const float* p, const float* v, int64_t dp, int64_t nk, float* acc) {
  const int64_t n8 = dp / 8;
  int64_t c = 0;
  for (; c + 8 <= n8; c += 8) {
    float* a = acc + 8 * c;
    __m256 a0 = _mm256_loadu_ps(a), a1 = _mm256_loadu_ps(a + 8), a2 = _mm256_loadu_ps(a + 16), a3 = _mm256_loadu_ps(a + 24),
           a4 = _mm256_loadu_ps(a + 32), a5 = _mm256_loadu_ps(a + 40), a6 = _mm256_loadu_ps(a + 48), a7 = _mm256_loadu_ps(a + 56);
    const float* r = v + 8 * c;
    for (int64_t j = 0; j < nk; ++j, r += dp) {
      const __m256 pj = _mm256_set1_ps(p[j]);
      a0 = _mm256_fmadd_ps(pj, _mm256_loadu_ps(r), a0);
      a1 = _mm256_fmadd_ps(pj, _mm256_loadu_ps(r + 8), a1);
      a2 = _mm256_fmadd_ps(pj, _mm256_loadu_ps(r + 16), a2);
      a3 = _mm256_fmadd_ps(pj, _mm256_loadu_ps(r + 24), a3);
      a4 = _mm256_fmadd_ps(pj, _mm256_loadu_ps(r + 32), a4);
      a5 = _mm256_fmadd_ps(pj, _mm256_loadu_ps(r + 40), a5);
      a6 = _mm256_fmadd_ps(pj, _mm256_loadu_ps(r + 48), a6);
      a7 = _mm256_fmadd_ps(pj, _mm256_loadu_ps(r + 56), a7);
    }
    _mm256_storeu_ps(a, a0), _mm256_storeu_ps(a + 8, a1), _mm256_storeu_ps(a + 16, a2), _mm256_storeu_ps(a + 24, a3);
    _mm256_storeu_ps(a + 32, a4), _mm256_storeu_ps(a + 40, a5), _mm256_storeu_ps(a + 48, a6), _mm256_storeu_ps(a + 56, a7);
  }
  for (; c < n8; ++c) {
    __m256 a0 = _mm256_loadu_ps(acc + 8 * c);
    const float* r = v + 8 * c;
    for (int64_t j = 0; j < nk; ++j, r += dp) a0 = _mm256_fmadd_ps(_mm256_set1_ps(p[j]), _mm256_loadu_ps(r), a0);
    _mm256_storeu_ps(acc + 8 * c, a0);
  }
}

#undef VGPU_SDPA_T512
#undef VGPU_SDPA_T256

#endif  // x86-64

// Per-thread work areas (a worker of one parallel piece and the calling thread each have their own).
inline float* scratch_f(int which, size_t n) {
  thread_local std::vector<float> s[5];
  if (s[which].size() < n) s[which].resize(n);
  return s[which].data();
}
inline uint16_t* scratch_h(size_t n) {   // round 23: a block of keys copied by the piece of work that uses it
  thread_local std::vector<uint16_t> s;
  if (s.size() < n) s.resize(n);
  return s.data();
}
inline double* scratch_d(size_t n) {
  thread_local std::vector<double> s;
  if (s.size() < n) s.resize(n);
  return s.data();
}

// Round 25: the score matrix of a prefill chunk at a long context is gigabytes (rows x keys floats; 4 GiB for 512 rows of 64 heads over
// 32768 keys). Allocated in 2 MiB huge pages where the kernel gives them (madvise; THP "madvise" or "always"), the first touch of each page
// costs one fault per 2 MiB instead of one per 4 KiB: the faults of the 4 KiB pages, and the kernel's lock they take, were a few percent of the
// operation on 16 threads. Contents are never assumed (every element read is written first).
struct FreeDel {
  void operator()(float* p) const { std::free(p); }
};
inline std::unique_ptr<float, FreeDel> big_floats(size_t n) {
  const size_t bytes = std::max<size_t>(n, 1) * sizeof(float);
#if defined(__linux__)
  constexpr size_t kHuge = size_t(2) << 20;
  if (bytes >= (size_t(64) << 20)) {
    const size_t whole = (bytes + kHuge - 1) / kHuge * kHuge;
    void* p = nullptr;
    if (posix_memalign(&p, kHuge, whole) == 0) {
      (void)madvise(p, whole, MADV_HUGEPAGE);   // (advice only: without it the pages are small, nothing else changes)
      return std::unique_ptr<float, FreeDel>(static_cast<float*>(p));
    }
  }
#endif
  void* p = std::malloc(bytes);
  if (!p) throw std::bad_alloc();
  return std::unique_ptr<float, FreeDel>(static_cast<float*>(p));
}

// The score matrix is the largest buffer of a prefill at a long context, and the kernel zeroes every page of a new one on first touch:
// 4 GiB for each layer's call at 32768 keys, about 0.4 s of a 1.6 s operation on 16 threads (measured, docs/ergo-prefill-r25.md). One
// such buffer is kept between calls and lent to one call at a time (another call meanwhile allocates its own); it is kept only up to
// VGPU_TURBO_GATTN_KEEP_MB (default 8192; 0 keeps none). The memory a call uses is the same; between calls the process holds it.
struct ScoreBuf {
  float* p = nullptr;
  std::unique_ptr<float, FreeDel> own;   // (a buffer of this call's own)
  bool lent = false;
};
inline size_t keep_bytes() {
  static const size_t v = [] {
    const char* e = std::getenv("VGPU_TURBO_GATTN_KEEP_MB");
    return static_cast<size_t>(e ? std::strtoull(e, nullptr, 10) : 8192) << 20;
  }();
  return v;
}
struct ScoreCache {
  std::mutex m;
  std::unique_ptr<float, FreeDel> p;
  size_t n = 0;
  bool busy = false;
};
inline ScoreCache& score_cache() {
  static ScoreCache c;
  return c;
}
inline void take_scores(size_t n, ScoreBuf* b) {
  if (n * sizeof(float) <= keep_bytes()) {
    ScoreCache& c = score_cache();
    std::lock_guard<std::mutex> g(c.m);
    if (!c.busy) {
      if (c.n < n) {
        c.p.reset(), c.n = 0;
        c.p = big_floats(n), c.n = n;
      }
      c.busy = true, b->p = c.p.get(), b->lent = true;
      return;
    }
  }
  b->own = big_floats(n), b->p = b->own.get();
}
inline void give_back(ScoreBuf* b) {
  if (!b->lent) return;
  ScoreCache& c = score_cache();
  std::lock_guard<std::mutex> g(c.m);
  c.busy = false, b->lent = false;
}

// One block of 16-bit rows (nk rows of d elements, contiguous) widened into nk rows of dp floats, zero beyond d. Returns whether all are finite.
inline bool widen_block(const Fns& fn, const uint16_t* src, int64_t nk, int64_t d, int64_t dp, float* dst) {
  if (d == dp) return fn.widen(src, dst, nk * d);
  std::memset(dst, 0, static_cast<size_t>(nk * dp) * sizeof(float));
  bool finite = true;
  for (int64_t j = 0; j < nk; ++j) finite = fn.widen(src + j * d, dst + j * dp, d) && finite;
  return finite;
}

}  // namespace detail

// The scalar definition as a function table (tests; never picked for a run).
inline const Fns* reference(Fmt fmt) {
  static const Fns f16{"reference", detail::widen_ref<Fmt::F16>, detail::dots_ref, detail::mix_ref, detail::probs_ref<Fmt::F16>};
  static const Fns bf16{"reference", detail::widen_ref<Fmt::Bf16>, detail::dots_ref, detail::mix_ref, detail::probs_ref<Fmt::Bf16>};
  return fmt == Fmt::F16 ? &f16 : &bf16;
}

// The functions for `fmt` under `caps`; null when the host has no AVX2, FMA and F16C (the caller then keeps the exact path).
inline const Fns* pick(Fmt fmt, const vgpu::simd::turbo::Caps& caps) {
#if defined(__x86_64__) && defined(__GNUC__)
  if (!(caps.avx2 && caps.fma && caps.f16c)) return nullptr;
  if (caps.avx512f && caps.avx512bw && caps.avx512vl && caps.avx512dq) {
    static const Fns f16{"avx512", detail::widen_avx512<Fmt::F16>, detail::dots_avx512, detail::mix_avx512, detail::probs_avx512<Fmt::F16>,
                         detail::kt_pack_avx512, detail::dots_rows_avx512, detail::mix_rows_avx512};
    static const Fns bf16{"avx512", detail::widen_avx512<Fmt::Bf16>, detail::dots_avx512, detail::mix_avx512, detail::probs_avx512<Fmt::Bf16>,
                          detail::kt_pack_avx512, detail::dots_rows_avx512, detail::mix_rows_avx512};
    // (round 25: VGPU_TURBO_GATTN_FAST=0 leaves the packed kernels out, as before this round; the bits are the same either way)
    static const Fns f16_0{"avx512", detail::widen_avx512<Fmt::F16>, detail::dots_avx512, detail::mix_avx512, detail::probs_avx512<Fmt::F16>};
    static const Fns bf16_0{"avx512", detail::widen_avx512<Fmt::Bf16>, detail::dots_avx512, detail::mix_avx512, detail::probs_avx512<Fmt::Bf16>};
    static const bool fast = [] {
      const char* v = std::getenv("VGPU_TURBO_GATTN_FAST");
      return !(v && v[0] == '0');
    }();
    if (!fast) return fmt == Fmt::F16 ? &f16_0 : &bf16_0;
    return fmt == Fmt::F16 ? &f16 : &bf16;
  }
  static const Fns f16{"avx2", detail::widen_avx2<Fmt::F16>, detail::dots_avx2, detail::mix_avx2, detail::probs_avx2<Fmt::F16>};
  static const Fns bf16{"avx2", detail::widen_avx2<Fmt::Bf16>, detail::dots_avx2, detail::mix_avx2, detail::probs_avx2<Fmt::Bf16>};
  return fmt == Fmt::F16 ? &f16 : &bf16;
#else
  (void)fmt, (void)caps;
  return nullptr;
#endif
}

// One attention operation. Q is [B, Hq, Sq, D], K is [B, Hk, Skv, D], V is [B, Hv, Skv, Dv]; query head h reads key head h / (Hq / Hk) and
// value head h / (Hq / Hv).
struct Shape {
  Fmt fmt = Fmt::F16;
  int64_t B = 0, Hq = 0, Hk = 0, Hv = 0, Sq = 0, Skv = 0, D = 0, Dv = 0;
  double scale = 1.0;
  // The keys any query row keeps are [c0, c1); row i keeps keys lo[i] to hi[i], both inside [c0, c1) (lo[i] > hi[i]: none). lo == null: every
  // row keeps every key of [c0, c1). A key a row does not keep has the probability 0 (a score of minus infinity).
  int64_t c0 = 0, c1 = 0;
  const int64_t* lo = nullptr;
  const int64_t* hi = nullptr;
  // How the work is cut, never what is computed: the threads `par` can reach, and the bytes of K (or V) copied out per chunk.
  unsigned width = 1;
  int64_t chunk_bytes = int64_t{16} << 20;
  // Round 23 (patch 0052, docs/ergo-profile-r23.md): copy_k and copy_v may be called on any thread, several at a time (the caller reads device
  // memory in place). Then nothing is copied a chunk at a time on the calling thread: each piece of work copies its own block of keys, and the
  // product with V is cut by block of keys as well (each block's float chains kept, then added in double in key order per row: the very
  // additions, in the very order, of the cut by query rows). Only how the work is cut changes, never what is computed.
  bool copy_anywhere = false;
  // Round 23: the most memory the block cut of the product with V may hold (rows x blocks x padded Dv floats); above it the rows are cut
  // (round 25: then by tiles of query rows, each piece going through every block in key order). Only how the work is cut (tests set it).
  uint64_t block_cut_bytes = uint64_t{64} << 20;
};
constexpr uint64_t kBlockCutBytes = uint64_t{64} << 20;
// Round 25: query rows per piece of the product with V when the block cut does not fit (a value head's rows of a 512-row prefill chunk are
// 4096: 43 pieces a head), and rows per piece of the softmax.
constexpr int64_t kRowTile = 96, kSoftmaxRows = 4, kSoftmaxChunk = 2048;

struct Result {
  std::vector<double> out;               // [B, Hq, Sq, Dv]
  std::vector<double> stats, max, sum;   // per row [B * Hq * Sq]: max + log(sum), the row's maximum score, the sum of exp(score - max)
  const char* target = "";
};

// Runs the operation. Q holds B * Hq * Sq * D floats (the 16-bit values widened).
//   copy_k(dst, b, h, key0, n) / copy_v(...)  copy keys key0 .. key0 + n - 1 of head h of batch b, D (Dv) 16-bit elements each, contiguously
//                                             into dst; called on the calling thread only; false on failure.
//   par(items, work, fn)                      runs fn(i) for i in [0, items), on any threads; `work` is an estimate of the multiply-adds.
// Returns false, with nothing the caller may use in *r, when no function applies, a copy fails, or an operand is not finite: the caller then
// runs the exact path, which gives the same answer or the same error.
template <class CopyK, class CopyV, class Par>
bool attention(const Shape& s, const float* Q, CopyK&& copy_k, CopyV&& copy_v, Par&& par, Result* r, const vgpu::simd::turbo::Caps& caps,
               const Fns* force = nullptr) {
  const Fns* fnp = force ? force : pick(s.fmt, caps);
  if (!fnp) return false;
  const Fns& fn = *fnp;
  if (s.B < 1 || s.Hq < 1 || s.Hk < 1 || s.Hv < 1 || s.Sq < 1 || s.D < 1 || s.Dv < 1 || s.Hq % s.Hk || s.Hq % s.Hv || s.c0 < 0 || s.c1 <= s.c0 ||
      s.c1 > s.Skv || !std::isfinite(s.scale) || (s.lo == nullptr) != (s.hi == nullptr))
    return false;
  const int64_t B = s.B, Hq = s.Hq, Hk = s.Hk, Hv = s.Hv, Sq = s.Sq, D = s.D, Dv = s.Dv, c0 = s.c0, c1 = s.c1;
  const int64_t Dp = padded(D), Dvp = padded(Dv), Gk = Hq / Hk, Gv = Hq / Hv, nK = c1 - c0, rows = B * Hq * Sq;
  const double scale = s.scale;
  if (s.lo)
    for (int64_t i = 0; i < Sq; ++i)
      if (s.lo[i] <= s.hi[i] && (s.lo[i] < c0 || s.hi[i] >= c1)) return false;

  std::vector<float> Qp(static_cast<size_t>(rows * Dp), 0.0f);
  for (int64_t row = 0; row < rows; ++row)
    for (int64_t d = 0; d < D; ++d) {
      const float x = Q[row * D + d];
      if (!std::isfinite(x)) return false;
      Qp[static_cast<size_t>(row * Dp + d)] = x;
    }
  // The scores, then (in place) the probabilities: row * nK + (key - c0). Not zero-filled: every element a later step reads is written first.
  // (Round 25: in huge pages where it is large, and kept between calls up to detail::keep_bytes(): detail::take_scores.)
  detail::ScoreBuf Sbuf;
  detail::take_scores(static_cast<size_t>(rows) * static_cast<size_t>(nK), &Sbuf);
  struct Back {
    detail::ScoreBuf* b;
    ~Back() { detail::give_back(b); }
  } back{&Sbuf};
  float* const S = Sbuf.p;
  std::atomic<bool> bad{false};
  const int64_t first_block = c0 / kKeyBlock * kKeyBlock;
  auto chunk_keys = [&](int64_t heads, int64_t d) {
    const int64_t ck = s.chunk_bytes / (heads * d * 2) / kKeyBlock * kKeyBlock;
    return std::max<int64_t>(kKeyBlock, std::min<int64_t>(ck, (c1 - first_block + kKeyBlock - 1) / kKeyBlock * kKeyBlock));
  };
  auto row_skips = [&](int64_t i, int64_t ja, int64_t je) { return s.lo && (s.hi[i] < ja || s.lo[i] >= je); };

  // 1. The scores: K a chunk at a time off the device, a block of keys at a time widened and dotted with every query row of its key head.
  //    (Round 23, copy_anywhere: no chunks; each piece of work copies its block. Round 25: with 64 or more rows to a key head, the packed
  //    kernels; with fewer, packing a block costs more than it saves.)
  const bool fast_dots = fn.kt_pack && fn.dots_rows && Gk * Sq >= 64;
  const auto score_block = [&](int64_t b, int64_t hk, int64_t ja, int64_t je, const uint16_t* src) {
    const int64_t nk = je - ja;
    float* kf = detail::scratch_f(0, static_cast<size_t>(kKeyBlock * Dp));
    if (!detail::widen_block(fn, src, nk, D, Dp, kf)) {
      bad.store(true, std::memory_order_relaxed);
      return;
    }
    if (fast_dots) {   // round 25: the block packed 16 keys to a tile (the same scores)
      float* kt = detail::scratch_f(3, static_cast<size_t>(kKeyBlock * Dp));
      fn.kt_pack(kf, Dp, nk, kt);
      thread_local std::vector<const float*> qs;
      thread_local std::vector<float*> os;
      qs.clear(), os.clear();
      for (int64_t g = 0; g < Gk; ++g)
        for (int64_t i = 0; i < Sq; ++i) {
          if (row_skips(i, ja, je)) continue;
          const int64_t row = (b * Hq + hk * Gk + g) * Sq + i;
          qs.push_back(Qp.data() + row * Dp), os.push_back(S + row * nK + (ja - c0));
        }
      fn.dots_rows(qs.data(), os.data(), static_cast<int64_t>(qs.size()), kt, Dp, nk, scale);
      return;
    }
    float* tmp = detail::scratch_f(1, static_cast<size_t>(kKeyBlock));
    for (int64_t g = 0; g < Gk; ++g)
      for (int64_t i = 0; i < Sq; ++i) {
        if (row_skips(i, ja, je)) continue;
        const int64_t row = (b * Hq + hk * Gk + g) * Sq + i;
        fn.dots(Qp.data() + row * Dp, kf, Dp, nk, tmp);
        float* out = S + row * nK + (ja - c0);
        for (int64_t j = 0; j < nk; ++j) out[j] = static_cast<float>(static_cast<double>(tmp[j]) * scale);
      }
  };
  const int64_t nblk_all = (c1 - first_block + kKeyBlock - 1) / kKeyBlock;
  if (s.copy_anywhere) {
    par(B * Hk * nblk_all, static_cast<uint64_t>(B * Hq * Sq) * static_cast<uint64_t>(nK) * static_cast<uint64_t>(D) / 8, [&](int64_t u) {
      const int64_t t = u % nblk_all, bh = u / nblk_all;
      const int64_t ja = std::max(first_block + t * kKeyBlock, c0), je = std::min(first_block + (t + 1) * kKeyBlock, c1);
      if (je - ja <= 0 || bad.load(std::memory_order_relaxed)) return;
      uint16_t* raw = detail::scratch_h(static_cast<size_t>(kKeyBlock * D));
      if (!copy_k(raw, bh / Hk, bh % Hk, ja, je - ja)) {
        bad.store(true, std::memory_order_relaxed);
        return;
      }
      score_block(bh / Hk, bh % Hk, ja, je, raw);
    });
    if (bad.load()) return false;
  } else {
    const int64_t CK = chunk_keys(B * Hk, D);
    std::unique_ptr<uint16_t[]> raw(new uint16_t[static_cast<size_t>(B * Hk * CK * D)]);
    for (int64_t k0 = first_block; k0 < c1; k0 += CK) {
      const int64_t a = std::max(k0, c0), e = std::min(k0 + CK, c1);
      for (int64_t bh = 0; bh < B * Hk; ++bh)
        if (!copy_k(raw.get() + bh * CK * D, bh / Hk, bh % Hk, a, e - a)) return false;
      const int64_t nblk = (e - k0 + kKeyBlock - 1) / kKeyBlock;
      par(B * Hk * nblk, static_cast<uint64_t>(B * Hq * Sq) * static_cast<uint64_t>(e - a) * static_cast<uint64_t>(D) / 8, [&](int64_t u) {
        const int64_t t = u % nblk, bh = u / nblk;
        const int64_t ja = std::max(k0 + t * kKeyBlock, a), je = std::min(k0 + (t + 1) * kKeyBlock, e);
        if (je - ja <= 0 || bad.load(std::memory_order_relaxed)) return;
        score_block(bh / Hk, bh % Hk, ja, je, raw.get() + (bh * CK + (ja - a)) * D);
      });
      if (bad.load()) return false;
    }
  }

  // 2. The softmax of each row over the keys it keeps, as the exact path computes it; the probability in the I/O type replaces the score.
  //    (Round 25: kSoftmaxRows rows to a piece of work; the row's maximum with AVX-512 where that is order-free; the exponentials eight at a
  //    time with the bits of std::exp (turbo_vexp.hpp); each row's sum in double in key order as before, the rows' sums advanced side by
  //    side a chunk of keys at a time, so that one row's additions wait on one another while the others' go on. Same operations, same order.)
  r->stats.assign(static_cast<size_t>(rows), 0.0), r->max.assign(static_cast<size_t>(rows), 0.0), r->sum.assign(static_cast<size_t>(rows), 0.0);
  // (the round-25 table, i.e. AVX-512 and not VGPU_TURBO_GATTN_FAST=0: the eight-lane exp where its self-check passed, and the vector max;
  //  any other table takes both as before)
  const bool r25 = fn.kt_pack != nullptr;
  const turbo_vexp::ExpMinusFn exp_minus = r25 ? turbo_vexp::pick(caps) : turbo_vexp::exp_minus_scalar;
  const bool wide_max = r25;
  par((rows + kSoftmaxRows - 1) / kSoftmaxRows, static_cast<uint64_t>(rows) * static_cast<uint64_t>(nK) * 4, [&](int64_t grp) {
    const int64_t r0 = grp * kSoftmaxRows, rn = std::min<int64_t>(kSoftmaxRows, rows - r0);
    double* const ex_all = detail::scratch_d(static_cast<size_t>(kSoftmaxRows * nK));
    int64_t a[kSoftmaxRows], e[kSoftmaxRows];
    double m[kSoftmaxRows], z[kSoftmaxRows];
    bool live[kSoftmaxRows];
    for (int64_t k = 0; k < rn; ++k) {
      const int64_t row = r0 + k, i = row % Sq;
      a[k] = s.lo ? (s.lo[i] <= s.hi[i] ? s.lo[i] - c0 : 0) : 0, e[k] = s.lo ? (s.lo[i] <= s.hi[i] ? s.hi[i] - c0 + 1 : 0) : nK;
      const float* x = S + row * nK;
      float mf = -std::numeric_limits<float>::infinity();
#if defined(__x86_64__) && defined(__GNUC__)
      if (wide_max && a[k] < e[k]) mf = detail::max_or_nan_avx512(x + a[k], e[k] - a[k]);
      if (mf != mf || !wide_max)
#endif
      {
        mf = -std::numeric_limits<float>::infinity();
        for (int64_t j = a[k]; j < e[k]; ++j) mf = mf < x[j] ? x[j] : mf;   // std::max(m, x), as the exact path takes it
      }
      m[k] = mf, z[k] = 0.0;
      live[k] = a[k] < e[k] && m[k] != -std::numeric_limits<double>::infinity();
    }
    for (int64_t k0 = 0; k0 < nK; k0 += kSoftmaxChunk) {
      const int64_t k1 = std::min(nK, k0 + kSoftmaxChunk);
      bool joint = rn == kSoftmaxRows;
      int64_t j0[kSoftmaxRows], j1[kSoftmaxRows];
      for (int64_t k = 0; k < rn; ++k) {
        j0[k] = std::max(a[k], k0), j1[k] = std::min(e[k], k1);
        joint = joint && live[k] && j0[k] == k0 && j1[k] == k1;
        if (live[k] && j0[k] < j1[k]) exp_minus(S + (r0 + k) * nK + j0[k], m[k], j1[k] - j0[k], ex_all + k * nK + j0[k]);
      }
      if (joint) {
        static_assert(kSoftmaxRows == 4, "the joint loop below is written for four rows");
        const double *e0 = ex_all, *e1 = ex_all + nK, *e2 = ex_all + 2 * nK, *e3 = ex_all + 3 * nK;
        double z0 = z[0], z1 = z[1], z2 = z[2], z3 = z[3];
        for (int64_t j = k0; j < k1; ++j) z0 += e0[j], z1 += e1[j], z2 += e2[j], z3 += e3[j];
        z[0] = z0, z[1] = z1, z[2] = z2, z[3] = z3;
      } else {
        for (int64_t k = 0; k < rn; ++k)
          if (live[k])
            for (int64_t j = j0[k]; j < j1[k]; ++j) z[k] += ex_all[k * nK + j];
      }
    }
    for (int64_t k = 0; k < rn; ++k) {
      const int64_t row = r0 + k;
      float* x = S + row * nK;
      if (live[k]) {
        fn.probs(ex_all + k * nK + a[k], z[k], e[k] - a[k], x + a[k]);
        for (int64_t j = 0; j < a[k]; ++j) x[j] = 0.0f;
        for (int64_t j = e[k]; j < nK; ++j) x[j] = 0.0f;
      } else {
        for (int64_t j = 0; j < nK; ++j) x[j] = 0.0f;
      }
      r->max[static_cast<size_t>(row)] = m[k], r->sum[static_cast<size_t>(row)] = z[k], r->stats[static_cast<size_t>(row)] = m[k] + std::log(z[k]);
    }
  });

  // 3. The product with V: per query row and block of keys a float chain in key order, the blocks summed in double in key order.
  r->out.assign(static_cast<size_t>(rows * Dv), 0.0);
  // (Round 25: the chains of up to twelve rows of a block at once where the table has mix_rows; each is mix() from a zeroed accumulator.)
  const auto mix_some = [&](const int64_t* rowv, int nr, int64_t ja, int64_t nk, const float* vf, float* const* accs) {
    if (fn.mix_rows) {
      const float* pp[12];
      for (int k = 0; k < nr; ++k) pp[k] = S + rowv[k] * nK + (ja - c0);
      fn.mix_rows(pp, nr, vf, Dvp, nk, accs);
      return;
    }
    for (int k = 0; k < nr; ++k) {
      std::fill(accs[k], accs[k] + Dvp, 0.0f);
      fn.mix(S + rowv[k] * nK + (ja - c0), vf, Dvp, nk, accs[k]);
    }
  };
  if (s.copy_anywhere && static_cast<uint64_t>(rows) * static_cast<uint64_t>(nblk_all) * static_cast<uint64_t>(Dvp) * 4 <= s.block_cut_bytes) {
    // Round 23: a piece of work per (batch, value head, block of keys): the block's float chain of every query row of the head, kept in P; then
    // per row the kept chains added in double, block after block in key order, exactly the additions the cut below makes.
    const int64_t per_head = Gv * Sq;
    std::unique_ptr<float[]> P(new float[static_cast<size_t>(rows) * static_cast<size_t>(nblk_all) * static_cast<size_t>(Dvp)]);
    par(B * Hv * nblk_all, static_cast<uint64_t>(B * Hq * Sq) * static_cast<uint64_t>(nK) * static_cast<uint64_t>(Dv) / 8, [&](int64_t u) {
      const int64_t t = u % nblk_all, bh = u / nblk_all, b = bh / Hv, hv = bh % Hv, base = (b * Hq + hv * Gv) * Sq;
      const int64_t ja = std::max(first_block + t * kKeyBlock, c0), je = std::min(first_block + (t + 1) * kKeyBlock, c1), nk = je - ja;
      if (nk <= 0 || bad.load(std::memory_order_relaxed)) return;
      uint16_t* raw = detail::scratch_h(static_cast<size_t>(kKeyBlock * Dv));
      float* vf = detail::scratch_f(0, static_cast<size_t>(kKeyBlock * Dvp));
      if (!copy_v(raw, b, hv, ja, nk) || !detail::widen_block(fn, raw, nk, Dv, Dvp, vf)) {
        bad.store(true, std::memory_order_relaxed);
        return;
      }
      int64_t rowv[12];
      float* accs[12];
      int nr = 0;
      for (int64_t gi = 0; gi < per_head; ++gi) {
        if (row_skips(gi % Sq, ja, je)) continue;
        const int64_t row = base + gi;
        rowv[nr] = row, accs[nr] = P.get() + (row * nblk_all + t) * Dvp;
        if (++nr == 12) mix_some(rowv, nr, ja, nk, vf, accs), nr = 0;
      }
      if (nr) mix_some(rowv, nr, ja, nk, vf, accs);
    });
    if (bad.load()) return false;
    par(rows, static_cast<uint64_t>(rows) * static_cast<uint64_t>(nblk_all) * static_cast<uint64_t>(Dv), [&](int64_t row) {
      double* o = r->out.data() + row * Dv;
      for (int64_t t = 0; t < nblk_all; ++t) {
        const int64_t ja = std::max(first_block + t * kKeyBlock, c0), je = std::min(first_block + (t + 1) * kKeyBlock, c1);
        if (je - ja <= 0 || row_skips(row % Sq, ja, je)) continue;
        const float* acc = P.get() + (row * nblk_all + t) * Dvp;
        for (int64_t d = 0; d < Dv; ++d) o[d] += static_cast<double>(acc[d]);
      }
    });
  } else if (s.copy_anywhere) {
    // Round 25 (docs/ergo-prefill-r25.md): a prefill chunk at a long context, whose kept block chains would not fit (2 GiB for 32768 rows over
    // 128 blocks). A piece of work is a tile of kRowTile query rows of one (batch, value head); it goes through the blocks of keys in key
    // order, copies and widens each block itself, and adds each row's block chain to the row's output in double: per row the very float
    // chains and the very double additions, in the same order, as the cuts above (which cut the same rows by 2 slabs a head before, so that
    // a 16-thread host ran 16 pieces a chunk).
    const int64_t per_head = Gv * Sq, ntile = (per_head + kRowTile - 1) / kRowTile;
    par(B * Hv * ntile, static_cast<uint64_t>(B * Hq * Sq) * static_cast<uint64_t>(nK) * static_cast<uint64_t>(Dv) / 8, [&](int64_t u) {
      const int64_t tile = u % ntile, bh = u / ntile, b = bh / Hv, hv = bh % Hv, base = (b * Hq + hv * Gv) * Sq;
      const int64_t g0 = tile * kRowTile, g1 = std::min(per_head, g0 + kRowTile);
      uint16_t* raw = detail::scratch_h(static_cast<size_t>(kKeyBlock * Dv));
      float* vf = detail::scratch_f(0, static_cast<size_t>(kKeyBlock * Dvp));
      float* accbuf = detail::scratch_f(2, static_cast<size_t>(12 * Dvp));
      float* accs[12];
      for (int k = 0; k < 12; ++k) accs[k] = accbuf + k * Dvp;
      for (int64_t t = 0; t < nblk_all; ++t) {
        const int64_t ja = std::max(first_block + t * kKeyBlock, c0), je = std::min(first_block + (t + 1) * kKeyBlock, c1), nk = je - ja;
        if (nk <= 0) continue;
        if (bad.load(std::memory_order_relaxed)) return;
        if (!copy_v(raw, b, hv, ja, nk) || !detail::widen_block(fn, raw, nk, Dv, Dvp, vf)) {
          bad.store(true, std::memory_order_relaxed);
          return;
        }
        int64_t rowv[12];
        int nr = 0;
        const auto flush = [&] {
          mix_some(rowv, nr, ja, nk, vf, accs);
          for (int k = 0; k < nr; ++k) {
            double* o = r->out.data() + rowv[k] * Dv;
            const float* acc = accs[k];
            for (int64_t d = 0; d < Dv; ++d) o[d] += static_cast<double>(acc[d]);
          }
          nr = 0;
        };
        for (int64_t gi = g0; gi < g1; ++gi) {
          if (row_skips(gi % Sq, ja, je)) continue;   // every probability of the block is 0: the block adds +0
          rowv[nr++] = base + gi;
          if (nr == 12) flush();
        }
        if (nr) flush();
      }
    });
    if (bad.load()) return false;
  } else {
    const int64_t CK = chunk_keys(B * Hv, Dv), per_head = Gv * Sq;
    const int64_t slabs = std::max<int64_t>(1, std::min<int64_t>(per_head, (static_cast<int64_t>(s.width) + B * Hv - 1) / (B * Hv)));
    std::unique_ptr<uint16_t[]> raw(new uint16_t[static_cast<size_t>(B * Hv * CK * Dv)]);
    for (int64_t k0 = first_block; k0 < c1; k0 += CK) {
      const int64_t a = std::max(k0, c0), e = std::min(k0 + CK, c1);
      for (int64_t bh = 0; bh < B * Hv; ++bh)
        if (!copy_v(raw.get() + bh * CK * Dv, bh / Hv, bh % Hv, a, e - a)) return false;
      const int64_t nblk = (e - k0 + kKeyBlock - 1) / kKeyBlock;
      par(B * Hv * slabs, static_cast<uint64_t>(B * Hq * Sq) * static_cast<uint64_t>(e - a) * static_cast<uint64_t>(Dv) / 8, [&](int64_t u) {
        const int64_t sl = u % slabs, bh = u / slabs, b = bh / Hv, hv = bh % Hv;
        const int64_t g0 = per_head * sl / slabs, g1 = per_head * (sl + 1) / slabs, base = (b * Hq + hv * Gv) * Sq;
        float* vf = detail::scratch_f(0, static_cast<size_t>(kKeyBlock * Dvp));
        float* acc = detail::scratch_f(2, static_cast<size_t>(Dvp));
        for (int64_t t = 0; t < nblk; ++t) {
          const int64_t ja = std::max(k0 + t * kKeyBlock, a), je = std::min(k0 + (t + 1) * kKeyBlock, e), nk = je - ja;
          if (nk <= 0) continue;
          if (bad.load(std::memory_order_relaxed)) return;
          if (!detail::widen_block(fn, raw.get() + (bh * CK + (ja - a)) * Dv, nk, Dv, Dvp, vf)) {
            bad.store(true, std::memory_order_relaxed);
            return;
          }
          for (int64_t gi = g0; gi < g1; ++gi) {
            if (row_skips(gi % Sq, ja, je)) continue;   // every probability of the block is 0: the block adds +0
            const int64_t row = base + gi;
            std::fill(acc, acc + Dvp, 0.0f);
            fn.mix(S + row * nK + (ja - c0), vf, Dvp, nk, acc);
            double* o = r->out.data() + row * Dv;
            for (int64_t d = 0; d < Dv; ++d) o[d] += static_cast<double>(acc[d]);
          }
        }
      });
      if (bad.load()) return false;
    }
  }
  r->target = fn.name;
  return true;
}

}  // namespace vgpu::turbo_sdpa
