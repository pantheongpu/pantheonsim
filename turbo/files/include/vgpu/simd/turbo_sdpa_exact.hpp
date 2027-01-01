// CPU turbo, scaled-dot-product attention with the exact path's bits (round 19, patch 0037, docs/ergo-attn.md).
//
// The cuDNN shim computes a forward SDPA node on the host (nvidia/src/cudnn_backend.cpp, Runner::run_sdpa): Q, K and V are read whole as
// doubles, the scores, the score subgraph (band masks), the softmax and the product with V are made as double vectors of the whole
// [batch, heads, rows, keys] rectangle, one product per head after another. For a decode step that is a few million multiply-adds and most of
// the time goes to making and filling those vectors (a local Ergo layer: 15 ms per call, the same at 1 and at 16 host threads).
//
// This header computes the same function, to the bit, with none of that: the keys a row keeps (the whole context, or the band the masks
// keep: patch 0022's plan) are widened to double once per key/value head, each (batch, query head) is one task for a host thread, and the
// independent double chains are run eight to a vector. Exactly, for every row i of every (b, h) (k, v the row's key/value head):
//
//   s(j)   = double(float(c(j) * scale)),   c(j) = chain over d = 0 .. D-1 of  acc = acc + q(i, d) * k(j, d),  from +0.0
//   m      = the largest s(j) over the kept keys (std::max, in key order; minus infinity for a row that keeps none)
//   p(j)   = round_io( exp(s(j) - m) / z ),  z = sum in key order of exp(s(j) - m) from +0.0       (no p at all when m is minus infinity)
//   o(i,e) = chain over the kept keys j in order of  acc = acc + p(j) * v(j, e),  from +0.0              (+0.0 for a row that keeps none)
//
// with every product rounded and then every sum rounded (no fused multiply-add: this header is compiled with contraction off, and the vector
// targets use separate multiply and add instructions). That is run_sdpa's arithmetic: its products are vgpu::hostgemm chains of this form
// (host_gemm.hpp), its softmax is softmax_rows, its probabilities are vc::round_to of the I/O type, which the caller hands in as round_io.
// Keys outside a row's band are left out instead of being masked to minus infinity: their exp is +0, which adds no bit to z, their p is 0,
// and a product 0 * v (v finite) is a zero that adds no bit to a chain that starts at +0 and is never -0 (docs/ergo-swa.md: the argument of
// patch 0022, whose windowed path does the same).
//
// What it does not take (returns false; the caller keeps the exact path): an operand that is not finite (Q, or the kept keys of K or V), a
// result that is not finite (the NaN of two NaNs meeting has no fixed sign or payload in either path), more widened memory than
// kMaxWidenedBytes. Same bits at any thread count and on either target (AVX-512F, or plain scalar code), which tests/unit/test_turbo_sdpa_exact.cpp
// checks against a transcription of run_sdpa's loops.
#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#define VGPU_SDPA_EXACT_X86 1
#endif

#include "vgpu/simd/fp16.hpp"

#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")

namespace vgpu::turbo_sdpa_exact {

// The most memory the widened keys and values may take (doubles); a larger operation keeps the exact path, which would hold more.
constexpr uint64_t kMaxWidenedBytes = uint64_t(1) << 30;
// Keys per widened block of K: the scores of 8 keys are one vector, and a block of 256 keys x D doubles stays in the second-level cache.
constexpr int64_t kKeyBlock = 256;

struct Shape {
  bool f16 = false;                  // the I/O type: half (true) or bfloat16
  int64_t B = 1, Hq = 1, Hk = 1, Hv = 1, Sq = 1, D = 1, Dv = 1;
  int64_t c0 = 0, c1 = 0;            // the keys anyone keeps; K and V hold exactly these (key c0 first)
  const int64_t* lo = nullptr;       // per query row (Sq): the first and last key kept, absolute; null: every row keeps [c0, c1)
  const int64_t* hi = nullptr;
  double scale = 1.0;
};

namespace detail {

inline double widen(bool f16, uint16_t v) {
  return f16 ? double(vgpu::simd::f16_to_f32(v)) : double(vgpu::simd::bf16_to_f32(v));
}

// The scores of one row: s[j - lo] for the keys lo .. hi (relative to c0), from the widened block layout kt (blocks of kKeyBlock keys, each
// [D][kKeyBlock] doubles).
inline void scores_scalar(const double* q, const double* kt, int64_t D, int64_t lo, int64_t hi, double scale, double* s) {
  for (int64_t j = lo; j <= hi; ++j) {
    const double* blk = kt + (j / kKeyBlock) * D * kKeyBlock;
    const int64_t jj = j % kKeyBlock;
    double acc = 0.0;
    for (int64_t d = 0; d < D; ++d) {
      const double t = q[d] * blk[d * kKeyBlock + jj];
      acc = acc + t;
    }
    const double sc = acc * scale;
    s[j - lo] = static_cast<double>(static_cast<float>(sc));
  }
}
// o[e] for e < Dv: the chain over the keys lo .. hi of p[j - lo] * v(j, e), v the widened rows [key][Dv].
inline void pv_scalar(const double* p, const double* vd, int64_t Dv, int64_t lo, int64_t hi, double* o) {
  for (int64_t e = 0; e < Dv; ++e) {
    double acc = 0.0;
    for (int64_t j = lo; j <= hi; ++j) {
      const double t = p[j - lo] * vd[j * Dv + e];
      acc = acc + t;
    }
    o[e] = acc;
  }
}

#ifdef VGPU_SDPA_EXACT_X86
// Eight keys a vector, four vectors at a time (independent chains: lane l of vector g is key j0 + 8 g + l), each chain in d order.
__attribute__((target("avx512f"))) inline void scores_avx512(const double* q, const double* kt, int64_t D, int64_t lo, int64_t hi, double scale,
                                                             double* s) {
  const __m512d vs = _mm512_set1_pd(scale);
  alignas(64) double tmp[32];
  int64_t j = lo - lo % 8;   // whole vectors of 8 keys inside one block (a block is a multiple of 32 keys)
  while (j <= hi) {
    const double* blk = kt + (j / kKeyBlock) * D * kKeyBlock;
    const int64_t jj = j % kKeyBlock;
    const int64_t nvec = std::min<int64_t>({4, (kKeyBlock - jj) / 8, (hi - j) / 8 + 1});
    __m512d a0 = _mm512_setzero_pd(), a1 = a0, a2 = a0, a3 = a0;
    const double* col = blk + jj;
    if (nvec == 4) {
      for (int64_t d = 0; d < D; ++d, col += kKeyBlock) {
        const __m512d qd = _mm512_set1_pd(q[d]);
        a0 = _mm512_add_pd(a0, _mm512_mul_pd(qd, _mm512_loadu_pd(col)));
        a1 = _mm512_add_pd(a1, _mm512_mul_pd(qd, _mm512_loadu_pd(col + 8)));
        a2 = _mm512_add_pd(a2, _mm512_mul_pd(qd, _mm512_loadu_pd(col + 16)));
        a3 = _mm512_add_pd(a3, _mm512_mul_pd(qd, _mm512_loadu_pd(col + 24)));
      }
    } else {
      for (int64_t d = 0; d < D; ++d, col += kKeyBlock) {
        const __m512d qd = _mm512_set1_pd(q[d]);
        a0 = _mm512_add_pd(a0, _mm512_mul_pd(qd, _mm512_loadu_pd(col)));
        if (nvec > 1) a1 = _mm512_add_pd(a1, _mm512_mul_pd(qd, _mm512_loadu_pd(col + 8)));
        if (nvec > 2) a2 = _mm512_add_pd(a2, _mm512_mul_pd(qd, _mm512_loadu_pd(col + 16)));
      }
    }
    const __m512d acc[4] = {a0, a1, a2, a3};
    for (int64_t g = 0; g < nvec; ++g)
      _mm512_store_pd(tmp + 8 * g, _mm512_cvtps_pd(_mm512_cvtpd_ps(_mm512_mul_pd(acc[g], vs))));
    for (int64_t t = 0; t < 8 * nvec; ++t)
      if (j + t >= lo && j + t <= hi) s[j + t - lo] = tmp[t];
    j += 8 * nvec;
  }
}
// Eight output elements a vector, all of a row's Dv at once when Dv <= 128 (16 vectors), each chain in key order.
__attribute__((target("avx512f"))) inline void pv_avx512(const double* p, const double* vd, int64_t Dv, int64_t lo, int64_t hi, double* o) {
  int64_t e = 0;
  for (; e + 64 <= Dv; e += 64) {
    __m512d a[8];
    for (auto& x : a) x = _mm512_setzero_pd();
    for (int64_t j = lo; j <= hi; ++j) {
      const __m512d pj = _mm512_set1_pd(p[j - lo]);
      const double* row = vd + j * Dv + e;
      // (round 23: unrolled, so that the eight sums stay in registers; GCC kept them in memory, a store and a load per key)
#pragma GCC unroll 8
      for (int g = 0; g < 8; ++g) a[g] = _mm512_add_pd(a[g], _mm512_mul_pd(pj, _mm512_loadu_pd(row + 8 * g)));
    }
    for (int g = 0; g < 8; ++g) _mm512_storeu_pd(o + e + 8 * g, a[g]);
  }
  for (; e + 8 <= Dv; e += 8) {
    __m512d a = _mm512_setzero_pd();
    for (int64_t j = lo; j <= hi; ++j) a = _mm512_add_pd(a, _mm512_mul_pd(_mm512_set1_pd(p[j - lo]), _mm512_loadu_pd(vd + j * Dv + e)));
    _mm512_storeu_pd(o + e, a);
  }
  if (e < Dv) {
    for (int64_t x = e; x < Dv; ++x) {
      double acc = 0.0;
      for (int64_t j = lo; j <= hi; ++j) {
        const double t = p[j - lo] * vd[j * Dv + x];
        acc = acc + t;
      }
      o[x] = acc;
    }
  }
}
inline bool have_avx512() {
  static const bool ok = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("f16c");
  return ok;
}
// Round 23 (patch 0052): the widening with vector conversions (each exact: 16-bit to float to double), the same doubles as widen().
// Eight 16-bit values to eight doubles; `bad` collects the lanes whose exponent field is all ones (not finite).
__attribute__((target("avx512f,avx2,f16c"), always_inline)) inline __m512d widen8(bool f16, __m128i h, __m128i inf, __m128i* bad) {
  *bad = _mm_or_si128(*bad, _mm_cmpeq_epi16(_mm_and_si128(h, inf), inf));
  const __m256 f = f16 ? _mm256_cvtph_ps(h) : _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
  return _mm512_cvtps_pd(f);
}
// V: n values in a row. Returns whether all are finite.
__attribute__((target("avx512f,avx2,f16c"))) inline bool widen_row_avx512(bool f16, const uint16_t* src, uint64_t n, double* dst) {
  const __m128i inf = _mm_set1_epi16(static_cast<short>(f16 ? 0x7C00 : 0x7F80));
  __m128i bad = _mm_setzero_si128();
  uint64_t x = 0;
  for (; x + 8 <= n; x += 8) _mm512_storeu_pd(dst + x, widen8(f16, _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + x)), inf, &bad));
  bool ok = _mm_movemask_epi8(bad) == 0;
  const uint16_t infs = f16 ? 0x7C00u : 0x7F80u;
  for (; x < n; ++x) {
    dst[x] = widen(f16, src[x]);
    ok &= (src[x] & infs) != infs;
  }
  return ok;
}
// K: keys j0 .. j0 + nj - 1 (rows of D values at src, src pointing at key j0) into columns jj0 .. jj0 + 7 of the [D][kKeyBlock] block at
// dst, zeros for the keys past nj; eight dimensions at a time through an 8 x 8 transposition of doubles. D a multiple of 8 (else the caller
// takes the scalar loop). Returns whether all are finite.
__attribute__((target("avx512f,avx2,f16c"))) inline bool widen_keys8_avx512(bool f16, const uint16_t* src, int64_t D, int64_t nj, double* dst) {
  const __m128i inf = _mm_set1_epi16(static_cast<short>(f16 ? 0x7C00 : 0x7F80));
  __m128i bad = _mm_setzero_si128();
  for (int64_t d0 = 0; d0 < D; d0 += 8) {
    __m512d r[8];
    for (int t = 0; t < 8; ++t)
      r[t] = t < nj ? widen8(f16, _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + t * D + d0)), inf, &bad) : _mm512_setzero_pd();
    // r[t] = key t's dimensions d0 .. d0 + 7; c[i] = dimension d0 + i of keys 0 .. 7
    const __m512d a0 = _mm512_unpacklo_pd(r[0], r[1]), a1 = _mm512_unpackhi_pd(r[0], r[1]), a2 = _mm512_unpacklo_pd(r[2], r[3]),
                  a3 = _mm512_unpackhi_pd(r[2], r[3]), a4 = _mm512_unpacklo_pd(r[4], r[5]), a5 = _mm512_unpackhi_pd(r[4], r[5]),
                  a6 = _mm512_unpacklo_pd(r[6], r[7]), a7 = _mm512_unpackhi_pd(r[6], r[7]);
    // a0: (k0d0 k1d0 | k0d2 k1d2 | k0d4 k1d4 | k0d6 k1d6), a1 the odd dimensions; likewise a2.. for keys 2, 3 and so on
    const __m512d b0 = _mm512_shuffle_f64x2(a0, a2, 0x88), b1 = _mm512_shuffle_f64x2(a0, a2, 0xdd), b2 = _mm512_shuffle_f64x2(a1, a3, 0x88),
                  b3 = _mm512_shuffle_f64x2(a1, a3, 0xdd), b4 = _mm512_shuffle_f64x2(a4, a6, 0x88), b5 = _mm512_shuffle_f64x2(a4, a6, 0xdd),
                  b6 = _mm512_shuffle_f64x2(a5, a7, 0x88), b7 = _mm512_shuffle_f64x2(a5, a7, 0xdd);
    // b0: (k01 d0 | k01 d4 | k23 d0 | k23 d4), b1: (k01 d2 | k01 d6 | k23 d2 | k23 d6), b2/b3 the same for d1, d5 / d3, d7; b4.. keys 4..7
    const __m512d c[8] = {_mm512_shuffle_f64x2(b0, b4, 0x88), _mm512_shuffle_f64x2(b2, b6, 0x88), _mm512_shuffle_f64x2(b1, b5, 0x88),
                          _mm512_shuffle_f64x2(b3, b7, 0x88), _mm512_shuffle_f64x2(b0, b4, 0xdd), _mm512_shuffle_f64x2(b2, b6, 0xdd),
                          _mm512_shuffle_f64x2(b1, b5, 0xdd), _mm512_shuffle_f64x2(b3, b7, 0xdd)};
    for (int i = 0; i < 8; ++i) _mm512_storeu_pd(dst + (d0 + i) * kKeyBlock, c[i]);
  }
  return _mm_movemask_epi8(bad) == 0;
}
#endif

}  // namespace detail

// Which code runs: 0 scalar, 1 AVX-512F (when the host has it). For the tests; attention() takes the best by default.
enum class Target { Best, Scalar, Avx512 };
inline const char* target_name(Target t) {
#ifdef VGPU_SDPA_EXACT_X86
  if (t == Target::Avx512 || (t == Target::Best && detail::have_avx512())) return "avx512";
#endif
  (void)t;
  return "scalar";
}

// The whole operation. q: [B, Hq, Sq, D] doubles (the I/O type's values). k: [B, Hk, c1 - c0, D] and v: [B, Hv, c1 - c0, Dv], 16-bit, dense.
// out: [B, Hq, Sq, Dv]. round_io(double) -> double: the exact path's rounding of a probability to the I/O type. par(items, body): runs
// body(i) for i in [0, items), on any threads, each item once. Returns false (out unspecified) for what it does not take (top of the file).
template <class RoundIo, class Par>
bool attention(const Shape& s, const double* q, const uint16_t* k, const uint16_t* v, RoundIo&& round_io, Par&& par, double* out,
               Target target = Target::Best) {
  const int64_t band = s.c1 - s.c0;
  if (band < 1 || s.B < 1 || s.Hq < 1 || s.Hk < 1 || s.Hv < 1 || s.Sq < 1 || s.D < 1 || s.Dv < 1 || s.Hq % s.Hk || s.Hq % s.Hv) return false;
  const int64_t nblk = (band + kKeyBlock - 1) / kKeyBlock;
  const uint64_t kt_per = uint64_t(nblk) * kKeyBlock * uint64_t(s.D), vd_per = uint64_t(band) * uint64_t(s.Dv);
  if ((uint64_t(s.B * s.Hk) * kt_per + uint64_t(s.B * s.Hv) * vd_per) * 8 > kMaxWidenedBytes) return false;
  for (int64_t i = 0, n = s.B * s.Hq * s.Sq * s.D; i < n; ++i)
    if (!std::isfinite(q[i])) return false;
  bool avx = false;
#ifdef VGPU_SDPA_EXACT_X86
  avx = target == Target::Avx512 || (target == Target::Best && detail::have_avx512());
  if (avx && !detail::have_avx512()) return false;
#endif
  // 1. Widen: K into blocks of [D][kKeyBlock] (keys past the band are zero), V as rows of doubles. One item per (head, block of K) or (head, V).
  // (Round 23, patch 0052, docs/ergo-profile-r23.md: up to kKeepBytes the two buffers are the calling thread's, kept between calls and not
  // zeroed: a local Ergo layer's decode step made 8 MB of fresh zeroed vectors per call, and the zeroing and page faults were most of its
  // time. Every element a later step reads is written below, the keys past the band in K's last block as zeros.)
  const size_t kt_n = static_cast<size_t>(uint64_t(s.B * s.Hk) * kt_per), vd_n = static_cast<size_t>(uint64_t(s.B * s.Hv) * vd_per);
  constexpr size_t kKeepBytes = size_t{64} << 20;
  thread_local std::vector<double> kt_keep, vd_keep;
  std::vector<double> kt_own, vd_own;
  std::vector<double>& ktv = (kt_n + vd_n) * 8 <= kKeepBytes ? kt_keep : kt_own;
  std::vector<double>& vdv = (kt_n + vd_n) * 8 <= kKeepBytes ? vd_keep : vd_own;
  if (ktv.size() < kt_n) ktv.resize(kt_n);
  if (vdv.size() < vd_n) vdv.resize(vd_n);
  double* const kt = ktv.data();
  double* const vd = vdv.data();
  std::atomic<bool> finite{true};
  const int64_t kitems = s.B * s.Hk * nblk, vitems = s.B * s.Hv;
  par(kitems + vitems, [&](int64_t it) {
    bool ok = true;
    if (it < kitems) {
      const int64_t bh = it / nblk, blk = it % nblk;
      const uint16_t* src = k + static_cast<size_t>(bh * band) * s.D;
      double* dst = kt + static_cast<size_t>(bh) * kt_per + static_cast<size_t>(blk * kKeyBlock * s.D);
      // (Round 23: eight keys at a time, so that each store of a dimension fills one cache line of the [D][kKeyBlock] layout; one key at a
      // time stored to 128 lines 2 KiB apart. Keys past the band are zeros, read by the vector score loop and never used. A 16-bit value is
      // not finite exactly when its exponent field is all ones.)
      const uint16_t inf = s.f16 ? 0x7C00u : 0x7F80u;
      for (int64_t jj0 = 0; jj0 < kKeyBlock; jj0 += 8) {
        const int64_t j0 = blk * kKeyBlock + jj0, nj = std::max<int64_t>(0, std::min<int64_t>(8, band - j0));
#ifdef VGPU_SDPA_EXACT_X86
        if (avx && s.D % 8 == 0) {
          ok &= detail::widen_keys8_avx512(s.f16, src + std::min(j0, band - 1) * s.D, s.D, nj, dst + jj0);
          continue;
        }
#endif
        for (int64_t d = 0; d < s.D; ++d) {
          double* o = dst + d * kKeyBlock + jj0;
          for (int64_t t = 0; t < 8; ++t) {
            if (t >= nj) {
              o[t] = 0.0;
              continue;
            }
            const uint16_t h = src[(j0 + t) * s.D + d];
            ok &= (h & inf) != inf;
            o[t] = detail::widen(s.f16, h);
          }
        }
      }
    } else {
      const int64_t bh = it - kitems;
      const uint16_t* src = v + static_cast<size_t>(bh * band) * s.Dv;
      double* dst = vd + static_cast<size_t>(bh) * vd_per;
#ifdef VGPU_SDPA_EXACT_X86
      if (avx) {
        ok = detail::widen_row_avx512(s.f16, src, vd_per, dst);
      } else
#endif
      {
        const uint16_t inf = s.f16 ? 0x7C00u : 0x7F80u;
        for (uint64_t x = 0; x < vd_per; ++x) {
          dst[x] = detail::widen(s.f16, src[x]);
          ok &= (src[x] & inf) != inf;
        }
      }
    }
    if (!ok) finite.store(false, std::memory_order_relaxed);
  });
  if (!finite.load()) return false;
  // 2. One item per (batch, query head): every row's scores, softmax, probabilities and output.
  std::atomic<bool> good{true};
  par(s.B * s.Hq, [&](int64_t bh) {
    const int64_t b = bh / s.Hq, h = bh % s.Hq, hk = h / (s.Hq / s.Hk), hv = h / (s.Hq / s.Hv);
    const double* ktb = kt + static_cast<size_t>(b * s.Hk + hk) * kt_per;
    const double* vdb = vd + static_cast<size_t>(b * s.Hv + hv) * vd_per;
    std::vector<double> sc(static_cast<size_t>(band));
    for (int64_t i = 0; i < s.Sq; ++i) {
      const double* qi = q + static_cast<size_t>((bh * s.Sq + i) * s.D);
      double* oi = out + static_cast<size_t>((bh * s.Sq + i) * s.Dv);
      int64_t lo = 0, hi = band - 1;
      if (s.lo) lo = std::max<int64_t>(s.lo[i] - s.c0, 0), hi = std::min<int64_t>(s.hi[i] - s.c0, band - 1);
      if (lo > hi) {   // keeps no key: the exact path's probabilities are all 0 and its chains stay at +0
        std::fill(oi, oi + s.Dv, 0.0);
        continue;
      }
      double* row = sc.data();
#ifdef VGPU_SDPA_EXACT_X86
      if (avx) detail::scores_avx512(qi, ktb, s.D, lo, hi, s.scale, row);
      else
#endif
        detail::scores_scalar(qi, ktb, s.D, lo, hi, s.scale, row);
      const int64_t n = hi - lo + 1;
      double m = -INFINITY;
      for (int64_t j = 0; j < n; ++j) m = std::max(m, row[j]);
      if (m == -INFINITY) {
        std::fill(oi, oi + s.Dv, 0.0);
        continue;
      }
      double z = 0.0;
      for (int64_t j = 0; j < n; ++j) {
        const double e = std::exp(row[j] - m);
        row[j] = e;
        z += e;
      }
      for (int64_t j = 0; j < n; ++j) row[j] = round_io(row[j] / z);
#ifdef VGPU_SDPA_EXACT_X86
      if (avx) detail::pv_avx512(row, vdb, s.Dv, lo, hi, oi);
      else
#endif
        detail::pv_scalar(row, vdb, s.Dv, lo, hi, oi);
      for (int64_t e = 0; e < s.Dv; ++e)
        if (!std::isfinite(oi[e])) good.store(false, std::memory_order_relaxed);
    }
  });
  return good.load();
}

}  // namespace vgpu::turbo_sdpa_exact

#pragma GCC pop_options
