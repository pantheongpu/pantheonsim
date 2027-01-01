// CPU turbo, matrix products for the library shims (patch 0027, docs/ergo-lt.md): 16-bit operands with any number of columns (a prefill-shaped
// token batch, or a decode product the patch 0021 path does not take), and block-scaled FP4 / FP8 operands dequantised a block at a time.
// Enterprise only; the cuBLAS and cuBLASLt shims call these under `--mode turbo`.
//
// Three products, all of D = op(A) * op(B) with B already laid out as n contiguous columns of k elements:
//
//   gemm_tn       the rows of op(A) are contiguous in device memory (a weight matrix as nn.Linear holds it). Each output is one dot product.
//                 Four columns of B at a time on AVX-512 (a row of A is loaded, and widened, once for four products: AVX512-BF16 vdpbf16ps
//                 or widening FMA); the columns left over, and every column on AVX2, through the row kernels of turbo_gemv.hpp. A block of
//                 rows stays in cache while the columns pass over it.
//   gemm_nn       the columns of op(A) are contiguous (`x @ W` with W stored [in, out]). Each output column is built up as
//                 y += A[:, p] * b[p], four columns of A to a pass, widening A on the fly.
//   gemm_tn_f32d  dequantised operands (floats that hold value * scale exactly), rows produced by a callback (the dequantisation), sums in
//                 double: a product of two such floats is exact in double, so only the order of the additions differs from the exact path.
//
// The matrix A is never copied whole: it comes through a callback in pieces of about 256 KiB (times the thread count when the product is
// large enough to be shared out). The result does not depend on the thread count: every output is computed by the same instructions on the
// same operands whichever thread runs it.
//
// Differences from the exact shim path (allowed in turbo, docs/modes.md): fused multiply-add, f32 partial sums in a different order for
// gemm_tn (gemm_nn keeps the order of p), and vdpbf16ps reading denormal bf16 inputs as zero. A value's class is kept (NaN, infinity, zero).
#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#endif

#include "vgpu/host_gpu_r28_defaults.hpp"   // (patch 0109: r28_env, the switches' reader)
#include "vgpu/simd/turbo.hpp"
#include "vgpu/simd/turbo_gemv.hpp"
#include "vgpu/simd/turbo_gemv_mt.hpp"       // (patch 0109: Pool)

namespace vgpu::turbo_gemm16 {

using turbo_gemv::Fmt;
using Caps = vgpu::simd::turbo::Caps;

// y[i] += sum over p < np of A[i + p * m] * w[p], i < m (np contiguous columns of m 16-bit elements).
using AxpyFn = void (*)(const uint16_t* A, int64_t m, int64_t np, const float* w, float* y);
// (patch 0109) The same with column p at A + p * ld.
using AxpyLdFn = void (*)(const uint16_t* A, int64_t m, int64_t ld, int64_t np, const float* w, float* y);
// out[r + c * ldo] = sum over p < k of A[r * k + p] * X_c[p] for four vectors c < 4 (xraw + c * k as stored, xf + c * k as floats; a kernel
// reads one of the two, as RowsFn does).
using Rows4Fn = void (*)(const uint16_t* A, int64_t k, int64_t nrows, const uint16_t* xraw, const float* xf, float* out, int64_t ldo);
// out[r] = sum over p < k of A[r * k + p] * x[p] in double, r < nrows (floats widened exactly).
using DotdFn = void (*)(const float* A, int64_t k, int64_t nrows, const float* x, double* out);

inline bool available(const Caps& c) { return c.avx2 && c.fma && c.f16c; }
inline bool wide(const Caps& c) { return c.avx512f && c.avx512bw && c.avx512vl && c.avx512dq; }
// Whether the row kernel for `fmt` reads the vector as stored (vdpbf16ps) and not as floats.
inline bool raw_vector(Fmt fmt, const Caps& c) { return fmt == Fmt::Bf16 && wide(c) && c.avx512bf16; }

namespace detail {
// (patch 0054) The biased exponents of the nonzero bf16 values seen (emin = 255, emax = 0: none) and whether any was denormal, infinite or NaN.
struct ERange16 {
  int emin = 255, emax = 0;
  bool ok = true;
};
}  // namespace detail

#if defined(__x86_64__) && defined(__GNUC__)

namespace detail {

// (round 30 part J, patch 0109) `ld`: column p of A starts at A + p * ld (ld >= m); the original form is ld == m. Each element's chain is the
// same whatever m, ld and A's offset are (the same instructions on the same operands, a lane masked or not), which NN_ROWS relies on.
template <Fmt F>
__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,fma")))
void axpy_ld_avx512(const uint16_t* A, int64_t m, int64_t ld, int64_t np, const float* w, float* y) {
  using turbo_gemv::detail::widen512;
  using turbo_gemv::detail::widen512_masked;
  const int64_t tail = m & 15;
  const __mmask16 tm = __mmask16((1u << tail) - 1u);
  int64_t p = 0;
  for (; p + 4 <= np; p += 4) {
    const uint16_t *a0 = A + p * ld, *a1 = a0 + ld, *a2 = a1 + ld, *a3 = a2 + ld;
    const __m512 w0 = _mm512_set1_ps(w[p]), w1 = _mm512_set1_ps(w[p + 1]), w2 = _mm512_set1_ps(w[p + 2]), w3 = _mm512_set1_ps(w[p + 3]);
    int64_t i = 0;
    for (; i + 16 <= m; i += 16) {
      __m512 t = _mm512_loadu_ps(y + i);
      t = _mm512_fmadd_ps(widen512<F>(a0 + i), w0, t);
      t = _mm512_fmadd_ps(widen512<F>(a1 + i), w1, t);
      t = _mm512_fmadd_ps(widen512<F>(a2 + i), w2, t);
      t = _mm512_fmadd_ps(widen512<F>(a3 + i), w3, t);
      _mm512_storeu_ps(y + i, t);
    }
    if (tail) {
      __m512 t = _mm512_maskz_loadu_ps(tm, y + i);
      t = _mm512_fmadd_ps(widen512_masked<F>(a0 + i, tm), w0, t);
      t = _mm512_fmadd_ps(widen512_masked<F>(a1 + i, tm), w1, t);
      t = _mm512_fmadd_ps(widen512_masked<F>(a2 + i, tm), w2, t);
      t = _mm512_fmadd_ps(widen512_masked<F>(a3 + i, tm), w3, t);
      _mm512_mask_storeu_ps(y + i, tm, t);
    }
  }
  for (; p < np; ++p) {
    const uint16_t* a0 = A + p * ld;
    const __m512 w0 = _mm512_set1_ps(w[p]);
    int64_t i = 0;
    for (; i + 16 <= m; i += 16) _mm512_storeu_ps(y + i, _mm512_fmadd_ps(widen512<F>(a0 + i), w0, _mm512_loadu_ps(y + i)));
    if (tail) _mm512_mask_storeu_ps(y + i, tm, _mm512_fmadd_ps(widen512_masked<F>(a0 + i, tm), w0, _mm512_maskz_loadu_ps(tm, y + i)));
  }
}
template <Fmt F>
__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,fma")))
void axpy_avx512(const uint16_t* A, int64_t m, int64_t np, const float* w, float* y) { axpy_ld_avx512<F>(A, m, m, np, w, y); }

__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,fma")))
inline float sum512(__m512 a, __m512 b) { return _mm512_reduce_add_ps(_mm512_add_ps(a, b)); }

// Four vectors against each row, the row loaded once per step: bf16 pairs by vdpbf16ps, two partial sums per vector.
__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,avx512bf16,fma")))
inline void rows4_bf16_dp(const uint16_t* A, int64_t k, int64_t nrows, const uint16_t* x, const float*, float* out, int64_t ldo) {
  const uint16_t *x0 = x, *x1 = x + k, *x2 = x + 2 * k, *x3 = x + 3 * k;
  for (int64_t r = 0; r < nrows; ++r) {
    const uint16_t* a = A + r * k;
    __m512 s0 = _mm512_setzero_ps(), s1 = s0, s2 = s0, s3 = s0, t0 = s0, t1 = s0, t2 = s0, t3 = s0;
    int64_t p = 0;
    for (; p + 64 <= k; p += 64) {
      const __m512bh a0 = (__m512bh)(_mm512_loadu_si512(a + p)), a1 = (__m512bh)(_mm512_loadu_si512(a + p + 32));
      s0 = _mm512_dpbf16_ps(s0, a0, (__m512bh)(_mm512_loadu_si512(x0 + p)));
      s1 = _mm512_dpbf16_ps(s1, a0, (__m512bh)(_mm512_loadu_si512(x1 + p)));
      s2 = _mm512_dpbf16_ps(s2, a0, (__m512bh)(_mm512_loadu_si512(x2 + p)));
      s3 = _mm512_dpbf16_ps(s3, a0, (__m512bh)(_mm512_loadu_si512(x3 + p)));
      t0 = _mm512_dpbf16_ps(t0, a1, (__m512bh)(_mm512_loadu_si512(x0 + p + 32)));
      t1 = _mm512_dpbf16_ps(t1, a1, (__m512bh)(_mm512_loadu_si512(x1 + p + 32)));
      t2 = _mm512_dpbf16_ps(t2, a1, (__m512bh)(_mm512_loadu_si512(x2 + p + 32)));
      t3 = _mm512_dpbf16_ps(t3, a1, (__m512bh)(_mm512_loadu_si512(x3 + p + 32)));
    }
    for (; p + 32 <= k; p += 32) {
      const __m512bh a0 = (__m512bh)(_mm512_loadu_si512(a + p));
      s0 = _mm512_dpbf16_ps(s0, a0, (__m512bh)(_mm512_loadu_si512(x0 + p)));
      s1 = _mm512_dpbf16_ps(s1, a0, (__m512bh)(_mm512_loadu_si512(x1 + p)));
      s2 = _mm512_dpbf16_ps(s2, a0, (__m512bh)(_mm512_loadu_si512(x2 + p)));
      s3 = _mm512_dpbf16_ps(s3, a0, (__m512bh)(_mm512_loadu_si512(x3 + p)));
    }
    if (p < k) {
      const __mmask32 m = __mmask32((uint64_t(1) << (k - p)) - 1u);
      const __m512bh a0 = (__m512bh)(_mm512_maskz_loadu_epi16(m, a + p));
      t0 = _mm512_dpbf16_ps(t0, a0, (__m512bh)(_mm512_maskz_loadu_epi16(m, x0 + p)));
      t1 = _mm512_dpbf16_ps(t1, a0, (__m512bh)(_mm512_maskz_loadu_epi16(m, x1 + p)));
      t2 = _mm512_dpbf16_ps(t2, a0, (__m512bh)(_mm512_maskz_loadu_epi16(m, x2 + p)));
      t3 = _mm512_dpbf16_ps(t3, a0, (__m512bh)(_mm512_maskz_loadu_epi16(m, x3 + p)));
    }
    out[r] = sum512(s0, t0);
    out[ldo + r] = sum512(s1, t1);
    out[2 * ldo + r] = sum512(s2, t2);
    out[3 * ldo + r] = sum512(s3, t3);
  }
}

// Round 24 (patch 0054, docs/ergo-prefill-r24.md): rows4_bf16_dp for R rows at once (R <= 3), the four vectors' chunks loaded once for the R
// rows and each row's chunks once for the four vectors: 14 loads per 24 vdpbf16ps where rows4_bf16_dp makes 10 per 8. Every output is the
// same chain as there (its s over the chunks p, p + 64, ..., then the 32-element remainder; its t over p + 32, ..., then the masked tail;
// sum512(s, t)), so the bits are rows4_bf16_dp's whatever R; a NaN result is a NaN there too, its sign and payload as the compiler orders the
// final additions (the class-only NaN rule above, which every gemm_tn kernel already had).
template <int R>
__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,avx512bf16,fma")))
inline void rows4_bf16_dp_r(const uint16_t* A, int64_t k, const uint16_t* x, float* out, int64_t ldo) {
  __m512 s[R][4], t[R][4];
#pragma GCC unroll 4
  for (int r = 0; r < R; ++r)
#pragma GCC unroll 4
    for (int c = 0; c < 4; ++c) s[r][c] = _mm512_setzero_ps(), t[r][c] = _mm512_setzero_ps();
  int64_t p = 0;
  for (; p + 64 <= k; p += 64) {
    {
      __m512bh a[R];
#pragma GCC unroll 4
      for (int r = 0; r < R; ++r) a[r] = (__m512bh)(_mm512_loadu_si512(A + r * k + p));
#pragma GCC unroll 4
      for (int c = 0; c < 4; ++c) {
        const __m512bh xv = (__m512bh)(_mm512_loadu_si512(x + c * k + p));
#pragma GCC unroll 4
        for (int r = 0; r < R; ++r) s[r][c] = _mm512_dpbf16_ps(s[r][c], a[r], xv);
      }
    }
    {
      __m512bh a[R];
#pragma GCC unroll 4
      for (int r = 0; r < R; ++r) a[r] = (__m512bh)(_mm512_loadu_si512(A + r * k + p + 32));
#pragma GCC unroll 4
      for (int c = 0; c < 4; ++c) {
        const __m512bh xv = (__m512bh)(_mm512_loadu_si512(x + c * k + p + 32));
#pragma GCC unroll 4
        for (int r = 0; r < R; ++r) t[r][c] = _mm512_dpbf16_ps(t[r][c], a[r], xv);
      }
    }
  }
  for (; p + 32 <= k; p += 32)
#pragma GCC unroll 4
    for (int r = 0; r < R; ++r) {
      const __m512bh a0 = (__m512bh)(_mm512_loadu_si512(A + r * k + p));
#pragma GCC unroll 4
      for (int c = 0; c < 4; ++c) s[r][c] = _mm512_dpbf16_ps(s[r][c], a0, (__m512bh)(_mm512_loadu_si512(x + c * k + p)));
    }
  if (p < k) {
    const __mmask32 m = __mmask32((uint64_t(1) << (k - p)) - 1u);
#pragma GCC unroll 4
    for (int r = 0; r < R; ++r) {
      const __m512bh a0 = (__m512bh)(_mm512_maskz_loadu_epi16(m, A + r * k + p));
#pragma GCC unroll 4
      for (int c = 0; c < 4; ++c) t[r][c] = _mm512_dpbf16_ps(t[r][c], a0, (__m512bh)(_mm512_maskz_loadu_epi16(m, x + c * k + p)));
    }
  }
#pragma GCC unroll 4
  for (int r = 0; r < R; ++r)
#pragma GCC unroll 4
    for (int c = 0; c < 4; ++c) out[c * ldo + r] = sum512(s[r][c], t[r][c]);
}

// nrows rows (contiguous, k elements each) against the four vectors as rows4_bf16_dp, in runs of three (then two, one).
__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,avx512bf16,fma")))
inline void rows4_bf16_dp_blocked(const uint16_t* A, int64_t k, int64_t nrows, const uint16_t* x, const float*, float* out, int64_t ldo) {
  int64_t r = 0;
  for (; r + 3 <= nrows; r += 3) rows4_bf16_dp_r<3>(A + r * k, k, x, out + r, ldo);
  if (nrows - r == 2) rows4_bf16_dp_r<2>(A + r * k, k, x, out + r, ldo);
  else if (nrows - r == 1) rows4_bf16_dp_r<1>(A + r * k, k, x, out + r, ldo);
}

// ---- Round 24 (patch 0054): the FMA form of rows4_bf16_dp ----------------------------------------------------------------------------
// vdpbf16ps adds a pair as two fused multiply-adds, the high halves' product first, rounding to nearest each time, with denormal inputs read
// as zero and denormal results flushed (scripts/r24/dp_order_probe.cpp: 60 million lanes the same). Where no input is denormal, infinite or
// NaN and every nonzero product is a multiple of 2^-126 (the smallest nonzero exponents of A and of the four columns add up to 142 or more:
// a product is a multiple of 2^(Ea + Ex - 268)), no sum the chain makes can be denormal (a sum of multiples of 2^-126 rounds to one), so the
// flush never acts and the two FMAs are the same bits as the instruction; with no product reaching 2^128 (the largest exponents add up to
// 380 or less) none overflows either (a sum that does is infinite both ways). Two FMAs a pair run twice as fast as vdpbf16ps on this host
// (scripts/r24/dp_peak.cpp: 2 FMAs a cycle, half a vdpbf16ps). The chains are rows4_bf16_dp's: s over the chunks p, p + 64, ..., then the
// 32-element remainder; t over p + 32, ..., then the masked tail; sum512(s, t). Each chain is run on its own (s, then t: their order inside
// each is kept), four rows at a time, the rows' and the column quad's halves split into floats as they are read; k is cut into segments
// whose columns stay in L1, the sums kept between segments. The gate is decided per column quad (once per product) and per
// block of rows (once per block) before anything is computed; a quad that fails it is done by the dp kernel. VGPU_TURBO_GEMM16_FMA=0 off.

__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,avx512bf16,fma")))
inline void erange16(const uint16_t* src, int64_t n, ERange16* r) {
  __m512i mn = _mm512_set1_epi16(255), mx = _mm512_setzero_si512();
  __mmask32 bad = 0;
  const __m512i emask = _mm512_set1_epi16(0x7f80), nzmask = _mm512_set1_epi16(0x7fff), e255 = _mm512_set1_epi16(255);
  for (int64_t i = 0; i < n; i += 32) {
    const __mmask32 valid = i + 32 <= n ? ~__mmask32(0) : __mmask32((uint64_t(1) << (n - i)) - 1u);
    const __m512i v = _mm512_maskz_loadu_epi16(valid, src + i);
    const __m512i e = _mm512_srli_epi16(_mm512_and_si512(v, emask), 7);
    const __mmask32 nz = _mm512_test_epi16_mask(v, nzmask);   // (masked-off lanes read 0)
    bad |= nz & (_mm512_testn_epi16_mask(e, e) | _mm512_cmpeq_epi16_mask(e, e255));
    mn = _mm512_mask_min_epu16(mn, nz, mn, e);
    mx = _mm512_mask_max_epu16(mx, nz, mx, e);
  }
  alignas(64) uint16_t a[32], b[32];
  _mm512_store_si512(a, mn);
  _mm512_store_si512(b, mx);
  for (int i = 0; i < 32; ++i) r->emin = std::min<int>(r->emin, a[i]), r->emax = std::max<int>(r->emax, b[i]);
  r->ok = r->ok && !bad;
}
inline bool twin16_ok(const ERange16& a, const ERange16& x) {
  return a.ok && x.ok && a.emin + x.emin >= 142 && a.emax + x.emax <= 380;
}

// One chain (T = 0: s, T = 1: t) of R rows (R <= 4; row r at A + r * k) against the quad over the 64-element steps m0 .. m1 - 1, the 4R sums
// in sv between calls (sv[r * 4 + q]); `last`: then the chain's remainder (s) or tail (t). (The sums are named variables: as arrays the
// compiler kept some on the stack, and each step of those waited for a store and a load.)
#define VGPU_T16_EACH(M) \
  M(0, 0) M(0, 1) M(0, 2) M(0, 3) M(1, 0) M(1, 1) M(1, 2) M(1, 3) M(2, 0) M(2, 1) M(2, 2) M(2, 3) M(3, 0) M(3, 1) M(3, 2) M(3, 3)
template <int R, int T>
__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,avx512bf16,fma")))
inline void twin16_chain(const uint16_t* A, int64_t k, const uint16_t* X, int64_t m0, int64_t m1, bool last, __m512* sv) {
  const __m512i hi = _mm512_set1_epi32(int(0xffff0000u));
#define VGPU_T16_INIT(r, q) __m512 c##r##q = (r < R && m0 != 0) ? sv[r * 4 + q] : _mm512_setzero_ps();
  VGPU_T16_EACH(VGPU_T16_INIT)
#undef VGPU_T16_INIT
#define VGPU_T16_ROW(r)                                                                                                 \
  if (r < R) {                                                                                                          \
    const __m512i v = _mm512_maskz_loadu_epi16(m, A + r * k + p);                                                       \
    const __m512 ah = _mm512_castsi512_ps(_mm512_and_si512(v, hi)), al = _mm512_castsi512_ps(_mm512_slli_epi32(v, 16)); \
    c##r##0 = _mm512_fmadd_ps(al, xl0, _mm512_fmadd_ps(ah, xh0, c##r##0));                                              \
    c##r##1 = _mm512_fmadd_ps(al, xl1, _mm512_fmadd_ps(ah, xh1, c##r##1));                                              \
    c##r##2 = _mm512_fmadd_ps(al, xl2, _mm512_fmadd_ps(ah, xh2, c##r##2));                                              \
    c##r##3 = _mm512_fmadd_ps(al, xl3, _mm512_fmadd_ps(ah, xh3, c##r##3));                                              \
  }
  // (a macro, not a lambda: a lambda's body does not take the function's target attribute)
  // (the quad's columns split as they are read, like the rows: a pass splitting them into a buffer first waited on their loads)
#define VGPU_T16_X(q)                                                                                                     \
  const __m512i xv##q = _mm512_maskz_loadu_epi16(m, X + q * k + p);                                                       \
  const __m512 xh##q = _mm512_castsi512_ps(_mm512_and_si512(xv##q, hi)), xl##q = _mm512_castsi512_ps(_mm512_slli_epi32(xv##q, 16));
#define VGPU_T16_CHUNK(P, M)                                                                                                            \
  {                                                                                                                                     \
    const int64_t p = (P);                                                                                                              \
    const __mmask32 m = (M);                                                                                                            \
    VGPU_T16_X(0) VGPU_T16_X(1) VGPU_T16_X(2) VGPU_T16_X(3)                                                                             \
    VGPU_T16_ROW(0) VGPU_T16_ROW(1) VGPU_T16_ROW(2) VGPU_T16_ROW(3)                                                                     \
  }
  const __mmask32 all = ~__mmask32(0);
  for (int64_t st = m0; st < m1; ++st) VGPU_T16_CHUNK(st * 64 + 32 * T, all)
  if (last) {
    int64_t pe = m1 * 64;
    if (T == 0) {
      if (pe + 32 <= k) VGPU_T16_CHUNK(pe, all)
    } else {
      if (pe + 32 <= k) pe += 32;
      if (pe < k) VGPU_T16_CHUNK(pe, __mmask32((uint64_t(1) << (k - pe)) - 1u))
    }
  }
#undef VGPU_T16_CHUNK
#undef VGPU_T16_ROW
#undef VGPU_T16_X
#define VGPU_T16_SAVE(r, q) \
  if (r < R) sv[r * 4 + q] = c##r##q;
  VGPU_T16_EACH(VGPU_T16_SAVE)
#undef VGPU_T16_SAVE
}
#undef VGPU_T16_EACH

template <int R>
__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,avx512bf16,fma")))
inline void twin16_rows(const uint16_t* A, int64_t k, const uint16_t* X, int64_t m0, int64_t m1, bool last, __m512* sv) {
  twin16_chain<R, 0>(A, k, X, m0, m1, last, sv);
  twin16_chain<R, 1>(A, k, X, m0, m1, last, sv + 16);
}

struct Twin16Switch {
  bool on = true;
  Twin16Switch() {
    if (const char* v = std::getenv("VGPU_TURBO_GEMM16_FMA"); v && v[0] == '0') on = false;
  }
};
inline bool twin16_enabled() {
  static const Twin16Switch s;
  return s.on;
}
// Column quads done in the FMA form and with vdpbf16ps since the process started, counted per block of rows (the trace and the tests).
inline std::atomic<uint64_t>& twin16_quads() {
  static std::atomic<uint64_t> n{0};
  return n;
}
inline std::atomic<uint64_t>& dp16_quads() {
  static std::atomic<uint64_t> n{0};
  return n;
}

#ifndef VGPU_GEMM16_SEG_STEPS
#define VGPU_GEMM16_SEG_STEPS 16   // 64-element steps to a segment: the quad's 8 KiB of columns stay in L1 while the rows pass them
#endif

// The column quads j = 0, 4, .., n4 - 4 of `nrows` rows (k elements each, contiguous at A) against B's columns (k elements each), out[j * ldo]
// as fn4 would leave it: in the FMA form where twin16_ok holds for the rows and the quad (xr[j / 4]: the quad's exponents, erange16 of its
// 4k elements), else by fn4. Bits as fn4's (a NaN never reaches the FMA form).
__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,avx512bf16,fma")))
inline void quads_bf16(Rows4Fn fn4, const uint16_t* A, int64_t k, int64_t nrows, const uint16_t* B, const ERange16* xr, int64_t n4, float* out,
                       int64_t ldo) {
  ERange16 ra;
  erange16(A, nrows * k, &ra);
  constexpr int64_t kGroup = 16, kSeg = VGPU_GEMM16_SEG_STEPS;
  __m512 save[kGroup / 4][32];
  const int64_t steps = k / 64;
  uint64_t twin = 0, dp = 0;
  for (int64_t j = 0; j < n4; j += 4) {
    if (!twin16_ok(ra, xr[j / 4])) {
      fn4(A, k, nrows, B + j * k, nullptr, out + j * ldo, ldo);
      ++dp;
      continue;
    }
    ++twin;
    for (int64_t g = 0; g < nrows; g += kGroup) {
      const int64_t gn = std::min(kGroup, nrows - g);
      for (int64_t m0 = 0;; m0 += kSeg) {
        const bool last = steps - m0 <= kSeg;
        const int64_t m1 = last ? steps : m0 + kSeg;
        for (int64_t r = 0; r < gn; r += 4) {
          const uint16_t* const a = A + (g + r) * k;
          switch (std::min<int64_t>(4, gn - r)) {
            case 4: twin16_rows<4>(a, k, B + j * k, m0, m1, last, save[r / 4]); break;
            case 3: twin16_rows<3>(a, k, B + j * k, m0, m1, last, save[r / 4]); break;
            case 2: twin16_rows<2>(a, k, B + j * k, m0, m1, last, save[r / 4]); break;
            default: twin16_rows<1>(a, k, B + j * k, m0, m1, last, save[r / 4]); break;
          }
        }
        if (last) break;
      }
      for (int64_t r = 0; r < gn; ++r)
        for (int q = 0; q < 4; ++q) out[(j + q) * ldo + g + r] = sum512(save[r / 4][(r % 4) * 4 + q], save[r / 4][16 + (r % 4) * 4 + q]);
    }
  }
  if (twin) twin16_quads().fetch_add(twin, std::memory_order_relaxed);
  if (dp) dp16_quads().fetch_add(dp, std::memory_order_relaxed);
}

// The exponents of each column quad of B (n4 / 4 of them), for quads_bf16: one pass over the 4k elements of each.
__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,avx512bf16,fma")))
inline void quad_ranges(const uint16_t* B, int64_t k, int64_t n4, std::vector<ERange16>* xr) {
  xr->assign(size_t(n4 / 4), ERange16{});
  for (int64_t j = 0; j < n4; j += 4) erange16(B + j * k, 4 * k, &(*xr)[size_t(j / 4)]);
}

// The same with the row widened once per step and four FMAs (f16, and bf16 on a host without AVX512-BF16).
template <Fmt F>
__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,fma")))
void rows4_avx512(const uint16_t* A, int64_t k, int64_t nrows, const uint16_t*, const float* x, float* out, int64_t ldo) {
  using turbo_gemv::detail::widen512;
  using turbo_gemv::detail::widen512_masked;
  const float *x0 = x, *x1 = x + k, *x2 = x + 2 * k, *x3 = x + 3 * k;
  for (int64_t r = 0; r < nrows; ++r) {
    const uint16_t* a = A + r * k;
    __m512 s0 = _mm512_setzero_ps(), s1 = s0, s2 = s0, s3 = s0, t0 = s0, t1 = s0, t2 = s0, t3 = s0;
    int64_t p = 0;
    for (; p + 32 <= k; p += 32) {
      const __m512 a0 = widen512<F>(a + p), a1 = widen512<F>(a + p + 16);
      s0 = _mm512_fmadd_ps(a0, _mm512_loadu_ps(x0 + p), s0);
      s1 = _mm512_fmadd_ps(a0, _mm512_loadu_ps(x1 + p), s1);
      s2 = _mm512_fmadd_ps(a0, _mm512_loadu_ps(x2 + p), s2);
      s3 = _mm512_fmadd_ps(a0, _mm512_loadu_ps(x3 + p), s3);
      t0 = _mm512_fmadd_ps(a1, _mm512_loadu_ps(x0 + p + 16), t0);
      t1 = _mm512_fmadd_ps(a1, _mm512_loadu_ps(x1 + p + 16), t1);
      t2 = _mm512_fmadd_ps(a1, _mm512_loadu_ps(x2 + p + 16), t2);
      t3 = _mm512_fmadd_ps(a1, _mm512_loadu_ps(x3 + p + 16), t3);
    }
    for (; p + 16 <= k; p += 16) {
      const __m512 a0 = widen512<F>(a + p);
      s0 = _mm512_fmadd_ps(a0, _mm512_loadu_ps(x0 + p), s0);
      s1 = _mm512_fmadd_ps(a0, _mm512_loadu_ps(x1 + p), s1);
      s2 = _mm512_fmadd_ps(a0, _mm512_loadu_ps(x2 + p), s2);
      s3 = _mm512_fmadd_ps(a0, _mm512_loadu_ps(x3 + p), s3);
    }
    if (p < k) {
      const __mmask16 m = __mmask16((1u << (k - p)) - 1u);
      const __m512 a0 = widen512_masked<F>(a + p, m);
      t0 = _mm512_fmadd_ps(a0, _mm512_maskz_loadu_ps(m, x0 + p), t0);
      t1 = _mm512_fmadd_ps(a0, _mm512_maskz_loadu_ps(m, x1 + p), t1);
      t2 = _mm512_fmadd_ps(a0, _mm512_maskz_loadu_ps(m, x2 + p), t2);
      t3 = _mm512_fmadd_ps(a0, _mm512_maskz_loadu_ps(m, x3 + p), t3);
    }
    out[r] = sum512(s0, t0);
    out[ldo + r] = sum512(s1, t1);
    out[2 * ldo + r] = sum512(s2, t2);
    out[3 * ldo + r] = sum512(s3, t3);
  }
}

template <Fmt F>
__attribute__((target("avx2,fma,f16c")))
inline float widen1(uint16_t u) {
  if constexpr (F == Fmt::Bf16) return turbo_gemv::detail::bf16_to_f(u);
  else return _cvtsh_ss(u);
}

template <Fmt F>
__attribute__((target("avx2,fma,f16c")))
void axpy_ld_avx2(const uint16_t* A, int64_t m, int64_t ld, int64_t np, const float* w, float* y) {
  using turbo_gemv::detail::widen256;
  int64_t p = 0;
  for (; p + 4 <= np; p += 4) {
    const uint16_t *a0 = A + p * ld, *a1 = a0 + ld, *a2 = a1 + ld, *a3 = a2 + ld;
    const __m256 w0 = _mm256_set1_ps(w[p]), w1 = _mm256_set1_ps(w[p + 1]), w2 = _mm256_set1_ps(w[p + 2]), w3 = _mm256_set1_ps(w[p + 3]);
    int64_t i = 0;
    for (; i + 8 <= m; i += 8) {
      __m256 t = _mm256_loadu_ps(y + i);
      t = _mm256_fmadd_ps(widen256<F>(a0 + i), w0, t);
      t = _mm256_fmadd_ps(widen256<F>(a1 + i), w1, t);
      t = _mm256_fmadd_ps(widen256<F>(a2 + i), w2, t);
      t = _mm256_fmadd_ps(widen256<F>(a3 + i), w3, t);
      _mm256_storeu_ps(y + i, t);
    }
    for (; i < m; ++i) {
      float t = y[i];
      t = __builtin_fmaf(widen1<F>(a0[i]), w[p], t);
      t = __builtin_fmaf(widen1<F>(a1[i]), w[p + 1], t);
      t = __builtin_fmaf(widen1<F>(a2[i]), w[p + 2], t);
      t = __builtin_fmaf(widen1<F>(a3[i]), w[p + 3], t);
      y[i] = t;
    }
  }
  for (; p < np; ++p) {
    const uint16_t* a0 = A + p * ld;
    const __m256 w0 = _mm256_set1_ps(w[p]);
    int64_t i = 0;
    for (; i + 8 <= m; i += 8) _mm256_storeu_ps(y + i, _mm256_fmadd_ps(widen256<F>(a0 + i), w0, _mm256_loadu_ps(y + i)));
    for (; i < m; ++i) y[i] = __builtin_fmaf(widen1<F>(a0[i]), w[p], y[i]);
  }
}
template <Fmt F>
__attribute__((target("avx2,fma,f16c")))
void axpy_avx2(const uint16_t* A, int64_t m, int64_t np, const float* w, float* y) { axpy_ld_avx2<F>(A, m, m, np, w, y); }

__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,fma")))
inline void dotd_avx512(const float* A, int64_t k, int64_t nrows, const float* x, double* out) {
  for (int64_t r = 0; r < nrows; ++r) {
    const float* a = A + r * k;
    __m512d s0 = _mm512_setzero_pd(), s1 = s0, s2 = s0, s3 = s0;
    int64_t p = 0;
    for (; p + 32 <= k; p += 32) {
      s0 = _mm512_fmadd_pd(_mm512_cvtps_pd(_mm256_loadu_ps(a + p)), _mm512_cvtps_pd(_mm256_loadu_ps(x + p)), s0);
      s1 = _mm512_fmadd_pd(_mm512_cvtps_pd(_mm256_loadu_ps(a + p + 8)), _mm512_cvtps_pd(_mm256_loadu_ps(x + p + 8)), s1);
      s2 = _mm512_fmadd_pd(_mm512_cvtps_pd(_mm256_loadu_ps(a + p + 16)), _mm512_cvtps_pd(_mm256_loadu_ps(x + p + 16)), s2);
      s3 = _mm512_fmadd_pd(_mm512_cvtps_pd(_mm256_loadu_ps(a + p + 24)), _mm512_cvtps_pd(_mm256_loadu_ps(x + p + 24)), s3);
    }
    for (; p + 8 <= k; p += 8) s0 = _mm512_fmadd_pd(_mm512_cvtps_pd(_mm256_loadu_ps(a + p)), _mm512_cvtps_pd(_mm256_loadu_ps(x + p)), s0);
    if (p < k) {
      const __mmask8 m = __mmask8((1u << (k - p)) - 1u);
      s1 = _mm512_fmadd_pd(_mm512_cvtps_pd(_mm256_maskz_loadu_ps(m, a + p)), _mm512_cvtps_pd(_mm256_maskz_loadu_ps(m, x + p)), s1);
    }
    out[r] = _mm512_reduce_add_pd(_mm512_add_pd(_mm512_add_pd(s0, s1), _mm512_add_pd(s2, s3)));
  }
}

__attribute__((target("avx2,fma,f16c")))
inline void dotd_avx2(const float* A, int64_t k, int64_t nrows, const float* x, double* out) {
  for (int64_t r = 0; r < nrows; ++r) {
    const float* a = A + r * k;
    __m256d s0 = _mm256_setzero_pd(), s1 = s0, s2 = s0, s3 = s0;
    int64_t p = 0;
    for (; p + 16 <= k; p += 16) {
      s0 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(a + p)), _mm256_cvtps_pd(_mm_loadu_ps(x + p)), s0);
      s1 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(a + p + 4)), _mm256_cvtps_pd(_mm_loadu_ps(x + p + 4)), s1);
      s2 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(a + p + 8)), _mm256_cvtps_pd(_mm_loadu_ps(x + p + 8)), s2);
      s3 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(a + p + 12)), _mm256_cvtps_pd(_mm_loadu_ps(x + p + 12)), s3);
    }
    for (; p + 4 <= k; p += 4) s0 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(a + p)), _mm256_cvtps_pd(_mm_loadu_ps(x + p)), s0);
    s0 = _mm256_add_pd(_mm256_add_pd(s0, s1), _mm256_add_pd(s2, s3));
    __m128d h = _mm_add_pd(_mm256_castpd256_pd128(s0), _mm256_extractf128_pd(s0, 1));
    h = _mm_add_sd(h, _mm_unpackhi_pd(h, h));
    double t = 0.0;
    for (; p < k; ++p) t = __builtin_fma(double(a[p]), double(x[p]), t);
    out[r] = _mm_cvtsd_f64(h) + t;
  }
}

// One block of 16 E2M1 values (8 bytes, the lower-addressed value in the low nibble) times one scale.
__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq")))
inline void fp4_block16(const uint8_t* bytes, const float* value16, float scale, float* dst) {
  const __m128i w = _mm_cvtepu8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(bytes)));
  const __m128i lo = _mm_and_si128(w, _mm_set1_epi16(0x0f));
  const __m128i hi = _mm_slli_epi16(_mm_srli_epi16(w, 4), 8);
  const __m512i idx = _mm512_cvtepu8_epi32(_mm_or_si128(lo, hi));
  _mm512_storeu_ps(dst, _mm512_mul_ps(_mm512_permutexvar_ps(idx, _mm512_loadu_ps(value16)), _mm512_set1_ps(scale)));
}

}  // namespace detail

inline AxpyFn pick_axpy(Fmt fmt, const Caps& caps) {
  if (!available(caps)) return nullptr;
  if (wide(caps)) return fmt == Fmt::Bf16 ? detail::axpy_avx512<Fmt::Bf16> : detail::axpy_avx512<Fmt::F16>;
  return fmt == Fmt::Bf16 ? detail::axpy_avx2<Fmt::Bf16> : detail::axpy_avx2<Fmt::F16>;
}
// (patch 0109) The axpy kernel with a column stride of its own: y[i] += sum over p < np of A[i + p * ld] * w[p], i < m. Same chain per element
// as pick_axpy's kernel.
inline AxpyLdFn pick_axpy_ld(Fmt fmt, const Caps& caps) {
  if (!available(caps)) return nullptr;
  if (wide(caps)) return fmt == Fmt::Bf16 ? detail::axpy_ld_avx512<Fmt::Bf16> : detail::axpy_ld_avx512<Fmt::F16>;
  return fmt == Fmt::Bf16 ? detail::axpy_ld_avx2<Fmt::Bf16> : detail::axpy_ld_avx2<Fmt::F16>;
}
// The four-vector row kernel, or null (AVX2 hosts: the caller then takes the columns one at a time).
inline Rows4Fn pick_rows4(Fmt fmt, const Caps& caps) {
  if (!available(caps) || !wide(caps)) return nullptr;
  if (raw_vector(fmt, caps)) {
    // VGPU_TURBO_GEMM16_BLOCKED=0 (measurements) takes the rows one at a time as before patch 0054; the bits are the same either way.
    static const bool blocked = [] {
      const char* v = std::getenv("VGPU_TURBO_GEMM16_BLOCKED");
      return !(v && v[0] == '0');
    }();
    return blocked ? detail::rows4_bf16_dp_blocked : detail::rows4_bf16_dp;
  }
  return fmt == Fmt::Bf16 ? detail::rows4_avx512<Fmt::Bf16> : detail::rows4_avx512<Fmt::F16>;
}
inline DotdFn pick_dotd(const Caps& caps) {
  if (!available(caps)) return nullptr;
  return wide(caps) ? detail::dotd_avx512 : detail::dotd_avx2;
}
inline void fp4_block16(const uint8_t* bytes, const float* value16, float scale, float* dst, const Caps& caps) {
  if (wide(caps)) return detail::fp4_block16(bytes, value16, scale, dst);
  for (int e = 0; e < 16; ++e) dst[e] = value16[(bytes[e / 2] >> (4 * (e & 1))) & 15] * scale;
}

#else
namespace detail {   // (patch 0054's FMA form is x86 only: never taken here)
inline bool twin16_enabled() { return false; }
inline void quads_bf16(Rows4Fn, const uint16_t*, int64_t, int64_t, const uint16_t*, const ERange16*, int64_t, float*, int64_t) {}
inline void quad_ranges(const uint16_t*, int64_t, int64_t, std::vector<ERange16>*) {}
inline std::atomic<uint64_t>& twin16_quads() {
  static std::atomic<uint64_t> n{0};
  return n;
}
inline std::atomic<uint64_t>& dp16_quads() {
  static std::atomic<uint64_t> n{0};
  return n;
}
}  // namespace detail
inline AxpyFn pick_axpy(Fmt, const Caps&) { return nullptr; }
inline AxpyLdFn pick_axpy_ld(Fmt, const Caps&) { return nullptr; }
inline Rows4Fn pick_rows4(Fmt, const Caps&) { return nullptr; }
inline DotdFn pick_dotd(const Caps&) { return nullptr; }
inline void fp4_block16(const uint8_t* bytes, const float* value16, float scale, float* dst, const Caps&) {
  for (int e = 0; e < 16; ++e) dst[e] = value16[(bytes[e / 2] >> (4 * (e & 1))) & 15] * scale;
}
#endif

// n 16-bit values to floats (exact: bf16 by a shift, f16 by vcvtph2ps or the table-free scalar rule of the row kernels).
inline void widen(Fmt fmt, const uint16_t* x, float* xf, int64_t n) {
  if (fmt == Fmt::Bf16) {
    for (int64_t p = 0; p < n; ++p) {
      const uint32_t w = uint32_t(x[p]) << 16;
      std::memcpy(&xf[p], &w, 4);
    }
  } else {
#if defined(__x86_64__) && defined(__GNUC__)
    turbo_gemv::detail::widen_f16_vector(x, xf, n);
#endif
  }
}

// k E2M1 values starting at nibble `first` of raw (element i is nibble i: byte i / 2, low nibble first), each times the scale of its block:
// dst[p] = value16[nibble(first + p)] * scale(p / block). value16 holds the sixteen E2M1 values; value * scale must be exact in float (it is
// for E2M1 with a UE4M3 or a moderate power-of-two scale: at most six significant bits).
template <class ScaleOf>
void dequant_fp4(const uint8_t* raw, size_t first, int64_t k, int block, const float* value16, ScaleOf&& scale, float* dst, const Caps& caps) {
  int64_t p = 0;
  if (block == 16 && (first & 1) == 0)
    for (; p + 16 <= k; p += 16) fp4_block16(raw + (first + size_t(p)) / 2, value16, scale(p / 16), dst + p, caps);
  for (; p < k; ++p) {
    const size_t i = first + size_t(p);
    dst[p] = value16[(raw[i / 2] >> (4 * (i & 1))) & 15] * scale(p / block);
  }
}

// k one-byte values (FP8) times the scale of their block: dst[p] = value256[raw[p]] * scale(p / block).
template <class ScaleOf>
void dequant_fp8(const uint8_t* raw, int64_t k, int block, const float* value256, ScaleOf&& scale, float* dst) {
  for (int64_t p0 = 0; p0 < k; p0 += block) {
    const float s = scale(p0 / block);
    const int64_t pe = std::min<int64_t>(k, p0 + block);
    for (int64_t p = p0; p < pe; ++p) dst[p] = value256[raw[p]] * s;
  }
}

namespace detail {
inline std::vector<uint16_t>& tls_u16() {
  thread_local std::vector<uint16_t> v;
  return v;
}
inline std::vector<float>& tls_f32(int which) {
  thread_local std::vector<float> v[2];
  return v[which];
}
constexpr int64_t kBlockBytes = 256 * 1024;   // a piece of A that stays in a core's L2 beside the vector it meets

// Round 25 (docs/ergo-prefill-r25.md): rows of A that do not start on a 64-byte boundary. Every 64-byte load of such a row is split across
// two cache lines; a block of A is read once per column quad (128 times for n = 512), so the splits cost a third of the bf16 prefill product
// on 16 threads (measured: 8192 x 512 x 8192 with the weights 16 or 32 bytes off a line, 127 ms on 16 threads and 108 on 8; on a line, 96 ms
// on both). Such a block is copied once to a 64-byte aligned buffer of the running thread and multiplied there: the same values, so the
// same bits. VGPU_TURBO_GEMM16_ALIGN=0 turns it off. aligned_rows returns p itself when p is on a line (or the switch is off).
inline bool align_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("VGPU_TURBO_GEMM16_ALIGN");
    return !(v && v[0] == '0');
  }();
  return on;
}
inline std::atomic<uint64_t>& aligned_blocks() {   // blocks copied to a line boundary since the process started (the trace and the tests)
  static std::atomic<uint64_t> n{0};
  return n;
}
inline uint16_t* aligned_buf(size_t elems) {
  thread_local std::vector<uint16_t> v;
  if (v.size() < elems + 32) v.resize(elems + 32);
  const uintptr_t a = (reinterpret_cast<uintptr_t>(v.data()) + 63) & ~uintptr_t(63);
  return reinterpret_cast<uint16_t*>(a);
}
inline const uint16_t* aligned_rows(const uint16_t* p, int64_t rows, int64_t k) {
  if (!(reinterpret_cast<uintptr_t>(p) & 63) || !align_enabled()) return p;
  uint16_t* d = aligned_buf(size_t(rows) * size_t(k));
  std::memcpy(d, p, size_t(rows) * size_t(k) * 2);
  aligned_blocks().fetch_add(1, std::memory_order_relaxed);
  return d;
}
}  // namespace detail

// Round 30 part J (patch 0109, docs/cpuamx-r30.md), VGPU_TURBO_NN_ROWS=1: a gemm_nn (or gemm_nn_view) with fewer output columns than threads (a
// decode product, n = 1) shares out the ROWS of the output as well, not only its columns: before, n = 1 ran on one thread whatever the size.
// SAME BITS as the old split: an output element's chain (its fused multiply-adds in the order of p, in the same segments of columns, in the
// same fours) does not depend on which rows a call covers, and the rows are cut at multiples of 16, so every element meets the kernel's vector
// body or its tail exactly as in one call over all m rows. The parts run on turbo_gemv::Pool (threads that live as long as the process).
// Off unless the text is exactly "1" (read through r28_env, so VGPU_HOST_GPU_DEFAULTS=0 is a control).
inline bool nn_rows_switch(const char* v) { return v && v[0] == '1' && !v[1]; }
inline std::atomic<uint64_t>& nn_rows_products() {   // products whose rows were shared out (the exit line and the tests)
  static std::atomic<uint64_t> n{0};
  return n;
}
inline bool nn_rows_on() {
  static const bool on = [] {
    const bool o = nn_rows_switch(vgpu::hostgpu::r28_env("VGPU_TURBO_NN_ROWS"));
    if (o)
      std::atexit([] {
        const char* q = std::getenv("VGPU_QUIET");
        if (!(q && q[0] == '1')) std::fprintf(stderr, "vgpu turbo nn_rows: on=1 products=%llu\n", (unsigned long long)nn_rows_products().load());
      });
    return o;
  }();
  return on;
}
// How many row parts each output column is cut into; 0: the columns-only split. At least 64 rows and 32 Ki elements of the operator a part.
inline int64_t nn_row_parts(bool on, int64_t m, int64_t n, int64_t k, unsigned threads) {
  if (!on || threads <= 1 || n <= 0 || n >= int64_t(threads) || m <= 0 || k <= 0) return 0;
  static const int64_t min_rows = [] {   // (VGPU_TURBO_NN_ROWS_MIN: the fewest rows a part may have; measurements)
    const char* v = std::getenv("VGPU_TURBO_NN_ROWS_MIN");
    const long r = v && *v ? std::atol(v) : 64;
    return int64_t(r >= 16 ? r : 16);
  }();
  static const int64_t max_parts = [] {   // (VGPU_TURBO_NN_ROWS_PARTS: the most parts of one column; measured best at 4 on the c7i rig)
    const char* v = std::getenv("VGPU_TURBO_NN_ROWS_PARTS");
    const long r = v && *v ? std::atol(v) : 4;
    return int64_t(r >= 2 ? r : 2);
  }();
  int64_t want = std::min<int64_t>((int64_t(threads) + n - 1) / n, max_parts);
  want = std::min<int64_t>(want, m / min_rows);
  want = std::min<int64_t>(want, (m * k) >> 15);
  return want >= 2 ? want : 0;
}
// Rows [i0, i1) of part r of `parts`: steps of a multiple of 16 rows from row 0 (the last part may be short or empty).
inline void nn_row_range(int64_t m, int64_t parts, int64_t r, int64_t* i0, int64_t* i1) {
  const int64_t step = (((m + parts - 1) / parts) + 15) & ~int64_t(15);
  *i0 = std::min(m, r * step);
  *i1 = std::min(m, (r + 1) * step);
}
// Runs item(0 .. items - 1) on up to `threads` threads of turbo_gemv::Pool (the caller's included), any order.
template <class Item>
void pool_items(unsigned threads, int64_t items, Item&& item) {
  std::atomic<int64_t> next{0};
  auto body = [&] {
    for (;;) {
      const int64_t it = next.fetch_add(1, std::memory_order_relaxed);
      if (it >= items) break;
      item(it);
    }
  };
  turbo_gemv::Pool::instance().run(unsigned(std::min<int64_t>(threads, items)), body);
}

// Runs item(0 .. items - 1): on `threads` threads through pfor(threads, items, item) when both are above 1, else in order on this thread.
template <class PFor, class Item>
void run_items(unsigned threads, int64_t items, PFor&& pfor, Item&& item) {
  if (threads > 1 && items > 1) {
    pfor(static_cast<unsigned>(std::min<int64_t>(threads, items)), items, item);
    return;
  }
  for (int64_t it = 0; it < items; ++it) item(it);
}

// out[i + j * ldo] = sum over p < k of A_i[p] * B[j * k + p], for i < m and j < n; A_i is row i of op(A), 16-bit, read through
//   copy_rows(dst, row0, nrows)   copies rows row0 .. row0 + nrows - 1 (k elements each) contiguously into dst; false on failure. Called
//                                 on the calling thread only.
// B is n contiguous columns of k elements as stored. threads: how many host threads the product may use (1: this thread only);
// pfor(nthreads, items, fn) runs fn(0 .. items - 1) on nthreads threads. Returns false (out unspecified) when the host has no kernel or a
// copy fails; the caller then runs the exact path.
template <class CopyRows, class PFor>
bool gemm_tn(Fmt fmt, int64_t m, int64_t n, int64_t k, const uint16_t* B, CopyRows&& copy_rows, float* out, int64_t ldo, const Caps& caps,
             unsigned threads, PFor&& pfor) {
  if (m <= 0 || n <= 0 || k <= 0) return false;
  const turbo_gemv::RowsFn fn = turbo_gemv::pick(fmt, caps);
  if (!fn) return false;
  const Rows4Fn fn4 = pick_rows4(fmt, caps);
  const bool twin = fn4 && n >= 4 && raw_vector(fmt, caps) && detail::twin16_enabled();
  std::vector<detail::ERange16> xr;
  if (twin) detail::quad_ranges(B, k, n / 4 * 4, &xr);
  const float* xf = nullptr;
  if (!raw_vector(fmt, caps)) {
    std::vector<float>& v = detail::tls_f32(0);
    if (v.size() < size_t(n) * size_t(k) + 16) v.resize(size_t(n) * size_t(k) + 16);
    widen(fmt, B, v.data(), n * k);
    xf = v.data();
  }
  const int64_t sub = std::max<int64_t>(1, detail::kBlockBytes / (k * 2));
  const int64_t chunk = std::min<int64_t>(m, sub * (threads > 1 ? 4 * int64_t(threads) : 1));
  std::vector<uint16_t>& raw = detail::tls_u16();
  if (raw.size() < size_t(chunk) * size_t(k) + 64) raw.resize(size_t(chunk) * size_t(k) + 64);
  // (round 25: the copied rows start on a 64-byte boundary, see aligned_rows; k * 2 bytes apart, so every row does when k is a multiple of 32)
  uint16_t* const buf = reinterpret_cast<uint16_t*>((reinterpret_cast<uintptr_t>(raw.data()) + 63) & ~uintptr_t(63));
  for (int64_t r0 = 0; r0 < m; r0 += chunk) {
    const int64_t nr = std::min(chunk, m - r0);
    if (!copy_rows(buf, r0, nr)) return false;
    run_items(threads, (nr + sub - 1) / sub, pfor, [&](int64_t it) {
      const int64_t s0 = it * sub, sn = std::min(sub, nr - s0);
      int64_t j = 0;
      if (twin) {   // (patch 0054: the same quads, in the FMA form where its gate holds)
        j = n / 4 * 4;
        detail::quads_bf16(fn4, buf + s0 * k, k, sn, B, xr.data(), j, out + r0 + s0, ldo);
      } else if (fn4)   // columns in fours from the first (so which kernel a column meets depends on n alone, never on the threads)
        for (; j + 4 <= n; j += 4) fn4(buf + s0 * k, k, sn, B + j * k, xf ? xf + j * k : nullptr, out + j * ldo + r0 + s0, ldo);
      for (; j < n; ++j) fn(buf + s0 * k, k, sn, B + j * k, xf ? xf + j * k : nullptr, out + j * ldo + r0 + s0);
    });
  }
  return true;
}

// out[i + j * ldo] = sum over p < k of A[i + p * lda] * B[j * k + p]: the columns of op(A) are contiguous, read through
//   copy_cols(dst, col0, ncols)   copies columns col0 .. col0 + ncols - 1 (m elements each) contiguously into dst; false on failure.
// Every output adds its terms in the order of p. The rest is as gemm_tn; threads share out the columns of the output.
template <class CopyCols, class PFor>
bool gemm_nn(Fmt fmt, int64_t m, int64_t n, int64_t k, const uint16_t* B, CopyCols&& copy_cols, float* out, int64_t ldo, const Caps& caps,
             unsigned threads, PFor&& pfor) {
  if (m <= 0 || n <= 0 || k <= 0) return false;
  const AxpyFn fn = pick_axpy(fmt, caps);
  if (!fn) return false;
  const AxpyLdFn fnl = pick_axpy_ld(fmt, caps);
  const int64_t rparts = fnl ? nn_row_parts(nn_rows_on(), m, n, k, threads) : 0;   // (patch 0109)
  std::vector<float>& v = detail::tls_f32(0);
  if (v.size() < size_t(n) * size_t(k) + 16) v.resize(size_t(n) * size_t(k) + 16);
  widen(fmt, B, v.data(), n * k);
  const float* const xf = v.data();
  for (int64_t j = 0; j < n; ++j) std::fill(out + j * ldo, out + j * ldo + m, 0.0f);
  const int64_t sub = std::max<int64_t>(1, detail::kBlockBytes / (m * 2));
  const int64_t chunk = std::min<int64_t>(k, sub * (threads > 1 ? 4 * int64_t(threads) : 1));
  std::vector<uint16_t>& raw = detail::tls_u16();
  if (raw.size() < size_t(chunk) * size_t(m) + 64) raw.resize(size_t(chunk) * size_t(m) + 64);
  uint16_t* const buf = raw.data();
  const int64_t parts = threads > 1 ? std::min<int64_t>(threads, n) : 1;
  for (int64_t p0 = 0; p0 < k; p0 += chunk) {
    const int64_t np = std::min(chunk, k - p0);
    if (!copy_cols(buf, p0, np)) return false;
    if (rparts) {   // (patch 0109, NN_ROWS) the same segments of columns, each call over a run of rows
      if (p0 == 0) nn_rows_products().fetch_add(1, std::memory_order_relaxed);
      pool_items(threads, n * rparts, [&](int64_t it) {
        const int64_t j = it / rparts;
        int64_t i0, i1;
        nn_row_range(m, rparts, it % rparts, &i0, &i1);
        if (i0 >= i1) return;
        for (int64_t s0 = 0; s0 < np; s0 += sub) fnl(buf + s0 * m + i0, i1 - i0, m, std::min(sub, np - s0), xf + j * k + p0 + s0, out + j * ldo + i0);
      });
      continue;
    }
    run_items(threads, parts, pfor, [&](int64_t part) {
      const int64_t j0 = part * n / parts, j1 = (part + 1) * n / parts;
      for (int64_t s0 = 0; s0 < np; s0 += sub) {
        const int64_t sn = std::min(sub, np - s0);
        for (int64_t j = j0; j < j1; ++j) fn(buf + s0 * m, m, sn, xf + j * k + p0 + s0, out + j * ldo);
      }
    });
  }
  return true;
}

// out[i + j * ldo] = sum over p < k of A_i[p] * Bf[j * k + p] in double, for operands already dequantised to floats:
//   fill_rows(dst, row0, nrows)   writes rows row0 .. row0 + nrows - 1 of op(A) (k floats each) into dst. Called from any thread.
// Each product of two floats is exact in double and the sums are double, so the result equals the exact path's whenever the partial sums
// are exact in double (terms that span less than 53 bits), whatever the order.
template <class FillRows, class PFor>
bool gemm_tn_f32d(int64_t m, int64_t n, int64_t k, const float* Bf, FillRows&& fill_rows, double* out, int64_t ldo, const Caps& caps,
                  unsigned threads, PFor&& pfor) {
  if (m <= 0 || n <= 0 || k <= 0) return false;
  const DotdFn fn = pick_dotd(caps);
  if (!fn) return false;
  const int64_t sub = std::max<int64_t>(1, detail::kBlockBytes / (k * 4));
  run_items(threads, (m + sub - 1) / sub, pfor, [&](int64_t it) {
    const int64_t r0 = it * sub, nr = std::min(sub, m - r0);
    std::vector<float>& v = detail::tls_f32(1);
    if (v.size() < size_t(nr) * size_t(k) + 16) v.resize(size_t(nr) * size_t(k) + 16);
    fill_rows(v.data(), r0, nr);
    for (int64_t j = 0; j < n; ++j) fn(v.data(), k, nr, Bf + j * k, out + j * ldo + r0);
  });
  return true;
}

}  // namespace vgpu::turbo_gemm16
