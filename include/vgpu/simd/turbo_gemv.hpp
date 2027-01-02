// CPU turbo, matrix-vector product with 16-bit operands (patch 0021, docs/ergo-moe.md): the rows of a half or bfloat16 matrix dotted with one
// vector, in one pass over the rows. Enterprise only; the cuBLAS shim calls it under `--mode turbo` for GemmEx with n = 1, T operands.
//
// What it replaces: the host GEMM of the exact path packs panels through a per-element loader and keeps every output a strict
// "round the product, round the sum" chain (nvidia/src/host_gemm.hpp), and the shim first copies the whole matrix out of device memory into a
// fresh buffer (page faults for every call). Here the rows come through a callback in blocks that stay in cache, each row is one
// widening-and-FMA (or AVX512-BF16 `vdpbf16ps`) pass with several accumulators, and nothing else touches the matrix.
//
// Results may differ from the exact path in the last bits (fused multiply-add, a different sum order; `vdpbf16ps` also treats denormal bf16
// inputs as zero). They may never change class: a NaN operand gives NaN, an infinity gives an infinity or NaN as the arithmetic says.
//
// Targets (chosen once from vgpu::simd::turbo::detect(), never per call): bf16 operands on AVX512-BF16 use vdpbf16ps; AVX-512F widens and
// FMAs (bf16 by a shift, f16 by vcvtph2ps); AVX2 + FMA + F16C do the same on 256 bits. A host below AVX2/FMA/F16C gets no function
// (pick() returns null) and the caller keeps the exact path.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>

#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#endif

#include "vgpu/simd/turbo.hpp"

namespace vgpu::turbo_gemv {

enum class Fmt { Bf16, F16 };

// out[r] = sum over p < k of A_r[p] * x[p] for nrows rows (A_r = A + r * k, contiguous); x is the vector as stored (xraw, 16-bit) and widened
// to float (xf, k floats) by the caller.
using RowsFn = void (*)(const uint16_t* A, int64_t k, int64_t nrows, const uint16_t* xraw, const float* xf, float* out);

#if defined(__x86_64__) && defined(__GNUC__)

namespace detail {

inline float bf16_to_f(uint16_t u) {
  const uint32_t w = uint32_t(u) << 16;
  float f;
  std::memcpy(&f, &w, 4);
  return f;
}

template <Fmt F>
__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,fma")))
inline __m512 widen512(const uint16_t* p) {
  const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
  if constexpr (F == Fmt::Bf16) return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(raw), 16));
  else return _mm512_cvtph_ps(raw);
}

template <Fmt F>
__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,fma")))
inline __m512 widen512_masked(const uint16_t* p, __mmask16 m) {
  const __m256i raw = _mm256_maskz_loadu_epi16(m, p);
  if constexpr (F == Fmt::Bf16) return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(raw), 16));
  else return _mm512_cvtph_ps(raw);
}

template <Fmt F>
__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,fma")))
void rows_avx512(const uint16_t* A, int64_t k, int64_t nrows, const uint16_t*, const float* xf, float* out) {
  for (int64_t r = 0; r < nrows; ++r) {
    const uint16_t* a = A + r * k;
    __m512 s0 = _mm512_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    int64_t p = 0;
    for (; p + 64 <= k; p += 64) {
      s0 = _mm512_fmadd_ps(widen512<F>(a + p), _mm512_loadu_ps(xf + p), s0);
      s1 = _mm512_fmadd_ps(widen512<F>(a + p + 16), _mm512_loadu_ps(xf + p + 16), s1);
      s2 = _mm512_fmadd_ps(widen512<F>(a + p + 32), _mm512_loadu_ps(xf + p + 32), s2);
      s3 = _mm512_fmadd_ps(widen512<F>(a + p + 48), _mm512_loadu_ps(xf + p + 48), s3);
    }
    for (; p + 16 <= k; p += 16) s0 = _mm512_fmadd_ps(widen512<F>(a + p), _mm512_loadu_ps(xf + p), s0);
    if (p < k) {
      const __mmask16 m = __mmask16((1u << (k - p)) - 1u);
      s1 = _mm512_fmadd_ps(widen512_masked<F>(a + p, m), _mm512_maskz_loadu_ps(m, xf + p), s1);
    }
    out[r] = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3)));
  }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,avx512bf16,fma")))
inline __m512i ld512(const uint16_t* p) { return _mm512_loadu_si512(p); }

// Round 24 (patch 0054, docs/ergo-prefill-r24.md): the bytes 2 KiB ahead of the row being read are asked for as it is read, as the MXFP4 GEMV
// does (turbo_fp4_gemv.hpp): the processor's own prefetcher stops at each 4 KiB page, and a decode product is the weights streamed from memory.
// 8192 x 8192 alone (scripts/r24/gemv16_bench.cpp): 82 to 99 GB/s at 16 threads, 75 to 88 at 8, 10.3 to 12.0 at 1. A prefetch reads nothing
// and cannot fault, so the bits are the same.
#ifndef VGPU_GEMV_AHEAD
#define VGPU_GEMV_AHEAD 2048
#endif

// bf16 pairs multiplied and added into f32 by vdpbf16ps: 32 elements per instruction.
__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,avx512bf16,fma")))
void rows_bf16_dp(const uint16_t* A, int64_t k, int64_t nrows, const uint16_t* xraw, const float* xf, float* out) {
  for (int64_t r = 0; r < nrows; ++r) {
    const uint16_t* a = A + r * k;
    __m512 s0 = _mm512_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    int64_t p = 0;
    for (; p + 128 <= k; p += 128) {
      const char* const ahead = reinterpret_cast<const char*>(reinterpret_cast<uintptr_t>(a + p) + VGPU_GEMV_AHEAD);   // (an address only)
      _mm_prefetch(ahead, _MM_HINT_T0);
      _mm_prefetch(ahead + 64, _MM_HINT_T0);
      _mm_prefetch(ahead + 128, _MM_HINT_T0);
      _mm_prefetch(ahead + 192, _MM_HINT_T0);
      s0 = _mm512_dpbf16_ps(s0, (__m512bh)(ld512(a + p)), (__m512bh)(ld512(xraw + p)));
      s1 = _mm512_dpbf16_ps(s1, (__m512bh)(ld512(a + p + 32)), (__m512bh)(ld512(xraw + p + 32)));
      s2 = _mm512_dpbf16_ps(s2, (__m512bh)(ld512(a + p + 64)), (__m512bh)(ld512(xraw + p + 64)));
      s3 = _mm512_dpbf16_ps(s3, (__m512bh)(ld512(a + p + 96)), (__m512bh)(ld512(xraw + p + 96)));
    }
    for (; p + 32 <= k; p += 32) s0 = _mm512_dpbf16_ps(s0, (__m512bh)(ld512(a + p)), (__m512bh)(ld512(xraw + p)));
    if (p < k) {
      const __mmask32 m = __mmask32((uint64_t(1) << (k - p)) - 1u);
      s1 = _mm512_dpbf16_ps(s1, (__m512bh)(_mm512_maskz_loadu_epi16(m, a + p)), (__m512bh)(_mm512_maskz_loadu_epi16(m, xraw + p)));
    }
    out[r] = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3)));
    (void)xf;
  }
}

template <Fmt F>
__attribute__((target("avx2,fma,f16c")))
inline __m256 widen256(const uint16_t* p) {
  const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
  if constexpr (F == Fmt::Bf16) return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw), 16));
  else return _mm256_cvtph_ps(raw);
}

template <Fmt F>
__attribute__((target("avx2,fma,f16c")))
void rows_avx2(const uint16_t* A, int64_t k, int64_t nrows, const uint16_t*, const float* xf, float* out) {
  for (int64_t r = 0; r < nrows; ++r) {
    const uint16_t* a = A + r * k;
    __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    int64_t p = 0;
    for (; p + 32 <= k; p += 32) {
      s0 = _mm256_fmadd_ps(widen256<F>(a + p), _mm256_loadu_ps(xf + p), s0);
      s1 = _mm256_fmadd_ps(widen256<F>(a + p + 8), _mm256_loadu_ps(xf + p + 8), s1);
      s2 = _mm256_fmadd_ps(widen256<F>(a + p + 16), _mm256_loadu_ps(xf + p + 16), s2);
      s3 = _mm256_fmadd_ps(widen256<F>(a + p + 24), _mm256_loadu_ps(xf + p + 24), s3);
    }
    for (; p + 8 <= k; p += 8) s0 = _mm256_fmadd_ps(widen256<F>(a + p), _mm256_loadu_ps(xf + p), s0);
    s0 = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    __m128 h = _mm_add_ps(_mm256_castps256_ps128(s0), _mm256_extractf128_ps(s0, 1));
    h = _mm_add_ps(h, _mm_movehl_ps(h, h));
    h = _mm_add_ss(h, _mm_shuffle_ps(h, h, 1));
    float tail = 0.f;
    for (; p < k; ++p) {
      float w;
      if constexpr (F == Fmt::Bf16) w = bf16_to_f(a[p]);
      else w = _cvtsh_ss(a[p]);
      tail = __builtin_fmaf(w, xf[p], tail);
    }
    out[r] = _mm_cvtss_f32(h) + tail;
  }
}

// k halves to floats (vcvtph2ps: exact for every half, denormals and NaN included).
__attribute__((target("avx2,f16c")))
inline void widen_f16_vector(const uint16_t* x, float* xf, int64_t k) {
  int64_t p = 0;
  for (; p + 8 <= k; p += 8) _mm256_storeu_ps(xf + p, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x + p))));
  for (; p < k; ++p) xf[p] = _cvtsh_ss(x[p]);
}

}  // namespace detail

// The function for `fmt` under `caps`; null when the host has no AVX2, FMA and F16C (the caller then keeps the exact path).
inline RowsFn pick(Fmt fmt, const vgpu::simd::turbo::Caps& caps) {
  if (!(caps.avx2 && caps.fma && caps.f16c)) return nullptr;
  if (caps.avx512f && caps.avx512bw && caps.avx512vl && caps.avx512dq) {
    if (fmt == Fmt::Bf16 && caps.avx512bf16) return detail::rows_bf16_dp;
    return fmt == Fmt::Bf16 ? detail::rows_avx512<Fmt::Bf16> : detail::rows_avx512<Fmt::F16>;
  }
  return fmt == Fmt::Bf16 ? detail::rows_avx2<Fmt::Bf16> : detail::rows_avx2<Fmt::F16>;
}

#else
inline RowsFn pick(Fmt, const vgpu::simd::turbo::Caps&) { return nullptr; }
#endif

// y = A x for an m x k matrix of 16-bit elements whose row r starts at element r * lda, as the shim holds it in device memory.
//   copy_rows(dst, row0, nrows)  copies rows row0 .. row0 + nrows - 1, each k elements, contiguously into dst (false on failure).
//   xraw                         the vector as stored (k elements).
// Rows come in blocks of about 256 KiB that stay in cache. Returns false (out unspecified) when no function applies or a copy fails; the
// caller then runs the exact path, which gives the same answer or the same error.
template <class CopyRows>
bool gemv_rows(Fmt fmt, int64_t m, int64_t k, const uint16_t* xraw, CopyRows&& copy_rows, float* out, const vgpu::simd::turbo::Caps& caps) {
  if (m <= 0 || k <= 0) return false;
  const RowsFn fn = pick(fmt, caps);
  if (!fn) return false;
  std::unique_ptr<float[]> xf(new float[size_t(k) + 16]);
  if (fmt == Fmt::Bf16) {
    for (int64_t p = 0; p < k; ++p) {
      const uint32_t w = uint32_t(xraw[p]) << 16;
      std::memcpy(&xf[p], &w, 4);
    }
  } else {
#if defined(__x86_64__) && defined(__GNUC__)
    detail::widen_f16_vector(xraw, xf.get(), k);
#endif
  }
  const int64_t rb = std::max<int64_t>(1, (256 * 1024) / (k * 2));
  const int64_t blk = std::min(rb, m);
  std::unique_ptr<uint16_t[]> raw(new uint16_t[size_t(blk) * size_t(k) + 64]);
  uint16_t* const buf = raw.get();
  for (int64_t r0 = 0; r0 < m; r0 += blk) {
    const int64_t nr = std::min(blk, m - r0);
    if (!copy_rows(buf, r0, nr)) return false;
    fn(buf, k, nr, xraw, xf.get(), out + r0);
  }
  return true;
}

}  // namespace vgpu::turbo_gemv
