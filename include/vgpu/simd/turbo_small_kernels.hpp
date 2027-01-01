// CPU turbo, the small kernels of an Ergo layer on the host (round 19, patch 0037, docs/ergo-attn.md): each function here is the
// arithmetic of one kernel of scripts/r16/ergo_real.cu (and scripts/r19/ergo_synth.cu, scripts/r17/fp4_layer.cu) written out in the
// kernel's own order of operations, so that it gives the bits the simulator gives for a launch of that kernel. They are only ever used
// through vgpu/sass/small_direct.hpp, which takes a launch off the simulator only after the simulator's own run of a launch of the same code
// and shape gave the same bits (the functions are transcriptions; the simulator's run is the proof).
//
// The kernels (bf16 is uint16_t; bf2f: the bits shifted up; f2bf: round to nearest even, any NaN to 0x7fc0, the program's own helpers):
//   rms     k_rms(in, intype, w, eps, n, out, outtype, bg, rg, res), grid G, block T: per block g, thread t sums  s = fma(v, v, s)  over
//           i = t, t + T, ... (v = in[g n + i] as intype says: 0 float, 1 bf16, 2 float rounded to bf16 first); the T sums are added in
//           shared memory as a tree (red[t] += red[t + o], o = T/2 .. 1); r = 1 / sqrt(red[0] / n + eps) (IEEE division and square root);
//           out = (v r) w[i], or with bg: bg[i] * that + rg[i] * res[g n + i] (each product and the sum rounded on its own); out as outtype.
//   relu2   k_relu2(in, intype, out, n): out[i] = f2bf(v * v), v = max(in[i] as bf16, 0).
//   combine k_combine(nrm, w, shared, out, n, topk): acc = sum_j (bf2f(nrm[j n + i]) * w[j]) in j order (each product and sum rounded);
//           out = f2bf(bf2f(f2bf(acc)) + bf2f(shared[i])). Without `shared` (fp4_layer.cu's form): out = f2bf(acc).
//   qk      k_qk(qkv, qn, kn, eps, cos, sin, rope, q, K, V, C, pos), 80 blocks of 128 (64 query heads, 8 key/value heads of 128): per head
//           an RMS norm with the shared-memory tree of x * x, t = bf2f(f2bf((x r) w)), and with rope  t = bf2f(f2bf(t cos + rot sin))
//           (rot = the pair's other element, negated for even d); q heads to q, k heads to row pos of K ([8][C][128]), v heads copied to V.
//
// Everything is plain IEEE single precision with fused multiply-add only where the kernel has one (std::fma); this file is compiled with
// contraction off so that the compiler adds none.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__x86_64__)
#include <immintrin.h>
#endif

#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")

namespace vgpu::turbo_small {

inline float bf2f(uint16_t b) {
  const uint32_t u = uint32_t(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
inline uint16_t f2bf(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t(0x7fc0);
  u += 0x7fffu + ((u >> 16) & 1u);
  return uint16_t(u >> 16);
}

// One block of k_rms. in: the block's n elements (float or bf16 bits as intype says); out: n elements of outtype. T: the block's threads.
inline void rms_block(const void* in, int intype, const float* w, float eps, int n, int T, void* out, int outtype, const float* bg, const float* rg,
                      const float* res) {
  auto ld = [&](int i) -> float {
    if (intype == 1) return bf2f(static_cast<const uint16_t*>(in)[i]);
    const float v = static_cast<const float*>(in)[i];
    return intype == 2 ? bf2f(f2bf(v)) : v;
  };
  std::vector<float> red(static_cast<size_t>(T));
  for (int t = 0; t < T; ++t) {
    float s = 0.f;
    for (int i = t; i < n; i += T) {
      const float v = ld(i);
      s = std::fma(v, v, s);
    }
    red[size_t(t)] = s;
  }
  for (int o = T / 2; o > 0; o >>= 1)
    for (int t = 0; t < o; ++t) red[size_t(t)] = red[size_t(t)] + red[size_t(t + o)];
  const float mean = red[0] / float(n);
  const float r = 1.0f / std::sqrt(mean + eps);
  for (int i = 0; i < n; ++i) {
    const float a = ld(i) * r;
    float v = a * w[i];
    if (bg) {
      const float p = bg[i] * v, q = rg[i] * res[i];
      v = p + q;
    }
    if (outtype == 1) static_cast<uint16_t*>(out)[i] = f2bf(v);
    else static_cast<float*>(out)[i] = v;
  }
}

inline void relu2(const void* in, int intype, uint16_t* out, int n) {
  for (int i = 0; i < n; ++i) {
    float v = intype == 1 ? bf2f(static_cast<const uint16_t*>(in)[i]) : bf2f(f2bf(static_cast<const float*>(in)[i]));
    v = v > 0.f ? v : 0.f;
    out[i] = f2bf(v * v);
  }
}

// shared null: fp4_layer.cu's form.
inline void combine(const uint16_t* nrm, const float* w, const uint16_t* shared, uint16_t* out, int n, int topk) {
  for (int i = 0; i < n; ++i) {
    float acc = 0.f;
    for (int j = 0; j < topk; ++j) {
      const float p = bf2f(nrm[size_t(j) * size_t(n) + size_t(i)]) * w[j];
      acc = acc + p;
    }
    if (shared) {
      const float a = bf2f(f2bf(acc)), b = bf2f(shared[i]);
      out[i] = f2bf(a + b);
    } else {
      out[i] = f2bf(acc);
    }
  }
}

constexpr int kQkHeadsQ = 64, kQkHeadsKV = 8, kQkDim = 128;
// One head g of k_qk (0 .. 63 query, 64 .. 71 key, 72 .. 79 value): src = qkv + g * 128; dst = the head's 128 output elements.
inline void qk_head(int g, const uint16_t* src, const float* qn, const float* kn, float eps, const float* cosv, const float* sinv, int rope,
                    uint16_t* dst) {
  constexpr int D = kQkDim;
  if (g >= kQkHeadsQ + kQkHeadsKV) {
    std::memcpy(dst, src, D * 2);
    return;
  }
  float x[D], red[D], t[D];
  for (int d = 0; d < D; ++d) {
    x[d] = bf2f(src[d]);
    red[d] = x[d] * x[d];
  }
  for (int o = D / 2; o > 0; o >>= 1)
    for (int d = 0; d < o; ++d) red[d] = red[d] + red[d + o];
  const float mean = red[0] / float(D);
  const float r = 1.0f / std::sqrt(mean + eps);
  const float* w = g < kQkHeadsQ ? qn : kn;
  for (int d = 0; d < D; ++d) {
    const float a = x[d] * r;
    t[d] = bf2f(f2bf(a * w[d]));
  }
  for (int d = 0; d < D; ++d) {
    float v = t[d];
    if (rope) {
      const float other = t[d ^ 1], rot = (d & 1) ? other : -other;
      const float p = v * cosv[d >> 1], q = rot * sinv[d >> 1];
      v = bf2f(f2bf(p + q));
    }
    dst[d] = f2bf(v);
  }
}

// Round 23 (patch 0052, docs/ergo-profile-r23.md): the same arithmetic 16 elements at a time (AVX-512 F/BW/VL, chosen by the caller from
// turbo's caps) and on a range of the output, so that small_direct.hpp can share a launch out between host threads. Same bits as the scalar
// functions above, element by element: rms_block's thread t is lane t % 16 of vector t / 16 and still adds its elements i = t, t + T, ... in
// order with one fused multiply-add each (vfmadd = std::fma), the tree and r are the scalar code; every other step is one IEEE multiply or add
// per element (intrinsics, so no contraction), bf16 rounding is f2bf's (round to nearest even, any NaN to 0x7fc0), and relu2's max(v, 0) is
// vmaxps(v, 0), which gives 0 for a NaN and +0 for -0 as `v > 0 ? v : 0` does. tests/unit/test_turbo_small_kernels.cpp holds wide == scalar.
#if defined(__x86_64__)
namespace wide {
#define VGPU_TS_WIDE __attribute__((target("avx512f,avx512bw,avx512vl")))
VGPU_TS_WIDE inline __mmask16 tail(int left) { return left >= 16 ? __mmask16(0xffff) : __mmask16((1u << left) - 1u); }
VGPU_TS_WIDE inline __m512 bf2f(const uint16_t* p, __mmask16 m) {
  return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(m, p)), 16));
}
// f2bf of each lane, in the low 16 bits of the lane
VGPU_TS_WIDE inline __m512i f2bf(__m512 f) {
  const __m512i u = _mm512_castps_si512(f);
  const __mmask16 nan = _mm512_cmpgt_epu32_mask(_mm512_and_si512(u, _mm512_set1_epi32(0x7fffffff)), _mm512_set1_epi32(0x7f800000));
  const __m512i odd = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
  const __m512i r = _mm512_srli_epi32(_mm512_add_epi32(u, _mm512_add_epi32(_mm512_set1_epi32(0x7fff), odd)), 16);
  return _mm512_mask_mov_epi32(r, nan, _mm512_set1_epi32(0x7fc0));
}
VGPU_TS_WIDE inline __m512 ld(const void* in, int intype, int i, __mmask16 m) {
  if (intype == 1) return bf2f(static_cast<const uint16_t*>(in) + i, m);
  const __m512 v = _mm512_maskz_loadu_ps(m, static_cast<const float*>(in) + i);
  return intype == 2 ? _mm512_castsi512_ps(_mm512_slli_epi32(f2bf(v), 16)) : v;
}
VGPU_TS_WIDE inline void st(void* out, int outtype, int i, __m512 v, __mmask16 m) {
  if (outtype == 1) _mm512_mask_cvtepi32_storeu_epi16(static_cast<uint16_t*>(out) + i, m, f2bf(v));
  else _mm512_mask_storeu_ps(static_cast<float*>(out) + i, m, v);
}

VGPU_TS_WIDE inline void rms_block(const void* in, int intype, const float* w, float eps, int n, int T, void* out, int outtype, const float* bg,
                                   const float* rg, const float* res) {
  const int V = T / 16;   // T: whole warps, at most 256 (the caller checks)
  __m512 s[16];
  for (int c = 0; c < V; ++c) s[c] = _mm512_setzero_ps();
  for (int i0 = 0; i0 < n; i0 += T)
    for (int c = 0; c < V && i0 + 16 * c < n; ++c) {
      const __mmask16 m = tail(n - i0 - 16 * c);
      const __m512 v = ld(in, intype, i0 + 16 * c, m);
      s[c] = _mm512_mask3_fmadd_ps(v, v, s[c], m);
    }
  alignas(64) float red[256];
  for (int c = 0; c < V; ++c) _mm512_store_ps(red + 16 * c, s[c]);
  for (int o = T / 2; o > 0; o >>= 1)
    for (int t = 0; t < o; ++t) red[t] = red[t] + red[t + o];
  const float mean = red[0] / float(n);
  const float r1 = 1.0f / std::sqrt(mean + eps);
  const __m512 r = _mm512_set1_ps(r1);
  for (int i = 0; i < n; i += 16) {
    const __mmask16 m = tail(n - i);
    __m512 v = _mm512_mul_ps(_mm512_mul_ps(ld(in, intype, i, m), r), _mm512_maskz_loadu_ps(m, w + i));
    if (bg) v = _mm512_add_ps(_mm512_mul_ps(_mm512_maskz_loadu_ps(m, bg + i), v), _mm512_mul_ps(_mm512_maskz_loadu_ps(m, rg + i), _mm512_maskz_loadu_ps(m, res + i)));
    st(out, outtype, i, v, m);
  }
}
VGPU_TS_WIDE inline void relu2(const void* in, int intype, uint16_t* out, int b, int e) {
  for (int i = b; i < e; i += 16) {
    const __mmask16 m = tail(e - i);
    const __m512 v = _mm512_max_ps(ld(in, intype == 1 ? 1 : 2, i, m), _mm512_setzero_ps());
    _mm512_mask_cvtepi32_storeu_epi16(out + i, m, f2bf(_mm512_mul_ps(v, v)));
  }
}
VGPU_TS_WIDE inline void combine(const uint16_t* nrm, size_t stride, const float* w, const uint16_t* shared, uint16_t* out, int b, int e, int topk) {
  for (int i = b; i < e; i += 16) {
    const __mmask16 m = tail(e - i);
    __m512 acc = _mm512_setzero_ps();
    for (int j = 0; j < topk; ++j) acc = _mm512_add_ps(acc, _mm512_mul_ps(bf2f(nrm + size_t(j) * stride + size_t(i), m), _mm512_set1_ps(w[j])));
    if (shared) acc = _mm512_add_ps(_mm512_castsi512_ps(_mm512_slli_epi32(f2bf(acc), 16)), bf2f(shared + i, m));
    _mm512_mask_cvtepi32_storeu_epi16(out + i, m, f2bf(acc));
  }
}
#undef VGPU_TS_WIDE
}  // namespace wide
#endif

// One block of k_rms, wide when `wide` (the caller's turbo caps have AVX-512 F/BW/VL) and T is whole vectors of at most 256.
inline void rms_block_any(const void* in, int intype, const float* w, float eps, int n, int T, void* out, int outtype, const float* bg,
                          const float* rg, const float* res, bool wide_ok) {
#if defined(__x86_64__)
  if (wide_ok && T > 0 && T % 16 == 0 && T <= 256) return wide::rms_block(in, intype, w, eps, n, T, out, outtype, bg, rg, res);
#endif
  (void)wide_ok;
  rms_block(in, intype, w, eps, n, T, out, outtype, bg, rg, res);
}
// relu2 of elements [b, e).
inline void relu2_range(const void* in, int intype, uint16_t* out, int b, int e, bool wide_ok) {
#if defined(__x86_64__)
  if (wide_ok) return wide::relu2(in, intype, out, b, e);
#endif
  (void)wide_ok;
  const size_t es = intype == 1 ? 2 : 4;
  relu2(static_cast<const uint8_t*>(in) + size_t(b) * es, intype, out + b, e - b);
}
// combine of elements [b, e); row j of nrm starts at nrm + j * stride.
inline void combine_range(const uint16_t* nrm, size_t stride, const float* w, const uint16_t* shared, uint16_t* out, int b, int e, int topk,
                          bool wide_ok) {
#if defined(__x86_64__)
  if (wide_ok) return wide::combine(nrm, stride, w, shared, out, b, e, topk);
#endif
  (void)wide_ok;
  for (int i = b; i < e; ++i) {
    float acc = 0.f;
    for (int j = 0; j < topk; ++j) {
      const float p = bf2f(nrm[size_t(j) * stride + size_t(i)]) * w[j];
      acc = acc + p;
    }
    if (shared) {
      const float a = bf2f(f2bf(acc)), c = bf2f(shared[i]);
      out[i] = f2bf(a + c);
    } else {
      out[i] = f2bf(acc);
    }
  }
}

}  // namespace vgpu::turbo_small

#pragma GCC pop_options
