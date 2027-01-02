// CPU turbo, special functions (docs/turbo-cpu.md items 5 and 6): MUFU RCP, RSQ, SQRT, EX2, LG2, SIN, COS and TANH as the host's vector
// instructions instead of the card's unit model (mufu_model.hpp, about a hundred scalar instructions a lane). Kernels::mufu gets the kinds
// kTurboKind + the sub-operation; the executors ask for them only when vgpu::mufu::turbo() says so. The accuracy of each function, and what
// stays the same (the class of every special value), is described in lanes_turbo_sfu.inc and held by test_turbo_sfu.cpp.
//
// Two widths from one source: AVX2 + FMA (8 lanes; RCP and RSQ from the 12-bit estimate and two Newton steps) and AVX-512 (16 lanes;
// the 14-bit estimate and one step), chosen once in install_sfu from the caps.
#include "vgpu/exec/mufu_model.hpp"
#include "vgpu/simd/turbo.hpp"

#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#include <atomic>
#include <cstdint>

namespace vgpu::simd::turbo {
namespace {

using MufuFn = void (*)(unsigned, uint32_t*, const uint32_t*);
// The table's own host-precision kernel for the kinds the turbo kernels do not replace (4, 5, 8: VGPU_MUFU_EXACT=0 under turbo).
std::atomic<MufuFn>& host_slot() { static std::atomic<MufuFn> f{nullptr}; return f; }
MufuFn host_mufu() { return host_slot().load(std::memory_order_relaxed); }

namespace avx2k {
#if defined(__clang__)   // (Clang takes no #pragma GCC target: the fuzz build is the Clang build; as in simd.cpp)
#pragma clang attribute push(__attribute__((target("avx2,fma"))), apply_to = function)
#else
#pragma GCC push_options
#pragma GCC target("avx2,fma")
#endif
using VF = __m256;
using VI = __m256i;
using M = __m256i;   // all-ones lanes where true
constexpr unsigned kLanes = 8;
constexpr int kNewtonSteps = 2;   // the estimate has 12 bits
inline VI bits_of(VF x) { return _mm256_castps_si256(x); }
inline VF float_of(VI x) { return _mm256_castsi256_ps(x); }
inline VI and_i(VI a, VI b) { return _mm256_and_si256(a, b); }
inline VI or_i(VI a, VI b) { return _mm256_or_si256(a, b); }
inline VI xor_i(VI a, VI b) { return _mm256_xor_si256(a, b); }
inline VI add_i(VI a, VI b) { return _mm256_add_epi32(a, b); }
inline VI sub_i(VI a, VI b) { return _mm256_sub_epi32(a, b); }
inline VI set1i(int v) { return _mm256_set1_epi32(v); }
inline VF set1f(float v) { return _mm256_set1_ps(v); }
inline VI zero_i() { return _mm256_setzero_si256(); }
inline VF zero_f() { return _mm256_setzero_ps(); }
inline M gt_i(VI a, VI b) { return _mm256_cmpgt_epi32(a, b); }
inline M eq_i(VI a, VI b) { return _mm256_cmpeq_epi32(a, b); }
inline M lt_f(VF a, VF b) { return _mm256_castps_si256(_mm256_cmp_ps(a, b, _CMP_LT_OQ)); }
inline M m_or(M a, M b) { return _mm256_or_si256(a, b); }
inline M m_and_not(M a, M b) { return _mm256_andnot_si256(a, b); }   // !a & b
inline VF sel(M m, VF t, VF f) { return _mm256_blendv_ps(f, t, _mm256_castsi256_ps(m)); }
inline VI seli(M m, VI t, VI f) { return _mm256_blendv_epi8(f, t, m); }
inline VF vadd(VF a, VF b) { return _mm256_add_ps(a, b); }
inline VF vsub(VF a, VF b) { return _mm256_sub_ps(a, b); }
inline VF vmul(VF a, VF b) { return _mm256_mul_ps(a, b); }
inline VF vfma(VF a, VF b, VF c) { return _mm256_fmadd_ps(a, b, c); }
inline VF vfnmadd(VF a, VF b, VF c) { return _mm256_fnmadd_ps(a, b, c); }   // c - a * b
inline VF divf(VF a, VF b) { return _mm256_div_ps(a, b); }
inline VF sqrt_ps(VF a) { return _mm256_sqrt_ps(a); }
inline VF rcp_est(VF a) { return _mm256_rcp_ps(a); }
inline VF rsqrt_est(VF a) { return _mm256_rsqrt_ps(a); }
inline VF round_ne(VF a) { return _mm256_round_ps(a, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC); }
inline VI cvt_i(VF a) { return _mm256_cvtps_epi32(a); }
inline VF cvt_f(VI a) { return _mm256_cvtepi32_ps(a); }
inline VI sra1(VI a) { return _mm256_srai_epi32(a, 1); }
inline VI sra23(VI a) { return _mm256_srai_epi32(a, 23); }
inline VI slli23(VI a) { return _mm256_slli_epi32(a, 23); }
inline VI slli30(VI a) { return _mm256_slli_epi32(a, 30); }
inline VF minf(VF a, VF b) { return _mm256_min_ps(a, b); }
inline VF maxf(VF a, VF b) { return _mm256_max_ps(a, b); }
inline VF abs_f(VF a) { return _mm256_andnot_ps(_mm256_set1_ps(-0.0f), a); }
inline VI load_i(const uint32_t* p) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); }
inline void store_i(uint32_t* p, VI v) { _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), v); }
#include "lanes_turbo_sfu.inc"
#if defined(__clang__)
#pragma clang attribute pop
#else
#pragma GCC pop_options
#endif
}  // namespace avx2k

namespace avx512k {
#if defined(__clang__)   // (Clang takes no #pragma GCC target: the fuzz build is the Clang build; as in simd.cpp)
#pragma clang attribute push(__attribute__((target("avx512f,avx512vl,avx512bw,avx512dq,avx2,fma"))), apply_to = function)
#else
#pragma GCC push_options
#pragma GCC target("avx512f,avx512vl,avx512bw,avx512dq,avx2,fma")
#endif
using VF = __m512;
using VI = __m512i;
using M = __mmask16;
constexpr unsigned kLanes = 16;
constexpr int kNewtonSteps = 1;   // the estimate has 14 bits
inline VI bits_of(VF x) { return _mm512_castps_si512(x); }
inline VF float_of(VI x) { return _mm512_castsi512_ps(x); }
inline VI and_i(VI a, VI b) { return _mm512_and_si512(a, b); }
inline VI or_i(VI a, VI b) { return _mm512_or_si512(a, b); }
inline VI xor_i(VI a, VI b) { return _mm512_xor_si512(a, b); }
inline VI add_i(VI a, VI b) { return _mm512_add_epi32(a, b); }
inline VI sub_i(VI a, VI b) { return _mm512_sub_epi32(a, b); }
inline VI set1i(int v) { return _mm512_set1_epi32(v); }
inline VF set1f(float v) { return _mm512_set1_ps(v); }
inline VI zero_i() { return _mm512_setzero_si512(); }
inline VF zero_f() { return _mm512_setzero_ps(); }
inline M gt_i(VI a, VI b) { return _mm512_cmpgt_epi32_mask(a, b); }
inline M eq_i(VI a, VI b) { return _mm512_cmpeq_epi32_mask(a, b); }
inline M lt_f(VF a, VF b) { return _mm512_cmp_ps_mask(a, b, _CMP_LT_OQ); }
inline M m_or(M a, M b) { return static_cast<M>(a | b); }
inline M m_and_not(M a, M b) { return static_cast<M>(~a & b); }   // !a & b
inline VF sel(M m, VF t, VF f) { return _mm512_mask_blend_ps(m, f, t); }
inline VI seli(M m, VI t, VI f) { return _mm512_mask_blend_epi32(m, f, t); }
inline VF vadd(VF a, VF b) { return _mm512_add_ps(a, b); }
inline VF vsub(VF a, VF b) { return _mm512_sub_ps(a, b); }
inline VF vmul(VF a, VF b) { return _mm512_mul_ps(a, b); }
inline VF vfma(VF a, VF b, VF c) { return _mm512_fmadd_ps(a, b, c); }
inline VF vfnmadd(VF a, VF b, VF c) { return _mm512_fnmadd_ps(a, b, c); }   // c - a * b
inline VF divf(VF a, VF b) { return _mm512_div_ps(a, b); }
inline VF sqrt_ps(VF a) { return _mm512_sqrt_ps(a); }
inline VF rcp_est(VF a) { return _mm512_rcp14_ps(a); }
inline VF rsqrt_est(VF a) { return _mm512_rsqrt14_ps(a); }
inline VF round_ne(VF a) { return _mm512_roundscale_ps(a, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC); }
inline VI cvt_i(VF a) { return _mm512_cvtps_epi32(a); }
inline VF cvt_f(VI a) { return _mm512_cvtepi32_ps(a); }
inline VI sra1(VI a) { return _mm512_srai_epi32(a, 1); }
inline VI sra23(VI a) { return _mm512_srai_epi32(a, 23); }
inline VI slli23(VI a) { return _mm512_slli_epi32(a, 23); }
inline VI slli30(VI a) { return _mm512_slli_epi32(a, 30); }
inline VF minf(VF a, VF b) { return _mm512_min_ps(a, b); }
inline VF maxf(VF a, VF b) { return _mm512_max_ps(a, b); }
inline VF abs_f(VF a) { return _mm512_andnot_ps(_mm512_set1_ps(-0.0f), a); }
inline VI load_i(const uint32_t* p) { return _mm512_loadu_si512(p); }
inline void store_i(uint32_t* p, VI v) { _mm512_storeu_si512(p, v); }
#include "lanes_turbo_sfu.inc"
#if defined(__clang__)
#pragma clang attribute pop
#else
#pragma GCC pop_options
#endif
}  // namespace avx512k

}  // namespace

void install_sfu(Kernels& k, const Caps& caps) {
  MufuFn mine = nullptr;
  if (caps.avx512f && caps.avx512bw && caps.avx512dq && caps.avx512vl) mine = avx512k::kernel;
  else if (caps.avx2 && caps.fma) mine = avx2k::kernel;
  if (!mine) return;
  // Another table's own kernel is as good (the host-precision forms do not depend on the table), but never one of ours.
  if (k.mufu != avx512k::kernel && k.mufu != avx2k::kernel) host_slot().store(k.mufu, std::memory_order_relaxed);
  k.mufu = mine;
  vgpu::mufu::turbo_kernels().store(true, std::memory_order_relaxed);
}

}  // namespace vgpu::simd::turbo
#else
namespace vgpu::simd::turbo {
void install_sfu(Kernels&, const Caps&) {}   // (not x86: no turbo kernels)
}
#endif
