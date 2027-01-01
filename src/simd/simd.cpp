asm(".pushsection .text,\"ax\",@progbits\n.p2align 12\n.popsection");
// (The line above puts this unit's code on a 4096-byte boundary: where it starts modulo a page no longer depends on the units linked ahead of it. docs/perf-design/rounds/08-rounds-sp11-sp15.md, Round sp14, combined.)
// Dispatch for the SIMD kernels (include/vgpu/simd/simd.hpp). The kernels are
// in kernels.inc, compiled once for the baseline and once under a target
// pragma.
#include "vgpu/exec/tc_ampere.hpp"
#include "vgpu/simd/simd.hpp"
#include "vgpu/exec/mem_counters.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstring>
#include <cstdlib>
#include <mutex>
#include <type_traits>
#include <vector>

#include "vgpu/simd/fp16.hpp"
#include "vgpu/simd/turbo.hpp"

#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
#include <immintrin.h>
#define VGPU_SIMD_X86 1
#endif
#if defined(__SSE2__)
#include <emmintrin.h>
#endif

// A product the card rounds before the sum must not become an FMA in a build
// that has one (the AVX2 level has FMA): no contraction anywhere in this file.
#pragma GCC optimize("fp-contract=off")

namespace vgpu::simd {

#define VGPU_LANES_ONLY 0
#define VGPU_KN   // (attributes of the lane kernels: none here; the JIT forces them inline, src/sass/jit_rt.h)
#define VGPU_KA
#define VGPU_SIMD_NS base_impl
#define VGPU_SIMD_AVX2 0
#include "kernels.inc"
#undef VGPU_SIMD_NS
#undef VGPU_SIMD_AVX2

#ifdef VGPU_SIMD_X86
#pragma GCC push_options
#pragma GCC target("avx2,fma,f16c")
#define VGPU_SIMD_NS avx2_impl
#define VGPU_SIMD_AVX2 1
#include "kernels.inc"
#undef VGPU_SIMD_NS
#undef VGPU_SIMD_AVX2

// memcount's sectors_window, four lanes to a step: each lane's first and last sector (the access's last byte is at most
// 31 on, so at most the next sector) become a bit of one 64-bit word, relative to 24 sectors before the first active
// lane's, and the sectors are the word's set bits. An inactive lane in a group of four takes the first active lane's
// address (the same sector again). The first lane's address below 2^62 keeps every sum from wrapping; a lane outside
// the window, or at 2^62 or above, gives the whole warp up.
namespace avx2_impl {
__attribute__((target("popcnt"))) bool sector_window_k(const uint64_t* addrs, uint64_t m, uint64_t span, uint64_t& out) {
  const unsigned lo = static_cast<unsigned>(std::countr_zero(m));
  const unsigned hi = 64 - static_cast<unsigned>(std::countl_zero(m));
  const uint64_t a0 = addrs[lo];
  const __m256i va0 = _mm256_set1_epi64x(static_cast<long long>(a0));
  const __m256i extra = _mm256_set1_epi64x(static_cast<long long>(span - 1));
  const __m256i base = _mm256_set1_epi64x(static_cast<long long>((a0 >> 5) - 24));
  const __m256i c62 = _mm256_set1_epi64x(62);
  const __m256i one = _mm256_set1_epi64x(1);
  const __m256i lane_bit = _mm256_set_epi64x(8, 4, 2, 1);
  const __m256i zero = _mm256_setzero_si256();
  __m256i bits = zero, bad = zero, big = zero;
  for (unsigned i = lo & ~3u; i < hi; i += 4) {
    __m256i a;
    if (i + 4 <= hi) {
      a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(addrs + i));
    } else {   // (the last group reads only the lanes up to the highest active one: the array may end there)
      uint64_t tail[4] = {a0, a0, a0, a0};
      for (unsigned j = 0; i + j < hi; ++j) tail[j] = addrs[i + j];
      a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tail));
    }
    const unsigned nib = static_cast<unsigned>(m >> i) & 15u;
    if (nib != 15u) {
      const __m256i on = _mm256_cmpeq_epi64(_mm256_and_si256(_mm256_set1_epi64x(nib), lane_bit), lane_bit);
      a = _mm256_blendv_epi8(va0, a, on);
    }
    big = _mm256_or_si256(big, a);
    const __m256i f = _mm256_srli_epi64(a, 5);
    const __m256i e = _mm256_srli_epi64(_mm256_add_epi64(a, extra), 5);
    const __m256i d = _mm256_sub_epi64(f, base);
    bad = _mm256_or_si256(bad, _mm256_or_si256(_mm256_cmpgt_epi64(d, c62), _mm256_cmpgt_epi64(zero, d)));
    const __m256i bit = _mm256_sllv_epi64(one, d);
    bits = _mm256_or_si256(bits, _mm256_or_si256(bit, _mm256_sllv_epi64(bit, _mm256_sub_epi64(e, f))));
  }
  if (!_mm256_testz_si256(bad, bad) ||
      !_mm256_testz_si256(big, _mm256_set1_epi64x(static_cast<long long>(0xC000'0000'0000'0000ull))))
    return false;
  const __m128i h = _mm_or_si128(_mm256_castsi256_si128(bits), _mm256_extracti128_si256(bits, 1));
  const uint64_t w = static_cast<uint64_t>(_mm_cvtsi128_si64(h)) | static_cast<uint64_t>(_mm_extract_epi64(h, 1));
  out = static_cast<uint64_t>(__builtin_popcountll(w));
  return true;
}

// sassmem::full_warp_rows, four lanes to a step: lane l's address is (lo[l] | hi[l] << 32) + add (`hi` null: lo[l] + add; `lo` null: add), stored to addrs[l];
// whether some lane's address is in [window, window + 2^32), judged as the high half of (address - window) being zero; and whether every lane is on the
// stride of the first two (addrs[l] == a0 + l * stride, modulo 2^64), found in the same pass by the difference of each group of four from the one before it.
template <bool Lo, bool Hi>
[[gnu::always_inline]] static inline void warp_rows_body(const uint32_t* lo, const uint32_t* hi, uint64_t add, uint64_t window, uint64_t* addrs, WarpRowsInfo& info) {
  const auto lane = [&](unsigned l) { return Lo ? ((Hi ? static_cast<uint64_t>(hi[l]) << 32 : 0) | lo[l]) + add : add; };
  const uint64_t a0 = lane(0), stride = lane(1) - a0;
  const __m256i vadd = _mm256_set1_epi64x(static_cast<long long>(add));
  const __m256i vwin = _mm256_set1_epi64x(static_cast<long long>(window));
  const __m256i step = _mm256_set1_epi64x(static_cast<long long>(4 * stride));
  // The lanes are on the stride when every group of four is the group before it plus 4 * stride, and the first group is the first lane's address plus 0, 1,
  // 2 and 3 strides (`prev` starts one step before it): the difference of two groups is the same test as the distance from the expected address, without
  // the chain of expected addresses (which the compiler kept in eight registers, and spilled six of them).
  __m256i prev = _mm256_sub_epi64(_mm256_set_epi64x(static_cast<long long>(a0 + 3 * stride), static_cast<long long>(a0 + 2 * stride),
                                                    static_cast<long long>(a0 + stride), static_cast<long long>(a0)), step);
  __m256i differ = _mm256_setzero_si256();
  // A lane is in the window when the high half of (address - window) is zero: the unsigned minimum of the high halves over the groups, taken on the
  // whole 64-bit lanes' 32-bit halves (the low halves it also takes are not looked at), is zero in some lane.
  __m256i least = _mm256_set1_epi32(-1);
#pragma GCC unroll 8
  for (unsigned i = 0; i < 32; i += 4) {
    __m256i a = vadd;
    if constexpr (Lo) {
      a = _mm256_cvtepu32_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lo + i)));
      if constexpr (Hi) a = _mm256_or_si256(a, _mm256_slli_epi64(_mm256_cvtepu32_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i*>(hi + i))), 32));
      a = _mm256_add_epi64(a, vadd);
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(addrs + i), a);
    least = _mm256_min_epu32(least, _mm256_sub_epi64(a, vwin));
    differ = _mm256_or_si256(differ, _mm256_xor_si256(_mm256_sub_epi64(a, prev), step));
    prev = a;
  }
  info.a0 = a0;
  info.stride = stride;
  info.in_window = _mm256_movemask_epi8(_mm256_cmpeq_epi64(_mm256_srli_epi64(least, 32), _mm256_setzero_si256())) != 0;
  info.progression = _mm256_testz_si256(differ, differ);
}

// sassmem::full_warp_run: whether the 32 lanes' base registers are on consecutive elements of `bytes` bytes (1, 2, 4 or 8; 0 is every lane the same),
// eight lanes to a step, and nothing stored. Lane l's pair (lo[l] | hi[l] << 32; `hi` null: lo[l]) must be the first lane's plus l * bytes modulo 2^64; the added offset
// is the same for every lane and cancels. As l * bytes is below 2^32 the high word is the first lane's plus the carry out of the low sum, and the
// carry is the low sum being below the first lane's low word (unsigned, found with the sign bits flipped). With no high row the high word of the
// pair is zero, so the carry must be zero in every lane too.
template <bool Hi>
[[gnu::always_inline]] static inline bool warp_run_body(const uint32_t* lo, const uint32_t* hi, unsigned bytes) {
  const uint32_t lo0 = lo[0];
  const __m256i vlo0 = _mm256_set1_epi32(static_cast<int>(lo0));
  const __m256i sign = _mm256_set1_epi32(static_cast<int>(0x8000'0000u));
  const __m256i vlo0b = _mm256_xor_si256(vlo0, sign);
  const __m256i vhi0 = Hi ? _mm256_set1_epi32(static_cast<int>(hi[0])) : _mm256_setzero_si256();
  const __m256i step = _mm256_set1_epi32(static_cast<int>(8 * bytes));
  const __m256i iota = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
  __m256i e = _mm256_add_epi32(vlo0, _mm256_mullo_epi32(iota, _mm256_set1_epi32(static_cast<int>(bytes))));
  __m256i differ = _mm256_setzero_si256();
#pragma GCC unroll 4
  for (unsigned i = 0; i < 32; i += 8) {
    differ = _mm256_or_si256(differ, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + i)), e));
    const __m256i wrapped = _mm256_cmpgt_epi32(vlo0b, _mm256_xor_si256(e, sign));   // all ones in a lane whose low sum wrapped
    if constexpr (Hi)
      differ = _mm256_or_si256(differ, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + i)), _mm256_sub_epi32(vhi0, wrapped)));
    else
      differ = _mm256_or_si256(differ, wrapped);
    e = _mm256_add_epi32(e, step);
  }
  return _mm256_testz_si256(differ, differ);
}

bool warp_run_k(const uint32_t* lo, const uint32_t* hi, unsigned bytes) {
  return hi ? warp_run_body<true>(lo, hi, bytes) : warp_run_body<false>(lo, hi, bytes);
}

// simd::WarpTileFn: lane l = 4g + t is at lane 0's address + g * pitch + 4 t, eight lanes (two rows of the tile) to a step. The offsets are below 2^32, so the high word is lane 0's
// plus the carry out of the low sum (found as warp_run_body does); with no high row that carry must be zero in every lane.
template <bool Hi>
[[gnu::always_inline]] static inline bool warp_tile_body(const uint32_t* lo, const uint32_t* hi, uint32_t& pitch_out) {
  const uint32_t lo0 = lo[0], pitch = lo[4] - lo0;
  if (pitch < 64 || pitch > (1u << 20)) return false;
  const __m256i vlo0 = _mm256_set1_epi32(static_cast<int>(lo0));
  const __m256i sign = _mm256_set1_epi32(static_cast<int>(0x8000'0000u));
  const __m256i vlo0b = _mm256_xor_si256(vlo0, sign);
  const __m256i vhi0 = Hi ? _mm256_set1_epi32(static_cast<int>(hi[0])) : _mm256_setzero_si256();
  const __m256i vpitch = _mm256_set1_epi32(static_cast<int>(pitch));
  const __m256i row = _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1);   // (g of the lanes of a step, from its first row)
  const __m256i col = _mm256_setr_epi32(0, 4, 8, 12, 0, 4, 8, 12);
  const __m256i two = _mm256_set1_epi32(2);
  __m256i g = row;
  __m256i differ = _mm256_setzero_si256();
#pragma GCC unroll 4
  for (unsigned i = 0; i < 32; i += 8) {
    const __m256i e = _mm256_add_epi32(vlo0, _mm256_add_epi32(_mm256_mullo_epi32(g, vpitch), col));
    differ = _mm256_or_si256(differ, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + i)), e));
    const __m256i wrapped = _mm256_cmpgt_epi32(vlo0b, _mm256_xor_si256(e, sign));   // all ones in a lane whose low sum wrapped
    if constexpr (Hi)
      differ = _mm256_or_si256(differ, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + i)), _mm256_sub_epi32(vhi0, wrapped)));
    else
      differ = _mm256_or_si256(differ, wrapped);
    g = _mm256_add_epi32(g, two);
  }
  if (!_mm256_testz_si256(differ, differ)) return false;
  pitch_out = pitch;
  return true;
}

bool warp_tile_k(const uint32_t* lo, const uint32_t* hi, uint32_t& pitch) {
  return hi ? warp_tile_body<true>(lo, hi, pitch) : warp_tile_body<false>(lo, hi, pitch);
}

void warp_rows_k(const uint32_t* lo, const uint32_t* hi, uint64_t add, uint64_t window, uint64_t* addrs, WarpRowsInfo& info) {
  if (!lo) warp_rows_body<false, false>(lo, hi, add, window, addrs, info);
  else if (!hi) warp_rows_body<true, false>(lo, hi, add, window, addrs, info);
  else warp_rows_body<true, true>(lo, hi, add, window, addrs, info);
}

// The same four lanes at a time (a 32-lane warp: eight steps), on a host with AVX2 at the level in use (VGPU_SIMD=base
// and off keep the loop above): the fused multiply-add is correctly rounded, so a vector fma gives each lane's bits. A
// group with a NaN result -- whose operands may be NaNs, which the rule above picks from -- is run lane by lane, and
// an inactive lane is read (the arrays hold all lanes) but never written.
void fma_lanes_f64_k(uint64_t* d, const uint64_t* a, const uint64_t* b,
                                                            const uint64_t* c, uint64_t m, uint32_t width, unsigned sub) {
  const __m256i lane_bit = _mm256_set_epi64x(8, 4, 2, 1);
  // A contracted subtract negates the product (bit 0) or the addend (bit 1): the general path multiplies by -1.0, which
  // flips the sign bit of any value that is not a NaN, and a NaN lane is run lane by lane below.
  const __m256d sign = _mm256_set1_pd(-0.0);
  const __m256d nega = sub & 1 ? sign : _mm256_setzero_pd(), negc = sub & 2 ? sign : _mm256_setzero_pd();
  const double sa = sub & 1 ? -1.0 : 1.0, sc = sub & 2 ? -1.0 : 1.0;
  if (width == 32 && (m & 0xFFFFFFFFull) == 0xFFFFFFFFull) {
    // A full warp: the eight results are made first and checked for a NaN together, and stored (after every operand is
    // read, so a destination that is also a source is fine) when there is none.
    __m256d r[8];
    __m256d nan = _mm256_setzero_pd();
#pragma GCC unroll 8
    for (uint32_t i = 0; i < 8; ++i) {
      r[i] = _mm256_fmadd_pd(_mm256_xor_pd(_mm256_loadu_pd(reinterpret_cast<const double*>(a + 4 * i)), nega),
                             _mm256_loadu_pd(reinterpret_cast<const double*>(b + 4 * i)),
                             _mm256_xor_pd(_mm256_loadu_pd(reinterpret_cast<const double*>(c + 4 * i)), negc));
      nan = _mm256_or_pd(nan, _mm256_cmp_pd(r[i], r[i], _CMP_UNORD_Q));
    }
    if (!_mm256_movemask_pd(nan)) {
#pragma GCC unroll 8
      for (uint32_t i = 0; i < 8; ++i) _mm256_storeu_pd(reinterpret_cast<double*>(d + 4 * i), r[i]);
      return;
    }
  }
  for (uint32_t l = 0; l < width; l += 4) {
    const unsigned nib = static_cast<unsigned>(m >> l) & 15u;
    if (!nib) continue;
    const __m256d r = _mm256_fmadd_pd(_mm256_xor_pd(_mm256_loadu_pd(reinterpret_cast<const double*>(a + l)), nega),
                                      _mm256_loadu_pd(reinterpret_cast<const double*>(b + l)),
                                      _mm256_xor_pd(_mm256_loadu_pd(reinterpret_cast<const double*>(c + l)), negc));
    if (_mm256_movemask_pd(_mm256_cmp_pd(r, r, _CMP_UNORD_Q))) {
      for (uint32_t k = l; k < l + 4; ++k) {
        if (!(m >> k & 1)) continue;
        double x, y, z;
        std::memcpy(&x, &a[k], 8);
        std::memcpy(&y, &b[k], 8);
        std::memcpy(&z, &c[k], 8);
        const double v = __builtin_fma(sa * x, y, sc * z);
        std::memcpy(&d[k], &v, 8);
        if (v != v && (x != x || y != y || z != z)) d[k] = (y != y ? b[k] : z != z ? c[k] : a[k]) | 0x0008000000000000ull;
      }
    } else if (nib == 15u) {
      _mm256_storeu_pd(reinterpret_cast<double*>(d + l), r);
    } else {
      const __m256i on = _mm256_cmpeq_epi64(_mm256_and_si256(_mm256_set1_epi64x(nib), lane_bit), lane_bit);
      _mm256_maskstore_pd(reinterpret_cast<double*>(d + l), on, r);
    }
  }
}
// f64 add (op 0), sub (1), mul (2) or div (3) of every lane, in a row of 32 results, four lanes at a time: the host's
// operation is correctly rounded either way, so the bits are the scalar loop's. Returns whether any lane's result is a NaN
// (an inactive lane's too: its operands are whatever the register holds).
bool f64_bin_lanes_k(unsigned op, uint64_t* r, const uint64_t* a, const uint64_t* b,
                                                        uint32_t width) {
  __m256d nan = _mm256_setzero_pd();
  for (uint32_t l = 0; l < width; l += 4) {
    const __m256d x = _mm256_loadu_pd(reinterpret_cast<const double*>(a + l));
    const __m256d y = _mm256_loadu_pd(reinterpret_cast<const double*>(b + l));
    const __m256d v = op == 0 ? _mm256_add_pd(x, y) : op == 1 ? _mm256_sub_pd(x, y) : op == 2 ? _mm256_mul_pd(x, y) : _mm256_div_pd(x, y);
    nan = _mm256_or_pd(nan, _mm256_cmp_pd(v, v, _CMP_UNORD_Q));
    _mm256_storeu_pd(reinterpret_cast<double*>(r + l), v);
  }
  return _mm256_movemask_pd(nan) != 0;
}
// ---- the counting kernels (memcount): after every other kernel of this unit, so that adding them moved none of the others

// memcount::sass_bank_passes_offsets with the table's first look in AVX2 registers (BankOffsetsFn in simd.hpp). The scalar function builds the warp's key (the offsets
// less the first running lane's word, a lane that does not run taken at that word) in memory and compares it with the entry the instruction's last warp was found in;
// here the key lives in four registers, the comparison with the entry is four loads and four XORs, and only a warp that is not in that entry spills it (for the hash).
// Everything else is the scalar function's, step for step, so that the table, the window counters and the answers are the same bit for bit.
#if defined(__has_attribute)
#if __has_attribute(no_stack_protector)
#define VGPU_NO_SSP __attribute__((no_stack_protector))
#endif
#endif
#ifndef VGPU_NO_SSP
#define VGPU_NO_SSP
#endif
VGPU_NO_SSP uint32_t bank_offsets_k(exec::memcount::BankMemo& memo, const uint32_t* offs, uint64_t lanes, uint32_t bytes, uint8_t* hint) {
  using exec::memcount::BankMemo;
  const uint32_t m = static_cast<uint32_t>(lanes);
  if (bytes - 1u >= 64u || !m) return exec::memcount::sass_bank_passes_widened(offs, m, bytes);
  if (memo.skip32) {
    --memo.skip32;
    return exec::memcount::sass_bank_passes_offsets_kept(memo, offs, m, bytes);
  }
  const uint32_t base = offs[std::countr_zero(m)] & ~3u;
  const __m256i bv = _mm256_set1_epi32(static_cast<int>(base));
  __m256i v0, v1, v2, v3;
  if (m == 0xFFFFFFFFu) {
    v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(offs));
    v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(offs) + 1);
    v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(offs) + 2);
    v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(offs) + 3);
  } else {
    const __m256i lane_bit = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    const auto pick = [&](unsigned i) {
      const __m256i on = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(static_cast<int>((m >> (8 * i)) & 0xffu)), lane_bit), lane_bit);
      return _mm256_blendv_epi8(bv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(offs) + i), on);
    };
    v0 = pick(0), v1 = pick(1), v2 = pick(2), v3 = pick(3);
  }
  const __m256i high = _mm256_or_si256(_mm256_or_si256(v0, v1), _mm256_or_si256(v2, v3));
  if (!_mm256_testz_si256(high, _mm256_set1_epi32(static_cast<int>(0x80000000u)))) return exec::memcount::sass_bank_passes_widened(offs, m, bytes);
  const __m256i k0 = _mm256_sub_epi32(v0, bv), k1 = _mm256_sub_epi32(v1, bv), k2 = _mm256_sub_epi32(v2, bv), k3 = _mm256_sub_epi32(v3, bv);
  const auto same = [&](const BankMemo::Entry32& e) {
    const __m256i d = _mm256_or_si256(
        _mm256_or_si256(_mm256_xor_si256(k0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(e.rel))),
                        _mm256_xor_si256(k1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(e.rel) + 1))),
        _mm256_or_si256(_mm256_xor_si256(k2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(e.rel) + 2)),
                        _mm256_xor_si256(k3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(e.rel) + 3))));
    return e.bytes == bytes && _mm256_testz_si256(d, d);
  };
  uint32_t passes;
  const uint32_t first = (hint ? __atomic_load_n(hint, __ATOMIC_RELAXED) : memo.last32) & (BankMemo::kEntries32 - 1);
  bool hit = same(memo.e32[first]);
  if (hit) {
    passes = memo.e32[first].passes;
    memo.last32 = first;
  } else {
    alignas(32) uint32_t key[32];
    _mm256_store_si256(reinterpret_cast<__m256i*>(key), k0);
    _mm256_store_si256(reinterpret_cast<__m256i*>(key) + 1, k1);
    _mm256_store_si256(reinterpret_cast<__m256i*>(key) + 2, k2);
    _mm256_store_si256(reinterpret_cast<__m256i*>(key) + 3, k3);
    uint32_t h = bytes * 0x01000193u ^ m * 0x2545F491u;
    h ^= key[1] * 0x9E3779B1u ^ key[3] * 0x85EBCA77u ^ key[6] * 0xC2B2AE3Du ^ key[10] * 0x27D4EB2Fu ^ key[15] * 0x165667B1u ^
         key[21] * 0x9E3779B1u ^ key[26] * 0x85EBCA77u ^ key[31] * 0xC2B2AE3Du;
    h ^= h >> 15;
    const uint32_t idx = h % BankMemo::kEntries32;
    BankMemo::Entry32& e = memo.e32[idx];
    hit = idx != first && same(e);
    memo.last32 = idx;
    if (hint) __atomic_store_n(hint, static_cast<uint8_t>(idx), __ATOMIC_RELAXED);
    if (hit) {
      passes = e.passes;
    } else {
      passes = exec::memcount::sass_bank_passes_widened(offs, m, bytes);
      e.bytes = bytes;
      e.passes = passes;
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(e.rel), k0);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(e.rel) + 1, k1);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(e.rel) + 2, k2);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(e.rel) + 3, k3);
    }
  }
  memo.hits32 += hit;
  if (++memo.lookups32 == BankMemo::kWindow) {
    if (memo.hits32 * 3 < BankMemo::kWindow) memo.skip32 = BankMemo::kSkip;
    memo.lookups32 = memo.hits32 = 0;
  }
  return passes;
}

// The AVX2 form of memcount's sectors_monotone<true> over a run of consecutive lanes (SectorUpFn in simd.hpp). Four lanes to a step: f = a >> 5, e = (a + span - 1) >> 5;
// the sector the lane before ends in is the same group's e rotated by one lane, the first lane's from the group before (the first lane of all has none: -1, below any
// sector and different from it, so it adds its own sector too). A lane with f below that sector gives the warp up, at the end of its group.
bool sector_up_k(const uint64_t* addrs, uint64_t m, uint64_t span, uint64_t& out) {
  if (span - 1 > 31) return false;   // (also span 0)
  const unsigned lo = static_cast<unsigned>(std::countr_zero(m));
  const uint64_t run = m >> lo;
  if (run & (run + 1)) return false;
  const unsigned n = 64 - static_cast<unsigned>(std::countl_zero(run));
  const __m256i extra = _mm256_set1_epi64x(static_cast<long long>(span - 1));
  const __m256i zero = _mm256_setzero_si256();
  const __m256i ones = _mm256_set1_epi64x(-1);
  const __m256i lane_idx = _mm256_set_epi64x(3, 2, 1, 0);
  __m256i carry = ones, sum = zero, fresh = zero, big = zero;
  for (unsigned i = 0; i < n; i += 4) {
    __m256i a, valid = ones;
    if (i + 4 <= n) {
      a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(addrs + lo + i));
    } else {   // (the last group: only the lanes that run are read, the others repeat the last one and add nothing)
      uint64_t tail[4];
      const unsigned k = n - i;
      for (unsigned j = 0; j < 4; ++j) tail[j] = addrs[lo + i + (j < k ? j : k - 1)];
      a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tail));
      valid = _mm256_cmpgt_epi64(_mm256_set1_epi64x(static_cast<long long>(k)), lane_idx);
    }
    big = _mm256_or_si256(big, a);
    const __m256i f = _mm256_srli_epi64(a, 5);
    const __m256i e = _mm256_srli_epi64(_mm256_add_epi64(a, extra), 5);
    const __m256i prev = _mm256_blend_epi32(_mm256_permute4x64_epi64(e, 0x93), carry, 0x03);   // (e of the lane before: [carry, e0, e1, e2])
    carry = _mm256_permute4x64_epi64(e, 0xFF);   // (the last lane's e, for the next group; for a tail group, unused)
    // (addresses are under 2^62 while they are used below: the signed compare is the unsigned one)
    const __m256i back = _mm256_and_si256(_mm256_cmpgt_epi64(prev, f), valid);
    if (!_mm256_testz_si256(back, back)) return false;
    sum = _mm256_add_epi64(sum, _mm256_and_si256(_mm256_sub_epi64(e, f), valid));
    fresh = _mm256_sub_epi64(fresh, _mm256_andnot_si256(_mm256_cmpeq_epi64(f, prev), valid));   // (-1 for each lane with f != e')
  }
  if (!_mm256_testz_si256(big, _mm256_set1_epi64x(static_cast<long long>(0xC000'0000'0000'0000ull)))) return false;
  const __m256i t = _mm256_add_epi64(sum, fresh);
  const __m128i h = _mm_add_epi64(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1));
  out = static_cast<uint64_t>(_mm_cvtsi128_si64(h)) + static_cast<uint64_t>(_mm_extract_epi64(h, 1));
  return true;
}

// The AVX2 form of memcount's bank passes for a warp within 128 words (BankWindowFn in simd.hpp). Each lane's words become one bit of a row (row = the
// word less the lowest word, over 32; bit = the word less the lowest, mod 32 -- a bank, rotated by the lowest word's, which moves every bank alike);
// a lane that does not run is the first running lane's offset. The rows are OR-ed over the lanes (a compare per row, four rows), and a bank's count
// is the number of rows with its bit: at least two rows share a bit, at least three, all four (the bit-sliced maximum of four counts).
inline uint32_t bk_hmin(__m256i v) {
  __m128i a = _mm_min_epu32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
  a = _mm_min_epu32(a, _mm_shuffle_epi32(a, 0x4E));
  a = _mm_min_epu32(a, _mm_shuffle_epi32(a, 0xB1));
  return static_cast<uint32_t>(_mm_cvtsi128_si32(a));
}
inline uint32_t bk_hmax(__m256i v) {
  __m128i a = _mm_max_epu32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
  a = _mm_max_epu32(a, _mm_shuffle_epi32(a, 0x4E));
  a = _mm_max_epu32(a, _mm_shuffle_epi32(a, 0xB1));
  return static_cast<uint32_t>(_mm_cvtsi128_si32(a));
}
inline uint32_t bk_hor(__m256i v) {
  __m128i a = _mm_or_si128(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
  a = _mm_or_si128(a, _mm_shuffle_epi32(a, 0x4E));
  a = _mm_or_si128(a, _mm_shuffle_epi32(a, 0xB1));
  return static_cast<uint32_t>(_mm_cvtsi128_si32(a));
}
bool bank_window_k(const uint32_t* offs, uint32_t m, uint32_t bytes, uint32_t& out) {
  if (m == 0 || bytes == 0 || bytes > 16) return false;
  const __m256i vfirst = _mm256_set1_epi32(static_cast<int>(offs[std::countr_zero(m)]));
  const __m256i lane_bit = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
  const __m256i vb1 = _mm256_set1_epi32(static_cast<int>(bytes - 1));
  __m256i w0[4], wl[4];
  __m256i top = _mm256_setzero_si256(), wmin = _mm256_set1_epi32(-1), wmax = _mm256_setzero_si256();
  for (unsigned i = 0; i < 4; ++i) {
    const __m256i bits = _mm256_and_si256(_mm256_set1_epi32(static_cast<int>((m >> (8 * i)) & 0xffu)), lane_bit);
    const __m256i on = _mm256_cmpeq_epi32(bits, lane_bit);
    const __m256i o = _mm256_blendv_epi8(vfirst, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(offs) + i), on);
    top = _mm256_max_epu32(top, o);
    w0[i] = _mm256_srli_epi32(o, 2);
    wl[i] = _mm256_srli_epi32(_mm256_add_epi32(o, vb1), 2);
    wmin = _mm256_min_epu32(wmin, w0[i]);
    wmax = _mm256_max_epu32(wmax, wl[i]);
  }
  if (bk_hmax(top) > 0xFFFFFFF0u) return false;   // (o + bytes - 1 must not wrap)
  const uint32_t lowest = bk_hmin(wmin);
  if (bk_hmax(wmax) - lowest > 127) return false;
  const __m256i vlow = _mm256_set1_epi32(static_cast<int>(lowest));
  const __m256i c31 = _mm256_set1_epi32(31), one = _mm256_set1_epi32(1);
  const __m256i r1 = one, r2 = _mm256_set1_epi32(2), r3 = _mm256_set1_epi32(3);
  __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
  const unsigned words = (bytes + 6) >> 2;   // (the most words a lane's bytes cover: 3 + bytes bytes from the word's start)
  for (unsigned j = 0; j < words; ++j) {
    const __m256i vj = _mm256_set1_epi32(static_cast<int>(j));
    for (unsigned i = 0; i < 4; ++i) {
      const __m256i word = _mm256_min_epu32(_mm256_add_epi32(w0[i], vj), wl[i]);   // (a lane with fewer words repeats its last)
      const __m256i rel = _mm256_sub_epi32(word, vlow);
      const __m256i row = _mm256_srli_epi32(rel, 5);
      const __m256i bit = _mm256_sllv_epi32(one, _mm256_and_si256(rel, c31));
      a0 = _mm256_or_si256(a0, _mm256_and_si256(bit, _mm256_cmpeq_epi32(row, _mm256_setzero_si256())));
      a1 = _mm256_or_si256(a1, _mm256_and_si256(bit, _mm256_cmpeq_epi32(row, r1)));
      a2 = _mm256_or_si256(a2, _mm256_and_si256(bit, _mm256_cmpeq_epi32(row, r2)));
      a3 = _mm256_or_si256(a3, _mm256_and_si256(bit, _mm256_cmpeq_epi32(row, r3)));
    }
  }
  const uint32_t R0 = bk_hor(a0), R1 = bk_hor(a1), R2 = bk_hor(a2), R3 = bk_hor(a3);
  const uint32_t two = (R0 & R1) | (R0 & R2) | (R0 & R3) | (R1 & R2) | (R1 & R3) | (R2 & R3);
  const uint32_t three = (R0 & R1 & R2) | (R0 & R1 & R3) | (R0 & R2 & R3) | (R1 & R2 & R3);
  const uint32_t four = R0 & R1 & R2 & R3;
  out = 1u + (two != 0) + (three != 0) + (four != 0);
  return true;
}

}  // namespace avx2_impl
#pragma GCC pop_options

// The AVX-512 level: the tile kernels at 512 bits (kernels512.inc) and the SASS tier's binary64 kernel dop_m sixteen lanes to a step
// (lanes512.inc), under the target pragma for the units they use; the other entries of the Avx512 table are the Avx2 ones.
// (Clang takes no #pragma GCC target: its attribute pragma gives each function in the unit the same target, which is what the fuzz build, the only
// clang build, needs.)
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,fma,f16c,avx512f,avx512bw,avx512dq,avx512vl,avx512vnni"))), apply_to = function)
#else
#pragma GCC push_options
#pragma GCC target("avx2,fma,f16c,avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")
#endif
namespace avx512_impl {
#include "kernels512.inc"
#include "lanes512.inc"
}  // namespace avx512_impl
#if defined(__clang__)
#pragma clang attribute pop
#else
#pragma GCC pop_options
#endif
#endif

namespace {

const Kernels kBase = {Level::Base,       base_impl::f16_to_f32_k, base_impl::f32_to_f16_k, base_impl::iadd3_k,
                       base_impl::imad_k, base_impl::lop3_k,       base_impl::ffma_k,       base_impl::fadd_k,
                       base_impl::fmul_k, base_impl::ffma_m_k,   base_impl::hfma2_m_k,     base_impl::icmp_mask_k, base_impl::ibin_m_k, base_impl::imad_m_k, base_impl::dop_m_k,
                       base_impl::f64_to_f16_canon_k, base_impl::hmma_k,
                       base_impl::blend_m_k, base_impl::iadd3x_k, base_impl::imad_wide_k, base_impl::shf_k,
                       base_impl::lane_unary_k,
                       base_impl::ffma_x_k, base_impl::fadd_x_k, base_impl::fmul_x_k, base_impl::fcmp_mask_k, base_impl::mufu_k,
                       base_impl::i2f_k, base_impl::f2i_k, base_impl::fmnmx_k,
                       base_impl::prmt0_k, base_impl::dcmp_k, base_impl::hfma2_bf_m_k,
                       base_impl::tile_f32_k, base_impl::tile_i32_k, base_impl::tile_f64_k, base_impl::tile_f32c_k, base_impl::f2f_widen_k, base_impl::f2f_narrow_k, base_impl::i2d_k};
#ifdef VGPU_SIMD_X86
// The AVX2 table with every entry that does not use F16C. The four that do (the two conversions, the tensor kernel and
// the f16 fma) are the baseline's here; kAvx2 below has them too.
const Kernels kAvx2NoF16c = {Level::Avx2,       base_impl::f16_to_f32_k, base_impl::f32_to_f16_k, avx2_impl::iadd3_k,
                             avx2_impl::imad_k, avx2_impl::lop3_k,       avx2_impl::ffma_k,       avx2_impl::fadd_k,
                             avx2_impl::fmul_k, avx2_impl::ffma_m_k,   base_impl::hfma2_m_k,     avx2_impl::icmp_mask_k,
                             avx2_impl::ibin_m_k, avx2_impl::imad_m_k, avx2_impl::dop_m_k,
                             avx2_impl::f64_to_f16_canon_k, base_impl::hmma_k,
                             avx2_impl::blend_m_k, avx2_impl::iadd3x_k, avx2_impl::imad_wide_k, avx2_impl::shf_k,
                       avx2_impl::lane_unary_k,
                       avx2_impl::ffma_x_k, avx2_impl::fadd_x_k, avx2_impl::fmul_x_k, avx2_impl::fcmp_mask_k, avx2_impl::mufu_k,
                       avx2_impl::i2f_k, avx2_impl::f2i_k, avx2_impl::fmnmx_k,
                       avx2_impl::prmt0_k, avx2_impl::dcmp_k, avx2_impl::hfma2_bf_m_k,
                       avx2_impl::tile_f32_k, avx2_impl::tile_i32_k, avx2_impl::tile_f64_k, avx2_impl::tile_f32c_k, avx2_impl::f2f_widen_k, avx2_impl::f2f_narrow_k, avx2_impl::i2d_k};
const Kernels kAvx2 = {Level::Avx2,       avx2_impl::f16_to_f32_k, avx2_impl::f32_to_f16_k, avx2_impl::iadd3_k,
                       avx2_impl::imad_k, avx2_impl::lop3_k,       avx2_impl::ffma_k,       avx2_impl::fadd_k,
                       avx2_impl::fmul_k, avx2_impl::ffma_m_k,   avx2_impl::hfma2_m_k,     avx2_impl::icmp_mask_k, avx2_impl::ibin_m_k, avx2_impl::imad_m_k, avx2_impl::dop_m_k,
                       avx2_impl::f64_to_f16_canon_k, avx2_impl::hmma_k,
                       avx2_impl::blend_m_k, avx2_impl::iadd3x_k, avx2_impl::imad_wide_k, avx2_impl::shf_k,
                       avx2_impl::lane_unary_k,
                       avx2_impl::ffma_x_k, avx2_impl::fadd_x_k, avx2_impl::fmul_x_k, avx2_impl::fcmp_mask_k, avx2_impl::mufu_k,
                       avx2_impl::i2f_k, avx2_impl::f2i_k, avx2_impl::fmnmx_k,
                       avx2_impl::prmt0_k, avx2_impl::dcmp_k, avx2_impl::hfma2_bf_m_k,
                       avx2_impl::tile_f32_k, avx2_impl::tile_i32_k, avx2_impl::tile_f64_k, avx2_impl::tile_f32c_k, avx2_impl::f2f_widen_k, avx2_impl::f2f_narrow_k, avx2_impl::i2d_k};

// The F16C conversions against the scalar ones: every half, and a spread of
// floats. A host whose conversion differs (a stray MXCSR, an emulator) does
// not get the F16C kernels -- the same check the PTX engine makes of its F16C
// path. About 0.4 ms, so it runs on the first use of an F16C kernel and not
// when the library loads.
bool avx2_conversions_agree() {
  for (uint32_t h = 0; h < 65536; h += 8) {
    uint16_t in[8];
    float got[8];
    for (uint32_t i = 0; i < 8; ++i) in[i] = static_cast<uint16_t>(h + i);
    kAvx2.f16_to_f32(in, got, 8);
    for (uint32_t i = 0; i < 8; ++i)
      if (std::bit_cast<uint32_t>(got[i]) != f16_to_f32_bits(in[i])) return false;
  }
  uint32_t x = 0x9E3779B9u;
  for (int blk = 0; blk < 4096; ++blk) {
    float in[8];
    uint16_t got[8];
    for (int i = 0; i < 8; ++i) {
      x = x * 1664525u + 1013904223u;
      in[i] = std::bit_cast<float>(blk < 2048 ? x : (x & 0x80000000u) | (0x30000000u + (x & 0x0FFFFFFFu)));
    }
    kAvx2.f32_to_f16(in, got, 8);
    for (int i = 0; i < 8; ++i)
      if (in[i] == in[i] && got[i] != f32_to_f16_bits(in[i])) return false;
  }
  return true;
}
#endif

bool cpu_has_avx2() {
#ifdef VGPU_SIMD_X86
  static const bool has = [] {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
  }();
  return has;
#else
  return false;
#endif
}

Level choose() {
  Level best = cpu_has_avx2() ? Level::Avx2 : Level::Base;
  if (const char* v = std::getenv("VGPU_SIMD")) {
    if (std::strcmp(v, "base") == 0) best = Level::Base;
    else if (std::strcmp(v, "avx2") == 0 && best != Level::Avx2) best = Level::Base;   // asked for more than the host has
  }
  return best;
}

// The AVX-512 units the tile kernels use (F, BW, DQ, VL and VNNI), on a host that has the AVX2 level too.
bool cpu_has_avx512() {
#ifdef VGPU_SIMD_X86
  static const bool has = [] {
    __builtin_cpu_init();
    return cpu_has_avx2() && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512dq") &&
           __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512vnni");
  }();
  return has;
#else
  return false;
#endif
}

// Whether the Avx512 table is the one in use: by default on every host that has AVX-512 F/BW/DQ/VL and VNNI (cpu_has_avx512), unless VGPU_SIMD names
// another level (avx2 selects the 256-bit tile kernels, base the baseline ones, off no kernels). Measured per host class on the tile-kernel routes
// (wgmma, tcgen05, the integer mma forms): Zen 4 (512-bit operations run as two 256-bit halves) 0.63x to 1.03x of the AVX2 time, Zen 5 0.59x to 1.0x,
// Sapphire Rapids 0.46x to 1.2x with a geometric mean of 0.92 over 43 forms, and 1.00x on the workloads that do not use the tile kernels; the bits do
// not move with the level (the _simd_avx512, _simd_avx2 and _simd_base twins of the tile-route tests).
constexpr bool kAvx512Default = true;
bool use_avx512() {
  static const bool use = [] {
    if (level() != Level::Avx2 || !cpu_has_avx512()) return false;
    const char* v = std::getenv("VGPU_SIMD");
    if (v && *v) return std::strcmp(v, "avx512") == 0;   // an empty value is no value (choose() reads it so, and the config's "auto" is one)
    return kAvx512Default;
  }();
  return use;
}

// 0: not checked yet, 2: F16C agrees with the scalar conversions, 3: it does not (1 is unused).
std::atomic<int> g_f16c_state{0};
std::atomic<int> g_f16c_checks{0};
std::mutex g_f16c_mutex;

#ifdef VGPU_SIMD_X86
// The table of an AVX2 host once the F16C check has been made.
const Kernels& avx2_final() { return g_f16c_state.load(std::memory_order_acquire) == 2 ? kAvx2 : kAvx2NoF16c; }

// Makes the F16C check if no thread has (exactly once, whatever the number of threads asking), and returns the state.
int resolve_f16c() {
  int s = g_f16c_state.load(std::memory_order_acquire);
  if (s >= 2) return s;
  std::lock_guard<std::mutex> lock(g_f16c_mutex);
  s = g_f16c_state.load(std::memory_order_relaxed);
  if (s < 2) {
    g_f16c_checks.fetch_add(1, std::memory_order_relaxed);
    s = avx2_conversions_agree() ? 2 : 3;
    g_f16c_state.store(s, std::memory_order_release);
  }
  return s;
}

// What the engines get on an AVX2 host until the check has been made: the same table except for the four F16C entries,
// which check first (once) and then run what the table of the checked state has. The first call replaces the table
// the engines read, so later calls go straight to the kernel.
extern const Kernels kAvx2Lazy, kAvx512Lazy;
// The checked table the engines get at the level in use, and the lazy one they start on.
const Kernels& avx512_final();
// CPU turbo (turbo/files/include/vgpu/simd/turbo.hpp): the same table with the host's own instructions in it under `--mode turbo` (VGPU_ENTERPRISE_MODE=turbo).
// The result-cache key holds every VGPU_ variable not ignored (runtime/memo.cpp), so a turbo entry is never served to an exact run.
const Kernels& final_table() { return turbo::table_for(use_avx512() ? avx512_final() : avx2_final()); }
const Kernels& lazy_table() { return turbo::table_for(use_avx512() ? kAvx512Lazy : kAvx2Lazy); }
void publish(const Kernels* from) {
  const Kernels* expect = from;
  detail::g_kernels.compare_exchange_strong(expect, &final_table(), std::memory_order_acq_rel);
}
void lazy_f16_to_f32(const uint16_t* in, float* out, size_t n) {
  resolve_f16c();
  publish(&lazy_table());
  final_table().f16_to_f32(in, out, n);
}
void lazy_f32_to_f16(const float* in, uint16_t* out, size_t n) {
  resolve_f16c();
  publish(&lazy_table());
  final_table().f32_to_f16(in, out, n);
}
void lazy_hfma2_m(uint32_t* d, const uint32_t* a, const uint32_t* b, const uint32_t* c, uint64_t mask, unsigned n,
                  unsigned halves) {
  resolve_f16c();
  publish(&lazy_table());
  final_table().hfma2_m(d, a, b, c, mask, n, halves);
}
void lazy_hmma(unsigned kind, unsigned K, bool acc_f16, const uint32_t* a, const uint32_t* b, const uint32_t* c,
               uint32_t* out) {
  resolve_f16c();
  publish(&lazy_table());
  final_table().hmma(kind, K, acc_f16, a, b, c, out);
}
const Kernels kAvx2Lazy = {Level::Avx2,       lazy_f16_to_f32,   lazy_f32_to_f16,   avx2_impl::iadd3_k,
                           avx2_impl::imad_k, avx2_impl::lop3_k, avx2_impl::ffma_k, avx2_impl::fadd_k,
                           avx2_impl::fmul_k, avx2_impl::ffma_m_k, lazy_hfma2_m,    avx2_impl::icmp_mask_k,
                           avx2_impl::ibin_m_k, avx2_impl::imad_m_k, avx2_impl::dop_m_k,
                           avx2_impl::f64_to_f16_canon_k, lazy_hmma,
                           avx2_impl::blend_m_k, avx2_impl::iadd3x_k, avx2_impl::imad_wide_k, avx2_impl::shf_k,
                       avx2_impl::lane_unary_k,
                       avx2_impl::ffma_x_k, avx2_impl::fadd_x_k, avx2_impl::fmul_x_k, avx2_impl::fcmp_mask_k, avx2_impl::mufu_k,
                       avx2_impl::i2f_k, avx2_impl::f2i_k, avx2_impl::fmnmx_k,
                       avx2_impl::prmt0_k, avx2_impl::dcmp_k, avx2_impl::hfma2_bf_m_k,
                       avx2_impl::tile_f32_k, avx2_impl::tile_i32_k, avx2_impl::tile_f64_k, avx2_impl::tile_f32c_k, avx2_impl::f2f_widen_k, avx2_impl::f2f_narrow_k, avx2_impl::i2d_k};

// The Avx512 tables: each Avx2 one with the tile kernels and dop_m (lanes512.inc) replaced by the 512-bit forms.
Kernels make_avx512(const Kernels& base) {
  Kernels k = base;
  k.level = Level::Avx512;
  k.tile_f32 = avx512_impl::tile_f32_k;
  k.tile_i32 = avx512_impl::tile_i32_k;
  k.tile_f64 = avx512_impl::tile_f64_k;
  k.tile_f32c = avx512_impl::tile_f32c_k;
  k.dop_m = avx512_impl::dop_m_k;
  return k;
}
const Kernels kAvx512NoF16c = make_avx512(kAvx2NoF16c), kAvx512 = make_avx512(kAvx2), kAvx512Lazy = make_avx512(kAvx2Lazy);
const Kernels& avx512_final() { return g_f16c_state.load(std::memory_order_acquire) == 2 ? kAvx512 : kAvx512NoF16c; }
#endif

}  // namespace

const char* level_name(Level l) { return l == Level::Avx512 ? "avx512" : l == Level::Avx2 ? "avx2" : "base"; }

bool supported(Level l) { return l == Level::Base || (l == Level::Avx2 && cpu_has_avx2()) || (l == Level::Avx512 && cpu_has_avx512()); }

Level level() {
  static const Level l = choose();
  return l;
}

const Kernels& kernels_for(Level l) {
#ifdef VGPU_SIMD_X86
  if (l == Level::Avx512 && cpu_has_avx512()) {
    resolve_f16c();
    return avx512_final();
  }
  if (l == Level::Avx2 && cpu_has_avx2()) {
    resolve_f16c();
    return avx2_final();
  }
#endif
  return kBase;
}

F16cState f16c_state() {
  const int s = g_f16c_state.load(std::memory_order_acquire);
  return s == 0 ? F16cState::Unchecked : s == 2 ? F16cState::Agrees : F16cState::Disagrees;
}

namespace testing {
void reset_f16c_check() {
#ifdef VGPU_SIMD_X86
  std::lock_guard<std::mutex> lock(g_f16c_mutex);
  g_f16c_state.store(0, std::memory_order_release);
  g_f16c_checks.store(0, std::memory_order_relaxed);
  if (level() == Level::Avx2) detail::g_kernels.store(&lazy_table(), std::memory_order_release);
#endif
}
int f16c_checks_run() { return g_f16c_checks.load(std::memory_order_relaxed); }
}  // namespace testing

namespace detail {
std::atomic<const Kernels*> g_kernels __attribute__((visibility("hidden"))){&kBase};
bool g_enabled __attribute__((visibility("hidden"))) = true;
SectorWindowFn g_sector_window __attribute__((visibility("hidden"))) = nullptr;
BankWindowFn g_bank_window __attribute__((visibility("hidden"))) = nullptr;
SectorUpFn g_sector_up __attribute__((visibility("hidden"))) = nullptr;
BankOffsetsFn g_bank_offsets __attribute__((visibility("hidden"))) = nullptr;
WarpRowsFn g_warp_rows __attribute__((visibility("hidden"))) = nullptr;
WarpRunFn g_warp_run __attribute__((visibility("hidden"))) = nullptr;
WarpTileFn g_warp_tile __attribute__((visibility("hidden"))) = nullptr;
}  // namespace detail

bool avx2_f64_available() {
#ifdef VGPU_SIMD_X86
  return level() == Level::Avx2;
#else
  return false;
#endif
}
#ifdef VGPU_SIMD_X86
void fma_lanes_f64_avx2(uint64_t* d, const uint64_t* a, const uint64_t* b, const uint64_t* c, uint64_t m, unsigned sub) {
  avx2_impl::fma_lanes_f64_k(d, a, b, c, m, 32, sub);
}
bool f64_bin_lanes_avx2(unsigned op, uint64_t* r, const uint64_t* a, const uint64_t* b) {
  return avx2_impl::f64_bin_lanes_k(op, r, a, b, 32);
}
#else
void fma_lanes_f64_avx2(uint64_t*, const uint64_t*, const uint64_t*, const uint64_t*, uint64_t, unsigned) {}
bool f64_bin_lanes_avx2(unsigned, uint64_t*, const uint64_t*, const uint64_t*) { return false; }
#endif

namespace testing {
void use_sector_window_kernel(bool on) {
#ifdef VGPU_SIMD_X86
  detail::g_sector_window = on && level() == Level::Avx2 ? avx2_impl::sector_window_k : nullptr;
  detail::g_bank_window = on && level() == Level::Avx2 ? avx2_impl::bank_window_k : nullptr;
  detail::g_sector_up = on && level() == Level::Avx2 ? avx2_impl::sector_up_k : nullptr;
  detail::g_bank_offsets = on && level() == Level::Avx2 ? avx2_impl::bank_offsets_k : nullptr;
  detail::g_warp_rows = on && level() == Level::Avx2 ? avx2_impl::warp_rows_k : nullptr;
  detail::g_warp_run = on && level() == Level::Avx2 ? avx2_impl::warp_run_k : nullptr;
  detail::g_warp_tile = on && level() == Level::Avx2 ? avx2_impl::warp_tile_k : nullptr;
#else
  (void)on;
#endif
}
}  // namespace testing

namespace {
// Runs when the library is loaded: from here on the engines get the level this host has (an AVX2 host starts on the
// table whose F16C entries make the one-time check; see kAvx2Lazy).
const bool g_init = [] {
#ifdef VGPU_SIMD_X86
  if (level() == Level::Avx2) detail::g_kernels.store(&lazy_table(), std::memory_order_release);
  testing::use_sector_window_kernel(true);
#endif
  const char* v = std::getenv("VGPU_SIMD");
  detail::g_enabled = !(v && std::strcmp(v, "off") == 0);
  return true;
}();
}  // namespace

}  // namespace vgpu::simd
