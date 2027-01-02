// tools/turbo-error cases for the bf16 workstream (src/simd/lanes_turbo_bf16.cpp): packed bf16 HFMA2 and the f32 to f16/bf16 conversions.
//
//   bf16.hfma2      the exact kernel's rounding (binary64, one rounding) against the f32 FMA + bf16 rounding: at most 1 bf16 ulp (double rounding).
//                   One known class edge the generators do not reach: an exact finite result within 2^-24 relative of the overflow threshold
//                   (bf16 max + half an ulp) can come out as an infinity (the f32 rounding lands on the tie, the tie goes to even = infinity).
//   bf16.f2fp_bf16  F2FP.PACK_AB to bf16, bit exact (a NaN is any NaN on AVX512-BF16 hosts).
//   bf16.f2fp_f16   F2FP.PACK_AB to f16, bit exact.
//   bf16.f2f_*      F2F f32 to bf16/f16 at round-to-nearest-even, bit exact.
//   bf16.f2f_*_dir  the same in the three directed modes (.RM, .RP, .RZ) against the executor's rule (one rounding of the value), bit exact.
//   bf16.f2f_widen  F2F f16 to f32, all 65536 halves, bit exact (no rounding: every half is an f32).
#include <bit>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <vector>

#include "turbo_error.hpp"
#include "vgpu/simd/fp16.hpp"
#include "vgpu/simd/turbo_bf16.hpp"

namespace {

using namespace vgpu::simd;
using turbo_error::Acc;
using turbo_error::Target;

double bf_value(uint16_t h) { return static_cast<double>(std::bit_cast<float>(static_cast<uint32_t>(h) << 16)); }

// The conversion entry points are process globals: the last install_bf16 wins, so a case sets them for its own target first.
bool select_target(Acc& a, const Target& t) {
  if (!(t.caps.avx2 && t.caps.fma && t.caps.f16c)) {
    a.skip("needs AVX2 + FMA + F16C");
    return false;
  }
  Kernels scratch = *t.exact;
  turbo::install_bf16(scratch, t.caps);
  return true;
}

// bf16 operands: the generators' floats cut to bf16 (rounded), so zeros, subnormals, infinities, NaNs, ties and the extremes are all in.
std::vector<uint16_t> bf16_operands() {
  std::vector<uint16_t> v;
  for (const auto& s : turbo_error::gen::all_f32(40000, 5)) v.push_back(f32_to_bf16_bits(s.v));
  return v;
}

void hfma2(Acc& a, const Target& t) {
  if (!select_target(a, t)) return;
  const std::vector<uint16_t> op = bf16_operands();
  const size_t n = op.size();
  // Words of two halves, 32 words a call (the executor's warp).
  for (size_t base = 0; base + 64 <= n; base += 64) {
    uint32_t x[32], y[32], z[32], want[32], got[32];
    for (unsigned l = 0; l < 32; ++l) {
      const size_t i = base + 2 * l;
      x[l] = op[i] | uint32_t{op[(i * 7 + 3) % n]} << 16;
      y[l] = op[(i * 13 + 5) % n] | uint32_t{op[(i * 31 + 11) % n]} << 16;
      z[l] = op[(i * 17 + 1) % n] | uint32_t{op[(i * 5 + 9) % n]} << 16;
      if (base % 128 == 0) {   // c cancels the product (to one bf16 ulp either way): the rounding of the sum, not of the product
        for (int h = 0; h < 2; ++h) {
          const float p = static_cast<float>(-bf_value(x[l] >> (16 * h)) * bf_value(y[l] >> (16 * h)));
          const uint32_t c = (std::bit_cast<uint32_t>(p) >> 16) + (l % 3) - 1;
          z[l] = (z[l] & ~(0xffffu << (16 * h))) | ((c & 0xffffu) << (16 * h));
        }
      }
    }
    t.exact->hfma2_bf_m(want, x, y, z, ~uint64_t{0}, 32);
    t.turbo.hfma2_bf_m(got, x, y, z, ~uint64_t{0}, 32);
    for (unsigned l = 0; l < 32; ++l)
      for (int h = 0; h < 2; ++h)
        a.add_bf16(static_cast<float>(bf_value(x[l] >> (16 * h))), (want[l] >> (16 * h)) & 0xffffu, (got[l] >> (16 * h)) & 0xffffu);
  }
}

uint16_t narrow_ref(float x, bool bf16) { return x != x ? uint16_t{0x7fff} : bf16 ? f32_to_bf16_bits(x) : f32_to_f16_bits(x); }

void f2fp(Acc& a, const Target& t, bool bf16) {
  if (!select_target(a, t)) return;
  const auto in = turbo_error::gen::all_f32(100000, 3);
  const size_t n = in.size();
  for (size_t base = 0; base + 32 <= n; base += 32) {
    uint32_t x[32], y[32], r[32];
    for (unsigned l = 0; l < 32; ++l) x[l] = std::bit_cast<uint32_t>(in[base + l].v), y[l] = std::bit_cast<uint32_t>(in[(base * 7 + 11 * l + 3) % n].v);
    turbo::f2fp_pack(r, x, y, bf16, false);
    for (unsigned l = 0; l < 32; ++l) {
      const float fx = std::bit_cast<float>(x[l]), fy = std::bit_cast<float>(y[l]);
      if (bf16) a.add_bf16(fx, narrow_ref(fx, true), r[l] >> 16), a.add_bf16(fy, narrow_ref(fy, true), r[l] & 0xffffu);
      else a.add_f16(fx, narrow_ref(fx, false), r[l] >> 16), a.add_f16(fy, narrow_ref(fy, false), r[l] & 0xffffu);
    }
  }
}

// `modes`: the rounding modes to run (0 nearest even, 1 .RM, 2 .RP, 3 .RZ).
void f2f(Acc& a, const Target& t, bool bf16, std::initializer_list<unsigned> modes) {
  if (!select_target(a, t)) return;
  const auto in = turbo_error::gen::all_f32(100000, 4);
  for (unsigned rnd : modes)
    for (size_t base = 0; base + 32 <= in.size(); base += 32) {
      uint32_t x[32], r[32];
      for (unsigned l = 0; l < 32; ++l) x[l] = std::bit_cast<uint32_t>(in[base + l].v);
      turbo::f2f_narrow32(r, x, 0, bf16, rnd);
      for (unsigned l = 0; l < 32; ++l) {
        const float fx = in[base + l].v;
        const uint16_t ref = rnd == 0 || fx != fx ? narrow_ref(fx, bf16) : static_cast<uint16_t>(narrow_from_double(static_cast<double>(fx), bf16 ? 4 : 1, rnd));
        if (bf16) a.add_bf16(fx, ref, r[l] & 0xffffu);
        else a.add_f16(fx, ref, r[l] & 0xffffu);
      }
    }
}

void f2f_widen(Acc& a, const Target& t) {
  if (!select_target(a, t)) return;
  for (uint32_t h0 = 0; h0 < 0x10000u; h0 += 32) {
    uint32_t x[32], r[32];
    for (uint32_t l = 0; l < 32; ++l) x[l] = h0 + l;
    turbo::f2f_widen16(r, x, 0, 0);
    for (uint32_t l = 0; l < 32; ++l) {
      const float ref = f16_to_f32(static_cast<uint16_t>(h0 + l));
      a.add_f32(ref, ref, std::bit_cast<float>(r[l]));
    }
  }
}

void f2fp_bf16(Acc& a, const Target& t) { f2fp(a, t, true); }
void f2fp_f16(Acc& a, const Target& t) { f2fp(a, t, false); }
void f2f_bf16(Acc& a, const Target& t) { f2f(a, t, true, {0}); }
void f2f_f16(Acc& a, const Target& t) { f2f(a, t, false, {0}); }
void f2f_bf16_dir(Acc& a, const Target& t) { f2f(a, t, true, {1, 2, 3}); }
void f2f_f16_dir(Acc& a, const Target& t) { f2f(a, t, false, {1, 2, 3}); }

turbo_error::Register r_hfma2{"bf16.hfma2", turbo_error::Fmt::BF16, {.max_ulp = 1, .check_zero_sign = true}, hfma2};
turbo_error::Register r_f2fp_bf16{"bf16.f2fp_bf16", turbo_error::Fmt::BF16, {.max_ulp = 0, .check_zero_sign = true}, f2fp_bf16};
turbo_error::Register r_f2fp_f16{"bf16.f2fp_f16", turbo_error::Fmt::F16, {.max_ulp = 0, .check_zero_sign = true}, f2fp_f16};
turbo_error::Register r_f2f_bf16{"bf16.f2f_bf16", turbo_error::Fmt::BF16, {.max_ulp = 0, .check_zero_sign = true}, f2f_bf16};
turbo_error::Register r_f2f_f16{"bf16.f2f_f16", turbo_error::Fmt::F16, {.max_ulp = 0, .check_zero_sign = true}, f2f_f16};
turbo_error::Register r_f2f_bf16_dir{"bf16.f2f_bf16_dir", turbo_error::Fmt::BF16, {.max_ulp = 0, .check_zero_sign = true}, f2f_bf16_dir};
turbo_error::Register r_f2f_f16_dir{"bf16.f2f_f16_dir", turbo_error::Fmt::F16, {.max_ulp = 0, .check_zero_sign = true}, f2f_f16_dir};
turbo_error::Register r_f2f_widen{"bf16.f2f_widen", turbo_error::Fmt::F32, {.max_ulp = 0, .check_zero_sign = true}, f2f_widen};

}  // namespace
