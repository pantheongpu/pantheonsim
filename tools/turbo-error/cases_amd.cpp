// tools/turbo-error cases for the AMD engine under turbo (src/simd/lanes_turbo_amd.cpp): v_exp_f32, v_log_f32, v_sin_f32 and v_cos_f32 as the
// turbo table's special-function kernels, against what simple mode computes (libm's exp2f and log2f; the sine and cosine of the angle in turns
// through a double, as amd/src/gcn_tier_kernels.inc has them). Bound: kAmdUlp (4) units of the last place of simple mode's result, with no
// absolute floor and no flush: a lane whose turbo result would be a zero, an infinity or a NaN, and a sine or cosine of more than 256 turns,
// is computed by the exact kernel (the adapter's rule), so its class, the sign of a zero and its bits are simple mode's. The harness checks
// the class and the sign of a zero of every sample; tests/unit/test_turbo_amd.cpp checks the bits of those lanes.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <vector>

#include "turbo_error.hpp"
#include "vgpu/simd/turbo_amd.hpp"

namespace {

using vgpu::simd::turbo::AmdFn;

// Simple mode's lane kernels (amd/src/gcn_tier_kernels.inc: k_fexp, k_flog, k_fsin_r, k_fcos_r).
constexpr double kTurn = 6.283185307179586476925286766559;
template <AmdFn Fn>
void exact(uint32_t* r, const uint32_t* a, const uint32_t*, const uint32_t*, unsigned n) {
  for (unsigned i = 0; i < n; ++i) {
    const float x = std::bit_cast<float>(a[i]);
    // The sine and cosine as the engine has them (amd/src/transcendental.hpp, turns_trig): the fraction of a turn, the card's exact zeros at half
    // turns (sine) and odd quarter turns (cosine).
    const double turns = x, frac = turns == 0 ? turns : turns - std::trunc(turns);
    const bool zero = Fn == AmdFn::Sin ? (frac != 0 && frac * 2 == std::trunc(frac * 2)) : (frac * 4 == std::trunc(frac * 4) && std::fmod(frac * 4, 2.0) != 0);
    const auto flush = [](float v) { return std::fpclassify(v) == FP_SUBNORMAL ? std::copysign(0.0f, v) : v; };   // (transcendental.hpp: denormals are zeros)
    const float y = Fn == AmdFn::Exp   ? flush(std::exp2(flush(x)))
                    : Fn == AmdFn::Log ? flush(std::log2(flush(x)))
                    : zero             ? 0.0f
                    : Fn == AmdFn::Sin ? static_cast<float>(std::sin(frac * kTurn))
                                       : static_cast<float>(std::cos(frac * kTurn));
    r[i] = std::bit_cast<uint32_t>(y);
  }
}

// Operands: the harness's special classes and random magnitudes, plus a uniform spread over [lo, hi].
std::vector<float> operands(float lo, float hi) {
  std::vector<float> x;
  for (const auto& s : turbo_error::gen::all_f32(100000, 11)) x.push_back(s.v);
  uint64_t s = 0x9e3779b97f4a7c15ull;
  for (int i = 0; i < 200000; ++i) {
    s = s * 6364136223846793005ull + 1442695040888963407ull;
    x.push_back(lo + (hi - lo) * (static_cast<float>(static_cast<uint32_t>(s >> 40)) / 16777216.0f));
  }
  return x;
}

template <AmdFn Fn>
void run(turbo_error::Acc& acc, const turbo_error::Target& t, float lo, float hi) {
  const std::vector<float> x = operands(lo, hi);
  alignas(64) uint32_t in[64], want[64], got[64];
  for (size_t base = 0; base < x.size(); base += 64) {
    const size_t n = std::min<size_t>(64, x.size() - base);
    for (unsigned l = 0; l < 64; ++l) in[l] = std::bit_cast<uint32_t>(x[base + std::min<size_t>(l, n - 1)]);
    exact<Fn>(want, in, in, in, 64);
    vgpu::simd::turbo::amd_f32(Fn, t.turbo.mufu, exact<Fn>, got, in, 64);
    for (size_t l = 0; l < n; ++l) acc.add_f32(x[base + l], std::bit_cast<float>(want[l]), std::bit_cast<float>(got[l]));
  }
}

void exp_(turbo_error::Acc& a, const turbo_error::Target& t) { run<AmdFn::Exp>(a, t, -130.0f, 130.0f); }
void log_(turbo_error::Acc& a, const turbo_error::Target& t) { run<AmdFn::Log>(a, t, 0.0f, 16.0f); }
void sin_(turbo_error::Acc& a, const turbo_error::Target& t) { run<AmdFn::Sin>(a, t, -8.0f, 8.0f); }
void cos_(turbo_error::Acc& a, const turbo_error::Target& t) { run<AmdFn::Cos>(a, t, -8.0f, 8.0f); }

constexpr turbo_error::Bound kBound{.max_ulp = vgpu::simd::turbo::kAmdUlp, .check_zero_sign = true};
turbo_error::Register r_exp{"amd.exp", turbo_error::Fmt::F32, kBound, exp_};
turbo_error::Register r_log{"amd.log", turbo_error::Fmt::F32, kBound, log_};
turbo_error::Register r_sin{"amd.sin", turbo_error::Fmt::F32, kBound, sin_};
turbo_error::Register r_cos{"amd.cos", turbo_error::Fmt::F32, kBound, cos_};

}  // namespace
