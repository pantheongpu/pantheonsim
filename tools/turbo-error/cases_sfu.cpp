// The special-function kernels (src/simd/lanes_turbo_sfu.cpp) against the card model of the exact engine (include/vgpu/exec/mufu_model.hpp),
// every special-value class plus a random spread in the range where each function is not constant. The model is itself a few ulp from the true
// value (about 2^-22 absolute for SIN, COS, LG2 near 1; TANH about 2^-18 relative), so the bounds here are a few ulp of the model, with an
// absolute floor of 2^-21 where the unit is not relative-accurate. tests/unit/test_turbo_sfu.cpp holds the kernels to the TRUE value too.
// SQRT is bit-exact against the IEEE instruction in that test; against the model (cut to 1 ulp) it is a 1-ulp bound.
//
// sfu.fdiv is the division idiom under turbo's FCHK (include/vgpu/exec/fchk_turbo.hpp): bit exact against the IEEE quotient, on sampled pairs here;
// tests/unit/test_turbo_sfu.cpp sweeps every denominator significand.
#include <bit>
#include <cmath>
#include <cstdint>
#include <vector>

#include "turbo_error.hpp"
#include "vgpu/exec/fchk_turbo.hpp"
#include "vgpu/exec/mufu_model.hpp"

namespace {

namespace mu = vgpu::mufu;

// Operands: the harness's special classes and random magnitudes, plus a uniform spread over [lo, hi].
std::vector<float> operands(float lo, float hi) {
  std::vector<float> x;
  for (const auto& s : turbo_error::gen::all_f32(100000, 1)) x.push_back(s.v);
  uint64_t s = 0x2545f4914f6cdd1dull;
  for (int i = 0; i < 200000; ++i) {
    s = s * 6364136223846793005ull + 1442695040888963407ull;
    x.push_back(lo + (hi - lo) * (static_cast<float>(static_cast<uint32_t>(s >> 40)) / 16777216.0f));
  }
  return x;
}

template <unsigned Op>
void run(turbo_error::Acc& a, const turbo_error::Target& t, float lo, float hi) {
  constexpr bool kTrig = Op == mu::OpSin || Op == mu::OpCos;
  const std::vector<float> x = operands(lo, hi);
  alignas(64) uint32_t in[32], out[32];
  for (size_t base = 0; base < x.size(); base += 32) {
    const size_t n = std::min<size_t>(32, x.size() - base);
    for (unsigned l = 0; l < 32; ++l) in[l] = std::bit_cast<uint32_t>(x[base + std::min<size_t>(l, n - 1)]);
    t.turbo.mufu(mu::kTurboKind + Op, out, in);
    for (size_t l = 0; l < n; ++l) {
      float ref = std::bit_cast<float>(mu::eval(Op, in[l])), got = std::bit_cast<float>(out[l]);
      // The unit's phase is cut to 25 fraction bits, so one step (2^-25 turn) from a zero of SIN or COS it gives a zero on one side only, where the true
      // value is a number of at most 2^-22: not a zero that turbo may not turn into a number, so it is held to its size (an absolute 2^-22), not its class.
      if (kTrig && ref == 0.0f && got != 0.0f && std::fabs(got) <= 2.4e-7f) ref = got;
      a.add_f32(x[base + l], ref, got);
    }
  }
}

void rcp(turbo_error::Acc& a, const turbo_error::Target& t) { run<mu::OpRcp>(a, t, -1e3f, 1e3f); }
void rsq(turbo_error::Acc& a, const turbo_error::Target& t) { run<mu::OpRsq>(a, t, 0.0f, 1e3f); }
void sqrt_(turbo_error::Acc& a, const turbo_error::Target& t) { run<mu::OpSqrt>(a, t, 0.0f, 1e3f); }
void ex2(turbo_error::Acc& a, const turbo_error::Target& t) { run<mu::OpEx2>(a, t, -130.0f, 130.0f); }
void lg2(turbo_error::Acc& a, const turbo_error::Target& t) { run<mu::OpLg2>(a, t, 0.0f, 16.0f); }
void sin_(turbo_error::Acc& a, const turbo_error::Target& t) { run<mu::OpSin>(a, t, -8.0f, 8.0f); }
void cos_(turbo_error::Acc& a, const turbo_error::Target& t) { run<mu::OpCos>(a, t, -8.0f, 8.0f); }
void tanh_(turbo_error::Acc& a, const turbo_error::Target& t) { run<mu::OpTanh>(a, t, -10.0f, 10.0f); }

// f32 division under turbo. The exact engine answers FCHK "slow path" for every pair, and the slow path is the correctly rounded quotient. Turbo lets a
// pair skip it when fchk_slow says so; that pair's quotient is then the cubin's fast sequence (MUFU.RCP and four FFMA, as nvcc emits them) on turbo's RCP.
// So: every pair the predicate lets through, the fast sequence against a / b. The pairs it sends to the slow path run the exact code and are not samples.
void fdiv(turbo_error::Acc& a, const turbo_error::Target& t) {
  const auto num = turbo_error::gen::all_f32(200000, 7);                           // every class and the whole exponent range
  const auto den = turbo_error::gen::random_f32(num.size() + 32, 8, -100, 100);   // the window's width, so most pairs are inside it
  alignas(64) uint32_t b[32], rc[32];
  for (size_t base = 0; base + 32 <= num.size(); base += 32) {
    for (unsigned l = 0; l < 32; ++l) b[l] = std::bit_cast<uint32_t>(den[base + l].v);
    t.turbo.mufu(mu::kTurboKind + mu::OpRcp, rc, b);
    for (unsigned l = 0; l < 32; ++l) {
      const float n = num[base + l].v, d = den[base + l].v, r0 = std::bit_cast<float>(rc[l]);
      if (mu::fchk_slow(std::bit_cast<uint32_t>(n), b[l])) continue;
      const float e = std::fmaf(r0, -d, 1.0f), r1 = std::fmaf(r0, e, r0), q0 = n * r1;
      a.add_f32(n, n / d, std::fmaf(r1, std::fmaf(q0, -d, n), q0));
    }
  }
}

// A result below the smallest normal number is a zero in the model (it flushes), and turbo rounds where the model cuts: right at the threshold either
// may be on either side, hence allow_flush for the zero-for-subnormal direction only; the harness reports the rest.
constexpr double kAbs = 4.76837158203125e-7;   // 2^-21
turbo_error::Register r_rcp{"sfu.rcp", turbo_error::Fmt::F32, {.max_ulp = 3, .allow_flush = true}, rcp};
turbo_error::Register r_rsq{"sfu.rsq", turbo_error::Fmt::F32, {.max_ulp = 3, .allow_flush = true}, rsq};
turbo_error::Register r_sqrt{"sfu.sqrt", turbo_error::Fmt::F32, {.max_ulp = 3, .allow_flush = true}, sqrt_};
turbo_error::Register r_ex2{"sfu.ex2", turbo_error::Fmt::F32, {.max_ulp = 4, .allow_flush = true}, ex2};
turbo_error::Register r_lg2{"sfu.lg2", turbo_error::Fmt::F32, {.max_ulp = 6, .abs_floor = kAbs, .allow_flush = true}, lg2};
turbo_error::Register r_sin{"sfu.sin", turbo_error::Fmt::F32, {.max_ulp = 6, .abs_floor = kAbs, .allow_flush = true}, sin_};
turbo_error::Register r_cos{"sfu.cos", turbo_error::Fmt::F32, {.max_ulp = 6, .abs_floor = kAbs, .allow_flush = true}, cos_};
turbo_error::Register r_fdiv{"sfu.fdiv", turbo_error::Fmt::F32, {.max_ulp = 0, .check_zero_sign = true}, fdiv};
turbo_error::Register r_tanh{"sfu.tanh", turbo_error::Fmt::F32, {.max_ulp = 160, .abs_floor = kAbs, .allow_flush = true}, tanh_};

}  // namespace
