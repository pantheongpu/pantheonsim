// CPU turbo for the AMD engine (turbo/files/src/simd/lanes_turbo_amd.cpp, docs/turbo-amd.md). ctest runs this three times: with no mode set
// (simple), with VGPU_ENTERPRISE_MODE=turbo, and with turbo lowered to AVX2. What it holds:
//   * the tier's v_exp_f32, v_log_f32, v_sin_f32 and v_cos_f32 run the turbo kernel in turbo mode and never otherwise, and in simple mode
//     give libm's bits (the patch to amd/src/gcn_tier.cpp is invisible there);
//   * in turbo mode an active lane is within kAmdUlp of simple mode's result, an inactive lane is not written, and a lane whose result is
//     a zero, an infinity or a subnormal, or whose angle is above 256 turns, has simple mode's bits;
//   * the adapter does the same on every kernel width this CPU has, NaN operands included.
// The error over the special-value classes and a large random spread is tools/turbo-error's (cases amd.*).
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "vgpu/amd_gcn.hpp"
#include "vgpu/amd_gcn_tier.hpp"
#include "vgpu/exec/mufu_model.hpp"
#include "vgpu/simd/simd.hpp"
#include "vgpu/simd/turbo.hpp"
#include "vgpu/simd/turbo_amd.hpp"
#include "vtest.hpp"

using namespace vgpu;
using simd::turbo::AmdFn;
using simd::turbo::AmdK3;

namespace {

uint32_t fb(float f) { return std::bit_cast<uint32_t>(f); }
float bf(uint32_t u) { return std::bit_cast<float>(u); }

bool turbo_mode() {
  const char* m = std::getenv("VGPU_ENTERPRISE_MODE");
  return m && std::strcmp(m, "turbo") == 0;
}
// Whether this CPU has turbo kernels at all (AVX2, FMA and F16C: make_turbo's own rule) and the tier its vector kernels.
bool cpu_has_kernels() {
  const simd::turbo::Caps& c = simd::turbo::detect();
  return c.avx2 && c.fma && c.f16c && simd::enabled() && simd::level() != simd::Level::Base;
}

// Simple mode's results, a lane at a time: gfx942 takes the fraction of a turn first (amd/src/gcn_tier_kernels.inc, k_fsin_t and k_fcos_t).
constexpr double kTurn = 6.283185307179586476925286766559;
float simple(AmdFn fn, float x) {
  // The engine's rule (amd/src/transcendental.hpp): a denormal operand reads as a zero of its sign and a denormal result is written as one.
  const auto flush = [](float v) { return std::fpclassify(v) == FP_SUBNORMAL ? std::copysign(0.0f, v) : v; };
  if (fn == AmdFn::Exp) return flush(std::exp2(flush(x)));
  if (fn == AmdFn::Log) return flush(std::log2(flush(x)));
  // The engine's rule (amd/src/transcendental.hpp, turns_trig; public pull request 721): the fraction of a turn, and the card's exact zeros: the sine of
  // a half-turn multiple and the cosine of an odd quarter are +0.
  const double turns = x, frac = turns == 0 ? turns : turns - std::trunc(turns);
  if (fn == AmdFn::Sin ? (frac != 0 && frac * 2 == std::trunc(frac * 2)) : (frac * 4 == std::trunc(frac * 4) && std::fmod(frac * 4, 2.0) != 0)) return 0.0f;
  return static_cast<float>(fn == AmdFn::Sin ? std::sin(frac * kTurn) : std::cos(frac * kTurn));
}
template <AmdFn Fn>
void exact(uint32_t* r, const uint32_t* a, const uint32_t*, const uint32_t*, unsigned n) {
  for (unsigned i = 0; i < n; ++i) r[i] = fb(simple(Fn, bf(a[i])));
}
constexpr AmdK3 kExact[] = {exact<AmdFn::Cos>, exact<AmdFn::Sin>, exact<AmdFn::Exp>, exact<AmdFn::Log>};
const char* const kName[] = {"cos", "sin", "exp", "log"};

bool normal(uint32_t u) {
  const uint32_t e = u & 0x7F800000u;
  return e != 0 && e != 0x7F800000u;
}
double ulps(float ref, float got) {
  return std::fabs(static_cast<double>(got) - ref) / std::ldexp(1.0, std::ilogb(ref) - 23);
}

uint64_t g_rng = 0x2545f4914f6cdd1dull;
float uniform(float lo, float hi) {
  g_rng = g_rng * 6364136223846793005ull + 1442695040888963407ull;
  return lo + (hi - lo) * (static_cast<float>(static_cast<uint32_t>(g_rng >> 40)) / 16777216.0f);
}
// An operand whose result is an ordinary number.
float ordinary(AmdFn fn) {
  return fn == AmdFn::Exp ? uniform(-100.0f, 100.0f) : fn == AmdFn::Log ? uniform(1.5f, 1000.0f) : uniform(-8.0f, 8.0f) + 0.0123f;
}
// Operands whose lanes are the exact kernel's in turbo: the result is a zero, an infinity or a subnormal (none is a NaN), or the angle is far.
std::vector<float> special(AmdFn fn) {
  const float sub = bf(0x00000123u);
  if (fn == AmdFn::Exp) return {0.0f, -0.0f, sub, -sub, -200.0f, 200.0f, -INFINITY, INFINITY, -126.5f, -149.0f, 128.0f};
  if (fn == AmdFn::Log) return {1.0f, INFINITY, sub, 0.0f, -0.0f, bf(0x007FFFFFu)};
  return {0.0f, -0.0f, sub, -sub, 0.25f, 0.5f, -0.75f, 1.0f, 300.25f, -1000.125f, 1e30f, 16777216.0f};
}

// v1 = fn(v2) on gfx942 (the encodings of amd/tests/data/isa_corpus_tier_gfx942.txt: VOP1, opcodes 0x2A, 0x29, 0x20, 0x21).
constexpr uint32_t kWord[] = {0x7E025502u, 0x7E025302u, 0x7E024102u, 0x7E024302u};

struct Wave {
  alignas(64) uint32_t vgpr[256][64] = {};
  uint32_t sgpr[128] = {};
  uint64_t vcc = 0, exec = 0, pc = 0;
  bool scc = false, soft_yield = false, store_gate = false;
  uint32_t loads = 0;
  uint8_t lds[64] = {};
  amd::gcn::tier::Regs regs() {
    amd::gcn::tier::Regs r{};
    r.vgpr = vgpr, r.sgpr = sgpr, r.vcc = &vcc, r.exec = &exec, r.pc = &pc, r.scc = &scc;
    r.lanes = 64, r.loads = &loads, r.soft_yield = &soft_yield, r.nwaves = 1, r.store_gate = &store_gate, r.lds = lds, r.lds_size = sizeof lds;
    return r;
  }
};

}  // namespace

VTEST(the_tier_runs_the_turbo_kernels_in_turbo_mode_and_libm_otherwise) {
  const bool want_turbo = turbo_mode() && cpu_has_kernels();
  if (turbo_mode() && !want_turbo) std::printf("note: this CPU has no turbo kernels (AVX2, FMA and F16C); the tier must stay exact\n");
  auto wave = std::make_unique<Wave>();
  double worst = 0;
  for (unsigned f = 0; f < simd::turbo::kAmdFns; ++f) {
    const AmdFn fn = static_cast<AmdFn>(f);
    std::vector<uint8_t> code;
    for (int b = 0; b < 4; ++b) code.push_back(static_cast<uint8_t>(kWord[f] >> (8 * b)));
    const amd::gcn::Inst in = amd::gcn::decode(code, 0, 0, amd::gcn::Target::Gfx942);
    VCHECK(in.name.find(kName[f]) != std::string::npos);
    VCHECK(in.fast.run != nullptr);
    VCHECK(simd::turbo::amd_is_turbo_kernel(reinterpret_cast<AmdK3>(in.fast.kern)) == want_turbo);
    amd::gcn::tier::Regs R = wave->regs();
    const std::vector<float> sp = special(fn);
    for (int round = 0; round < 40; ++round) {
      // Rounds 0 to 19: every lane ordinary. From 20: the special operands among them. Odd rounds: some lanes off.
      for (unsigned l = 0; l < 64; ++l) {
        wave->vgpr[2][l] = fb(round >= 20 && (l % 5) == 0 ? sp[(l / 5 + static_cast<unsigned>(round)) % sp.size()] : ordinary(fn));
        wave->vgpr[1][l] = 0xDEADBEEFu;
      }
      wave->exec = (round & 1) ? 0x0F0F3C5AA5C3F0F1ull : ~uint64_t{0};
      VCHECK(in.fast.run(in.fast, R) == 1);
      for (unsigned l = 0; l < 64; ++l) {
        const uint32_t x = wave->vgpr[2][l], got = wave->vgpr[1][l], ref = fb(simple(fn, bf(x)));
        if (!((wave->exec >> l) & 1)) {
          VCHECK(got == 0xDEADBEEFu);
          continue;
        }
        const bool far = (fn == AmdFn::Sin || fn == AmdFn::Cos) && std::fabs(bf(x)) > 256.0f;
        if (!want_turbo || !normal(ref) || far) {
          if (got != ref)
            throw vtest::Failure(std::string(kName[f]) + ": operand " + std::to_string(bf(x)) + " gives bits " + std::to_string(got) + ", simple mode " +
                                 std::to_string(ref));
          continue;
        }
        VCHECK(normal(got));
        const double u = ulps(bf(ref), bf(got));
        worst = std::max(worst, u);
        if (u > simd::turbo::kAmdUlp)
          throw vtest::Failure(std::string(kName[f]) + ": operand " + std::to_string(bf(x)) + " is " + std::to_string(u) + " ulp from simple mode");
      }
    }
  }
  std::printf("tier, %s: worst %.3f ulp from simple mode (bound %g)\n", want_turbo ? "turbo kernels" : "exact kernels", worst, simd::turbo::kAmdUlp);
}

// On gfx950 the sine and cosine are the card's (amd/src/rdna2_trans.hpp, public pull request 844), as on gfx1030, so the turbo kernels are not used for
// them there; exp and log still take them. (The encodings are gfx942's: amd/tests/data/isa_corpus_tier_gfx950.txt.)
VTEST(gfx950_keeps_the_cards_sine_and_cosine_in_turbo_mode) {
  const bool want_turbo = turbo_mode() && cpu_has_kernels();
  for (unsigned f = 0; f < simd::turbo::kAmdFns; ++f) {
    const AmdFn fn = static_cast<AmdFn>(f);
    std::vector<uint8_t> code;
    for (int b = 0; b < 4; ++b) code.push_back(static_cast<uint8_t>(kWord[f] >> (8 * b)));
    const amd::gcn::Inst in = amd::gcn::decode(code, 0, 0, amd::gcn::Target::Gfx950);
    VCHECK(in.name.find(kName[f]) != std::string::npos);
    VCHECK(in.fast.run != nullptr);
    const bool trig = fn == AmdFn::Sin || fn == AmdFn::Cos;
    VCHECK(simd::turbo::amd_is_turbo_kernel(reinterpret_cast<AmdK3>(in.fast.kern)) == (want_turbo && !trig));
  }
}

// Not a check: what one 64-lane instruction costs through the tier's handler in this mode, on this machine (docs/turbo-amd.md quotes the CI run's).
VTEST(the_cost_of_one_instruction_is_printed) {
  auto wave = std::make_unique<Wave>();
  amd::gcn::tier::Regs R = wave->regs();
  wave->exec = ~uint64_t{0};
  for (unsigned f = 0; f < simd::turbo::kAmdFns; ++f) {
    std::vector<uint8_t> code;
    for (int b = 0; b < 4; ++b) code.push_back(static_cast<uint8_t>(kWord[f] >> (8 * b)));
    const amd::gcn::Inst in = amd::gcn::decode(code, 0, 0, amd::gcn::Target::Gfx942);
    for (unsigned l = 0; l < 64; ++l) wave->vgpr[2][l] = fb(ordinary(static_cast<AmdFn>(f)));
    constexpr int kRuns = 5, kIters = 20000;
    double best = 1e30;
    for (int run = 0; run < kRuns; ++run) {
      const auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < kIters; ++i) in.fast.run(in.fast, R);
      best = std::min(best, std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / kIters);
    }
    std::printf("cost: v_%s_f32, 64 lanes, %s: %.0f ns an instruction (best of %d runs of %d)\n", kName[f],
                simd::turbo::amd_is_turbo_kernel(reinterpret_cast<AmdK3>(in.fast.kern)) ? "turbo" : "simple", best, kRuns, kIters);
  }
}

VTEST(the_gate_gives_a_kernel_only_in_turbo_mode) {
  const AmdK3 k = simd::turbo::amd_f32_kernel(AmdFn::Exp, kExact[2]);
  VCHECK((k != nullptr) == (turbo_mode() && cpu_has_kernels()));
  VCHECK(!simd::turbo::amd_is_turbo_kernel(kExact[2]));
  if (!k) return;
  VCHECK(simd::turbo::amd_is_turbo_kernel(k));
  VCHECK(simd::turbo::amd_f32_kernel(AmdFn::Exp, kExact[2]) == k);   // the same pair, the same kernel
  alignas(64) uint32_t a[64], got[64], want[64];
  for (unsigned l = 0; l < 64; ++l) a[l] = fb(ordinary(AmdFn::Exp));
  k(got, a, a, a, 64);
  simd::turbo::amd_f32(AmdFn::Exp, simd::kernels().mufu, kExact[2], want, a, 64);
  VCHECK(std::memcmp(got, want, sizeof got) == 0);
}

VTEST(the_adapter_keeps_simple_modes_lanes_at_every_width) {
  // The gate is not asked here: the kernels of each width are installed directly (as tools/turbo-error does), whatever the mode.
  const simd::turbo::Caps& hw = simd::turbo::detect_hardware();
  if (!(hw.avx2 && hw.fma && hw.f16c)) {
    std::printf("SKIP: no AVX2, FMA and F16C on this CPU\n");
    return;
  }
  for (const simd::turbo::CpuLevel level : {simd::turbo::CpuLevel::Avx2, simd::turbo::CpuLevel::Avx512}) {
    if (simd::turbo::cpu_level_of(hw) < level) {
      std::printf("note: level %s is not on this CPU, not run\n", simd::turbo::cpu_level_name(level));
      continue;
    }
    simd::Kernels k = simd::kernels_for(simd::Level::Avx2);
    simd::turbo::install_sfu(k, simd::turbo::limit(hw, level));
    for (unsigned f = 0; f < simd::turbo::kAmdFns; ++f) {
      const AmdFn fn = static_cast<AmdFn>(f);
      std::vector<float> x = special(fn);
      for (const uint32_t nan : {0x7FC00000u, 0xFFC00001u, 0x7F800001u, 0x7FFFFFFFu}) x.push_back(bf(nan));
      x.push_back(-1.0f);        // (the logarithm's NaN)
      x.push_back(-INFINITY);    // (the sine's and cosine's)
      while (x.size() % 64) x.push_back(ordinary(fn));
      std::vector<uint32_t> a(x.size()), got(x.size()), want(x.size());
      for (size_t i = 0; i < x.size(); ++i) a[i] = fb(x[i]);
      kExact[f](want.data(), a.data(), a.data(), a.data(), static_cast<unsigned>(a.size()));
      simd::turbo::amd_f32(fn, k.mufu, kExact[f], got.data(), a.data(), static_cast<unsigned>(a.size()));
      for (size_t i = 0; i < x.size(); ++i) {
        const bool far = (fn == AmdFn::Sin || fn == AmdFn::Cos) && std::fabs(x[i]) > 256.0f;
        const bool ok = !normal(want[i]) || far ? got[i] == want[i] : normal(got[i]) && ulps(bf(want[i]), bf(got[i])) <= simd::turbo::kAmdUlp;
        if (!ok)
          throw vtest::Failure(std::string(kName[f]) + " at " + simd::turbo::cpu_level_name(level) + ": operand bits " + std::to_string(a[i]) + " give " +
                               std::to_string(got[i]) + ", simple mode " + std::to_string(want[i]));
      }
    }
  }
}

VTEST_MAIN
