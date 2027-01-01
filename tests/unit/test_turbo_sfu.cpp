// CPU turbo, special functions (turbo/files/src/simd/lanes_turbo_sfu.cpp): the MUFU kernels (RCP, RSQ, SQRT, EX2, LG2, SIN, COS, TANH)
// against the true value (long double / double libm on the exact float operand) and against the card model (mufu_model.hpp), at every
// width this CPU has (AVX2, AVX-512), plus the class of every special value and the three-valued gate.
//
// Bounds, in ulps of the true result (one ulp: the spacing of floats at that magnitude), as measured (the measured worst case is printed
// each run) and stated with margin:
//   RCP, RSQ 1.5 | SQRT 0.5 (correctly rounded: bit equal to the host's) | EX2 2.5 (the poly is 1e-9, the rest is rounding, the 2^n scale
//   is exact) | LG2 3 (the quotient s, the sum m + 1 and the coefficients each round) | SIN, COS 2.5 | TANH 3
// Against the model: both are within a few ulp of the true value, so the difference is bounded by the sum of two bounds (the unit's own
// error, measured here, is up to about 2^-22 relative; SIN and COS: the unit's phase has 25 fraction bits, an absolute error of 2^-22 near a
// zero crossing, where turbo is relative-accurate; LG2 near 1 and TANH below 2^-8 the same way: the unit's absolute error, 2^-22, is large next to a small result). The class rule: zero stays zero (the sign of a zero SIN result excepted: it follows
// the quadrant), infinities and NaNs match exactly (the NaN is the unit's canonical 0x7fffffff), a result below the smallest normal
// number is a zero with its sign.
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "vgpu/exec/fchk_turbo.hpp"
#include "vgpu/exec/mufu_model.hpp"
#include "vgpu/simd/simd.hpp"
#include "vgpu/simd/turbo.hpp"
#include "turbo_exec_test.hpp"
#include "vtest.hpp"

using namespace vgpu;
namespace mu = vgpu::mufu;

namespace {

// The gate (VGPU_ENTERPRISE_MODE=turbo) is read once, the first time it is asked: before anything runs.
const int g_env = (setenv("VGPU_ENTERPRISE_MODE", "turbo", 1), 0);

uint32_t fb(float f) { return std::bit_cast<uint32_t>(f); }
float bf(uint32_t u) { return std::bit_cast<float>(u); }

struct Target {
  const char* name;
  simd::turbo::Caps caps;
  bool available;
};
std::vector<Target> targets() {
  const simd::turbo::Caps& hw = simd::turbo::detect_hardware();
  std::vector<Target> t;
  simd::turbo::Caps a2;
  a2.fma = a2.f16c = a2.avx2 = true;
  t.push_back({"avx2", a2, hw.avx2 && hw.fma});
  simd::turbo::Caps a5 = a2;
  a5.avx512f = a5.avx512bw = a5.avx512dq = a5.avx512vl = true;
  t.push_back({"avx512", a5, hw.avx512f && hw.avx512bw && hw.avx512dq && hw.avx512vl});
  return t;
}
simd::Kernels table_for(const Target& t) {
  simd::Kernels k = simd::kernels_for(simd::Level::Avx2);
  simd::turbo::install_sfu(k, t.caps);
  return k;
}

enum class Cls { PZero, NZero, PInf, NInf, NaN, Sub, Normal };
Cls cls(uint32_t u) {
  const uint32_t a = u & 0x7fffffffu, s = u >> 31;
  if (a > 0x7f800000u) return Cls::NaN;
  if (a == 0x7f800000u) return s ? Cls::NInf : Cls::PInf;
  if (a == 0) return s ? Cls::NZero : Cls::PZero;
  return a < 0x00800000u ? Cls::Sub : Cls::Normal;
}

constexpr unsigned kOps[] = {mu::OpCos, mu::OpSin, mu::OpEx2, mu::OpLg2, mu::OpRcp, mu::OpRsq, mu::OpSqrt, mu::OpTanh};
const char* op_name(unsigned op) {
  static const char* n[] = {"cos", "sin", "ex2", "lg2", "rcp", "rsq", "?", "?", "sqrt", "tanh"};
  return n[op];
}
double bound_ulp(unsigned op) {
  switch (op) {
    case mu::OpRcp: case mu::OpRsq: return 1.5;
    case mu::OpSqrt: return 0.5;
    case mu::OpTanh: case mu::OpLg2: return 3.0;
    default: return 2.5;
  }
}

// How far from the model: the sum of the two bounds. The unit's TANH is accurate to about 2^-17 relative (33 ulp measured), its other
// functions to a few ulp.
double bound_model(unsigned op) { return op == mu::OpTanh ? 64.0 : bound_ulp(op) + 6.0; }

// The true result for a normal float operand (the function of the exact operand, in long double), as long double; the SIN and COS argument is in turns.
long double truth(unsigned op, float x) {
  const long double v = x;
  switch (op) {
    case mu::OpCos: case mu::OpSin: {
      const long double r = v - std::nearbyint(v);   // exact
      const long double pi2 = 6.28318530717958647692528676655900577L;
      return op == mu::OpCos ? std::cos(pi2 * r) : std::sin(pi2 * r);
    }
    case mu::OpEx2: return std::exp2(v);
    case mu::OpLg2: return std::log2(v);
    case mu::OpRcp: return 1.0L / v;
    case mu::OpRsq: return 1.0L / std::sqrt(v);
    case mu::OpSqrt: return std::sqrt(v);
    default: return std::tanh(v);
  }
}
// The spacing of floats at |y|.
long double ulp_at(long double y) {
  const float f = std::fabs(static_cast<float>(y));
  return static_cast<long double>(std::nextafterf(f, INFINITY)) - f;
}

// A deterministic stream of operands: uniform bit patterns, plus the range where the function is interesting.
struct Rng {
  uint64_t s = 0x9e3779b97f4a7c15ull;
  uint32_t next() { s = s * 6364136223846793005ull + 1442695040888963407ull; return static_cast<uint32_t>(s >> 32); }
  float uniform(float lo, float hi) { return lo + (hi - lo) * (static_cast<float>(next() >> 8) / 16777216.0f); }
};

// The operands of one function: what would hit its hard cases.
std::vector<uint32_t> operands(unsigned op, size_t n) {
  Rng g;
  std::vector<uint32_t> v;
  v.reserve(n + 4096);
  const auto special = {0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u, 0x007fffffu, 0x00800000u, 0x80800000u, 0x7f7fffffu, 0xff7fffffu,
                        0x7f800000u, 0xff800000u, 0x7fc00000u, 0xffc00000u, 0x7f800001u, 0x7fffffffu, 0x3f800000u, 0xbf800000u,
                        0x3f000000u, 0xbf000000u, 0x40000000u, 0xc0000000u, 0x3f7fffffu, 0x3f800001u, 0x7e800000u, 0x7f000000u,
                        0x00ffffffu, 0x01000000u, 0x7efffffeu, 0x33800000u, 0x39800000u, 0x410fffffu, 0x41100000u};
  for (uint32_t u : special) v.push_back(u);
  for (size_t i = 0; i < n; ++i) {
    switch (op) {
      case mu::OpCos: case mu::OpSin:
        v.push_back(i % 4 == 0 ? g.next() : fb(g.uniform(-8.0f, 8.0f)));   // turns; the bit patterns reach 1e38 and the subnormals
        break;
      case mu::OpEx2: v.push_back(i % 4 == 0 ? g.next() : fb(g.uniform(-130.0f, 130.0f))); break;
      case mu::OpTanh: v.push_back(i % 4 == 0 ? g.next() : fb(g.uniform(-10.0f, 10.0f))); break;
      default: v.push_back(g.next()); break;   // RCP, RSQ, SQRT, LG2: every exponent
    }
  }
  // Around the quadrant edges and the zeros of SIN and COS, where relative accuracy is hard.
  if (op == mu::OpSin || op == mu::OpCos)
    for (int q = -16; q <= 16; ++q)
      for (int d = -8; d <= 8; ++d) v.push_back(std::bit_cast<uint32_t>(std::nextafterf(q * 0.125f, d < 0 ? -INFINITY : INFINITY)));
  return v;
}

struct Worst {
  double ulp = 0;          // against the truth, normal results only
  uint32_t ulp_at = 0;
  double model_ulp = 0;    // the model's own error against the truth, same metric as ulp
  double vs_model = 0;     // |turbo - model| / (ulp of the true result), or absolute for SIN and COS near a zero crossing
  uint32_t vs_model_at = 0;
  size_t class_bad = 0;
  uint32_t class_bad_at = 0;
};

Worst measure(const simd::Kernels& k, unsigned op, const std::vector<uint32_t>& in, Worst w = {}) {
  alignas(64) uint32_t a[32], r[32];
  for (size_t base = 0; base < in.size(); base += 32) {
    for (unsigned l = 0; l < 32; ++l) a[l] = in[std::min(base + l, in.size() - 1)];
    k.mufu(mu::kTurboKind + op, r, a);
    for (unsigned l = 0; l < 32 && base + l < in.size(); ++l) {
      const uint32_t x = a[l], t = r[l], m = mu::eval(op, x);
      const bool sincos = op == mu::OpSin || op == mu::OpCos;
      // Class: infinities and NaNs match the model exactly, a zero stays a zero (SIN's zero sign follows the quadrant).
      const Cls ct = cls(t), cm = cls(m);
      bool ok = true;
      if (cm == Cls::NaN || cm == Cls::PInf || cm == Cls::NInf) ok = t == m;
      else if (cm == Cls::PZero || cm == Cls::NZero) ok = sincos ? (t & 0x7fffffffu) == 0 : t == m;
      else if (ct == Cls::Sub) ok = false;   // turbo never makes a subnormal except TANH of one
      if (op == mu::OpTanh && cls(x) == Cls::Sub) ok = t == x;
      if (!ok) {
        // A result at the edge of the flush threshold may fall either side of it: the model cuts, turbo rounds.
        const long double tv = cls(x) == Cls::Normal ? truth(op, bf(x)) : 0;
        const long double edge = std::fabs(tv) / 1.1754943508222875e-38L;
        if (!(cls(x) == Cls::Normal && edge > 0.9999L && edge < 1.0001L) && !(sincos && ct == Cls::Normal && cm != Cls::Normal)) {
          ++w.class_bad;
          if (!w.class_bad_at) w.class_bad_at = x;
        }
        continue;
      }
      if (cls(x) != Cls::Normal || ct != Cls::Normal || cm != Cls::Normal) continue;
      const long double tv = truth(op, bf(x));
      if (std::fabs(tv) < 1.1754943508222875e-38L * 1.001L || std::fabs(tv) > 3.4e38L) continue;   // the flush and overflow edges
      const double e = static_cast<double>(std::fabs(static_cast<long double>(bf(t)) - tv) / ulp_at(tv));
      if (e > w.ulp) { w.ulp = e; w.ulp_at = x; }
      w.model_ulp = std::max(w.model_ulp, static_cast<double>(std::fabs(static_cast<long double>(bf(m)) - tv) / ulp_at(tv)));
      double d = static_cast<double>(std::fabs(static_cast<long double>(bf(t)) - static_cast<long double>(bf(m))) / ulp_at(tv));
      if (sincos || op == mu::OpLg2 || op == mu::OpTanh) d = std::min(d, static_cast<double>(std::fabs(static_cast<long double>(bf(t)) - static_cast<long double>(bf(m)))) * 4194304.0);   // abs error / 2^-22 near a zero
      if (d > w.vs_model) { w.vs_model = d; w.vs_model_at = x; }
    }
  }
  return w;
}

// The default run: random and chosen operands. VGPU_EXHAUSTIVE=1: also every 13th bit pattern of the 2^32 (about 330 million an operation and
// width, a few minutes: the reference is long double libm).
Worst run_op(const simd::Kernels& k, unsigned op) {
  Worst w = measure(k, op, operands(op, 1u << 20));
  const char* e = std::getenv("VGPU_EXHAUSTIVE");
  if (e && *e && *e != '0') {
    std::vector<uint32_t> chunk;
    for (uint64_t u = 0; u < (1ull << 32); u += 13) {
      chunk.push_back(static_cast<uint32_t>(u));
      if (chunk.size() == (1u << 22) || u + 13 >= (1ull << 32)) { w = measure(k, op, chunk, w); chunk.clear(); }
    }
  }
  return w;
}

}  // namespace

VTEST(turbo_sfu_accuracy_and_classes) {
  (void)g_env;
  size_t ran = 0, bad = 0;
  for (const Target& t : targets()) {
    if (!t.available) {
      std::printf("  [ SKIP ] %s: this CPU cannot run it\n", t.name);
      continue;
    }
    const simd::Kernels k = table_for(t);
    for (unsigned op : kOps) {
      const Worst w = run_op(k, op);
      std::printf("  %-6s %-4s worst %.3f ulp of the truth (at %08x), %.3f from the model (at %08x; the model itself: %.0f ulp), class mismatches %zu\n",
                  t.name, op_name(op), w.ulp, w.ulp_at, w.vs_model, w.vs_model_at, w.model_ulp, w.class_bad);
      if (w.class_bad) std::printf("    class mismatch first at %08x\n", w.class_bad_at);
      // The model is itself within ~2 ulp of the truth (SIN, COS, LG2, TANH: 2^-22 absolute); the sum of the two bounds.
      if (w.class_bad || w.ulp > bound_ulp(op) || w.vs_model > bound_model(op)) ++bad;
      ++ran;
    }
  }
  VCHECK(ran > 0);
  VCHECK_EQ(bad, size_t{0});
}

// SQRT is the host's correctly rounded instruction: bit equal to it for every normal operand, and the classes as the model has them.
VTEST(turbo_sfu_sqrt_is_correctly_rounded) {
  for (const Target& t : targets()) {
    if (!t.available) continue;
    const simd::Kernels k = table_for(t);
    Rng g;
    alignas(64) uint32_t a[32], r[32];
    for (int it = 0; it < 4096; ++it) {
      for (unsigned l = 0; l < 32; ++l) a[l] = g.next() & 0x7fffffffu;
      k.mufu(mu::kTurboKind + mu::OpSqrt, r, a);
      for (unsigned l = 0; l < 32; ++l)
        if (cls(a[l]) == Cls::Normal) VCHECK_EQ(r[l], fb(std::sqrt(bf(a[l]))));
    }
  }
}

// A kernel runs in the launching program's rounding mode (vgpu/exec/host_fp.hpp leaves it). A directed mode may move the last bits of SIN and COS,
// not the quadrant: the quarter turn was once picked by a conversion that follows the mode, and a truncating mode then put the polynomial's
// argument up to a quarter turn out of its range (an error of 1e-4).
VTEST(turbo_sfu_sin_cos_in_a_directed_host_rounding_mode) {
  for (const Target& t : targets()) {
    if (!t.available) continue;
    const simd::Kernels k = table_for(t);
    for (int mode : {FE_TOWARDZERO, FE_DOWNWARD, FE_UPWARD}) {
      for (unsigned op : {mu::OpSin, mu::OpCos}) {
        Rng g;
        alignas(64) uint32_t a[32], r[32];
        double worst = 0;
        for (int it = 0; it < 512; ++it) {
          for (unsigned l = 0; l < 32; ++l) a[l] = fb(g.uniform(-2.0f, 2.0f));
          std::fesetround(mode);
          k.mufu(mu::kTurboKind + op, r, a);
          std::fesetround(FE_TONEAREST);
          for (unsigned l = 0; l < 32; ++l)
            worst = std::max(worst, static_cast<double>(std::fabs(static_cast<long double>(bf(r[l])) - truth(op, bf(a[l])))));
        }
        std::printf("  %-6s %-4s rounding mode %#x: worst absolute error %.3g\n", t.name, op_name(op), static_cast<unsigned>(mode), worst);
        VCHECK(worst < 1e-6);   // a few ulp of a result of at most 1, and the 2^-25 turn the kernel snaps to a zero
      }
    }
  }
}

// Every kind below kTurboKind still goes to the table's host-precision kernel (VGPU_MUFU_EXACT=0 under turbo).
VTEST(turbo_sfu_host_kinds_unchanged) {
  const simd::Kernels base = simd::kernels_for(simd::Level::Avx2);
  for (const Target& t : targets()) {
    if (!t.available) continue;
    const simd::Kernels k = table_for(t);
    Rng g;
    alignas(64) uint32_t a[32], r1[32], r2[32];
    for (unsigned kind : {4u, 5u, 8u}) {
      for (unsigned l = 0; l < 32; ++l) a[l] = g.next();
      k.mufu(kind, r1, a);
      base.mufu(kind, r2, a);
      for (unsigned l = 0; l < 32; ++l) VCHECK_EQ(r1[l], r2[l]);
    }
  }
}

// FCHK under turbo: a lane that skips the slow path gets the quotient of the cubin's fast sequence (MUFU.RCP, FFMA x5, as nvcc emits it for
// an IEEE f32 divide), so that sequence, with turbo's RCP in it, must give the correctly rounded quotient for every operand pair the predicate
// lets through; and every pair it does not let through (zero, subnormal, infinity, NaN, an extreme exponent) must take the slow path.
VTEST(turbo_sfu_fchk_fast_sequence_is_correctly_rounded) {
  for (const Target& t : targets()) {
    if (!t.available) continue;
    const simd::Kernels k = table_for(t);
    Rng g;
    alignas(64) uint32_t b[32], r[32];
    size_t pairs = 0, wrong = 0, wrong_model = 0, slow = 0;
    float first_a = 0, first_b = 0;
    for (int it = 0; it < (1 << 17); ++it) {
      float av[32];
      for (unsigned l = 0; l < 32; ++l) {
        // Mostly inside the window the predicate accepts, with a share of exponents around its edges.
        const int ea = 27 + static_cast<int>(g.next() % 201), eb = it % 4 == 0 ? 20 + static_cast<int>(g.next() % 217) : 127 + static_cast<int>(g.next() % 60) - 30;
        av[l] = bf((g.next() & 0x807fffffu) | (static_cast<uint32_t>(ea) << 23));
        b[l] = (g.next() & 0x807fffffu) | (static_cast<uint32_t>(eb) << 23);
      }
      k.mufu(mu::kTurboKind + mu::OpRcp, r, b);
      for (unsigned l = 0; l < 32; ++l) {
        const float a = av[l], d = bf(b[l]);
        if (mu::fchk_slow(fb(a), b[l])) { ++slow; continue; }
        ++pairs;
        const auto seq = [&](float rc) {
          const float e = std::fmaf(rc, -d, 1.0f), r2 = std::fmaf(rc, e, rc), q0 = a * r2, res = std::fmaf(q0, -d, a);
          return std::fmaf(r2, res, q0);
        };
        const float want = a / d;
        if (fb(seq(bf(r[l]))) != fb(want)) { if (!wrong++) { first_a = a; first_b = d; } }
        if (fb(seq(bf(mu::rcp(b[l])))) != fb(want)) ++wrong_model;
      }
    }
    std::printf("  %-6s FCHK window: %zu pairs through the fast sequence, %zu differ from the correctly rounded quotient (the unit's rcp: %zu), %zu sent to the slow path\n",
                t.name, pairs, wrong, wrong_model, slow);
    if (wrong) std::printf("    first: %.9g / %.9g\n", first_a, first_b);
    VCHECK_EQ(wrong, size_t{0});
  }
  // The edges: every lane outside the window takes the slow path.
  for (uint32_t u : {0x00000000u, 0x80000000u, 0x00000001u, 0x007fffffu, 0x7f800000u, 0xff800000u, 0x7fc00000u, 0x7f7fffffu, 0x00800000u, 0x0c000000u, 0x74000000u}) {
    VCHECK(mu::fchk_slow(u, 0x3f800000u));
    VCHECK(mu::fchk_slow(0x3f800000u, u));
  }
  VCHECK(!mu::fchk_slow(0x3f800000u, 0x3f800000u));
  VCHECK(!mu::fchk_slow(0x4b000000u, 0x3fc00000u));   // 2^23 / 1.5
  VCHECK(mu::fchk_slow(0x3f800000u, 0x3fffffffu));    // 1 / (2 - 2^-23): the significand of all ones
  VCHECK(mu::fchk_slow(0x7e800000u, 0x0c800000u));    // 2^126 / 2^-103: quotient far out of range
}

// The same claim without sampling the denominator. The fast sequence refines turbo's RCP by one Newton step (r2 below); when r2 is the correctly rounded
// 1 / d, the quotient q0 + r2 (a - q0 d) is the correctly rounded a / d for every a (Markstein's theorem on division by a correctly rounded reciprocal
// and a fused remainder; quoted, not proved again here). So: every one of the 2^23 significands of d, in the binade of 1 and in the binade of 2^100
// (which the kernel scales before its estimate), except the one the predicate sends to the slow path (all ones); r2 against the correctly rounded reciprocal, and four numerators against the correctly rounded quotient.
// A significand whose r2 is not the correctly rounded reciprocal is outside the theorem, so it gets every one of the 2^23 numerator significands.
// (A power of two times d or a only moves exponents inside the window fchk_slow accepts, so two binades of d and one of a stand for all of them.)
VTEST(turbo_sfu_fchk_fast_sequence_every_denominator_significand) {
  for (const Target& t : targets()) {
    if (!t.available) continue;
    const simd::Kernels k = table_for(t);
    const auto quotient = [](float a, float d, float rc) {
      const float e = std::fmaf(rc, -d, 1.0f), r2 = std::fmaf(rc, e, rc), q0 = a * r2;
      return std::fmaf(r2, std::fmaf(q0, -d, a), q0);
    };
    size_t rcp_off = 0, sampled = 0, sampled_wrong = 0, swept = 0, swept_wrong = 0, far = 0;
    std::vector<std::pair<uint32_t, uint32_t>> off;   // (d, turbo's rcp) of the significands outside the theorem, the first few
    uint32_t first_a = 0, first_d = 0;
    uint32_t noise = 0x9e3779b9u;
    for (uint32_t binade : {0x3f800000u, 0x71800000u}) {
      alignas(64) uint32_t b[32], r[32];
      for (uint32_t m = 0; m < (1u << 23); m += 32) {
        for (unsigned l = 0; l < 32; ++l) b[l] = binade | (m + l);
        k.mufu(mu::kTurboKind + mu::OpRcp, r, b);
        for (unsigned l = 0; l < 32; ++l) {
          const float d = bf(b[l]), rc = bf(r[l]);
          const float r2 = std::fmaf(rc, std::fmaf(rc, -d, 1.0f), rc);
          // The significand of all ones is the predicate's own exception (1 / it was one ulp low with the AVX2 kernel): it takes the slow path.
          if ((b[l] & 0x7fffffu) == 0x7fffffu) {
            VCHECK(mu::fchk_slow(0x3f800000u, b[l]));
            continue;
          }
          if (fb(r2) != fb(1.0f / d)) {
            ++rcp_off;
            if (off.size() < 64) off.emplace_back(b[l], r[l]);
          }
          for (int n = 0; n < 4; ++n) {
            noise = noise * 1664525u + 1013904223u;
            const float a = bf(0x3f800000u | (noise >> 9));
            VCHECK(!mu::fchk_slow(fb(a), b[l]));
            const uint32_t got = fb(quotient(a, d, rc)), want = fb(a / d);
            ++sampled;
            if (got != want) {
              if (!sampled_wrong++ && !swept_wrong) { first_a = fb(a); first_d = b[l]; }
              if (got - want + 1u > 2u) ++far;
            }
          }
        }
      }
    }
    for (const auto& [db, rb] : off) {
      const float d = bf(db), rc = bf(rb);
      for (uint32_t m = 0; m < (1u << 23); ++m) {
        const float a = bf(0x3f800000u | m);
        const uint32_t got = fb(quotient(a, d, rc)), want = fb(a / d);
        ++swept;
        if (got != want) {
          if (!swept_wrong++ && !sampled_wrong) { first_a = fb(a); first_d = db; }
          if (got - want + 1u > 2u) ++far;
        }
      }
    }
    char line[400];
    std::snprintf(line, sizeof line,
                  "%s: %zu of 2^24 denominators have a refined reciprocal that is not the correctly rounded one; quotients wrong: %zu of %zu sampled, %zu of %zu "
                  "in the full numerator sweeps of the first %zu such denominators; more than 1 ulp off: %zu; first wrong a %08x d %08x",
                  t.name, rcp_off, sampled_wrong, sampled, swept_wrong, swept, off.size(), far, first_a, first_d);
    std::printf("  %s\n", line);
    if (far || sampled_wrong || swept_wrong || rcp_off > off.size()) throw vtest::Failure(line);
  }
}

// ---- in the executor ---------------------------------------------------------------------------------------------------------------------
// Small sm_86 kernels through sass::launch, under the gate (g_env), so the launch runs the turbo table: MUFU, FCHK and HFMA2 against what simple mode
// computes, within the documented bounds. (F2F has its twin in test_turbo_bf16.cpp.) The words are checked field by field against the decoder.
namespace exec_test {

Word mufu_w(unsigned d, unsigned b, unsigned op) {
  const Word w = word(0x000fe40000000000ull | uint64_t{op} << 10, 0x7308, d, 0, b);
  const vgpu::sass::Instr ins = vgpu::sass::decode(w, 0, 86);
  VCHECK(ins.op == vgpu::sass::Op::MUFU && ins.f[0] == op && !ins.f[1] && !ins.f[2]);
  VCHECK(ins.dst[0].reg == d && ins.src[0].reg == b && !ins.src[0].abs && !ins.src[0].neg);
  return w;
}
Word fchk_w(unsigned dp, unsigned a, unsigned b) {
  const Word w = word(0x000fe20000000000ull | uint64_t{dp} << 17, 0x7302, 0, a, b);
  const vgpu::sass::Instr ins = vgpu::sass::decode(w, 0, 86);
  VCHECK(ins.op == vgpu::sass::Op::FCHK && ins.dst[0].kind == vgpu::sass::Kind::Pred && ins.dst[0].reg == dp);
  VCHECK(ins.src.size() == 2 && ins.src[0].reg == a && ins.src[1].reg == b);
  return w;
}
Word movi_if(unsigned p, unsigned d, uint32_t imm) {   // @Pp MOV Rd, imm
  Word w = movi(d, imm);
  w.lo = (w.lo & ~0xf000ull) | uint64_t{p} << 12;
  return w;
}
Word hfma2_w(unsigned d, unsigned a, unsigned b, unsigned c) {
  const Word w = word(0x000fe20000000000ull | c, 0x7231, d, a, b);
  const vgpu::sass::Instr ins = vgpu::sass::decode(w, 0, 86);
  VCHECK(ins.op == vgpu::sass::Op::HFMA2 && !ins.f[0] && !ins.f[1] && !ins.f[2] && !ins.f[3] && !ins.f[5]);
  VCHECK(ins.dst[0].reg == d && ins.src.size() == 3 && ins.src[0].reg == a && ins.src[1].reg == b && ins.src[2].reg == c);
  for (const auto& o : ins.src) VCHECK(o.kind == vgpu::sass::Kind::Reg && !o.abs && !o.neg && o.suffix.empty());
  return w;
}

struct Shape { uint32_t and_m, or_m; bool ramp; };

// R2..R9 = the eight single-precision MUFU functions of R1.
std::vector<Word> mufu_kernel(const Shape& s) {
  std::vector<Word> c;
  begin(c);
  shape(c, 1, s.and_m, s.or_m, s.ramp);
  unsigned r = 2;
  for (unsigned op : kOps) c.push_back(mufu_w(r++, 1, op));
  end(c);
  return c;
}
// R3 = FCHK(R1, R2) as 0 or 1.
std::vector<Word> fchk_kernel(const Shape& a, const Shape& b) {
  std::vector<Word> c;
  begin(c);
  c.push_back(imadi(2, 1, 0x2c1b3c6du, 0));
  shape(c, 1, a.and_m, a.or_m, a.ramp);
  shape(c, 2, b.and_m, b.or_m, b.ramp);
  c.push_back(fchk_w(0, 1, 2));
  c.push_back(movi(3, 0));
  c.push_back(movi_if(0, 3, 1));
  for (unsigned r = 4; r <= 9; ++r) c.push_back(movi(r, 0));
  end(c);
  return c;
}
// R4 = HFMA2(R1, R2, R3) of packed halves.
std::vector<Word> hfma2_kernel(const Shape& s) {
  std::vector<Word> c;
  begin(c);
  c.push_back(imadi(2, 1, 0x2c1b3c6du, 0));
  c.push_back(imadi(3, 2, 0x297a2d39u, 0));
  for (unsigned r = 1; r <= 3; ++r) shape(c, r, s.and_m, s.or_m, false);
  c.push_back(hfma2_w(4, 1, 2, 3));
  for (unsigned r = 5; r <= 9; ++r) c.push_back(movi(r, 0));
  end(c);
  return c;
}

// `code` on 64 and on 37 threads; `check(words, threads, general)` for the tier and (VGPU_FASTPATH=0) for the general path.
template <class Check>
void launch_both_ways(const std::vector<Word>& code, vgpu::MemoryManager& mem, const vgpu::DeviceProfile& prof, Check&& check) {
  const std::string cubin = make_cubin(code);
  const auto m = vgpu::sass::load(reinterpret_cast<const uint8_t*>(cubin.data()), cubin.size(), mem, prof);
  for (uint32_t threads : {64u, 37u})
    for (int general = 0; general < 2; ++general) {
      if (general) setenv("VGPU_FASTPATH", "0", 1);
      const std::vector<uint32_t> r = run(*m, mem, prof, threads);
      unsetenv("VGPU_FASTPATH");
      check(r, threads, general != 0);
    }
  vgpu::sass::unload(*m, mem);
}

}  // namespace exec_test

VTEST(turbo_sfu_mufu_fchk_and_hfma2_in_the_executor) {
  (void)g_env;
  const simd::turbo::Caps& hw = simd::turbo::detect_hardware();
  if (!(hw.avx2 && hw.fma && hw.f16c)) {
    std::printf("  skipped: no AVX2 + FMA + F16C on this host, so no turbo kernels\n");
    return;
  }
  setenv("VGPU_THREADS", "1", 1);
  unsetenv("VGPU_MUFU_EXACT");
  vgpu::MemoryManager mem{1 << 24};
  const vgpu::DeviceProfile prof = vgpu::load_gpu("nvidia/a10");   // sm_86
  const simd::Kernels& exact = simd::kernels_for(simd::Level::Avx2);
  constexpr unsigned kW = exec_test::kStride / 4;   // words a thread stores: its R(i) at word i

  // MUFU: the turbo launch against the same launch with VGPU_MUFU_EXACT=1, which runs the unit's model (what simple mode computes).
  size_t mufu_values = 0, mufu_differ = 0;
  for (const exec_test::Shape& s : {exec_test::Shape{0x807fffffu, 0x7au << 23, true},     // 2^-5 .. 2^58, both signs
                                    exec_test::Shape{0x807fffffu, 0x7eu << 23, false},    // [0.5, 1): the turns of SIN and COS, TANH's middle
                                    exec_test::Shape{0xffffffffu, 0, false}}) {            // any bits: every class
    exec_test::launch_both_ways(exec_test::mufu_kernel(s), mem, prof, [&](const std::vector<uint32_t>& r, uint32_t threads, bool general) {
      if (general) return;   // (the general path of MUFU is the model in both modes: no turbo kernel there)
      VCHECK(mu::turbo());   // the launch chose the turbo table and its kernels
      setenv("VGPU_MUFU_EXACT", "1", 1);
      // (same module, same threads: launch_both_ways unloads it afterwards)
      const std::string cubin = exec_test::make_cubin(exec_test::mufu_kernel(s));
      const auto m = vgpu::sass::load(reinterpret_cast<const uint8_t*>(cubin.data()), cubin.size(), mem, prof);
      const std::vector<uint32_t> simple = exec_test::run(*m, mem, prof, threads);
      vgpu::sass::unload(*m, mem);
      unsetenv("VGPU_MUFU_EXACT");
      for (uint32_t th = 0; th < threads; ++th) {
        const uint32_t x = r[th * kW + 1];
        VCHECK_EQ(simple[th * kW + 1], x);
        unsigned reg = 2;
        for (unsigned op : kOps) {
          const uint32_t tv = r[th * kW + reg], sv = simple[th * kW + reg];
          ++reg;
          ++mufu_values;
          if (tv == sv) continue;
          ++mufu_differ;
          const Cls ct = cls(tv), cs = cls(sv);
          const bool sincos = op == mu::OpSin || op == mu::OpCos;
          const double d = std::fabs(static_cast<double>(bf(tv)) - static_cast<double>(bf(sv)));
          // Finite against finite (a zero counts: the flush edge and the zeros of SIN and COS): 2^-21 absolute or 2^-17 relative (TANH 2^-15), which
          // covers the bounds of tools/turbo-error. An infinity or a NaN on one side only is a class change.
          const bool finite = ct != Cls::NaN && ct != Cls::PInf && ct != Cls::NInf && cs != Cls::NaN && cs != Cls::PInf && cs != Cls::NInf;
          const double rel = op == mu::OpTanh ? 0x1p-15 : 0x1p-17;   // (TANH: turbo_error's 160 ulp; the unit itself is about 2^-18 relative there)
          if (!(finite && (d <= 0x1p-21 || (!sincos && d <= rel * std::fabs(static_cast<double>(bf(sv)))))))
            throw vtest::Failure(std::string("MUFU ") + op_name(op) + " of " + std::to_string(x) + ": turbo " + std::to_string(tv) + ", simple " + std::to_string(sv));
        }
      }
    });
  }
  VCHECK(mufu_differ > 0);   // (the turbo kernels ran: the model cuts where they round)

  // FCHK: turbo answers from the exponents (fchk_slow), on the tier and on the general path; with VGPU_MUFU_EXACT=1 it is "always", as in simple mode.
  size_t fast = 0, slow = 0;
  const exec_test::Shape window{0x807fffffu, 0x60u << 23, true}, mid{0x807fffffu, 0x70u << 23, false}, any{0xffffffffu, 0, false};
  for (const auto& [sa, sb] : {std::pair{window, mid}, std::pair{any, any}, std::pair{any, mid}}) {
    const std::vector<exec_test::Word> code = exec_test::fchk_kernel(sa, sb);
    exec_test::launch_both_ways(code, mem, prof, [&](const std::vector<uint32_t>& r, uint32_t threads, bool) {
      for (uint32_t th = 0; th < threads; ++th) {
        const bool want = mu::fchk_slow(r[th * kW + 1], r[th * kW + 2]);
        VCHECK_EQ(r[th * kW + 3], want ? 1u : 0u);
        ++(want ? slow : fast);
      }
    });
    setenv("VGPU_MUFU_EXACT", "1", 1);
    exec_test::launch_both_ways(code, mem, prof, [&](const std::vector<uint32_t>& r, uint32_t threads, bool) {
      for (uint32_t th = 0; th < threads; ++th) VCHECK_EQ(r[th * kW + 3], 1u);
    });
    unsetenv("VGPU_MUFU_EXACT");
  }
  VCHECK(fast > 0 && slow > 0);

  // HFMA2: the launch against the exact table's kernel on the operands the thread stored: the same half, its neighbour, or an infinity for 65504.
  VCHECK(simd::kernels().hfma2_m != exact.hfma2_m);
  size_t halves = 0, half_differ = 0;
  for (const exec_test::Shape& s : {exec_test::Shape{0xffffffffu, 0, false},                 // any halves: every class
                                    exec_test::Shape{0x83ff83ffu, 0x3c003c00u, false},       // [1, 2), both signs: sums that round
                                    exec_test::Shape{0x87ff87ffu, 0x78007800u, false}}) {    // 2^15 .. 2^16 and the infinities and NaNs above
    exec_test::launch_both_ways(exec_test::hfma2_kernel(s), mem, prof, [&](const std::vector<uint32_t>& r, uint32_t threads, bool) {
      for (uint32_t th = 0; th < threads; ++th) {
        alignas(32) uint32_t a[32], b[32], c[32], want[32];
        for (unsigned l = 0; l < 32; ++l) a[l] = r[th * kW + 1], b[l] = r[th * kW + 2], c[l] = r[th * kW + 3], want[l] = 0;
        exact.hfma2_m(want, a, b, c, 0xffffffffu, 32, 2);
        for (unsigned h = 0; h < 2; ++h) {
          const uint32_t e = (want[0] >> (16 * h)) & 0xffffu, g = (r[th * kW + 4] >> (16 * h)) & 0xffffu;
          ++halves;
          if (e == g) continue;
          ++half_differ;
          const bool e_nan = (e & 0x7fffu) > 0x7c00u, g_nan = (g & 0x7fffu) > 0x7c00u;
          if (e_nan && g_nan) continue;   // (the payload is the host's)
          const bool same_sign = ((e ^ g) & 0x8000u) == 0;
          const uint32_t em = e & 0x7fffu, gm = g & 0x7fffu;
          // one ulp: neighbours on the half grid (0x7bff and the infinity 0x7c00 are neighbours there: the documented overflow edge)
          if (!(!e_nan && !g_nan && same_sign && (em > gm ? em - gm : gm - em) == 1 && em != 0x7c00u))
            throw vtest::Failure("HFMA2 of " + std::to_string(a[0]) + ", " + std::to_string(b[0]) + ", " + std::to_string(c[0]) + ": turbo half " +
                                 std::to_string(g) + ", exact " + std::to_string(e));
        }
      }
    });
  }
  unsetenv("VGPU_THREADS");
  std::printf("  MUFU: %zu values, %zu differ from simple; FCHK: %zu fast, %zu slow; HFMA2: %zu halves, %zu differ\n", mufu_values, mufu_differ, fast, slow,
              halves, half_differ);
}

// The gate: Exact by default, Host for VGPU_MUFU_EXACT=0, Turbo only under --mode turbo (VGPU_ENTERPRISE_MODE=turbo) with the kernels installed and the variable unset;
// enabled() stays true in Turbo (every executor path without a kernel keeps the model).
VTEST(turbo_sfu_gate) {
  (void)g_env;
  const bool installed = mu::turbo_kernels().load();
  mu::refresh("0");
  VCHECK(mu::mode() == mu::Mode::Host);
  VCHECK(!mu::enabled() && !mu::turbo());
  mu::refresh("1");
  VCHECK(mu::mode() == mu::Mode::Exact);
  VCHECK(mu::enabled() && !mu::turbo());
  mu::refresh(nullptr);
  VCHECK(mu::enabled());
  VCHECK_EQ(mu::turbo(), installed);
  VCHECK(mu::mode() == (installed ? mu::Mode::Turbo : mu::Mode::Exact));
  // With the kernels installed (as the other tests of this file did) the third value is there.
  for (const Target& t : targets()) {
    if (!t.available) continue;
    (void)table_for(t);
    mu::refresh(nullptr);
    VCHECK(mu::turbo() && mu::enabled());
    mu::refresh("1");
    VCHECK(!mu::turbo() && mu::enabled());
    break;
  }
  mu::refresh(nullptr);
}

VTEST_MAIN
