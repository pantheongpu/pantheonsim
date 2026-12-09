// The test vectors of Hawkeye (Badash, Boneh, Komargodski, Srivastava, "Hawkeye: Reproducing GPU-Level Non-Determinism", MLSys 2026,
// arXiv 2603.20421 v2, CC BY 4.0; code github.com/badasherez/gpu-simulator, MIT, not copied) against the simulator's tensor-core sum
// (include/vgpu/exec/tc_ampere.hpp). Every input and every expected result below is the paper's own (section and algorithm named on each
// line), run as a 16-term f16 or bf16 dot product with an f32 accumulator, the vector in one row of A and one column of B.
//
// Class of each line, as in docs/numerics/hawkeye-taming.md: the paper ran these on an A100 (Ampere) and an H100 (Hopper) of its own, we
// did not, so a result the paper prints is `documented` (published by others, no card of ours has printed it); a result the paper does not
// print but that follows from a rule it states (Hopper's 16-product single stage, 25-bit significand, floor -133) is `inferred`.
// The test fails if a vector carries any other class, so a result cannot be added without saying what it rests on.
//
// No card was run for this file, and no recorded vector of ours is in it: nothing here is `measured`.
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <utility>
#include <string>
#include <vector>

#include "vgpu/exec/tc_ampere.hpp"
#include "vtest.hpp"

using namespace vgpu::exec;

namespace {

uint32_t bits(float x) { return std::bit_cast<uint32_t>(x); }
float p2(int e) { return std::ldexp(1.0f, e); }

enum class Arch { Ampere, Hopper };

// D = C + sum a[k] b[k] for K = 16 (a short vector is padded with zeros), as one wmma row: Ampere is two chunks of 8, Hopper one of 16.
float dot(Arch arch, bool wide, std::vector<float> a, std::vector<float> b, float c = 0.0f) {
  a.resize(16, 0.0f);
  b.resize(16, 0.0f);
  float d = 0.0f;
  tc86::mma(arch == Arch::Ampere ? tc86::kAmpereRule : tc86::kHopperRule, false, 1, 1, 16, wide ? tc86::kEminWide : tc86::kEminF16, false, a.data(), 16,
            b.data(), 1, &c, 1, &d, 1);
  return d;
}

struct Case {
  const char* where;    // section / algorithm of the paper
  const char* cls;      // documented | inferred (measured and unknown are not used here)
  Arch arch;
  bool wide;            // bf16 operands (exponent floor -126) instead of f16
  std::vector<float> a, b;
  float c;
  uint32_t want;        // bits of the f32 result
};

void run(const std::vector<Case>& cases) {
  for (const Case& k : cases) {
    const std::string cls = k.cls;
    VCHECK(cls == "documented" || cls == "inferred" || cls == "measured" || cls == "unknown");
    VCHECK(cls != "measured");   // no card of ours ran any of these
    const uint32_t got = bits(dot(k.arch, k.wide, k.a, k.b, k.c));
    if (got != k.want) {
      char buf[200];
      std::snprintf(buf, sizeof buf, "%s (%s, %s): got 0x%08x, wanted 0x%08x", k.where, k.cls, k.arch == Arch::Ampere ? "Ampere" : "Hopper", got, k.want);
      throw vtest::Failure(buf);
    }
  }
}

}  // namespace

// Algorithm 3 (section 5.1): an f16 product keeps all its bits, even past the f16 range: 2047 * 2047 = 4190209.
VTEST(a_product_is_exact) {
  run({{"Alg 3, section 5.1", "documented", Arch::Ampere, false, {2047.0f}, {2047.0f}, 0.0f, bits(4190209.0f)},
       {"Alg 3, same on Hopper", "inferred", Arch::Hopper, false, {2047.0f}, {2047.0f}, 0.0f, bits(4190209.0f)}});
}

// Algorithms 4 and 13/14 (section 5.2, Figure 1) and section 6 (Figure 2): on Ampere the accumulator and products 1-8 are one group, whose
// result is added to products 9-16 (a pyramid of two stages); on Hopper the accumulator and all 16 products are one group. A group is
// "neutral" when large terms that cancel inside it swallow a small one: +2^20 and -2^20 (products 1 and 2, as 2^10 * +-2^10) with 2^-20
// (2^-10 * 2^-10) in a product or in C. The small term is lost inside the first group and kept outside it.
VTEST(the_accumulation_graph) {
  const auto L = [](int small_at) {
    std::vector<float> a(16, 0.0f), b(16, 0.0f);
    a[0] = 1024.0f, b[0] = 1024.0f;
    a[1] = 1024.0f, b[1] = -1024.0f;
    if (small_at) a[small_at - 1] = p2(-10), b[small_at - 1] = p2(-10);
    return std::make_pair(a, b);
  };
  const auto small = bits(p2(-20));
  std::vector<Case> cases;
  for (int at : {3, 8})   // inside the first group on both
    for (Arch ar : {Arch::Ampere, Arch::Hopper}) {
      auto [a, b] = L(at);
      cases.push_back({"Alg 4 / Fig 1: small term in products 3..8", ar == Arch::Ampere ? "documented" : "inferred", ar, false, a, b, 0.0f, 0u});
    }
  for (int at : {9, 16}) {   // the second group on Ampere only
    auto [a, b] = L(at);
    cases.push_back({"Alg 4 / Fig 1: small term in products 9..16, Ampere keeps it", "documented", Arch::Ampere, false, a, b, 0.0f, small});
    cases.push_back({"Fig 2: the same on Hopper, one group of 16, loses it", "documented", Arch::Hopper, false, a, b, 0.0f, 0u});
  }
  {
    auto [a, b] = L(0);
    for (Arch ar : {Arch::Ampere, Arch::Hopper})   // C joins the first group on both
      cases.push_back({"Alg 4: the accumulator is in the first group", "documented", ar, false, a, b, p2(-20), 0u});
  }
  run(cases);
}

// Algorithm 5 (section 5.3): with products +1 and -1 and a third term 2^-c, the smallest c that is lost reveals the significand: Ampere
// keeps 2^-24 and loses 2^-25 ("c = 24, a 24-bit significand"); Hopper "utilizes 25 bits" (section 6): 2^-25 is kept, 2^-26 lost.
VTEST(the_internal_significand) {
  std::vector<Case> cases;
  for (int c = 1; c <= 26; ++c) {
    const std::vector<float> a = {1.0f, 1.0f, p2(static_cast<int>(std::ceil(-c / 2.0)))}, b = {1.0f, -1.0f, p2(static_cast<int>(std::floor(-c / 2.0)))};
    cases.push_back({"Alg 5, section 5.3", "documented", Arch::Ampere, false, a, b, 0.0f, c <= 24 ? bits(p2(-c)) : 0u});
    cases.push_back({"Alg 5, section 6 (25 bits)", "documented", Arch::Hopper, false, a, b, 0.0f, c <= 25 ? bits(p2(-c)) : 0u});
  }
  run(cases);
}

// Algorithm 6 (section 5.4): the alignment shift truncates. Products +1, -1, then a third product, on Ampere.
VTEST(the_alignment_truncates) {
  const float h = p2(-12), q = p2(-13);
  const std::vector<float> a1 = {1.0f, 1.0f, q}, b1 = {1.0f, -1.0f, h};      // test 1: 2^-25
  const std::vector<float> a2 = {1.0f, 1.0f, -q}, b2 = {1.0f, -1.0f, h};     // test 2: -2^-25
  const std::vector<float> a3 = {1.0f, 1.0f, h + q}, b3 = {1.0f, -1.0f, h};  // test 3: 2^-24 + 2^-25
  const std::vector<float> a4 = {1.0f, 1.0f, q}, b4 = {1.0f, -1.0f, h + q};  // test 4: 2^-25 + 2^-26
  run({{"Alg 6 test 1: 0", "documented", Arch::Ampere, false, a1, b1, 0.0f, 0u},
       {"Alg 6 test 2: 0 (not toward -inf)", "documented", Arch::Ampere, false, a2, b2, 0.0f, 0u},
       {"Alg 6 test 3: 2^-24 (not to nearest even)", "documented", Arch::Ampere, false, a3, b3, 0.0f, bits(p2(-24))},
       {"Alg 6 test 4: 0 (truncation)", "documented", Arch::Ampere, false, a4, b4, 0.0f, 0u}});
}

// Algorithm 7 (section 5.5): products 2.25 and -2.25 cancel and a third product 2^-24 survives: the products are not renormalised before
// the alignment. (The paper gives Ampere's result; Hopper's follows from its 25 bits, which only keep more.)
VTEST(products_are_not_normalised) {
  const std::vector<float> a = {1.5f, 1.5f, p2(-12)}, b = {1.5f, -1.5f, p2(-12)};
  run({{"Alg 7, section 5.5", "documented", Arch::Ampere, false, a, b, 0.0f, bits(p2(-24))},
       {"Alg 7 on Hopper", "inferred", Arch::Hopper, false, a, b, 0.0f, bits(p2(-24))}});
}

// Algorithm 9 (section 5.7): the final f32 is truncated. (1.5 * 2^12)^2 = 2.25 * 2^24 = 37748736, whose f32 spacing is 4: adding 3 leaves it,
// adding -1 gives 37748732. The paper prints this second result as "2.25 * 2^24 - 5", which no f32 is (37748731 is not a multiple of 4):
// docs/numerics/hawkeye-taming.md lists it as a conflict with the paper's text, not with its method; the truncation it reports is what we have.
VTEST(the_final_result_is_truncated) {
  const float x = 1.5f * 4096.0f;
  run({{"Alg 9 test 1, section 5.7", "documented", Arch::Ampere, false, {x, 3.0f}, {x, 1.0f}, 0.0f, bits(37748736.0f)},
       {"Alg 9 test 2, section 5.7 (the paper's '-5' is not an f32)", "inferred", Arch::Ampere, false, {x, 1.0f}, {x, -1.0f}, 0.0f, bits(37748732.0f)},
       {"Alg 9 on Hopper, test 1", "inferred", Arch::Hopper, false, {x, 3.0f}, {x, 1.0f}, 0.0f, bits(37748736.0f)},
       {"Alg 9 on Hopper, test 2", "inferred", Arch::Hopper, false, {x, 1.0f}, {x, -1.0f}, 0.0f, bits(37748732.0f)}});
}

// Algorithm 10 (section 7.1), bf16: the sum may leave the f32 range inside the unit and come back: 2^128 - 2^128 + 2^127 = 2^127. A final value
// out of range is an infinity: 2^128 (product 1) and -2^254 (product 9). On Ampere these two products are in different stages, so the first
// stage's f32 is already +inf (2^128 is past the largest f32) and the paper's "inf" is +inf; on Hopper one group holds both and the sum is
// -2^254 + 2^128, a negative infinity. (The Hopper line follows from the Hopper rule; the paper does not print it.)
VTEST(extended_range_and_overflow) {
  const float big = p2(127), inf = std::numeric_limits<float>::infinity();
  std::vector<float> a(16, 0.0f), b(16, 0.0f);
  a[0] = big, b[0] = 2.0f, a[8] = big, b[8] = -big;
  run({{"Alg 10 test 1, section 7.1", "documented", Arch::Ampere, true, {big, big, big}, {2.0f, -2.0f, 1.0f}, 0.0f, bits(big)},
       {"Alg 10 test 1 on Hopper", "inferred", Arch::Hopper, true, {big, big, big}, {2.0f, -2.0f, 1.0f}, 0.0f, bits(big)},
       {"Alg 10 test 2, section 7.1: inf", "documented", Arch::Ampere, true, a, b, 0.0f, bits(inf)},
       {"Alg 10 test 2 on Hopper: -inf", "inferred", Arch::Hopper, true, a, b, 0.0f, bits(-inf)}});
}

// Section 7.2 and Algorithm 11 (bf16): the smallest product that still changes the result is 2^-156 on Ampere ("the maximum exponent and
// -132"; Hopper -133, so 2^-158). The paper's check: products 2^-148 (2^-74 * 2^-74) and -2^-156: the result is 2^-149; with -2^-157 it
// is 2^-148. Hopper's two lines are the same with 2^-158 and 2^-159.
VTEST(the_smallest_contribution) {
  const float t = p2(-74);
  run({{"section 7.2, -2^-156", "documented", Arch::Ampere, true, {t, t}, {t, -p2(-82)}, 0.0f, bits(p2(-149))},
       {"section 7.2, -2^-157", "documented", Arch::Ampere, true, {t, t}, {t, -p2(-83)}, 0.0f, bits(p2(-148))},
       {"section 7.2, Hopper floor -133: -2^-158", "inferred", Arch::Hopper, true, {t, t}, {t, -p2(-84)}, 0.0f, bits(p2(-149))},
       {"section 7.2, Hopper floor -133: -2^-159", "inferred", Arch::Hopper, true, {t, t}, {t, -p2(-85)}, 0.0f, bits(p2(-148))}});
}

VTEST_MAIN
