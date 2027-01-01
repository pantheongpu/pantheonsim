// tools/turbo-error: how wrong is CPU turbo (docs/turbo-cpu.md, "Verification"). A case runs one turbo kernel against a reference on generated
// inputs and feeds every (input, reference, result) triple to an Acc, which keeps the worst error and the class mismatches; the harness holds
// the result to the case's declared Bound at every dispatch level the CPU has and exits non-zero when one is exceeded.
//
// A workstream adds tools/turbo-error/cases_<name>.cpp (picked up by the CMake glob) with one registration per kernel:
//
//   static void rcp(turbo_error::Acc& a, const turbo_error::Target& t) {
//     if (!t.caps.avx512f) return a.skip("needs AVX-512");
//     for (const auto& s : turbo_error::gen::all_f32(100000, 1)) { ...run t.turbo and t.exact...; a.add_f32(s.v, ref, got); }
//   }
//   static turbo_error::Register r{"sfu.rcp", turbo_error::Fmt::F32, {.max_ulp = 4}, rcp};
//
// A case that only runs on some CPUs says so with skip(); a skipped case is reported, never counted as a pass.
#pragma once

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "vgpu/simd/simd.hpp"
#include "vgpu/simd/turbo.hpp"

namespace turbo_error {

// The format a result is in: it fixes the spacing of numbers (the ulp) and where subnormals start.
enum class Fmt { F32, F16, BF16, F64 };

// What a kernel may cost in accuracy. A sample passes when its class is right and it is within the bound; zero is the bound of a kernel that
// must be bit-exact.
struct Bound {
  double max_ulp = 0;                   // in units of the last place of the reference (in the result's format)
  double max_rel = INFINITY;            // |got - ref| / |ref|, in addition to max_ulp
  double abs_floor = 0;                 // an absolute error this small always passes (sin and cos near a zero crossing, sums that cancel)
  bool allow_flush = false;             // a result may be zero where the reference is subnormal (turbo may flush subnormals)
  bool check_zero_sign = false;         // -0 against +0 is an error (it is only counted otherwise)
};

// The state of the dispatch level a case runs at.
struct Target {
  vgpu::simd::turbo::CpuLevel level;
  vgpu::simd::turbo::Caps caps;         // the hardware limited to this level: what a kernel may assume
  const vgpu::simd::Kernels* exact;     // the exact table of this level (the engine as simple mode runs it)
  vgpu::simd::Kernels turbo;            // make_turbo(*exact, caps): the table turbo mode runs
};

// Class of a number: turbo may change the last bits, never the class.
enum class Cls { Finite, Zero, PosInf, NegInf, Nan };
Cls classify(double v);

class Acc {
 public:
  Acc(Fmt fmt, const Bound& b) : fmt_(fmt), b_(b) {}
  // One result. `in` is only what a failure prints (the first operand). ref and got are exact values in `double`.
  void add(double in, double ref, double got);
  void add_f32(float in, float ref, float got) { add(in, ref, got); }
  void add_f16(float in, uint16_t ref_bits, uint16_t got_bits);     // binary16 bit patterns
  void add_bf16(float in, uint16_t ref_bits, uint16_t got_bits);    // bfloat16 bit patterns
  void skip(const char* why) { skipped_ = true; why_ = why; }

  bool skipped() const { return skipped_; }
  const std::string& why() const { return why_; }
  uint64_t samples() const { return n_; }
  uint64_t failures() const { return fails_; }
  uint64_t class_mismatches() const { return cls_bad_; }
  uint64_t zero_sign_flips() const { return zsign_; }
  double worst_ulp() const { return worst_ulp_; }                 // over every finite sample, also those the absolute floor excuses
  double worst_ulp_beyond_floor() const { return worst_held_; }   // over the samples whose error is above the absolute floor: what max_ulp holds
  double worst_rel() const { return worst_rel_; }
  double worst_abs() const { return worst_abs_; }
  const Bound& bound() const { return b_; }
  const std::vector<std::string>& examples() const { return examples_; }   // the first few failing samples, ready to print
  std::string worst_ulp_at() const { return at_ulp_; }

 private:
  Fmt fmt_;
  Bound b_;
  bool skipped_ = false;
  std::string why_, at_ulp_;
  uint64_t n_ = 0, fails_ = 0, cls_bad_ = 0, zsign_ = 0;
  double worst_ulp_ = 0, worst_held_ = 0, worst_rel_ = 0, worst_abs_ = 0;
  std::vector<std::string> examples_;
};

using CaseFn = void (*)(Acc&, const Target&);
struct Case {
  const char* name;
  Fmt fmt;
  Bound bound;
  CaseFn run;
};
void register_case(const Case& c);
// A namespace-scope `static Register r{...}` in a cases_*.cpp registers its case before main runs.
struct Register {
  Register(const char* name, Fmt fmt, const Bound& bound, CaseFn run) { register_case(Case{name, fmt, bound, run}); }
};

// Value of the last place of a number of this format (the gap to the next one up), for a finite x.
double ulp_of(double x, Fmt f);

// Generators for the special-value classes the plan lists. Deterministic for a given seed.
namespace gen {
struct Sample {
  float v;
  const char* cls;   // "+0", "-0", "denormal", "inf", "nan", "pow2", "extreme", "trig", "tie_f16", "tie_bf16", "overflow", "random"
};
std::vector<Sample> special_f32();                        // every class below, a few dozen to a few thousand values each
std::vector<Sample> zeros();                              // +0 and -0
std::vector<Sample> denormals();                          // smallest, largest, and a spread of binary32 subnormals, both signs
std::vector<Sample> infinities_and_nans();                // +inf, -inf, quiet and signalling NaNs with different payloads and signs
std::vector<Sample> near_powers_of_two();                 // 2^k and its neighbours (+-1, 2 ulp) for every k, both signs
std::vector<Sample> extreme_exponents();                  // smallest and largest normals, 2^-126..2^127 and their neighbours
std::vector<Sample> large_trig_args();                    // from 1e2 to FLT_MAX, multiples and near-multiples of pi/2, both signs
std::vector<Sample> f16_ties();                           // exactly halfway between two binary16 numbers (normal and subnormal range, both parities)
std::vector<Sample> bf16_ties();                          // exactly halfway between two bfloat16 numbers, including the one below overflow
std::vector<Sample> overflow_edges();                     // around the largest finite binary16 and bfloat16, and the first value that rounds to infinity
std::vector<Sample> random_f32(size_t n, uint64_t seed, int exp_lo = -126, int exp_hi = 127);   // log-uniform magnitude, random sign
std::vector<Sample> all_f32(size_t n_random, uint64_t seed);   // special_f32() followed by random_f32(n_random)
}  // namespace gen

}  // namespace turbo_error
