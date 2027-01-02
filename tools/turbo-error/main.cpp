// tools/turbo-error: runs every registered case (turbo_error.hpp) at the CPU-turbo dispatch levels this CPU has, prints the worst error of each
// against its declared bound, and exits 1 when a bound is exceeded. Usage:
//   turbo_error [--force-level avx2|avx512|bf16|all] [--case <substring>] [--list] [--verbose] [--self-test]
// Without --force-level it runs the level turbo itself would pick here (the hardware, lowered by VGPU_TURBO_CPU_LEVEL). `--force-level all` runs
// every level up to what the hardware has, each with the table turbo builds for exactly that level.
#include <algorithm>
#include <cfloat>
#include <cstdio>
#include <cstring>
#include <exception>

#include "turbo_error.hpp"
#include "vgpu/simd/fp16.hpp"

namespace turbo_error {
namespace {

std::vector<Case>& registry() {
  static std::vector<Case> r;
  return r;
}

int g_failed_checks = 0;
void check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "self-test FAILED: %s\n", what);
    ++g_failed_checks;
  }
}

// The harness's own checks: the metrics catch what they must, the generators make what they claim, the level logic only lowers.
int self_test() {
  using namespace vgpu::simd;
  const Bound zero;   // bit-exact
  { Acc a(Fmt::F32, zero); a.add(1, 1.0, 1.0); check(a.failures() == 0 && a.samples() == 1, "equal values pass at bound 0"); }
  { Acc a(Fmt::F32, zero); a.add(1, 1.0, std::nextafter(1.0f, 2.0f)); check(a.failures() == 1 && a.worst_ulp() == 1.0, "one ulp fails at bound 0 and measures 1"); }
  { Acc a(Fmt::F32, {.max_ulp = 1}); a.add(1, 1.0, std::nextafter(1.0f, 2.0f)); check(a.failures() == 0, "one ulp passes at bound 1"); }
  { Acc a(Fmt::F32, {.max_ulp = 1}); a.add(1, 1.0, 1.0 + 3 * 1.1920928955078125e-7); check(a.failures() == 1, "three ulp fails at bound 1"); }
  { Acc a(Fmt::F32, {.max_ulp = 100}); a.add(1, 0.0, 1.0f); check(a.class_mismatches() == 1 && a.failures() == 1, "zero became non-zero is a class error"); }
  { Acc a(Fmt::F32, {.max_ulp = 100}); a.add(1, 1.0, NAN); check(a.class_mismatches() == 1, "finite became NaN is a class error"); }
  { Acc a(Fmt::F32, {.max_ulp = 100}); a.add(1, NAN, NAN); check(a.failures() == 0, "NaN stays NaN"); }
  { Acc a(Fmt::F32, {.max_ulp = 100}); a.add(1, INFINITY, -INFINITY); check(a.class_mismatches() == 1, "the sign of an infinity is class");  }
  { Acc a(Fmt::F32, {.max_ulp = 100}); a.add(1, 1e-40, 0.0); check(a.class_mismatches() == 1, "flush to zero is a class error by default"); }
  { Acc a(Fmt::F32, {.max_ulp = 100, .allow_flush = true}); a.add(1, 1e-40, 0.0); a.add(1, 1.0, 0.0); check(a.failures() == 1, "flush allowed only for subnormals"); }
  { Acc a(Fmt::F32, {.max_ulp = 0}); a.add(1, 0.0, -0.0); check(a.failures() == 0 && a.zero_sign_flips() == 1, "-0 against +0 is counted, not failed"); }
  { Acc a(Fmt::F32, {.max_ulp = 0, .check_zero_sign = true}); a.add(1, 0.0, -0.0); check(a.failures() == 1, "-0 against +0 fails when asked"); }
  { Acc a(Fmt::F32, {.max_ulp = 0, .abs_floor = 1e-6}); a.add(1, 1e-9, 2e-9); check(a.failures() == 0, "the absolute floor excuses a small error");
    check(a.worst_ulp() > 0 && a.worst_ulp_beyond_floor() == 0 && a.worst_abs() > 0, "an excused error is not in the ulp the bound holds, and is in the absolute one"); }
  { Acc a(Fmt::F32, {.max_ulp = 100, .max_rel = 1e-6}); a.add(1, 1.0, 1.0 + 1e-5); check(a.failures() == 1, "relative bound applies"); }
  { Acc a(Fmt::F16, zero); a.add_f16(1, 0x3C00, 0x3C01); check(a.failures() == 1 && a.worst_ulp() == 1.0, "ulp is in the result format (f16)"); }
  { Acc a(Fmt::BF16, zero); a.add_bf16(1, 0x3F80, 0x3F81); check(a.failures() == 1 && a.worst_ulp() == 1.0, "ulp is in the result format (bf16)"); }
  check(ulp_of(1.0, Fmt::F32) == std::ldexp(1.0, -23) && ulp_of(0.0, Fmt::F32) == std::ldexp(1.0, -149) && ulp_of(1.0, Fmt::F16) == std::ldexp(1.0, -10) &&
            ulp_of(1e-7, Fmt::F16) == std::ldexp(1.0, -24) && ulp_of(1.0, Fmt::BF16) == std::ldexp(1.0, -7), "ulp_of");

  // Generators: every class is there, the ties are ties, the overflow edges overflow.
  for (const char* cls : {"+0", "-0", "denormal", "inf", "nan", "pow2", "extreme", "trig", "tie_f16", "tie_bf16", "overflow"}) {
    bool found = false;
    for (const auto& s : gen::special_f32()) found |= std::strcmp(s.cls, cls) == 0;
    check(found, cls);
  }
  for (const auto& s : gen::special_f32()) {
    if (std::strcmp(s.cls, "denormal") == 0) check(s.v != 0 && std::fabs(s.v) < FLT_MIN, "denormal samples are subnormal");
    if (std::strcmp(s.cls, "nan") == 0) check(std::isnan(s.v), "nan samples are NaN");
    if (std::strcmp(s.cls, "tie_f16") == 0) {
      const float back = f16_to_f32(f32_to_f16_bits(s.v));
      if (std::isfinite(back)) check(std::fabs(static_cast<double>(s.v) - back) == ulp_of(s.v, Fmt::F16) / 2, "an f16 tie is half an ulp from the rounded value");
    }
    if (std::strcmp(s.cls, "tie_bf16") == 0) {
      const float back = bf16_to_f32(f32_to_bf16_bits(s.v));
      if (std::isfinite(back)) check(std::fabs(static_cast<double>(s.v) - back) == ulp_of(s.v, Fmt::BF16) / 2, "a bf16 tie is half an ulp from the rounded value");
    }
  }
  check(gen::random_f32(1000, 3).size() == 1000 && gen::random_f32(1000, 3)[999].v == gen::random_f32(1000, 3)[999].v, "random is deterministic");

  // Levels only lower.
  using namespace vgpu::simd::turbo;
  Caps all;
  all.fma = all.f16c = all.avx2 = all.avx512f = all.avx512bw = all.avx512vl = all.avx512dq = all.avx512bf16 = all.avx512vnni = all.avx512fp16 = true;
  check(cpu_level_of(all) == CpuLevel::Bf16 && cpu_level_of(limit(all, CpuLevel::Bf16)) == CpuLevel::Bf16 && cpu_level_of(limit(all, CpuLevel::Avx512)) == CpuLevel::Avx512 &&
            cpu_level_of(limit(all, CpuLevel::Avx2)) == CpuLevel::Avx2, "limit() lowers the level exactly");
  { const Caps c = limit(all, CpuLevel::Avx2); check(c.avx2 && c.fma && c.f16c && !c.avx512f && !c.avx512bf16 && !c.avx512fp16, "avx2 keeps AVX2 and clears the rest"); }
  { const Caps hw = detect_hardware(); const Caps lim = limit(hw, CpuLevel::Avx2);
    check(cpu_level_of(limit(lim, CpuLevel::Bf16)) == CpuLevel::Avx2, "limit() never raises"); }
  { CpuLevel l; check(parse_level("bf16", l) && l == CpuLevel::Bf16 && !parse_level("amx", l) && !parse_level("avx3", l) && !parse_level(nullptr, l), "parse_level"); }
  { const Caps& d = detect(); const Caps& h = detect_hardware();
    check(cpu_level_of(d) <= cpu_level_of(h) && (!d.avx512f || h.avx512f) && (!d.avx512fp16 || h.avx512fp16), "detect() is never above the hardware"); }
  if (g_failed_checks == 0) std::puts("turbo_error self-test: ok");
  return g_failed_checks == 0 ? 0 : 1;
}

struct Row {
  const Case* c;
  vgpu::simd::turbo::CpuLevel level;
  Acc acc;
  bool crashed = false;
  std::string what;
  Row(const Case* cs, vgpu::simd::turbo::CpuLevel l) : c(cs), level(l), acc(cs->fmt, cs->bound) {}
};

const char* status(const Row& r) {
  if (r.crashed) return "ERROR";
  if (r.acc.skipped()) return "SKIP";
  return r.acc.failures() ? "FAIL" : r.acc.samples() == 0 ? "EMPTY" : "pass";
}

}  // namespace

void register_case(const Case& c) { registry().push_back(c); }

}  // namespace turbo_error

int main(int argc, char** argv) {
  using namespace turbo_error;
  using namespace vgpu::simd::turbo;
  std::string only, force;
  bool list = false, verbose = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--self-test") return self_test();
    else if (a == "--list") list = true;
    else if (a == "--verbose") verbose = true;
    else if (a == "--case" && i + 1 < argc) only = argv[++i];
    else if (a == "--force-level" && i + 1 < argc) force = argv[++i];
    else {
      std::fprintf(stderr, "usage: turbo_error [--force-level avx2|avx512|bf16|all] [--case <substring>] [--list] [--verbose] [--self-test]\n");
      return 2;
    }
  }
  std::vector<Case> cases = registry();
  std::sort(cases.begin(), cases.end(), [](const Case& a, const Case& b) { return std::strcmp(a.name, b.name) < 0; });
  if (!only.empty()) cases.erase(std::remove_if(cases.begin(), cases.end(), [&](const Case& c) { return !std::strstr(c.name, only.c_str()); }), cases.end());
  if (list) {
    for (const Case& c : cases) std::puts(c.name);
    return 0;
  }

  const Caps hw = detect_hardware();
  if (!(hw.avx2 && hw.fma && hw.f16c)) {
    std::puts("turbo_error: this CPU has no AVX2 + FMA + F16C, so CPU turbo has no kernels here; nothing to check");
    return 0;
  }
  std::vector<CpuLevel> levels;
  if (force.empty()) levels.push_back(cpu_level_of(detect()));
  else if (force == "all") {
    for (CpuLevel l : {CpuLevel::Avx2, CpuLevel::Avx512, CpuLevel::Bf16})
      if (l <= cpu_level_of(hw)) levels.push_back(l);
  } else {
    CpuLevel l;
    if (!parse_level(force.c_str(), l)) {
      std::fprintf(stderr, "turbo_error: unknown level '%s'\n", force.c_str());
      return 2;
    }
    if (l > cpu_level_of(hw)) {
      std::printf("turbo_error: this CPU's highest level is %s, not %s; nothing to run\n", cpu_level_name(cpu_level_of(hw)), force.c_str());
      return 0;
    }
    levels.push_back(l);
  }

  std::vector<Row> rows;
  rows.reserve(cases.size() * levels.size());
  for (CpuLevel level : levels) {
    Target t{level, limit(hw, level), nullptr, {}};
    t.exact = &vgpu::simd::kernels_for(level >= CpuLevel::Avx512 && vgpu::simd::supported(vgpu::simd::Level::Avx512) ? vgpu::simd::Level::Avx512
                                                                                                                     : vgpu::simd::Level::Avx2);
    t.turbo = make_turbo(*t.exact, t.caps);
    for (const Case& c : cases) {
      rows.emplace_back(&c, level);
      Row& r = rows.back();
      try {
        c.run(r.acc, t);
      } catch (const std::exception& e) {
        r.crashed = true;
        r.what = e.what();
      }
    }
  }

  // "worst ulp" is the number the bound holds: the worst over the samples whose error is above the case's absolute floor (all of them when it has none).
  // "worst abs" is over every sample, so for a case with a floor it shows how large the errors under the floor are.
  std::printf("%-30s %-7s %10s %12s %9s %12s %12s %6s  %s\n", "case", "level", "samples", "worst ulp", "bound", "worst abs", "worst rel", "class", "status");
  bool bad = false;
  for (const Row& r : rows) {
    const std::string st = status(r);
    bad |= st == "FAIL" || st == "ERROR" || st == "EMPTY";
    std::printf("%-30s %-7s %10llu %12.4g %9.4g %12.4g %12.4g %6llu  %s%s%s\n", r.c->name, cpu_level_name(r.level), static_cast<unsigned long long>(r.acc.samples()),
                r.acc.worst_ulp_beyond_floor(), r.c->bound.max_ulp, r.acc.worst_abs(), r.acc.worst_rel(), static_cast<unsigned long long>(r.acc.class_mismatches()), st.c_str(),
                r.acc.skipped() ? (" (" + r.acc.why() + ")").c_str() : "", r.crashed ? (" (" + r.what + ")").c_str() : "");
  }
  for (const Row& r : rows) {
    if (!r.acc.failures() && !(verbose && r.acc.samples())) continue;
    std::printf("\n%s at %s: %llu of %llu samples outside the bound; worst ulp at %s; zero-sign flips %llu\n", r.c->name, cpu_level_name(r.level),
                static_cast<unsigned long long>(r.acc.failures()), static_cast<unsigned long long>(r.acc.samples()), r.acc.worst_ulp_at().c_str(),
                static_cast<unsigned long long>(r.acc.zero_sign_flips()));
    for (const std::string& e : r.acc.examples()) std::printf("  %s\n", e.c_str());
  }
  std::printf("\n%zu case runs at %zu level(s): %s\n", rows.size(), levels.size(), bad ? "BOUND EXCEEDED (or a case produced no samples)" : "all within bounds");
  return bad ? 1 : 0;
}
