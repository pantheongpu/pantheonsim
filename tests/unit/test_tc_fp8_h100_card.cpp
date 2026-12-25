// The e4m3 / e5m2 sum of wgmma on a Hopper device (include/vgpu/exec/tc_fp8.hpp, kHopperWgmmaFp8Rule), held to 10,000 vectors recorded on an H100 80GB HBM3 of ours
// on 2026-12-15 (Lambda, driver 570.148.08, nvcc 13.0.88; tools/tcpapers/fp8-card-run.sh; nvidia/tests/data/tcpapers/fp8-card/h100.wgmma.{e4m3,e5m2}.fp32.txt.gz).
// Until now the rule stood on vectors that others recorded (Khattak and Mikaitis, class `inferred`); these are our own, from inputs of tools/tcpapers/fp8_gen_inputs.py
// (--zero-c: wide exponents, one or two binades, cancellation, extremes), a zero accumulator, wgmma m64n8k32.
//   * the_card_vectors: every vector of both files through the rule, bit for bit (a NaN matches a NaN; a result that differs from the card's only in the sign of a zero is
//     counted apart and reported, and fails the test as well, so a sign-of-zero gap cannot hide in the total).
//   * the_neighbours_fail: a grid bit more or less, chunks of 16 and a 22-bit result each miss vectors of these files.
// Framework-free (vtest only). It reads the .gz files with `gzip -dc` (POSIX popen), as test_tc_fp8_sm120 does.
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

#include "vgpu/exec/tc_fp8.hpp"
#include "vgpu/registry.hpp"
#include "vtest.hpp"

using namespace vgpu;
using namespace vgpu::exec::tc86;

namespace {

struct Vec {
  float a[32], b[32], c, d;
};

std::vector<Vec> read_gz(const std::string& file) {
  const std::string path = std::string(VGPU_SOURCE_DIR) + "/nvidia/tests/data/tcpapers/fp8-card/" + file;
  FILE* p = popen(("gzip -dc '" + path + "'").c_str(), "r");
  if (!p) throw vtest::Failure("cannot run gzip for " + file);
  std::string text;
  char buf[65536];
  size_t n;
  while ((n = fread(buf, 1, sizeof buf, p)) > 0) text.append(buf, n);
  if (pclose(p) != 0 || text.empty()) throw vtest::Failure("gzip -dc " + file + " failed or gave nothing");
  std::vector<Vec> out;
  std::istringstream lines(text);
  std::string line;
  while (std::getline(lines, line)) {
    std::istringstream ss(line);
    std::vector<uint32_t> t;
    std::string tok;
    while (ss >> tok) t.push_back(static_cast<uint32_t>(std::stoul(tok, nullptr, 16)));
    if (t.empty()) continue;
    if (t.size() != 66) throw vtest::Failure(file + ": a line has " + std::to_string(t.size()) + " words, not 66");
    Vec v{};
    for (int k = 0; k < 32; ++k) v.a[k] = std::bit_cast<float>(t[k]), v.b[k] = std::bit_cast<float>(t[32 + k]);
    v.c = std::bit_cast<float>(t[64]);
    v.d = std::bit_cast<float>(t[65]);
    out.push_back(v);
  }
  return out;
}


struct Result {
  size_t ok = 0, zero_sign = 0, other = 0;
};

Result reproduced(const Fp8SumRule& r, bool e5m2, const std::vector<Vec>& vs, bool show) {
  const int emin = e5m2 ? kEminE5M2 : kEminE4M3;
  Result res;
  for (const Vec& v : vs) {
    double a[32], b[32];
    for (int k = 0; k < 32; ++k) a[k] = v.a[k], b[k] = v.b[k];
    const float got = static_cast<float>(fp8_dot(r, false, emin, emin, a, 1, b, 1, 32, 0.0));
    if (std::bit_cast<uint32_t>(got) == std::bit_cast<uint32_t>(v.d) || (std::isnan(got) && std::isnan(v.d))) {
      ++res.ok;
    } else if (got == v.d) {
      ++res.zero_sign;
    } else {
      ++res.other;
      if (show && res.other <= 5)
        std::fprintf(stderr, "  vector %zu: expected 0x%08x, got 0x%08x\n", static_cast<size_t>(&v - vs.data()), std::bit_cast<uint32_t>(v.d), std::bit_cast<uint32_t>(got));
    }
  }
  return res;
}

const struct {
  const char* name;
  bool e5m2;
} kFiles[] = {{"h100.wgmma.e4m3.fp32.txt.gz", false}, {"h100.wgmma.e5m2.fp32.txt.gz", true}};

}  // namespace

VTEST(the_card_vectors) {
  for (const auto& f : kFiles) {
    const std::vector<Vec> vs = read_gz(f.name);
    VCHECK_EQ(vs.size(), size_t{5000});
    for (const Vec& v : vs) VCHECK(v.c == 0.0f);   // recorded from a zero accumulator
    const Result r = reproduced(kHopperWgmmaFp8Rule, f.e5m2, vs, true);
    if (r.ok != vs.size())
      throw vtest::Failure(std::string(f.name) + ": the rule reproduces " + std::to_string(r.ok) + " of " + std::to_string(vs.size()) + " (" + std::to_string(r.zero_sign) +
                           " differ only in the sign of a zero, " + std::to_string(r.other) + " otherwise)");
  }
}

VTEST(the_neighbours_fail) {
  const Fp8SumRule& h = kHopperWgmmaFp8Rule;
  VCHECK(h.chunk == 32 && h.grid == 14 && h.out_bits == 13);
  const Fp8SumRule grid15{"grid 15", 32, 15, 13}, grid13{"grid 13", 32, 13, 13}, bits23{"23 bits", 32, 14, 23}, chunk16{"chunks of 16", 16, 14, 13};
  for (const auto& f : kFiles) {
    const std::vector<Vec> vs = read_gz(f.name);
    for (const Fp8SumRule* n : {&grid15, &grid13, &bits23, &chunk16})
      if (reproduced(*n, f.e5m2, vs, false).ok == vs.size()) throw vtest::Failure(std::string(f.name) + ": the neighbour rule " + n->name + " reproduces every vector");
  }
}

VTEST_MAIN
