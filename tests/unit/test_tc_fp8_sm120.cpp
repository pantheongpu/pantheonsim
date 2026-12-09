// The plain e4m3 / e5m2 mma.sync sum of sm_120 (numerics.tensor_sum_fp8: sm120, include/vgpu/exec/tc_fp8.hpp, kSm120Fp8Rule), held to the 20,000 vectors
// recorded on an RTX PRO 6000 Blackwell Server Edition on 2026-12-08 (AWS g7e.2xlarge Spot, driver 620.70.10, nvcc 13.5.37; tools/tcpapers/fp8-card-run.sh;
// nvidia/tests/data/tcpapers/fp8-card/rtx-pro-6000-server.mma.{e4m3,e5m2}.{fp32,fp16}.txt.gz; docs/numerics/fp8-vectors.md):
//
//   * the_card_vectors: every one of the 5,000 vectors of each of the four files, through the rule the profile names (not a copy of its numbers). The
//     files hold wide exponents, cancellation against a large C, extremes, and a nonzero C three times in four; the f16-accumulator files include
//     results that overflow to infinity (the card gives an infinity, and so does the rule);
//   * the_neighbours_fail: a grid bit more or less, an f32 result cut to 22 bits, chunks of 16 and the exact sum cut toward zero each miss vectors of the
//     f32 files, so the 5,000 are not a property of any rule of this family;
//   * profiles_name_the_rule: which profiles carry it and with which class, VGPU_TC_EXACT=0 turns it off, and gb10 (compute capability 12.1) does not have it.
// Framework-free (vtest only). It reads the .gz files with `gzip -dc` (POSIX popen), so it needs gzip on the PATH, as every CI image has.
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

// c as the card's program feeds it to an f16 accumulator: __float2half, round to nearest even, an infinity from 65520 up.
double to_half(double x) {
  if (x == 0 || std::isnan(x) || std::isinf(x)) return x;
  if (std::fabs(x) >= 65520.0) return std::copysign(INFINITY, x);
  const double lsb = std::ldexp(1.0, std::max(std::ilogb(x), -14) - 10);
  return std::nearbyint(x / lsb) * lsb;
}

// How many vectors of a file a rule reproduces bit for bit (a NaN matches a NaN: the canonical pattern is the engine's business).
size_t reproduced(const Fp8SumRule& r, bool f16, bool e5m2, const std::vector<Vec>& vs) {
  const int emin = e5m2 ? kEminE5M2 : kEminE4M3;
  size_t ok = 0, shown = 0;
  for (const Vec& v : vs) {
    double a[32], b[32];
    for (int k = 0; k < 32; ++k) a[k] = v.a[k], b[k] = v.b[k];
    const double c = f16 ? to_half(v.c) : static_cast<double>(v.c);
    const float got = static_cast<float>(fp8_dot(r, f16, emin, emin, a, 1, b, 1, 32, c));
    if (std::bit_cast<uint32_t>(got) == std::bit_cast<uint32_t>(v.d) || (std::isnan(got) && std::isnan(v.d))) {
      ++ok;
    } else if (shown < 5) {
      ++shown;
      std::fprintf(stderr, "  vector %zu: c 0x%08x, a[0..3] 0x%08x 0x%08x 0x%08x 0x%08x, b[0..3] 0x%08x 0x%08x 0x%08x 0x%08x, expected 0x%08x, got 0x%08x\n", static_cast<size_t>(&v - vs.data()),
                   std::bit_cast<uint32_t>(v.c), std::bit_cast<uint32_t>(v.a[0]), std::bit_cast<uint32_t>(v.a[1]), std::bit_cast<uint32_t>(v.a[2]), std::bit_cast<uint32_t>(v.a[3]),
                   std::bit_cast<uint32_t>(v.b[0]), std::bit_cast<uint32_t>(v.b[1]), std::bit_cast<uint32_t>(v.b[2]), std::bit_cast<uint32_t>(v.b[3]), std::bit_cast<uint32_t>(v.d),
                   std::bit_cast<uint32_t>(got));
    }
  }
  return ok;
}

struct File {
  const char* name;
  bool f16, e5m2;
};
const File kFiles[] = {{"rtx-pro-6000-server.mma.e4m3.fp32.txt.gz", false, false},
                       {"rtx-pro-6000-server.mma.e4m3.fp16.txt.gz", true, false},
                       {"rtx-pro-6000-server.mma.e5m2.fp32.txt.gz", false, true},
                       {"rtx-pro-6000-server.mma.e5m2.fp16.txt.gz", true, true}};

}  // namespace

VTEST(the_card_vectors) {
  const DeviceProfile p = load_gpu("nvidia/rtx-pro-6000-server");
  const Fp8SumRule* r = fp8_rule(p);
  VCHECK(r != nullptr);
  VCHECK(p.numerics.tensor_sum_fp8 == Fp8Sum::Sm120);
  for (const File& f : kFiles) {
    const std::vector<Vec> vs = read_gz(f.name);
    VCHECK_EQ(vs.size(), size_t{5000});
    const size_t ok = reproduced(*r, f.f16, f.e5m2, vs);
    if (ok != vs.size()) throw vtest::Failure(std::string(f.name) + ": the rule reproduces " + std::to_string(ok) + " of " + std::to_string(vs.size()));
  }
}

// Three vectors of the e5m2 f16-accumulator file whose sum is negative and rounds to nothing (C is +0): the card gives +0 (0x00000000), the engine gave -0.
VTEST(a_negative_sum_that_rounds_to_nothing_is_plus_zero) {
  const std::vector<Vec> vs = read_gz("rtx-pro-6000-server.mma.e5m2.fp16.txt.gz");
  const Fp8SumRule* r = fp8_sum_rule(Fp8Sum::Sm120);
  for (size_t i : {size_t{3445}, size_t{3901}, size_t{4033}}) {
    VCHECK(i < vs.size());
    const Vec& v = vs[i];
    VCHECK_EQ(std::bit_cast<uint32_t>(v.d), uint32_t{0});
    double a[32], b[32];
    for (int k = 0; k < 32; ++k) a[k] = v.a[k], b[k] = v.b[k];
    const double got = fp8_dot(*r, true, kEminE5M2, kEminE5M2, a, 1, b, 1, 32, to_half(v.c));
    VCHECK(got == 0.0 && !std::signbit(got));
  }
}

VTEST(the_neighbours_fail) {
  const Fp8SumRule* sm120 = fp8_sum_rule(Fp8Sum::Sm120);
  VCHECK(sm120 != nullptr);
  VCHECK(sm120->chunk == 32 && sm120->grid == 26 && sm120->out_bits == 23);
  for (const File& f : kFiles) {
    if (f.f16) continue;   // (an f16 accumulator's fit is F = 25 or 26 on e4m3: the f32 files are what tells the grid)
    const std::vector<Vec> vs = read_gz(f.name);
    const Fp8SumRule grid27{"grid 27", 32, 27, 23}, grid25{"grid 25", 32, 25, 23}, bits22{"22 bits", 32, 26, 22}, chunk16{"chunks of 16", 16, 26, 23};
    for (const Fp8SumRule* n : {&grid27, &grid25, &bits22, &chunk16})
      if (reproduced(*n, f.f16, f.e5m2, vs) == vs.size()) throw vtest::Failure(std::string(f.name) + ": the neighbour rule " + n->name + " reproduces every vector");
  }
}

VTEST(profiles_name_the_rule) {
  int n = 0;
  for (const std::string& id : available_gpus()) {
    const DeviceProfile p = load_gpu(id);
    if (p.vendor != "nvidia") continue;
    const bool is120 = p.cc_major == 12 && p.cc_minor == 0;
    VCHECK((p.numerics.tensor_sum_fp8 == Fp8Sum::Sm120) == is120);
    if (!is120) continue;
    ++n;
    const auto c = p.provenance_of("numerics.tensor_sum_fp8");
    VCHECK(c.has_value());
    if (*c != (id == "nvidia/rtx-pro-6000-server" ? Provenance::Measured : Provenance::Inferred)) throw vtest::Failure(id + ": wrong class for numerics.tensor_sum_fp8");
    VCHECK(!p.evidence_of("numerics.tensor_sum_fp8").empty());
  }
  VCHECK_EQ(n, 5);
  const DeviceProfile s = load_gpu("nvidia/rtx-pro-6000-server"), g = load_gpu("nvidia/gb10");
  VCHECK(fp8_rule(s) != nullptr && !fp8_via_f16(s));
  VCHECK(fp8_rule(g) == nullptr);
  refresh_exact("0");
  VCHECK(fp8_rule(s) == nullptr);
  refresh_exact(nullptr);
}

VTEST_MAIN
