// Round 34 part D (patch 0130, docs/safewarm-r34.md): VGPU_HOST_GPU_SAFEWARM (vgpu/host_gpu_r34_safewarm.hpp). The switch as r28_env reads it (a 0090 default since the round 34 fold; was off unless
// set, VGPU_HOST_GPU_DEFAULTS=0 changes nothing), the record's lines (round trip, refusals), which calls are recorded, the path and the start's budget.
// No driver, no card.
#include <cstring>
#include <string>

#include "vgpu/host_gpu_r34_safewarm.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

namespace {
const char* g_sw = nullptr;
const char* g_defaults = nullptr;
const char* fake(const char* n) {
  if (!std::strcmp(n, "VGPU_HOST_GPU_SAFEWARM")) return g_sw;
  if (!std::strcmp(n, "VGPU_HOST_GPU_DEFAULTS")) return g_defaults;
  return nullptr;
}
void set(const char* sw, const char* defaults = nullptr) { g_sw = sw, g_defaults = defaults; }

LibGemm strided() {
  LibGemm g;
  g.ta = 1, g.tb = 0, g.m = 64, g.n = 128, g.k = 64, g.lda = 64, g.ldb = 64, g.ldc = 64;
  g.atype = 2, g.btype = 2, g.ctype = 2, g.compute = 68, g.algo = -1, g.batch = 16;   // (CUDA_R_16F, CUBLAS_COMPUTE_32F)
  g.sa = 64 * 64, g.sb = 64 * 128, g.sc = 64 * 128;
  g.a = 0x1000, g.b = 0x2000, g.c = 0x3000, g.alpha = 0.125, g.beta = 0;
  return g;
}
}  // namespace

// Round 34 fold (docs/keepfix-r34.md, docs/safewarm-r34.md): SAFEWARM is a 0090 default, so unset means hold; DEFAULTS=0, "0", "off" and "" mean off.
VTEST(hold_unless_set_off) {
  set(nullptr);
  VCHECK(r34sw::mode(fake) == r34sw::kHold);
  set(nullptr, "0");
  VCHECK(r34sw::mode(fake) == r34sw::kOff);
  set("0");
  VCHECK(r34sw::mode(fake) == r34sw::kOff);
  set("off");
  VCHECK(r34sw::mode(fake) == r34sw::kOff);
  set("");
  VCHECK(r34sw::mode(fake) == r34sw::kOff);
  set("1");
  VCHECK(r34sw::mode(fake) == r34sw::kHold);
  set("hold", "0");
  VCHECK(r34sw::mode(fake) == r34sw::kHold);
  set("queue");
  VCHECK(r34sw::mode(fake) == r34sw::kQueue);
  VCHECK(!std::strcmp(r34sw::mode_name(r34sw::kHold), "hold") && !std::strcmp(r34sw::mode_name(r34sw::kQueue), "queue"));
}

VTEST(a_line_round_trips_without_addresses_or_scalars) {
  r34sw::Shape s{1, 0xfedcba9876543210ull, strided()};
  s.g.algo = 99;
  const std::string line = r34sw::format(s);
  VCHECK(line.find('\n') == std::string::npos);
  r34sw::Shape t;
  VCHECK(r34sw::parse(line, &t));
  VCHECK(t.math == 1 && t.shape == s.shape);
  VCHECK(t.g.ta == 1 && t.g.tb == 0 && t.g.m == 64 && t.g.n == 128 && t.g.k == 64 && t.g.lda == 64 && t.g.ldb == 64 && t.g.ldc == 64);
  VCHECK(t.g.atype == 2 && t.g.btype == 2 && t.g.ctype == 2 && t.g.compute == 68 && t.g.algo == 99 && t.g.batch == 16);
  VCHECK(t.g.sa == s.g.sa && t.g.sb == s.g.sb && t.g.sc == s.g.sc);
  VCHECK(t.g.a == 0 && t.g.b == 0 && t.g.c == 0 && t.g.alpha == 1 && t.g.beta == 0 && !t.g.pointers());
  VCHECK(r34sw::format(t) == line);
}

VTEST(bad_lines_are_refused) {
  r34sw::Shape t;
  const std::string good = r34sw::format(r34sw::Shape{0, 7, strided()});
  VCHECK(r34sw::parse(good, &t));
  VCHECK(!r34sw::parse("", &t));
  VCHECK(!r34sw::parse(good.substr(0, good.size() - 3), &t));   // (a torn line: one field fewer, or a cut number that reads as another)
  VCHECK(!r34sw::parse(good + " 5", &t));
  VCHECK(!r34sw::parse("v1" + good.substr(2), &t));            // (patch 0123's record format)
  LibGemm g = strided();
  g.m = 0;
  VCHECK(!r34sw::parse(r34sw::format(r34sw::Shape{0, 7, g}), &t));
  g = strided();
  g.ta = 2;
  VCHECK(!r34sw::parse(r34sw::format(r34sw::Shape{0, 7, g}), &t));
  g = strided();
  g.sa = -1;
  VCHECK(!r34sw::parse(r34sw::format(r34sw::Shape{0, 7, g}), &t));
  g = strided();
  g.batch = 1 << 20, g.sc = int64_t{1} << 20;   // (a scratch over the warm's cap)
  VCHECK(lib_gemm_scratch(g) > r34sw::kScratchCap);
  VCHECK(!r34sw::parse(r34sw::format(r34sw::Shape{0, 7, g}), &t));
}

VTEST(only_one_product_not_pointer_batched_is_recorded) {
  LibCall c;
  c.kind = LibCall::kGemm;
  c.gemms.push_back(strided());
  VCHECK(r34sw::recordable(c));
  c.gemms.push_back(strided());
  VCHECK(!r34sw::recordable(c));
  c.gemms.pop_back();
  c.gemms[0].pa = {1, 2}, c.gemms[0].pb = {3, 4}, c.gemms[0].pc = {5, 6};
  VCHECK(!r34sw::recordable(c));
  c.gemms[0] = strided();
  c.gemms[0].batch = 1 << 20, c.gemms[0].sc = int64_t{1} << 20;
  VCHECK(!r34sw::recordable(c));
  LibCall lt;
  lt.kind = LibCall::kLt;
  VCHECK(!r34sw::recordable(lt));
}

VTEST(path_and_budget) {
  VCHECK(r34sw::path("", 1).empty());
  VCHECK(r34sw::path("/r", 0xabcull) == "/r/0000000000000abc.warm");
  VCHECK(r34sw::in_budget(0) && r34sw::in_budget(r34sw::kBudgetS - 0.01));
  VCHECK(!r34sw::in_budget(r34sw::kBudgetS) && !r34sw::in_budget(9.0));
  VCHECK(r34sw::kBudgetS < 10.0);   // (await_start gives the start 10 s)
}

VTEST_MAIN
