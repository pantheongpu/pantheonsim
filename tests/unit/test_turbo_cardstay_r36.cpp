// Round 36 part C4 (patch 0166, docs/qwen4dec-r36.md): VGPU_HOST_GPU_CARDSTAY's switch and the bar of a chunk that was read back
// (vgpu/host_gpu_r36_cardstay.hpp). The products and the copies are run_host_gpu_r36_cardstay_stub.sh's. No driver, no card.
#include <map>
#include <string>

#include "vgpu/host_gpu_r36_cardstay.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

namespace {
std::map<std::string, std::string> g_env;
const char* env(const char* n) {
  const auto it = g_env.find(n);
  return it == g_env.end() ? nullptr : it->second.c_str();
}
bool part(const char* v, const char* name) {
  g_env = {{"VGPU_HOST_GPU_CARDSTAY", v}};
  return r36cs::part_with(name, env);
}
}  // namespace

VTEST(on_unless_turned_off) {   // (a default since the round 36 fold)
  g_env = {};
  VCHECK(r28_default_on("VGPU_HOST_GPU_CARDSTAY"));
  for (const char* p : {"gemm", "copy"}) VCHECK(r36cs::part_with(p, env));
  g_env = {{"VGPU_HOST_GPU_DEFAULTS", "0"}};
  for (const char* p : {"gemm", "copy"}) VCHECK(!r36cs::part_with(p, env));
  for (const char* v : {"", "0", "off", "gem", "gemmx", "11"})
    for (const char* p : {"gemm", "copy"}) VCHECK(!part(v, p));
}

VTEST(one_or_all_is_every_part_and_a_list_is_its_parts) {
  for (const char* v : {"1", "all"})
    for (const char* p : {"gemm", "copy"}) VCHECK(part(v, p));
  VCHECK(part("gemm", "gemm"));
  VCHECK(!part("gemm", "copy"));
  VCHECK(part("gemm,copy", "copy"));
  VCHECK(part("other,,gemm", "gemm"));
  VCHECK(!part("other,,gemm", "copy"));
}

VTEST(a_pulled_chunk_is_barred_for_good_without_the_switch) {
  r36cs::PulledBack b;
  VCHECK(b.empty());
  VCHECK(!b.barred(7));
  VCHECK(b.pulled(7));
  VCHECK(!b.pulled(7));
  VCHECK(!b.empty());
  VCHECK(!b.barred(8));
  for (int i = 0; i < 5000; ++i) VCHECK(!b.refused(7, false));
  VCHECK(b.barred(7));
}

VTEST(with_it_the_chunk_is_let_go_and_barred_twice_as_long_when_pulled_again) {
  r36cs::PulledBack b;
  uint32_t want = r36cs::PulledBack::kFirst;
  VCHECK(b.pulled(7));
  for (int round = 0; round < 14; ++round) {
    for (uint32_t i = 1; i < want; ++i) VCHECK(!b.refused(7, true));
    VCHECK(b.barred(7));
    VCHECK(b.refused(7, true));
    VCHECK(!b.barred(7));
    VCHECK(!b.refused(7, true));
    VCHECK(!b.pulled(7));   // (not written on the card since: an old-way write's own pull)
    VCHECK(!b.barred(7));
    b.wrote(7);
    VCHECK(b.pulled(7));
    VCHECK(b.barred(7));
    want = want * 2 > r36cs::PulledBack::kMost ? r36cs::PulledBack::kMost : want * 2;
  }
  VCHECK(want == r36cs::PulledBack::kMost);
}

VTEST_MAIN
