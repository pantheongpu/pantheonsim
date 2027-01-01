// Round 38 part D (patch 0220, docs/ptdecode-r38.md): VGPU_HOST_GPU_LATESITE (vgpu/host_gpu_r38_latesite.hpp). No card.
#include <map>
#include <string>

#include "vgpu/host_gpu_r38_latesite.hpp"
#include "vtest.hpp"

namespace ls = vgpu::hostgpu::r38ls;

static std::map<std::string, std::string> g_env;
static const char* get(const char* n) {
  auto it = g_env.find(n);
  return it == g_env.end() ? nullptr : it->second.c_str();
}

VTEST(the_switch_follows_the_default_list) {
  g_env.clear();
  VCHECK(ls::on_with(get) == vgpu::hostgpu::r28_default_on("VGPU_HOST_GPU_LATESITE"));
  g_env["VGPU_HOST_GPU_DEFAULTS"] = "0";
  VCHECK(!ls::on_with(get));
  g_env["VGPU_HOST_GPU_LATESITE"] = "1";
  VCHECK(ls::on_with(get));
  g_env["VGPU_HOST_GPU_LATESITE"] = "0";
  VCHECK(!ls::on_with(get));
}

VTEST(a_recorded_plan_ends_the_rules_questions) {
  VCHECK(!ls::first_rule_asks(true, true, false, true));
  VCHECK(ls::first_rule_asks(true, true, false, false));   // (its own first run)
  VCHECK(ls::first_rule_asks(true, true, true, true));     // (moved in the middle: go_back() would still act)
  VCHECK(ls::first_rule_asks(false, true, false, true));   // (the switch off: as before)
  for (int i = 0; i < 8; ++i) VCHECK(!ls::first_rule_asks(i & 1, false, i & 2, i & 4));
}

VTEST(a_first_run_has_sites_until_it_leaves_the_card) {
  VCHECK(ls::sites_in_first_run(true, true, false));
  VCHECK(!ls::sites_in_first_run(true, true, true));
  VCHECK(!ls::sites_in_first_run(true, false, false));   // (a run the router explores in)
  VCHECK(!ls::sites_in_first_run(false, true, false));
}

VTEST_MAIN
