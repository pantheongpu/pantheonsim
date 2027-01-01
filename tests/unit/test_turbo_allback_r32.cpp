// Round 32 part C (patch 0119, docs/allback-r32.md): VGPU_HOST_GPU_ALLBACK (vgpu/host_gpu_r32_allback.hpp). The switch as r28_env reads it (off
// unless set, DEFAULTS=0 keeps it off) and the rule: all-card ends only under ALL, not verifying, the card alive, the side rule paying, at least 64
// changes of side and at least 1 per 100 card launches. No driver, no card.
#include <cstring>

#include "vgpu/host_gpu_r32_allback.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

namespace {
const char* g_sw = nullptr;
const char* g_defaults = nullptr;
const char* g_all = nullptr;
const char* fake(const char* n) {
  if (!std::strcmp(n, "VGPU_HOST_GPU_ALLBACK")) return g_sw;
  if (!std::strcmp(n, "VGPU_HOST_GPU_DEFAULTS")) return g_defaults;
  if (!std::strcmp(n, "VGPU_HOST_GPU_ALL")) return g_all;
  return nullptr;
}
void set(const char* sw, const char* defaults = nullptr, const char* all = nullptr) { g_sw = sw, g_defaults = defaults, g_all = all; }
}  // namespace

VTEST(the_switch_is_off_unless_set) {
  set(nullptr);
  VCHECK(!r32allback::switch_on(fake));
  set(nullptr, nullptr, "1");   // (ALL does not bring it)
  VCHECK(!r32allback::switch_on(fake));
  set(nullptr, "0", "1");
  VCHECK(!r32allback::switch_on(fake));
  set("1");
  VCHECK(r32allback::switch_on(fake));
  set("1", "0");   // (a set value wins over DEFAULTS=0)
  VCHECK(r32allback::switch_on(fake));
  set("0");
  VCHECK(!r32allback::switch_on(fake));
  set("off");
  VCHECK(!r32allback::switch_on(fake));
  set("");
  VCHECK(!r32allback::switch_on(fake));
}

VTEST(cpu_is_on_and_backs_off_to_the_cpu_side) {
  set("cpu");
  VCHECK(r32allback::switch_on(fake) && r32allback::cpu_on(fake));
  set("1");
  VCHECK(r32allback::switch_on(fake) && !r32allback::cpu_on(fake));
  set(nullptr, nullptr, "1");
  VCHECK(!r32allback::cpu_on(fake));
  set("0");
  VCHECK(!r32allback::cpu_on(fake));
}

VTEST(all_card_ends_once_the_changes_cost_and_are_many) {
  // sw, all_on, verify, dead, changes, card launches, paying
  VCHECK(r32allback::backs_off(true, true, false, false, 64, 6400, true));
  VCHECK(r32allback::backs_off(true, true, false, false, 27627, 31126, true));   // (the ping-pong of docs/sm120-r31.md)
  VCHECK(r32allback::backs_off(true, true, false, false, 64, 0, true));
}

VTEST(it_waits_for_64_changes_and_one_per_hundred_card_launches) {
  VCHECK(!r32allback::backs_off(true, true, false, false, 63, 100, true));
  VCHECK(!r32allback::backs_off(true, true, false, false, 64, 6401, true));
  VCHECK(r32allback::backs_off(true, true, false, false, 65, 6500, true));
  VCHECK(!r32allback::backs_off(true, true, false, false, 1000, 100001, true));
}

VTEST(nothing_without_the_switch_all_a_paying_side_rule_or_a_live_card) {
  VCHECK(!r32allback::backs_off(false, true, false, false, 1000, 1000, true));
  VCHECK(!r32allback::backs_off(true, false, false, false, 1000, 1000, true));   // (without ALL the size rules already decide)
  VCHECK(!r32allback::backs_off(true, true, true, false, 1000, 1000, true));     // (verifying: every launch runs on both)
  VCHECK(!r32allback::backs_off(true, true, false, true, 1000, 1000, true));     // (the card is gone)
  VCHECK(!r32allback::backs_off(true, true, false, false, 1000, 1000, false));   // (changes that moved little: SideChanges not paying)
}

VTEST_MAIN
