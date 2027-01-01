// Round 33 part E (patch 0124, docs/allback1-r33.md): VGPU_HOST_GPU_ALLBACK_RECORD (vgpu/host_gpu_r33_allback1.hpp). The switch as r28_env reads it
// (off unless set, ALL does not bring it, DEFAULTS=0 keeps it off), the record's name and text, and when a run starts backed off or writes the record.
// No driver, no card.
#include <cstring>
#include <string>

#include "vgpu/host_gpu_r33_allback1.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

namespace {
const char* g_sw = nullptr;
const char* g_defaults = nullptr;
const char* g_all = nullptr;
const char* fake(const char* n) {
  if (!std::strcmp(n, "VGPU_HOST_GPU_ALLBACK_RECORD")) return g_sw;
  if (!std::strcmp(n, "VGPU_HOST_GPU_DEFAULTS")) return g_defaults;
  if (!std::strcmp(n, "VGPU_HOST_GPU_ALL")) return g_all;
  return nullptr;
}
void set(const char* sw, const char* defaults = nullptr, const char* all = nullptr) { g_sw = sw, g_defaults = defaults, g_all = all; }
r33allback1::Record rec(uint64_t at) {
  r33allback1::Record r;
  r.valid = true, r.at_launch = at, r.at_changes = 64, r.at_card = 453;
  return r;
}
}  // namespace

VTEST(the_switch_is_off_unless_set) {
  set(nullptr);
  VCHECK(r33allback1::mode(fake) == r33allback1::kOff);
  set(nullptr, nullptr, "1");   // (ALL does not bring it)
  VCHECK(r33allback1::mode(fake) == r33allback1::kOff);
  set(nullptr, "0", "1");
  VCHECK(r33allback1::mode(fake) == r33allback1::kOff);
  set("1");
  VCHECK(r33allback1::mode(fake) == r33allback1::kState);
  set("1", "0");   // (a set value wins over DEFAULTS=0)
  VCHECK(r33allback1::mode(fake) == r33allback1::kState);
  set("route");
  VCHECK(r33allback1::mode(fake) == r33allback1::kRoute);
  set("0");
  VCHECK(r33allback1::mode(fake) == r33allback1::kOff);
  set("off");
  VCHECK(r33allback1::mode(fake) == r33allback1::kOff);
  set("");
  VCHECK(r33allback1::mode(fake) == r33allback1::kOff);
}

VTEST(the_record_round_trips_and_anything_else_is_no_record) {
  const r33allback1::Record r = r33allback1::parse_record(r33allback1::format_record(rec(484)));
  VCHECK(r.valid && r.at_launch == 484 && r.at_changes == 64 && r.at_card == 453);
  VCHECK(!r33allback1::parse_record("").valid);
  VCHECK(!r33allback1::parse_record("pantheonsim-allback 1\n").valid);                       // (torn)
  VCHECK(!r33allback1::parse_record("pantheonsim-allback 1\nbacked at_launch=5\n").valid);   // (torn)
  VCHECK(!r33allback1::parse_record("pantheonsim-allback 0\nbacked at_launch=1 at_changes=2 at_card=3\n").valid);   // (another version)
  VCHECK(!r33allback1::parse_record("pantheonsim-route 2\n").valid);
}

VTEST(the_name_changes_with_every_part_of_the_key) {
  const std::string n = r33allback1::record_name(1, "nvidia/a10g", "drv", "card", "b");
  VCHECK(n.size() == std::strlen("allback-0123456789abcdef.r33") && n.compare(0, 8, "allback-") == 0);
  VCHECK(n == r33allback1::record_name(1, "nvidia/a10g", "drv", "card", "b"));
  VCHECK(n != r33allback1::record_name(2, "nvidia/a10g", "drv", "card", "b"));
  VCHECK(n != r33allback1::record_name(1, "nvidia/rtx-pro-6000-server", "drv", "card", "b"));
  VCHECK(n != r33allback1::record_name(1, "nvidia/a10g", "drv2", "card", "b"));
  VCHECK(n != r33allback1::record_name(1, "nvidia/a10g", "drv", "card2", "b"));
  VCHECK(n != r33allback1::record_name(1, "nvidia/a10g", "drv", "card", "b2"));
  VCHECK(r33allback1::record_name(1, "ab", "c", "", "") != r33allback1::record_name(1, "a", "bc", "", ""));   // (separated parts)
}

VTEST(a_run_starts_backed_off_only_with_the_switch_allback_all_and_a_record) {
  // mode, allback_sw, all_on, verify, record
  VCHECK(r33allback1::starts_backed(r33allback1::kState, true, true, false, rec(484)));
  VCHECK(r33allback1::starts_backed(r33allback1::kRoute, true, true, false, rec(484)));
  VCHECK(!r33allback1::starts_backed(r33allback1::kOff, true, true, false, rec(484)));
  VCHECK(!r33allback1::starts_backed(r33allback1::kState, false, true, false, rec(484)));   // (0119 off)
  VCHECK(!r33allback1::starts_backed(r33allback1::kState, true, false, false, rec(484)));   // (ALL off: the defaults already decide)
  VCHECK(!r33allback1::starts_backed(r33allback1::kState, true, true, true, rec(484)));     // (verifying)
  VCHECK(!r33allback1::starts_backed(r33allback1::kState, true, true, false, r33allback1::Record{}));   // (no record: 0119's in-run rule)
}

VTEST(only_a_run_that_backed_off_by_itself_writes) {
  VCHECK(r33allback1::writes(r33allback1::kState, false));
  VCHECK(r33allback1::writes(r33allback1::kRoute, false));
  VCHECK(!r33allback1::writes(r33allback1::kState, true));
  VCHECK(!r33allback1::writes(r33allback1::kOff, false));
}

VTEST_MAIN
