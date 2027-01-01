// Round 28 part X (patch 0080, docs/torchk-r28.md): a program that hands library calls to the card runs its own kernels there too. The rules of
// vgpu/host_gpu_r28_torchk.hpp: the switches, when a library call stays on the card's library under the card-first admission, when that admission
// starts by itself, and when a call under min_work goes to the card. No driver, no card (the card side is
// nvidia/tests/e2e/run_host_gpu_r28_torchk_stub.sh, with the stand-in driver and library).
#include <cstdint>
#include <map>
#include <string>

#include "vgpu/host_gpu_r26_all.hpp"
#include "vgpu/host_gpu_r27_route.hpp"
#include "vgpu/host_gpu_r28_torchk.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

namespace {
std::map<std::string, std::string> g_env;
const char* env(const char* n) {
  const auto it = g_env.find(n);
  return it == g_env.end() ? nullptr : it->second.c_str();
}
R28TorchkSwitches with(std::map<std::string, std::string> e) {
  g_env = std::move(e);
  return r28torchk_switches(env);
}
}  // namespace

VTEST(the_switch_is_off_unless_asked_for) {
  const R28TorchkSwitches s = with({});
  VCHECK(!s.on && s.engage && s.small && s.no_rule && !s.user_all && !s.user_route);
  VCHECK(!with({{"VGPU_HOST_GPU_TORCHK", "0"}}).on);
  VCHECK(!with({{"VGPU_HOST_GPU_TORCHK", ""}}).on);
  VCHECK(with({{"VGPU_HOST_GPU_TORCHK", "1"}}).on);
  const R28TorchkSwitches t = with({{"VGPU_HOST_GPU_TORCHK", "1"}, {"VGPU_HOST_GPU_TORCHK_ENGAGE", "0"}, {"VGPU_HOST_GPU_TORCHK_SMALL", "0"}, {"VGPU_HOST_GPU_TORCHK_NO_RULE", "0"}});
  VCHECK(t.on && !t.engage && !t.small && !t.no_rule);
}

VTEST(the_users_own_admission_and_route_are_seen) {
  VCHECK(with({{"VGPU_HOST_GPU_ALL", "1"}}).user_all);
  VCHECK(with({{"VGPU_HOST_GPU_ALL", "0"}}).user_all);   // (set, to either value: the user chose)
  VCHECK(!with({{"VGPU_HOST_GPU_ALL", ""}}).user_all);
  // VGPU_HOST_GPU_ROUTE: unset, "" and "1" are the router (r27::route_setting's -1); anything else is the user's fixed choice.
  VCHECK(!with({}).user_route);
  VCHECK(!with({{"VGPU_HOST_GPU_ROUTE", ""}}).user_route);
  VCHECK(!with({{"VGPU_HOST_GPU_ROUTE", "1"}}).user_route);
  for (const char* v : {"0", "default", "card", "cpu"}) {
    VCHECK(with({{"VGPU_HOST_GPU_ROUTE", v}}).user_route);
    VCHECK(r27::route_setting(v) != -1);
  }
  VCHECK(r27::route_setting("1") == -1 && r27::route_setting(nullptr) == -1);
}

VTEST(a_library_call_stays_only_with_both_switches_and_never_in_a_verify_run) {
  const R28TorchkSwitches on = with({{"VGPU_HOST_GPU_TORCHK", "1"}}), off = with({});
  VCHECK(r28torchk_libs_stay(on, true, false));
  VCHECK(!r28torchk_libs_stay(on, false, false));   // (without 0079's operand settle the call would pull the whole live memory: 0067's step aside stands)
  VCHECK(!r28torchk_libs_stay(on, true, true));
  VCHECK(!r28torchk_libs_stay(off, true, false));
  // What it is asked under: 0067's rule. With the switch off that rule is all there is.
  VCHECK(r27::held_product_first(true, false, 3));
  VCHECK(!r27::held_product_first(false, false, 3) && !r27::held_product_first(true, true, 3) && !r27::held_product_first(true, false, 0));
}

VTEST(the_admission_starts_once_at_the_first_call_the_card_computed) {
  const R28TorchkSwitches on = with({{"VGPU_HOST_GPU_TORCHK", "1"}});
  //                         s   settle2 verify policy dead engaged code
  VCHECK(r28torchk_engages(on, true, false, true, false, false, 1));
  VCHECK(!r28torchk_engages(on, true, false, true, false, true, 1));    // (once)
  VCHECK(!r28torchk_engages(on, true, false, true, false, false, 0));   // (the measured rule answered "host")
  VCHECK(!r28torchk_engages(on, true, false, true, false, false, -1));  // (refused)
  VCHECK(!r28torchk_engages(on, true, false, true, false, false, -2));
  VCHECK(!r28torchk_engages(on, true, false, true, false, false, 2));   // (the library's verify: the simulator's result is the program's)
  VCHECK(!r28torchk_engages(on, false, false, true, false, false, 1));  // (no operand settle)
  VCHECK(!r28torchk_engages(on, true, true, true, false, false, 1));    // (a verify run sends every launch already)
  VCHECK(!r28torchk_engages(on, true, false, false, false, false, 1));  // (no policy: VGPU_HOST_GPU=turbo by hand has no speed rule to lift)
  VCHECK(!r28torchk_engages(on, true, false, true, true, false, 1));    // (the driver is gone)
  VCHECK(!r28torchk_engages(with({}), true, false, true, false, false, 1));
  VCHECK(!r28torchk_engages(with({{"VGPU_HOST_GPU_TORCHK", "1"}, {"VGPU_HOST_GPU_TORCHK_ENGAGE", "0"}}), true, false, true, false, false, 1));
  // The user's own choice of admission or route stands.
  VCHECK(!r28torchk_engages(with({{"VGPU_HOST_GPU_TORCHK", "1"}, {"VGPU_HOST_GPU_ALL", "0"}}), true, false, true, false, false, 1));
  VCHECK(!r28torchk_engages(with({{"VGPU_HOST_GPU_TORCHK", "1"}, {"VGPU_HOST_GPU_ALL", "1"}}), true, false, true, false, false, 1));
  VCHECK(!r28torchk_engages(with({{"VGPU_HOST_GPU_TORCHK", "1"}, {"VGPU_HOST_GPU_ROUTE", "cpu"}}), true, false, true, false, false, 1));
  VCHECK(r28torchk_engages(with({{"VGPU_HOST_GPU_TORCHK", "1"}, {"VGPU_HOST_GPU_ROUTE", "1"}}), true, false, true, false, false, 1));
  // Once it has started the speed rules are not asked (0060's switch is what it sets).
  VCHECK(!r26_size_rules(true, true));
}

VTEST(a_small_call_goes_to_the_card_only_while_the_card_holds_memory_card_first) {
  const R28TorchkSwitches on = with({{"VGPU_HOST_GPU_TORCHK", "1"}});
  //                               s  settle2 verify all_on dead card_resident
  VCHECK(r28torchk_small_to_card(on, true, false, true, false, 1));
  VCHECK(!r28torchk_small_to_card(on, true, false, true, false, 0));    // (nothing on the card alone: the host path moves nothing)
  VCHECK(!r28torchk_small_to_card(on, true, false, false, false, 5));   // (today's rules decide the launches: the call is as before)
  VCHECK(!r28torchk_small_to_card(on, false, false, true, false, 5));
  VCHECK(!r28torchk_small_to_card(on, true, true, true, false, 5));
  VCHECK(!r28torchk_small_to_card(on, true, false, true, true, 5));
  VCHECK(!r28torchk_small_to_card(with({}), true, false, true, false, 5));
  VCHECK(!r28torchk_small_to_card(with({{"VGPU_HOST_GPU_TORCHK", "1"}, {"VGPU_HOST_GPU_TORCHK_SMALL", "0"}}), true, false, true, false, 5));
}

VTEST(the_measured_rule_is_left_unasked_only_while_the_card_holds_memory_card_first) {
  const R28TorchkSwitches on = with({{"VGPU_HOST_GPU_TORCHK", "1"}});
  VCHECK(r28torchk_held(on, true, false, true, false, 1));
  VCHECK(r28torchk_skips_rule(on, true, false, true, false, 1));
  VCHECK(!r28torchk_skips_rule(on, true, false, true, false, 0));    // (nothing on the card alone: the rule's comparison is the whole cost)
  VCHECK(!r28torchk_skips_rule(on, true, false, false, false, 5));   // (today's rules decide the launches)
  VCHECK(!r28torchk_skips_rule(on, false, false, true, false, 5));
  VCHECK(!r28torchk_skips_rule(on, true, true, true, false, 5));
  VCHECK(!r28torchk_skips_rule(on, true, false, true, true, 5));
  VCHECK(!r28torchk_skips_rule(with({}), true, false, true, false, 5));
  const R28TorchkSwitches asked = with({{"VGPU_HOST_GPU_TORCHK", "1"}, {"VGPU_HOST_GPU_TORCHK_NO_RULE", "0"}});
  VCHECK(!r28torchk_skips_rule(asked, true, false, true, false, 5));
  VCHECK(r28torchk_small_to_card(asked, true, false, true, false, 5));   // (each has its own switch)
}

VTEST_MAIN
