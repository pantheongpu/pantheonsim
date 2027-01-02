// Round 36 part Q6 (patch 0180, docs/minib3-r36.md section 6): VGPU_HOST_GPU_TORCHHELP's switch, what it turns on, and the refusals it has decided again
// (vgpu/host_gpu_r36_torchhelp.hpp). The admission itself is run_host_gpu_r28_torchk_stub.sh's steps 5c and 5d. No driver, no card.
#include <map>
#include <string>

#include "vgpu/host_gpu_r36_torchhelp.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

namespace {
std::map<std::string, std::string> g_env;
const char* env(const char* n) {
  const auto it = g_env.find(n);
  return it == g_env.end() ? nullptr : it->second.c_str();
}
struct V {
  bool ok;
  TurboRefusal rr;
};
}  // namespace

VTEST(on_unless_set_to_another_value) {
  g_env = {};
  VCHECK(r36th::on_with(env) && r28_default_on("VGPU_HOST_GPU_TORCHHELP"));   // (docs/round36.md, "defaults proved together")
  g_env = {{"VGPU_HOST_GPU_DEFAULTS", "0"}};
  VCHECK(!r36th::on_with(env));
  for (const char* v : {"", "0", "11", "on"}) {
    g_env = {{"VGPU_HOST_GPU_TORCHHELP", v}};
    VCHECK(!r36th::on_with(env));
  }
  g_env = {{"VGPU_HOST_GPU_TORCHHELP", "1"}};
  VCHECK(r36th::on_with(env));
}

VTEST(a_variable_the_user_set_is_left_as_it_is) {
  const auto all = r36th::brought({}, false, false, false);
  VCHECK(all.bigcard && all.memtrack && all.user);
  const auto none = r36th::brought({}, true, true, true);
  VCHECK(!none.bigcard && !none.memtrack && !none.user);
  const auto one = r36th::brought({false, true, false}, true, true, false);
  VCHECK(!one.bigcard && one.memtrack && one.user);
}

VTEST(only_refusals_for_a_never_instruction_are_decided_again) {
  std::map<int, V> t = {{1, {true, TurboRefusal::None}}, {2, {false, TurboRefusal::Never}}, {3, {false, TurboRefusal::Off}}, {4, {false, TurboRefusal::None}},
                        {5, {false, TurboRefusal::Never}}, {6, {true, TurboRefusal::Never}}};   // (6: admitted all the same, a trap-only kernel)
  VCHECK(r36th::forget_refused(t) == 2);
  VCHECK(t.size() == 4 && !t.count(2) && !t.count(5));
  VCHECK(r36th::forget_refused(t) == 0);
}

VTEST_MAIN
