// Round 38 part Y (patch 0234, docs/warmbits-r38.md): when VGPU_HOST_GPU_WARMBITS (vgpu/host_gpu_r38_warmbits.hpp) acts. No driver, no card: what it does to calls is step 11 of
// nvidia/tests/e2e/run_host_gpu_warm_exit_stub.sh, with the stand-in driver and library.
#include <map>
#include <string>

#include "vgpu/host_gpu_r35_coldroute.hpp"
#include "vgpu/host_gpu_r38_warmbits.hpp"
#include "vtest.hpp"

namespace {
std::map<std::string, std::string> g_env;
const char* fake(const char* n) {
  auto it = g_env.find(n);
  return it == g_env.end() ? nullptr : it->second.c_str();
}
bool with(std::map<std::string, std::string> e) {
  g_env = std::move(e);
  return vgpu::hostgpu::r38wb::on(fake);
}
}  // namespace

VTEST(on_unless_turned_off) {
  VCHECK(with({}));
  for (const char* off : {"0", "off", ""}) VCHECK(!with({{"VGPU_HOST_GPU_WARMBITS", off}}));
  for (const char* off : {"0", "off"}) VCHECK(!with({{"VGPU_HOST_GPU_DEFAULTS", off}}));
  VCHECK(with({{"VGPU_HOST_GPU_DEFAULTS", "0"}, {"VGPU_HOST_GPU_WARMBITS", "1"}}));   // (a set value wins)
}

VTEST(the_old_way_can_be_asked_for) {
  VCHECK(!with({{"VGPU_HOST_GPU_LIBS_WARM", "1"}}));
  VCHECK(with({{"VGPU_HOST_GPU_LIBS_WARM", "0"}}));   // (nothing is warmed then either; the shapes are recorded only while LibSwitches::warm is on)
  VCHECK(!with({{"VGPU_HOST_GPU_COLDSTART", "1"}}));   // (its helper process prepares a shape while the shape's calls go the old way)
  VCHECK(with({{"VGPU_HOST_GPU_COLDSTART", "0"}}));
}

VTEST(small_products_follow_the_launches) {
  using vgpu::hostgpu::r38wb::on_card;
  VCHECK(on_card(1, 0) && on_card(24000, 1285) && !on_card(0, 0) && !on_card(0, 20000) && !on_card(5, 5));
}

VTEST(a_finalization_is_held_out_of_a_trial) {
  using namespace vgpu::hostgpu;
  VCHECK(r38wb::held(true, 6.6, r35cr::kFinalS) && r38wb::held(true, 0.25, r35cr::kFinalS));
  VCHECK(!r38wb::held(true, 0.003, r35cr::kFinalS) && !r38wb::held(false, 6.6, r35cr::kFinalS));
}

VTEST_MAIN
