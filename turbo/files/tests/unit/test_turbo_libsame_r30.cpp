// Round 30 part I (patch 0108, docs/moe35-r30.md): VGPU_HOST_GPU_LIBS_SAME (vgpu/host_gpu_r30_libsame.hpp) as the library switches read it: off unless
// set; on, every call the card can take goes to its library (force) and the minimum work is 0 unless the variable is set; the same for libs2.
// No driver, no card.
#include <cstring>

#include "vgpu/host_gpu_r26_libs.hpp"
#include "vgpu/host_gpu_r28_libs2.hpp"
#include "vgpu/host_gpu_r30_libsame.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

namespace {
const char* g_same = nullptr;
const char* g_mw = nullptr;
const char* g_defaults = nullptr;
const char* fake(const char* n) {
  if (!std::strcmp(n, "VGPU_HOST_GPU_LIBS_SAME")) return g_same;
  if (!std::strcmp(n, "VGPU_HOST_GPU_LIBS_MIN_WORK") || !std::strcmp(n, "VGPU_HOST_GPU_LIBS2_MIN_WORK")) return g_mw;
  if (!std::strcmp(n, "VGPU_HOST_GPU_DEFAULTS")) return g_defaults;
  return nullptr;
}
void set(const char* same, const char* mw = nullptr, const char* defaults = nullptr) { g_same = same, g_mw = mw, g_defaults = defaults; }
}  // namespace

VTEST(off_unless_set) {
  set(nullptr);
  VCHECK(!r30ls::same_on(fake));
  const LibSwitches s = lib_switches(fake);
  VCHECK(!s.force && s.min_work == 65536.0);
  set("0");
  VCHECK(!r30ls::same_on(fake));
  set("off");
  VCHECK(!r30ls::same_on(fake));
  set("");
  VCHECK(!r30ls::same_on(fake));
}

VTEST(on_every_call_goes_to_the_card_library) {
  set("1");
  VCHECK(r30ls::same_on(fake));
  const LibSwitches s = lib_switches(fake);
  VCHECK(s.force && s.min_work == 0.0 && s.on && s.gemm && s.lt);
  const Lib2Switches s2 = lib2_switches(fake);
  VCHECK(s2.force && s2.min_work == 0.0);
}

VTEST(a_min_work_that_is_set_wins) {
  set("1", "1000");
  const LibSwitches s = lib_switches(fake);
  VCHECK(s.force && s.min_work == 1000.0);
  VCHECK(r30ls::min_work(true, "1000", 65536.0) == 1000.0 && r30ls::min_work(true, nullptr, 65536.0) == 0.0 && r30ls::min_work(false, "", 7.0) == 7.0);
}

VTEST(a_set_value_wins_over_defaults_off) {
  set("1", nullptr, "0");   // (DEFAULTS=0 restores defaults, but a switch that is set is the value)
  VCHECK(r30ls::same_on(fake));
}

VTEST_MAIN
