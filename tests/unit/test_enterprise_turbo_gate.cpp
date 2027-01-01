// Host-GPU offload (VGPU_HOST_GPU=exact or turbo) is what the variable asks for, except under `vgpu --mode simple`, which sets
// VGPU_ENTERPRISE_MODE=simple: simple mode is the simulator alone. No card, no simulator state.
#include <cstdlib>

#include "vgpu/host_gpu.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

VTEST(host_gpu_is_allowed_with_no_mode_and_in_turbo_mode_only) {
  unsetenv("VGPU_ENTERPRISE_MODE");
  VCHECK(enterprise_turbo_allowed());
  for (const char* v : {"simple", "accuracy", "speed", "", "Turbo", "turbo ", "off"}) {
    setenv("VGPU_ENTERPRISE_MODE", v, 1);
    VCHECK(!enterprise_turbo_allowed());
  }
  setenv("VGPU_ENTERPRISE_MODE", "turbo", 1);
  VCHECK(enterprise_turbo_allowed());
  unsetenv("VGPU_ENTERPRISE_MODE");
}

VTEST(the_parse_of_the_mode_text_is_not_the_gate) {
  // the gate is a separate check at the two places that turn the mode on, so that the parse stays what it was
  VCHECK(mode_from_text("turbo") == Mode::Turbo && mode_from_text("exact") == Mode::Exact && mode_from_text("simple") == Mode::Off);
}

VTEST_MAIN
