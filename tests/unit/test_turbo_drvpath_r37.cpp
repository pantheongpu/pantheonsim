// Round 37 part J (patch 0204, docs/qwen4bypass-r37.md): VGPU_HOST_GPU_DRVPATH (vgpu/host_gpu_r37_drvpath.hpp). No card.
#include <map>
#include <string>

#include "vgpu/host_gpu_r37_drvpath.hpp"
#include "vtest.hpp"

namespace dp = vgpu::hostgpu::r37dp;

static std::map<std::string, std::string> g_env;
static const char* get(const char* n) {
  auto it = g_env.find(n);
  return it == g_env.end() ? nullptr : it->second.c_str();
}

VTEST(the_switch_needs_launchpath) {
  g_env = {{"VGPU_HOST_GPU_DEFAULTS", "0"}, {"VGPU_HOST_GPU_DRVPATH", "1"}};
  VCHECK(!dp::on_with(get));
  g_env["VGPU_HOST_GPU_LAUNCHPATH"] = "1";
  VCHECK(dp::on_with(get));
  for (const char* v : {"0", "", "yes", "11"}) {
    g_env["VGPU_HOST_GPU_DRVPATH"] = v;
    VCHECK(!dp::on_with(get));
  }
  g_env = {{"VGPU_HOST_GPU_LAUNCHPATH", "1"}};
  VCHECK(dp::on_with(get) == vgpu::hostgpu::r28_default_on("VGPU_HOST_GPU_DRVPATH"));
}

VTEST(which_calls_are_plain) {
  for (uintptr_t s : {0, 1, 2}) VCHECK(dp::plain_call(s, false, 0));
  VCHECK(!dp::plain_call(0x1234, false, 0));   // (a stream of the program's own)
  VCHECK(!dp::plain_call(0, true, 0));         // (the packed form of the arguments)
  VCHECK(dp::plain_call(0, false, 48 * 1024));
  VCHECK(!dp::plain_call(0, false, 48 * 1024 + 1));
  VCHECK(dp::plain_call(0x1234, false, 0, true));   // (VGPU_HOST_GPU_DRVSTREAM=1)
  VCHECK(!dp::plain_call(0x1234, true, 0, true) && !dp::plain_call(0x1234, false, 48 * 1024 + 1, true));
}

VTEST(any_stream_is_off_when_not_set) {
  g_env = {};
  VCHECK(!dp::any_stream_with(get));
  g_env = {{"VGPU_HOST_GPU_DRVSTREAM", "1"}};
  VCHECK(dp::any_stream_with(get));
  g_env["VGPU_HOST_GPU_DRVSTREAM"] = "yes";
  VCHECK(!dp::any_stream_with(get));
}

VTEST(which_attributes_change_nothing) {
  VCHECK(dp::inert_attribute(6, 1));    // (programmatic stream serialization: Triton's)
  VCHECK(dp::inert_attribute(2, 0));    // (cooperative: no)
  VCHECK(!dp::inert_attribute(2, 1));
  VCHECK(!dp::inert_attribute(4, 0));   // (a cluster shape)
}

VTEST(which_callees_bar_a_kernel) {
  for (const char* c : {"malloc", "free", "vprintf", "cudaGraphLaunch"}) VCHECK(dp::bars(c, false));
  VCHECK(dp::bars("cudaMalloc", true));
  VCHECK(!dp::bars("__assertfail", false));   // (the card's half keeps it as a trap)
}

VTEST(a_changed_attribute_is_seen) {
  const uint64_t was = dp::g_attr_gen.load();
  dp::attributes_changed();
  VCHECK(dp::g_attr_gen.load() != was);
}

VTEST(the_exit_line) {
  char b[160];
  dp::line({5, 2, 3}, b, sizeof b);
  VCHECK(std::string(b) == "host_gpu_drvpath: on=1 sent=5 learned=2 ordinary=3");
}

VTEST_MAIN
