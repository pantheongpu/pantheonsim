// Round 36 part U (patch 0157, docs/qwen4-r36.md): VGPU_HOST_GPU_EVENTTIME's switch and rule (vgpu/host_gpu_r36_eventtime.hpp). The waits themselves, and
// the times a program reads, are run_host_gpu_r36_eventtime_stub.sh's. No driver, no card.
#include <chrono>
#include <map>
#include <string>
#include <thread>

#include "vgpu/host_gpu_r36_eventtime.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

namespace {
std::map<std::string, std::string> g_env;
const char* env(const char* n) {
  const auto it = g_env.find(n);
  return it == g_env.end() ? nullptr : it->second.c_str();
}
}  // namespace

VTEST(off_unless_one) {
  g_env = {};
  VCHECK(r36et::on_with(env) == vgpu::hostgpu::r28_default_on("VGPU_HOST_GPU_EVENTTIME"));   // (a default since the round 36 fold)
  g_env = {{"VGPU_HOST_GPU_DEFAULTS", "0"}};
  VCHECK(!r36et::on_with(env));
  g_env = {{"VGPU_HOST_GPU_EVENTTIME", "1"}};
  VCHECK(r36et::on_with(env));
  g_env = {{"VGPU_HOST_GPU_EVENTTIME", "0"}};
  VCHECK(!r36et::on_with(env));
  g_env = {{"VGPU_HOST_GPU_EVENTTIME", ""}};
  VCHECK(!r36et::on_with(env));
}

VTEST(only_an_event_that_can_be_timed_outside_a_capture_waits) {
  VCHECK(r36et::waits(true, true, false));
  VCHECK(!r36et::waits(false, true, false));
  VCHECK(!r36et::waits(true, false, false));
  VCHECK(!r36et::waits(true, true, true));
}

VTEST(a_wait_is_made_once_and_counted) {
  const uint64_t n0 = r36et::stats().waits, ns0 = r36et::stats().ns;
  int calls = 0;
  r36et::wait([&] { ++calls; std::this_thread::sleep_for(std::chrono::milliseconds(3)); });
  VCHECK(calls == 1);
  VCHECK(r36et::stats().waits - n0 == 1);
  VCHECK(r36et::stats().ns - ns0 >= 3000000);
}

VTEST_MAIN
