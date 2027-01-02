// Round 30 part A (patch 0100, docs/launch-r30.md): what VGPU_HOST_GPU_LAUNCH decides without a driver or a card: the switch (off unless "1"; on
// when not set from the round 30 fold, 0090's defaults), when a library call skips the wait before it, when it is queued with no wait after it, the per-thread note that
// spares cuCtxSetCurrent, and the exit line. The paths themselves run on the card in the A/B (docs/launch-r30.md section 4).
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "vgpu/host_gpu_r30_launch.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;
using namespace vgpu::hostgpu::r30launch;

VTEST(the_switch_is_off_unless_exactly_one) {
  VCHECK(!switch_on(nullptr));
  VCHECK(!switch_on(""));
  VCHECK(!switch_on("0"));
  VCHECK(!switch_on("on"));
  VCHECK(!switch_on("11"));
  VCHECK(switch_on("1"));
}

VTEST(on_by_default_from_the_round30_fold) {
  // On when not set from the round 30 fold (0090's list, docs/fold-r30.md); VGPU_HOST_GPU_DEFAULTS=0 turns it off; a set value wins.
  const auto none = [](const char*) -> const char* { return nullptr; };
  VCHECK(switch_on(r28_env_with("VGPU_HOST_GPU_LAUNCH", none)));
  VCHECK(r28_default_on("VGPU_HOST_GPU_LAUNCH"));
  const auto dflt0 = [](const char* n) -> const char* { return std::strcmp(n, "VGPU_HOST_GPU_DEFAULTS") == 0 ? "0" : nullptr; };
  VCHECK(!switch_on(r28_env_with("VGPU_HOST_GPU_LAUNCH", dflt0)));
  const auto one = [](const char* n) -> const char* {
    return std::strcmp(n, "VGPU_HOST_GPU_LAUNCH") == 0 ? "1" : std::strcmp(n, "VGPU_HOST_GPU_DEFAULTS") == 0 ? "0" : nullptr;
  };
  VCHECK(switch_on(r28_env_with("VGPU_HOST_GPU_LAUNCH", one)));
  const auto zero = [](const char* n) -> const char* { return std::strcmp(n, "VGPU_HOST_GPU_LAUNCH") == 0 ? "0" : nullptr; };
  VCHECK(!switch_on(r28_env_with("VGPU_HOST_GPU_LAUNCH", zero)));
}

namespace {
int g_real_calls = 0;
int g_real_answer = 0;
void* g_last_set = nullptr;
int real_set(void* c) {
  ++g_real_calls;
  g_last_set = c;
  return g_real_answer;
}
}  // namespace

VTEST(set_current_is_called_once_per_thread_and_context) {
  CurrentNote::forget();
  g_real_calls = 0;
  g_real_answer = 0;
  int x = 0, y = 0;
  void* const cx = &x;
  void* const cy = &y;
  bool skipped = true;
  VCHECK(CurrentNote::set(cx, real_set, &skipped) == 0 && !skipped && g_real_calls == 1 && g_last_set == cx);
  VCHECK(CurrentNote::set(cx, real_set, &skipped) == 0 && skipped && g_real_calls == 1);
  VCHECK(CurrentNote::set(cx, real_set, &skipped) == 0 && skipped && g_real_calls == 1);
  VCHECK(CurrentNote::set(cy, real_set, &skipped) == 0 && !skipped && g_real_calls == 2 && g_last_set == cy);   // (another runtime's context)
  VCHECK(CurrentNote::set(cx, real_set, &skipped) == 0 && !skipped && g_real_calls == 3 && g_last_set == cx);
  VCHECK(CurrentNote::set(nullptr, real_set, &skipped) == 0 && !skipped && g_real_calls == 4);   // (no context: always the driver's)
  VCHECK(CurrentNote::set(nullptr, real_set, &skipped) == 0 && !skipped && g_real_calls == 5);
  CurrentNote::forget();
}

VTEST(a_failed_set_is_not_noted) {
  CurrentNote::forget();
  g_real_calls = 0;
  int x = 0;
  bool skipped = true;
  g_real_answer = 201;   // (CUDA_ERROR_INVALID_CONTEXT)
  VCHECK(CurrentNote::set(&x, real_set, &skipped) == 201 && !skipped);
  VCHECK(CurrentNote::set(&x, real_set, &skipped) == 201 && !skipped && g_real_calls == 2);
  g_real_answer = 0;
  VCHECK(CurrentNote::set(&x, real_set, &skipped) == 0 && !skipped && g_real_calls == 3);
  VCHECK(CurrentNote::set(&x, real_set, &skipped) == 0 && skipped && g_real_calls == 3);
  CurrentNote::forget();
}

VTEST(the_note_is_per_thread) {
  CurrentNote::forget();
  g_real_calls = 0;
  g_real_answer = 0;
  int x = 0;
  bool skipped = true;
  VCHECK(CurrentNote::set(&x, real_set, &skipped) == 0 && !skipped);
  int other_calls = 0;
  bool first_skipped = true, second_skipped = false;
  std::thread t([&] {   // (no VCHECK in the thread: a failure there could not be reported)
    CurrentNote::set(&x, [&](void*) { ++other_calls; return 0; }, &first_skipped);
    CurrentNote::set(&x, [&](void*) { ++other_calls; return 0; }, &second_skipped);
  });
  t.join();
  VCHECK(!first_skipped);   // (a new thread has no context noted: the driver's call is made)
  VCHECK(second_skipped);
  VCHECK(other_calls == 1);
  VCHECK(CurrentNote::set(&x, real_set, &skipped) == 0 && skipped && g_real_calls == 1);
  CurrentNote::forget();
}

VTEST(the_exit_line) {
  Counts c;
  c.setcur_skipped = 4;
  c.setcur_made = 5;
  c.walks = 6;
  c.walks_skipped = 7;
  char line[256];
  summary_line(true, c, line, sizeof line);
  VCHECK(std::string(line) == "host_gpu_launch: on=1 setcur_skipped=4 setcur_made=5 keep_walks=6 keep_walks_skipped=7");
}

VTEST_MAIN
