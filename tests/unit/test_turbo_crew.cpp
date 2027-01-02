// Round 39 (part h), patch 0248 (docs/cpuollama-r39.md): crew(n, body) (include/vgpu/exec/crew.hpp), the threads of the small host kernels. Every body runs
// once whatever n is and whether the threads are awake or asleep; a body has the caller's rounding mode; callers at the same time, a body that
// calls crew(), and a fork child get their bodies run too.
#include <atomic>
#include <cfenv>
#include <chrono>
#include <cstdint>
#include <thread>
#include <vector>
#if defined(__linux__)
#include <sys/wait.h>
#include <unistd.h>
#endif

#include "vgpu/exec/crew.hpp"
#include "vtest.hpp"

#if defined(__SANITIZE_THREAD__)
// crew_in_a_fork_child starts threads in a fork's child, which ThreadSanitizer ends the process for unless told not to
extern "C" const char* __tsan_default_options() { return "die_after_fork=0"; }
#endif

namespace {
using vgpu::exec::crewns::crew;

// The number of indices below n that did not run exactly once.
int wrong(unsigned n) {
  std::vector<std::atomic<int>> ran(n);
  crew(n, [&](unsigned i) { ran[i].fetch_add(1); });
  int bad = 0;
  for (const auto& r : ran) bad += r.load() != 1;
  return bad;
}
}  // namespace

VTEST(crew_every_body_once) {
  for (unsigned n : {0u, 1u, 2u, 3u, 16u, 40u, 256u, 300u}) VCHECK_EQ(wrong(n), 0);
  int bad = 0;
  for (int k = 0; k < 20000; ++k) bad += wrong(2 + static_cast<unsigned>(k) % 15);
  VCHECK_EQ(bad, 0);
}

VTEST(crew_after_a_sleep) {
  int bad = 0;
  for (int k = 0; k < 200; ++k) {
    std::this_thread::sleep_for(std::chrono::microseconds(k % 4 * 300));   // past the threads' polling, or not
    bad += wrong(8);
  }
  VCHECK_EQ(bad, 0);
}

VTEST(crew_items_from_a_counter) {
  for (int k = 0; k < 2000; ++k) {
    std::atomic<uint64_t> next{0}, sum{0};
    crew(8, [&](unsigned) {
      for (uint64_t i; (i = next.fetch_add(1)) < 1000;) sum.fetch_add(i);
    });
    VCHECK_EQ(sum.load(), uint64_t{499500});
  }
}

VTEST(crew_rounding_mode_of_the_caller) {
  std::atomic<int> other{0};
  std::fesetround(FE_UPWARD);
  for (int k = 0; k < 100; ++k) crew(8, [&](unsigned) { other += std::fegetround() != FE_UPWARD; });
  std::fesetround(FE_TONEAREST);
  for (int k = 0; k < 100; ++k) crew(8, [&](unsigned) { other += std::fegetround() != FE_TONEAREST; });
  VCHECK_EQ(other.load(), 0);
}

VTEST(crew_callers_together_and_nested) {
  std::atomic<int> bad{0};
  std::vector<std::thread> callers;
  for (int t = 0; t < 4; ++t)
    callers.emplace_back([&] {
      for (int k = 0; k < 500; ++k) bad += wrong(5);
    });
  for (std::thread& t : callers) t.join();
  crew(4, [&](unsigned) { bad += wrong(3); });
  VCHECK_EQ(bad.load(), 0);
}

#if defined(__linux__)
VTEST(crew_in_a_fork_child) {
  VCHECK_EQ(wrong(8), 0);
  const pid_t child = fork();
  if (child == 0) _exit(wrong(8) == 0 && wrong(3) == 0 ? 0 : 1);
  int status = -1;
  VCHECK_EQ(waitpid(child, &status, 0), child);
  VCHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
  VCHECK_EQ(wrong(8), 0);
}
#endif

VTEST_MAIN
