// Round 39 part P4 (docs/amdcard-r39.md, patch 0241): a launch spread over the AMD simulator's thread pool must wake every worker it hands a task to. A worker
// that was just going to sleep could miss the wake-up, and the launch then waited for ever. The launches come 0 to 900 spin turns apart, around the 400 after
// which a worker sleeps. It is a race, so a PASS does not prove the fix: without it this failed in 3 of 6 runs beside other work on the machine (programs
// using an AMD card), and in 0 of 10 on the same machine without it. With the fix: 0 of 16.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>

#include "../../amd/src/gcn_pool.hpp"
#include "vtest.hpp"

VTEST(no_worker_sleeps_through_its_wake_up) {
  std::atomic<uint64_t> launches{0}, tasks{0};
  std::atomic<bool> stop{false}, ended{false};
  std::thread([&] {
    uint64_t x = 88172645463325252ull;
    while (!stop) {
      x ^= x << 13; x ^= x >> 7; x ^= x << 17;
      for (unsigned t = x % 900; t; --t) vgpu::amd::pool::cpu_relax();
      vgpu::amd::pool::run(8, [&](unsigned) { tasks.fetch_add(1, std::memory_order_relaxed); });
      launches.fetch_add(1);
    }
    ended = true;
  }).detach();
  const auto t0 = std::chrono::steady_clock::now();
  uint64_t last = 0;
  auto moved = t0;
  while (!ended) {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    const auto now = std::chrono::steady_clock::now();
    if (const uint64_t n = launches; n != last) last = n, moved = now;
    if (now - moved > std::chrono::seconds(20)) {   // (the stuck thread uses this frame: end the process here)
      std::printf("FAIL: a launch waits for ever after %llu launches\n", static_cast<unsigned long long>(last));
      std::fflush(stdout);
      std::_Exit(1);
    }
    if (now - t0 > std::chrono::seconds(6)) stop = true;
  }
  VCHECK_EQ(tasks.load(), 8 * launches.load());
}

VTEST_MAIN
