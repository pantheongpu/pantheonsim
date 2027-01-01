// Round 33 part F (patch 0125, docs/allids-r33.md): VGPU_HOST_GPU_WARMLOCK (vgpu/host_gpu_r33_warmlock.hpp). The switch as r28_env reads it (a bug
// fix: on unless "0" or "off", VGPU_HOST_GPU_DEFAULTS=0 included) and the lock's shape: a warm product is enqueued with the runtime's lock held and
// waited for without it, so the launching thread is kept out of the card while the warm calls the library, and only then. No driver, no card.
#include <atomic>
#include <chrono>
#include <cstring>
#include <mutex>
#include <thread>

#include "vgpu/host_gpu_r33_warmlock.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

namespace {
const char* g_sw = nullptr;
const char* g_defaults = nullptr;
const char* fake(const char* n) {
  if (!std::strcmp(n, "VGPU_HOST_GPU_WARMLOCK")) return g_sw;
  if (!std::strcmp(n, "VGPU_HOST_GPU_DEFAULTS")) return g_defaults;
  return nullptr;
}
void set(const char* sw, const char* defaults = nullptr) { g_sw = sw, g_defaults = defaults; }

// The launching thread's side: true when it could take the lock while the warm was in `enqueue`.
bool other_thread_gets(std::mutex& mu) {
  bool got = false;
  std::thread t([&] {
    if (mu.try_lock()) {
      got = true;
      mu.unlock();
    }
  });
  t.join();
  return got;
}
}  // namespace

VTEST(the_fix_is_on_unless_set_to_0_or_off) {
  set(nullptr);
  VCHECK(r33wl::on(fake));
  set(nullptr, "0");   // (the old defaults had the race too: DEFAULTS=0 keeps the fix)
  VCHECK(r33wl::on(fake));
  set(nullptr, "off");
  VCHECK(r33wl::on(fake));
  set("1");
  VCHECK(r33wl::on(fake));
  set("");
  VCHECK(r33wl::on(fake));
  set("0");
  VCHECK(!r33wl::on(fake));
  set("off");
  VCHECK(!r33wl::on(fake));
  set("0", "0");
  VCHECK(!r33wl::on(fake));
}

VTEST(the_product_is_enqueued_with_the_lock_held_and_waited_for_without_it) {
  std::mutex mu;
  bool held_in_enqueue = true, held_in_wait = true;
  int seen = -1;
  const int r = r33wl::warm_product(true, mu, [&] { held_in_enqueue = !other_thread_gets(mu); return 7; },
                                    [&](int x) { seen = x; held_in_wait = !other_thread_gets(mu); });
  VCHECK(r == 7 && seen == 7);
  VCHECK(held_in_enqueue);
  VCHECK(!held_in_wait);
  VCHECK(other_thread_gets(mu));   // (released afterwards)
}

VTEST(off_the_warm_takes_no_lock) {
  std::mutex mu;
  bool held_in_enqueue = true;
  const int r = r33wl::warm_product(false, mu, [&] { held_in_enqueue = !other_thread_gets(mu); return 0; }, [](int) {});
  VCHECK(r == 0);
  VCHECK(!held_in_enqueue);
}

VTEST(a_launching_thread_waits_for_the_enqueue_and_not_for_the_card) {
  // The warm holds the lock while it enqueues (a slow library call: its kernel's load); a card call of the launching thread made meanwhile waits for it.
  // The warm's wait for the card is made without the lock: a card call made then goes ahead.
  std::mutex mu;
  std::atomic<int> stage{0};
  std::atomic<bool> waited_in_enqueue{false}, free_in_wait{false};
  std::thread warm([&] {
    r33wl::warm_product(true, mu, [&] {
      stage = 1;
      std::this_thread::sleep_for(std::chrono::milliseconds(30));
      stage = 2;
      return 0;
    }, [&](int) {
      stage = 3;
      std::this_thread::sleep_for(std::chrono::milliseconds(30));
      stage = 4;
    });
  });
  while (stage.load() < 1) std::this_thread::yield();
  {
    std::lock_guard<std::mutex> g(mu);   // (the launching thread's next card call)
    waited_in_enqueue = stage.load() >= 2;
  }
  while (stage.load() < 3) std::this_thread::yield();
  {
    std::lock_guard<std::mutex> g(mu);
    free_in_wait = stage.load() < 4;
  }
  warm.join();
  VCHECK(waited_in_enqueue.load());
  VCHECK(free_in_wait.load());
}

VTEST_MAIN
