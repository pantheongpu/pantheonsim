// The worker pool's hand-off of a task (amd/src/gcn_pool.hpp, Worker::start): the launching thread raises the worker's
// flag and calls notify_one(). notify_one() first looks whether anybody sleeps, and does nothing when it sees nobody.
// A store weaker than seq_cst may become visible to other threads after that look, so a worker that goes to sleep in
// between still reads the old flag and sleeps with its task waiting: the launch never returns.
//
// On a real CPU the gap is rarely open long enough, so a test that only launches a lot passes nearly always with the
// bug in place. Here the pool is compiled against its own std::atomic, which does what the C++ memory model allows a
// CPU to do, every time: a store that is not seq_cst stays with the thread that made it until that thread's next
// atomic operation or lock, and notify looks for a sleeper before it lets such a store out, giving the other threads
// time to go to sleep. The pool's code is the shipped header, unchanged.
#include <atomic>
#include <cfenv>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <system_error>
#include <thread>
#include <type_traits>
#include <vector>

#include <pthread.h>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

#include "vtest.hpp"

// Everything of std, with atomic, mutex and atomic_thread_fence replaced (a name declared here hides std's).
namespace late_std {
using namespace std;

std::atomic<unsigned> stores_held_over_a_notify{0};

// The one store this thread has made and not let out. (Stores leave in order, so a second one lets the first out.)
struct Held {
  void (*out)(void* object, uint64_t value) = nullptr;
  void* object = nullptr;
  uint64_t value = 0;
};
inline thread_local Held held;
inline void let_out() {
  if (!held.out) return;
  const Held h = held;
  held = {};
  h.out(h.object, h.value);
}

inline void atomic_thread_fence(memory_order order) {
  if (order == memory_order_seq_cst) let_out();
  std::atomic_thread_fence(order);
}

class mutex {
 public:
  void lock() {
    let_out();
    m_.lock();
  }
  void unlock() {
    let_out();
    m_.unlock();
  }

 private:
  std::mutex m_;
};

template <class T>
class atomic {
  static_assert(sizeof(T) <= sizeof(uint64_t) && is_trivially_copyable_v<T>);

 public:
  constexpr atomic() noexcept : v_() {}
  constexpr atomic(T v) noexcept : v_(v) {}

  T load(memory_order = memory_order_seq_cst) const {
    if (held.object == this) let_out();   // (a thread sees its own stores)
    return v_.load();
  }
  void store(T v, memory_order order = memory_order_seq_cst) {
    let_out();
    if (order == memory_order_seq_cst) {
      v_.store(v);
      return;
    }
    held.object = this;
    held.value = 0;
    std::memcpy(&held.value, &v, sizeof v);
    held.out = [](void* object, uint64_t value) {
      T t;
      std::memcpy(&t, &value, sizeof t);
      static_cast<atomic*>(object)->v_.store(t);
    };
  }
  T exchange(T v, memory_order = memory_order_seq_cst) {
    let_out();
    return v_.exchange(v);
  }
  T fetch_add(T v, memory_order = memory_order_seq_cst) {
    let_out();
    return v_.fetch_add(v);
  }
  T fetch_sub(T v, memory_order = memory_order_seq_cst) {
    let_out();
    return v_.fetch_sub(v);
  }
  bool compare_exchange_strong(T& expected, T v, memory_order = memory_order_seq_cst) {
    let_out();
    return v_.compare_exchange_strong(expected, v);
  }

  // As a futex: the value is compared and the thread put to sleep in one step, and only a notify ends the sleep.
  void wait(T old, memory_order = memory_order_seq_cst) {
    let_out();
    waiters_.fetch_add(1);
    {
      std::unique_lock<std::mutex> lock(m_);
      while (v_.load() == old) {
        const uint64_t seen = wakes_;
        asleep_.fetch_add(1);
        cv_.wait(lock, [&] { return wakes_ != seen; });
        asleep_.fetch_sub(1);
      }
    }
    waiters_.fetch_sub(1);
  }
  void notify_one() { notify_all(); }   // (one waiter at most in the pool)
  void notify_all() {
    const bool anybody = waiters_.load() != 0;
    if (held.object == this) {
      stores_held_over_a_notify.fetch_add(1);
      // The store is still on its way: time for a waiter to read the old value and sleep. (Bounded: there may be none.)
      const auto until = chrono::steady_clock::now() + chrono::seconds(20);
      while (asleep_.load() == 0 && chrono::steady_clock::now() < until) this_thread::sleep_for(chrono::microseconds(50));
      let_out();
    }
    if (!anybody) return;
    std::lock_guard<std::mutex> lock(m_);
    ++wakes_;
    cv_.notify_all();
  }

 private:
  std::atomic<T> v_;
  std::atomic<uint32_t> waiters_{0}, asleep_{0};
  std::mutex m_;
  std::condition_variable cv_;
  uint64_t wakes_ = 0;
};
}  // namespace late_std

// (Every standard header the pool uses is included above, so this renames only what the pool itself says.)
#define std late_std
#include "../../src/gcn_pool.hpp"
#undef std

namespace {

// Runs body on a thread of its own; false if it has not returned after `seconds`.
template <class F>
bool returns_within(int seconds, F body) {
  struct State {
    std::mutex m;
    std::condition_variable cv;
    bool done = false;
  };
  auto s = std::make_shared<State>();
  std::thread([s, body] {
    body();
    std::lock_guard<std::mutex> lock(s->m);
    s->done = true;
    s->cv.notify_all();
  }).detach();
  std::unique_lock<std::mutex> lock(s->m);
  return s->cv.wait_for(lock, std::chrono::seconds(seconds), [&] { return s->done; });
}

[[noreturn]] void hung(const char* what) {
  // The launching thread is stuck for good, so there is nothing to clean up and no other case to run.
  std::printf("[ FAIL ] %s: a launch did not return; a worker sleeps with its task waiting\n", what);
  std::fflush(stdout);
  std::_Exit(1);
}

}  // namespace

// The model itself: with a release store the wake-up is lost, with a seq_cst one it is not. Without this the cases
// below could pass because the model had stopped modelling anything.
VTEST(the_model_loses_the_wakeup_of_a_release_store_and_keeps_that_of_a_seq_cst_one) {
  for (const bool strong : {false, true}) {
    struct Flag {
      late_std::atomic<uint32_t> go{0};
      std::atomic<bool> woke{false};
    };
    auto f = std::make_shared<Flag>();
    std::atomic<bool> sent{false};
    // The waiter starts once the notifying thread has looked for sleepers and found none.
    const unsigned before = late_std::stores_held_over_a_notify.load();
    std::thread waiter([f, before, strong, &sent] {
      while (strong ? !sent.load() : late_std::stores_held_over_a_notify.load() == before) std::this_thread::yield();
      f->go.wait(0);
      f->woke = true;
    });
    f->go.store(1, strong ? std::memory_order_seq_cst : std::memory_order_release);
    f->go.notify_one();
    sent = true;
    if (strong) {
      waiter.join();
      VCHECK(f->woke.load());
      VCHECK_EQ(late_std::stores_held_over_a_notify.load(), before);
    } else {
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
      const bool lost = !f->woke.load();
      f->go.notify_one();   // (the flag is out now, and a second notify finds the sleeper)
      waiter.join();
      VCHECK(lost);
    }
  }
}

VTEST(a_worker_about_to_sleep_does_not_miss_its_task) {
  std::atomic<unsigned> ran{0};
  const unsigned kLaunches = 200, kTasks = 4;
  if (!returns_within(30, [&ran] {
        for (unsigned l = 0; l < kLaunches; ++l) vgpu::amd::pool::run(kTasks, [&ran](unsigned) { ++ran; });
      }))
    hung("one launching thread");
  VCHECK_EQ(ran.load(), kLaunches * kTasks);
}

VTEST(nor_with_several_threads_launching) {
  std::atomic<unsigned> ran{0};
  const unsigned kThreads = 4, kLaunches = 100, kTasks = 4;
  if (!returns_within(30, [&ran] {
        std::vector<std::thread> threads;
        for (unsigned t = 0; t < kThreads; ++t)
          threads.emplace_back([&ran] {
            for (unsigned l = 0; l < kLaunches; ++l) vgpu::amd::pool::run_together(kTasks, [&ran](unsigned) { ++ran; });
          });
        for (std::thread& t : threads) t.join();
      }))
    hung("several launching threads");
  VCHECK_EQ(ran.load(), kThreads * kLaunches * kTasks);
}

VTEST_MAIN
