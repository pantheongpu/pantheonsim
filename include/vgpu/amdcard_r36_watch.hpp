// Round 36 part O (docs/amdwatch-r36.md): a time limit for the calls the AMD card path (amd/src/amdcard_r30.inc) makes to the real card.
//
// ROCm's HIP waits for the card without a limit: hipDeviceSynchronize, a blocking hipMemcpy, hipMemMap, hipFree, a launch into a full queue, and its own
// teardown at exit. A kernel that never ends therefore held the simulated program for good. Here every such call is made by one helper thread
// (CardWorker), and the launching thread waits for it with a deadline. (hipStreamQuery in a loop would cover only the kernel, not the copies.)
//
// On expiry the helper thread is left where it is and the program never calls the card's HIP again. The path is write-through (the simulator's memory
// is written only after every byte of a launch has come back), so the simulator runs the launch from the memory it still holds.
//
// VGPU_HOST_GPU_AMD_WATCHDOG_S   not set: the limit is derived (WatchConfig::launch_limit); <seconds>: that limit for every launch and copy;
//                                0 or "off": no limit and no helper thread (the calls as before). It is a safety net, not a speed switch: read
//                                directly, so VGPU_HOST_GPU_DEFAULTS=0 leaves it on. Nothing here runs unless VGPU_HOST_GPU_AMD=1.
//
// No card in this header (tests/unit/test_turbo_amdwatch_r36.cpp).
#pragma once

#include <pthread.h>
#include <signal.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <system_error>
#include <thread>
#include <utility>

namespace vgpu::amdcard {

struct WatchConfig {
  bool on = true;
  double fixed_s = 0;            // > 0: VGPU_HOST_GPU_AMD_WATCHDOG_S gave the limit
  double floor_s = 30;           // no derived limit is shorter
  double guess_floor_s = 120;    // ... nor this, for a kernel known only by the static guess (its loops are not in its code size)
  double guess_cap_s = 600;      // the static guess can be many times too high: it never asks for more than this (the NVIDIA path's limit)
  double sim_factor = 4;         // times the simulator's time for the launch (the card is the faster side of a launch worth sending)
  double card_factor = 50;       // times the card's own recorded time for the shape
  double copy_bps = 50e6;        // a copy's allowance on top of the floor
  static constexpr double kMax = 1e7;   // seconds (four months): no overflow in the clock's arithmetic

  static WatchConfig parse(const char* v) {
    WatchConfig c;
    if (!v || !*v) return c;
    if (std::strcmp(v, "off") == 0) return c.on = false, c;
    char* end = nullptr;
    const double d = std::strtod(v, &end);
    if (!end || end == v || *end || !(d >= 0)) return c;   // (not a number, negative, or NaN: the derived limit)
    if (d == 0) c.on = false;
    else c.fixed_s = std::min(d, kMax);
    return c;
  }

  // The limit of one launch. sim_s: the simulator's time for it, `known` when that is measured or a GEMM's work, else the static guess;
  // card_s: the card's recorded time for the shape (< 0: none).
  double launch_limit(double sim_s, bool known, double card_s) const {
    if (fixed_s > 0) return fixed_s;
    const double sim = sim_s > 0 ? sim_factor * sim_s : 0, card = card_s > 0 ? card_factor * card_s : 0;
    if (known || card_s >= 0) return std::min(std::max({floor_s, known ? sim : 0.0, card}), kMax);
    return std::clamp(sim, guess_floor_s, guess_cap_s);
  }
  // Any other call: a copy or a clear of `bytes`, a mapping, a module load.
  double call_limit(uint64_t bytes) const { return fixed_s > 0 ? fixed_s : floor_s + static_cast<double>(bytes) / copy_bps; }
  // The card's start (ROCm's first initialisation reads its libraries from disk): never shorter than the floor.
  double start_limit() const { return std::max(floor_s, fixed_s); }
};

// The helper thread. run() from one thread at a time (the card path holds Card::mu).
class CardWorker {
 public:
  enum class End {
    Done,       // the job ran; *rc is its result (kThrew if it threw)
    Expired,    // it did not end in time: the worker is dead and the job may still be running, so what it touches must stay alive
    Gone,       // the worker was already dead, or belongs to the process this one was forked from: the job did not run
    NoThread,   // no thread could be made: the job did not run
  };
  static constexpr int kThrew = -1000;

  CardWorker() : s_(std::make_shared<State>()) {}

  End run(std::function<int()> job, double limit_s, int* rc) {
    State& s = *s_;
    if (s.dead.load(std::memory_order_acquire)) return End::Gone;
    if (s.pid && s.pid != ::getpid()) return End::Gone;
    if (!s.pid && !spawn()) return End::NoThread;
    const uint64_t n = s.posted.load(std::memory_order_relaxed) + 1;
    {
      std::lock_guard<std::mutex> g(s.mu);
      s.job = std::move(job);
      s.posted.store(n, std::memory_order_release);
      if (s.asleep) s.work.notify_one();
    }
    if (!spin([&] { return s.finished.load(std::memory_order_acquire) == n; }, kWaitSpin)) {
      std::unique_lock<std::mutex> lk(s.mu);
      const auto done = [&] { return s.finished.load(std::memory_order_relaxed) == n; };
      // In quarters: a process that was stopped (SIGSTOP, a debugger) finds one quarter gone when it goes on, not the whole limit.
      const std::chrono::duration<double> spun(kWaitSpin), quarter(std::max(std::min(limit_s, WatchConfig::kMax) - spun.count(), 0.0) / 4);
      s.waiting = true;
      for (int i = 0; i < 4 && !done(); ++i) s.done.wait_for(lk, std::chrono::duration_cast<std::chrono::nanoseconds>(quarter), done);
      s.waiting = false;
      if (!done()) {
        s.dead.store(true, std::memory_order_release);
        return End::Expired;
      }
    }
    *rc = s.rc;
    return End::Done;
  }

  // A job is running (or never came back). Any thread.
  bool busy() const { return s_->finished.load(std::memory_order_acquire) != s_->posted.load(std::memory_order_acquire); }
  bool dead() const { return s_->dead.load(std::memory_order_acquire); }

 private:
  struct State {
    std::mutex mu;
    std::condition_variable work, done;
    std::function<int()> job;
    std::atomic<uint64_t> posted{0}, finished{0};
    std::atomic<bool> dead{false};
    int rc = 0;
    bool asleep = false, waiting = false;   // under mu: who needs a wake
    pid_t pid = 0;                          // the process the thread is in
  };

  // A spin before sleeping: a sleeping core can take 0.1-0.2 ms to wake (measured: docs/amdwatch-r36.md), more than a short launch takes. The launching
  // thread, which has nothing else to do, spins up to kWaitSpin, the helper between two jobs up to kIdleSpin; both give the core up to anyone who wants it.
  static constexpr std::chrono::microseconds kWaitSpin{5000}, kIdleSpin{1000};
  template <class Ready>
  static bool spin(const Ready& ready, std::chrono::microseconds limit) {
    static const bool alone = std::thread::hardware_concurrency() < 2;
    if (ready()) return true;
    if (alone) return false;
    const auto until = std::chrono::steady_clock::now() + limit;
    do {
      for (int i = 0; i < 32; ++i) {
        if (ready()) return true;
#if defined(__x86_64__) || defined(__i386__)
        __builtin_ia32_pause();
#endif
      }
      std::this_thread::yield();
    } while (std::chrono::steady_clock::now() < until);
    return false;
  }

  bool spawn() {
    // The program's signal handlers stay on its own threads. (A fault's signal stays unblocked: blocked, it would skip the program's handler.)
    sigset_t block, old;
    sigfillset(&block);
    for (int f : {SIGSEGV, SIGBUS, SIGFPE, SIGILL, SIGABRT, SIGTRAP, SIGSYS}) sigdelset(&block, f);
    pthread_sigmask(SIG_SETMASK, &block, &old);
    bool ok = true;
    try {
      std::thread([s = s_] { loop(*s); }).detach();   // (the thread holds the state: it may outlive this object)
      s_->pid = ::getpid();
    } catch (const std::system_error&) {
      ok = false;
    }
    pthread_sigmask(SIG_SETMASK, &old, nullptr);
    return ok;
  }

  static void loop(State& s) {
    for (uint64_t seen = 0;;) {
      const auto posted = [&] { return s.posted.load(std::memory_order_acquire) != seen; };
      const bool soon = spin(posted, kIdleSpin);
      std::function<int()> job;
      {
        std::unique_lock<std::mutex> lk(s.mu);
        if (!soon) {
          s.asleep = true;
          s.work.wait(lk, posted);
          s.asleep = false;
        }
        job = std::move(s.job);
        s.job = nullptr;
      }
      ++seen;
      int rc;
      try {
        rc = job();
      } catch (...) {
        rc = kThrew;
      }
      std::unique_lock<std::mutex> lk(s.mu);
      if (s.dead.load(std::memory_order_relaxed)) {   // it came back after all, too late: nothing more is asked of the card
        lk.unlock();
        for (;;) ::pause();   // (`job` is never destroyed: the card may still use what it holds)
      }
      job = nullptr;
      s.rc = rc;
      s.finished.store(seen, std::memory_order_release);
      if (s.waiting) s.done.notify_one();
    }
  }

  std::shared_ptr<State> s_;
};

}  // namespace vgpu::amdcard
