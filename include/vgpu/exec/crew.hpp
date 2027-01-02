// Turbo (patch 0248, docs/cpuollama-r39.md): host threads for the host kernels of an Ollama decode step, which come some 600 a token, most of them
// with 5 to 100 us of work. worker_pool.hpp's run_parallel is right for a grid the interpreter runs (every body on a thread of its own, all alive
// at once, the caller waiting), and costs such a kernel about 0.3 ms: each sleeping worker is woken by the caller, one futex after the other, the
// caller does no work, and it waits for every worker, those too that start after the work is done.
//
// Here crew(n, body) calls body(0) .. body(n - 1), each once, and
//   - the caller runs bodies as well and returns when all have returned; a body nobody has started when the caller is free is the caller's, so a
//     thread that wakes late is never waited for;
//   - a thread that wakes wakes two more while there are bodies left, so the caller pays for two;
//   - threads poll for kSpinUs after their last job before they sleep.
// So a body must not wait for another body: the bodies here take their items from a shared counter.
//
// What is as in the pool: a body has the caller's floating-point environment; a fork child makes a crew of its own; no exception leaves a body
// here (the bodies catch; one that does not ends the process). A second caller at the same time, or a body that calls crew(), uses the pool.
#pragma once
#include <atomic>
#include <cfenv>
#include <chrono>
#include <climits>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <system_error>
#include <thread>
#include <type_traits>
#include <vector>

#include "vgpu/exec/worker_pool.hpp"
#include "vgpu/memo.hpp"
#if defined(__linux__)
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace vgpu::exec::crewns {

#if defined(__linux__)
inline void relax() {
#if defined(__x86_64__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  asm volatile("yield" ::: "memory");
#endif
}
inline void futex_wait(std::atomic<uint32_t>& w, uint32_t seen) { syscall(SYS_futex, reinterpret_cast<uint32_t*>(&w), FUTEX_WAIT_PRIVATE, seen, nullptr, nullptr, 0); }
inline void futex_wake(std::atomic<uint32_t>& w, int n) { syscall(SYS_futex, reinterpret_cast<uint32_t*>(&w), FUTEX_WAKE_PRIVATE, n, nullptr, nullptr, 0); }

constexpr unsigned kMost = 256;   // threads
constexpr int kSpinUs = 200;

struct Crew {
  using Clock = std::chrono::steady_clock;
  const pid_t pid = getpid();
  std::vector<std::thread> threads;   // the caller's, under `busy`
  std::atomic<bool> busy{false};
  std::atomic<bool> quit{false};
  // The job: its number << 32 | bodies << 16 | the next one to start. A body is claimed by a compare-exchange, so a claim is always of the job
  // whose fields are below: the caller does not leave before `done` says that every claimed body has returned.
  alignas(64) std::atomic<uint64_t> ticket{0};
  alignas(64) std::atomic<uint32_t> done{0};
  alignas(64) std::atomic<uint32_t> bell{0};   // rung for the sleepers
  std::atomic<int> asleep{0};
  void (*fn)(void*, unsigned) = nullptr;
  void* ctx = nullptr;
  std::fenv_t env;

  static bool open(uint64_t t) { return (t & 0xFFFF) < (t >> 16 & 0xFFFF); }
  // Runs one body of the job at hand; false: none is left.
  bool one(bool worker) {
    uint64_t t = ticket.load(std::memory_order_acquire);
    while (open(t)) {
      if (!ticket.compare_exchange_weak(t, t + 1, std::memory_order_acq_rel, std::memory_order_acquire)) continue;
      if (worker) std::fesetenv(&env);
      fn(ctx, static_cast<unsigned>(t & 0xFFFF));
      done.fetch_add(1, std::memory_order_release);
      return true;
    }
    return false;
  }
  void wake(int n) {
    if (asleep.load(std::memory_order_seq_cst) <= 0) return;
    bell.fetch_add(1, std::memory_order_seq_cst);
    futex_wake(bell, n);
  }
  static int spin_us() {
    static const int us = [] { const char* v = std::getenv("VGPU_TURBO_CREW_SPIN_US"); return v && *v ? std::atoi(v) : kSpinUs; }();
    return us;
  }
  void work() {
    vgpu::memo::t_scope = vgpu::memo::kEngine;   // (as the pool's workers)
    for (;;) {
      while (one(true)) {}
      const auto until = Clock::now() + std::chrono::microseconds(spin_us());
      unsigned k = 0;
      bool more = false;
      while (!(more = open(ticket.load(std::memory_order_acquire)))) {
        if (quit.load(std::memory_order_relaxed)) return;
        relax();
        if ((++k & 31) == 0 && Clock::now() > until) break;
      }
      if (more) continue;
      const uint32_t seen = bell.load(std::memory_order_seq_cst);
      asleep.fetch_add(1, std::memory_order_seq_cst);
      if (!open(ticket.load(std::memory_order_seq_cst)) && !quit.load(std::memory_order_seq_cst)) futex_wait(bell, seen);
      asleep.fetch_sub(1, std::memory_order_seq_cst);
      if (open(ticket.load(std::memory_order_acquire))) wake(2);
    }
  }
  void grow(unsigned n) {
    if (threads.size() >= n) return;
    // Asynchronous signals are the program's threads' affair; the faults a body can make stay deliverable (the write watch has a handler).
    sigset_t all, old;
    sigfillset(&all);
    for (int s : {SIGSEGV, SIGBUS, SIGFPE, SIGILL, SIGTRAP}) sigdelset(&all, s);
    pthread_sigmask(SIG_SETMASK, &all, &old);
    try {
      while (threads.size() < n) threads.emplace_back([this] { work(); });
    } catch (const std::system_error&) {   // no thread to be had: the caller does the rest
    }
    pthread_sigmask(SIG_SETMASK, &old, nullptr);
  }
  void run(unsigned n, void (*f)(void*, unsigned), void* c) {
    grow(n - 1);
    fn = f, ctx = c;
    std::fegetenv(&env);
    done.store(0, std::memory_order_relaxed);
    const uint64_t number = (ticket.load(std::memory_order_relaxed) >> 32) + 1;
    ticket.store(number << 32 | uint64_t{n} << 16, std::memory_order_seq_cst);
    wake(2);
    while (one(false)) {}
    for (unsigned k = 1; done.load(std::memory_order_acquire) != n; ++k) {
      relax();
      if ((k & 4095) == 0) std::this_thread::yield();   // (a body's thread may want this CPU)
    }
  }
  void leave() {
    quit.store(true, std::memory_order_seq_cst);
    bell.fetch_add(1, std::memory_order_seq_cst);
    futex_wake(bell, INT_MAX);
    for (std::thread& t : threads) t.join();
  }
};

// This process's crew. As the pool's holder: a fork child leaves its parent's alone (the threads are not there), and a crew in use at exit is left.
struct Holder {
  std::atomic<Crew*> crew{nullptr};
  ~Holder() {
    Crew* c = crew.load();
    if (c && c->pid == getpid() && !c->busy.exchange(true)) c->leave(), delete c;
  }
};
inline Crew& mine() {
  static Holder h;
  Crew* c = h.crew.load(std::memory_order_acquire);
  const pid_t me = getpid();
  while (!c || c->pid != me) {
    Crew* const fresh = new Crew;
    if (h.crew.compare_exchange_strong(c, fresh, std::memory_order_acq_rel, std::memory_order_acquire)) return *fresh;   // (a parent's stays, unused)
    delete fresh;
  }
  return *c;
}

template <class Body>
void crew(unsigned n, Body&& body) {
  if (n <= 1) {
    if (n) body(0u);
    return;
  }
  Crew& c = mine();
  if (n > kMost || c.busy.exchange(true, std::memory_order_acquire)) return vgpu::exec::run_parallel(n, body);
  c.run(n, [](void* x, unsigned t) { (*static_cast<std::remove_reference_t<Body>*>(x))(t); }, const_cast<void*>(static_cast<const void*>(&body)));
  c.busy.store(false, std::memory_order_release);
}
#else
template <class Body>
void crew(unsigned n, Body&& body) {
  vgpu::exec::run_parallel(n, body);
}
#endif

}  // namespace vgpu::exec::crewns
