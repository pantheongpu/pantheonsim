// Round 33 part B (patch 0122, docs/parseahead-r33.md): the simulator's PTX front end for the kernels the card runs.
//
// docs/prefill-r31.md: 545 of the 710 ms of Ollama's first request (llama3.1:8b, RTX PRO 6000, no LOAD record) is first use of a module or kernel,
// after LOAD and LOADALL have done all the card's text work ahead. What is left is the simulator's own front end on the launching thread: the
// fatbin's PTX decompressed for the simulator (extract_registered_ptx), Device::load_module (the module cut into pieces, its declarations parsed),
// lazy_function (a kernel's PTX parsed the first time it is looked up) and analyze_registers (the register estimate the launch checks read).
//
// VGPU_HOST_GPU_PARSEAHEAD_STATS=1 times each of those parts (wall time, outermost call only, any thread) and prints
//   host_gpu_parseahead: on extract=n/s/MiB load=n/s/MiB lazy_mods lazy_entries parse=n/s regs=n/s check=n/s ...
// at exit (src/runtime/host_gpu.cpp's summary). Nothing else changes. No driver here.
#pragma once

#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

#include "vgpu/host_gpu_r28_defaults.hpp"

namespace vgpu::hostgpu::r33pa {

inline bool on_value(const char* v) { return v && *v && !(v[0] == '0' && !v[1]) && std::strcmp(v, "off") != 0; }
// VGPU_HOST_GPU_PARSEAHEAD (read through r28_env; a 0090 default since round 34 part C, docs/pickdef-r34.md: on unless "0"/"off" or
// VGPU_HOST_GPU_DEFAULTS=0).
inline bool on(const char* (*get)(const char*)) { return on_value(r28_env_with("VGPU_HOST_GPU_PARSEAHEAD", get)); }
inline bool switch_on() {
  static const bool v = on_value(r28_env("VGPU_HOST_GPU_PARSEAHEAD"));
  return v;
}
// Its two parts. _PICK (extract_registered_ptx decompresses only the image it picks): on with the switch unless set to "0". _POOL (a lazy module's
// kernels parsed by the workers): only when set to "1" as well; the A/B (docs/parseahead-r33.md) found the workers' 16 CPU-seconds over a model's 1,594
// kernels, of which it uses 36, slow the long prompts that run while they parse.
inline bool pick_on() {
  static const bool v = [] {
    const char* p = std::getenv("VGPU_HOST_GPU_PARSEAHEAD_PICK");
    return switch_on() && !(p && p[0] == '0' && !p[1]);
  }();
  return v;
}
inline bool pool_on() {
  static const bool v = switch_on() && on_value(std::getenv("VGPU_HOST_GPU_PARSEAHEAD_POOL"));
  return v;
}
// Whether load_module offers a module's kernels: the switch, in turbo mode (runtime.cpp asks turbo_selected). A unit test sets this to stand in for
// turbo mode, which it cannot select (tests/unit/test_turbo_parseahead_r33.cpp).
inline std::atomic<bool>& test_turbo() {
  static std::atomic<bool> v{false};
  return v;
}
inline bool stats_on() {
  static const bool v = switch_on() || on_value(std::getenv("VGPU_HOST_GPU_PARSEAHEAD_STATS"));
  return v;
}
// VGPU_HOST_GPU_PARSEAHEAD_STATS=2: also a line per extract, load and parse call (`r33pa_ev <part> <start s> <seconds> <bytes>`, the start on
// CLOCK_MONOTONIC, the clock the measuring scripts stamp requests with), so the calls can be put in the request they fell in.
inline bool events_on() {
  static const bool v = [] {
    const char* s = std::getenv("VGPU_HOST_GPU_PARSEAHEAD_STATS");
    return s && s[0] == '2' && !s[1];
  }();
  return v;
}

// The parts timed.
enum Part : int {
  kExtract = 0,   // extract_registered_ptx: the simulator's PTX of a registered fatbin (decompressed, or taken from PARSE1's store)
  kLoad,          // Device::load_module: pieces, declarations parsed, module installed
  kParse,         // Device::lazy_function: a kernel's PTX parsed (its children included)
  kRegs,          // analyze_registers, from kernel_resources (the first time a kernel's estimate is asked for)
  kCheck,         // Device::check_launch under turbo (the launch checks before the card is asked; kRegs is inside it)
  kParts
};
inline const char* part_name(int p) {
  static const char* const n[kParts] = {"extract", "load", "parse", "regs", "check"};
  return p >= 0 && p < kParts ? n[p] : "?";
}

struct Stats {
  std::atomic<uint64_t> n[kParts] = {}, ns[kParts] = {}, bytes[kParts] = {};
  std::atomic<uint64_t> lazy_modules{0}, lazy_entries{0}, whole_modules{0};
  std::atomic<uint64_t> taken{0}, waited{0}, wait_ns{0}, self{0};
  std::atomic<uint64_t> fill_one{0}, fill_cubin{0}, fill_all{0}, fill_sim{0};   // (round 34, patch 0144: the card's fill under _PICK: one PTX image read, a cubin won, every image; the one image also kept for the simulator's walk)
  std::atomic<uint64_t> picked{0};   // (extract_registered_ptx under the switch: only the picked image decompressed, extract_ptx_picked)   // (lazy_function under the switch: a worker's result taken, waited for, or parsed itself)
};
inline Stats& stats() {
  static Stats s;
  return s;
}

inline uint64_t now_ns() {
  return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
}

// Times one call of a part; a call inside another of the same part on the same thread is not counted again (lazy_function parses the kernels a
// kernel launches from inside itself).
class Timer {
 public:
  explicit Timer(Part p) : p_(p) {
    if (!stats_on() || depth()[p_]++) return;
    live_ = true;
    t0_ = now_ns();
  }
  ~Timer() {
    if (!stats_on()) return;
    --depth()[p_];
    if (!live_) return;
    Stats& s = stats();
    s.n[p_].fetch_add(1, std::memory_order_relaxed);
    s.ns[p_].fetch_add(now_ns() - t0_, std::memory_order_relaxed);
    s.bytes[p_].fetch_add(bytes, std::memory_order_relaxed);
    if (events_on() && p_ <= kParse) {
      const uint64_t t1 = now_ns();
      std::fprintf(stderr, "r33pa_ev %s %.6f %.6f %llu\n", part_name(p_), t0_ * 1e-9, (t1 - t0_) * 1e-9, static_cast<unsigned long long>(bytes));
    }
  }
  Timer(const Timer&) = delete;
  Timer& operator=(const Timer&) = delete;
  uint64_t bytes = 0;   // (the caller sets it: the PTX bytes the call handled)

 private:
  static int* depth() {
    thread_local int d[kParts] = {};
    return d;
  }
  Part p_;
  bool live_ = false;
  uint64_t t0_ = 0;
};

// ---- the workers (VGPU_HOST_GPU_PARSEAHEAD=1) ----------------------------------------------------------------------------------------------------
// When a large module is loaded (Device::load_module, lazily parsed), each of its kernels is offered to these workers, which parse it the way
// lazy_function would (the same source text) and compute its register estimate. lazy_function takes the result when it is ready, waits when a worker
// has it in hand, and parses itself when it is still queued (src/runtime/runtime.cpp). The workers never take the module's own lock.
// VGPU_HOST_GPU_PARSEAHEAD_THREADS: 1 to 16 (unset: half the cores, at most 4). VGPU_HOST_GPU_PARSEAHEAD_MIB: the PTX source the workers may parse
// over the process, in MiB (unset: 256); a kernel past it is not offered.
inline unsigned env_threads(const char* v, unsigned cores) {
  if (v && *v) {
    char* end = nullptr;
    const unsigned long n = std::strtoul(v, &end, 10);
    if (end != v && !*end) return static_cast<unsigned>(n < 1 ? 1 : n > 16 ? 16 : n);
  }
  const unsigned h = cores / 2;
  return h < 1 ? 1 : h > 4 ? 4 : h;
}
inline uint64_t env_budget(const char* v) {
  if (v && *v) {
    char* end = nullptr;
    const unsigned long long n = std::strtoull(v, &end, 10);
    if (end != v && !*end) return static_cast<uint64_t>(n) << 20;
  }
  return uint64_t{256} << 20;
}

inline uint64_t env_budget_later(const char* v) { return v && *v ? env_budget(v) : uint64_t{8} << 20; }   // (round 36 part R6, patch 0181)

struct PoolStats {
  uint64_t offered = 0, over_budget = 0, parsed = 0, failed = 0, dropped = 0;
  double work_s = 0;
};

class Pool {
 public:
  using Job = std::function<void()>;
  // The process's one, made at the first call and never destroyed (its threads may outlive main's statics; drain() leaves none working).
  static Pool& get() {
    static Pool* const p = new Pool;
    return *p;
  }
  // False: past the budget, or the process is ending; nothing was queued.
  bool submit(uint64_t bytes, Job j) {
    if (::getpid() != pid_) return false;   // (a forked copy of the process has no workers, and a lock a worker held at the fork stays held there)
    std::lock_guard<std::mutex> g(mu_);
    if (stopping_) return false;
    ++st_.offered;
    if (bytes > budget_left_) {
      ++st_.over_budget;
      return false;
    }
    budget_left_ -= bytes;
    queue_.push_back(std::move(j));
    if (threads_.size() < want_ && threads_.size() < queue_.size() + running_) threads_.emplace_back([this] { work(); });
    cv_.notify_one();
    return true;
  }
  // (round 36 part R6, patch 0181, VGPU_HOST_GPU_PARSENEXT) The same for a guess: taken when no other job is queued, the lowest rank first, and out of a
  // budget of its own (VGPU_HOST_GPU_PARSENEXT_MIB of kernel text, unset 8: a parsed kernel holds some 35 times its text).
  bool submit_later(uint64_t bytes, int rank, Job j) {
    if (::getpid() != pid_) return false;
    std::lock_guard<std::mutex> g(mu_);
    asked_at_ = std::chrono::steady_clock::now();
    if (stopping_ || bytes > later_left_) return false;
    later_left_ -= bytes;
    later_.emplace(rank, std::move(j));   // (equal ranks keep their order)
    if (threads_.size() < want_ && threads_.size() < queue_.size() + later_.size() + running_) threads_.emplace_back([this] { work(); });
    cv_.notify_one();
    return true;
  }
  // (the same) The launching thread is on a new kernel or module (+1), or done with it (-1): no guess starts until kQuiet after that.
  void meeting(int d) {
    if (::getpid() != pid_) return;
    std::lock_guard<std::mutex> g(mu_);
    meeting_ += d;
    asked_at_ = std::chrono::steady_clock::now();
  }
  void note(bool ok, double s) {
    std::lock_guard<std::mutex> g(mu_);
    ++(ok ? st_.parsed : st_.failed);
    st_.work_s += s;
  }
  // Queued jobs are dropped, running ones waited for, and no job is taken from here on (the end of the process).
  void drain() {
    if (::getpid() != pid_) return;
    std::unique_lock<std::mutex> g(mu_);
    stopping_ = true;
    st_.dropped += queue_.size() + later_.size();
    queue_.clear();
    later_.clear();
    done_.wait(g, [&] { return running_ == 0; });
    cv_.notify_all();
  }
  PoolStats stats() {
    std::lock_guard<std::mutex> g(mu_);
    return st_;
  }
  unsigned threads() {
    std::lock_guard<std::mutex> g(mu_);
    return static_cast<unsigned>(threads_.size());
  }
  pid_t pid() const { return pid_; }
  static void exit_drain() { get().drain(); }
  // Every job queued so far has ended (for tests).
  void idle() {
    std::unique_lock<std::mutex> g(mu_);
    done_.wait(g, [&] { return queue_.empty() && later_.empty() && running_ == 0; });
  }

 private:
  Pool()
      : want_(env_threads(std::getenv("VGPU_HOST_GPU_PARSEAHEAD_THREADS"), pool_on() ? std::thread::hardware_concurrency() : std::min(std::thread::hardware_concurrency(), 4u))),   // (round 36 part R6, patch 0181: at most 2 when only guesses and the record feed it)
        budget_left_(env_budget(std::getenv("VGPU_HOST_GPU_PARSEAHEAD_MIB"))),
        pid_(::getpid()) {}
  void work() {
    if (!pool_on()) ::setpriority(PRIO_PROCESS, static_cast<id_t>(::syscall(SYS_gettid)), 10);   // (round 36 part R6, patch 0181: behind the program's own threads)
    std::unique_lock<std::mutex> g(mu_);
    for (;;) {
      // (round 36 part R6, patch 0181: a guess starts only when the program has met no new kernel for kQuiet: the workers' page faults and memory traffic
      // slowed a request that was still meeting them)
      while (!stopping_ && queue_.empty()) {
        if (later_.empty()) {
          cv_.wait(g);
          continue;
        }
        const auto now = std::chrono::steady_clock::now(), from = meeting_ ? now + kQuiet : asked_at_ + kQuiet;
        if (now >= from) break;
        cv_.wait_until(g, from);
      }
      if (stopping_ || (queue_.empty() && later_.empty())) return;
      Job j;
      if (!queue_.empty()) {
        j = std::move(queue_.front());
        queue_.pop_front();
      } else {
        j = std::move(later_.begin()->second);
        later_.erase(later_.begin());
      }
      ++running_;
      g.unlock();
      try {
        j();
      } catch (...) {
      }
      j = nullptr;
      // At exit, the drain must come before the destructor of anything a job may use. A function-local static the parser makes the first
      // time it meets an instruction is often made here, on a worker, and is destroyed before every exit handler registered before it was
      // made: so a handler is registered after each job (glibc's list grows as needed), and the last one, which runs first, waits for the
      // job in hand. (With none of its own, qwen3.5:4b's runner faulted at exit in 11 of 14 runs: workers still parsing.)
      std::atexit(&Pool::exit_drain);
      g.lock();
      --running_;
      done_.notify_all();
    }
  }
  std::mutex mu_;
  std::condition_variable cv_, done_;
  std::deque<Job> queue_;
  std::multimap<int, Job> later_;   // (round 36 part R6, patch 0181)
  std::chrono::steady_clock::time_point asked_at_{};   // (the same: the last submit_later or meeting)
  int meeting_ = 0;
  static constexpr std::chrono::milliseconds kQuiet{30};
  uint64_t later_left_ = env_budget_later(std::getenv("VGPU_HOST_GPU_PARSENEXT_MIB"));
  std::vector<std::thread> threads_;   // (detached in effect: the object is never destroyed)
  size_t want_;
  size_t running_ = 0;
  uint64_t budget_left_;
  bool stopping_ = false;
  PoolStats st_;
  const pid_t pid_;
};

// (round 36 part R6, patch 0181) Pool::meeting for a scope; nothing unless guesses are on.
class Meeting {
 public:
  explicit Meeting(bool on) : on_(on) {
    if (on_) Pool::get().meeting(1);
  }
  ~Meeting() { end(); }
  void end() {
    if (on_) Pool::get().meeting(-1), on_ = false;
  }
  Meeting(const Meeting&) = delete;
  Meeting& operator=(const Meeting&) = delete;

 private:
  bool on_;
};
// The end of the process (host_gpu.cpp's exit handler): no worker is left parsing.
inline void drain() {
  if (switch_on()) Pool::get().drain();
}

inline void summary() {
  if (!stats_on()) return;
  Stats& s = stats();
  char line[1024];
  int at = std::snprintf(line, sizeof line, "host_gpu_parseahead: on=%d", switch_on() ? 1 : 0);
  for (int p = 0; p < kParts && at > 0 && static_cast<size_t>(at) < sizeof line; ++p)
    at += std::snprintf(line + at, sizeof line - static_cast<size_t>(at), " %s=%llu/%.6f/%.2f", part_name(p), static_cast<unsigned long long>(s.n[p].load()),
                        s.ns[p].load() * 1e-9, s.bytes[p].load() / 1048576.0);
  if (at > 0 && static_cast<size_t>(at) < sizeof line)
    std::snprintf(line + at, sizeof line - static_cast<size_t>(at), " lazy_modules=%llu lazy_entries=%llu whole_modules=%llu picked=%llu fill_one=%llu fill_cubin=%llu fill_all=%llu fill_sim=%llu",
                  static_cast<unsigned long long>(s.lazy_modules.load()), static_cast<unsigned long long>(s.lazy_entries.load()),
                  static_cast<unsigned long long>(s.whole_modules.load()), static_cast<unsigned long long>(s.picked.load()),
                  static_cast<unsigned long long>(s.fill_one.load()), static_cast<unsigned long long>(s.fill_cubin.load()),
                  static_cast<unsigned long long>(s.fill_all.load()), static_cast<unsigned long long>(s.fill_sim.load()));
  std::fprintf(stderr, "%s\n", line);
  if (!switch_on()) return;
  const PoolStats p = Pool::get().stats();
  std::fprintf(stderr, "host_gpu_parseahead_pool: threads=%u offered=%llu over_budget=%llu parsed=%llu failed=%llu dropped=%llu work_s=%.3f taken=%llu waited=%llu wait_s=%.6f self=%llu\n",
               Pool::get().threads(), static_cast<unsigned long long>(p.offered), static_cast<unsigned long long>(p.over_budget),
               static_cast<unsigned long long>(p.parsed), static_cast<unsigned long long>(p.failed), static_cast<unsigned long long>(p.dropped), p.work_s,
               static_cast<unsigned long long>(s.taken.load()), static_cast<unsigned long long>(s.waited.load()), s.wait_ns.load() * 1e-9,
               static_cast<unsigned long long>(s.self.load()));
}

}  // namespace vgpu::hostgpu::r33pa
