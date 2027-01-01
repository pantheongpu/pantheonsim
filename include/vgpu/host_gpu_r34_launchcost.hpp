// Round 34 part T (patch 0140, docs/launchcost-r34.md): what one launch costs the stack on the host, by phase (VGPU_HOST_GPU_LAUNCHCOST_PROF=1).
//
// A diagnostic, off unless the text is exactly "1" (read once a process with getenv, not r28_env: it is not a default). With it on, the outermost
// launch call on a thread (cudaLaunchKernel's body, launch_kernel_impl) opens a record; each stamp below gives the time since the previous stamp to the
// phase it names; the record closes when the launch call returns. Nested launches and threads with no open record add nothing. At the process's end
// one line, `host_gpu_launchcost:`, gives per phase the total seconds and the nanoseconds per launch, and the count of launches by where they ran
// (pass-through, the ordinary card path, the simulator). Each stamp is one steady_clock read and two relaxed atomic adds: the profile itself costs
// about 0.2 to 0.4 us a launch, which a run without the switch does not pay (one predictable branch a stamp).
//
// VGPU_HOST_GPU_LAUNCHCOST=1 (read through r28_env; off unless exactly "1"): the launch path's per-launch work that gives the same answer every time
// for the same launch site is kept instead of done again. Nothing it keeps decides a side, an argument or an order on the card: the same bits.
//  1. the runtime module of a kernel on a device (module_on_current: with 0107's FIRSTFWD a hash of the kernel's name in two maps a launch), kept in
//     the kernel's entry per device with the module it was found for, the device's unload epoch and a generation that every change of the maps'
//     answers bumps (a device reset, a module made whole again);
//  2. Device::check_launch's verdict (validate_launch: the limits, launch bounds, cluster rules, and the registers and occupancy of
//     kernel_resources), kept per thread for the last successful (device, function, unload epoch, configuration) in a small direct-mapped table;
//     a launch the check refuses is never kept, so it throws again;
//  3. Runtime::for_device's answer per device slot, kept lock-free once made (the table only grows; nothing is ever replaced or removed);
//  4. the launch environment (read_launch_env: a pass over every variable of the process), kept per thread while the environment's array and
//     every entry's address are unchanged (setenv, putenv and unsetenv change one of them);
//  5. the async-launch test asks first what makes its answer no whatever else holds: a launch on the default stream, or a CUDA library shim found
//     loaded before (once loaded it stays loaded); the loader's pass for the driver's managed-memory probe and the stream table's lookup come after.
// No driver, no card in this header: unit tested (tests/unit/test_turbo_launchcost_r34.cpp).
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "vgpu/host_gpu_r28_defaults.hpp"   // r28_env
#include "vgpu/host_gpu_r36_exitlines.hpp"  // say_exit_line

namespace vgpu::hostgpu::r34lc {

enum Phase : int {
  kShimEntry = 0,   // launch_kernel_impl's start: the capture gate, the environment, the stream order, up to the API lock
  kShimLock,        // the API lock and the trace wrapper (guard), to the body's first line
  kShimLookup,      // the kernel's lookup, module, attributes and argument checks
  kArgs,            // the argument copy (ArgsLease / vectors)
  kShimCfg,         // the launch config, the kernel's calls table, limits, the async test
  kDevice,          // Device::launch before the card is asked: kernel table, capture, for_device, keeps_at_once (GateLock), check_launch, fusion test
  kGateLock,        // try_launch: waiting for and taking the GateLock
  kRoute,           // try_launch: the router's per-launch decision (r27_launch) and the early CPU-side tests
  kPtChecks,        // pass-through: its checks (function cache, shapes, argument scan for mapped host memory, layout, steady state, set current, tables)
  kDriver,          // pass-through: the driver's cuLaunchKernel
  kPtPost,          // pass-through: after the driver call (notes, counters)
  kOrdinary,        // the ordinary card path (Impl::launch: decision, tracking, pushes, the driver call) when pass-through did not take the launch
  kAfterTry,        // Device::launch after try_launch: the simulator's run of a launch the card did not take, the copy path, digests
  kShimTail,        // launch_kernel_impl after Device::launch returned (profiling hooks, the async error, return)
  kPhases
};
inline const char* phase_name(int p) {
  static const char* const n[kPhases] = {"shim_entry", "shim_lock", "shim_lookup", "args", "shim_cfg", "device", "gate_lock", "route",
                                         "pt_checks", "driver", "pt_post", "ordinary", "after_try", "shim_tail"};
  return p >= 0 && p < kPhases ? n[p] : "?";
}
enum Where : int { kWherePt = 0, kWhereOrdinary, kWhereSim, kWheres };

inline bool switch_on(const char* v) { return v && v[0] == '1' && !v[1]; }
inline bool on() {
  static const bool v = switch_on(std::getenv("VGPU_HOST_GPU_LAUNCHCOST_PROF"));
  return v;
}

struct Totals {
  std::atomic<uint64_t> ns[kPhases] = {};
  std::atomic<uint64_t> launches{0};
  std::atomic<uint64_t> where[kWheres] = {};
};
inline Totals g_totals;   // (constant-initialized and trivially destroyed: the exit line can read it from any static destructor)
inline Totals& totals() { return g_totals; }

struct Open {
  int depth = 0;       // launch calls open on this thread (only depth 1 is recorded)
  int64_t last = 0;    // ns of the previous stamp
  int where = kWhereSim;
};
inline Open& open_rec() {
  static thread_local Open o;
  return o;
}
inline int64_t now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// The time since the previous stamp goes to `p` (only inside an outermost open record).
inline void stamp(int p) {
  if (!on()) return;
  Open& o = open_rec();
  if (o.depth != 1) return;
  const int64_t t = now_ns();
  if (t > o.last) totals().ns[p].fetch_add(static_cast<uint64_t>(t - o.last), std::memory_order_relaxed);
  o.last = t;
}
inline void where(int w) {
  if (!on()) return;
  Open& o = open_rec();
  if (o.depth == 1) o.where = w;
}

// RAII around the launch call: opens the record at its first line, closes it (the tail stamp) when the call returns.
struct Scope {
  bool live = false;
  Scope() {
    if (!on()) return;
    Open& o = open_rec();
    live = true;
    if (++o.depth == 1) {
      o.last = now_ns();
      o.where = kWhereSim;
    }
  }
  ~Scope() {
    if (!live) return;
    Open& o = open_rec();
    if (o.depth == 1) {
      stamp(kShimTail);
      totals().launches.fetch_add(1, std::memory_order_relaxed);
      totals().where[o.where].fetch_add(1, std::memory_order_relaxed);
    }
    --o.depth;
  }
  Scope(const Scope&) = delete;
  Scope& operator=(const Scope&) = delete;
};

// ---- the cuts (VGPU_HOST_GPU_LAUNCHCOST) ----
inline bool cut_on() {
  static const bool v = switch_on(vgpu::hostgpu::r28_env("VGPU_HOST_GPU_LAUNCHCOST"));
  return v;
}

// What the cuts kept and what they made again (the exit line host_gpu_launchcost_cut:, when not quiet).
struct CutCounts {
  std::atomic<uint64_t> module_kept{0}, module_made{0}, check_kept{0}, check_made{0}, slot_kept{0}, slot_made{0}, env_kept{0}, env_made{0}, async_kept{0};
};
inline CutCounts g_cut_counts;
inline void cut_line(const CutCounts& c, char* out, size_t n) {
  const auto ull = [](const std::atomic<uint64_t>& v) { return static_cast<unsigned long long>(v.load(std::memory_order_relaxed)); };
  std::snprintf(out, n, "host_gpu_launchcost_cut: on=1 module_kept=%llu module_made=%llu check_kept=%llu check_made=%llu slot_kept=%llu slot_made=%llu env_kept=%llu env_made=%llu "
                "async_kept=%llu",
                ull(c.module_kept), ull(c.module_made), ull(c.check_kept), ull(c.check_made), ull(c.slot_kept), ull(c.slot_made), ull(c.env_kept), ull(c.env_made),
                ull(c.async_kept));
}

// 1. A change of what module_on_current answers (bumped under the runtime's API lock; read under it).
inline std::atomic<uint64_t> g_module_gen{1};
inline void module_answers_changed() { g_module_gen.fetch_add(1, std::memory_order_acq_rel); }
struct ModuleNote {
  const void* mod = nullptr;   // the registered module the answer was found for (nullptr: nothing kept)
  uint64_t gen = 0, epoch = 0, mid = 0;
  bool holds(const void* m, uint64_t g, uint64_t e) const { return mod && mod == m && gen == g && epoch == e; }
};

// 2. A launch's configuration as validate_launch reads it.
struct CheckKey {
  const void* dev = nullptr;
  const void* fn = nullptr;
  uint64_t epoch = 0;
  std::array<uint32_t, 3> grid{}, block{}, cluster{};
  uint32_t shared = 0, warp = 0;
  bool nonportable = false;
  bool operator==(const CheckKey& o) const {
    return dev == o.dev && fn == o.fn && epoch == o.epoch && grid == o.grid && block == o.block && cluster == o.cluster && shared == o.shared &&
           warp == o.warp && nonportable == o.nonportable;
  }
};
// The verdicts this thread has seen pass; direct-mapped, an older entry in the same place is replaced.
class CheckMemo {
 public:
  static constexpr size_t kSize = 256;
  bool passed(const CheckKey& k) const {
    const Entry& e = t_[at(k)];
    return e.used && e.key == k;
  }
  void pass(const CheckKey& k) {
    Entry& e = t_[at(k)];
    e.key = k;
    e.used = true;
  }
  static size_t at(const CheckKey& k) {
    uint64_t h = reinterpret_cast<uintptr_t>(k.fn) ^ (reinterpret_cast<uintptr_t>(k.dev) << 7);
    const uint32_t f[] = {k.grid[0], k.grid[1], k.grid[2], k.block[0], k.block[1], k.block[2], k.shared, k.cluster[0], k.warp};
    for (uint32_t v : f) h = (h ^ v) * 0x100000001B3ull;
    h ^= h >> 31;
    h *= 0x9E3779B97F4A7C15ull;
    return static_cast<size_t>((h >> 40) % kSize);
  }

 private:
  struct Entry {
    CheckKey key;
    bool used = false;
  };
  std::array<Entry, kSize> t_{};
};
inline CheckMemo& check_memo() {
  static thread_local CheckMemo m;
  return m;
}

// 3. for_device's answers per slot (a slot past the table, or one with no runtime, takes the locked path as before).
template <class T, size_t N>
class SlotNotes {
 public:
  T* get(int slot) const { return slot >= 0 && static_cast<size_t>(slot) < N ? v_[slot].load(std::memory_order_acquire) : nullptr; }
  void put(int slot, T* p) {
    if (p && slot >= 0 && static_cast<size_t>(slot) < N) v_[slot].store(p, std::memory_order_release);
  }

 private:
  std::array<std::atomic<T*>, N> v_{};
};

// 4. The environment's identity: its array's address, its length and every entry's address (no string is read).
inline uint64_t env_stamp(char** env, size_t* n_out) {
  uint64_t h = reinterpret_cast<uintptr_t>(env) * 0x9E3779B97F4A7C15ull;
  size_t n = 0;
  if (env)
    for (char** p = env; *p; ++p, ++n) h = (h ^ reinterpret_cast<uintptr_t>(*p)) * 0x100000001B3ull;
  *n_out = n;
  return h;
}
template <class Env>
struct EnvNote {
  char** env = nullptr;
  size_t n = ~size_t{0};
  uint64_t stamp = 0;
  Env value{};
  // The kept value when the environment is the one it was read from, else `read()`'s (kept for next time).
  template <class Read>
  const Env& get(char** now, Read&& read) {
    size_t n_now = 0;
    const uint64_t s = env_stamp(now, &n_now);
    if (!(now == env && n_now == n && s == stamp)) {
      value = read();
      env = now;
      n = n_now;
      stamp = s;
      g_cut_counts.env_made.fetch_add(1, std::memory_order_relaxed);
    } else {
      g_cut_counts.env_kept.fetch_add(1, std::memory_order_relaxed);
    }
    return value;
  }
};

// The exit line. `out` gets at most n bytes.
inline void summary_line(const Totals& t, char* out, size_t n) {
  if (n == 0) return;
  const uint64_t L = t.launches.load(std::memory_order_relaxed);
  char piece[160];
  std::snprintf(piece, sizeof piece, "host_gpu_launchcost: launches=%llu pt=%llu ordinary=%llu sim=%llu", static_cast<unsigned long long>(L),
                static_cast<unsigned long long>(t.where[kWherePt].load()), static_cast<unsigned long long>(t.where[kWhereOrdinary].load()),
                static_cast<unsigned long long>(t.where[kWhereSim].load()));
  std::string line = piece;   // (built whole, then copied: the pieces never write past `out`)
  uint64_t sum = 0;
  for (int p = 0; p < kPhases; ++p) {
    const uint64_t v = t.ns[p].load(std::memory_order_relaxed);
    sum += v;
    std::snprintf(piece, sizeof piece, " %s=%.6fs/%.0fns", phase_name(p), v * 1e-9, L ? double(v) / double(L) : 0.0);
    line += piece;
  }
  std::snprintf(piece, sizeof piece, " total=%.6fs/%.0fns", sum * 1e-9, L ? double(sum) / double(L) : 0.0);
  line += piece;
  const size_t m = std::min(line.size(), n - 1);
  std::memcpy(out, line.data(), m);
  out[m] = '\0';
}
// `quiet`: VGPU_QUIET's answer (the cut's line is not said under it, nor in a process that never started a card's driver, r36el; the profile's line,
// asked for, is).
struct Exit {
  bool (*quiet)() = nullptr;
  ~Exit() {
    char line[1400];
    if (cut_on() && r36el::say_exit_line(quiet && quiet())) {
      cut_line(g_cut_counts, line, sizeof line);
      std::fprintf(stderr, "%s\n", line);
    }
    if (!on() || totals().launches.load() == 0) return;
    summary_line(totals(), line, sizeof line);
    std::fprintf(stderr, "%s\n", line);
  }
};

}  // namespace vgpu::hostgpu::r34lc
