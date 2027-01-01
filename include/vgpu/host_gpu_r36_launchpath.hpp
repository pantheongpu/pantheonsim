// Round 36 wave 7 part U7 (patch 0184, docs/launchpath-r36.md), VGPU_HOST_GPU_LAUNCHPATH: a kernel launch that is the same as one before it in everything but
// its argument values goes from cudaLaunchKernel to the card's driver with little in between. On by default since round 37 (part A, docs/launchpath-a10g-r37.md); "0" or VGPU_HOST_GPU_DEFAULTS=0 turns it off (r28_env).
//
// What a launch costs turbo in a real program is mostly memory that is not in the processor's caches: PyTorch's own work between two launches takes the
// caches, and the ordinary way reads some ten structures a launch (the kernel's entry, its module, the module maps, the parsed function, two name strings,
// a buffer an argument, pass-through's entry, two router tables, the watchdog, the telemetry page). Here one Site of a few cache lines holds what those
// say, found by the host stub and the launch's shape, and the arguments are handed to the driver where the program put them.
//
// A site is made after the ordinary way has sent a launch (pass-through's state on, the kernel and its shape known there), and it holds as long as
//  * for the shim: the module maps' generation, the device, its unload epoch, and the registration count are the ones it was made under;
//  * for the card: pass-through's state is the same stay (its count of entries), the memory layout, what card_blocker reads and the residency are the last
//    ordinary launch's (as pass-through asks), the module's table on the card was not rewritten, and the router is on a fixed card plan (or absent).
// Anything else, and every launch that is not plain (r36td::Plain's conditions), goes the ordinary way. What is still done for every launch: the runtime's
// lock and the card's (GateLock), the environment's test, the context's, a lost or hung device's, the router's unit with its time, the meter, the count of
// launches (telemetry; written out at least every kTelemetryBatch launches, at every copy and at every wait), the watchdog's deadline.
// A launch with a pointer into mapped host memory is waited for, as the ordinary way does.
//
// The same switch, for what a program does between its launches while they all go to the card (docs/launchpath-r36.md section 3):
//  * a cuBLAS product of a shape already seen, with the memory as the last ordinary launch left it, is queued with no pass over its operands' chunks
//    (Runtime::Impl::r36lp_gemm);
//  * a copy to a chunk the simulator once read back stays on the card (0093 and 0166 bar it for a while, and the launch after it was an ordinary one);
//  * a copy of a few bytes from the card's memory reads those bytes, not their whole 64 KiB chunk, which would make the next launch an ordinary one (r28pf_read);
//  * the router's bound on a trial is asked every half millisecond, not at every unit;
//  * cudaGetDevice, cuDevicePrimaryCtxGetState and cudaFuncGetAttributes (a kernel's constant bytes) answer from what is known.
// Nothing here chooses a side or an order: the launch is the one pass-through would have made, with the same arguments, on the same stream.
//
// No driver and no card in this header: tests/unit/test_turbo_launchpath_r36.cpp.
#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "vgpu/host_gpu_r28_defaults.hpp"   // r28_env_with

namespace vgpu::hostgpu::r36lp {

using Get = const char* (*)(const char*);
inline const char* process_env(const char* n) { return std::getenv(n); }
inline bool on_with(Get get) {
  const char* v = r28_env_with("VGPU_HOST_GPU_LAUNCHPATH", get);
  return v && v[0] == '1' && !v[1];
}
inline bool on() {
  static const bool v = on_with(&process_env);
  return v;
}

inline constexpr uint32_t kTelemetryBatch = 64;
inline constexpr size_t kMaxArgs = 40;       // (a kernel with more parameters goes the ordinary way)
inline constexpr size_t kMaxShared = 48 * 1024;   // (dynamic shared memory above it needs a function attribute first: the ordinary way)
inline constexpr size_t kKeyLines = 3;       // (the cache lines of a router's KeyStat a unit writes)
inline constexpr double kCheckEvery_s = 0.0005;   // (the router's bound on a trial is asked this often, not at every unit)

using Shape = std::array<uint32_t, 7>;       // grid, block, the launch's dynamic shared memory

// Memory a launch reads a little later, asked for now: it is rarely in the caches (above).
inline void ahead(const void* p, size_t lines) {
  if (!p) return;
  for (size_t i = 0; i < lines; ++i) __builtin_prefetch(static_cast<const char*>(p) + 64 * i, 1);
}

// Whether a word of the argument's bytes (each 8 from its start) may lie in mapped host memory: the test the ordinary way makes word by word
// (MemoryManager::host_map_possible; `r`: its numbers, MemoryManager::host_map_range), without a branch a word. False is a sure no.
template <class Range>
inline bool may_point_to_host(const void* arg, size_t n, const Range& r) {
  if (r.hi <= r.lo) return false;
  const uint64_t span = r.hi - r.lo, dev = r.in_device_window ? 0 : r.dev_hi - r.dev_lo;
  uint64_t any = 0;
  for (size_t i = 0; i + 8 <= n; i += 8) {
    uint64_t v;
    std::memcpy(&v, static_cast<const uint8_t*>(arg) + i, 8);
    any |= static_cast<uint64_t>(v - r.lo < span) & static_cast<uint64_t>(v - r.dev_lo >= dev);
  }
  return any != 0;
}

// The card's half of a site (Runtime::learn_site fills it, Runtime::try_site reads it, both under the card's lock).
struct CardSite {
  void* f = nullptr;                      // the driver's function; null: nothing learned
  const std::string* name = nullptr;      // kept(): valid for the process
  void* key = nullptr;                    // the router's KeyStat for this launch (null: no router)
  const void* router = nullptr;           // ... of this router
  void* pred = nullptr;                   // the launch's price on the CPU side as the router keeps it (R28Route2Pred), for a run that adds them up (round 38 part D)
  const void* module = nullptr;           // the module on the card
  uint64_t enters = 0;                    // pass-through's stay
  uint64_t table_writes = 0;              // the writes of the modules' tables on the card when this module's was found right
  uint64_t wmap = 0;
  bool table = false, trap = false;
};

// A launch site: the stub with one shape.
struct alignas(64) Site {
  const void* stub = nullptr;
  Shape shape{};
  int32_t device = -1;
  uint32_t nargs = 0;
  uint64_t gen = 0, epoch = 0, regs = 0;  // the module maps' generation, the device's unload epoch, the registrations
  CardSite card;
  std::array<uint16_t, kMaxArgs> size{};  // each argument's bytes
  bool is(const void* s, const Shape& sh) const { return stub == s && shape == sh; }
};

// Eight places a hash, told apart by a tag of the whole hash: a launch reads one line of tags and its own site. (A program that decodes text makes some
// kernel shapes anew at every token, so old sites are replaced all the time.)
class Sites {
 public:
  static constexpr size_t kSets = 1024, kWays = 8;
  static uint64_t hash(const void* stub, const Shape& sh) {
    uint64_t h = reinterpret_cast<uintptr_t>(stub) * 0x9E3779B97F4A7C15ull;
    for (const uint32_t v : sh) h = (h ^ (h >> 32) ^ v) * 0xBF58476D1CE4E5B9ull;
    return h ^ (h >> 29);
  }
  Site* find(const void* stub, const Shape& sh, uint64_t h) {
    if (!v_) return nullptr;
    const size_t set = h % kSets;
    const uint32_t t = tag(h);
    for (size_t w = 0; w < kWays; ++w)
      if (tags_[set][w] == t && v_[set * kWays + w].is(stub, sh)) return &v_[set * kWays + w];
    return nullptr;
  }
  Site* find(const void* stub, const Shape& sh) { return find(stub, sh, hash(stub, sh)); }
  // The site's place, its own if it has one; the caller fills it.
  Site& slot(const void* stub, const Shape& sh) {
    if (!v_) {
      v_ = std::make_unique<Site[]>(kSets * kWays);
      tags_ = std::make_unique<Tags[]>(kSets);
      any.store(true, std::memory_order_relaxed);
    }
    const uint64_t h = hash(stub, sh);
    if (Site* const s = find(stub, sh, h)) return *s;
    const size_t set = h % kSets;
    size_t w = 0;
    while (w < kWays && tags_[set][w]) ++w;
    if (w == kWays) {
      ++replaced;
      w = turn_++ % kWays;
    }
    tags_[set][w] = tag(h);
    return v_[set * kWays + w];
  }
  // Memory find() and its caller read next, asked for early.
  void ahead(uint64_t h) const {
    if (!v_) return;
    const size_t set = h % kSets;
    const uint32_t t = tag(h);
    for (size_t w = 0; w < kWays; ++w)
      if (tags_[set][w] == t) return r36lp::ahead(&v_[set * kWays + w], sizeof(Site) / 64);
  }
  uint64_t replaced = 0;
  static inline std::atomic<bool> any{false};   // some launch has made a site (read without the lock: before it, there is nothing to find)

 private:
  using Tags = std::array<uint32_t, kWays>;
  static uint32_t tag(uint64_t h) { return static_cast<uint32_t>(h >> 32) | 1; }   // (0: an empty place)
  std::unique_ptr<Site[]> v_;
  std::unique_ptr<Tags[]> tags_;
  size_t turn_ = 0;
};

// A copy of a name that lives as long as the process (the watchdog's thread and the errors of a later wait read it).
inline const std::string* kept(const std::string& s) {
  static auto* names = new std::set<std::string>;   // (callers hold the card's lock of their device; one device only takes this path)
  return &*names->insert(s).first;
}

// The environment, as the pointers of its array: the same array with the same entries is the same environment (setenv, putenv and unsetenv change an entry
// or the array). Compared entry by entry, so nothing past the array's end is read.
class EnvArray {
 public:
  bool same(char** env) const {
    if (!env || env != env_) return false;
    const size_t n = seen_.size();
    for (size_t i = 0; i < n; ++i)
      if (env[i] != seen_[i]) return false;   // (the last entry kept is the null)
    return true;
  }
  void note(char** env) {
    env_ = env;
    seen_.clear();
    if (!env) return;
    for (char** p = env;; ++p) {
      seen_.push_back(*p);
      if (!*p) break;
    }
  }

 private:
  char** env_ = nullptr;
  std::vector<char*> seen_;
};

// The name of the launch the card has last, for an error found at a later wait: a string, or a kept one by its address.
class LastName {
 public:
  LastName& operator=(const std::string& s) {   // (as a string's: into the memory it has, no allocation a launch)
    own_ = s;
    kept_ = nullptr;
    return *this;
  }
  LastName& operator=(std::string&& s) {
    own_ = std::move(s);
    kept_ = nullptr;
    return *this;
  }
  LastName& operator=(const char* s) {
    own_ = s;
    kept_ = nullptr;
    return *this;
  }
  void keep(const std::string* s) { kept_ = s; }
  const std::string& str() const { return kept_ ? *kept_ : own_; }
  const char* c_str() const { return str().c_str(); }

 private:
  std::string own_;
  const std::string* kept_ = nullptr;
};
inline bool operator!=(const LastName& a, const std::string& b) { return a.str() != b; }
inline std::string operator+(const char* a, const LastName& b) { return a + b.str(); }

enum class Sent : uint8_t {
  No,         // nothing was done
  Answered,   // the router was asked and its answer is kept (r36td::Answer); not sent
  Yes
};

struct Counts {
  uint64_t sent = 0, learned = 0, answered = 0;      // (the runtime's lock held)
  uint64_t no_state = 0, no_router = 0, no_memory = 0, no_table = 0, host_arg = 0, waited = 0, gemm = 0, reads = 0;
};
inline Counts g_counts;
inline void line(const Counts& c, char* out, size_t n) {
  const auto u = [](uint64_t v) { return static_cast<unsigned long long>(v); };
  std::snprintf(out, n, "host_gpu_launchpath: on=1 sent=%llu learned=%llu answered=%llu no_state=%llu no_router=%llu no_memory=%llu no_table=%llu host_arg=%llu waited=%llu gemm=%llu reads=%llu", u(c.sent), u(c.learned), u(c.answered),
                u(c.no_state), u(c.no_router), u(c.no_memory), u(c.no_table), u(c.host_arg), u(c.waited), u(c.gemm), u(c.reads));
}

}  // namespace vgpu::hostgpu::r36lp
