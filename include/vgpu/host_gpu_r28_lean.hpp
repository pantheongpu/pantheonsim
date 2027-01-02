// Round 28 part Y (patch 0081, docs/lean-r28.md): what the stack still does on every card launch or graph replay once 0071 (the launch queue) and
// 0077 (pass-through) are on, made cheaper where the answer is provably the one it would compute again. Nothing here changes which launch reaches
// the card or with which arguments: every item either keeps an answer while a stamp proves it unchanged, or computes the same answer with less work.
//  - OrderMemo: a card graph's node order (r28pt::topo_order), kept while the graph's nodes and their dependencies are the same addresses in the
//    same places (the order is a function of exactly that);
//  - bytes_equal: the key match of a replay (NodeKey::matches) without a call into the C library for the 4- and 8-byte arguments;
//  - ArgsLease: the launch's copy of the kernel arguments in a buffer the thread keeps (no allocation per launch);
//  - SymbolMemo: a dlsym answer kept while the loader's counts of loaded and unloaded objects have not moved;
//  - the driver shim reads VGPU_TRACE once (nvidia/src/driver_api.cpp).
// No driver, no card in this header: unit tested (tests/unit/test_turbo_lean_r28.cpp).
// VGPU_HOST_GPU_LEAN=1 turns it on (on when not set from patch 0090 of round 29, docs/timing-r29.md; =0 or VGPU_HOST_GPU_DEFAULTS=0 turns it off). It acts only with
// VGPU_HOST_GPU_PASSTHRU on (which is measured with VGPU_HOST_GPU_LAUNCHQ on).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <link.h>
#include "vgpu/host_gpu_r28_defaults.hpp"   // (round 28 fold, patch 0090: the switches on when not set)
#endif

namespace vgpu::hostgpu::r28lean {

// The switch: on only for a value that is not empty and not "0" (as 0077's), and only with 0077's own switch on.
inline bool lean_switch(const char* env) { return env && *env && !(env[0] == '0' && !env[1]); }
inline bool lean_wanted(const char* lean, const char* passthru) { return lean_switch(lean) && lean_switch(passthru); }
// The process's switch, read once.
inline bool lean_env_on() {
  static const bool on = lean_wanted(vgpu::hostgpu::r28_env("VGPU_HOST_GPU_LEAN"), vgpu::hostgpu::r28_env("VGPU_HOST_GPU_PASSTHRU"));
  return on;
}

// What the items did, for the exit line (one set per library that uses them).
struct Counts {
  uint64_t order_hits = 0, order_misses = 0, arg_leases = 0, arg_own = 0, sym_kept = 0, sym_lookups = 0;
};
inline Counts& counts() {
  static Counts c;
  return c;
}
inline void summary_line(const Counts& c, char* out, size_t n) {
  const auto ull = [](uint64_t v) { return static_cast<unsigned long long>(v); };
  std::snprintf(out, n, "host_gpu_lean: on=1 order_hits=%llu order_misses=%llu arg_leases=%llu arg_own=%llu sym_kept=%llu sym_lookups=%llu", ull(c.order_hits), ull(c.order_misses),
                ull(c.arg_leases), ull(c.arg_own), ull(c.sym_kept), ull(c.sym_lookups));
}

// ---- a graph's node order, kept ----
// The signature of a graph is, node by node in the graph's own order: the node's address, how many dependencies it lists, and their addresses.
// The order r28pt::topo_order gives is computed from the index of each node and the indices of its dependencies, and those follow from the
// signature alone, so two graphs with one signature have one order (whatever else changed in the nodes: parameters are not part of the order).
// At most kMax graphs are kept; when full, all are dropped (a program replays a handful of graphs).
class OrderMemo {
 public:
  static constexpr size_t kMax = 32;
  const std::vector<uint32_t>* find(const void* graph, const std::vector<uintptr_t>& sig) const {
    const auto it = map_.find(graph);
    if (it == map_.end() || it->second.sig != sig) return nullptr;
    return &it->second.order;
  }
  void store(const void* graph, const std::vector<uintptr_t>& sig, const std::vector<uint32_t>& order) {
    if (map_.size() >= kMax && !map_.count(graph)) map_.clear();
    Entry& e = map_[graph];
    e.sig = sig;
    e.order = order;
  }
  size_t size() const { return map_.size(); }

 private:
  struct Entry {
    std::vector<uintptr_t> sig;
    std::vector<uint32_t> order;
  };
  std::unordered_map<const void*, Entry> map_;
};

// ---- the key match's comparison ----
// memcmp(a, b, n) == 0. A kernel's arguments are nearly all 4 or 8 bytes (a pointer, an int, a float), and a replay compares every argument of
// every node.
inline bool bytes_equal(const uint8_t* a, const uint8_t* b, size_t n) {
  if (n == 8) {
    uint64_t x, y;
    std::memcpy(&x, a, 8);
    std::memcpy(&y, b, 8);
    return x == y;
  }
  if (n == 4) {
    uint32_t x, y;
    std::memcpy(&x, a, 4);
    std::memcpy(&y, b, 4);
    return x == y;
  }
  return n == 0 || std::memcmp(a, b, n) == 0;
}

// ---- the launch's copy of the arguments ----
// One launch on a thread at a time uses the thread's buffer; a launch made while another on the same thread still holds it (a kernel that
// launches from the device runs inside its parent's launch) gets a buffer of its own, as every launch did before. The vector handed out has n
// elements; their bytes are whatever an earlier launch left and the caller overwrites each one whole (resize, then copy).
class ArgsLease {
 public:
  using Args = std::vector<std::vector<uint8_t>>;
  ArgsLease() = default;
  ArgsLease(const ArgsLease&) = delete;
  ArgsLease& operator=(const ArgsLease&) = delete;
  ~ArgsLease() {
    if (leased_) slot().busy = false;
  }
  Args& get(size_t n, bool on) {
    if (on && !leased_) {
      Slot& s = slot();
      if (!s.busy) {
        s.busy = true;
        leased_ = true;
        v_ = &s.v;
      }
    }
    v_->resize(n);
    return *v_;
  }
  bool leased() const { return leased_; }

 private:
  struct Slot {
    Args v;
    bool busy = false;
  };
  static Slot& slot() {
    static thread_local Slot s;
    return s;
  }
  Args own_;
  Args* v_ = &own_;
  bool leased_ = false;
};

// ---- a dlsym answer, kept ----
// The loader counts every object it has loaded and every one it has unloaded (dl_phdr_info's dlpi_adds and dlpi_subs). While neither count has
// moved, the set of loaded objects is the one the last lookup saw, and a lookup by name gives the same answer, found or not.
struct DlStamp {
  uint64_t adds = 0, subs = 0;
  bool known = false;   // false: the loader gives no counts; nothing is kept
  bool operator==(const DlStamp& o) const { return known && o.known && adds == o.adds && subs == o.subs; }
};
inline DlStamp dl_stamp() {
  DlStamp s;
#if defined(__linux__)
  dl_iterate_phdr(
      [](struct dl_phdr_info* info, size_t size, void* data) -> int {
        auto* st = static_cast<DlStamp*>(data);
        if (size >= offsetof(struct dl_phdr_info, dlpi_subs) + sizeof(info->dlpi_subs)) {
          st->adds = info->dlpi_adds;
          st->subs = info->dlpi_subs;
          st->known = true;
        }
        return 1;   // (the first object is enough: the counts are the process's)
      },
      &s);
#endif
  return s;
}
class SymbolMemo {
 public:
  // `stamp()` gives the loader's counts now, `lookup()` the symbol. Returns what lookup() would.
  template <class Stamp, class Lookup>
  void* get(Stamp&& stamp, Lookup&& lookup, bool* kept = nullptr) {
    const DlStamp now = stamp();
    std::lock_guard<std::mutex> g(mu_);
    if (have_ && now == at_) {
      if (kept) *kept = true;
      return p_;
    }
    if (kept) *kept = false;
    p_ = lookup();
    at_ = now;
    have_ = now.known;
    return p_;
  }

 private:
  std::mutex mu_;
  DlStamp at_;
  void* p_ = nullptr;
  bool have_ = false;
};

}  // namespace vgpu::hostgpu::r28lean
