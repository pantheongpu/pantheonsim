// Round 38 part S (patch 0229, docs/smallbig-r38.md): a small model on a large card. What Turbo adds to a token is the same number of microseconds whatever
// the card, so its share grows as the card gets faster. Four of those costs, each with a switch read through r28_env.
//
// VGPU_HOST_GPU_CARDSTORES. The card's text of a program's PTX kernels records every store in a write map (round 17), so that a launch's written chunks are
// known. In the pass-through state (patch 0077) nothing reads the map, but the recording kernels still ran: 6 to 14 % of the card's time a token under
// Ollama. With the switch a run whose plan is the card's from its record, where the record's last run never changed sides, loads its kernels without the
// recording. Correct whatever happens later: a launch of a kernel that records nothing marks every chunk as the card's, as a launch without a map does.
//
// VGPU_HOST_GPU_CARDEDGES. ggml launches with programmatic stream serialization on sm_90 and newer: a kernel may start before the one ahead of it has
// ended, and waits for it where its code says. The card graph was captured with plain launches (every kernel after the whole kernel before it). With the
// switch a graph that is one chain keeps the program's own edges.
//
// VGPU_HOST_GPU_GRAPHSAME. Before each replay the program's graph was read node by node and compared, argument by argument, with what its card graph was
// made from. With the switch a graph no call has touched since its last replay on the card is known to be the same (ExecTable's generation).
//
// VGPU_HOST_GPU_PINREAD. A token's logits come back into memory the program got from cudaMallocHost. To the real driver that memory was pageable: it copied
// through a buffer of its own at 6 to 10 GB/s. With the switch such a block is registered with the driver at the second large copy into it and let go
// before the program frees it, so the card writes into it directly.
//
// VGPU_HOST_GPU_ROUTE_SERVER (vgpu/host_gpu_r28_route2.hpp, Meter::awake and longer): a settled plan ended when the process had lived longer than the runs in its
// record, so an Ollama server that waited a few seconds for its next request went back to the default policy for good. Idle time no longer counts.
//
// No driver, no card in this header: what is decided, unit tested (tests/unit/test_turbo_smallbig_r38.cpp).
#pragma once

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <map>
#include <mutex>
#include <unordered_map>

#include "vgpu/host_gpu_r39_libstores.hpp"   // (round 39 part f: CARDSTORES for a program its library calls brought to the card)

namespace vgpu::hostgpu::r38sb {

// Off unless the text is exactly "1".
inline bool switch_on(const char* v) { return v && v[0] == '1' && !v[1]; }

// ---- the stores ----
struct Plan {
  bool sw = false;
  bool router = false;       // the run has route3's router, with a record of this program
  bool fixed_card = false;   // its plan is one policy for the run, the card's, and the run is on it now
  bool verify = false, dead = false, backed_off = false;
  uint32_t card_runs = 0, card_sides = 0;         // the record: priced runs on the card, and the side changes of the last one
  uint32_t default_runs = 0, default_sides = 0;   // ... of the default policy (what a first card run has to go by)
};
// Whether this run's kernels are loaded without the recording.
inline bool stores_unrecorded(const Plan& p) {
  if (!p.sw || !p.router || !p.fixed_card || p.verify || p.dead || p.backed_off) return false;
  if (p.card_runs) return p.card_sides == 0;
  return p.default_runs != 0 && p.default_sides == 0;
}

// A settled card plan that ends goes back to the default policy (or the CPU's). The default's launches need to know what a kernel wrote, or every chunk of every
// buffer changes side with each of them: a run whose kernels were loaded without the recording stays on the card instead. All-card backing off is final.
inline bool stays_on_card(bool to_default, uint64_t plain_modules, bool backed_off) { return to_default && plain_modules != 0 && !backed_off; }

// (patch 0237, VGPU_HOST_GPU_CARDSTORES_ONCE) What the first run without the recording pays once. Its kernels are another text than the recorded ones the runs before
// it had compiled, so the driver's cache has none of them: with an empty cache qwen3.5:4b's card trial compiled 1.5 s of kernels, all of it held against the
// card, and the trial ended (docs/smallbig-r38.md). Every wait for such a kernel is a one-time load (it is no part of being behind). In the policy's first
// run what the driver compiled is left out of the run's price too: a later run reads it from the cache.
constexpr double kCompiledS = 0.010;   // a kernel's load that took this long was compiled (from the cache: about 2 ms)
struct FirstLoads {
  double once_s = 0;    // one-time seconds
  double price_s = 0;   // ... of which are left out of the run's price
  // The module's text made without the recording on the launching thread (`first`: a later run's workers make it ahead).
  double text(double s, bool first) {
    once_s += s;
    if (first) price_s += s;
    return s;
  }
  // The program waited `s` for the driver to load one kernel, or one module.
  double load(double s, bool first) {
    once_s += s;
    if (first && s >= kCompiledS) price_s += s;
    return s;
  }
};
// Whether this is such a first run: the record has no priced run on the card, and the driver keeps what it compiles.
inline bool first_loads(uint32_t card_runs, const char* cache_disable) { return card_runs == 0 && !(cache_disable && *cache_disable && *cache_disable != '0'); }

// ---- the edges ----
constexpr int kProgrammaticSm = 90;   // the first architecture that takes them
// One node of a replay in its order: `one_dep`: it depends on the node before it in that order and on nothing else (the first node: on nothing).
struct Link {
  bool kernel = false;
  bool one_dep = false;
  unsigned from_port = 0, to_port = 0, type = 0;   // the edge from the node before it
};
// Whether the graph is one chain: then an edge from the node before is all a node has in the program too, and capturing the launches on one stream gives the
// same graph. In any other shape a weaker edge could let a node start before one it depends on through the node between.
template <class Links>
bool chain(const Links& l) {
  for (const Link& x : l)
    if (!x.one_dep) return false;
  return true;
}
// Whether the node keeps the program's edge from the node before (cudaGraphKernelNodePortProgrammatic, cudaGraphDependencyTypeProgrammatic, two kernels).
inline bool programmatic(const Link& before, const Link& n) { return before.kernel && n.kernel && n.from_port == 1 && n.to_port == 0 && n.type == 1; }

// cuLaunchKernelEx's structures (cuda.h: CUlaunchAttribute with its 64-byte value, CUlaunchConfig).
struct LaunchAttribute {
  int id = 0;
  int pad = 0;
  union {
    char bytes[64];
    int flag;
  } value{};
};
static_assert(sizeof(LaunchAttribute) == 72);
constexpr int kAttrProgrammatic = 6;   // CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
struct LaunchConfig {
  unsigned grid[3] = {1, 1, 1}, block[3] = {1, 1, 1};
  unsigned shared = 0;
  void* stream = nullptr;
  LaunchAttribute* attrs = nullptr;
  unsigned count = 0;
};
static_assert(sizeof(LaunchConfig) == 56);

// ---- the same graph ----
// The runtime's table of executable graphs, with a number that grows at every use that could change one. `peek` is the only way to a graph that leaves the
// number as it is, and its caller must not change what it gets. Every other member counts, so a call added later is safe without knowing about this.
template <class Map>
class ExecTable {
 public:
  using iterator = typename Map::iterator;
  template <class K>
  iterator find(const K& k) { return bump(), m_.find(k); }
  template <class K>
  typename Map::mapped_type& operator[](const K& k) { return bump(), m_[k]; }
  template <class K>
  size_t erase(const K& k) { return bump(), m_.erase(k); }
  iterator begin() { return bump(), m_.begin(); }
  iterator end() { return m_.end(); }
  template <class K>
  typename Map::const_iterator peek(const K& k) const { return m_.find(k); }
  typename Map::const_iterator peek_end() const { return m_.end(); }
  uint64_t generation() const { return gen_; }

 private:
  void bump() { ++gen_; }
  Map m_;
  uint64_t gen_ = 1;
};
// The graphs the card replayed whole, each with the generation it was read at. Under the runtime's graph lock.
class Replayed {
 public:
  bool same(const void* exec, uint64_t gen) const {
    const auto it = at_.find(exec);
    return it != at_.end() && it->second == gen;
  }
  void note(const void* exec, uint64_t gen) {
    if (at_.size() >= kMost && !at_.count(exec)) at_.clear();
    at_[exec] = gen;
  }
  void forget(const void* exec) { at_.erase(exec); }
  size_t size() const { return at_.size(); }
  static constexpr size_t kMost = 1024;

 private:
  std::unordered_map<const void*, uint64_t> at_;
};

// ---- the program's page-locked blocks ----
constexpr uint64_t kPinReadMin = 64ull << 10;    // the smallest copy a registration is made for
constexpr uint64_t kPinBlockMax = 64ull << 20;   // the largest block registered (registering costs about the time of touching it)
class HostBlocks {
 public:
  struct Block {
    uint64_t base = 0, size = 0;
    uint32_t reads = 0;
    bool registered = false, refused = false;
  };
  void made(uint64_t base, uint64_t size) {
    if (!base || size < kPinReadMin || size > kPinBlockMax) return;
    std::lock_guard<std::mutex> g(mu_);
    Block b;
    b.base = base, b.size = size;
    at_[base] = b;
  }
  // A copy of `len` bytes into [dst, dst + len) comes: the block to register for it (its second large copy), or none.
  bool wants(uint64_t dst, uint64_t len, Block* out) {
    if (len < kPinReadMin) return false;
    std::lock_guard<std::mutex> g(mu_);
    Block* const b = holding(dst, len);
    if (!b || b->registered || b->refused || ++b->reads < 2) return false;
    *out = *b;
    return true;
  }
  void registered(uint64_t base, bool ok) {
    std::lock_guard<std::mutex> g(mu_);
    if (const auto it = at_.find(base); it != at_.end()) it->second.registered = ok, it->second.refused = !ok;
  }
  // The block at `base` is about to be freed: true when it is registered (the caller lets it go first).
  bool freed(uint64_t base) {
    std::lock_guard<std::mutex> g(mu_);
    const auto it = at_.find(base);
    if (it == at_.end()) return false;
    const bool r = it->second.registered;
    at_.erase(it);
    return r;
  }
  // Whether [p, p + len) touches a registered block (a copy queued from there would be read later, not when it is asked for).
  bool touches(uint64_t p, uint64_t len) {
    std::lock_guard<std::mutex> g(mu_);
    for (auto it = at_.lower_bound(p + len); it != at_.begin();) {
      --it;
      if (it->second.registered && it->first < p + len && p < it->first + it->second.size) return true;
      if (it->first + kPinBlockMax <= p) break;
    }
    return false;
  }
  // Every registered block, none registered from here on (the program's mapped host memory is to be registered as a whole, another way).
  std::map<uint64_t, uint64_t> release_all() {
    std::lock_guard<std::mutex> g(mu_);
    std::map<uint64_t, uint64_t> out;
    for (auto& [base, b] : at_) {
      if (b.registered) out[base] = b.size;
      b.registered = false, b.refused = true;
    }
    return out;
  }

 private:
  Block* holding(uint64_t dst, uint64_t len) {
    auto it = at_.upper_bound(dst);
    if (it == at_.begin()) return nullptr;
    Block& b = std::prev(it)->second;
    return dst - b.base <= b.size && len <= b.size - (dst - b.base) ? &b : nullptr;
  }
  std::mutex mu_;
  std::map<uint64_t, Block> at_;
};
// The runtime's calls (nvidia/src/runtime_api.cpp), answered in src/runtime/host_gpu_r38_smallbig.inc: cudaMallocHost gave `p`; cudaFreeHost is about to free it.
void host_made(void* p, uint64_t size);
void host_freeing(void* p);
HostBlocks& host_blocks();
bool pinread_on();

}  // namespace vgpu::hostgpu::r38sb
