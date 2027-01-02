// Round 36 part B7 (docs/unback-r36.md, patch 0194): VGPU_HOST_GPU_UNBACK, card memory of freed allocations goes back to the card.
//
// The simulator never gives an address twice (a freed pointer stays diagnosable), and turbo gives the card physical memory at the simulator's own addresses. That backing only
// ever grew: a program that allocates and frees in a loop held, on the card, the sum of all it had ever allocated, and once that sum passed the card's memory no launch
// went to the card any more. With the switch on:
//   - every live allocation is backed alone, as it already was for programs with address reservations (Backing::ensure_range), so freed address space needs no memory;
//   - each mapping is remembered (Pieces); one that no live allocation touches is unmapped and released, after the card is waited for: when kSlack bytes of them have
//     come together, or when the card has no room for a new one. Addresses are still never used twice.
// Not while the helper holds the driver, with several simulated devices, or once the window is spread over several cards: the backing grows there as before.
// "1" on; anything else off (read through r28_env).
//
// Round 37 part F (docs/queues-r37.md, patch 0200): the address space that has no memory of its own below the highest address in use (what was given back, what lies between
// allocations, what was freed before a launch saw it) shows a shared block, mapped again and again. Without the switch that space is backed, so a kernel that
// reads outside every live allocation finds zeros or old bytes; with the memory given back and nothing in its place it faulted, and the process ended. The bytes such a read
// finds are the block's: zeros, or what another stray write left there. VGPU_HOST_GPU_UNBACK_FILL=0: nothing in its place.
//
// Here: the switch, the pieces and what of them is dead, without a card (unit test tests/unit/test_turbo_unback_r36.cpp).
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iterator>
#include <map>
#include <utility>
#include <vector>

#include "vgpu/host_gpu_r28_defaults.hpp"

namespace vgpu::hostgpu::r36ub {

inline bool switch_with(const char* (*get)(const char*)) {
  const char* v = r28_env_with("VGPU_HOST_GPU_UNBACK", get);
  return v && v[0] == '1' && !v[1];
}
inline bool process_on() {
  static const bool on = switch_with([](const char* n) -> const char* { return std::getenv(n); });
  return on;
}

inline bool fill_with(const char* (*get)(const char*)) {   // (round 37 part F)
  const char* v = get("VGPU_HOST_GPU_UNBACK_FILL");
  return !(v && v[0] == '0' && !v[1]);
}
inline bool fill_on() {
  static const bool on = fill_with([](const char* n) -> const char* { return std::getenv(n); });
  return on;
}

inline constexpr uint64_t kSlack = 256ull << 20;
// (round 37 part F) The shared blocks: 1, 2, 4 and 8 granules (30 MiB in all, each made when first needed). A mapping costs about 75 us on an A10G whatever its size, and the
// driver maps a block only whole (a part of one is refused, 801). fill_block: which one comes next in `bytes` (whole granules, not 0).
inline constexpr int kFills = 4;
inline int fill_block(uint64_t bytes, uint64_t granule) {
  int k = kFills - 1;
  while (k > 0 && (granule << k) > bytes) --k;
  return k;
}

using Spans = std::vector<std::pair<uint64_t, uint64_t>>;   // [lo, hi)

// How [lo, hi) (whole granules) is mapped: the last granule alone, because the next allocation may begin in it and outlive this one.
inline Spans cuts(uint64_t lo, uint64_t hi, uint64_t granule) {
  if (hi - lo <= granule) return {{lo, hi}};
  return {{lo, hi - granule}, {hi - granule, hi}};
}

// The mappings of the window: each is one cuMemCreate, which can only be unmapped whole.
class Pieces {
 public:
  struct Piece {
    uint64_t hi = 0;
    unsigned long long handle = 0;
    bool host = false;   // (round 38 part B, patch 0218) host memory, not the card's
  };
  void add(uint64_t lo, uint64_t hi, unsigned long long handle, bool host = false) { m_[lo] = {hi, handle, host}; }
  const std::map<uint64_t, Piece>& all() const { return m_; }
  uint64_t bytes(bool host) const {
    uint64_t n = 0;
    for (const auto& [lo, p] : m_)
      if (p.host == host) n += p.hi - lo;
    return n;
  }
  void remove(uint64_t lo) { m_.erase(lo); }
  const Piece* at(uint64_t lo) const {
    const auto it = m_.find(lo);
    return it == m_.end() ? nullptr : &it->second;
  }
  size_t size() const { return m_.size(); }
  template <class F>
  void each(F&& f) const {   // (round 38 part A, patch 0217)
    for (const auto& [lo, p] : m_) f(lo, p.hi);
  }
  // The pieces no byte of a live allocation lies in. `live`: (base, size), in any order. *bytes: their sum.
  Spans dead(const std::vector<std::pair<uint64_t, uint64_t>>& live, uint64_t* bytes) const {
    std::vector<std::pair<uint64_t, uint64_t>> l = live;
    if (!std::is_sorted(l.begin(), l.end())) std::sort(l.begin(), l.end());
    Spans out;
    *bytes = 0;
    size_t k = 0;
    for (const auto& [lo, p] : m_) {
      while (k < l.size() && l[k].first + l[k].second <= lo) ++k;   // (allocations do not overlap: their ends are in order too)
      if (k < l.size() && l[k].first < p.hi) continue;
      out.emplace_back(lo, p.hi);
      *bytes += p.hi - lo;
    }
    return out;
  }

 private:
  std::map<uint64_t, Piece> m_;
};

// (round 37 part F) What of [lo, hi) (whole granules) lies in no interval of `a` or `b` ([lo, hi) each, coalesced) and in no granule a live allocation touches.
// `live`: (base, size), any order, no overlap.
inline Spans holes(uint64_t lo, uint64_t hi, uint64_t granule, const std::map<uint64_t, uint64_t>& a, const std::map<uint64_t, uint64_t>& b, const std::vector<std::pair<uint64_t, uint64_t>>& live) {
  std::vector<std::pair<uint64_t, uint64_t>> sorted;
  const std::vector<std::pair<uint64_t, uint64_t>>* l = &live;
  if (!std::is_sorted(live.begin(), live.end())) {
    sorted = live;
    std::sort(sorted.begin(), sorted.end());
    l = &sorted;
  }
  Spans out;
  auto x = a.begin(), y = b.begin();
  size_t k = 0;
  for (uint64_t at = lo; at < hi;) {
    while (x != a.end() && x->second <= at) ++x;
    while (y != b.end() && y->second <= at) ++y;
    const auto end = [&](size_t i) { return ((*l)[i].first + (*l)[i].second + granule - 1) / granule * granule; };
    while (k < l->size() && end(k) <= at) ++k;
    uint64_t next = hi;   // (the nearest thing above `at`, or the end of the one that covers it)
    bool covered = false;
    const auto see = [&](uint64_t from, uint64_t to) {
      if (from <= at) next = covered ? std::max(next, to) : to, covered = true;
      else if (!covered) next = std::min(next, from);
    };
    if (x != a.end()) see(x->first, x->second);
    if (y != b.end()) see(y->first, y->second);
    if (k < l->size()) see((*l)[k].first / granule * granule, end(k));
    if (!covered) out.emplace_back(at, next);
    at = next;
  }
  return out;
}

// (round 37 part F) The mappings of the shared blocks and the address space they cover.
class Fills {
 public:
  void add(uint64_t lo, uint64_t hi) {
    m_[lo] = hi;
    bytes_ += hi - lo;
    auto it = covered_.lower_bound(lo);
    if (it != covered_.begin() && std::prev(it)->second == lo) {
      --it;
      lo = it->first;
      it = covered_.erase(it);
    }
    if (it != covered_.end() && it->first == hi) {
      hi = it->second;
      covered_.erase(it);
    }
    covered_[lo] = hi;
  }
  void remove(uint64_t lo) {   // (a mapping, whole)
    const auto m = m_.find(lo);
    if (m == m_.end()) return;
    const uint64_t hi = m->second;
    m_.erase(m);
    bytes_ -= hi - lo;
    const auto it = std::prev(covered_.upper_bound(lo));
    const auto [a, b] = *it;
    covered_.erase(it);
    if (a < lo) covered_[a] = lo;
    if (hi < b) covered_[hi] = b;
  }
  Spans touching(uint64_t lo, uint64_t hi) const {
    Spans out;
    auto it = m_.upper_bound(lo);
    if (it != m_.begin() && std::prev(it)->second > lo) --it;
    for (; it != m_.end() && it->first < hi; ++it) out.emplace_back(it->first, it->second);
    return out;
  }
  const std::map<uint64_t, uint64_t>& covered() const { return covered_; }
  size_t size() const { return m_.size(); }
  uint64_t bytes() const { return bytes_; }

 private:
  std::map<uint64_t, uint64_t> m_, covered_;
  uint64_t bytes_ = 0;
};

}  // namespace vgpu::hostgpu::r36ub
