// Round 26, part big (docs/card-big-r26.md, patch 0063): one simulated device backed by several cards, for models larger than one card. No driver here:
// unit tested (tests/unit/test_turbo_card_spread.cpp).
//
// The simulator's device window is one address range; the card copy of it (patch 0029's resident chunks) is that same range on the card, mapped with the
// driver's virtual memory calls. A virtual address range of the process can be backed piece by piece by physical memory of different cards, so the
// window can be spread: each allocation a product reads its matrix from is backed, whole, on one card (the card it was first placed on: weights are first
// used layer by layer, so the layers fill card 0, then card 1, ...), and the product runs on that card. The other operands (the activations, the result)
// are copied into a scratch buffer of that card, so no card ever reads another card's memory (no peer access is needed). When every card is full, the
// least recently used mappings are given back (the MoE experts not in use) and their chunks lapse: the cost rule then charges their next copy in full.
#pragma once

#include <algorithm>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace vgpu::hostgpu {

// VGPU_HOST_GPU_SPREAD_CARDS: "0,2,3" -> {0, 2, 3} (the real driver's device numbers). Unset or empty: no list (`*has` false). False for anything else.
inline bool parse_spread_cards(const char* text, std::vector<int>* out, bool* has) {
  out->clear();
  *has = false;
  if (!text || !*text) return true;
  const std::string t(text);
  size_t at = 0;
  while (at <= t.size()) {
    size_t end = t.find(',', at);
    if (end == std::string::npos) end = t.size();
    const std::string tok = t.substr(at, end - at);
    if (tok.empty() || tok.size() > 3) return false;
    int v = 0;
    for (char c : tok) {
      if (c < '0' || c > '9') return false;
      v = v * 10 + (c - '0');
    }
    for (int seen : *out)
      if (seen == v) return false;
    out->push_back(v);
    at = end + 1;
  }
  *has = true;
  return true;
}

// The cards the spread uses, in fill order: the simulated device's own card first, then the list (or every card the driver shows), without repeats and
// without numbers the driver does not have.
inline std::vector<int> spread_order(int primary, const std::vector<int>* list, int count) {
  std::vector<int> out;
  if (primary < 0 || primary >= count) return out;
  out.push_back(primary);
  if (list) {
    for (int d : *list)
      if (d >= 0 && d < count && std::find(out.begin(), out.end(), d) == out.end()) out.push_back(d);
  } else {
    for (int d = 0; d < count; ++d)
      if (d != primary) out.push_back(d);
  }
  return out;
}

// Whether a product takes the spread path: the switch is on, there is a card, and either the spread is already in use (its mappings stay), the live window
// does not fit the first card (what made the one-card path refuse every product before), or VGPU_HOST_GPU_SPREAD_ALWAYS asks for it.
inline bool spread_wanted(bool on, int cards, bool active, bool always, uint64_t live_bytes, uint64_t first_card_total) {
  if (!on || cards <= 0) return false;
  if (active || always) return true;
  return first_card_total && live_bytes > first_card_total;
}

// The mappings of the window that the spread made, each on one card (`slot`: its place in spread_order), never overlapping, whole granules.
struct SpreadMap {
  struct Map {
    uint64_t hi = 0;
    int slot = 0;
    uint64_t handle = 0;
    uint64_t used = 0;    // the tick of its last use
    bool fixed = false;   // backed before the spread began (patch 0029's run on the first card): never given back
  };
  uint64_t granule = 2ull << 20;
  std::map<uint64_t, Map> maps;   // by low address
  std::vector<uint64_t> bytes;    // backed bytes per slot
  uint64_t tick = 0;

  explicit SpreadMap(size_t slots = 0, uint64_t g = 2ull << 20) : granule(g), bytes(slots, 0) {}
  uint64_t down(uint64_t a) const { return a / granule * granule; }
  uint64_t up(uint64_t a) const { return (a + granule - 1) / granule * granule; }

  // The slot of the mappings that overlap [lo, hi) (whole granules): -1 none, -2 more than one slot.
  int slot_of(uint64_t lo, uint64_t hi) const {
    lo = down(lo);
    hi = up(hi);
    int s = -1;
    auto it = maps.upper_bound(lo);
    if (it != maps.begin()) --it;
    for (; it != maps.end() && it->first < hi; ++it) {
      if (it->second.hi <= lo) continue;
      if (s == -1) s = it->second.slot;
      else if (s != it->second.slot) return -2;
    }
    return s;
  }
  // The parts of [lo, hi) (whole granules) no mapping covers.
  std::vector<std::pair<uint64_t, uint64_t>> gaps(uint64_t lo, uint64_t hi) const {
    lo = down(lo);
    hi = up(hi);
    std::vector<std::pair<uint64_t, uint64_t>> out;
    uint64_t at = lo;
    auto it = maps.upper_bound(lo);
    if (it != maps.begin()) --it;
    for (; it != maps.end() && it->first < hi && at < hi; ++it) {
      if (it->second.hi <= at) continue;
      if (it->first > at) out.emplace_back(at, it->first);
      at = std::max(at, it->second.hi);
    }
    if (at < hi) out.emplace_back(at, hi);
    return out;
  }
  // The low addresses of the mappings that overlap [lo, hi) (whole granules).
  std::vector<uint64_t> overlapping(uint64_t lo, uint64_t hi) const {
    lo = down(lo);
    hi = up(hi);
    std::vector<uint64_t> out;
    auto it = maps.upper_bound(lo);
    if (it != maps.begin()) --it;
    for (; it != maps.end() && it->first < hi; ++it)
      if (it->second.hi > lo) out.push_back(it->first);
    return out;
  }
  uint64_t gap_bytes(uint64_t lo, uint64_t hi) const {
    uint64_t n = 0;
    for (const auto& [a, b] : gaps(lo, hi)) n += b - a;
    return n;
  }
  void add(uint64_t lo, uint64_t hi, int slot, uint64_t handle, bool fixed = false) {
    Map m;
    m.hi = hi;
    m.slot = slot;
    m.handle = handle;
    m.used = ++tick;
    m.fixed = fixed;
    maps[lo] = m;
    if (static_cast<size_t>(slot) >= bytes.size()) bytes.resize(slot + 1, 0);
    bytes[slot] += hi - lo;
  }
  // Marks the mappings overlapping [lo, hi) as used now.
  void touch(uint64_t lo, uint64_t hi) {
    lo = down(lo);
    hi = up(hi);
    const uint64_t t = ++tick;
    auto it = maps.upper_bound(lo);
    if (it != maps.begin()) --it;
    for (; it != maps.end() && it->first < hi; ++it)
      if (it->second.hi > lo) it->second.used = t;
  }
  // The least recently used mappings of `slot`, oldest first, that free at least `need` bytes; none of them overlaps a range of `keep` and none is fixed.
  // Empty when that many bytes cannot be freed there. `oldest` gets the tick of the first one.
  std::vector<uint64_t> victims(int slot, uint64_t need, const std::vector<std::pair<uint64_t, uint64_t>>& keep, uint64_t* oldest = nullptr) const {
    std::vector<std::pair<uint64_t, uint64_t>> cand;   // (used, lo)
    for (const auto& [lo, m] : maps) {
      if (m.slot != slot || m.fixed) continue;
      bool kept = false;
      for (const auto& [a, b] : keep)
        if (lo < up(b) && down(a) < m.hi) kept = true;
      if (!kept) cand.emplace_back(m.used, lo);
    }
    std::sort(cand.begin(), cand.end());
    std::vector<uint64_t> out;
    uint64_t freed = 0;
    for (const auto& [used, lo] : cand) {
      if (freed >= need) break;
      out.push_back(lo);
      freed += maps.at(lo).hi - lo;
    }
    if (freed < need) return {};
    if (oldest) *oldest = out.empty() ? 0 : maps.at(out.front()).used;
    return out;
  }
  Map remove(uint64_t lo) {
    const auto it = maps.find(lo);
    if (it == maps.end()) return Map{};
    Map m = it->second;
    bytes[m.slot] -= m.hi - lo;
    maps.erase(it);
    return m;
  }
};

// Where a range of `need` bytes goes: the first slot (fill order) whose room is enough. -1: none has room (something must be given back).
inline int spread_place(const std::vector<uint64_t>& room, uint64_t need) {
  for (size_t i = 0; i < room.size(); ++i)
    if (room[i] >= need) return static_cast<int>(i);
  return -1;
}

// An allocation whose granules are partly backed on a full card (it shares a boundary granule with a neighbour placed there) moves to a card with room
// for all of it, when the mappings it overlaps can be given back (none fixed, none holding another operand of the product): returns that card, or -1 (the
// full card gives back its least recently used instead). `mine`: the mappings overlapping the allocation; `others`: the product's other operands.
inline int spread_move_slot(const SpreadMap& m, const std::vector<uint64_t>& room, uint64_t lo, uint64_t hi, const std::vector<std::pair<uint64_t, uint64_t>>& others) {
  for (uint64_t at : m.overlapping(lo, hi)) {
    const SpreadMap::Map& x = m.maps.at(at);
    if (x.fixed) return -1;
    for (const auto& [a, b] : others)
      if (at < m.up(b) && m.down(a) < x.hi) return -1;
  }
  return spread_place(room, m.up(hi) - m.down(lo));
}

// Where to give back when no slot has room: the slot whose victims are the least recently used (each slot asked for what it lacks). -1: no slot can make the
// room (the range is larger than a card, or everything there is in use by this product).
inline int spread_evict_slot(const SpreadMap& m, const std::vector<uint64_t>& room, uint64_t need, const std::vector<std::pair<uint64_t, uint64_t>>& keep,
                             const std::vector<uint64_t>& budget) {
  int best = -1;
  uint64_t best_t = ~0ull;
  for (size_t i = 0; i < room.size(); ++i) {
    if (need > budget[i]) continue;
    uint64_t t = 0;
    const auto v = m.victims(static_cast<int>(i), need - std::min(need, room[i]), keep, &t);
    if (v.empty() && room[i] < need) continue;
    if (v.empty()) t = 0;
    if (t < best_t) best_t = t, best = static_cast<int>(i);
  }
  return best;
}

// The verify switch's comparison (VGPU_HOST_GPU_GEMM_VERIFY): the card's 16-bit result against the host path's, as floats. worst_rel is the largest
// |card - host| / max(|host|, floor) with floor = 2^-10 of the largest |host| of the product (so values near zero in a product of large ones are judged on
// the product's scale); bytes_different counts the 16-bit elements whose bits differ; nonfinite counts elements where exactly one side is NaN or infinite.
struct ProductDiff {
  uint64_t elements = 0, different = 0, nonfinite = 0;
  double max_abs = 0, worst_rel = 0, sum_d2 = 0, sum_h2 = 0;
};
inline float half_bits_to_float(uint16_t h, bool bf16) {
  if (bf16) {
    const uint32_t u = static_cast<uint32_t>(h) << 16;
    float f;
    __builtin_memcpy(&f, &u, 4);
    return f;
  }
  const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
  float v;
  if (e == 0) v = static_cast<float>(m) * 5.9604644775390625e-8f;
  else if (e == 31) v = m ? __builtin_nanf("") : __builtin_inff();
  else {
    const uint32_t u = ((e + 112) << 23) | (m << 13);
    __builtin_memcpy(&v, &u, 4);
  }
  return s ? -v : v;
}
inline void compare_products(const uint16_t* card, const uint16_t* host, uint64_t n, bool bf16, ProductDiff* d) {
  double hmax = 0;
  for (uint64_t i = 0; i < n; ++i) {
    const double h = half_bits_to_float(host[i], bf16);
    if (h == h && h - h == 0) hmax = std::max(hmax, h < 0 ? -h : h);
  }
  const double floor = hmax > 0 ? hmax / 1024.0 : 1e-30;
  for (uint64_t i = 0; i < n; ++i) {
    ++d->elements;
    if (card[i] == host[i]) {
      const double h = half_bits_to_float(host[i], bf16);
      if (h == h && h - h == 0) d->sum_h2 += h * h;
      continue;
    }
    ++d->different;
    const double c = half_bits_to_float(card[i], bf16), h = half_bits_to_float(host[i], bf16);
    const bool cf = c == c && c - c == 0, hf = h == h && h - h == 0;
    if (cf != hf) {
      ++d->nonfinite;
      continue;
    }
    if (!cf) continue;   // (both NaN or infinite, differently encoded)
    const double diff = c > h ? c - h : h - c, ah = h < 0 ? -h : h;
    d->max_abs = std::max(d->max_abs, diff);
    d->worst_rel = std::max(d->worst_rel, diff / std::max(ah, floor));
    d->sum_d2 += diff * diff;
    d->sum_h2 += h * h;
  }
}

}  // namespace vgpu::hostgpu
