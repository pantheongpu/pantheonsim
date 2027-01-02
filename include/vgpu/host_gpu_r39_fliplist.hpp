// Round 39 part b (docs/splitgive-r39.md section 4, patch 0242): VGPU_HOST_GPU_FLIPLIST, a change of side costs what was touched since the last one, not what is live.
//
// With lazy pulls (patch 0072) a launch of the simulator's between the card's leaves the card's chunks where they are, dropped here and answered on their first touch. Nothing is copied,
// but every chunk of 64 KiB was looked up in LazyPull's table on the way out and again on the way back: 536,000 of them for 33 GiB, about 100 ms a refused launch.
//
// A chunk that is live in that table (dropped, not touched) is the card's in the Residency whenever the card has the memory, and stays live over the next change of side. So an allocation
// remembers the chunks that are NOT live (Flip::dead), LazyPull says which chunks stopped being live (take_gone), and
//  - on the way out only the dead chunks are looked at: those the card holds alone are made lazy (and are dead no longer), shared ones are kept, as before;
//  - on the way back every chunk but the dead ones is the card's, without a lookup.
// A chunk named dead that is live costs a lookup. The other mistake would lose data, so every place LazyPull ends a chunk's life says it, and "check" compares each way back with a walk
// of the whole table.
//
// "1": on; "check": on, and compared (tests); anything else: off (read through r28_env, not a default).
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <utility>
#include <vector>

#include "vgpu/host_gpu_r28_defaults.hpp"

namespace vgpu::hostgpu::r39fl {

struct Switch {
  bool on = false, check = false;
};
inline Switch switch_with(const char* (*get)(const char*)) {
  Switch s;
  const char* v = r28_env_with("VGPU_HOST_GPU_FLIPLIST", get);
  s.check = v && std::strcmp(v, "check") == 0;
  s.on = s.check || (v && v[0] == '1' && !v[1]);
  return s;
}

struct Flip {
  std::vector<uint64_t> dead;   // chunk indices that may not be live, in no order until tidy()
  bool tidied = false;
  bool parked = false;          // the simulator has the memory (between the way out and the way back)
  void add(uint64_t c) {
    dead.push_back(c);
    tidied = false;
  }
  const std::vector<uint64_t>& tidy() {
    if (!tidied) {
      std::sort(dead.begin(), dead.end());
      dead.erase(std::unique(dead.begin(), dead.end()), dead.end());
      tidied = true;
    }
    return dead;
  }
  // The chunks `tried` (sorted) were made lazy, but for `failed` (sorted).
  void armed(const std::vector<uint64_t>& tried, const std::vector<uint64_t>& failed) {
    tidy();
    std::vector<uint64_t> live, left;
    std::set_difference(tried.begin(), tried.end(), failed.begin(), failed.end(), std::back_inserter(live));
    std::set_difference(dead.begin(), dead.end(), live.begin(), live.end(), std::back_inserter(left));
    dead.swap(left);
  }
};

// The way out: which of the dead chunks have to be made lazy (the card's alone) and which are shared and may be kept. R: Residency.
template <class R, class W>
void out(Flip& f, const R& r, W card, W both, std::vector<uint64_t>* pull, std::vector<uint64_t>* shared) {
  pull->clear();
  shared->clear();
  for (const uint64_t c : f.tidy()) {
    if (c >= r.chunks()) continue;
    if (r.at(c) == card) pull->push_back(c);
    else if (r.at(c) == both) shared->push_back(c);
  }
}
// The way back: every chunk is the card's but the dead ones, which are what they are now.
template <class R>
void back(Flip& f, R& r) {
  if (r.count(decltype(r.at(0)){}) == 0 && f.tidy().empty()) return;   // (nothing is the simulator's alone: Where::Host is 0)
  std::vector<std::pair<uint64_t, decltype(r.at(0))>> was;
  for (const uint64_t c : f.tidy())
    if (c < r.chunks()) was.emplace_back(c, r.at(c));
  r.card_launched();
  for (const auto& [c, w] : was) r.set(c, w);
}

}  // namespace vgpu::hostgpu::r39fl
