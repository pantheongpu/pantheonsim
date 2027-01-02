// Round 38 part A (docs/bigroute-r38.md, patch 0217): VGPU_HOST_GPU_BIGROUTE, a program whose device memory is larger than the host card.
//
// A launch reads any address, so it needs all live memory on the card; a library product names its operands. Before, such a program filled the card once, in the order its
// memory was first used, every later product was refused, and the router then measured the CPU against that. With the switch on, while the live memory does not fit:
//   - the program's own kernels run in the simulator, without being asked about one by one, and the router neither tries policies nor records the run;
//   - products of the card's libraries run on the card when their matrix is there, or can be brought there. A full card gives a matrix up only for one that has saved clearly
//     more time lately (Worth), copy included. So a dense model, whose matrices are all used alike, keeps a fixed part on the card and runs the rest on the CPU; a mixture of
//     experts keeps the experts in use there.
// When the program frees enough, everything is as before. One card only: with several, patch 0063's spread takes the products as before.
//
// Here: the switch, what fits, what a matrix is worth, which mappings go; without a card (unit test tests/unit/test_turbo_bigroute_r38.cpp).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <unordered_map>
#include <vector>

#include "vgpu/host_gpu_r28_defaults.hpp"
#if __has_include("vgpu/host_gpu_r38_split.hpp")
#include "vgpu/host_gpu_r38_split.hpp"   // (part B, patch 0218)
#define VGPU_R38_SPLIT 1
#endif

namespace vgpu::hostgpu::r38br {

inline bool switch_with(const char* (*get)(const char*)) {
  const char* v = r28_env_with("VGPU_HOST_GPU_BIGROUTE", get);
  return v && v[0] == '1' && !v[1];
}
inline bool process_on() {
  static const bool on = switch_with([](const char* n) -> const char* { return std::getenv(n); });
  return on;
}
// Part B backs what does not fit with host memory at the same addresses: then everything "fits", and launches stay on the card. Asked each time (it can turn false).
inline bool overflow_host_backed() {
#ifdef VGPU_R38_SPLIT
  return vgpu::hostgpu::r38sp::overflow_host_backed();
#else
  return false;
#endif
}

inline constexpr uint64_t kRoom = 512ull << 20;   // kept free beside the program's memory: the libraries' own workspace, the results of the products

// What the card can hold of the program: what is free now and what the program has there already, less the reserve. Not the card's total: another process may hold a part of it.
inline uint64_t capacity(uint64_t free_now, uint64_t backed, uint64_t reserve) { return free_now + backed > reserve ? free_now + backed - reserve : 0; }

// Whether the live memory fits. Once it does not, it has to shrink by a tenth to fit again.
struct Fit {
  bool big = false;
  bool update(uint64_t live, uint64_t capacity) {
    if (!capacity) return big;
    big = big ? live > capacity - capacity / 10 : live > capacity;
    return big;
  }
};

// A policy that puts a program's launches on the card before it has measured them (patch 0183, a PyTorch program's first run) must not begin once the program did not fit, also when
// it fits again. A partly held card alone does not forbid it: a program that fits what is free runs there as before.
inline bool card_first(bool did_not_fit) { return !did_not_fit; }

// What having a matrix on the card has saved lately, in seconds: every product of it adds the CPU's time less the card's; it halves every `half` products of the program.
class Worth {
 public:
  void note(uint64_t base, double saved_s) {
    ++now_;
    Entry& e = m_[base];
    e.s = decayed(e) + std::max(saved_s, 0.0);
    e.at = now_;
  }
  double of(uint64_t base) const {
    const auto it = m_.find(base);
    return it == m_.end() ? 0 : decayed(it->second);
  }
  void forget(uint64_t base) { m_.erase(base); }
  size_t size() const { return m_.size(); }
  double half() const { return 8.0 * static_cast<double>(std::max<size_t>(m_.size(), 64)); }   // (about eight passes over the model)

 private:
  struct Entry {
    double s = 0;
    uint64_t at = 0;
  };
  double decayed(const Entry& e) const { return e.s * std::exp2(-static_cast<double>(now_ - e.at) / half()); }
  std::unordered_map<uint64_t, Entry> m_;
  uint64_t now_ = 0;
};

inline constexpr double kClearly = 1.5;   // (matrices used alike must not take turns)
inline bool worth_swapping(double newcomer_s, double victims_s, double copy_s) { return newcomer_s > kClearly * victims_s + copy_s; }

// A mapping of the window that may go: its bytes and what the matrices in it are worth.
struct Piece {
  uint64_t lo = 0, bytes = 0;
  double worth = 0;
};
// The cheapest pieces that free `need` bytes (all of them when they do not); *worth: their sum.
inline std::vector<Piece> victims(std::vector<Piece> all, uint64_t need, double* worth) {
  std::sort(all.begin(), all.end(), [](const Piece& a, const Piece& b) { return a.worth != b.worth ? a.worth < b.worth : a.lo > b.lo; });   // (of equals the last mapped goes first)
  std::vector<Piece> out;
  uint64_t got = 0;
  *worth = 0;
  for (const Piece& p : all) {
    if (got >= need) break;
    out.push_back(p);
    got += p.bytes;
    *worth += p.worth;
  }
  return out;
}

}  // namespace vgpu::hostgpu::r38br
