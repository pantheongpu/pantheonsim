// Round 35 part C (docs/triton-r35.md): VGPU_HOST_GPU_STEADYLOAD, a guard on route3's rule 4 (vgpu/host_gpu_r29_router3.hpp).
//
// Rule 4 judges programs that are "mostly their load" by their steady part (busy time after the tracked allocations reached load_peak of their
// peak, less one-time costs) instead of by their whole run. That is right when what comes before the steady part is a load every policy pays alike
// (real Ergo: ~370 s of weights on each policy, the card's 0.15 s of saving inside the load's noise). It is wrong when the part before the steady
// part is the program's work: a clang-built CUDA program (round 35 part C) makes all its buffers first, reaches its only checkpoint at unit 64 of 80,
// and its steady part is the last 16 launches (default 0.0005 s, card 0.0032 s). Its whole runs were default 1.342 s and card 0.405 s, but rule 4
// chose the default on the noise of those 16 launches, and the program settled 3.6x slower than its own card run.
//
// With the switch on, rule 4 (choose_steady, and the ratio route3 prices policies by) applies only while the part before the steady part (whole run
// less steady part) is a common load: the dearest candidate's under `ratio` times the cheapest's. Otherwise route2's whole-run rules decide.
// "1" (in 0090's list, read through r28_env): ratio 1.5. A number > 1: that ratio. "0" (or VGPU_HOST_GPU_DEFAULTS=0): off, rule 4 as before.
// Resolved at the first use; a test sets the ratio with set_ratio().
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdlib>

#include "vgpu/host_gpu_r28_defaults.hpp"

namespace vgpu::hostgpu::r35sl {

// The switch's value as a ratio: 0 off.
inline double parse_ratio(const char* v) {
  if (!v || !*v || (v[0] == '0' && !v[1])) return 0;
  if (v[0] == '1' && !v[1]) return 1.5;
  char* e = nullptr;
  const double d = std::strtod(v, &e);
  return e && !*e && d > 1 ? d : 0;
}

inline std::atomic<long>& ratio_state() {   // the ratio in thousandths; -1 not resolved yet
  static std::atomic<long> s{-1};
  return s;
}
inline void set_ratio(double r) { ratio_state().store(r > 1 ? static_cast<long>(r * 1000 + 0.5) : 0, std::memory_order_relaxed); }
inline double ratio() {
  long v = ratio_state().load(std::memory_order_relaxed);
  if (v < 0) {
    set_ratio(parse_ratio(r28_env("VGPU_HOST_GPU_STEADYLOAD")));
    v = ratio_state().load(std::memory_order_relaxed);
  }
  return static_cast<double>(v) / 1000.0;
}

// The part of a priced run before its steady part (a route2 Price: wall_s, steady_s).
template <class P>
inline double pre_steady(const P& q) { return std::max(0.0, q.wall_s - q.steady_s); }

// Whether the parts before the steady parts of `a` and `b` are one common load (always true with the switch off).
template <class P>
inline bool common_load(const P& a, const P& b, double r = ratio()) {
  if (r <= 0) return true;
  const double x = pre_steady(a), y = pre_steady(b), lo = std::min(x, y), hi = std::max(x, y);
  return lo > 0 ? hi <= r * lo : hi <= 0;
}

// The same over candidates `cand[0..n)` of the prices `p`: the dearest part before the steady part against the cheapest.
template <class P>
inline bool common_load_all(const P* p, const int* cand, int n, double r = ratio()) {
  if (r <= 0 || n < 2) return true;
  int lo = cand[0], hi = cand[0];
  for (int i = 1; i < n; ++i) {
    if (pre_steady(p[cand[i]]) < pre_steady(p[lo])) lo = cand[i];
    if (pre_steady(p[cand[i]]) > pre_steady(p[hi])) hi = cand[i];
  }
  return common_load(p[lo], p[hi], r);
}

}  // namespace vgpu::hostgpu::r35sl
