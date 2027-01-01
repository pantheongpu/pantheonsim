// Round 36 part L (patch 0161, docs/router-r36.md): three switches of the router, each off unless set (or in kR28DefaultOn), all read through r28_env.
//
// VGPU_HOST_GPU_ROUTE_EXITCOST: a run's whole price is read in the exit hook, before the driver takes its context down. On the A10G that teardown is
// 0.066 to 0.074 s, so a program of 0.19 s on the CPU side had the card recorded at 0.184 s where the run took 0.25 s, and the card was chosen. With
// the switch a run whose driver came up is priced with the teardown added: VGPU_HOST_GPU_ROUTE_EXIT_S seconds when set, else kExitShare of the time
// the start thread took in this run (measured on the A10G only: 0.14 s started, 0.07 s to take down).
//
// VGPU_HOST_GPU_HOSTMEMO: a run planned on the CPU side alone, whose driver was never started, uses the engine's result cache as a run without a
// card does (VGPU_MEMO=0 still turns it off). The first launch or call that starts the driver ends it for the process.
//
// VGPU_HOST_GPU_GRAPHWHOLE: a CPU challenger's graph replay is priced whole before its window opens: the copy back of what only the card holds plus
// every node's CPU price. Past patch 0142's bound, or with a node that has no bounded price (patch 0148: a loop never measured), the CPU policy is
// ruled out without running a node. 0142 and 0148 find that out node by node, after the first node has paid the copy back (0.05 to 0.37 s on a 3080 Ti).
//
// No runtime in this header (tests/unit/test_turbo_router_r36.cpp).
#pragma once

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

#include "vgpu/host_gpu_r28_defaults.hpp"
#include "vgpu/host_gpu_r34_graphbound.hpp"
#include "vgpu/host_gpu_r35_graphpred.hpp"

namespace vgpu::hostgpu::r36rt {

using Get = const char* (*)(const char*);
inline bool switch_on(const char* name, Get get) { return r34gb::switch_on(r28_env_with(name, get)); }
inline bool exitcost_on(Get get) { return switch_on("VGPU_HOST_GPU_ROUTE_EXITCOST", get); }
inline bool graphwhole_on(Get get) { return switch_on("VGPU_HOST_GPU_GRAPHWHOLE", get); }
// The result cache is the user's to turn off: VGPU_MEMO set to 0 or empty.
inline bool hostmemo_on(Get get) {
  const char* m = get("VGPU_MEMO");
  if (m && (!*m || *m == '0')) return false;
  return switch_on("VGPU_HOST_GPU_HOSTMEMO", get);
}

// ---- the teardown ----
inline constexpr double kExitShare = 0.5;
// Seconds to add to a run's wall time as the exit hook reads it. `start_s`: what the driver's start took, <= 0 when it never came up.
inline double exit_s(bool on, double start_s, double set_s) {
  if (!on || start_s <= 0) return 0;
  return set_s >= 0 ? set_s : kExitShare * start_s;
}

// ---- the result cache's directory: as the launcher gives it to a run without a card ----
inline std::string memo_dir(const char* set, const char* xdg, const char* home) {
  if (set && *set) return set;
  if (xdg && *xdg) return std::string(xdg) + "/pantheonsim-turbo/memo";
  if (home && *home) return std::string(home) + "/.cache/pantheonsim-turbo/memo";
  return "";
}

// Launches offered to the cache and, of them, those a stored result answered (they count as simulator launches in the engine's totals).
struct MemoCounts {
  std::atomic<uint64_t> asked{0}, replayed{0};
};
inline MemoCounts& memo_counts() {
  static MemoCounts c;
  return c;
}

// ---- a graph replay priced whole ----
struct Whole {
  double s = 0;          // the copy back and the nodes priced so far
  bool bounded = true;   // no node without a bound seen
  bool past(const r34gb::Config& c, double ref_s) const { return !bounded || s > r34gb::limit_s(c, ref_s); }
  void add(const r35gp::Price& p) {
    s += p.s;
    bounded = bounded && p.bounded;
  }
};

}  // namespace vgpu::hostgpu::r36rt
