// Round 37 part C (patch 0198, docs/settle-r37.md): VGPU_HOST_GPU_ROUTE_FIRSTUSE, a policy that lost its one priced run through first-use loads runs once more.
//
// Route3 judges a program that exits by its whole run. A policy's first whole run can hold loads that no later run pays: with an empty compile cache the
// driver compiles every module the card policy sends (mini-h2048 on the RTX PRO 6000: 1.19 s of one-time costs in the card's first run, 0.37 s in
// the next). Plan3 gives a policy that lost its one priced run a second one only when it lost by less than retry_ratio (1.10). The card's first run
// at 5.14 s against the default's 4.44 s is past that, so the card was never run again and the program stayed off it, although its next run takes 4.2 s.
//
// With the switch on, the one priced run keeps its one-time seconds beside its price (Price::once_s, the table's L line), and the policy also gets its
// second run when it would have been the cheapest without them. The price is then the smaller of the two, as before. What it can cost: one run, once a
// program and policy, held by the trial's bound, where the loads turn out to recur.
//
// On by default (host_gpu_r28_defaults.hpp); any value but "1" turns it off. Off: no L line is written and every plan is as before.
// No driver in this header (tests/unit/test_turbo_firstuse_r37.cpp).
#pragma once

#include "vgpu/host_gpu_r28_defaults.hpp"

namespace vgpu::hostgpu::r37fu {

inline bool on(const char* (*get)(const char*)) {
  const char* v = r28_env_with("VGPU_HOST_GPU_ROUTE_FIRSTUSE", get);
  return v && v[0] == '1' && !v[1];
}

// Whether the one-time seconds `once_s` of a whole run of `wall_s` explain that it lost to `best_s`.
inline bool explains(double wall_s, double once_s, double best_s) { return once_s > 0 && best_s > 0 && wall_s > best_s && wall_s - once_s < best_s; }

}  // namespace vgpu::hostgpu::r37fu
