// Round 35 part D (patch 0148, docs/t4prefill-r35.md): VGPU_HOST_GPU_GRAPHPRED, patch 0142's bound on a CPU challenger's graph replay asked before each
// node with that node's CPU price.
//
// Why: 0142 asks its bound at each node launch with the time already spent, so a node that alone runs far past the bound is paid in full before the
// replay goes back to the incumbent. On the T4 the qwen3.5:4b warm prefill's CPU window was cut after 1.72 s where its bound was 0.25 s: its sixth
// node, a stream-k mul_mat_q (40 blocks that loop over the whole matrix), ran 1.63 s in the simulator, and the warm prefills lost 14% to
// VGPU_HOST_GPU_DEFAULTS=0 while the other nine prefills were 40% faster (docs/cards-r34.md 4.2). Its static price was 3 ms: a static count does not
// bound a kernel with a loop.
// With the switch a node runs on the CPU side only if the time spent plus its price stays within the bound, and its price is known: measured (the
// simulator ran the kernel at that grid in this run), or the static price of a kernel with no loop (the count then bounds the work). A kernel with a
// loop and no measure is not started: the replay is cut there, as 0142 cuts it (the rest of the nodes follow the incumbent's rules, the CPU policy is
// ruled out for the run). Same bits. Read through r28_env. No runtime in this header (tests/unit/test_turbo_graphpred_r35.cpp).
#pragma once

#include "vgpu/host_gpu_r28_defaults.hpp"
#include "vgpu/host_gpu_r34_graphbound.hpp"

namespace vgpu::hostgpu::r35gp {

inline bool on(const char* (*get)(const char*)) { return r34gb::switch_on(r28_env_with("VGPU_HOST_GPU_GRAPHPRED", get)); }

// A node's CPU price: `s` seconds, `bounded` when it is a bound on what the node can cost (measured, or a loop-free kernel's static price).
struct Price {
  double s = 0;
  bool bounded = false;
};

// Whether a replay begun at `t0` (0142's bound `c`, its reference `ref_s`) is cut before a node starting at `now` priced `p` on the CPU side.
inline bool cut_before(bool on, const r34gb::Config& c, double t0, double now, const Price& p, double ref_s = 0) {
  if (!on || !c.on) return false;
  return !p.bounded || now + p.s - t0 > r34gb::limit_s(c, ref_s);
}

}  // namespace vgpu::hostgpu::r35gp
