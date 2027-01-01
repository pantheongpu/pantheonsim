// Round 34 part V (patch 0142, docs/cards-r34.md): VGPU_HOST_GPU_GRAPHBOUND, a bound on a CUDA graph replay that a router's CPU challenger window runs
// node by node in the simulator.
//
// Why: the router (patch 0067, ROUTE2/ROUTE3) prices a graph replay as one unit and asks no CPU prediction for it (r27_graph_begin passes 0), so
// route2's skip of a CPU window "predicted to cost trial_ratio times the incumbent" never fires for a graph, and the budget and the early end are
// asked only after the unit is paid. A CPU window that opens on a large replay (a llama.cpp decode or prefill step of an 8B model) runs the whole graph
// in the simulator: on the L4 one such unit cost 10-12 s in 6 of 7 warm llama3.1:8b runs (decode 61-68 ms/token against 20 without it), on the T4
// 72-78 s in every warm qwen3.5:4b run.
// With the switch, a replay that a CPU challenger window runs is watched node by node: once it has run longer than `ratio` times the graph's
// incumbent price (its mean under the incumbent policy, else the incumbent's unit price) and `floor_s`, the rest of its nodes go back to the
// incumbent's rules and the CPU policy is ruled out for the run (r27::Router::rule_out: its window ends at the next unit, no window of it again).
// Same bits as any other split of a graph between the sides (node by node, each launch where its rules send it). Read through r28_env.
// No runtime in this header (tests/unit/test_turbo_graphbound_r34.cpp).
#pragma once

#include <algorithm>
#include <cstdlib>
#include <cstring>

#include "vgpu/host_gpu_r28_defaults.hpp"

namespace vgpu::hostgpu::r34gb {

struct Config {
  bool on = false;
  double ratio = 3.0;     // (route2's trial_ratio)
  double floor_s = 0.25;  // never cut a replay shorter than this (the gate_bound floor of round 29)
};

inline bool switch_on(const char* v) { return v && *v && !(v[0] == '0' && !v[1]) && std::strcmp(v, "off") != 0; }

inline double num_or(const char* v, double d) {
  if (!v || !*v) return d;
  char* end = nullptr;
  const double x = std::strtod(v, &end);
  return end != v && x >= 0 ? x : d;
}

inline Config config(const char* (*get)(const char*)) {
  Config c;
  c.on = switch_on(r28_env_with("VGPU_HOST_GPU_GRAPHBOUND", get));
  c.ratio = num_or(get("VGPU_HOST_GPU_GRAPHBOUND_RATIO"), c.ratio);
  c.floor_s = num_or(get("VGPU_HOST_GPU_GRAPHBOUND_FLOOR_S"), c.floor_s);
  return c;
}

// The seconds after which a CPU challenger's replay is cut: `ref_s` is the graph's incumbent price (<= 0: unknown, the floor alone).
inline double limit_s(const Config& c, double ref_s) { return std::max(c.floor_s, ref_s > 0 ? c.ratio * ref_s : 0.0); }

// Whether the replay that began at `t0` and is at `now` is cut.
inline bool over(const Config& c, double t0, double now, double ref_s) { return c.on && now - t0 > limit_s(c, ref_s); }

}  // namespace vgpu::hostgpu::r34gb
