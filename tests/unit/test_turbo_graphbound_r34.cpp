// Round 34 part V (patch 0142, docs/cards-r34.md): VGPU_HOST_GPU_GRAPHBOUND's switch and bound (vgpu/host_gpu_r34_graphbound.hpp), and the router's
// rule_out that the runtime calls when it cuts a CPU challenger's graph replay (the window ends at the next unit, CPU not explored again). No card.
#include <map>
#include <string>

#include "vgpu/host_gpu_r27_route.hpp"
#include "vgpu/host_gpu_r34_graphbound.hpp"
#include "vtest.hpp"

namespace gb = vgpu::hostgpu::r34gb;
namespace r27 = vgpu::hostgpu::r27;

static std::map<std::string, std::string> g_env;
static const char* get(const char* n) {
  auto it = g_env.find(n);
  return it == g_env.end() ? nullptr : it->second.c_str();
}

VTEST(the_switch_reads_through_r28_env) {
  // The switch: on by the 0090 defaults list unless DEFAULTS=0; 0/off turn it off; set explicitly it wins over DEFAULTS=0.
  g_env.clear();
  const bool listed = vgpu::hostgpu::r28_default_on("VGPU_HOST_GPU_GRAPHBOUND");
  VCHECK(gb::config(get).on == listed);
  g_env["VGPU_HOST_GPU_DEFAULTS"] = "0";
  VCHECK(!gb::config(get).on);
  g_env["VGPU_HOST_GPU_GRAPHBOUND"] = "1";
  VCHECK(gb::config(get).on);
  g_env.clear();
  g_env["VGPU_HOST_GPU_GRAPHBOUND"] = "0";
  VCHECK(!gb::config(get).on);
  g_env["VGPU_HOST_GPU_GRAPHBOUND"] = "off";
  VCHECK(!gb::config(get).on);
  // Tuning.
  g_env["VGPU_HOST_GPU_GRAPHBOUND"] = "1";
  g_env["VGPU_HOST_GPU_GRAPHBOUND_RATIO"] = "5";
  g_env["VGPU_HOST_GPU_GRAPHBOUND_FLOOR_S"] = "0.1";
  gb::Config c = gb::config(get);
  VCHECK(c.on && c.ratio == 5.0 && c.floor_s == 0.1);
  g_env["VGPU_HOST_GPU_GRAPHBOUND_RATIO"] = "x";
  g_env["VGPU_HOST_GPU_GRAPHBOUND_FLOOR_S"] = "-1";
  c = gb::config(get);
  VCHECK(c.ratio == 3.0 && c.floor_s == 0.25);
}

VTEST(the_bound_is_ratio_times_the_incumbent_never_under_the_floor) {
  gb::Config c;
  // The bound: ratio x the incumbent's price, never under the floor; unknown price: the floor.
  c = gb::Config{true, 3.0, 0.25};
  VCHECK(gb::limit_s(c, 0.020) == 0.25);          // a 20 ms decode step on the card: cut after 0.25 s, not 60 ms
  VCHECK(gb::limit_s(c, 0.5) == 1.5);
  VCHECK(gb::limit_s(c, 0) == 0.25);
  VCHECK(!gb::over(c, 10.0, 10.2, 0.02));
  VCHECK(gb::over(c, 10.0, 10.3, 0.02));
  VCHECK(!gb::over(c, 10.0, 11.4, 0.5));
  VCHECK(gb::over(c, 10.0, 11.6, 0.5));
  gb::Config off = c;
  off.on = false;
  VCHECK(!gb::over(off, 0, 1e9, 0.01));           // off: never
}

VTEST(rule_out_ends_the_cpu_window_and_keeps_cpu_out) {
  // rule_out ends a CPU challenger window at the next unit and keeps CPU out of later rounds (route2 on; off: no effect).
  for (bool route2 : {true, false}) {
    r27::Config rc;
    rc.route2 = route2;
    rc.gate_units = 4;
    rc.gate_s = 0;
    rc.budget = 1.0;
    r27::Router r(rc, r27::kDefault);
    double t = 0;
    int guard = 0;
    while (!(r.exploring() && r.policy() == r27::kCpu) && ++guard < 20000) {
      r.begin(r27::graph_key(reinterpret_cast<void*>(0x1000)), t);
      t += 0.01;
    }
    if (!route2) {   // (nothing to check beyond: rule_out is route2's)
      continue;
    }
    VCHECK(r.exploring() && r.policy() == r27::kCpu);
    r.rule_out(r27::kCpu);
    VCHECK(r.tried(r27::kCpu));
    r.begin(r27::graph_key(reinterpret_cast<void*>(0x1000)), t + 5.0);   // (the cut replay's unit closes here)
    // (the window ends at this unit, by the rule-out or by its length: the cut replay ran past window_max_s)
    VCHECK(r.policy() != r27::kCpu);
    bool cpu_again = false;
    for (int i = 0; i < 20000; ++i) {
      t += 0.01;
      cpu_again = cpu_again || r.begin(r27::graph_key(reinterpret_cast<void*>(0x1000)), t + 5.0) == r27::kCpu;
    }
    VCHECK(!cpu_again);
  }
}

VTEST_MAIN
