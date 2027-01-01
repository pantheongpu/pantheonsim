// Round 35 part D (patch 0148, docs/t4prefill-r35.md): VGPU_HOST_GPU_GRAPHPRED's switch and its cut before a node (vgpu/host_gpu_r35_graphpred.hpp):
// patch 0142's bound asked with the time spent plus the node's CPU price; a node with no bound on its price is not started. No card.
#include <map>
#include <string>

#include "vgpu/host_gpu_r35_graphpred.hpp"
#include "vtest.hpp"

namespace gb = vgpu::hostgpu::r34gb;
namespace gp = vgpu::hostgpu::r35gp;

static std::map<std::string, std::string> g_env;
static const char* get(const char* n) {
  auto it = g_env.find(n);
  return it == g_env.end() ? nullptr : it->second.c_str();
}

VTEST(the_switch_reads_through_r28_env) {
  g_env.clear();
  VCHECK(gp::on(get) == vgpu::hostgpu::r28_default_on("VGPU_HOST_GPU_GRAPHPRED"));
  g_env["VGPU_HOST_GPU_DEFAULTS"] = "0";
  VCHECK(!gp::on(get));
  g_env["VGPU_HOST_GPU_GRAPHPRED"] = "1";
  VCHECK(gp::on(get));
  g_env.clear();
  g_env["VGPU_HOST_GPU_GRAPHPRED"] = "0";
  VCHECK(!gp::on(get));
  g_env["VGPU_HOST_GPU_GRAPHPRED"] = "off";
  VCHECK(!gp::on(get));
}

VTEST(a_node_that_would_end_past_the_bound_is_cut_before_it) {
  const gb::Config c{true, 3.0, 0.25};
  // Bound 0.6 s (3 x 0.2 s), 0.1 s spent: a node priced 1.5 s is cut before it, one priced 0.3 s runs.
  VCHECK(gp::cut_before(true, c, 10.0, 10.1, gp::Price{1.5, true}, 0.2));
  VCHECK(!gp::cut_before(true, c, 10.0, 10.1, gp::Price{0.3, true}, 0.2));
  VCHECK(!gp::cut_before(true, c, 10.0, 10.1, gp::Price{0.0, true}, 0.2));
  // The floor: an unknown or 20 ms incumbent price bounds at 0.25 s.
  VCHECK(gp::cut_before(true, c, 0.0, 0.0, gp::Price{0.3, true}, 0.02));
  VCHECK(!gp::cut_before(true, c, 0.0, 0.0, gp::Price{0.2, true}));
}

VTEST(a_node_with_no_bound_on_its_price_is_not_started) {
  const gb::Config c{true, 3.0, 0.25};
  // A loop kernel never measured (static price 3 ms, ran 1.63 s on the T4): cut before it, however small its static price.
  VCHECK(gp::cut_before(true, c, 10.0, 10.0, gp::Price{0.003, false}, 0.2));
  VCHECK(gp::cut_before(true, c, 10.0, 10.0, gp::Price{}, 0.2));
}

VTEST(off_never_cuts) {
  const gb::Config c{true, 3.0, 0.25};
  VCHECK(!gp::cut_before(false, c, 10.0, 10.1, gp::Price{100.0, true}, 0.2));
  VCHECK(!gp::cut_before(false, c, 10.0, 10.1, gp::Price{}, 0.2));
  gb::Config off = c;
  off.on = false;   // (0142's bound off: nothing is armed, nothing to cut)
  VCHECK(!gp::cut_before(true, off, 10.0, 10.1, gp::Price{100.0, true}, 0.2));
  VCHECK(!gp::cut_before(true, off, 10.0, 10.1, gp::Price{}, 0.2));
}

VTEST_MAIN
