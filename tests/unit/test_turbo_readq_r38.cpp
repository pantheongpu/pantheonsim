// Round 38 part D (patch 0220, docs/ptdecode-r38.md): VGPU_HOST_GPU_READQ (vgpu/host_gpu_r38_readq.hpp). No card.
#include <map>
#include <string>

#include "vgpu/host_gpu_r38_readq.hpp"
#include "vtest.hpp"

namespace rq = vgpu::hostgpu::r38rq;

static std::map<std::string, std::string> g_env;
static const char* get(const char* n) {
  auto it = g_env.find(n);
  return it == g_env.end() ? nullptr : it->second.c_str();
}

VTEST(the_switch_follows_the_default_list) {
  g_env.clear();
  VCHECK(rq::on_with(get) == vgpu::hostgpu::r28_default_on("VGPU_HOST_GPU_READQ"));
  g_env["VGPU_HOST_GPU_DEFAULTS"] = "0";
  VCHECK(!rq::on_with(get));
  g_env["VGPU_HOST_GPU_READQ"] = "1";
  VCHECK(rq::on_with(get));
  for (const char* v : {"0", "", "yes", "11"}) {
    g_env["VGPU_HOST_GPU_READQ"] = v;
    VCHECK(!rq::on_with(get));
  }
}

VTEST(only_a_read_behind_launches_of_this_process_is_queued) {
  rq::Ask a;
  a.on = a.inflight = true;
  VCHECK(rq::queued(a));
  for (int i = 0; i < 4; ++i) {
    rq::Ask b = a;
    if (i == 0) b.on = false;
    if (i == 1) b.inflight = false;   // (nothing to wait for: one copy)
    if (i == 2) b.map_due = true;     // (the wait's write map may change what the card holds)
    if (i == 3) b.helper = true;
    VCHECK(!rq::queued(b));
  }
}

VTEST(the_line) {
  char b[120];
  rq::line({12, 3}, b, sizeof b);
  VCHECK(std::string(b) == "host_gpu_readq: on=1 queued=12 refused=3");
}

VTEST_MAIN
