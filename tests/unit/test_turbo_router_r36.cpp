// Round 36 part L (patch 0161, docs/router-r36.md): VGPU_HOST_GPU_ROUTE_EXITCOST, _HOSTMEMO and _GRAPHWHOLE (vgpu/host_gpu_r36_router.hpp), and the
// router's cpu_due. No card.
#include <map>
#include <string>

#include "vgpu/host_gpu_r27_route.hpp"
#include "vgpu/host_gpu_r28_route2.hpp"
#include "vgpu/host_gpu_r36_router.hpp"
#include "vtest.hpp"

namespace gb = vgpu::hostgpu::r34gb;
namespace gp = vgpu::hostgpu::r35gp;
namespace rt = vgpu::hostgpu::r36rt;
namespace r27 = vgpu::hostgpu::r27;
namespace r2 = vgpu::hostgpu::r28route2;

static std::map<std::string, std::string> g_env;
static const char* get(const char* n) {
  auto it = g_env.find(n);
  return it == g_env.end() ? nullptr : it->second.c_str();
}

VTEST(the_switches_read_through_r28_env) {
  const std::pair<const char*, bool (*)(rt::Get)> all[] = {
      {"VGPU_HOST_GPU_ROUTE_EXITCOST", rt::exitcost_on}, {"VGPU_HOST_GPU_HOSTMEMO", rt::hostmemo_on}, {"VGPU_HOST_GPU_GRAPHWHOLE", rt::graphwhole_on}};
  for (const auto& [name, on] : all) {
    g_env.clear();
    VCHECK(on(get) == vgpu::hostgpu::r28_default_on(name));
    g_env["VGPU_HOST_GPU_DEFAULTS"] = "0";
    VCHECK(!on(get));
    g_env[name] = "1";
    VCHECK(on(get));
    g_env.clear();
    g_env[name] = "0";
    VCHECK(!on(get));
  }
}

VTEST(the_users_memo_off_wins) {
  g_env.clear();
  g_env["VGPU_HOST_GPU_HOSTMEMO"] = "1";
  VCHECK(rt::hostmemo_on(get));
  g_env["VGPU_MEMO"] = "0";
  VCHECK(!rt::hostmemo_on(get));
  g_env["VGPU_MEMO"] = "1";
  VCHECK(rt::hostmemo_on(get));
}

VTEST(the_teardown_is_added_only_when_the_driver_came_up) {
  VCHECK(rt::exit_s(false, 0.14, -1) == 0);
  VCHECK(rt::exit_s(true, 0, -1) == 0);
  VCHECK(rt::exit_s(true, 0, 0.07) == 0);
  VCHECK(rt::exit_s(true, 0.14, -1) > 0.069 && rt::exit_s(true, 0.14, -1) < 0.071);
  VCHECK(rt::exit_s(true, 0.14, 0.2) == 0.2);
  VCHECK(rt::exit_s(true, 0.14, 0) == 0);
}

// silu on the A10G as its record held it: card 0.184 s against cpu 0.188 s chose the card, whose runs take 0.25 s.
VTEST(the_teardown_turns_the_choice_of_a_short_program) {
  r2::Config2 c;
  c.first_cheapest = true;
  r2::Record2 r;
  r.p[r27::kDefault].n = r.p[r27::kCard].n = r.p[r27::kCpu].n = 1;
  r.p[r27::kDefault].wall_n = r.p[r27::kCard].wall_n = r.p[r27::kCpu].wall_n = 1;
  r.p[r27::kDefault].wall_s = 0.190;
  r.p[r27::kCard].wall_s = 0.184;
  r.p[r27::kCpu].wall_s = 0.188;
  VCHECK(r2::choose(r, c) == r27::kCard);
  r.p[r27::kDefault].wall_s += rt::exit_s(true, 0.14, -1);
  r.p[r27::kCard].wall_s += rt::exit_s(true, 0.14, -1);
  VCHECK(r2::choose(r, c) == r27::kCpu);
  // A program the card halves keeps the card.
  r.p[r27::kCpu].wall_s = 0.6;
  VCHECK(r2::choose(r, c) == r27::kCard);
}

VTEST(a_replay_is_priced_whole) {
  const gb::Config c{true, 3.0, 0.25};
  rt::Whole w;
  w.add(gp::Price{0.1, true});
  VCHECK(!w.past(c, 0.002));
  w.add(gp::Price{0.2, true});
  VCHECK(w.past(c, 0.002));    // (0.3 s against the 0.25 s floor)
  VCHECK(!w.past(c, 0.2));     // (3 x 0.2 s)
  // One node with no bound refuses the replay, whatever the sum.
  rt::Whole u;
  u.add(gp::Price{0.0002, true});
  u.add(gp::Price{0, false});
  VCHECK(u.past(c, 10.0));
  // The copy back alone can be past the bound.
  rt::Whole p;
  p.s = 0.4;
  VCHECK(p.past(c, 0.002));
}

VTEST(the_cache_directory_follows_the_launchers) {
  VCHECK(rt::memo_dir("/x", "/c", "/h") == "/x");
  VCHECK(rt::memo_dir(nullptr, "/c", "/h") == "/c/pantheonsim-turbo/memo");
  VCHECK(rt::memo_dir("", "", "/h") == "/h/.cache/pantheonsim-turbo/memo");
  VCHECK(rt::memo_dir(nullptr, nullptr, nullptr).empty());
}

// The cpu window is due from the round's plan until it opens and while it is open; ruled out before it, no unit of it runs.
VTEST(cpu_due_and_a_rule_out_before_the_window) {
  for (const bool rule : {false, true}) {
    r27::Config c;
    c.route2 = true;
    c.gate_units = 64;
    c.gate_s = 0;
    c.window_units = 32;
    c.window_min_s = 0;
    r27::Router r(c, r27::kDefault, -1);
    double t = 0;
    bool due = false;
    uint64_t cpu_units = 0;
    VCHECK(!r.cpu_due());
    for (int i = 0; i < 4000; ++i) {
      if (r.cpu_due()) {
        due = true;
        if (rule) r.rule_out(r27::kCpu);
      }
      cpu_units += r.begin(1 + i % 8, t, false, false) == r27::kCpu;
      t += 1e-3;
    }
    VCHECK(due);
    VCHECK((cpu_units == 0) == rule);
  }
}

VTEST_MAIN
