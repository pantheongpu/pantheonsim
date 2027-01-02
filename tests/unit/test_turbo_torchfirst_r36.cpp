// Round 36 part L5 (patch 0176, docs/torchfirst-r36.md): VGPU_HOST_GPU_TORCHFIRST (vgpu/host_gpu_r36_torchfirst.hpp) and the router's Session::first. No card.
#include <map>
#include <string>

#include "vgpu/host_gpu_r27_route.hpp"
#include "vgpu/host_gpu_r28_route2.hpp"
#include "vgpu/host_gpu_r36_torchfirst.hpp"
#include "vtest.hpp"

namespace tf = vgpu::hostgpu::r36tf;
namespace r27 = vgpu::hostgpu::r27;
namespace r2 = vgpu::hostgpu::r28route2;

static std::map<std::string, std::string> g_env;
static const char* get(const char* n) {
  auto it = g_env.find(n);
  return it == g_env.end() ? nullptr : it->second.c_str();
}
static r2::Config2 config() {
  r2::Config2 c;
  c.route3 = true;
  return c;
}
// `n` units of `s` seconds each from `t` on; the time after them.
static double run(r27::Router& r, r2::Session& ses, double t, int n, double s, double pred = 0) {
  for (int i = 0; i < n; ++i, t += s) {
    r.begin(1, t);
    ses.unit(t, -1, 0, 0, t, pred);
  }
  return t;
}

VTEST(the_switch_reads_through_r28_env) {
  g_env.clear();
  VCHECK(tf::on(get) == vgpu::hostgpu::r28_default_on("VGPU_HOST_GPU_TORCHFIRST"));
  g_env["VGPU_HOST_GPU_DEFAULTS"] = "0";
  VCHECK(!tf::on(get));
  g_env["VGPU_HOST_GPU_TORCHFIRST"] = "1";
  VCHECK(tf::on(get));
  g_env.clear();
  for (const char* v : {"", "0", "off"}) {
    g_env["VGPU_HOST_GPU_TORCHFIRST"] = v;
    VCHECK(!tf::on(get));
  }
}

VTEST(only_pytorchs_library_counts) {
  VCHECK(tf::is_torch("/x/torch/lib/libtorch_cuda.so"));
  VCHECK(tf::is_torch("libtorch_cuda.so"));
  VCHECK(!tf::is_torch("/x/torch/lib/libtorch_cuda_linalg.so"));
  VCHECK(!tf::is_torch("/x/libtorch_cuda.so/libother.so"));
  VCHECK(!tf::is_torch(""));
  VCHECK(!tf::is_torch(nullptr));
  VCHECK(!tf::torch_loaded());   // (this test has none)
}

VTEST(from_the_start_the_run_is_the_cards_price) {
  r27::Router r(r27::Config{}, r27::kDefault);
  r2::Session s(config(), &r, false);
  VCHECK(s.first(r27::kCard));
  VCHECK(!s.first(r27::kCard));   // (once)
  VCHECK(r.policy() == r27::kCard && r.is_fixed());
  VCHECK(s.wants_prediction());
  const double t = run(r, s, 0, 300, 0.01, 0.1);
  r2::Record2 rec;
  s.store(rec, t);
  VCHECK(rec.p[r27::kCard].n == 1 && rec.p[r27::kCard].wall_n == 1 && rec.p[r27::kDefault].n == 0);
  VCHECK(rec.steady == -1 && rec.cold_ck == 0 && r2::r3::card_first(rec));
  VCHECK(r2::cpu_predicted_out(rec, config()));   // (30 s predicted against 3 s)
  // Nothing is worth a trial then: the default would keep part of the launches in a simulator predicted 10 times dearer.
  VCHECK(r2::plan(&rec, config()).kind == r2::Plan::Choice && r2::plan(&rec, config()).policy == r27::kCard);
  // Not predicted out: the card once more, warm, whether or not a helper still finalizes.
  rec.pred_cpu_s = 0;
  r2::Plan again = r2::plan(&rec, config());
  VCHECK(again.kind == r2::Plan::Trial && again.policy == r27::kCard && again.ref < 0);
  VCHECK(r2::r3::defer_card(again, rec, config(), 3).policy == r27::kCard);
  {
    r27::Router r2nd(r27::Config{}, r27::kDefault);
    r2::Session w(config(), &r2nd, false);
    w.take(rec);
    w.store(rec, run(r2nd, w, 0, 300, 0.01));
    VCHECK(!w.ended() && rec.p[r27::kCard].n == 2);
  }
  // Then the next run tries the cpu, held to the card's price; a slower one ends, and the default is not tried.
  rec.pred_cpu_s = 0;
  r27::Router r1(r27::Config{}, r27::kDefault);
  r2::Session n(config(), &r1, false);
  n.take(rec);
  VCHECK(n.the_plan().kind == r2::Plan::Trial && n.the_plan().policy == r27::kCpu && n.the_plan().ref == r27::kCard);
  run(r1, n, 0, 300, 0.05);
  VCHECK(n.ended_by() < 0.2 * 3);   // (a tenth of the card's 3 s and a unit or two, not a quarter)
  VCHECK(n.ended() && r1.policy() == r27::kCard);
  n.store(rec, 20);
  VCHECK(rec.p[r27::kCpu].aborted == 1);
  VCHECK(r2::plan(&rec, config()).kind == r2::Plan::Choice && r2::plan(&rec, config()).policy == r27::kCard);
  // A cpu run that was priced whole leaves the default to try.
  rec.p[r27::kCpu].aborted = 0;
  rec.p[r27::kCpu].n = rec.p[r27::kCpu].wall_n = 1, rec.p[r27::kCpu].wall_s = 3.1;
  VCHECK(r2::plan(&rec, config()).kind == r2::Plan::Trial && r2::plan(&rec, config()).policy == r27::kDefault);
}

VTEST(a_first_run_held_out_of_its_price_is_followed_by_the_card) {
  r2::Record2 rec;
  rec.runs = 1;
  rec.p[r27::kCard].held = 1;
  const r2::Plan p = r2::plan(&rec, config());
  VCHECK(p.kind == r2::Plan::Trial && p.policy == r27::kCard);
}

VTEST(a_record_with_a_priced_default_is_planned_by_the_usual_rules) {   // (no cold run on record, as ROUTE_ENDCOST's test: the cpu's trial, not the card again)
  r2::Record2 rec;
  rec.runs = 2;
  for (int p : {r27::kDefault, r27::kCard}) rec.p[p].n = rec.p[p].wall_n = 1, rec.p[p].wall_s = p == r27::kCard ? 4 : 17;
  VCHECK(!r2::r3::card_first(rec));
  const r2::Plan p = r2::plan(&rec, config());
  VCHECK(p.kind == r2::Plan::Trial && p.policy == r27::kCpu && p.ref == r27::kCard);
}

VTEST(only_before_the_first_unit) {
  r27::Router r(r27::Config{}, r27::kDefault);
  r2::Session s(config(), &r, false);
  run(r, s, 0, 1, 0.01);
  VCHECK(!s.first(r27::kCard));
  VCHECK(r.policy() == r27::kDefault && s.the_plan().kind == r2::Plan::Cold);
}

VTEST(a_first_run_that_loses_goes_on_as_a_cold_run) {
  r27::Router r(r27::Config{}, r27::kDefault);
  r2::Session s(config(), &r, false);
  VCHECK(!s.first_back());   // (not on the card first)
  VCHECK(s.first(r27::kCard));
  double t = run(r, s, 0, 300, 0.01);
  r2::Record2 rec;
  s.store(rec, -1);   // (a server's checkpoint: priced as the card's so far)
  VCHECK(rec.p[r27::kCard].n == 1);
  VCHECK(s.first_back());
  VCHECK(!s.first_back());
  VCHECK(r.policy() == r27::kDefault && !r.is_fixed() && !s.applied() && s.the_plan().kind == r2::Plan::Cold);
  t = run(r, s, t, 200, 0.01);
  s.store(rec, t);
  VCHECK(rec.runs == 1 && rec.p[r27::kCard].n == 0 && rec.p[r27::kCard].aborted == 0 && rec.cold_units == 500);
  VCHECK(!r2::r3::card_first(rec));
  // Past the gate it explores like any cold run.
  run(r, s, t, 3000, 0.01);
  VCHECK(r.past_gate());
}

VTEST(a_record_found_late_plans_the_run) {
  r2::Record2 rec;
  rec.runs = 3;
  for (int p : {r27::kDefault, r27::kCard, r27::kCpu}) rec.p[p].n = rec.p[p].wall_n = 1, rec.p[p].wall_s = p == r27::kCpu ? 1 : 5;
  r27::Router r(r27::Config{}, r27::kDefault);
  r2::Session s(config(), &r, false);
  VCHECK(s.first(r27::kCard));
  run(r, s, 0, 16, 0.01);
  s.take(rec);
  VCHECK(s.the_plan().kind == r2::Plan::Choice && s.the_plan().policy == r27::kCpu && r.policy() == r27::kCpu);
}

VTEST(a_record_or_a_users_policy_wins) {
  r2::Record2 rec;
  rec.runs = 1;
  rec.p[r27::kDefault].n = rec.p[r27::kDefault].wall_n = 1;
  rec.p[r27::kDefault].wall_s = 1;
  r27::Router r(r27::Config{}, r27::kDefault);
  r2::Session s(config(), &r, false);
  s.take(rec);
  VCHECK(!s.first(r27::kCard));
  r27::Router ru(r27::Config{}, r27::kDefault, r27::kCpu);
  r2::Session u(config(), &ru, true);
  VCHECK(!u.first(r27::kCard));
  VCHECK(ru.policy() == r27::kCpu);
}

VTEST_MAIN
