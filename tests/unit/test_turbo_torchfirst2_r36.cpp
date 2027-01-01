// Round 36 part T7 (patch 0183, docs/torchfirst2-r36.md): TORCHFIRST's rule for a card of another architecture (vgpu/host_gpu_r36_torchfirst2.hpp) and the
// router session's go, go_back and card_out. No card.
#include "vgpu/host_gpu_r27_route.hpp"
#include "vgpu/host_gpu_r28_route2.hpp"
#include "vgpu/host_gpu_r36_torchfirst2.hpp"
#include "vtest.hpp"

namespace tf = vgpu::hostgpu::r36tf2;
namespace r27 = vgpu::hostgpu::r27;
namespace r2 = vgpu::hostgpu::r28route2;
using A = tf::Answer;

static constexpr uint64_t kMiB = 1ull << 20;
static r2::Config2 config() {
  r2::Config2 c;
  c.route3 = true;
  return c;
}
static double run(r27::Router& r, r2::Session& ses, double t, int n, double s) {
  for (int i = 0; i < n; ++i, t += s) {
    r.begin(1, t);
    ses.unit(t, -1, 0, 0, t, 0);
  }
  return t;
}

VTEST(judged_after_half_a_second_or_before_the_routers_gate) {
  VCHECK(!tf::judge_now(0.49, 1899));
  VCHECK(tf::judge_now(0.5, 3));
  VCHECK(tf::judge_now(0, 1900));
  VCHECK(tf::kJudgeUnits < r27::Config{}.gate_units);
}

VTEST(admitted_kernels_take_the_card_once_their_time_passes_the_loads) {   // (the encoder: 13.8 MiB of images, nothing refused)
  tf::Tally t;
  t.load_s = 13.8 * tf::load_s_per_mib(120);
  t.ok_s = 0.6;
  VCHECK(tf::decide(t, 108 * kMiB, 1) == A::Wait);
  t.ok_s = 0.9;
  VCHECK(tf::decide(t, 108 * kMiB, 1) == A::Go);
  t.load_s = 13.8 * tf::load_s_per_mib(86);   // (a card whose driver only copies the image)
  t.ok_s = 0.5;
  VCHECK(tf::decide(t, 108 * kMiB, 1) == A::Go);
  t.ok_s = 0.4;
  VCHECK(tf::decide(t, 108 * kMiB, 1) == A::Wait);
}

VTEST(refused_launches_keep_a_run_or_rule_the_card_out) {
  tf::Tally t;   // (mini-B at the judgement: 0.1 s in the simulator, 180 refused launches with 654 MiB live)
  t.ok_s = 0.1;
  t.refused = 180;
  VCHECK(tf::decide(t, 654 * kMiB, 1.5) == A::Out);
  t.ok_s = 3, t.refused = 110;   // (the MLP: neither side is clearly out)
  VCHECK(tf::decide(t, 226 * kMiB, 5) == A::Wait);
  t.ok_s = 67, t.refused = 402, t.load_s = 7.4;   // (the 6-layer GPT)
  VCHECK(tf::decide(t, 1852 * kMiB, 110) == A::Wait);
  t.load_s = 0;
  t.ok_s = 20, t.refused = 10;   // (a few refused launches in a program of large kernels)
  VCHECK(tf::decide(t, 1024 * kMiB, 25) == A::Go);
  t = {};
  VCHECK(tf::decide(t, 1024 * kMiB, 25) == A::Wait);
}

VTEST(on_the_card_the_run_goes_back_when_the_moves_pass_the_credit) {
  VCHECK(!tf::back(0.5, 0));
  VCHECK(tf::back(0.6, 0));
  VCHECK(!tf::back(0.6, 0.2));
  VCHECK(tf::back(0.6, -1));
}

VTEST(a_run_that_goes_to_the_card_is_a_cold_run_that_settled_there) {
  r27::Router r(r27::Config{}, r27::kDefault);
  r2::Session s(config(), &r, false);
  double t = run(r, s, 0, 300, 0.01);
  r2::Record2 rec;
  s.store(rec, -1);   // (a checkpoint: priced as the default's so far)
  VCHECK(s.go(r27::kCard));
  VCHECK(!s.go(r27::kCard));
  VCHECK(r.is_fixed() && r.policy() == r27::kCard && s.the_plan().kind == r2::Plan::Cold);
  t = run(r, s, t, 300, 0.001);
  s.store(rec, t);
  VCHECK(rec.steady == r27::kCard && rec.runs == 1 && rec.cold_units == 600);
  VCHECK(rec.p[r27::kDefault].n == 0 && rec.p[r27::kCard].n == 0);
  VCHECK(r2::plan(&rec, config()).policy == r27::kCard);
}

VTEST(a_run_that_comes_back_explores_as_any_cold_run) {
  r27::Router r(r27::Config{}, r27::kDefault);
  r2::Session s(config(), &r, false);
  VCHECK(!s.go_back());
  double t = run(r, s, 0, 300, 0.01);
  VCHECK(s.go(r27::kCard));
  t = run(r, s, t, 50, 0.01);
  VCHECK(s.go_back());
  VCHECK(!s.go_back());
  VCHECK(!r.is_fixed() && r.policy() == r27::kDefault);
  r2::Record2 rec;
  s.store(rec, run(r, s, t, 50, 0.01));
  VCHECK(rec.steady == -1);
  run(r, s, t + 1, 3000, 0.01);
  VCHECK(r.past_gate());
}

VTEST(a_card_ruled_out_is_never_tried) {
  r27::Config rc;
  rc.route2 = true;   // (as the runtime sets it: rule_out is part of it)
  r27::Router r(rc, r27::kDefault);
  r2::Session s(config(), &r, false);
  double t = run(r, s, 0, 1900, 0.001);
  s.card_out();
  t = run(r, s, t, 6000, 0.001);
  VCHECK(r.table().begin()->second.launches[r27::kCard] == 0);
  r2::Record2 rec;
  s.store(rec, t);
  VCHECK(r2::lost(rec.p[r27::kCard], r27::kCard));
  for (int i = 0; i < 6; ++i) {   // (the plans of the runs to come)
    r27::Router rn(rc, r27::kDefault);
    r2::Session n(config(), &rn, false);
    n.take(rec);
    VCHECK(n.the_plan().policy != r27::kCard && n.the_plan().ref != r27::kCard);
    n.store(rec, run(rn, n, 0, 3000, n.the_plan().policy == r27::kCpu ? 0.001 : 0.002));
  }
}

VTEST(only_a_cold_run_before_its_gate) {
  r27::Router ru(r27::Config{}, r27::kDefault, r27::kCpu);
  r2::Session u(config(), &ru, true);
  VCHECK(!u.go(r27::kCard));
  r27::Router r(r27::Config{}, r27::kDefault);
  r2::Session s(config(), &r, false);
  run(r, s, 0, 3000, 0.01);
  VCHECK(r.past_gate() && !s.go(r27::kCard));
  r27::Router rf(r27::Config{}, r27::kDefault);
  r2::Session f(config(), &rf, false);
  VCHECK(f.first(r27::kCard) && !f.go(r27::kCard));
}

VTEST_MAIN
