// Round 35 part A (patch 0145, docs/coldroute-r35.md): VGPU_HOST_GPU_COLDROUTE (vgpu/host_gpu_r35_coldroute.hpp) and route2's Session with held
// runs (Session::set_held, Price::held, the table's H line). The harness is test_turbo_router3_r29.cpp's, with the runtime's r35cr_before_save:
// before each save the Session is told whether the run so far waited on held work. No driver, no card.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <string>

#include "vgpu/host_gpu_r28_route2.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu::r28route2;
namespace r27 = vgpu::hostgpu::r27;
namespace r35cr = vgpu::hostgpu::r35cr;

namespace {

const char* g_sw = nullptr;
const char* g_defaults = nullptr;
const char* fake(const char* n) {
  if (!std::strcmp(n, "VGPU_HOST_GPU_COLDROUTE")) return g_sw;
  if (!std::strcmp(n, "VGPU_HOST_GPU_DEFAULTS")) return g_defaults;
  return nullptr;
}

struct Prog {
  std::function<double(int policy)> cost = [](int) { return 1e-3; };   // seconds a unit
  bool elig = false;
  bool held_ck = false;     // the run waited on held work by its checkpoints ...
  bool held_exit = false;   // ... and still by its exit (the share of the whole run)
};

r27::Config small() {
  r27::Config c;
  c.gate_units = 200;
  c.gate_s = 0;
  c.settle_units = 8;
  c.window_units = 120;
  c.window_min_s = 0;
  c.window_max_s = 1e9;
  c.recheck_units = 2000;
  c.recheck_s = 1e9;
  c.recheck_max_s = 1e9;
  c.route2 = true;
  c.route3 = true;
  return c;
}
Config2 on() {
  Config2 c;
  c.route3 = true;
  return c;
}

constexpr uint64_t kKey = 0x7654321;

struct Out {
  Plan plan;
  bool ended = false, held_out = false, capped = false;
};

Out run(Table2& tab, const Prog& pg, bool marks = true) {
  Out o;
  r27::Router router(small());
  Session s(on(), &router, false);
  if (tab.count(kKey)) s.take(tab[kKey]);
  o.plan = s.the_plan();
  const auto before_save = [&](bool exit) {
    double sc[kPure] = {};
    for (int q = 0; q < kPure; ++q) sc[q] = router.tried(q) ? router.score(q) : 0;
    const int inc = router.incumbent() == r27::kMix ? router.base() : router.incumbent();
    s.set_cold_info(pg.elig, sc, inc < kPure ? inc : -1);
    if (marks) s.set_held(exit ? pg.held_exit : pg.held_ck, r35cr::kMaxHeld);   // (r35cr_before_save)
  };
  double t = 0;
  int p = router.policy();
  for (uint64_t u = 0; u < 5000; ++u) {
    p = router.begin((u % 30 + 1) * 0x1000193ull, t, false, true, 0);
    const bool ended = s.unit(t, t, 0, 0, t, 0);
    if (router.is_fixed()) p = router.policy();
    if (ended || s.take_checkpoint()) {
      before_save(false);
      s.store(tab[kKey], -1);
    }
    t += pg.cost(p == r27::kMix ? kDefault : p);
  }
  router.finish(t);
  before_save(true);
  s.store(tab[kKey], t);
  o.ended = s.ended();
  o.held_out = s.held_out();
  o.capped = s.held_capped();
  return o;
}

}  // namespace

VTEST(switch_reads_through_r28_env) {
  g_sw = nullptr, g_defaults = nullptr;
  VCHECK(r35cr::on(fake));   // (on in 0090's list)
  g_defaults = "0";
  VCHECK(!r35cr::on(fake));   // (DEFAULTS=0: the old behaviour)
  g_sw = "1";
  VCHECK(r35cr::on(fake));
  g_sw = "0", g_defaults = nullptr;
  VCHECK(!r35cr::on(fake));
  g_sw = "off";
  VCHECK(!r35cr::on(fake));
  g_sw = nullptr;
}

VTEST(coldstart_by_default_only_from_sm_100) {
  VCHECK(!r35cr::coldstart_card_ok(86, false));   // (A10G)
  VCHECK(!r35cr::coldstart_card_ok(0, false));    // (card not known)
  VCHECK(r35cr::coldstart_card_ok(120, false));   // (RTX PRO 6000)
  VCHECK(r35cr::coldstart_card_ok(100, false));
  VCHECK(r35cr::coldstart_card_ok(86, true));     // (set by the user: on every card)
}

VTEST(the_held_rule) {
  VCHECK(!r35cr::held(0, 10));
  VCHECK(!r35cr::held(0.04, -1));       // (under kMinS)
  VCHECK(r35cr::held(0.06, -1));        // (wall unknown: the share is not checked)
  VCHECK(r35cr::held(0.2, 10));         // (2%)
  VCHECK(!r35cr::held(0.2, 40));        // (0.5%: within the margin)
  VCHECK(r35cr::held(6.6, 13));         // (mini-B's card trial with COLDSTART: SAFEWARM's start thread finalized the first product)
  VCHECK(r35cr::final_s() == r35cr::kFinalS);
}

VTEST(a_held_planned_run_does_not_price_its_policy_twice_then_it_does) {
  Table2 tab;
  Prog pg;
  const Out cold = run(tab, pg);
  VCHECK(cold.plan.kind == Plan::Cold);
  VCHECK(!cold.held_out);   // (the cold run is no policy's sample: never held)
  pg.held_ck = pg.held_exit = true;
  const Out a = run(tab, pg);
  VCHECK(a.plan.kind != Plan::Cold);
  const int p = a.plan.policy;
  VCHECK(a.held_out && !a.capped);
  VCHECK(tab[kKey].p[p].n == 0 && tab[kKey].p[p].held == 1 && tab[kKey].p[p].aborted == 0);
  const Out b = run(tab, pg);   // (the policy is still open: the same plan again)
  VCHECK(b.plan.kind == a.plan.kind && b.plan.policy == p);
  VCHECK(tab[kKey].p[p].n == 0 && tab[kKey].p[p].held == 2);
  const Out c = run(tab, pg);   // (held kMaxHeld times: priced as before)
  VCHECK(c.plan.policy == p && c.capped && !c.held_out);
  VCHECK(tab[kKey].p[p].n == 1 && tab[kKey].p[p].held == 2);
}

VTEST(held_only_early_is_priced_at_the_exit) {
  Table2 tab;
  Prog pg;
  run(tab, pg);
  pg.held_ck = true;   // (held at the checkpoints, not by the exit: a small wait in a long run)
  const Out a = run(tab, pg);
  VCHECK(!a.held_out);
  VCHECK(tab[kKey].p[a.plan.policy].n == 1 && tab[kKey].p[a.plan.policy].held == 0);
}

VTEST(without_the_marks_the_session_is_as_before) {
  Table2 t1, t2;
  Prog pg;
  run(t1, pg, false);
  run(t2, pg, true);   // (marks, none held)
  run(t1, pg, false);
  run(t2, pg, true);
  VCHECK(format_table2(t1, true) == format_table2(t2, true));
  VCHECK(format_table2(t1, true).find("\nH ") == std::string::npos);
}

VTEST(an_ended_trial_that_was_held_is_not_counted_as_ended) {
  Table2 tab;
  Prog pg;
  pg.elig = true;   // (the card is tried first, held to the cold run)
  pg.cost = [](int p) { return p == kCard ? 20e-3 : 1e-3; };
  run(tab, pg);
  Table2 plain = tab;
  pg.held_ck = pg.held_exit = true;
  const Out a = run(tab, pg);
  VCHECK(a.plan.kind == Plan::Trial && a.plan.policy == kCard);
  VCHECK(a.ended && a.held_out);
  VCHECK(tab[kKey].p[kCard].aborted == 0 && tab[kKey].p[kCard].held == 1);
  VCHECK(plan(&tab[kKey], on()).policy == kCard);   // (tried again)
  pg.held_ck = pg.held_exit = false;
  const Out b = run(plain, pg);
  VCHECK(b.ended && !b.held_out);
  VCHECK(plain[kKey].p[kCard].aborted == 1);
}

VTEST(held_finalizations_are_out_of_the_one_time_bound_and_the_price) {
  // mini-B's card trial with COLDSTART (docs/coldroute-r35.md): SAFEWARM's start thread finalized the first product for 6.6 s, which the program
  // waited for as the driver's start (a one-time cost); the cpu reference ran 6.26 s. Without the marks the one-time costs alone end the trial.
  Price ref;
  ref.n = ref.wall_n = 1;
  ref.wall_s = 6.26;
  ref.busy_s = 5.1;
  ref.units = 1000;
  for (const bool marked : {false, true}) {
    Meter m(on());
    m.set_reference(ref);
    if (marked) m.set_held(6.6, 0);
    m.unit(0, -1, 0, 6.76);
    double by = 0;
    VCHECK(m.behind(7.0, &by) == !marked);
    if (!marked) VCHECK(by > 6.7);
  }
  // The warm thread's finalizations (not in the caller's one-time costs) join them: out of busy time and the bound alike.
  Meter m(on());
  m.set_held(0, 2.0);
  m.unit(0, -1, 0, 0.5);
  VCHECK(m.onetime() == 2.5 && m.held() == 2.0);
  // The whole-run price is the run less what it waited for (Session::store): a held default trial priced 11.8 s is priced as a clean one.
  Table2 tab;
  Prog pg;
  run(tab, pg);
  Table2 t2 = tab;
  const Out a = run(tab, pg);
  r27::Router router(small());
  Session s(on(), &router, false);
  s.take(t2[kKey]);
  VCHECK(s.the_plan().policy == a.plan.policy && s.the_plan().kind == a.plan.kind);
  double t = 0;
  for (uint64_t u = 0; u < 5000; ++u) {
    router.begin((u % 30 + 1) * 0x1000193ull, t, false, true, 0);
    s.meter_mut().set_held(1.5, 0);
    s.unit(t, t, 0, 1.5, t, 0);
    t += 1e-3;
  }
  router.finish(t);
  s.store(t2[kKey], t + 1.5);
  const int p = a.plan.policy;
  VCHECK(t2[kKey].p[p].n == 1 && tab[kKey].p[p].n == 1);
  VCHECK(std::fabs(t2[kKey].p[p].wall_s - tab[kKey].p[p].wall_s) < 1e-9);
}

// (part C's flake, docs/coldroute-r35.md section 6: an A10G mini-B cold run whose in-run router settled on cpu without scoring the card, and route3
// then kept cpu) route3's plan never settles on a choice while a policy the cold run did not score is open: an unscored policy is never
// predicted out (its score is 0), so it is tried before the first choice, whatever the cold run's incumbent and the default's score.
VTEST(a_card_the_cold_run_never_scored_is_tried_before_route3_settles) {
  for (const bool elig : {false, true})
    for (const double sdef : {0.0, 1.5, 50.0}) {
      Record2 r;
      r.runs = 1;
      r.steady = kCpu;
      r.cold_inc = kCpu;
      r.cold_elig = elig ? 1 : 0;
      r.cold_wall_s = 10;
      r.cold_busy_s = 9;
      r.cold_units = 1000;
      r.cold_score[kDefault] = sdef;   // (the card: 0, never scored)
      bool card_tried = false;
      for (int run = 0; run < 6; ++run) {
        const Plan pl = plan(&r, on());
        if (pl.kind == Plan::Choice) break;
        Price& q = r.p[pl.policy];
        if (pl.policy == kCard) card_tried = true;
        q.n = q.wall_n = 1;
        q.wall_s = pl.policy == kCpu ? 6.0 : pl.policy == kDefault ? 6.3 : 5.0;
        q.busy_s = q.wall_s - 1;
        q.units = 1000;
        ++r.runs;
      }
      VCHECK(card_tried);
      VCHECK(choose(r, on()) == kCard);   // (the card, measured cheapest, is chosen)
    }
}

VTEST(a_held_cold_run_leaves_no_card_side_scores) {
  for (const bool held : {false, true}) {
    Table2 tab;
    r27::Router router(small());
    Session s(on(), &router, false);
    const double sc[kPure] = {3.0, 9.0, 1.0};
    s.set_cold_info(true, sc, kCpu);
    if (held) s.untrust_card_scores();   // (r35cr_before_save: a cold run that waited on held work)
    for (uint64_t u = 0; u < 3000; ++u) s.unit(u * 1e-3, u * 1e-3, 0, 0, u * 1e-3, 0);
    s.store(tab[kKey], 3.0);
    const Record2& r = tab[kKey];
    VCHECK(r.cold_score[kCpu] == 1.0);
    VCHECK(r.cold_score[kDefault] == (held ? 0.0 : 3.0) && r.cold_score[kCard] == (held ? 0.0 : 9.0));
  }
}

// Part C's flake, its route3 table after 7 runs (docs/triton-r35-data/flake-minib/dflt-00995dafbcfb5ead.route3.txt, A10G): the cold run never scored
// the card (its windows aborted), the default scored 6.49x the cpu and was predicted out, the card's one trial ended at 1.159x, over retry_ratio.
VTEST(an_unscored_card_whose_trial_ended_close_gets_a_loose_second_trial) {
  Table2 t;
  VCHECK(parse_table2(std::string(kTable3Magic) + "\nR fdade05703a64121 7 2 2 2.10978496 9.2776218 0\n"
                      "P fdade05703a64121 1 0 0 0 0 0 1 0 0\n"
                      "P fdade05703a64121 2 5 5 9.89063455 62438 8.22596282 0 0 1 2.25243448\n"
                      "X fdade05703a64121 10.9480708 9.17409125 62438 2 0 0 6.48669641 0 1 1 2.74429059\n"
                      "Q fdade05703a64121 1 0 0 0 0 1.15934829 6\n"
                      "Q fdade05703a64121 2 8.22623377 5 0 0 0 0\n",
                      &t, true));
  const Record2& r = t[0xfdade05703a64121ull];
  Config2 c = on();
  c.retry_ratio = 1.10;
  VCHECK(plan(&r, c).kind == Plan::Choice && plan(&r, c).policy == kCpu);   // (as it was: cpu for good)
  c.card_loose_ratio = r35cr::kCardLooseRatio;
  const Plan pl = plan(&r, c);
  VCHECK(pl.kind == Plan::Trial && pl.policy == kCard && pl.ref == kCpu);
  // The trial is held loosely: a dear start (1.16x the cpu's pace at the first checkpoints) does not end it.
  r27::Router router(small());
  Session s(c, &router, false);
  s.take(r);
  VCHECK(s.the_plan().policy == kCard);
  // Not when the card was scored by the cold run, nor when its trial ended far behind.
  Record2 r2 = r;
  r2.cold_score[kCard] = 1.4;
  VCHECK(plan(&r2, c).kind == Plan::Choice);
  r2 = r;
  r2.p[kCard].end_ratio = 2.0;
  VCHECK(plan(&r2, c).kind == Plan::Choice);
}

VTEST(the_h_line_round_trips_and_needs_its_record) {
  Table2 t;
  Record2& r = t[kKey];
  r.runs = 3;
  r.p[kDefault].held = 2;
  r.p[kCpu].n = 1;
  r.p[kCpu].wall_n = 1;
  r.p[kCpu].wall_s = 6.2;
  for (bool r3 : {false, true}) {
    const std::string s = format_table2(t, r3);
    VCHECK(s.find("\nH 0000000007654321 0 2\n") != std::string::npos);
    Table2 back;
    VCHECK(parse_table2(s, &back, r3));
    VCHECK(back[kKey].p[kDefault].held == 2 && back[kKey].p[kCpu].held == 0 && back[kKey].p[kCpu].n == 1);
  }
  Table2 bad;
  VCHECK(!parse_table2(std::string(kTable3Magic) + "\nH 0000000007654321 0 2\n", &bad, true));   // (no R line before it)
  VCHECK(!parse_table2(std::string(kTable3Magic) + "\nR 0000000007654321 1 -1 -1 0 0 -1\nH 0000000007654321 3 1\n", &bad, true));   // (no such policy)
  VCHECK(parse_table2(std::string(kTable3Magic) + "\nR 0000000007654321 1 -1 -1 0 0 -1\nH 0000000007654321 2 1\n", &bad, true));
  VCHECK(bad[kKey].p[kCpu].held == 1);
}

VTEST_MAIN
