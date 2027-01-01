// Round 29 part A (patch 0091, docs/router3-r29.md): VGPU_HOST_GPU_ROUTE3 on synthetic programs, and 0067's gate bound
// (VGPU_HOST_GPU_ROUTE_GATEBOUND). No driver, no card. The harness is test_turbo_route2_r28.cpp's, run as the runtime does with the switch on
// (src/runtime/host_gpu_r29_router3_members.inc): before each save the cold run's card-eligibility, its windows' scores and its incumbent.
#include <cmath>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "vgpu/host_gpu_r28_route2.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu::r28route2;
namespace r27 = vgpu::hostgpu::r27;

namespace {

struct Prog {
  std::function<uint64_t(int policy)> units = [](int) { return uint64_t{5000}; };   // units of a run that stays on `policy` (autotune: the card's differ)
  std::function<double(int policy, uint64_t unit)> cost;
  double start[kPure] = {0, 0, 0}, exit[kPure] = {0, 0, 0};
  std::function<double(int policy, uint64_t unit)> onetime;   // one-time costs on the card during a unit (first pushes, module loads)
  std::function<bool(uint64_t unit)> refused;
  double pred = 0;     // the CPU side's predicted price of each unit from pred_from on (the simulator's static rate: the cpu trial's prediction)
  uint64_t pred_from = 0;
  bool elig = false;   // card-eligible (the runtime: simulated time over elig_share of busy)
};

struct Out {
  uint64_t per_policy[r27::kPolicies] = {};
  double wall = 0;
  Plan plan;
  bool ended = false;
  uint64_t ended_at = 0;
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

Out run(Table2& tab, const Prog& pg, const Config2& c2 = on(), r27::Config rc = small(), int keys = 30) {
  Out o;
  r27::Router router(rc);
  Session s(c2, &router, false);
  if (tab.count(kKey)) s.take(tab[kKey]);
  o.plan = s.the_plan();
  int p = router.policy();
  const double start = pg.start[p];
  double t = 0, cpu = 0, onetime = 0;
  const auto before_save = [&] {
    double sc[kPure] = {};
    for (int q = 0; q < kPure; ++q) sc[q] = router.tried(q) ? router.score(q) : 0;
    const int inc = router.incumbent() == r27::kMix ? router.base() : router.incumbent();
    s.set_cold_info(pg.elig, sc, inc < kPure ? inc : -1);
  };
  // The run's length follows the policy it runs on (a share of its own units), as Triton's autotune makes it (in exact integer shares).
  constexpr uint64_t kWhole = 1000000000000ull;
  uint64_t done = 0, u = 0;
  while (done < kWhole) {
    p = router.begin((u % static_cast<uint64_t>(keys) + 1) * 0x1000193ull, t, false, true, 0);
    const bool ended = s.unit(t, s.wants_cpu(t) ? cpu : -1, 0, onetime, start + t, s.wants_prediction() && u >= pg.pred_from ? pg.pred : 0);
    if (router.is_fixed()) p = router.policy();
    if (pg.refused && pg.refused(u)) s.refused();
    if (ended || s.take_checkpoint()) {
      before_save();
      s.store(tab[kKey], -1);
    }
    ++o.per_policy[p];
    double dt = pg.cost(p, u);
    if (pg.onetime) {
      const double one = pg.onetime(p, u);
      onetime += one;
      dt += one;
    }
    t += dt;
    cpu += dt;
    done += kWhole / pg.units(p == r27::kMix ? kDefault : p);
    ++u;
  }
  router.finish(t);
  o.wall = start + t + pg.exit[p];
  before_save();
  s.store(tab[kKey], o.wall);
  o.ended = s.ended();
  o.ended_at = s.ended_at();
  return o;
}

}  // namespace

VTEST(the_switch_is_off_unless_it_is_1) {
  VCHECK(!route3_switch_on(nullptr));
  VCHECK(!route3_switch_on(""));
  VCHECK(!route3_switch_on("0"));
  VCHECK(!route3_switch_on("yes"));
  VCHECK(route3_switch_on("1"));
}

VTEST(with_the_switch_off_the_plan_and_the_table_are_route2s) {
  Record2 r;
  r.runs = 1;
  r.steady = kCpu;
  r.cold_elig = 1;   // (route3's fields are ignored with the switch off)
  r.cold_wall_s = 10;
  r.cold_ck = 1;
  r.cold_prof[0] = 1;
  const Config2 off;
  const Plan pl = plan(&r, off);
  VCHECK(pl.kind == Plan::Steady && pl.policy == kCpu);
  // A route2 file has no X or Q line, and a route3 file is not a route2 file.
  Table2 t;
  t[kKey] = r;
  const std::string two = format_table2(t), three = format_table2(t, true);
  VCHECK(two.find("\nX ") == std::string::npos && three.find("\nX ") != std::string::npos);
  Table2 back;
  VCHECK(parse_table2(two, &back) && !parse_table2(three, &back) && back.empty());
  VCHECK(!parse_table2(two, &back, true));
}

VTEST(the_route3_table_round_trips_its_cold_record_and_steady_prices) {
  Record2 r;
  r.runs = 3;
  r.cold_wall_s = 910.5, r.cold_busy_s = 851.4, r.cold_units = 56205, r.cold_inc = kCpu, r.cold_elig = 1, r.refused3 = 1;
  r.cold_score[kDefault] = 16.14, r.cold_score[kCpu] = 1;
  r.cold_ck = 3, r.cold_prof[0] = 1, r.cold_prof[1] = 2, r.cold_prof[2] = 3;
  r.p[kCard].n = 1, r.p[kCard].wall_n = 1, r.p[kCard].wall_s = 122.2, r.p[kCard].steady_s = 60.5, r.p[kCard].steady_n = 1, r.p[kCard].sides = 7, r.p[kCard].side_mib = 12.5;
  Table2 t;
  t[kKey] = r;
  Table2 back;
  VCHECK(parse_table2(format_table2(t, true), &back, true));
  const Record2& b = back[kKey];
  VCHECK(b.cold_units == 56205 && b.cold_inc == kCpu && b.cold_elig == 1 && b.refused3 == 1 && b.cold_ck == 3 && b.cold_prof[2] == 3);
  VCHECK(std::fabs(b.cold_score[kDefault] - 16.14) < 1e-9 && std::fabs(b.p[kCard].steady_s - 60.5) < 1e-9 && b.p[kCard].sides == 7);
  // A cold profile that goes down is a corrupt file, ignored whole.
  std::string bad = format_table2(t, true);
  const size_t at = bad.find(" 1 2 3\n");
  VCHECK(at != std::string::npos);
  bad.replace(at, 7, " 1 3 2\n");
  VCHECK(!parse_table2(bad, &back, true) && back.empty());
}

VTEST(a_refused_kernel_prices_the_card_instead_of_ruling_it_out) {
  // Round 28 part AC: Qwen4 with one refused kernel (460 of ~260k launches) was 154-199 s on the card against 888 s on the host; route2 ruled the card
  // out at the first refusal and never priced it. With route3 the card is tried and, cheaper with its side changes, chosen.
  Prog pg;
  pg.refused = [](uint64_t u) { return u % 500 == 7; };
  pg.cost = [](int p, uint64_t u) { return p == kCard ? (u % 500 == 7 ? 5e-3 : 0.2e-3) : p == kCpu ? 1.05e-3 : 1e-3; };
  r27::Config rc = small();
  rc.gate_s = 1e9;
  Table2 tab;
  run(tab, pg, on(), rc);
  VCHECK(tab[kKey].refused3 == 1 && tab[kKey].p[kCard].lost == 0);
  Out o;
  bool card_tried = false;
  for (int i = 0; i < 6; ++i) {
    o = run(tab, pg, on(), rc);
    card_tried = card_tried || (o.plan.policy == kCard && o.plan.kind == Plan::Trial);
  }
  VCHECK(card_tried);
  VCHECK(o.plan.kind == Plan::Choice && o.plan.policy == kCard);
  // Part M's storm (every launch of a refused kernel moves the memory: 150 ms a unit): the card trial ends at its bound, and is out after two.
  Prog storm = pg;
  storm.cost = [](int p, uint64_t) { return p == kCard ? 150e-3 : p == kCpu ? 1.05e-3 : 1e-3; };
  Table2 t2;
  for (int i = 0; i < 8; ++i) {
    const Out s = run(t2, storm, on(), rc);
    VCHECK(s.wall < 5.0 * 1.3 + 0.5);   // (never the 750 s of a whole card run)
  }
  VCHECK(t2[kKey].p[kCard].aborted >= 1 && t2[kKey].p[kCard].n == 0);
}

VTEST(the_defaults_second_run_ends_when_clearly_behind_and_runs_on_when_only_slow_to_start) {
  // (a) Qwen4's run 5 (route2): the default's second run, 7x behind the card from its first checkpoint, ran its whole 887 s. A record with the default
  // priced once at 1.5x the card (inside skip_ratio, so its second run is planned): the run ends at a checkpoint and finishes on the card.
  Config2 c2 = on();
  Record2 r;
  r.runs = 3;
  const auto price = [](Price& q, double per_unit, uint64_t units) {
    q.n = 1, q.wall_n = 1, q.units = units, q.busy_s = per_unit * units, q.wall_s = q.busy_s;
    for (int j = 0; j < kCheckpoints && checkpoint_units(j) <= units; ++j) q.ck = static_cast<uint32_t>(j + 1), q.prof[j] = per_unit * checkpoint_units(j);
  };
  price(r.p[kCard], 1e-3, 5000);      // 5 s
  price(r.p[kDefault], 1.5e-3, 5000); // 7.5 s in its first run (on cold caches, perhaps)
  r.p[kCpu].aborted = 1;
  Table2 tab;
  tab[kKey] = r;
  Prog pg;
  pg.cost = [](int p, uint64_t) { return p == kDefault ? 7e-3 : p == kCard ? 1e-3 : 9e-3; };   // the default is 7x the card in fact
  r27::Config rc = small();
  rc.gate_s = 1e9;
  const Out o = run(tab, pg, c2, rc);
  VCHECK(o.plan.kind == Plan::Trial && o.plan.policy == kDefault && o.plan.ref == kCard);
  VCHECK(o.ended && o.per_policy[kCard] > 2500);
  VCHECK(o.wall < 5.0 * (1 + c2.trial_hard) + 2.0);
  // (b) round 28's MEMTRACK case: behind at one checkpoint by under the hard bound, ahead at the exit: not ended (route2's own rule kept).
  Table2 t2;
  Record2 r2 = r;
  r2.p[kDefault].wall_s = r2.p[kDefault].busy_s = 6.0;
  t2[kKey] = r2;
  Prog close = pg;
  close.cost = [](int p, uint64_t u) { return p == kDefault ? (u < 1448 ? 1.15e-3 : 0.9e-3) : p == kCard ? 1e-3 : 9e-3; };
  const Out c = run(t2, close, c2, rc);
  VCHECK(c.plan.policy == kDefault && !c.ended && c.per_policy[kDefault] == 5000);
}

VTEST(a_card_eligible_program_is_priced_on_the_card_first_and_chosen_by_run_3) {
  // Qwen4 (round 28 part AC, route2): cold 910 s on cpu, then steady cpu 890 s and default 889 s before the card's trial (123.6 s) at run 4, the choice
  // at run 7. Here the card is 7x cheaper and runs 4x the units (autotune); the program is card-eligible.
  Prog pg;
  pg.elig = true;
  pg.units = [](int p) { return uint64_t{p == kCard ? 20000u : 5000u}; };
  pg.cost = [](int p, uint64_t) { return p == kCard ? 1.1e-3 * 5000.0 / 7.0 / 20000.0 : p == kCpu ? 1.0e-3 : 1.1e-3; };
  const r27::Config rc = small();   // (the cold run explores: its windows score each policy)
  Table2 tab;
  const Out cold = run(tab, pg, on(), rc);
  VCHECK(cold.plan.kind == Plan::Cold && tab[kKey].cold_elig == 1 && tab[kKey].cold_wall_s > 0 && tab[kKey].cold_ck > 0);
  const Out two = run(tab, pg, on(), rc);
  VCHECK(two.plan.kind == Plan::Trial && two.plan.policy == kCard && (two.plan.ref == kColdRef || two.plan.ref == kDefault) && !two.ended);
  VCHECK(two.per_policy[kCard] == 20000);
  const Out three = run(tab, pg, on(), rc);
  VCHECK(three.plan.kind == Plan::Choice && three.plan.policy == kCard);
  // Not card-eligible: route2's plan from the same record.
  Prog ne = pg;
  ne.elig = false;
  Table2 t2;
  run(t2, ne, on(), rc);
  const Plan want = plan(&t2[kKey], Config2{});
  const Out n2 = run(t2, ne, on(), rc);
  VCHECK(n2.plan.kind == want.kind && n2.plan.policy == want.policy);
}

VTEST(the_cold_runs_cpu_prediction_is_kept_when_it_explores) {
  // Qwen4 on the RTX PRO 6000 (round 29): the cold run explored (it settled on the card), so it was never a pure default run and route2's rule kept
  // only its first checkpoints' prediction (1.5 s against 17 s): cpu was tried at run 4. The whole cold run predicted 2414 s against 538 s busy.
  Prog pg;
  pg.elig = true;
  pg.pred = 1e-2;   // (10x the default's 1.1 ms a unit, for the units past the first checkpoints: the heavy kernels come later)
  pg.pred_from = 1500;
  pg.units = [](int p) { return uint64_t{p == kCard ? 20000u : 5000u}; };
  pg.cost = [](int p, uint64_t) { return p == kCard ? 1.1e-3 * 5000.0 / 7.0 / 20000.0 : p == kCpu ? 1.0e-2 : 1.1e-3; };
  Table2 tab;
  run(tab, pg);
  VCHECK(tab[kKey].pred_base_s > 0 && tab[kKey].pred_cpu_s > 3 * tab[kKey].pred_base_s);
  VCHECK(cpu_predicted_out(tab[kKey], on()));
  // Then the default's trial, held to the card, ends early (it is 7x dearer): its first checkpoints' prediction (none yet: the heavy units come
  // later) must not replace the cold run's. (On the rig the record then said 1.5 s against 17 s and cpu was tried at run 4.)
  Record2& r = tab[kKey];
  r.p[kDefault] = Price{};
  r.p[kCard].n = 1, r.p[kCard].wall_n = 1, r.p[kCard].wall_s = 1.0, r.p[kCard].busy_s = 0.8, r.p[kCard].units = 20000;
  r.cold_score[kDefault] = 0;
  const Plan want = plan(&r, on());
  VCHECK(want.kind == Plan::Trial && want.policy == kDefault && want.ref == kCard);
  const Out o = run(tab, pg);
  VCHECK(o.plan.kind == Plan::Trial && o.plan.policy == kDefault && o.ended);
  VCHECK(cpu_predicted_out(tab[kKey], on()));
  const Plan next = plan(&tab[kKey], on());
  VCHECK(!(next.kind == Plan::Trial && next.policy == kCpu));
}

VTEST(a_policy_the_cold_run_shows_far_dearer_is_not_tried) {
  Config2 c = on();
  Record2 r;
  r.runs = 2;
  r.cold_wall_s = 900, r.cold_busy_s = 850, r.cold_units = 56205, r.cold_ck = 1, r.cold_prof[0] = 1;
  r.cold_inc = kCpu;
  r.cold_score[kCpu] = 1, r.cold_score[kDefault] = 16.1;
  r.p[kCard].n = 1, r.p[kCard].wall_n = 1, r.p[kCard].wall_s = 122;
  r.steady = kCpu;
  VCHECK(r3::predicted_out(r, c, kCpu, kCard));       // (the cold run, mostly cpu, is 7.4x the card)
  VCHECK(r3::predicted_out(r, c, kDefault, kCard));   // (16x cpu)
  VCHECK(!r3::predicted_out(r, c, kCard, kCard));
  Plan pl = plan(&r, c);
  VCHECK(pl.kind == Plan::Choice && pl.policy == kCard);
  // Close prices: everything is tried as route2 would.
  r.p[kCard].wall_s = 600;
  VCHECK(!r3::predicted_out(r, c, kCpu, kCard));
  pl = plan(&r, c);
  VCHECK(pl.kind == Plan::Steady && pl.policy == kCpu && pl.ref == kCard);
  // No cold record (a table written before the switch): nothing is predicted.
  Record2 bare = r;
  bare.cold_wall_s = 0, bare.cold_ck = 0;
  VCHECK(!r3::predicted_out(bare, c, kCpu, kCard));
}

VTEST(a_program_that_is_mostly_its_load_is_judged_by_its_steady_part) {
  // Real Ergo (round 28 part AD): two token groups after ~370 s of loading. Whole runs default 363.5, card 373.2 s; the steady parts 0.25 against 0.07 s.
  Config2 c = on();
  Record2 r;
  r.runs = 6;
  r.p[kDefault].n = 2, r.p[kDefault].wall_n = 2, r.p[kDefault].wall_s = 363.5, r.p[kDefault].steady_s = 0.25, r.p[kDefault].steady_n = 2;
  r.p[kCard].n = 2, r.p[kCard].wall_n = 2, r.p[kCard].wall_s = 373.2, r.p[kCard].steady_s = 0.07, r.p[kCard].steady_n = 2;
  VCHECK(choose(r, c) == kCard);
  Config2 off;
  VCHECK(choose(r, off) == kDefault);   // (route2: by the whole run)
  // mini-h2048-p256 on the L4: the steady part is most of the run; the card is cheaper there and dearer over the run: the whole run decides.
  Record2 p;
  p.runs = 6;
  p.p[kDefault].n = 2, p.p[kDefault].wall_n = 2, p.p[kDefault].wall_s = 4.96, p.p[kDefault].steady_s = 1.674, p.p[kDefault].steady_n = 2;
  p.p[kCard].n = 2, p.p[kCard].wall_n = 2, p.p[kCard].wall_s = 5.13, p.p[kCard].steady_s = 1.551, p.p[kCard].steady_n = 2;
  VCHECK(choose(p, c) == kDefault);
  // A steady saving under the floor changes nothing.
  r.p[kDefault].steady_s = 0.075;
  VCHECK(choose(r, c) == kDefault);
}

VTEST(a_program_that_is_mostly_its_load_is_planned_and_bounded_by_its_steady_part) {
  // Real Ergo on the RTX PRO 6000 (round 29, ~/r29/data/big): after the cold run (default), the card's trial and cpu's, the record held whole runs of
  // 411 / 432 / 427 s (the weight load) and steady parts of 5.83 / 3.87 / 8.21 s. Judged by the whole run, cpu "lost by 1.0x" and was tried again,
  // then the default again: no choice by run 5. By the steady part cpu lost by 2.1x (out), the default by 1.5x (once more), then the card.
  Config2 c = on();
  Record2 r;
  r.runs = 3;
  r.cold_wall_s = 410.9, r.cold_busy_s = 6.02, r.cold_units = 1440, r.cold_inc = kDefault, r.cold_ck = 9;
  const auto price = [](Price& q, double wall, double busy, double steady) {
    q.n = 1, q.wall_n = 1, q.wall_s = wall, q.busy_s = busy, q.steady_s = steady, q.steady_n = 1, q.units = 1440, q.ck = 9;
    for (int j = 0; j < 9; ++j) q.prof[j] = busy * static_cast<double>(checkpoint_units(j)) / 1440.0;
  };
  price(r.p[kDefault], 410.9, 6.02, 5.83);
  price(r.p[kCard], 431.9, 4.05, 3.87);
  price(r.p[kCpu], 426.8, 8.45, 8.21);
  VCHECK(choose(r, c) == kCard);
  Plan pl = plan(&r, c);
  VCHECK(pl.kind == Plan::Trial && pl.policy == kDefault && pl.ref == kCard);   // (the default once more: 1.5x)
  r.p[kDefault].n = 2, r.p[kDefault].steady_n = 2, r.runs = 4;
  pl = plan(&r, c);
  VCHECK(pl.kind == Plan::Choice && pl.policy == kCard);
  // A trial held to the card's run is bounded by its busy time (4.05 s), not by the whole run (432 s): 2x the card's pace ends it.
  Meter m(c);
  m.set_reference(r.p[kCard]);
  double t = 0;
  bool ended = false;
  for (uint64_t u = 0; u < 1440 && !ended; ++u) {
    m.unit(t, -1, 0, 0);
    ended = m.behind(t);
    t += 2 * 4.05 / 1440;
  }
  VCHECK(ended && m.busy() < 0.75 * 2 * 4.05);   // (the whole trial would take 8.1 s of busy time)
}

VTEST(the_steady_part_starts_where_the_allocations_reach_their_peak_and_leaves_one_time_costs_out) {
  Config2 c = on();
  Meter m(c);
  double t = 0, one = 0;
  for (uint64_t u = 0; u < 2000; ++u) {
    m.unit(t, -1, 0, one);
    m.note_live(u < 600 ? 100 * (u + 1) : 60000);   // (weights placed over the first 600 units)
    const double first_push = u < 600 ? 1e-3 : 0;     // (each allocation's first push: one-time)
    one += first_push;
    t += (u < 600 ? 4e-3 : 1e-3) + first_push;        // (loading: 4 ms a unit of the program's own copies)
  }
  m.unit(t, -1, 0, one);
  // From checkpoint 724 (the first with the peak) to the end: 1277 units of 1 ms.
  VCHECK(std::fabs(m.steady() - 1.277) < 0.01);
  VCHECK(std::fabs((m.busy() - m.onetime()) - (600 * 4e-3 + 1400 * 1e-3)) < 0.01);
}

// (round 37 part L) A program waited for the driver, or for a helper's new context, and its launches then ran in the simulator: one-time cost, no busy time.
VTEST(a_start_waited_for_and_not_used_does_not_cost_the_whole_table) {
  Config2 c = on();
  Meter m(c);
  m.unit(0, 0, 0, 0);
  m.unit(0.1, 0.001, 0, 0.093);
  VCHECK(m.steady() < 0);
  Table2 t, back;
  t[1].runs = t[kKey].runs = 1;   // (1: some other program's)
  m.merge(t[kKey].p[kCard], 0.119, true);
  VCHECK(t[kKey].p[kCard].steady_n == 1 && t[kKey].p[kCard].steady_s == 0);
  VCHECK(parse_table2(format_table2(t, true), &back, true) && back.size() == 2);
}

VTEST(the_gate_bound_ends_0067s_cpu_gate_once_it_is_behind_the_cheapest_recorded_gate) {
  // Round 29 part F: 0067's third run puts its gate (2000 units) on the CPU side whatever it costs: granite 23.9 s against 6.3 s.
  r27::Config c;
  c.gate_units = 2000;
  c.gate_s = 0;
  c.gate_bound = true;
  r27::Learned l;
  l.runs = 2;
  l.steady = kDefault;
  l.gate_s[kDefault] = 1e-3, l.gate_n[kDefault] = 1;
  l.gate_s[kCard] = 2e-3, l.gate_n[kCard] = 1;
  r27::Router r(c);
  r.learn(true, l, -1);
  VCHECK(r.gate_policy() == r27::kCpu);
  double t = 0;
  uint64_t cpu_units = 0;
  for (uint64_t u = 0; u < 3000; ++u) {
    const r27::Policy p = r.begin(u % 40 + 1, t);
    cpu_units += p == r27::kCpu;
    t += p == r27::kCpu ? 10e-3 : 1e-3;
  }
  VCHECK(r.gate_cut() && cpu_units < 200);
  const r27::Learned rec = r.record();
  VCHECK(rec.gate_n[r27::kCpu] >= 1 && rec.gate_s[r27::kCpu] > 1.5e-3);
  // The next run: the cheapest gate (the default), not the cpu again.
  r27::Router next(c);
  next.learn(true, rec, -1);
  VCHECK(next.gate_policy() == r27::kDefault);
  // Off (0067 as it ships): the whole gate on the CPU side.
  c.gate_bound = false;
  r27::Router plain(c);
  plain.learn(true, l, -1);
  cpu_units = 0;
  t = 0;
  for (uint64_t u = 0; u < 3000; ++u) {
    const r27::Policy p = plain.begin(u % 40 + 1, t);
    cpu_units += p == r27::kCpu;
    t += p == r27::kCpu ? 10e-3 : 1e-3;
  }
  VCHECK(!plain.gate_cut() && cpu_units >= 1900);
}

VTEST(the_gate_bound_ends_a_learned_card_gate_past_its_floor_and_keeps_a_card_that_is_only_slow_to_start) {
  // mini-B on the RTX PRO 6000 (round 29): 0067's second run put its gate on the card, 57-69 s against 6.6 s runs.
  r27::Config c;
  c.gate_units = 2000;
  c.gate_s = 0;
  c.gate_bound = true;
  r27::Learned l;
  l.runs = 1;
  l.steady = kDefault;
  l.gate_s[kDefault] = 1e-3, l.gate_n[kDefault] = 1;
  r27::Router r(c);
  r.learn(true, l, -1);
  VCHECK(r.gate_policy() == r27::kCard);
  double t = 0;
  uint64_t card_units = 0;
  for (uint64_t u = 0; u < 3000; ++u) {
    const r27::Policy p = r.begin(u % 40 + 1, t);
    card_units += p == r27::kCard;
    t += p == r27::kCard ? 150e-3 : 1e-3;   // (150x: the card's mini-B)
  }
  VCHECK(r.gate_cut() && card_units < 200);   // (unbounded: the whole gate, 2000 units)
  // A card that pays 1.5 s of driver start and module loads first and is then 4x cheaper is not cut (the card floor, 2 s).
  r27::Router s(c);
  s.learn(true, l, -1);
  t = 0;
  for (uint64_t u = 0; u < 3000; ++u) {
    const r27::Policy p = s.begin(u % 40 + 1, t);
    t += p == r27::kCard ? (u == 0 ? 1.5 : 0.25e-3) : 1e-3;
  }
  VCHECK(!s.gate_cut());
}

VTEST(a_card_trial_that_ended_far_behind_is_not_tried_a_second_time) {
  // mini-B: route2 tries the card again after its first trial ended (a first run pays cold caches); here it ended 150x behind the default.
  Config2 c = on();
  Record2 r;
  r.runs = 3;
  r.p[kDefault].n = 2, r.p[kDefault].wall_n = 2, r.p[kDefault].wall_s = 6.6, r.p[kDefault].busy_s = 5.0, r.p[kDefault].units = 5000;
  r.p[kCpu].n = 0, r.p[kCpu].aborted = 1, r.p[kCpu].end_ratio = 3;
  r.p[kCard].aborted = 1, r.p[kCard].end_ratio = 150;
  Plan pl = plan(&r, c);
  VCHECK(pl.kind == Plan::Choice && pl.policy == kDefault);
  r.p[kCard].end_ratio = 1.6;   // (mini-B on the RTX PRO 6000: 1.6x behind at its checkpoint, 150x over the run: past retry_ratio, no second trial)
  pl = plan(&r, c);
  VCHECK(pl.kind == Plan::Choice && pl.policy == kDefault);
  r.p[kCard].end_ratio = 1.05;   // (ended just behind: a second trial, as route2)
  pl = plan(&r, c);
  VCHECK(pl.kind == Plan::Trial && pl.policy == kCard);
  // The ended trial's pace is measured and kept in the table.
  Prog pg;
  pg.cost = [](int p, uint64_t) { return p == kCard ? 150e-3 : 1e-3; };
  Table2 tab;
  run(tab, pg);
  tab[kKey].p[kCpu].aborted = 1;   // (the cpu out of the way and the cold run's windows forgotten: the next plan is the card's trial)
  for (double& sc : tab[kKey].cold_score) sc = 0;
  tab[kKey].steady = -1;   // (and route2's steady run of the default skipped, the default priced by the cold run)
  if (tab[kKey].p[kDefault].n == 0) tab[kKey].p[kDefault] = r3::cold_price(tab[kKey]);
  const Out o = run(tab, pg);
  VCHECK(o.plan.policy == kCard && o.ended && tab[kKey].p[kCard].end_ratio > 2);
  const std::string text = format_table2(tab, true);
  Table2 back;
  VCHECK(parse_table2(text, &back, true) && std::fabs(back[kKey].p[kCard].end_ratio - tab[kKey].p[kCard].end_ratio) < 1e-6);
}

VTEST(a_card_or_cpu_that_lost_its_one_run_by_more_than_the_retry_ratio_is_not_run_again_and_the_default_is) {
  // mini-B (round 29, second A/B): the cpu's one whole run lost by 1.12 and route3 ran it again, a kept run at 7-9 s against 6.5.
  Config2 c = on();
  Record2 r;
  r.runs = 4;
  const auto whole = [](Price& q, double s) { q.n = 1, q.wall_n = 1, q.wall_s = s, q.busy_s = s, q.units = 5000; };
  whole(r.p[kDefault], 6.3);
  whole(r.p[kCpu], 7.06);
  r.p[kCard].aborted = 1, r.p[kCard].end_ratio = 1.6;
  Plan pl = plan(&r, c);
  VCHECK(pl.kind == Plan::Choice && pl.policy == kDefault);
  whole(r.p[kCpu], 6.6);   // (within retry_ratio: once more)
  pl = plan(&r, c);
  VCHECK(pl.kind == Plan::Trial && pl.policy == kCpu);
  // The default's second run (rule 2) is still planned within skip_ratio.
  whole(r.p[kCpu], 9.0);
  whole(r.p[kDefault], 7.5);
  r.p[kCard] = Price{};
  whole(r.p[kCard], 5.0);
  pl = plan(&r, c);
  VCHECK(pl.kind == Plan::Trial && pl.policy == kDefault && pl.ref == kCard);
}

VTEST(each_policy_sends_its_own_count_of_library_calls_around_the_starting_driver) {
  // granite3.1-moe:1b: the cold run (default) recorded 0 calls around the driver; the choice card then waited ~0.25 s for it in every run.
  Record2 r;
  r.start_calls = 0;
  Plan pl;
  pl.policy = kCard;
  VCHECK(start_calls_for(r, pl, false) == 0);   // (route2: the record's one count)
  VCHECK(start_calls_for(r, pl, true) == -1);   // (route3: the card's first run times its own)
  r.p[kCard].start_calls = 3;
  VCHECK(start_calls_for(r, pl, true) == 3);
  pl.policy = kDefault;
  VCHECK(start_calls_for(r, pl, true) == 0);    // (the default: the cold run's)
  // The count is kept in the route3 table.
  Table2 tab;
  tab[kKey] = r;
  tab[kKey].runs = 2;
  tab[kKey].p[kCard].n = 1, tab[kKey].p[kCard].wall_n = 1, tab[kKey].p[kCard].wall_s = 4, tab[kKey].p[kCard].busy_s = 3, tab[kKey].p[kCard].units = 100;
  Table2 back;
  VCHECK(parse_table2(format_table2(tab, true), &back, true) && back[kKey].p[kCard].start_calls == 3 && back[kKey].p[kDefault].start_calls == -1);
  // A run of the card on a record with no count for it times the start and leaves the count in the record.
  Prog pg;
  pg.cost = [](int, uint64_t) { return 1e-3; };
  Table2 t2;
  run(t2, pg);   // (the cold run: the default's count)
  VCHECK(t2[kKey].p[kDefault].start_calls == 0 && t2[kKey].p[kCard].start_calls == -1);
}

VTEST(a_card_trial_ahead_from_the_start_is_not_ended_for_a_dear_middle) {
  // granite3.1-moe:1b (round 29, third A/B): the default pays its start before the first checkpoint, the card pays in the middle (the prefills) and
  // is cheaper over the run. Counted from the first checkpoint the card was 0.23 s behind at unit 1024, and the trial ended every time.
  Prog pg;
  pg.cost = [](int p, uint64_t u) {
    if (p == kCard) return u < 64 ? 1e-3 : u < 1024 ? 2.5e-3 : 0.5e-3;
    return u < 64 ? 40e-3 : 1e-3;
  };
  Table2 tab;
  run(tab, pg);
  tab[kKey].p[kCpu].aborted = 1;   // (as in a_card_trial_that_ended_far_behind: the next plan is the card's trial against the default)
  for (double& sc : tab[kKey].cold_score) sc = 0;
  tab[kKey].steady = -1;
  if (tab[kKey].p[kDefault].n == 0) tab[kKey].p[kDefault] = r3::cold_price(tab[kKey]);
  const Out o = run(tab, pg);
  VCHECK(o.plan.kind == Plan::Trial && o.plan.policy == kCard && !o.ended && o.per_policy[kCard] == 5000);
  // A card dear from the start is still ended.
  Prog dear = pg;
  dear.cost = [](int p, uint64_t u) { return p == kCard ? 5e-3 : u < 64 ? 40e-3 : 1e-3; };
  Table2 t2;
  run(t2, dear);
  t2[kKey].p[kCpu].aborted = 1;
  for (double& sc : t2[kKey].cold_score) sc = 0;
  t2[kKey].steady = -1;
  if (t2[kKey].p[kDefault].n == 0) t2[kKey].p[kDefault] = r3::cold_price(t2[kKey]);
  const Out d = run(t2, dear);
  VCHECK(d.plan.policy == kCard && d.ended);
}

VTEST(no_wait_lets_a_library_call_go_around_a_starting_driver_past_the_recorded_count) {   // (not used by route3: docs/router3-r29.md)
  LibFix a, b;
  std::map<uint32_t, LibCell> none;
  a.load(none, 0);   // (route2: the count is 0, every call waits for the driver)
  b.load(none, 0);
  b.no_wait(true);   // (route3)
  VCHECK(!a.divert(false) && b.divert(false));
  VCHECK(!a.divert(true) && !b.divert(true));   // (the driver up: no call goes around it)
}

// (round 36 part B4, docs/cutdrv-r36.md) VGPU_HOST_GPU_ROUTE_ENDCOST: mini-h2048 on the RTX PRO 6000. The card is priced; the cpu's trial falls 0.25 s
// behind it in the prefill, and going back to the card starts the driver (0.8 s) for a program both sides run in the same whole time.
static Table2 endcost_table() {
  Record2 r;
  r.runs = 2;
  const auto price = [](Price& q, double per_unit, double wall) {
    q.n = 1, q.wall_n = 1, q.units = 5000, q.busy_s = per_unit * 5000, q.wall_s = wall;
    for (int j = 0; j < kCheckpoints && checkpoint_units(j) <= 5000; ++j) q.ck = static_cast<uint32_t>(j + 1), q.prof[j] = per_unit * checkpoint_units(j);
  };
  price(r.p[kCard], 0.4e-3, 4.3);
  price(r.p[kDefault], 0.5e-3, 17);
  Table2 t;
  t[kKey] = r;
  return t;
}
VTEST(a_cpu_trial_may_fall_behind_by_the_drivers_start_with_endcost) {
  Prog pg;
  pg.start[kCpu] = 1.3;
  pg.cost = [](int p, uint64_t u) { return p == kCpu ? (u >= 1000 && u < 1700 ? 0.9e-3 : 0.42e-3) : 0.4e-3; };   // (a dear stretch in the middle, 0.35 s behind)
  Config2 c = on();
  Table2 t = endcost_table();
  t[kKey].start_s = 0.8;
  Out o = run(t, pg, c);
  VCHECK(o.plan.kind == Plan::Trial && o.plan.policy == kCpu && o.plan.ref == kCard && o.ended);   // (the switch off: the recorded start is not read)
  c.end_cost = true;
  t = endcost_table();
  t[kKey].start_s = 0.8;
  o = run(t, pg, c);
  VCHECK(o.plan.policy == kCpu && !o.ended && o.per_policy[kCpu] == 5000 && t[kKey].p[kCpu].n == 1);
  t = endcost_table();   // (no start on record: as with the switch off)
  o = run(t, pg, c);
  VCHECK(o.plan.policy == kCpu && o.ended);
  // A cpu far dearer than the card still ends, later by about the start's seconds.
  Prog dear = pg;
  dear.cost = [](int p, uint64_t) { return p == kCpu ? 5e-3 : 0.4e-3; };
  Table2 a = endcost_table(), b = endcost_table();
  a[kKey].start_s = b[kKey].start_s = 0.8;
  const Out off = run(a, dear, on()), with = run(b, dear, c);
  VCHECK(off.ended && with.ended && with.ended_at >= off.ended_at);
  VCHECK(with.per_policy[kCpu] * 4.6e-3 < off.per_policy[kCpu] * 4.6e-3 + 0.8 + 0.5);
}
VTEST(the_drivers_start_is_kept_in_the_route3_table_only_when_known) {
  Table2 t = endcost_table(), back;
  const std::string plain = format_table2(t, true);
  VCHECK(plain.find("\nS ") == std::string::npos);
  t[kKey].start_s = 0.829083;
  const std::string with = format_table2(t, true);
  VCHECK(with.find("\nS ") != std::string::npos && format_table2(t).find("\nS ") == std::string::npos);
  VCHECK(parse_table2(with, &back, true) && std::fabs(back[kKey].start_s - 0.829083) < 1e-9);
  VCHECK(!parse_table2(with + "S 7654321 -1\n", &back, true) && back.empty());
  // A run stores its own start; one that never started the driver leaves the record's.
  r27::Router router(small());
  Session s(on(), &router, false);
  Record2 r;
  r.start_s = 0.5;
  s.store(r, -1);
  VCHECK(r.start_s == 0.5);
  s.set_start_s(0.8);
  s.store(r, -1);
  VCHECK(r.start_s == 0.8);
}

// (round 37 part K, patch 0205, Session::copies_back) A steady run on the card has no reference: its copies back end it, and nothing else does.
VTEST(a_steady_card_run_is_ended_by_its_copies_back_alone) {
  Record2 r;
  r.runs = 1, r.steady = kCard;
  r.cold_wall_s = 14, r.cold_busy_s = 6, r.cold_units = 1000, r.cold_inc = kCard;
  const auto start = [&](Session& s, r27::Router& router, uint64_t units) {
    s.take(r);
    for (uint64_t u = 0; u < units; ++u) {
      router.begin((u % 30 + 1) * 0x1000193ull, 0.001 * static_cast<double>(u), false, true, 0);
      s.unit(0.001 * static_cast<double>(u), -1, 0, 0, 5, 0);
    }
  };
  {
    r27::Router router(small());
    Session s(on(), &router, false);
    start(s, router, 100);
    VCHECK(s.the_plan().kind == Plan::Steady && s.the_plan().policy == kCard && s.the_plan().ref == -1);
    VCHECK(!s.copies_back(1.9, 5) && !s.copies_back(5.9, 900) && !s.ended());   // (under the floor; under the other's work, however long the run)
    VCHECK(router.policy() == r27::kCard);
    VCHECK(s.copies_back(6.1, 28) && s.ended() && !s.pure() && s.ended_at() == 100 && std::fabs(s.ended_by() - 0.1) < 1e-9);
    VCHECK(router.policy() == r27::kDefault);
    VCHECK(!s.copies_back(60, 99));   // (once)
    Record2 q = r;
    s.store(q, 40);
    VCHECK(q.p[kCard].aborted == 1 && q.p[kCard].n == 0 && std::fabs(q.p[kCard].end_ratio - 2.0) < 1e-9);
    const Plan next = plan(&q, on());
    VCHECK(next.policy != kCard);
  }
  {   // A longer run than the recorded one (a server) is held to as much more.
    r27::Router router(small());
    Session s(on(), &router, false);
    start(s, router, 3000);
    VCHECK(!s.copies_back(17.9, 60) && s.copies_back(18.1, 60));
  }
  {   // No bound with the ratio 0, with route2, or without a word on what the program does elsewhere.
    Config2 c = on();
    c.cardback_ratio = 0;
    r27::Router a(small());
    Session s(c, &a, false);
    start(s, a, 100);
    VCHECK(!s.copies_back(1000, 1000));
    r.cold_busy_s = 0;
    r27::Router b(small());
    Session t(on(), &b, false);
    start(t, b, 100);
    VCHECK(!t.copies_back(1000, 1000));
    r.cold_busy_s = 6;
  }
  {   // A trial has its reference and keeps its own bound.
    r.cold_elig = 1, r.cold_ck = 1, r.cold_prof[0] = 0.4;
    r27::Router router(small());
    Session s(on(), &router, false);
    start(s, router, 50);
    VCHECK(s.the_plan().kind == Plan::Trial && s.the_plan().policy == kCard && !s.ended() && !s.copies_back(1000, 1000));
  }
}

VTEST_MAIN
