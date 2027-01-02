// Round 39 part G (patch 0254, docs/route-r39.md): VGPU_HOST_GPU_ROUTE_CARDOPEN (vgpu/host_gpu_r39_rent.hpp, r27::Router::card_open): a first run that ends before the
// router has judged the card records no choice, and the next run tries the card. Two runs of a program made of costs, with the runtime's record between them
// (r29r3_before_save). No driver, no card.
#include <cstdint>
#include <cstring>

#include "vgpu/host_gpu_r28_route2.hpp"
#include "vgpu/host_gpu_r39_rent.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;
using namespace vgpu::hostgpu::r28route2;

static const char* g_v = nullptr;
static const char* g_defaults = nullptr;
static const char* fake(const char* n) {
  if (!std::strcmp(n, "VGPU_HOST_GPU_ROUTE_CARDOPEN")) return g_v;
  if (!std::strcmp(n, "VGPU_HOST_GPU_DEFAULTS")) return g_defaults;
  return nullptr;
}

constexpr uint64_t kKey = 0x39;
struct Out {
  Plan plan;
  double s = 0;
  bool past_gate = false, tried = false, open = false;
};
// `units` launches of 1 ms; a launch on the card takes `card` seconds. The simulator has less than half the run (not card-eligible by its share).
static Out run(Table2& tab, uint64_t units, bool sw, double card, bool refused = false, double paid_s = 1) {
  r27::Config rc;
  rc.gate_units = 200;
  rc.gate_s = 0;
  rc.route2 = rc.route3 = true;
  rc.card_open = sw;
  Config2 c2;
  c2.route3 = true;
  r27::Router r(rc);
  Session s(c2, &r, false);
  if (tab.count(kKey)) s.take(tab[kKey]);
  Out o;
  o.plan = s.the_plan();
  double t = 0;
  if (refused) r.rule_out(r27::kCard);
  for (uint64_t u = 0; u < units; ++u) {
    int p = r.begin(0x1000193ull * (u % 3 + 1), t, false, true, 0);
    s.unit(t, t, 0, 0, t, 0);
    if (r.is_fixed()) p = r.policy();
    t += p == r27::kCard ? card : 1e-3;
  }
  r.note_sim(paid_s);   // what not being on the card cost
  r.finish(t);
  double sc[kPure] = {};
  for (int q = 0; q < kPure; ++q) sc[q] = r.tried(q) ? r.score(q) : 0;
  const int inc = r.incumbent() == r27::kMix ? r.base() : r.incumbent();
  o.past_gate = r.past_gate();
  o.tried = r.tried(r27::kCard);
  o.open = r.card_open();
  s.set_cold_info(r.rent_open() || r.card_open(), sc, inc < kPure ? inc : -1);
  s.store(tab[kKey], t);
  o.s = t;
  return o;
}

VTEST(the_switch_is_read_through_r28_env) {
  g_v = g_defaults = nullptr;
  VCHECK(r39rt::cardopen(fake) == r28_default_on("VGPU_HOST_GPU_ROUTE_CARDOPEN"));
  g_defaults = "0";
  VCHECK(!r39rt::cardopen(fake));
  g_v = "1";
  VCHECK(r39rt::cardopen(fake));
  g_v = "0";
  VCHECK(!r39rt::cardopen(fake));
  g_v = g_defaults = nullptr;
}

VTEST(a_first_run_that_ends_before_the_cards_window_leaves_the_card_to_the_next) {
  Table2 off, on;
  const Out a = run(off, 260, false, 1e-4), b = run(on, 260, true, 1e-4);   // past the gate, in the first windows
  VCHECK(a.past_gate && !a.tried && !a.open);
  VCHECK(b.past_gate && !b.tried && b.open);
  const Out a2 = run(off, 260, false, 1e-4), b2 = run(on, 260, true, 1e-4);
  VCHECK(a2.plan.kind == Plan::Steady && a2.plan.policy == kDefault);   // (the trap: the whole second run on the side the first started with)
  VCHECK(b2.plan.kind == Plan::Trial && b2.plan.policy == kCard);
  VCHECK(b2.s < 0.3 * a2.s);
}

VTEST(whatever_length_the_first_run_has) {   // from before the gate to well past the first round, the next run is the card's when the card is the cheaper
  int trapped = 0, lengths = 0;
  for (uint64_t units = 150; units < 1500; units += 7) {
    Table2 off, on;
    run(off, units, false, 1e-4);
    const Out b = run(on, units, true, 1e-4);
    if (!b.past_gate) continue;
    ++lengths;
    trapped += run(off, units, false, 1e-4).plan.policy != kCard;
    VCHECK(run(on, units, true, 1e-4).plan.policy == kCard);
    // ... and the card at three times the price costs the second run no more than a trial's bound.
    Table2 dear;
    const Out c = run(dear, units, true, 3e-3), c2 = run(dear, units, true, 3e-3);
    VCHECK(c2.s < 2.0 * c.s + 1.0);
  }
  VCHECK(lengths > 100 && trapped > 20);
}

VTEST(a_run_whose_launches_were_the_cards_anyway_records_as_before) {
  Table2 off, on;
  run(off, 260, false, 9e-4, false, 0.01);
  VCHECK(!run(on, 260, true, 9e-4, false, 0.01).open);
  const Out a2 = run(off, 260, false, 9e-4, false, 0.01), b2 = run(on, 260, true, 9e-4, false, 0.01);
  VCHECK(a2.plan.kind == Plan::Steady && b2.plan.kind == a2.plan.kind && b2.plan.policy == a2.plan.policy);
}

VTEST(the_card_trial_that_loses_goes_back) {
  Table2 on;
  const Out b = run(on, 260, true, 0.1);
  VCHECK(b.open);
  const Out b2 = run(on, 260, true, 0.1);   // 100 times the other side's price
  VCHECK(b2.plan.policy == kCard && b2.s < 2.0 + b.s);
}

VTEST(a_finished_card_window_a_short_run_and_a_refused_card_record_as_before) {
  for (bool refused : {false, true})
    for (uint64_t units : {150ull, 20000ull}) {
      Table2 off, on;
      const Out a = run(off, units, false, 1e-4, refused), b = run(on, units, true, 1e-4, refused);
      VCHECK(!b.open && a.s == b.s);
      const Out a2 = run(off, units, false, 1e-4, refused), b2 = run(on, units, true, 1e-4, refused);
      VCHECK(a2.plan.kind == b2.plan.kind && a2.plan.policy == b2.plan.policy && a2.s == b2.s);
    }
}

VTEST_MAIN

// aligned-types, its second run: the default's trial, held to a cold run that was the default's, lost; the record predicts the cpu at 175 s against 3.6 s.
VTEST(a_lost_default_trial_goes_to_the_card_when_the_cpu_is_predicted_out) {
  Plan pl;
  pl.kind = Plan::Trial;
  pl.policy = kDefault;
  pl.ref = kColdRef;
  Record2 r;
  r.cold_inc = kDefault;
  r.pred_cpu_s = 175;
  r.pred_base_s = 3.6;
  Config2 c;
  VCHECK(r3::back_policy(pl, r, c) == kCpu);   // the switch off: as before
  c.back_to_card = true;
  VCHECK(r3::back_policy(pl, r, c) == kCard);
  r.pred_cpu_s = 3;                            // the cpu may be the better one
  VCHECK(r3::back_policy(pl, r, c) == kCpu);
  r.pred_cpu_s = 175;
  r.p[kCard].aborted = 1;                      // the card's trial has ended once
  VCHECK(r3::back_policy(pl, r, c) == kCpu);
  r.p[kCard].aborted = 0;
  pl.ref = kCpu;                               // held to a priced policy: that one
  VCHECK(r3::back_policy(pl, r, c) == kCpu);
}
