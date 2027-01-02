// Round 39 part G (patch 0247, docs/route-r39.md): VGPU_HOST_GPU_ROUTE_RENT (vgpu/host_gpu_r39_rent.hpp) and the router's early card window (r27::Router::rent_due,
// rent_end), with the default configuration and a program made of costs. No driver, no card.
#include <cstdint>
#include <cstring>
#include <functional>

#include "vgpu/host_gpu_r27_route.hpp"
#include "vgpu/host_gpu_r39_rent.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

static const char* g_v = nullptr;
static const char* g_defaults = nullptr;
static const char* fake(const char* n) {
  if (!std::strcmp(n, "VGPU_HOST_GPU_ROUTE_RENT")) return g_v;
  if (!std::strcmp(n, "VGPU_HOST_GPU_DEFAULTS")) return g_defaults;
  return nullptr;
}

struct Prog {
  int units = 0, keys = 1;
  double sim = 0, card = 0;     // seconds a launch on either side
  double load = 0;              // paid once, by the card's first launch
  double move = 0;              // the estimate of the memory's way to the card
  int refused_at = -1;          // the card refuses a kernel at this launch
  std::function<double(int)> card_at;   // a card whose price changes
};
struct Out {
  double s = 0;
  int first_card = -1, on_card = 0;
  r27::Router::RentSaid said;
  r27::Policy last = r27::kDefault;
  bool settled = false, open = false;   // what the record of the run is made from
};
static Out run(const Prog& p, double rent, int fixed = -1, bool route3 = true) {
  r27::Config c;
  c.route2 = c.route3 = route3;
  c.rent_s = rent;
  r27::Router r(c, r27::kDefault, fixed);
  r.move_estimate = [&](int to) { return to == r27::kCard ? p.move : 0.0; };
  Out o;
  double t = 0;
  bool loaded = false;
  for (int i = 0; i < p.units; ++i) {
    if (i == p.refused_at) r.rule_out(r27::kCard);
    const r27::Policy q = r.begin(1000 + i % p.keys, t);
    if (q == r27::kCard) {
      if (o.first_card < 0) o.first_card = i;
      ++o.on_card;
      if (!loaded && p.load > 0) r.one_time(p.load), t += p.load;
      loaded = true;
      t += p.card_at ? p.card_at(i) : p.card;
    } else {
      t += p.sim;
      r.note_sim(p.sim);
    }
  }
  r.finish(t);
  o.s = t;
  o.said = r.rent_said();
  o.last = r.policy();
  o.settled = r.settled();
  o.open = r.rent_open();
  return o;
}

VTEST(the_switch_is_read_through_r28_env) {
  g_v = g_defaults = nullptr;
  const double unset = r39rt::seconds(fake);
  VCHECK(unset == (r28_default_on("VGPU_HOST_GPU_ROUTE_RENT") ? r39rt::kRentS : 0));
  g_defaults = "0";
  VCHECK(r39rt::seconds(fake) == 0);
  g_v = "1";
  VCHECK(r39rt::seconds(fake) == r39rt::kRentS);
  g_v = "0.5";
  VCHECK(r39rt::seconds(fake) == 0.5);
  for (const char* v : {"0", "off", "", "-1", "x", "1x"}) {
    g_v = v;
    VCHECK(r39rt::seconds(fake) == 0);
  }
  g_v = g_defaults = nullptr;
}

VTEST(the_memorys_moves_are_rent_too) {
  uint64_t seen = 0;
  VCHECK(r39rt::moved_s(8'000'000'000, &seen, 4e9) == 2.0);
  VCHECK(r39rt::moved_s(8'000'000'000, &seen, 4e9) == 0);   // (each byte once)
  VCHECK(r39rt::moved_s(12'000'000'000, &seen, 4e9) == 1.0);
  VCHECK(r39rt::moved_s(20'000'000'000, &seen, 0) == 0);
}

VTEST(a_few_long_launches_reach_the_card) {   // (concurrentKernels: 5 launches of 4.3 s, 0.35 s on the card)
  const Prog p{5, 2, 4.3, 0.35, 0.14};
  const Out off = run(p, 0), on = run(p, 0.25);
  VCHECK(off.on_card == 0 && off.s > 21);
  VCHECK(on.first_card == 1 && on.on_card == 4);
  VCHECK(on.s < 6);
}

VTEST(many_short_launches_reach_the_card_early) {   // (20,000 launches of 0.14 ms, 5 us on the card)
  const Prog p{20000, 1, 0.14e-3, 5e-6, 0.14};
  const Out off = run(p, 0), on = run(p, 0.25);
  VCHECK(off.s > 2.2);
  VCHECK(on.said.acted && on.said.won && on.s < 0.7);
}

VTEST(a_card_that_loses_costs_at_most_what_was_spent) {
  for (double card : {0.3e-3, 1e-3, 20e-3})
    for (double load : {0.0, 0.14, 1.0}) {
      const Prog p{1900, 1, 0.2e-3, card, load};   // (0.38 s in the simulator; it ends before the old gate)
      const Out off = run(p, 0), on = run(p, 0.25);
      VCHECK(on.said.acted && !on.said.won);
      VCHECK(on.last == r27::kDefault);
      VCHECK(on.s - off.s <= 0.26 + load + card);   // (the bound is asked between launches: the one that passes it is paid)
    }
}

VTEST(after_a_lost_window_the_old_gate_still_comes) {   // (the card gets cheap after launch 3,000)
  Prog p{60000, 1, 0.2e-3};
  p.card_at = [](int i) { return i < 3000 ? 2e-3 : 5e-6; };
  const Out on = run(p, 0.25);
  VCHECK(on.said.acted && !on.said.won);
  VCHECK(on.last == r27::kCard);
}

VTEST(a_run_that_ends_in_a_window_records_no_choice) {
  const Out in = run({5, 2, 4.3, 0.35, 0.14}, 0.25);          // it ends inside the early window
  VCHECK(!in.settled && in.open);
  const Out won = run({20000, 1, 0.14e-3, 5e-6, 0.14}, 0.25);
  VCHECK(won.settled && won.open && won.last == r27::kCard);
  const Out lost = run({1900, 1, 0.2e-3, 20e-3, 0.0}, 0.25);
  VCHECK(!lost.settled && !lost.open);
  const Out off = run({1900, 1, 0.2e-3, 20e-3, 0.0}, 0);
  VCHECK(!off.settled && !off.open);
}

VTEST(the_memorys_way_to_the_card_is_part_of_the_price) {
  Prog p{100, 1, 0.1, 1e-3};
  p.move = 2.0;
  const Out on = run(p, 0.25);
  VCHECK(on.first_card >= 22 && on.first_card <= 24);   // (2.25 s of 0.1 s launches)
  p.move = 1e3;
  VCHECK(run(p, 0.25).on_card == 0);
}

VTEST(short_programs_fixed_runs_and_refused_kernels_are_left_alone) {
  VCHECK(!run({300, 1, 0.14e-3, 5e-6, 0.14}, 0.25).said.acted);          // 0.04 s in all
  VCHECK(!run({5, 1, 4.0, 0.3, 0.0}, 0.25, r27::kCpu).said.acted);       // a plan of the route record
  VCHECK(!run({5, 1, 4.0, 0.3, 0.0}, 0.25, r27::kDefault).said.acted);
  VCHECK(!run({5, 1, 4.0, 0.3, 0.0}, 0.25, -1, false).said.acted);       // without route3
  Prog p{100, 1, 0.1, 1e-3};
  p.refused_at = 0;
  VCHECK(run(p, 0.25).on_card == 0);
  p.refused_at = 5;   // (in the window: it ends there, and the card is not tried again)
  const Out o = run(p, 0.25);
  VCHECK(o.said.acted && !o.said.won && o.on_card <= 3 && o.last == r27::kDefault);
}

VTEST_MAIN
