// Round 28 part V (patch 0078, docs/route2-r28.md): VGPU_HOST_GPU_ROUTE2 on synthetic programs. No driver, no card (the stand-in driver's step is
// nvidia/tests/e2e/run_host_gpu_stub.sh step 78). A "program" is a number of units, each with a price per policy, a start and an exit cost per
// policy, and optionally idle gaps (a server) and one-time loads on the card; it is run several times over one table, as the runtime does
// (src/runtime/host_gpu_r28_route2_members.inc): the record read, Session::take, each unit through 0067's router and Session::unit, the record
// stored at each checkpoint and at the exit.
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
  uint64_t units = 0;
  std::function<double(int policy, uint64_t unit)> cost;   // seconds of one unit
  double start[kPure] = {0, 0, 0}, exit[kPure] = {0, 0, 0};   // the program's start and exit under the policy it starts / ends on
  std::function<double(uint64_t unit)> pred;                 // the CPU side's predicted price of a unit (0: none)
  std::function<double(uint64_t unit)> idle;                 // idle seconds after a unit (a server between requests)
  std::function<double(int policy, uint64_t unit)> onetime;  // one-time load on the card during a unit
  bool exits = true;                                         // false: killed (a server's runner): no exit save
  uint64_t lib_calls = 0;                                    // a program of library calls and no units: each call's cost is cost(policy, call)
  std::function<bool(uint64_t unit)> refused;                // turbo refuses the unit's kernel for its code (it runs in the simulator)
};

struct Out {
  uint64_t per_policy[r27::kPolicies] = {};
  double wall = 0;   // the whole run as an outside clock sees it
  Plan plan;
  bool ended = false, refused = false;
  uint64_t ended_at = 0;
  int first = -1, last = -1;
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
  return c;
}

constexpr uint64_t kKey = 0x1234567;

Out run(Table2& tab, const Prog& pg, const Config2& c2 = {}, r27::Config rc = small(), int keys = 30) {
  Out o;
  r27::Router router(rc);
  Session s(c2, &router, false);
  if (tab.count(kKey)) s.take(tab[kKey]);
  o.plan = s.the_plan();
  o.first = router.policy();
  const double start = pg.start[o.first];
  double t = 0, cpu = 0, onetime = 0;
  int p = o.first;
  for (uint64_t u = 0; u < pg.units; ++u) {
    const double pred = pg.pred && s.wants_prediction() ? pg.pred(u) : 0;
    p = router.begin((u % static_cast<uint64_t>(keys) + 1) * 0x1000193ull, t, false, true, pred);
    const bool ended = s.unit(t, s.wants_cpu(t) ? cpu : -1, 0, onetime, start + t, pred);
    if (router.is_fixed()) p = router.policy();
    if (pg.refused && pg.refused(u)) {   // (the launch path finds the kernel refused: this unit still pays what the policy it began under costs)
      s.refused();
    }
    if (ended || s.take_checkpoint()) s.store(tab[kKey], -1);
    ++o.per_policy[p];
    double dt = pg.cost(p, u);
    if (pg.onetime) {
      const double one = pg.onetime(p, u);
      onetime += one;
      dt += one;
    }
    t += dt;
    cpu += dt;
    if (pg.idle) t += pg.idle(u);   // (wall time only: the process is on no CPU)
  }
  for (uint64_t i = 0; i < pg.lib_calls; ++i) {
    if (s.check(start + t)) s.store(tab[kKey], -1);
    p = router.policy();
    ++o.per_policy[p];
    t += pg.cost(p, i);
  }
  router.finish(t);
  o.last = p;
  o.wall = start + t + pg.exit[p];
  if (pg.exits) s.store(tab[kKey], o.wall);
  o.ended = s.ended();
  o.refused = s.saw_refusal();
  o.ended_at = s.ended_at();
  return o;
}

}  // namespace

VTEST(the_switch_is_off_unless_it_is_1) {
  VCHECK(!switch_on(nullptr));
  VCHECK(!switch_on(""));
  VCHECK(!switch_on("0"));
  VCHECK(!switch_on("on"));
  VCHECK(switch_on("1"));
}

VTEST(checkpoints_grow_by_the_root_of_two_and_a_profile_reads_between_them) {
  VCHECK(checkpoint_units(0) == 64 && checkpoint_units(1) == 91 && checkpoint_units(2) == 128 && checkpoint_units(3) == 181);
  for (int j = 1; j < kCheckpoints; ++j) VCHECK(checkpoint_units(j) > checkpoint_units(j - 1));
  Price p;
  p.n = 1;
  p.ck = 3;
  p.prof[0] = 1, p.prof[1] = 2, p.prof[2] = 4;
  p.units = 200;
  p.busy_s = 10;
  VCHECK(profile_at(p, 10) < 0);
  VCHECK(profile_at(p, 64) == 1 && profile_at(p, 91) == 2 && profile_at(p, 128) == 4);
  VCHECK(std::fabs(profile_at(p, 164) - 7.0) < 1e-9);   // (half way from the last checkpoint to the run's end)
  VCHECK(profile_at(p, 201) < 0);                        // (past what the run reached)
}

VTEST(idle_time_is_wall_time_on_no_cpu_and_not_waiting_for_the_card) {
  Config2 c;
  Meter m(c);
  double t = 0, cpu = 0;
  for (int i = 0; i < 100; ++i) {   // busy: 1 ms units, the CPU clock keeps up
    m.unit(t, m.wants_cpu(t) ? cpu : -1, 0, 0);
    t += 1e-3, cpu += 1e-3;
  }
  VCHECK(m.idle() == 0);
  t += 5.0;   // a server waits for its next request: 5 s on no CPU
  m.unit(t, cpu, 0, 0);
  VCHECK(std::fabs(m.idle() - 5.0) < 0.02);
  VCHECK(std::fabs(m.busy() - 0.1) < 0.02);
  // A long unit that is the program's own work (one thread on a CPU the whole time) is busy; so is a wait for the card.
  t += 2.0, cpu += 2.0;
  m.unit(t, cpu, 0, 0);
  t += 2.0;
  m.unit(t, cpu, 2.0, 0);
  VCHECK(std::fabs(m.idle() - 5.0) < 0.02);
  VCHECK(std::fabs(m.busy() - 4.1) < 0.02);
  // A short gap is never idle, whatever the CPU clock says.
  t += 0.04;
  m.unit(t, cpu, 2.0, 0);
  VCHECK(std::fabs(m.idle() - 5.0) < 0.02);
}

VTEST(the_cheapest_whole_run_is_chosen_and_a_near_tie_does_not_flip) {
  Config2 c;
  Record2 r;
  r.runs = 3;
  for (int p = 0; p < kPure; ++p) r.p[p].n = r.p[p].wall_n = 1;
  r.p[kDefault].wall_s = 10.0, r.p[kCard].wall_s = 9.8, r.p[kCpu].wall_s = 11.0;
  VCHECK(choose(r, c) == kDefault);   // (2% cheaper is inside the margin: the default stays)
  r.p[kCard].wall_s = 9.0;
  VCHECK(choose(r, c) == kCard);
  r.choice = kCard;
  r.p[kCard].wall_s = 10.2;   // (the last choice stays while nothing is cheaper by the margin: no flip at the edge)
  VCHECK(choose(r, c) == kCard);
  r.p[kCard].wall_s = 10.5;
  VCHECK(choose(r, c) == kDefault);
  // A policy ruled out is not chosen however cheap its number.
  r.p[kCpu].wall_s = 1.0;
  r.p[kCpu].aborted = 1;
  VCHECK(choose(r, c) == kDefault);
  // The card is ruled out only by its second ended trial (the first may have met a cold driver cache).
  r.p[kCard].wall_s = 5.0;
  r.p[kCard].aborted = 1;
  VCHECK(choose(r, c) == kCard);
  r.p[kCard].aborted = 2;
  VCHECK(choose(r, c) == kDefault);
}

VTEST(programs_that_never_exit_are_compared_at_the_units_both_reached) {
  Config2 c;
  Record2 r;
  r.runs = 2;
  r.p[kDefault].n = r.p[kCard].n = 1;   // (no wall time: killed)
  r.p[kDefault].ck = 6, r.p[kCard].ck = 4;
  for (int j = 0; j < 6; ++j) r.p[kDefault].prof[j] = 1.0 * (j + 1);
  for (int j = 0; j < 4; ++j) r.p[kCard].prof[j] = 0.5 * (j + 1);
  double price = 0;
  VCHECK(choose(r, c, &price) == kCard);
  VCHECK(std::fabs(price - 2.0) < 1e-9);   // (the card at the fourth checkpoint, where the default was at 4.0)
}

VTEST(each_policy_is_tried_once_then_the_cheapest_whole_run_start_and_exit_included) {
  // P2048's case (docs/phase-r28.md): the card is cheaper on the units (1.551 against 1.674 s) and 0.352 s dearer in its start. 0067 priced the
  // units and chose the card; the whole run says cpu (4.898) or default (4.964), not the card (5.141).
  Prog pg;
  pg.units = 6000;
  pg.cost = [](int p, uint64_t) { return (p == kCard ? 1.551 : p == kCpu ? 1.679 : 1.527) / 6000.0; };
  pg.start[kDefault] = 3.337, pg.start[kCard] = 3.471, pg.start[kCpu] = 3.119;
  pg.exit[kDefault] = 0.1, pg.exit[kCard] = 0.119, pg.exit[kCpu] = 0.1;
  r27::Config rc = small();
  rc.gate_s = 1e9;   // (a short program: it never leaves the gate)
  Table2 tab;
  std::vector<Out> o;
  for (int i = 0; i < 8; ++i) o.push_back(run(tab, pg, {}, rc));
  VCHECK(o[0].plan.kind == Plan::Cold && o[0].per_policy[kDefault] == 6000);
  VCHECK(o[1].plan.kind == Plan::Trial && o[1].plan.policy == kCard && o[1].per_policy[kCard] == 6000);   // (from the first launch to the last)
  VCHECK(o[2].plan.kind == Plan::Trial && o[2].plan.policy == kCpu && o[2].per_policy[kCpu] == 6000);
  VCHECK(o[3].plan.kind == Plan::Trial && o[3].plan.policy == kCard);   // (the card once more: its first run lost, perhaps to a cold cache)
  VCHECK(o[4].plan.kind == Plan::Trial && o[4].plan.policy == kCpu);    // (and cpu: inside the margin of the default, so not the choice)
  for (int i = 5; i < 8; ++i) {
    VCHECK(o[i].plan.kind == Plan::Choice);
    VCHECK(o[i].plan.policy != kCard);
    VCHECK(o[i].wall <= 4.964 * 1.001);   // (within the margin of the best: default 4.964, cpu 4.898)
  }
  const Record2& r = tab[kKey];
  VCHECK(r.runs == 8 && r.p[kDefault].wall_n >= 1 && r.p[kCard].wall_n == 2 && r.p[kCpu].wall_n == 2);
  VCHECK(std::fabs(r.p[kCard].wall_s - 5.141) < 0.01);
}

VTEST(a_trial_that_falls_behind_ends_and_its_policy_is_ruled_out) {
  // Ollama granite's case (round 28 part R): a whole run of cpu took 28.9 s against 5.8 s. With the bound the cpu trial ends once it is behind the
  // default's profile by 5% of the default's whole run and clearly losing ground, and the rest of the run is the default's.
  Prog pg;
  pg.units = 5000;
  pg.cost = [](int p, uint64_t) { return p == kCpu ? 5e-3 : p == kCard ? 1.2e-3 : 1e-3; };   // default 5 s, cpu 25 s, card 6 s
  r27::Config rc = small();
  rc.gate_s = 1e9;
  Config2 c2;
  Table2 tab;
  const Out cold = run(tab, pg, c2, rc);
  VCHECK(std::fabs(cold.wall - 5.0) < 1e-6);
  const Out card = run(tab, pg, c2, rc);   // the card trial: 20% dearer. It runs to its end (ending it would move the memory for little) and is priced.
  VCHECK(card.plan.policy == kCard && !card.ended && std::fabs(card.wall - 6.0) < 1e-6);
  const Out cpu = run(tab, pg, c2, rc);
  VCHECK(cpu.plan.kind == Plan::Trial && cpu.plan.policy == kCpu && cpu.plan.ref == kDefault);
  VCHECK(cpu.ended);
  VCHECK(cpu.wall < 5.9);   // (not 25 s: the trial cost its share of a run, up to the checkpoint that saw it)
  VCHECK(cpu.per_policy[kDefault] > 4000);
  VCHECK(tab[kKey].p[kCpu].aborted == 1 && tab[kKey].p[kCpu].n == 0);
  const Out again = run(tab, pg, c2, rc);   // the card's second run (its one priced run lost)
  VCHECK(again.plan.kind == Plan::Trial && again.plan.policy == kCard && !again.ended);
  for (int i = 0; i < 3; ++i) {
    const Out o = run(tab, pg, c2, rc);
    VCHECK(o.plan.kind == Plan::Choice && o.plan.policy == kDefault && o.per_policy[kDefault] == 5000);
  }
  // A trial 100x dearer between two checkpoints ends at the hard bound, not at the next checkpoint.
  Prog bad = pg;
  bad.cost = [](int p, uint64_t u) { return p == kCpu && u > 3000 ? 100e-3 : 1e-3; };
  Table2 t2;
  run(t2, bad, c2, rc);
  run(t2, bad, c2, rc);
  const Out b = run(t2, bad, c2, rc);
  VCHECK(b.plan.policy == kCpu && b.ended && b.wall < 5.0 * (1 + c2.trial_hard) + 0.2);
}

VTEST(a_trial_dearer_at_first_and_cheaper_later_is_not_ended_and_one_time_loads_are_not_behind) {
  // The card pays its module loads in its first units (0.6 s here, 12% of the default's run) and is twice as fast after them.
  Prog pg;
  pg.units = 5000;
  pg.cost = [](int p, uint64_t) { return p == kCard ? 0.5e-3 : 1e-3; };
  pg.onetime = [](int p, uint64_t u) { return p == kCard && u < 100 ? 6e-3 : 0.0; };
  r27::Config rc = small();
  rc.gate_s = 1e9;
  Table2 tab;
  run(tab, pg, {}, rc);
  const Out card = run(tab, pg, {}, rc);
  VCHECK(card.plan.policy == kCard && !card.ended && card.per_policy[kCard] == 5000);
  const Out cpu = run(tab, pg, {}, rc);   // (the cpu trial: twice the card's price per unit, it ends)
  VCHECK(cpu.plan.policy == kCpu && cpu.plan.ref == kCard && cpu.ended);
  const Out def = run(tab, pg, {}, rc);   // (the default once more: its one run lost. A second run of the default is not ended by the bound)
  VCHECK(def.plan.kind == Plan::Trial && def.plan.policy == kDefault && !def.ended && def.per_policy[kDefault] == 5000);
  const Out o = run(tab, pg, {}, rc);
  VCHECK(o.plan.kind == Plan::Choice && o.plan.policy == kCard && o.per_policy[kCard] == 5000);
}

VTEST(a_cpu_trial_predicted_several_times_the_run_is_never_started) {
  // Kernels with no host path: the first run's units at the simulator's static rate come to 4x the run. No cpu trial.
  Prog pg;
  pg.units = 3000;
  pg.cost = [](int p, uint64_t) { return p == kCpu ? 4e-3 : 1e-3; };
  pg.pred = [](uint64_t) { return 4e-3; };
  r27::Config rc = small();
  rc.gate_s = 1e9;
  Table2 tab;
  uint64_t cpu_units = 0;
  for (int i = 0; i < 6; ++i) {
    const Out o = run(tab, pg, {}, rc);
    cpu_units += o.per_policy[kCpu];
    VCHECK(!(o.plan.kind == Plan::Trial && o.plan.policy == kCpu));
  }
  VCHECK(cpu_units == 0);
  VCHECK(cpu_predicted_out(tab[kKey], Config2{}));
}

VTEST(a_cpu_window_predicted_too_dear_is_skipped_in_a_first_run) {
  // Part N's case (qwen3.5:4b, 31 units of the interpreter in a window): a long first run explores after its gate; its cpu window is not run when the
  // units are predicted at 20x the incumbent's price, and without the prediction the window costs what the budget cannot see until a unit is paid.
  for (bool predicted : {true, false}) {
    r27::Config rc = small();
    r27::Router r(rc);
    double t = 0;
    uint64_t cpu_units = 0;
    for (uint64_t u = 0; u < 12000; ++u) {
      const r27::Policy p = r.begin((u % 30 + 1) * 0x1000193ull, t, false, true, predicted ? 1e-3 : 0);
      cpu_units += p == r27::kCpu;
      t += p == r27::kCpu ? 1e-3 : 50e-6;
    }
    r.finish(t);
    if (predicted) {
      VCHECK(cpu_units == 0);
      VCHECK(r.predicted_skips() >= 1);
    } else {
      VCHECK(cpu_units >= 1);
    }
    VCHECK(r.incumbent() != r27::kCpu);
  }
}

VTEST(a_window_ends_before_a_unit_predicted_over_the_budget) {
  // A kernel the reference window did not run (so the window's prediction did not see it) arrives in the cpu window with a prediction of 2 s.
  r27::Config rc = small();
  r27::Router r(rc);
  double t = 0, worst = 0;
  bool in_cpu = false;
  for (uint64_t u = 0; u < 9000; ++u) {
    const bool rare = in_cpu && u % 7 == 3;   // (appears only once the cpu window runs: a new phase's kernel)
    const r27::Policy p = r.begin(rare ? 0x7777 : (u % 30 + 1) * 0x1000193ull, t, false, true, rare ? 2.0 : 0);
    in_cpu = p == r27::kCpu;
    const double dt = rare && p == r27::kCpu ? 2.0 : 50e-6;
    worst = std::max(worst, dt);
    t += dt;
  }
  r.finish(t);
  VCHECK(worst < 1.0);   // (the 2 s unit never ran on the CPU side)
  VCHECK(r.predicted_skips() >= 1);
}

VTEST(the_steady_policy_runs_from_the_first_launch_with_no_switch) {
  // Long decodes (docs/route-r27.md, "Long rows"): 0067 ran the gate on the gate's cheapest policy and switched to the steady one after it. Here the
  // first run explores and settles on cpu; the second runs cpu from its first launch to its last.
  Prog pg;
  pg.units = 12000;
  pg.cost = [](int p, uint64_t u) { return p == kCpu ? 30e-6 : p == kCard ? (u < 300 ? 20e-6 : 120e-6) : 50e-6; };
  Table2 tab;
  const Out first = run(tab, pg);
  VCHECK(first.plan.kind == Plan::Cold);
  VCHECK(tab[kKey].steady == kCpu);
  VCHECK(tab[kKey].p[kDefault].n == 0);   // (an exploring run prices no policy)
  const Out second = run(tab, pg);
  VCHECK(second.plan.kind == Plan::Steady && second.plan.policy == kCpu);
  VCHECK(second.per_policy[kCpu] == 12000);
  const Out third = run(tab, pg);   // default, a whole run, bounded by cpu's profile
  VCHECK(third.plan.kind == Plan::Trial && third.plan.policy == kDefault && third.plan.ref == kCpu && third.ended);
  const Out fourth = run(tab, pg);  // the card: cheaper in its first 300 units, four times dearer after: ended
  VCHECK(fourth.plan.kind == Plan::Trial && fourth.plan.policy == kCard && fourth.ended);
  run(tab, pg);                     // (the card's second trial)
  const Out o = run(tab, pg);
  VCHECK(o.plan.kind == Plan::Choice && o.plan.policy == kCpu && o.per_policy[kCpu] == 12000);
  // The driver is not started at load for a planned run of cpu (chosen, steady or a trial); it is for a first run and for any other policy.
  VCHECK(skips_prestart(o.plan) && skips_prestart(second.plan) && !skips_prestart(first.plan) && !skips_prestart(third.plan) && !skips_prestart(fourth.plan));
  Plan card = o.plan;
  card.policy = kCard;
  VCHECK(!skips_prestart(card));
}

VTEST(a_servers_idle_time_does_not_dilute_its_price) {
  // smollm2:latest's case (docs/route-r27.md): 693 against 695 us per unit, a tie, because the runner's idle time between requests was shared out
  // over its units. Two requests of 1500 units with 20 s idle between and after them; the card's units are 30% cheaper. Killed, never exits.
  Prog pg;
  pg.units = 3000;
  pg.cost = [](int p, uint64_t) { return p == kCard ? 0.7e-3 : 1e-3; };
  pg.idle = [](uint64_t u) { return u % 1500 == 1499 ? 20.0 : 0.0; };
  pg.exits = false;
  r27::Config rc = small();
  rc.gate_s = 1e9;
  Table2 tab;
  run(tab, pg, {}, rc);
  VCHECK(tab[kKey].p[kDefault].n == 1 && tab[kKey].p[kDefault].wall_n == 0 && tab[kKey].p[kDefault].ck > 0);
  const Out card = run(tab, pg, {}, rc);
  VCHECK(card.plan.policy == kCard && !card.ended);
  run(tab, pg, {}, rc);   // (the cpu trial)
  run(tab, pg, {}, rc);   // (the default once more)
  const Out o = run(tab, pg, {}, rc);
  VCHECK(o.plan.kind == Plan::Choice && o.plan.policy == kCard);
  // (with the idle time left in, the two prices are 20.0015 and 20.00105 s at the last checkpoint: inside the margin)
}

VTEST(a_program_of_library_calls_and_no_launches_is_priced_by_its_whole_run) {
  // The library proxies (docs/route-r27.md: under 128 launches, never priced): 400 calls, the host 60% cheaper per call, the card dearer to start.
  Prog pg;
  pg.lib_calls = 400;
  pg.cost = [](int p, uint64_t) { return p == kCpu ? 0.1e-3 : p == kCard ? 0.2e-3 : 0.25e-3; };
  pg.start[kDefault] = 0.07, pg.start[kCard] = 0.09, pg.start[kCpu] = 0.07;
  Table2 tab;
  std::vector<Out> o;
  for (int i = 0; i < 6; ++i) o.push_back(run(tab, pg));
  VCHECK(o[1].plan.policy == kCard && o[2].plan.policy == kCpu);
  VCHECK(o[5].plan.kind == Plan::Choice && o[5].plan.policy == kCpu);
  VCHECK(tab[kKey].p[kCpu].wall_n >= 1 && tab[kKey].p[kCpu].ck == 0);
  // ... and a trial of such a program is bounded by the reference's whole wall time: the host 100x dearer ends after the cap.
  Prog slow = pg;
  slow.cost = [](int p, uint64_t) { return p == kCpu ? 25e-3 : 0.25e-3; };
  Table2 t2;
  run(t2, slow);
  run(t2, slow);
  const Out cpu = run(t2, slow);
  VCHECK(cpu.plan.policy == kCpu && cpu.ended);
  VCHECK(cpu.wall < 2.5 * (0.07 + 0.1));   // (not 10 s)
}

VTEST(a_librarys_cell_is_fixed_after_a_fixed_number_of_calls_and_kept_in_the_record) {
  LibFix f;
  const uint32_t cell = lib_cell_id(1, 2, 30), other = lib_cell_id(0, 0, 20), slow = lib_cell_id(2, 1, 25);
  for (int i = 0; i < 15; ++i) {
    f.note(cell, 2, 2, 1e-10, 5e-10, 1.1, 16);
    VCHECK(f.pick(cell) == -1);   // (the measured rule still decides)
  }
  f.note(cell, 2, 2, 1e-10, 5e-10, 1.1, 16);
  VCHECK(f.pick(cell) == 1);
  for (int i = 0; i < 16; ++i) f.note(other, 2, 2, 5e-10, 1e-10, 1.1, 16);
  VCHECK(f.pick(other) == 0);
  // A cell the card was never probed for stays with the rule for four times as long (its bytes may be bought later), then it is the host's.
  for (int i = 0; i < 63; ++i) f.note(slow, 0, 2, 0, 1e-10, 1.1, 16);
  VCHECK(f.pick(slow) == -1);
  f.note(slow, 0, 2, 0, 1e-10, 1.1, 16);
  VCHECK(f.pick(slow) == 0);
  // Fixed is fixed: later samples do not move it.
  for (int i = 0; i < 100; ++i) f.note(cell, 3, 3, 9e-10, 1e-10, 1.1, 16);
  // Calls the rule sent to the card that left no card sample (the old way while the kernel warmed) never fix a cell on the host; the first card
  // sample then fixes it on the card.
  const uint32_t warming = lib_cell_id(1, 2, 21);
  for (int i = 0; i < 300; ++i) f.note(warming, 0, 0, 0, 0, 1.1, 16, /*rule_host=*/false);
  VCHECK(f.pick(warming) == -1);
  f.note(warming, 1, 0, 1e-10, 0, 1.1, 16, false);
  VCHECK(f.pick(warming) == 1);
  VCHECK(f.pick(cell) == 1);
  // The next run starts with the cells fixed.
  Record2 r;
  f.store(&r.cells);
  VCHECK(r.cells.size() == 4);
  LibFix g;
  g.load(r.cells);
  VCHECK(g.pick(cell) == 1 && g.pick(other) == 0 && g.pick(slow) == 0 && g.pick(lib_cell_id(3, 3, 3)) == -1);
  // A new shape takes the old way for a fixed number of calls.
  VCHECK(g.old_way(42, false, 1) && !g.old_way(42, false, 1) && !g.old_way(42, false, 1));   // (a fixed number: VGPU_HOST_GPU_ROUTE2_WARM_CALLS)
  VCHECK(!g.old_way(43, false, 0));
  VCHECK(g.old_way(44, false, 2) && g.old_way(44, false, 2) && !g.old_way(44, false, 2));
  // The default: a first run's calls take the old way while the warm runs (here it ends after 5 calls), and the number is the record's; later runs
  // send the same 5 the old way whether the warm ends after 2 calls or after 9.
  LibFix w1;
  int old = 0;
  for (int i = 0; i < 20; ++i) old += w1.old_way(7, /*seen=*/i >= 5, -1) ? 1 : 0;
  VCHECK(old == 5);
  std::map<uint64_t, uint32_t> shapes;
  w1.store_shapes(&shapes, 16);
  VCHECK(shapes.size() == 1 && shapes[7] == 5);
  for (int ends : {2, 5, 9}) {
    LibFix w2;
    w2.load_shapes(shapes);
    for (int i = 0; i < 20; ++i) VCHECK(w2.old_way(7, i >= ends, -1) == (i < 5));
    VCHECK(w2.old_way(8, false, -1) && !w2.old_way(8, true, -1));   // (a shape new to the record: as a first run)
    std::map<uint64_t, uint32_t> again = shapes;
    w2.store_shapes(&again, 16);
    VCHECK(again[7] == 5 && again[8] == 1);   // (the record's number stays; the new shape's is added)
  }
  {
    Table2 tw, back;
    tw[kKey].runs = 1;
    tw[kKey].shapes = shapes;
    VCHECK(parse_table2(format_table2(tw), &back) && back[kKey].shapes == shapes);
  }
}

VTEST(the_table_round_trips_and_a_corrupt_file_is_ignored_whole) {
  Table2 t;
  Record2& r = t[0xabcdef0123456789ull];
  r.runs = 5;
  r.steady = kCpu;
  r.choice = kCard;
  r.pred_cpu_s = 1.5;
  r.pred_base_s = 0.75;
  r.p[kCard].n = 2, r.p[kCard].wall_n = 2, r.p[kCard].wall_s = 4.25, r.p[kCard].units = 7000, r.p[kCard].busy_s = 1.5, r.p[kCard].ck = 3;
  r.p[kCard].prof[0] = 0.01, r.p[kCard].prof[1] = 0.02, r.p[kCard].prof[2] = 0.04;
  r.p[kCpu].aborted = 1;
  r.cells[lib_cell_id(1, 2, 30)].pick = 1;
  r.cells[lib_cell_id(0, 0, 20)].pick = 0;
  const std::string text = format_table2(t);
  Table2 u;
  VCHECK(parse_table2(text, &u));
  VCHECK(u.size() == 1);
  const Record2& q = u[0xabcdef0123456789ull];
  VCHECK(q.runs == 5 && q.steady == kCpu && q.choice == kCard && q.pred_cpu_s == 1.5 && q.pred_base_s == 0.75);
  VCHECK(q.p[kCard].n == 2 && q.p[kCard].wall_n == 2 && q.p[kCard].wall_s == 4.25 && q.p[kCard].units == 7000 && q.p[kCard].ck == 3 && q.p[kCard].prof[2] == 0.04);
  VCHECK(q.p[kCpu].aborted == 1 && q.p[kDefault].n == 0);
  VCHECK(q.cells.size() == 2 && q.cells.at(lib_cell_id(1, 2, 30)).pick == 1 && q.cells.at(lib_cell_id(0, 0, 20)).pick == 0);
  // Only the key's hash and numbers: every line is a letter, a hex key and numbers.
  for (char ch : text.substr(text.find('\n')))
    VCHECK(ch == '\n' || ch == ' ' || ch == '.' || ch == '-' || ch == '+' || ch == 'e' || ch == 'R' || ch == 'P' || ch == 'C' || (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f'));
  // Anything that is not what this version wrote: the whole file is ignored.
  for (const std::string& bad : {std::string("pantheonsim-route 2\n"), text + "not a record\n", text + "P 0000000000000001 1 1 1 1 1 1 0 0 0\n",   // (a price with no record)
                                 text + "C abcdef0123456789 5 7\n", text + "R 0000000000000002 1 9 0 0 0\n", text + "R 0000000000000002 1 0 0 nan 0\n",
                                 text + "R 0000000000000002 1 0 0 0 0 -1\nP 0000000000000002 0 1 1 1 9 1 0 0 2 0.5 0.25\n"}) {   // (a profile that goes back in time)
    Table2 v;
    VCHECK(!parse_table2(bad, &v));
    VCHECK(v.empty());
  }
}

VTEST(the_processes_start_is_field_22_after_the_command_name) {
  VCHECK(process_start_ticks("1234 (python3) S 1 1234 1234 0 -1 4194304 100 0 0 0 5 3 0 0 20 0 1 0 987654 1000 200 18446744073709551615") == 987654);
  VCHECK(process_start_ticks("77 (a b) c)) R 1 77 77 0 -1 0 0 0 0 0 0 0 0 0 20 0 1 0 4242 1 1") == 4242);   // (spaces and parentheses in the name)
  VCHECK(process_start_ticks("garbage") < 0);
  VCHECK(process_start_ticks("1 (x) S 1 2 3") < 0);
}

VTEST_MAIN

VTEST(a_refused_kernel_rules_the_card_out_in_the_run_and_in_the_record) {
  // Round 28 part M's case (an RTX PRO 6000, PyTorch's sm_120 kernels of class never): under the card policy every launch of a refused kernel pulls
  // the card's memory back and the next launch pushes it again: 0.15 s a unit here against 1 ms, a card trial of 750 s against 5 s.
  Prog pg;
  pg.units = 5000;
  pg.refused = [](uint64_t u) { return u % 10 == 7; };
  pg.cost = [](int p, uint64_t) { return p == kCard ? 150e-3 : p == kCpu ? 1.05e-3 : 1e-3; };
  r27::Config rc = small();
  Config2 c2;
  Table2 tab;
  // The first run: it explores (0067's windows), and no window of the card runs once the first refusal is seen (unit 7, inside the gate).
  const Out cold = run(tab, pg, c2, rc);
  VCHECK(cold.plan.kind == Plan::Cold && cold.refused && cold.per_policy[kCard] == 0 && cold.per_policy[r27::kMix] == 0);
  VCHECK(cold.wall < 5.5);
  VCHECK(tab[kKey].p[kCard].lost == kLostRefused);
  // Later runs: the card is never a trial, whatever else is.
  for (int i = 0; i < 6; ++i) {
    const Out o = run(tab, pg, c2, rc);
    VCHECK(o.plan.policy != kCard && o.per_policy[kCard] == 0 && o.wall < 5.5);
  }
  VCHECK(tab[kKey].p[kCard].n == 0 && tab[kKey].p[kCard].lost == kLostRefused);
  // A record made before the kernel was refused (the card priced and chosen), then the program meets a refused kernel: the run leaves the card at
  // that unit, one unit paid, and the card is out from then on.
  Prog ok = pg;
  ok.refused = nullptr;
  ok.cost = [](int p, uint64_t) { return p == kCard ? 0.5e-3 : 1e-3; };
  Table2 t2;
  for (int i = 0; i < 6; ++i) run(t2, ok, c2, rc);
  const Out chosen = run(t2, ok, c2, rc);
  VCHECK(chosen.plan.kind == Plan::Choice && chosen.plan.policy == kCard);
  const Out hit = run(t2, pg, c2, rc);
  VCHECK(hit.plan.policy == kCard && hit.ended && hit.ended_at <= 8 && hit.per_policy[kCard] <= 8 && hit.wall < 5.0 + 8 * 0.15 + 0.1);
  const Out after = run(t2, pg, c2, rc);
  VCHECK(after.plan.policy != kCard && after.per_policy[kCard] == 0);
  // VGPU_HOST_GPU_ROUTE2_RETRY=1 (the kernel is admitted now, e.g. by a later patch): the card may be tried again.
  {
    r27::Router router(rc);
    Session s(c2, &router, false);
    s.take(t2[kKey], true);
    Record2 r = t2[kKey];
    s.store(r, -1);
    VCHECK(r.p[kCard].lost == 0 && r.p[kCard].aborted == 0);
  }
  // The table keeps the mark.
  Table2 back;
  VCHECK(parse_table2(format_table2(tab), &back) && back[kKey].p[kCard].lost == kLostRefused);
}

VTEST(a_card_trial_that_moves_the_memory_at_every_unit_ends_at_its_bound_without_any_refusal_seen) {
  // The same cost with no refusal reported (a flip for another reason): the time bound alone. The trial is 150x dearer per unit: it ends within the
  // hard bound (25% of the reference's whole run) plus one unit, not after 750 s.
  Prog pg;
  pg.units = 5000;
  pg.cost = [](int p, uint64_t) { return p == kCard ? 150e-3 : 1e-3; };
  r27::Config rc = small();
  rc.gate_s = 1e9;
  Config2 c2;
  Table2 tab;
  run(tab, pg, c2, rc);
  const Out card = run(tab, pg, c2, rc);
  VCHECK(card.plan.kind == Plan::Trial && card.plan.policy == kCard && card.ended);
  VCHECK(card.wall < 5.0 * (1 + c2.trial_hard) + 5.0 + 0.5);
  VCHECK(tab[kKey].p[kCard].aborted == 1);
}

VTEST(the_calls_that_go_around_the_starting_driver_are_the_records_count_in_later_runs) {
  // Item 2: which library calls find the driver still starting is a matter of timing (0061's start_host / start_old), and they compute on another
  // path. A first run counts them; later runs send that many around the driver whatever its state.
  LibFix first;
  int around = 0;
  for (int i = 0; i < 100; ++i) around += first.divert(/*up=*/i >= 37) ? 1 : 0;
  VCHECK(!first.start_planned() && around == 37 && first.start_calls() == 37);
  for (int late : {20, 37, 60}) {   // (the driver up earlier, at the same call, later: the same 37 calls go around it)
    LibFix again;
    again.load({}, first.start_calls());
    VCHECK(again.start_planned());
    for (int i = 0; i < 100; ++i) VCHECK(again.divert(i >= late) == (i < 37));
    VCHECK(again.start_calls() == 37);
  }
  // The count is the record's from its first run on, and round trips.
  Table2 tab;
  Record2& r = tab[kKey];
  r.runs = 1;
  r.start_calls = 37;
  Table2 back;
  VCHECK(parse_table2(format_table2(tab), &back) && back[kKey].start_calls == 37);
  r.start_calls = -1;
  VCHECK(parse_table2(format_table2(tab), &back) && back[kKey].start_calls == -1);
}

VTEST(a_card_trial_whose_module_loads_alone_pass_the_reference_run_ends_there) {
  // Round 28 part M (RTX PRO 6000, bw-h1024 decode): the default's run is 3.0 s; the card's trial loaded modules for 14.2 s in its first 84
  // launches (a cold compile cache) and took 17.8 s. One-time loads are not "behind", but past the reference's whole run they end the trial: the
  // run goes back to the default. The driver keeps what it compiled, so the second trial's loads are short; it runs to its end and is priced.
  Prog pg;
  pg.units = 3000;
  pg.cost = [](int p, uint64_t) { return p == kCard ? 0.9e-3 : 1e-3; };
  pg.onetime = [](int p, uint64_t u) { return p == kCard && u < 84 ? 14.2 / 84 : 0.0; };
  r27::Config rc = small();
  rc.gate_s = 1e9;
  Config2 c2;
  Table2 tab;
  const Out cold = run(tab, pg, c2, rc);
  VCHECK(std::fabs(cold.wall - 3.0) < 1e-6);
  const Out card = run(tab, pg, c2, rc);
  VCHECK(card.plan.kind == Plan::Trial && card.plan.policy == kCard && card.ended);
  VCHECK(card.ended_at < 30 && card.wall < 3.0 + 3.0 + 14.2 / 84 + 0.1);   // (not 17 s: the reference's run, and loads of at most as much again)
  VCHECK(tab[kKey].p[kCard].aborted == 1 && tab[kKey].p[kCard].n == 0);
  Prog warm = pg;   // (the compile cache is warm now)
  warm.onetime = [](int p, uint64_t u) { return p == kCard && u < 84 ? 0.15 / 84 : 0.0; };
  Out o;
  int guard = 0;
  do o = run(tab, warm, c2, rc); while (!(o.plan.kind == Plan::Trial && o.plan.policy == kCard) && ++guard < 8);
  VCHECK(o.plan.policy == kCard && !o.ended && o.per_policy[kCard] == 3000);
  // Without the bound (0) the first trial runs to its end.
  Config2 off = c2;
  off.trial_onetime = 0;
  Table2 t2;
  run(t2, pg, off, rc);
  const Out whole = run(t2, pg, off, rc);
  VCHECK(whole.plan.policy == kCard && !whole.ended && whole.wall > 16.0);
}

VTEST(a_second_run_of_the_default_is_not_ended_by_the_bound) {
  // The default is dearer than the card in the first 2000 units and cheaper after them (4.6 s against 5 s in all), and its first run was priced on
  // cold caches (6 s in the record). Its second run is a trial against the card's profile; behind by 2 s at unit 2000 it would end at the bound,
  // and the program would stay on the card. The default's second run goes to its end, is priced, and is chosen.
  Prog pg;
  pg.units = 5000;
  pg.cost = [](int p, uint64_t u) { return p == kCpu ? 50e-3 : p == kCard ? 1e-3 : u < 2000 ? 2e-3 : 0.2e-3; };
  r27::Config rc = small();
  rc.gate_s = 1e9;
  Config2 c2;
  Table2 tab;
  const Out cold = run(tab, pg, c2, rc);
  VCHECK(std::fabs(cold.wall - 4.6) < 1e-6);
  tab[kKey].p[kDefault].wall_s = 6.0;   // (the first run on cold caches)
  Out o;
  int guard = 0;
  do o = run(tab, pg, c2, rc); while (!(o.plan.kind == Plan::Trial && o.plan.policy == kDefault) && ++guard < 8);
  VCHECK(o.plan.kind == Plan::Trial && o.plan.policy == kDefault && o.plan.ref == kCard);
  VCHECK(!o.ended && o.per_policy[kDefault] == 5000 && std::fabs(o.wall - 4.6) < 1e-6);
  VCHECK(tab[kKey].p[kDefault].aborted == 0 && tab[kKey].p[kDefault].n == 2 && std::fabs(tab[kKey].p[kDefault].wall_s - 4.6) < 1e-6);
  for (int i = 0; i < 4; ++i) o = run(tab, pg, c2, rc);
  VCHECK(o.plan.kind == Plan::Choice && o.plan.policy == kDefault);
}

VTEST(a_learned_choice_that_turns_dearer_than_the_default_goes_back_to_it_and_is_recorded) {
  // Round 28 part N: gemma4:e4b decoded at 14.5 tok/s on a trained table against 31.9 on a first run. Here the card is learned (half the default's
  // price), then the program changes under the same key (a longer decode, another prompt) and the card costs twice the default.
  Prog good;
  good.units = 5000;
  good.cost = [](int p, uint64_t) { return p == kCard ? 0.5e-3 : p == kCpu ? 1.2e-3 : 1e-3; };
  r27::Config rc = small();
  rc.gate_s = 1e9;
  Config2 c2;
  Table2 tab;
  for (int i = 0; i < 6; ++i) run(tab, good, c2, rc);
  const Out learned = run(tab, good, c2, rc);
  VCHECK(learned.plan.kind == Plan::Choice && learned.plan.policy == kCard && learned.plan.ref == kDefault && !learned.ended);
  VCHECK(std::fabs(learned.wall - 2.5) < 1e-6);
  Prog bad = good;
  bad.cost = [](int p, uint64_t) { return p == kCard ? 2e-3 : 1e-3; };
  // The choice is held to the default's profile: the run ends on the card within the bound and finishes as the default (not 10 s).
  const Out first = run(tab, bad, c2, rc);
  VCHECK(first.plan.kind == Plan::Choice && first.plan.policy == kCard && first.ended);
  VCHECK(first.wall < 5.0 * (1 + c2.trial_hard) + 0.1 && first.per_policy[kDefault] > 2500);
  VCHECK(tab[kKey].p[kCard].aborted == 1);
  // Once more (the card is given two), then the card is out and the default is the choice, with no reference to be held to.
  const Out second = run(tab, bad, c2, rc);
  VCHECK(second.plan.policy == kCard && second.ended && tab[kKey].p[kCard].aborted == 2);
  for (int i = 0; i < 3; ++i) {
    const Out o = run(tab, bad, c2, rc);
    VCHECK(o.plan.kind == Plan::Choice && o.plan.policy == kDefault && o.plan.ref == -1 && !o.ended && o.per_policy[kDefault] == 5000);
    VCHECK(std::fabs(o.wall - 5.0) < 1e-6);
  }
  // A choice that only drifts (10% dearer than it was, still well under the default) is kept, and its price follows.
  Table2 t2;
  for (int i = 0; i < 7; ++i) run(t2, good, c2, rc);
  Prog drift = good;
  drift.cost = [](int p, uint64_t) { return p == kCard ? 0.55e-3 : 1e-3; };
  const Out d = run(t2, drift, c2, rc);
  VCHECK(d.plan.policy == kCard && !d.ended && t2[kKey].p[kCard].aborted == 0);
}

VTEST(a_policy_that_halves_the_launches_of_a_program_that_is_mostly_its_start_is_chosen) {
  // Round 28 part M's moe-cublas row, as measured on the L4: the whole run 17.49 s under the default, 17.24 s under the card (1.4%: inside the 3%
  // margin), of which the launches are 0.254 s and 0.142 s. The card is chosen; and it is not un-chosen by the same rule.
  Record2 r;
  r.runs = 6;
  r.p[kDefault].n = r.p[kDefault].wall_n = 2;
  r.p[kDefault].wall_s = 17.487;
  r.p[kDefault].busy_s = 0.254;
  r.p[kCard].n = r.p[kCard].wall_n = 2;
  r.p[kCard].wall_s = 17.238;
  r.p[kCard].busy_s = 0.142;
  r.p[kCpu].n = r.p[kCpu].wall_n = 2;
  r.p[kCpu].wall_s = 17.428;
  r.p[kCpu].busy_s = 0.309;
  Config2 c;
  VCHECK(choose(r, c) == kCard);
  r.choice = kCard;
  VCHECK(choose(r, c) == kCard);
  // Priced once only: not yet (one run's start can differ by more than the saving).
  r.choice = -1;
  r.p[kCard].wall_n = 1;
  VCHECK(choose(r, c) == kDefault);
  r.p[kCard].wall_n = 2;
  // The same whole-run difference with the launches as dear as the default's is a difference in the start: the default stays (P2048 on the L4:
  // 4.659 s and 4.617 s, launches 3.139 s and 3.135 s).
  r.p[kCard].busy_s = 0.25;
  VCHECK(choose(r, c) == kDefault);
  Record2 p;
  p.p[kDefault].n = p.p[kDefault].wall_n = 2;
  p.p[kDefault].wall_s = 4.659;
  p.p[kDefault].busy_s = 3.139;
  p.p[kCard].n = p.p[kCard].wall_n = 2;
  p.p[kCard].wall_s = 4.617;
  p.p[kCard].busy_s = 3.135;
  VCHECK(choose(p, c) == kDefault);
  // A saving inside the runs' noise is none.
  r.p[kCard].busy_s = 0.142;
  r.p[kCard].wall_s = 17.45;
  VCHECK(choose(r, c) == kDefault);
}
