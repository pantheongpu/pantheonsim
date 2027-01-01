// Round 37 part I (patch 0211, docs/coldrun-r37.md): a run that the engine ended with an error is not a price (Session::watch_stops, store). No driver, no card.
#include <atomic>
#include <cstdint>
#include <string>

#include "vgpu/host_gpu_r28_route2.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu::r28route2;
namespace r27 = vgpu::hostgpu::r27;

namespace {

constexpr uint64_t kKey = 0x1234567;
enum Stop { kNone, kMemory, kFault };

struct Out {
  Plan plan;
  bool stopped = false;
};

// A run of `units` units, 1 ms each, stopped by `what` during unit `at`; the runtime's saves at the checkpoints and at the exit.
Out run(Table2& tab, uint64_t units, Stop what = kNone, uint64_t at = 0, bool memory_back = false) {
  std::atomic<uint64_t> memory{3}, faults{5};   // (what happened before the session is not its run's)
  r27::Config rc;
  rc.gate_units = 1 << 30;
  rc.route2 = rc.route3 = true;
  Config2 c;
  c.route3 = true;
  r27::Router router(rc);
  Session s(c, &router, false);
  s.watch_stops(&memory, &faults);
  if (tab.count(kKey)) s.take(tab[kKey], false, memory_back);
  Out o;
  o.plan = s.the_plan();
  const auto save = [&](double wall) {
    s.set_cold_info(true, nullptr, kDefault);
    s.see_stops();
    if (s.stopped_by_memory()) s.set_shortage(40ull << 30, 77, true);
    s.store(tab[kKey], wall);
    if (tab[kKey].runs == 0) tab.erase(kKey);
  };
  double t = 0;
  for (uint64_t u = 1; u <= units; ++u) {
    router.begin(0x1000193ull, t, false, true, 0);
    s.unit(t, s.wants_cpu(t) ? t : -1, 0, 0, t, 0);
    if (s.take_checkpoint()) save(-1);
    if (u == at && what != kNone) ++(what == kMemory ? memory : faults);
    t += 1e-3;
  }
  router.finish(t);
  save(t);
  o.stopped = s.stopped();
  return o;
}

}  // namespace

VTEST(memory_sets_the_policy_and_the_cpu_aside_and_the_card_is_next) {
  Table2 t;
  VCHECK(run(t, 535, kMemory, 535).stopped);
  const Record2& r = t[kKey];
  VCHECK(r.runs == 1 && r.cold_wall_s == 0 && r.cold_ck == 0 && r.p[kDefault].n == 0);
  VCHECK(r.p[kDefault].lost == kLostMemory && r.p[kCpu].lost == kLostMemory && r.p[kCard].lost == 0);
  Table2 back;
  VCHECK(parse_table2(format_table2(t, true), &back, true) && back[kKey].p[kDefault].lost == kLostMemory);
  VCHECK(back[kKey].mem_got == 40ull << 30 && back[kKey].mem_settings == 77 && back[kKey].mem_limited == 1);
  for (int i = 0; i < 4; ++i) {   // (the card's runs, and none of another policy between them)
    const Out o = run(t, 5000);
    VCHECK(o.plan.policy == kCard && !o.stopped);
  }
  VCHECK(t[kKey].p[kCard].n == 4 && t[kKey].p[kDefault].n == 0);
}

VTEST(memory_under_every_policy_starts_over) {
  Table2 t;
  run(t, 535, kMemory, 535);
  const Out o = run(t, 535, kMemory, 535);
  VCHECK(o.plan.policy == kCard && o.stopped);
  for (int p = 0; p < kPure; ++p) VCHECK(t[kKey].p[p].lost == 0 && t[kKey].p[p].n == 0);
}

VTEST(the_mark_goes_when_the_memory_is_back) {
  Table2 t;
  run(t, 535, kMemory, 535);
  run(t, 5000);   // (the card)
  VCHECK(memory_marks(t[kKey]));
  run(t, 5000, kNone, 0, true);
  VCHECK(!memory_marks(t[kKey]));
  VCHECK(format_table2(t, true).find("M ") == std::string::npos);
  for (int i = 0; i < 3; ++i) run(t, 5000);
  VCHECK(t[kKey].p[kCpu].n >= 1);   // (tried and priced like any other)
}

VTEST(a_retry_that_runs_out_again_is_marked_again) {
  Table2 t;
  run(t, 535, kMemory, 535);
  run(t, 5000);
  run(t, 5000);
  VCHECK(run(t, 535, kMemory, 535, true).plan.policy == kCpu);
  VCHECK(t[kKey].p[kCpu].lost == kLostMemory && t[kKey].p[kCard].n == 2);
  VCHECK(run(t, 5000).plan.policy == kCard);
}

VTEST(marks_and_a_card_ruled_out_leave_the_default) {
  Table2 t;
  run(t, 535, kMemory, 535);
  t[kKey].p[kCard].lost = kLostRefused;
  const Out o = run(t, 5000);
  VCHECK(o.plan.policy == kDefault);
  VCHECK(!memory_marks(t[kKey]) && t[kKey].p[kDefault].n == 1);
  Table2 u;   // (its trials ended)
  run(u, 535, kMemory, 535);
  u[kKey].p[kCard].aborted = 2;
  VCHECK(run(u, 5000).plan.policy == kDefault && u[kKey].p[kDefault].n == 1);
}

VTEST(a_policy_that_ran_whole_before_is_not_set_aside) {
  Table2 t;
  for (int i = 0; i < 6; ++i) run(t, 5000);
  const Record2 before = t[kKey];
  const Out o = run(t, 3000, kMemory, 3000);
  VCHECK(o.stopped && o.plan.kind != Plan::Cold);
  const Record2& r = t[kKey];
  VCHECK(r.runs == before.runs && r.choice == before.choice);
  for (int p = 0; p < kPure; ++p) VCHECK(r.p[p].n == before.p[p].n && r.p[p].wall_s == before.p[p].wall_s && r.p[p].lost == before.p[p].lost);
}

VTEST(a_fault_leaves_nothing) {
  Table2 t;
  VCHECK(run(t, 1000, kFault, 1000).stopped);
  VCHECK(!t.count(kKey));
  run(t, 5000);
  const std::string before = format_table2(t, true);
  VCHECK(run(t, 1000, kFault, 1000).stopped);
  VCHECK(format_table2(t, true) == before);
}

VTEST(a_program_that_goes_on_is_priced_as_ever) {
  Table2 a, b;
  run(a, 5000);
  VCHECK(!run(b, 5000, kMemory, 100).stopped);   // (its saves at the checkpoints up to 200 had set the default aside)
  VCHECK(format_table2(a, true) == format_table2(b, true));
}

VTEST(a_short_run_without_an_error_is_a_price) {   // (other arguments, less work: not the engine's doing)
  Table2 t;
  for (int i = 0; i < 3; ++i) run(t, 5000);
  const uint32_t runs = t[kKey].runs;
  VCHECK(!run(t, 100).stopped);
  VCHECK(t[kKey].runs == runs + 1);
}

VTEST_MAIN
