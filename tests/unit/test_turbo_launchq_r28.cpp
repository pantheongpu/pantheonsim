// Round 28 part O (patch 0071, docs/launchq-r28.md): what the launch path decides to cut its fixed cost: when the marks after a launch on the card are made
// on the noted allocations alone (and that Residency's count of changed objects catches a change the list missed), when the byte sums are skipped, when a
// held cuBLAS product is queued, and when a run that never used the driver makes its program a candidate for no prestart. No driver, no card (the launch
// path itself: nvidia/tests/e2e/run_host_gpu_multi_stub.sh steps 14 and 15, stand-in driver).
#include <cstdint>
#include <vector>

#include "vgpu/host_gpu.hpp"
#include "vgpu/host_gpu_r28_launchq.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

VTEST(the_switch_is_off_unless_set) {
  VCHECK(!r28q::switch_on(nullptr, false));
  VCHECK(!r28q::switch_on("", false));
  VCHECK(r28q::switch_on(nullptr, true));
  VCHECK(!r28q::switch_on("0", true));
  VCHECK(r28q::switch_on("1", false));
  VCHECK(r28q::switch_on("00", false));   // only "0" is off
}

static r28q::MarkState good() {
  r28q::MarkState m;
  m.on = m.based = m.list_ok = true;
  m.noted_entries_epoch = m.entries_epoch = 9;
  m.changed_objects = m.listed_changed = 3;
  return m;
}

VTEST(marks_are_made_from_the_list_only_when_it_is_complete) {
  VCHECK(r28q::marks_listed(good()));
  r28q::MarkState m = good();
  m.on = false;
  VCHECK(!r28q::marks_listed(m));
  m = good();
  m.based = false;   // no mark was made yet
  VCHECK(!r28q::marks_listed(m));
  m = good();
  m.list_ok = false;   // the list was dropped (too long)
  VCHECK(!r28q::marks_listed(m));
  m = good();
  m.entries_epoch = 10;   // an entry came or went
  VCHECK(!r28q::marks_listed(m));
  m = good();
  m.changed_objects = 4;   // a Residency changed that the list does not name
  VCHECK(!r28q::marks_listed(m));
  m = good();
  m.listed_changed = 2;
  VCHECK(!r28q::marks_listed(m));
  m = good();
  m.several_runtimes = true;   // the count is the process's
  VCHECK(!r28q::marks_listed(m));
  m = good();
  m.verify = true;
  VCHECK(!r28q::marks_listed(m));
  m = good();
  m.changed_objects = m.listed_changed = 0;   // nothing changed: nothing to mark
  VCHECK(r28q::marks_listed(m));
}

VTEST(residency_counts_the_objects_that_changed_since_the_mark) {
  Residency a(4), b(4), c(1);
  a.card_launched();
  b.card_launched();
  c.card_launched();
  Residency::rebase();
  const uint64_t base = Residency::base();
  VCHECK(Residency::changed_objects() == 0);
  VCHECK(a.stamp() <= base && b.stamp() <= base && c.stamp() <= base);
  (void)a.sim_read(1, 2);   // the gate pulled two chunks: one object changed, however many chunks
  VCHECK(Residency::changed_objects() == 1);
  VCHECK(a.stamp() > base && b.stamp() <= base);
  (void)a.sim_write(0, 0, true);
  VCHECK(Residency::changed_objects() == 1);
  b.card_launched();   // nothing to change: not counted
  VCHECK(Residency::changed_objects() == 1 && b.stamp() <= base);
  (void)b.sim_read(3, 3);
  VCHECK(Residency::changed_objects() == 2);
  (void)c.sim_read(0, 0);
  VCHECK(Residency::changed_objects() == 3);
  // A list that names a and b only is one short of the count: the full pass.
  r28q::MarkState m = good();
  m.changed_objects = Residency::changed_objects();
  m.listed_changed = (a.stamp() > base) + (b.stamp() > base);
  VCHECK(!r28q::marks_listed(m));
  m.listed_changed += c.stamp() > base;
  VCHECK(r28q::marks_listed(m));
  // After the marks, a new count.
  a.card_launched();
  b.card_launched();
  c.card_launched();
  Residency::rebase();
  VCHECK(Residency::changed_objects() == 0 && a.stamp() <= Residency::base());
  VCHECK(a.count(Where::Card) == 4 && b.count(Where::Card) == 4 && c.count(Where::Card) == 1);
}

VTEST(a_fresh_residency_assigned_over_one_is_a_change) {
  Residency a(4);
  a.card_launched();
  Residency::rebase();
  a = Residency(a.chunks());   // (a free, or a verify run: dropped, every chunk the simulator's)
  VCHECK(a.stamp() > Residency::base());
  VCHECK(Residency::changed_objects() == 1);
  // ... and over one that had changed already the count is one more than the changed allocations: never fewer, so the list is not trusted by mistake.
  Residency b(4);
  b.card_launched();
  Residency::rebase();
  (void)b.sim_read(0, 0);
  b = Residency(b.chunks());
  VCHECK(Residency::changed_objects() == 2);
  VCHECK(b.stamp() > Residency::base());
}

VTEST(the_sums_are_skipped_only_when_nothing_reads_them) {
  VCHECK(r28q::sums_unused(true, true, false, false, false));
  VCHECK(!r28q::sums_unused(false, true, false, false, false));
  VCHECK(!r28q::sums_unused(true, false, false, false, false));   // the size rules' own estimate reads them
  VCHECK(!r28q::sums_unused(true, true, true, false, false));     // the policy's cost test and the rent rules read them
  VCHECK(!r28q::sums_unused(true, true, false, true, false));     // a verify run
  VCHECK(!r28q::sums_unused(true, true, false, false, true));     // the log prints them
}

VTEST(a_held_product_is_queued_as_a_launch_is) {
  VCHECK(r28q::product_queued(true, true, false, false));
  VCHECK(!r28q::product_queued(false, true, false, false));
  VCHECK(!r28q::product_queued(true, false, false, false));   // VGPU_HOST_GPU_BATCH=0
  VCHECK(!r28q::product_queued(true, true, true, false));     // a verify run reads the card straight after
  VCHECK(!r28q::product_queued(true, true, false, true));
  VCHECK(r28q::product_settles_first(false, false));          // off: as before
  VCHECK(!r28q::product_settles_first(true, false));
  VCHECK(r28q::product_settles_first(true, true));            // a write map is due: read first
}

VTEST(a_run_that_never_used_the_driver_makes_a_candidate) {
  VCHECK(r28q::never_used_candidate(true, false, true, false, false));
  VCHECK(!r28q::never_used_candidate(false, false, true, false, false));
  VCHECK(!r28q::never_used_candidate(true, true, true, false, false));    // a held run has its own verdict (tiny or long)
  VCHECK(!r28q::never_used_candidate(true, false, false, false, false));  // a verdict stands
  VCHECK(!r28q::never_used_candidate(true, false, true, true, false));    // something waited for the driver: it was used
  VCHECK(!r28q::never_used_candidate(true, false, true, false, true));
}

// (round 37 part C, patch 0198) A run planned on the CPU says "short" only by its own work: silu's 1,432 launches do, mini-h2048's seconds and a program of library calls do not.
VTEST(a_run_planned_on_the_cpu_is_short_by_its_own_work_only) {
  VCHECK(r28q::planned_cpu_short(0.01, 0, 0.125));
  VCHECK(!r28q::planned_cpu_short(3.6, 0, 0.125));
  VCHECK(!r28q::planned_cpu_short(0.125, 0, 0.125));
  VCHECK(!r28q::planned_cpu_short(0, 0.27, 0.125));    // m @ m, 200 times: no simulator time, so a hold would never end
  VCHECK(!r28q::planned_cpu_short(0.001, 0.27, 0.125));
  VCHECK(!r28q::planned_cpu_short(0, 0, 0.125));
}

// (round 37 part C, patch 0198) A held run that made library calls on the host is long when they and the simulator took the bound; without them the verdict is as before.
VTEST(a_held_run_counts_its_library_calls) {
  VCHECK(r28q::held_is_long(0, 0.16, 0.125));
  VCHECK(r28q::held_is_long(0.1, 0.03, 0.125));
  VCHECK(!r28q::held_is_long(0, 0.02, 0.125));   // (a few calls: cheaper than the driver's start)
  VCHECK(!r28q::held_is_long(0.2, 0, 0.125));    // (history::update's own case)
}

VTEST_MAIN
