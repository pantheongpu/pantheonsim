// Round 30 part G (patch 0106, docs/router-r30.md): VGPU_HOST_GPU_ROUTE3_ASFIXED without a driver: the switch, the early looks for a late key, and the
// library calls of a route3 run with a record as under a fixed setting (LibFix::set_free; the record's counts and cells kept, not applied).
#include <cstdint>
#include <cstring>
#include <map>
#include <string>

#include "vgpu/host_gpu_r28_defaults.hpp"
#include "vgpu/host_gpu_r28_route2.hpp"
#include "vgpu/host_gpu_r29_ergo2.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu::r28route2;
namespace r30 = vgpu::hostgpu::r30router;
namespace r27 = vgpu::hostgpu::r27;

VTEST(the_switch_is_off_unless_it_is_1_and_its_parts_are_on_unless_0) {
  VCHECK(!r30::switch_on(nullptr) && !r30::switch_on("") && !r30::switch_on("0") && !r30::switch_on("on") && !r30::switch_on("11") && r30::switch_on("1"));
  VCHECK(r30::part_on(nullptr) && r30::part_on("") && r30::part_on("1") && !r30::part_on("0"));
}

// (round 30 fold, docs/fold-r30.md) route3 + ASFIXED is the default router: both read through r28_env, on when not set, off under
// VGPU_HOST_GPU_DEFAULTS=0, a set value wins either way; ASFIXED's parts on with it unless "0"; ERGO2 follows route3 as it is read (card policy).
VTEST(route3_and_asfixed_are_the_default_router) {
  static std::map<std::string, std::string> e;
  const auto get = [](const char* n) -> const char* { const auto it = e.find(n); return it == e.end() ? nullptr : it->second.c_str(); };
  const auto r3 = [&]() { return route3_switch_on(vgpu::hostgpu::r28_env_with("VGPU_HOST_GPU_ROUTE3", get)); };
  const auto af = [&]() { return r30::switch_on(vgpu::hostgpu::r28_env_with("VGPU_HOST_GPU_ROUTE3_ASFIXED", get)); };
  e = {};
  VCHECK(r3() && af());
  VCHECK(r30::part_on(get("VGPU_HOST_GPU_ROUTE3_ASFIXED_LIB")) && r30::part_on(get("VGPU_HOST_GPU_ROUTE3_ASFIXED_PROBE")) &&
         r30::part_on(get("VGPU_HOST_GPU_ROUTE3_ASFIXED_FIRST")));
  VCHECK(vgpu::hostgpu::r29ergo2_wanted(nullptr, nullptr, vgpu::hostgpu::r28_env_with("VGPU_HOST_GPU_ROUTE3", get), nullptr));
  e = {{"VGPU_HOST_GPU_DEFAULTS", "0"}};
  VCHECK(!r3() && !af());
  VCHECK(!vgpu::hostgpu::r29ergo2_wanted(nullptr, nullptr, vgpu::hostgpu::r28_env_with("VGPU_HOST_GPU_ROUTE3", get), nullptr));
  e = {{"VGPU_HOST_GPU_DEFAULTS", "0"}, {"VGPU_HOST_GPU_ROUTE3", "1"}, {"VGPU_HOST_GPU_ROUTE3_ASFIXED", "1"}};
  VCHECK(r3() && af());
  e = {{"VGPU_HOST_GPU_ROUTE3", "0"}};
  VCHECK(!r3() && af());   // (ASFIXED acts only with route3: the runtime reads it only then)
  e = {{"VGPU_HOST_GPU_ROUTE3_ASFIXED", "0"}};
  VCHECK(r3() && !af());
  e = {{"VGPU_HOST_GPU_ROUTE3_ASFIXED_LIB", "0"}};
  VCHECK(af() && !r30::part_on(get("VGPU_HOST_GPU_ROUTE3_ASFIXED_LIB")));
}

VTEST(the_late_key_is_looked_for_before_units_1_2_4_to_32) {
  int n = 0;
  for (uint64_t u = 0; u <= 200; ++u)
    if (r30::probe_unit(u)) {
      ++n;
      VCHECK(u == 1 || u == 2 || u == 4 || u == 8 || u == 16 || u == 32);
    }
  VCHECK(n == 6 && !r30::probe_unit(0) && !r30::probe_unit(64) && !r30::probe_unit(3));
}

VTEST(free_library_calls_ignore_the_records_counts_and_cells) {
  std::map<uint32_t, LibCell> cells;
  cells[7].pick = 1;
  std::map<uint64_t, uint32_t> shapes;
  shapes[0xabc] = 2;
  LibFix planned, free;
  planned.load(cells, 1);
  planned.load_shapes(shapes);
  free.load(cells, 1);
  free.load_shapes(shapes);
  free.set_free(true);
  // The cell: fixed on the card by the record (route2), the measured rule's under free.
  VCHECK(planned.pick(7) == 1 && free.pick(7) == -1);
  // The start: route2 sends the record's count around the driver whatever its state (and waits past it); free follows the driver.
  VCHECK(planned.start_planned() && !free.start_planned());
  VCHECK(planned.divert(true) && !free.divert(true));     // (call 1, the driver up: route2 still sends it around)
  VCHECK(!planned.divert(false) && free.divert(false));   // (call 2, the driver starting: route2 waits for it, past the count)
  // A new shape: route2 takes the old way for the record's 2 calls then goes to the library (a synchronous load if not warm); free takes the old way
  // until the library has run the shape.
  VCHECK(planned.old_way(0xabc, false, -1) && planned.old_way(0xabc, false, -1) && !planned.old_way(0xabc, false, -1));
  VCHECK(free.old_way(0xabc, false, -1) && free.old_way(0xabc, false, -1) && free.old_way(0xabc, false, -1) && !free.old_way(0xabc, true, -1));
  // What the run stores is the same either way (the record's cells, and its count).
  std::map<uint32_t, LibCell> out;
  free.store(&out);
  VCHECK(out.size() == 1 && out[7].pick == 1 && free.start_calls() == 1);
}

VTEST(a_session_frees_the_library_only_with_route3_and_the_switch) {
  r27::Config rc;
  rc.route2 = rc.route3 = true;
  r27::Router router(rc, r27::kDefault, -1);
  Config2 c;
  c.route3 = true;
  c.lib_free = true;
  VCHECK(Session(c, &router, false).lib.free());
  VCHECK(!Session(c, &router, true).lib.free());   // (a user's fixed policy: route2's library cells as before)
  Config2 r2 = c;
  r2.route3 = false;
  VCHECK(!Session(r2, &router, false).lib.free());
  Config2 off;
  off.route3 = true;
  VCHECK(!Session(off, &router, false).lib.free());
  // With a record the plan still applies; only the library is free.
  Record2 rec;
  rec.runs = 2;
  rec.start_calls = 3;
  rec.p[kDefault].n = 2, rec.p[kDefault].wall_n = 2, rec.p[kDefault].wall_s = 5, rec.p[kDefault].units = 1000, rec.p[kDefault].busy_s = 4.5;
  rec.p[kCard].aborted = 2;
  rec.p[kCpu].aborted = 1;
  Session s(c, &router, false);
  s.take(rec);
  VCHECK(s.applied() && !s.lib.start_planned());
}

VTEST(the_defaults_second_run_comes_only_within_again_ratio) {
  // A10G mini-B (docs/router-r30.md section 2): the default priced once at 1.33x the card; round 29 (skip_ratio 2) runs it once more, a whole run.
  const auto priced = [](Price& q, double wall, uint64_t units) {
    q.n = 1, q.wall_n = 1, q.wall_s = wall, q.units = units, q.busy_s = 0.9 * wall;
    q.ck = 1, q.prof[0] = 0.01;
  };
  Record2 r;
  r.runs = 4;
  priced(r.p[kDefault], 9.8, 60000);
  priced(r.p[kCard], 7.37, 60000);
  r.p[kCpu].n = 1, r.p[kCpu].wall_n = 1, r.p[kCpu].wall_s = 8.5, r.p[kCpu].units = 60000, r.p[kCpu].busy_s = 7.6, r.p[kCpu].ck = 1, r.p[kCpu].prof[0] = 0.01;
  Config2 r29;
  r29.route3 = true;
  Config2 r30 = r29;
  r30.again_ratio = r30.retry_ratio;
  Plan a = r3::plan3(r, r29), b = r3::plan3(r, r30);
  VCHECK(a.kind == Plan::Trial && a.policy == kDefault);
  VCHECK(b.kind == Plan::Choice && b.policy == kCard);
  // Within the ratio (1.05x) the default still gets its second run.
  r.p[kDefault].wall_s = 7.7;
  b = r3::plan3(r, r30);
  VCHECK(b.kind == Plan::Trial && b.policy == kDefault);
  // The default the best: the card's and the cpu's one lost run (1.3x) are not run again, the choice is the default.
  Record2 d = r;
  d.p[kDefault].wall_s = 6.0, d.p[kCard].wall_s = 7.8, d.p[kCpu].wall_s = 7.9;
  b = r3::plan3(d, r30);
  VCHECK(b.kind == Plan::Choice && b.policy == kDefault);
}

VTEST(the_first_choice_is_the_cheapest_and_a_later_one_keeps_the_margin) {
  // A10G mini-h2048 (docs/router-r30.md): by route3's whole run the card was 1.5% under the default, inside the 3% margin, and with no last
  // choice the default was kept for good. With first_cheapest the first choice is the card; a later choice still needs the margin to change.
  Record2 r;
  r.runs = 5;
  const auto priced = [](Price& q, double wall) { q.n = 2, q.wall_n = 2, q.wall_s = wall, q.units = 19786, q.busy_s = 3.9, q.ck = 1, q.prof[0] = 0.01; };
  priced(r.p[kDefault], 5.75);
  priced(r.p[kCard], 5.66);
  priced(r.p[kCpu], 5.77);
  Config2 r29;
  r29.route3 = true;
  r29.load_share = 0;   // (judged by the whole run here)
  Config2 r30 = r29;
  r30.first_cheapest = true;
  VCHECK(choose(r, r29) == kDefault);
  VCHECK(choose(r, r30) == kCard);
  r.choice = kCard;   // (chosen once: the default needs the margin to take it back, and the card the margin to leave a chosen default)
  r.p[kDefault].wall_s = 5.60;
  VCHECK(choose(r, r30) == kCard);
  r.choice = kDefault;
  r.p[kDefault].wall_s = 5.75;
  VCHECK(choose(r, r30) == kDefault);
}

VTEST(a_cold_score_from_few_units_leaves_the_policy_to_a_trial) {
  // (round 30 fold, docs/fold-r30.md section 4.3) A10G mini-B, series dflt2: the cold run stayed on the default policy and its exploration scored the
  // card 3.693 from 54 card launches; the default and the cpu were then priced (9.6 s; the cpu 10.0 s, twice) and rule 3 never tried the card.
  VCHECK(r30::cold_min_units(nullptr) == r30::kColdMinUnits && r30::cold_min_units("") == r30::kColdMinUnits);
  VCHECK(r30::cold_min_units("0") == 0 && r30::cold_min_units("64") == 64 && r30::cold_min_units("x") == r30::kColdMinUnits);
  VCHECK(r30::trusted_cold_score(3.693, 54, 500) == 0.0);       // the card's: unknown
  VCHECK(r30::trusted_cold_score(1.094, 766, 500) == 1.094);    // the cpu's: kept
  VCHECK(r30::trusted_cold_score(3.693, 54, 0) == 3.693);       // the bound off: as before the fold
  Record2 r;
  r.runs = 4;
  r.cold_wall_s = 9.468, r.cold_busy_s = 7.664, r.cold_units = 62438, r.cold_inc = kDefault, r.cold_elig = 0;
  r.steady = kDefault;
  const auto priced = [](Price& q, uint32_t n, double wall) { q.n = n, q.wall_n = n, q.wall_s = wall, q.units = 62438, q.busy_s = 0.8 * wall; };
  priced(r.p[kDefault], 2, 9.6);
  priced(r.p[kCpu], 2, 10.0);
  Config2 c;
  c.route3 = true;
  c.again_ratio = c.retry_ratio;
  c.first_cheapest = true;
  c.load_share = 0;
  // The score as the cold run measured it: the card is predicted out (3.693 > skip_ratio 2) and the default is kept for good.
  r.cold_score[kDefault] = 1.0, r.cold_score[kCard] = 3.693, r.cold_score[kCpu] = 1.094;
  Plan a = r3::plan3(r, c);
  VCHECK(a.kind == Plan::Choice && a.policy == kDefault);
  // The score as the fold records it (54 card units under the bound of 500): unknown, so the card gets its one whole-run trial against the default.
  for (int p = 0; p < kPure; ++p) r.cold_score[p] = r30::trusted_cold_score(r.cold_score[p], p == kCard ? 54 : p == kCpu ? 766 : 61618, r30::kColdMinUnits);
  VCHECK(r.cold_score[kCard] == 0.0 && r.cold_score[kCpu] == 1.094);
  Plan b = r3::plan3(r, c);
  VCHECK(b.kind == Plan::Trial && b.policy == kCard && b.ref == kDefault);
  // A card score from enough units still rules the card out, as before.
  r.cold_score[kCard] = r30::trusted_cold_score(3.693, 30018, r30::kColdMinUnits);
  VCHECK(r3::plan3(r, c).kind == Plan::Choice);
}

VTEST_MAIN
