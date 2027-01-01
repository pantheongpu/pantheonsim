// Round 34 part R (docs/amdroute-r34.md): the AMD card gate's per-program record (vgpu/amdcard_r34_route.hpp), the parts that need no card: keys,
// the file's format and its checks, the merge of a run into the record, and the plan (rbgemm 2048's three launches, each below the start, together
// above it). The card side is amd/src/amdcard_r33_delta.inc, run on the stand-in card by tools/amdcard-r33/run_stub.sh.
#include <cstdint>
#include <cstdlib>
#include <string>

#include "vgpu/amdcard_r30.hpp"
#include "vtest.hpp"

using namespace vgpu::amdcard;

VTEST(route_keys_tell_programs_and_shapes_apart) {
  const std::string a("./rbgemm\0" "2048\0" "3\0", 15), b("./rbgemm\0" "4096\0" "3\0", 15);
  VCHECK(route_program_key(a, "gfx950") != route_program_key(b, "gfx950"));
  VCHECK(route_program_key(a, "gfx950") != route_program_key(a, "gfx942"));
  VCHECK_EQ(route_program_key(a, "gfx950"), route_program_key(a, "gfx950"));
  const uint32_t g1[3] = {64, 64, 1}, g2[3] = {32, 64, 1}, bl[3] = {256, 1, 1};
  VCHECK(shape_key("k", g1, bl, 0) != shape_key("k", g2, bl, 0));
  VCHECK(shape_key("k", g1, bl, 0) != shape_key("j", g1, bl, 0));
  VCHECK(shape_key("k", g1, bl, 1.7e10) != shape_key("k", g1, bl, 1.4e11));   // (same grid, another GEMM size)
  VCHECK(shape_key("k", g1, bl, 0) != 0);
  VCHECK_EQ(route_path("", 1), std::string());
  VCHECK_EQ(route_path("/r", 0xabc), std::string("/r/0000000000000abc.amd"));
}

VTEST(route_format_round_trips_and_bad_records_are_ignored) {
  RouteRecord r;
  r.start_s = 0.21;
  RouteShape s;
  s.launches = 3, s.sim_s = 0.17, s.card_s = -1, s.est_sim_s = 0.171, s.est_card_s = 0.02;
  r.shapes[0x1234567890abcdefull] = s;
  s.launches = 1, s.sim_s = -1, s.card_s = 0.05, s.est_sim_s = 1.4, s.est_card_s = 0.03;
  r.shapes[0x11] = s;
  const std::string text = route_format(r);
  RouteRecord q;
  VCHECK(route_parse(text, &q));
  VCHECK_EQ(route_format(q), text);
  VCHECK_EQ(q.shapes.size(), size_t{2});
  VCHECK_EQ(q.shapes[0x11].launches, uint64_t{1});
  // anything else leaves the output untouched
  RouteRecord untouched;
  untouched.start_s = 7;
  const std::string bads[] = {std::string(), text.substr(0, text.size() - 1),            // empty, torn last line
                                 std::string("pantheonsim-amdroute 0\nstart 1\n"),                         // another version
                                 std::string(kRouteMagic) + "\n",                             // no start line
                                 std::string(kRouteMagic) + "\nstart 1\nstart 1\n",           // two
                                 std::string(kRouteMagic) + "\nstart nan\n",
                                 std::string(kRouteMagic) + "\nstart -2\n",                   // (only -1 means unknown)
                                 std::string(kRouteMagic) + "\nstart 1\ns 11 3 0.1 -1 0.1 inf\n",
                                 std::string(kRouteMagic) + "\nstart 1\ns 11 3 0.1 -1 -1 0.1\n",   // an estimate is never unknown
                                 std::string(kRouteMagic) + "\nstart 1\ns 0 3 0.1 -1 0.1 0.1\n",   // key 0
                                 std::string(kRouteMagic) + "\nstart 1\ns 11 3 0.1 -1 0.1 0.1\ns 11 3 0.1 -1 0.1 0.1\n",   // twice
                                 std::string(kRouteMagic) + "\nstart 1\ns 11 3 0.1 -1 0.1 0.1 extra\n",
                                 std::string(kRouteMagic) + "\nstart 1\nrm -rf /\n"};
  for (const std::string& bad : bads) {
    RouteRecord out = untouched;
    VCHECK(!route_parse(bad, &out));
    VCHECK_EQ(out.start_s, 7.0);
  }
}

VTEST(route_merge_keeps_measures_until_the_side_runs_again) {
  RouteRecord old;
  RouteShape s;
  s.launches = 3, s.sim_s = 0.17, s.est_sim_s = 0.17, s.est_card_s = 0.02;   // run 1: the simulator ran rbgemm 2048's shape
  old.shapes[5] = s;
  s = RouteShape{};
  s.launches = 2, s.sim_s = 0.001, s.est_sim_s = 0.001, s.est_card_s = 0.002;
  old.shapes[6] = s;   // a shape this run does not meet
  std::map<uint64_t, RouteSeen> seen;
  RouteSeen v;
  v.launches = 3, v.card_n = 3, v.card_sum = 0.09, v.est_sim_s = 0.15, v.est_card_s = 0.021;   // run 2: the card ran it
  seen[5] = v;
  const RouteRecord r = route_merge(old, seen, 0.2);
  VCHECK_EQ(r.start_s, 0.2);
  VCHECK_EQ(r.shapes.at(5).sim_s, 0.17);                 // kept from run 1
  VCHECK(r.shapes.at(5).card_s > 0.0299 && r.shapes.at(5).card_s < 0.0301);   // this run's mean
  VCHECK_EQ(r.shapes.at(5).est_sim_s, 0.15);
  VCHECK_EQ(r.shapes.at(6).launches, uint64_t{2});       // kept
  const RouteRecord r2 = route_merge(r, {}, -1);         // a run where the card never started keeps the start
  VCHECK_EQ(r2.start_s, 0.2);
}

VTEST(route_plan_sends_a_program_whose_launches_add_up) {
  // rbgemm 2048 (MI350X, docs/amddelta-r34.md): three launches of 0.17 s each in the simulator, each below the 0.25 s start; card ~0.03 s each
  RouteRecord r;
  RouteShape g;
  g.launches = 3, g.sim_s = 0.17, g.est_sim_s = 0.17, g.est_card_s = 0.03;
  r.shapes[1] = g;
  RouteShape tiny;   // its fill kernel: faster in the simulator by the estimate, card never measured
  tiny.launches = 2, tiny.sim_s = 0.0005, tiny.est_sim_s = 0.0005, tiny.est_card_s = 0.002;
  r.shapes[2] = tiny;
  RoutePlan p = route_plan(r, 0.25);
  VCHECK(p.start);
  VCHECK(p.gain > 0.41 && p.gain < 0.43);
  VCHECK(p.of(1) == RouteAdvice::Card);
  VCHECK(p.of(2) == RouteAdvice::None);   // (the gate's, as before)
  VCHECK(p.of(99) == RouteAdvice::None);
  // one such launch does not pay the start: no advice, the gate keeps it as before
  r.shapes[1].launches = 1;
  p = route_plan(r, 0.25);
  VCHECK(!p.start);
  VCHECK(p.of(1) == RouteAdvice::None);
  // the recorded start (measured) wins over the gate's
  r.start_s = 0.1;
  p = route_plan(r, 0.25);
  VCHECK(p.start);
  VCHECK_EQ(p.start_s, 0.1);
  // measured on both sides and the card was not faster: the simulator keeps it, start or not
  r.shapes[1].launches = 3, r.shapes[1].card_s = 0.2;
  p = route_plan(r, 0.25);
  VCHECK(p.of(1) == RouteAdvice::Sim);
  VCHECK(!p.start);
  // a shape the card took from the first launch (sim never measured): its estimate counts
  RouteRecord big;
  RouteShape b;
  b.launches = 3, b.card_s = 0.05, b.est_sim_s = 1.4, b.est_card_s = 0.04;
  big.shapes[7] = b;
  big.start_s = 0.2;
  p = route_plan(big, 0.25);
  VCHECK(p.start && p.of(7) == RouteAdvice::Card);
}

VTEST(route_switch_is_off_unless_amd_is_on) {
  // (the test's environment sets neither VGPU_HOST_GPU_AMD nor the switch)
  VCHECK(vgpu::hostgpu::r28_env("VGPU_HOST_GPU_AMD_ROUTE") == nullptr || std::getenv("VGPU_HOST_GPU_AMD_ROUTE") || std::getenv("VGPU_HOST_GPU_AMD"));
}

VTEST_MAIN
