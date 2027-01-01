// Round 29 part C (patch 0093, docs/thin-r29.md): what VGPU_HOST_GPU_THIN decides without a driver or a card: the switch, when a copy may be queued on
// the card, which chunks allow it, and how the written chunks change. The path itself is tested with the stand-in driver
// (nvidia/tests/e2e/run_host_gpu_stub.sh, step 93).
#include <cstdint>
#include <vector>

#include "vgpu/host_gpu_r29_thin.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;
using namespace vgpu::hostgpu::r29thin;

VTEST(the_switch_is_off_unless_exactly_one) {
  VCHECK(!switch_on(nullptr));
  VCHECK(!switch_on(""));
  VCHECK(!switch_on("0"));
  VCHECK(!switch_on("on"));
  VCHECK(!switch_on("10"));
  VCHECK(switch_on("1"));
}

namespace {
Ask all_set() {
  Ask a;
  a.on = a.turbo = a.resident = true;
  a.len = 4;
  return a;
}
}  // namespace

VTEST(wanted_only_in_turbo_with_the_card_resident_and_nothing_pending) {
  VCHECK(wanted(all_set()));
  Ask a = all_set(); a.on = false; VCHECK(!wanted(a));
  a = all_set(); a.turbo = false; VCHECK(!wanted(a));
  a = all_set(); a.resident = false; VCHECK(!wanted(a));
  a = all_set(); a.verify = true; VCHECK(!wanted(a));
  a = all_set(); a.dead = true; VCHECK(!wanted(a));
  a = all_set(); a.sample_copy = true; VCHECK(!wanted(a));
  a = all_set(); a.lazy = true; VCHECK(!wanted(a));
  a = all_set(); a.len = 0; VCHECK(!wanted(a));
}

VTEST(the_card_must_hold_every_chunk) {
  std::vector<Where> w = {Where::Card, Where::Both, Where::Host, Where::Card};
  auto at = [&](uint64_t c) { return w[c]; };
  VCHECK(card_holds(0, 1, w.size(), at));
  VCHECK(card_holds(3, 3, w.size(), at));
  VCHECK(!card_holds(1, 2, w.size(), at));
  VCHECK(!card_holds(2, 2, w.size(), at));
  VCHECK(!card_holds(0, 3, w.size(), at));
  VCHECK(!card_holds(3, 4, w.size(), at));   // (past the allocation's chunks)
  VCHECK(!card_holds(2, 1, w.size(), at));   // (an empty span)
}

VTEST(inside_the_allocation) {
  VCHECK(inside(1000, 100, 1000, 100));
  VCHECK(inside(1000, 100, 1050, 50));
  VCHECK(!inside(1000, 100, 1050, 51));
  VCHECK(!inside(1000, 100, 999, 2));
  VCHECK(!inside(1000, 100, 1100, 1));
  VCHECK(!inside(1000, 100, 1000, 0));
  VCHECK(!inside(1000, 100, 1001, ~0ull));   // (no wrap-around)
}

VTEST(written_chunks_become_the_cards_alone) {
  std::vector<Where> w = {Where::Both, Where::Card, Where::Both, Where::Both};
  auto at = [&](uint64_t c) { return w[c]; };
  auto set = [&](uint64_t c, Where x) { w[c] = x; };
  VCHECK_EQ(mark_written(0, 2, at, set), 2u);
  VCHECK(w[0] == Where::Card && w[1] == Where::Card && w[2] == Where::Card);
  VCHECK(w[3] == Where::Both);   // (outside the span: unchanged)
  VCHECK_EQ(mark_written(0, 2, at, set), 0u);
}

VTEST_MAIN
