// Round 28 part AD (patch 0086, docs/ergocard-r28.md): vgpu/host_gpu_r28_ergocard.hpp without a driver.
//   - the switch, and that it is engaged only with the card-first admission on and the mode alive;
//   - round 18's order switches keep a launch only when not engaged;
//   - a card operation with the memory left where it is reads the true bytes: a model of the two memories (per chunk the simulator's bytes, the
//     card's bytes, who holds the truth, the keep mark), random states and random operand spans, the bytes the card's kernel reads after the
//     push compared with one plain memory, for the old path (everything made the simulator's first) and the held path; and the held path pushes
//     no more than the old one;
//   - the census: the reason is the first counter that moved, "other" when none did, the per-kernel cells and their order.
#include <array>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "vgpu/host_gpu_r28_ergocard.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

VTEST(the_switch_reads_like_the_other_round_28_switches) {
  VCHECK(!r28ergocard_switch(nullptr));
  VCHECK(!r28ergocard_switch(""));
  VCHECK(!r28ergocard_switch("0"));
  VCHECK(r28ergocard_switch("1"));
  VCHECK(r28ergocard_switch("yes"));
  VCHECK(r28ergocard_switch("01"));
}

VTEST(engaged_only_with_the_card_first_admission_and_a_live_mode) {
  VCHECK(r28ergocard_engaged(true, true, false));
  VCHECK(!r28ergocard_engaged(false, true, false));
  VCHECK(!r28ergocard_engaged(true, false, false));   // (no ALL: the size and cost rules decide, as before)
  VCHECK(!r28ergocard_engaged(true, true, true));     // (the mode ended)
}

VTEST(the_order_switch_keeps_only_when_not_engaged) {
  VCHECK(r28ergocard_order_keeps(true, true, false));     // (before the patch: host first keeps a candidate)
  VCHECK(!r28ergocard_order_keeps(true, true, true));     // (engaged: the card's path)
  VCHECK(!r28ergocard_order_keeps(true, false, false));   // (not a candidate: never kept)
  VCHECK(!r28ergocard_order_keeps(false, true, false));   // (card first: never kept)
}

VTEST(the_push_rule) {
  // not held: everything is the simulator's after the reset, so anything not kept is pushed
  VCHECK(r28ergocard_op_pushes(false, R28Where::Host, false));
  VCHECK(!r28ergocard_op_pushes(false, R28Where::Host, true));
  // held: only the simulator's alone, and not when kept
  VCHECK(r28ergocard_op_pushes(true, R28Where::Host, false));
  VCHECK(!r28ergocard_op_pushes(true, R28Where::Host, true));
  VCHECK(!r28ergocard_op_pushes(true, R28Where::Card, false));
  VCHECK(!r28ergocard_op_pushes(true, R28Where::Both, false));
}

namespace {
// Two memories of `n` chunks of 8 bytes. Invariants: Both => sim == card; kept => sim == card (the write watch would have dropped the mark otherwise).
struct Mem {
  std::vector<std::array<uint8_t, 8>> sim, card, truth;
  std::vector<R28Where> where;
  std::vector<bool> kept;
  uint64_t pulled = 0, pushed = 0;
  void make(size_t n, std::mt19937& g) {
    sim.assign(n, {});
    card.assign(n, {});
    truth.assign(n, {});
    where.assign(n, R28Where::Host);
    kept.assign(n, false);
    for (size_t c = 0; c < n; ++c) {
      std::array<uint8_t, 8> t{}, other{};
      for (auto& b : t) b = static_cast<uint8_t>(g());
      for (auto& b : other) b = static_cast<uint8_t>(g());
      truth[c] = t;
      switch (g() % 4) {
        case 0: where[c] = R28Where::Host; sim[c] = t; card[c] = other; break;                 // simulator alone, card stale
        case 1: where[c] = R28Where::Host; sim[c] = t; card[c] = t; kept[c] = true; break;     // simulator's, card copy kept equal
        case 2: where[c] = R28Where::Card; sim[c] = other; card[c] = t; break;                 // card alone, simulator stale
        default: where[c] = R28Where::Both; sim[c] = t; card[c] = t; break;
      }
    }
  }
  // ops_run before the patch: reset_for_simulator (pull what the card alone holds; every chunk the card held validly is kept), then push what is not kept.
  void run_old(size_t first, size_t last) {
    for (size_t c = 0; c < sim.size(); ++c) {
      if (where[c] == R28Where::Card) { sim[c] = card[c]; ++pulled; kept[c] = true; }
      else if (where[c] == R28Where::Both) kept[c] = true;
      where[c] = R28Where::Host;
    }
    for (size_t c = first; c <= last; ++c)
      if (r28ergocard_op_pushes(false, where[c], kept[c])) { card[c] = sim[c]; kept[c] = true; ++pushed; }
  }
  // ops_run held: nothing comes back; the operand's chunks are pushed by the rule.
  void run_held(size_t first, size_t last) {
    for (size_t c = first; c <= last; ++c)
      if (r28ergocard_op_pushes(true, where[c], kept[c])) { card[c] = sim[c]; kept[c] = true; ++pushed; }
  }
};
}  // namespace

VTEST(a_held_operation_reads_the_true_bytes_and_pushes_no_more) {
  std::mt19937 g(86);
  for (int trial = 0; trial < 2000; ++trial) {
    const size_t n = 1 + g() % 24;
    const size_t a = g() % n, b = g() % n;
    const size_t first = a < b ? a : b, last = a < b ? b : a;
    Mem m;
    m.make(n, g);
    Mem old = m, held = m;
    old.run_old(first, last);
    held.run_held(first, last);
    for (size_t c = first; c <= last; ++c) {
      VCHECK(old.card[c] == m.truth[c]);    // (the kernel reads the card's bytes of its operand)
      VCHECK(held.card[c] == m.truth[c]);
    }
    for (size_t c = 0; c < n; ++c) {        // (nothing else changed: the truth of every chunk is still where `where` says, the invariants hold)
      const auto& t = held.where[c] == R28Where::Card ? held.card[c] : held.sim[c];
      VCHECK(t == m.truth[c]);
      if (held.where[c] == R28Where::Both || held.kept[c]) VCHECK(held.sim[c] == held.card[c]);
    }
    VCHECK(held.pushed <= old.pushed);
    VCHECK(held.pulled == 0);
  }
}

VTEST(the_census_names_the_first_counter_that_moved) {
  R28Counters a{}, b{};
  VCHECK(r28ergocard_reason(a, b) == kR28Other);
  b[kR28OrderFp4] = 1;
  VCHECK(r28ergocard_reason(a, b) == kR28OrderFp4);
  b[kR28Route] = 3;   // (the router decides first in try_launch; listed first)
  VCHECK(r28ergocard_reason(a, b) == kR28Route);
  R28Counters c{};
  c[kR28Failed] = 2;
  VCHECK(r28ergocard_reason(a, c) == kR28Failed);
  VCHECK(std::string(r28ergocard_reason_name(kR28OrderFp4)) == "order_fp4");
  VCHECK(std::string(r28ergocard_reason_name(kR28Other)) == "other");
  VCHECK(std::string(r28ergocard_reason_name(99)) == "?");

  R28Census cs;
  for (int i = 0; i < 5; ++i) cs.note("_Z10mxfp4_gemvPKhS0_PKtPfii", kR28OrderFp4);
  cs.note("k_rms", kR28Policy);
  cs.note("k_rms", kR28Policy);
  cs.note("odd", 77);   // (an unknown reason counts as other)
  VCHECK(cs.sum() == 8);
  VCHECK(cs.total[kR28OrderFp4] == 5);
  VCHECK(cs.total[kR28Other] == 1);
  VCHECK(cs.top(2) == " _Z10mxfp4_gemvPKhS0_PKtPfii:order_fp4=5 k_rms:policy=2");
  VCHECK(cs.top(0).empty());
}

VTEST_MAIN
