// Round 37 part I (patch 0203, docs/coldrun-r37.md): a card window over the exploration's budget by loads that are paid once goes on while those fit their own
// room and the card is not dearer. A program here is a decode step of 48 kernels, 60 us each under the default and 30 us on the card; a kernel's module takes
// 14 ms to load at its first card launch, 0.67 s in all; the window opens about 18 s into the run, when the budget's room is 0.55 s. No driver, no card.
#include <cstdint>
#include <vector>

#include "vgpu/host_gpu_r27_route.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu::r27;

namespace {

constexpr int kKeys = 48;

struct Out {
  Policy incumbent;
  uint64_t aborts, load_windows, card_units;
  double card_s, loads;   // (seconds under the card; of the first card window, its loads)
  char end;               // (the first card window's)
};

// `first`: the kernel the program is at when the gate ends. `before_s`: seconds of the program before its decode steps.
Out program(int first, bool route3, double load_budget, double load_s = 14e-3, double card_unit = 30e-6, double before_s = 18.0) {
  Config c;
  c.gate_units = 200;
  c.gate_s = 0;
  c.recheck_units = 1 << 30;
  c.recheck_s = c.recheck_max_s = 1e9;
  c.route2 = c.route3 = route3;
  c.load_budget = load_budget;
  Router r(c);
  std::vector<bool> on_card(kKeys, false);
  double t = 0, card_s = 0;
  uint64_t card_units = 0;
  r.begin(1ull << 60, t);
  t += before_s;
  for (int u = first; u < 60 * kKeys * 10; ++u) {
    const int k = u % kKeys;
    const Policy p = r.begin(static_cast<uint64_t>(k + 1) * 0x1000193ull, t);
    double cost = p == kCard ? card_unit : p == kCpu ? 90e-6 : 60e-6;
    if (p == kCard) {
      ++card_units;
      if (!on_card[k]) {
        on_card[k] = true;
        cost += load_s;
        r.one_time(load_s);
      }
      card_s += cost;
    }
    t += cost;
  }
  r.finish(t);
  Out o{r.incumbent(), r.aborts(), r.load_windows(), card_units, card_s, 0, '-'};
  for (const WindowRec& w : r.windows_log())
    if (w.policy == kCard && o.end == '-') o.end = w.end, o.loads = w.loads;
  return o;
}

}  // namespace

VTEST(the_loads_alone_ended_the_first_card_window_and_no_longer_do) {
  for (int first = 0; first < kKeys; ++first) {   // (wherever in the step the window opens)
    const Out before = program(first, true, 0), after = program(first, true, 0.10);
    VCHECK(before.end == 'b');
    VCHECK(before.load_windows == 0);
    VCHECK(after.end == 'e');
    VCHECK(after.incumbent == kCard);
    VCHECK(after.load_windows == 1);
  }
}

VTEST(loads_past_their_own_room_still_end_it) {
  const Out o = program(0, true, 0.10, 0.2);   // (9.6 s of loads: a driver that finalizes)
  VCHECK(o.end == 'l');   // (Config::window_max_s, 1.5 s, comes before a tenth of 18 s)
  VCHECK(o.incumbent == kDefault);
  VCHECK(o.loads <= 1.5 + 0.2 + 1e-9);
}

VTEST(the_loads_room_is_bounded_in_seconds) {   // (65 s into a run a tenth is 6.5 s and the loads are 4.8 s)
  const Out o = program(0, true, 0.10, 0.1, 30e-6, 65.0);
  VCHECK(o.end == 'l');
  VCHECK(o.loads <= 1.5 + 0.1 + 1e-9);
}

VTEST(a_dearer_card_gets_no_more_than_the_budget) {
  const Out o = program(0, true, 0.10, 14e-3, 2e-3);
  VCHECK(o.incumbent == kDefault);
  VCHECK(o.aborts >= 1);
}

VTEST(a_short_program_spends_at_most_the_two_shares) {
  const Out o = program(0, true, 0.10, 14e-3, 30e-6, 2.0);
  VCHECK(o.end == 'b');
  VCHECK(o.loads <= 0.10 * 2.5 + 14e-3);
}

VTEST(without_route3_nothing_changes) {
  const Out a = program(5, false, 0.10), b = program(5, false, 0);
  VCHECK(a.incumbent == b.incumbent);
  VCHECK(a.aborts == b.aborts);
  VCHECK(a.card_units == b.card_units);
  VCHECK(a.load_windows == 0);
}

VTEST_MAIN
