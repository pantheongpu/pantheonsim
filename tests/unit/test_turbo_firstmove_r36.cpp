// Round 36 part Y7 (patch 0188, docs/firstmove-r36.md): a load paid once is no sample of a policy's price (r27::Router::one_time), and one dear unit does
// not end a window as losing. A program here is a step of 40 kernels, 60 us each under the default and 30 us on the card, whose module goes to the card
// (3 ms) at the kernel's first card launch that loads it. No driver, no card.
#include <cstdint>
#include <vector>

#include "vgpu/host_gpu_r27_route.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu::r27;

namespace {

constexpr int kKeys = 40;
constexpr double kLoad = 3e-3;

Config config(bool route3) {
  Config c;
  c.gate_units = 200;
  c.gate_s = 0;
  c.window_min_s = 0;
  c.recheck_units = 1 << 30;
  c.recheck_s = 1e9;
  c.recheck_max_s = 1e9;
  c.budget = 1e3;   // (the budget is not what is tested)
  c.route2 = c.route3 = route3;
  return c;
}

struct Out {
  Policy incumbent;
  uint64_t aborts, unsampled;
  double card_score;
};

// The step: kernels 0..9, 0..9 again (a loop inside the step), then 10..39. `late`: the first card launch of kernels 0 and 1 loads nothing (the simulator
// ran it), their second one loads. `tell`: the runtime calls one_time.
Out program(bool route3, int late, bool tell, double cpu_unit = 200e-6, double card_unit = 30e-6, int steps = 200) {
  Router r(config(route3));
  std::vector<int> card(kKeys, 0);
  double t = 0;
  for (int s = 0; s < steps; ++s)
    for (int i = 0; i < kKeys + 10; ++i) {
      const int k = i < 20 ? i % 10 : i - 10;
      const Policy p = r.begin(static_cast<uint64_t>(k + 1) * 0x1000193ull, t);
      double cost = p == kCard ? card_unit : p == kCpu ? cpu_unit : 60e-6;
      if (p == kCard && ++card[k] == (k < late ? 2 : 1)) {
        cost += kLoad;
        if (tell) r.one_time();
      }
      t += cost;
    }
  r.finish(t);
  return {r.incumbent(), r.aborts(), r.unsampled(), r.score(kCard)};
}

}  // namespace

VTEST(loads_at_each_kernels_first_launch_do_not_end_the_card_window) {
  const Out o = program(true, 0, true);
  VCHECK(o.incumbent == kCard);
}

VTEST(a_load_at_a_second_launch_ended_the_window_and_no_longer_does) {
  const Out before = program(false, 2, false);   // (as before the patch)
  VCHECK(before.incumbent != kCard);
  VCHECK(before.aborts >= 1);
  const Out after = program(true, 2, true);
  VCHECK(after.incumbent == kCard);
  VCHECK(after.unsampled == 2);
}

VTEST(one_dear_unit_does_not_end_a_window_two_do) {
  Config c = config(true);
  for (int dear = 1; dear <= 2; ++dear) {
    Router r(c);
    double t = 0;
    int in_card = 0;
    bool ended = false;
    for (int s = 0; s < 60 && !ended; ++s)
      for (int k = 0; k < kKeys; ++k) {
        const uint64_t aborts = r.aborts();
        const Policy p = r.begin(static_cast<uint64_t>(k + 1) * 0x1000193ull, t);
        if (r.aborts() > aborts && in_card > 0) ended = true;
        double cost = p == kCpu ? 60e-6 : p == kCard ? 30e-6 : 60e-6;
        if (p == kCard && ++in_card > kKeys + 5 && in_card <= kKeys + 5 + dear) cost = 20e-3;   // (recorded: the keys' second launches in the window)
        t += cost;
      }
    VCHECK(ended == (dear == 2));
  }
}

VTEST(a_dearer_card_still_loses) {
  const Out o = program(true, 0, true, 200e-6, 2e-3);
  VCHECK(o.incumbent == kDefault);
  VCHECK(o.aborts >= 1);
}

VTEST(without_route3_nothing_changes) {
  const Out a = program(false, 2, true), b = program(false, 2, false);
  VCHECK(a.unsampled == 0);
  VCHECK(a.incumbent == b.incumbent);
  VCHECK(a.aborts == b.aborts);
  VCHECK(a.card_score == b.card_score);
}

VTEST(an_unsampled_unit_covers_nothing) {
  Router r(config(true));
  double t = 0;
  r.begin(7, t);
  r.begin(7, t += 1.0);   // (past the settling seconds, the key's second unit: recorded)
  VCHECK(r.find(7)->covered == 0u);
  r.one_time();
  VCHECK(r.find(7)->covered == ~0u);
  r.begin(7, t += 5.0);
  VCHECK(!r.find(7)->has(kDefault));   // (the 5 s are not its price)
  r.begin(7, t += 0.5);
  VCHECK(r.find(7)->mean(kDefault) == 0.5);
}

VTEST_MAIN
