// Round 38 part A (docs/bigroute-r38.md, patch 0217): VGPU_HOST_GPU_BIGROUTE (vgpu/host_gpu_r38_bigroute.hpp) without a card: the switch, what fits, what a matrix is worth, which mappings go,
// and two models larger than a card: one that uses every matrix alike must not copy them for ever, one that uses a part of them must end with that part on the card.
#include <map>
#include <set>
#include <string>

#include "vgpu/host_gpu_r38_bigroute.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

namespace {
std::map<std::string, std::string> g_env;
const char* env(const char* n) {
  auto it = g_env.find(n);
  return it == g_env.end() ? nullptr : it->second.c_str();
}
constexpr uint64_t GiB = 1ull << 30;

// A card with room for `room` matrices of 32 MiB, as r38br_admit uses the rules: 1.6 ms on the CPU, 0.26 ms on the card, 3.9 ms to copy. Returns the copies.
struct Card {
  size_t room;
  std::set<uint64_t> on;
  r38br::Worth worth;
  int copies = 0;
  void product(uint64_t base) {
    worth.note(base, 1.34e-3);
    if (on.count(base)) return;
    if (on.size() >= room) {
      std::vector<r38br::Piece> p;
      for (uint64_t b : on) p.push_back({b, 32ull << 20, worth.of(b)});
      double lost = 0;
      const auto go = r38br::victims(p, 32ull << 20, &lost);
      if (!r38br::worth_swapping(worth.of(base), lost, 3.9e-3)) return;
      for (const auto& v : go) on.erase(v.lo);
    }
    on.insert(base);
    ++copies;
  }
};
}  // namespace

VTEST(bigroute_switch) {
  g_env.clear();
  VCHECK(r38br::switch_with(env) == r28_default_on("VGPU_HOST_GPU_BIGROUTE"));
  g_env["VGPU_HOST_GPU_BIGROUTE"] = "1";
  VCHECK(r38br::switch_with(env));
  for (const char* v : {"0", "", "10", "yes"}) {
    g_env["VGPU_HOST_GPU_BIGROUTE"] = v;
    VCHECK(!r38br::switch_with(env));
  }
}

VTEST(bigroute_fit) {
  r38br::Fit f;
  VCHECK(!f.update(20 * GiB, 21 * GiB));
  VCHECK(!f.update(30 * GiB, 0));   // (the driver did not answer: as before)
  VCHECK(f.update(30 * GiB, 21 * GiB));
  VCHECK(f.update(20 * GiB, 21 * GiB));   // (a program at the edge does not go back and forth)
  VCHECK(!f.update(18 * GiB, 21 * GiB));
}

VTEST(bigroute_card_held_by_another) {   // (a 22 GiB card of which another process holds 16: a program of 10 GiB fits its total and not what is free)
  constexpr uint64_t kReserve = 256ull << 20;
  r38br::Fit f;
  VCHECK(r38br::capacity(6 * GiB, 0, kReserve) == 6 * GiB - kReserve);
  VCHECK(!f.update(5 * GiB, r38br::capacity(6 * GiB, 0, kReserve)));
  VCHECK(!f.update(5 * GiB, r38br::capacity(1 * GiB, 5 * GiB, kReserve)));   // (its own memory there counts as its own)
  VCHECK(f.update(10 * GiB, r38br::capacity(1 * GiB, 5 * GiB, kReserve)));
  VCHECK(!f.update(10 * GiB, r38br::capacity(17 * GiB, 5 * GiB, kReserve)));   // (the other process has ended)
  VCHECK(r38br::capacity(100, 0, kReserve) == 0);
}

VTEST(bigroute_first_run_rule) {   // (a T4: 32.7 GiB live, 14.6 GiB free; the card first pushed 39.8 GiB and ran 12 of 32,990 launches there)
  r38br::Fit f;
  bool ever = false;
  for (uint64_t live = 1; live <= 33; ++live) {
    ever = f.update(live * GiB, r38br::capacity(14 * GiB, 0, 256ull << 20)) || ever;
    VCHECK(r38br::card_first(ever) == (live <= 13));
  }
  VCHECK(!f.update(2 * GiB, r38br::capacity(14 * GiB, 0, 256ull << 20)));
  VCHECK(!r38br::card_first(ever));   // (fits again: the rules that measure decide, not this one)
  r38br::Fit held;   // (16 of 22 GiB held by another process)
  VCHECK(r38br::card_first(held.update(5 * GiB, r38br::capacity(6 * GiB, 0, 256ull << 20))));
  VCHECK(!r38br::card_first(held.update(7 * GiB, r38br::capacity(6 * GiB, 0, 256ull << 20))));
}

VTEST(bigroute_victims) {
  double w = 0;
  const auto v = r38br::victims({{1, 10, 3.0}, {2, 10, 1.0}, {3, 10, 2.0}, {4, 10, 1.0}}, 25, &w);
  VCHECK(v.size() == 3 && v[0].lo == 4 && v[1].lo == 2 && v[2].lo == 3);
  VCHECK(w == 4.0);
  VCHECK(r38br::victims({{1, 10, 3.0}}, 25, &w).size() == 1);
  VCHECK(r38br::victims({}, 25, &w).empty() && w == 0);
}

VTEST(bigroute_worth_fades) {
  r38br::Worth w;
  w.note(1, 1.0);
  VCHECK(w.of(1) == 1.0 && w.of(2) == 0);
  for (int i = 0; i < 512; ++i) w.note(2, 0.0);   // (one half: 8 x 64 products)
  VCHECK(w.of(1) > 0.49 && w.of(1) < 0.51);
  w.note(3, -5.0);   // (a card slower than the CPU saves nothing, and costs nothing here)
  VCHECK(w.of(3) == 0);
}

VTEST(bigroute_dense_model_settles) {
  Card c{700, {}, {}};
  for (int pass = 0; pass < 200; ++pass)
    for (uint64_t m = 1; m <= 1000; ++m) c.product(m);
  VCHECK(c.on.size() == 700);
  VCHECK(c.copies == 700);   // (each once: a fixed part of the model stays on the card)
}

VTEST(bigroute_experts_follow) {
  Card c{300, {}, {}};
  for (int pass = 0; pass < 60; ++pass)
    for (uint64_t m = 1; m <= 250; ++m) c.product(m);
  for (int pass = 0; pass < 60; ++pass)
    for (uint64_t m = 1001; m <= 1250; ++m) c.product(m);
  size_t now = 0;
  for (uint64_t m = 1001; m <= 1250; ++m) now += c.on.count(m);
  VCHECK(now == 250);
  VCHECK(c.copies <= 520);
}

VTEST_MAIN
