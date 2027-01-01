// Round 26, part big (patch 0063, docs/card-big-r26.md): the rules of one simulated device spread over several cards (vgpu/host_gpu_r26_big.hpp): which
// cards, when the spread is taken, where an allocation is backed, what is given back when every card is full, and the verify switch's comparison. No
// driver, no card: the driver side is checked on a card rig by scripts/r26/spread_check.sh.
#include <cstdint>
#include <cstdio>
#include <vector>

#include "vgpu/host_gpu_r26_big.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

namespace {
constexpr uint64_t G = 2ull << 20;
constexpr uint64_t W = 0x7f0000000000ull;   // (any window base: granule aligned)
}  // namespace

VTEST(the_card_list_is_parsed_strictly) {
  std::vector<int> v;
  bool has = true;
  VCHECK(parse_spread_cards(nullptr, &v, &has) && !has && v.empty());
  VCHECK(parse_spread_cards("", &v, &has) && !has);
  VCHECK(parse_spread_cards("0,2,3", &v, &has) && has && v == std::vector<int>({0, 2, 3}));
  VCHECK(!parse_spread_cards("1,1", &v, &has));
  VCHECK(!parse_spread_cards("1,,2", &v, &has));
  VCHECK(!parse_spread_cards("x", &v, &has));
  VCHECK(!parse_spread_cards("-1", &v, &has));
}

VTEST(the_own_card_comes_first_then_the_others) {
  VCHECK(spread_order(1, nullptr, 4) == std::vector<int>({1, 0, 2, 3}));
  VCHECK(spread_order(0, nullptr, 1) == std::vector<int>({0}));
  const std::vector<int> list = {3, 9, 1, 2};
  VCHECK(spread_order(1, &list, 4) == std::vector<int>({1, 3, 2}));   // (9 is not a card, 1 is already first)
  VCHECK(spread_order(4, nullptr, 4).empty());
  VCHECK(spread_order(-1, nullptr, 4).empty());
}

VTEST(the_spread_is_taken_only_when_the_window_does_not_fit) {
  const uint64_t total = 24ull << 30;
  VCHECK(!spread_wanted(true, 4, false, false, 10ull << 30, total));    // fits: the one-card path, as before
  VCHECK(spread_wanted(true, 4, false, false, 30ull << 30, total));     // does not fit
  VCHECK(!spread_wanted(false, 4, false, false, 30ull << 30, total));   // VGPU_HOST_GPU_SPREAD=0
  VCHECK(!spread_wanted(true, 0, false, false, 30ull << 30, total));    // no card
  VCHECK(spread_wanted(true, 4, true, false, 1ull << 30, total));       // once spread, it stays (its mappings are there)
  VCHECK(spread_wanted(true, 4, false, true, 1ull << 30, total));       // VGPU_HOST_GPU_SPREAD_ALWAYS
  VCHECK(!spread_wanted(true, 4, false, false, 30ull << 30, 0));        // card size unknown: as before
}

VTEST(mappings_are_whole_granules_and_never_overlap) {
  SpreadMap m(2, G);
  VCHECK(m.slot_of(W, W + 1) == -1);
  auto g = m.gaps(W + 100, W + 3 * G - 5);   // rounds out to [W, W + 3G)
  VCHECK(g.size() == 1 && g[0].first == W && g[0].second == W + 3 * G);
  m.add(W + G, W + 2 * G, 1, 11);
  g = m.gaps(W, W + 4 * G);
  VCHECK(g.size() == 2 && g[0] == std::make_pair(W, W + G) && g[1] == std::make_pair(W + 2 * G, W + 4 * G));
  VCHECK(m.gap_bytes(W, W + 4 * G) == 3 * G);
  VCHECK(m.slot_of(W, W + 4 * G) == 1);
  VCHECK(m.slot_of(W + G + 7, W + G + 9) == 1);
  VCHECK(m.slot_of(W + 2 * G, W + 3 * G) == -1);
  m.add(W + 2 * G, W + 3 * G, 0, 12);
  VCHECK(m.slot_of(W + G, W + 3 * G) == -2);   // (an allocation over two cards' granules: not placeable, the product stays on the host)
  VCHECK(m.bytes[0] == G && m.bytes[1] == G);
  const SpreadMap::Map r = m.remove(W + G);
  VCHECK(r.hi == W + 2 * G && r.slot == 1 && r.handle == 11);
  VCHECK(m.bytes[1] == 0 && m.slot_of(W + G, W + 2 * G) == -1);
  VCHECK(m.remove(W + 5 * G).hi == 0);
}

VTEST(placement_fills_the_cards_in_order) {
  VCHECK(spread_place({10 * G, 10 * G}, 4 * G) == 0);
  VCHECK(spread_place({3 * G, 10 * G}, 4 * G) == 1);
  VCHECK(spread_place({3 * G, 3 * G}, 4 * G) == -1);
  VCHECK(spread_place({}, G) == -1);
}

VTEST(the_least_recently_used_are_given_back_and_never_an_operand_or_a_fixed_one) {
  SpreadMap m(2, G);
  m.add(W, W + G, 0, 1, true);            // fixed (card 0's run before the spread)
  m.add(W + G, W + 2 * G, 0, 2);          // tick 2
  m.add(W + 2 * G, W + 4 * G, 0, 3);      // tick 3
  m.add(W + 4 * G, W + 5 * G, 1, 4);      // tick 4
  m.touch(W + G, W + 2 * G);              // the first becomes the newest (tick 5)
  uint64_t t = 0;
  auto v = m.victims(0, G, {}, &t);
  VCHECK(v.size() == 1 && v[0] == W + 2 * G && t == 3);   // the oldest that is not fixed
  v = m.victims(0, 3 * G, {});
  VCHECK(v.size() == 2 && v[0] == W + 2 * G && v[1] == W + G);
  VCHECK(m.victims(0, 4 * G, {}).empty());                // the fixed granule cannot be freed
  v = m.victims(0, G, {{W + 2 * G + 100, W + 2 * G + 200}});   // an operand lies in the oldest
  VCHECK(v.size() == 1 && v[0] == W + G);
  VCHECK(m.victims(1, 0, {}).empty());
  // Which card gives back: the one whose victims are the oldest. Card 0's oldest is tick 3, card 1's tick 4 (each lacks one granule).
  const std::vector<uint64_t> budget = {5 * G, 5 * G}, room = {G, G};
  VCHECK(spread_evict_slot(m, room, 2 * G, {}, budget) == 0);
  m.touch(W + 2 * G, W + 4 * G);   // card 0's all newer now
  VCHECK(spread_evict_slot(m, room, 2 * G, {}, budget) == 1);
  VCHECK(spread_evict_slot(m, room, 6 * G, {}, budget) == -1);   // larger than any card's budget
}

VTEST(an_allocation_on_a_full_card_by_a_shared_granule_moves_whole) {
  SpreadMap m(2, G);
  m.add(W, W + 2 * G, 0, 1);              // a neighbour on card 0, its last granule shared with the allocation [W + G + 4096, W + 5 * G)
  const std::vector<uint64_t> o = m.overlapping(W + G + 4096, W + 5 * G);
  VCHECK(o.size() == 1 && o[0] == W);
  VCHECK(m.overlapping(W + 2 * G, W + 3 * G).empty());
  // Card 0 full, card 1 has room for the whole range (4 granules: the shared one included).
  VCHECK(spread_move_slot(m, {0, 4 * G}, W + G + 4096, W + 5 * G, {}) == 1);
  VCHECK(spread_move_slot(m, {0, 3 * G}, W + G + 4096, W + 5 * G, {}) == -1);   // (no card has room for all of it)
  VCHECK(spread_move_slot(m, {0, 5 * G}, W + G + 4096, W + 5 * G, {{W + 100, W + 200}}) == -1);   // (the neighbour is an operand)
  SpreadMap f(2, G);
  f.add(W, W + 2 * G, 0, 1, true);
  VCHECK(spread_move_slot(f, {0, 5 * G}, W + G + 4096, W + 5 * G, {}) == -1);   // (a fixed mapping stays)
}

VTEST(the_verify_comparison_counts_bytes_and_the_worst_relative_error) {
  // bf16: 1.0 = 0x3F80, the next value up 0x3F81 (1 + 2^-7), 4.0 = 0x4080, NaN 0x7FC0, 0 = 0x0000.
  const uint16_t host[5] = {0x3F80, 0x4080, 0x0000, 0x3F80, 0x4080};
  const uint16_t same[5] = {0x3F80, 0x4080, 0x0000, 0x3F80, 0x4080};
  ProductDiff d;
  compare_products(same, host, 5, true, &d);
  VCHECK(d.elements == 5 && d.different == 0 && d.worst_rel == 0 && d.nonfinite == 0);
  const uint16_t card[5] = {0x3F81, 0x4080, 0x0000, 0x7FC0, 0x4080};
  ProductDiff e;
  compare_products(card, host, 5, true, &e);
  VCHECK(e.different == 2 && e.nonfinite == 1);
  VCHECK(e.max_abs == 1.0 / 128);
  VCHECK(e.worst_rel == 1.0 / 128);
  // A value near zero in a product of large ones is judged on the product's scale (2^-10 of its largest value).
  const uint16_t host2[2] = {0x4080, 0x0000}, card2[2] = {0x4080, 0x3C00};   // 0x3C00 = 2^-7
  ProductDiff f;
  compare_products(card2, host2, 2, true, &f);
  VCHECK(f.worst_rel == (1.0 / 128) / (4.0 / 1024));
  // f16: 1.0 = 0x3C00, 2.0 = 0x4000, subnormal 0x0001 = 2^-24.
  VCHECK(half_bits_to_float(0x3C00, false) == 1.0f && half_bits_to_float(0x4000, false) == 2.0f && half_bits_to_float(0x0001, false) == 5.9604644775390625e-8f);
  VCHECK(half_bits_to_float(0xC000, false) == -2.0f && half_bits_to_float(0x3F80, true) == 1.0f);
}

VTEST_MAIN
