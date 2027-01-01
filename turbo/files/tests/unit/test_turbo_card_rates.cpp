// Round 18 (docs/card-rule.md, patch 0036): the measured card rule of include/vgpu/host_gpu_rates.hpp and the program-image digest. No driver, no card.
#include <cstdint>
#include <cstring>
#include <vector>

#include "vgpu/host_gpu_rates.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

VTEST(cells_split_by_path_rows_and_work) {
  VCHECK(RateBook::rows_class(1) == 0 && RateBook::rows_class(2) == 1 && RateBook::rows_class(8) == 1 && RateBook::rows_class(9) == 2 &&
         RateBook::rows_class(64) == 2 && RateBook::rows_class(65) == 3);
  VCHECK(RateBook::bucket(0) == 0 && RateBook::bucket(1) == 0 && RateBook::bucket(4096.0 * 4096) == 24 && RateBook::bucket(4096.0 * 4096 * 2 - 1) == 24);
  VCHECK(RateBook::bucket(1e300) == kRateBuckets - 1);
  RateBook b;
  b.note_host(RatePath::Gemv, 1, 1 << 24, 1e-3);
  VCHECK(b.cell(RatePath::Gemv, 1, 1 << 24).host.n == 1);
  VCHECK(b.cell(RatePath::Wide, 1, 1 << 24).host.n == 0 && b.cell(RatePath::Gemv, 4, 1 << 24).host.n == 0 && b.cell(RatePath::Gemv, 1, 1 << 23).host.n == 0);
}

VTEST(the_median_of_three_and_the_smaller_of_two) {
  RateSide s;
  VCHECK(s.estimate() < 0);
  s.add(5);
  VCHECK(s.estimate() == 5);
  s.add(1);
  VCHECK(s.estimate() == 1);   // a cold first call does not decide
  s.add(3);
  VCHECK(s.estimate() == 3);
  s.add(9);                    // replaces the oldest (5): 9, 1, 3
  VCHECK(s.estimate() == 3);
}

VTEST(host_first_then_the_card_then_the_faster) {
  RateBook b;
  const double work = 4096.0 * 4096;   // a 4096 x 1 x 4096 product
  RateWhy why;
  VCHECK(b.choose(RatePath::Gemv, 1, work, 0, 0, &why) == RatePick::Host && why == RateWhy::HostProbe);
  b.note_host(RatePath::Gemv, 1, work, 0.9e-3);
  VCHECK(b.choose(RatePath::Gemv, 1, work, 0, 0, &why) == RatePick::Host && why == RateWhy::HostProbe);
  b.note_host(RatePath::Gemv, 1, work, 0.9e-3);
  VCHECK(b.choose(RatePath::Gemv, 1, work, 0, 32 << 20, &why) == RatePick::Host);   // (its copy alone, 1 ms, loses to the host: no probe)
  VCHECK(b.choose(RatePath::Gemv, 1, work, 0, 2 << 20, &why) == RatePick::Card && why == RateWhy::CardProbe);
  b.note_card(RatePath::Gemv, 1, work, 0.25e-3);
  VCHECK(b.choose(RatePath::Gemv, 1, work, 0, 0, &why) == RatePick::Card && why == RateWhy::CardProbe);
  b.note_card(RatePath::Gemv, 1, work, 0.23e-3);
  VCHECK(b.choose(RatePath::Gemv, 1, work, 0, 0, &why) == RatePick::Card && why == RateWhy::CardFaster);
  // The same cell when the operator must be sent again (written since the card had it: 32 MiB at 4 GB/s is 8 ms): the host.
  VCHECK(b.choose(RatePath::Gemv, 1, work, 32 << 20, 0, &why) == RatePick::Host && why == RateWhy::HostFaster);
  // Never held before: counted at 1 / 8 (an investment): 1 ms more, still more than the host's 0.9 ms.
  VCHECK(b.choose(RatePath::Gemv, 1, work, 0, 32 << 20) == RatePick::Host);
  VCHECK(b.choose(RatePath::Gemv, 1, work, 0, 2 << 20) == RatePick::Card);
}

VTEST(a_fast_host_keeps_the_work) {
  RateBook b;
  const double work = 1024.0 * 1024;   // the host does it in 15 us: under any card call
  b.note_host(RatePath::Gemv, 1, work, 15e-6);
  b.note_host(RatePath::Gemv, 1, work, 15e-6);
  RateWhy why;
  for (int i = 0; i < 1000; ++i) VCHECK(b.choose(RatePath::Gemv, 1, work, 0, 0, &why) == RatePick::Host && why == RateWhy::UnderFloor);
  VCHECK(b.cell(RatePath::Gemv, 1, work).card.n == 0);   // the card was never tried
}

VTEST(a_slow_card_is_tried_once_then_seldom) {
  RateBook b;
  const double work = 512.0 * 4096;
  b.note_host(RatePath::Wide, 1, work, 60e-6);
  b.note_host(RatePath::Wide, 1, work, 60e-6);
  VCHECK(b.choose(RatePath::Wide, 1, work, 0, 0) == RatePick::Card);
  b.note_card(RatePath::Wide, 1, work, 400e-6);   // more than three times the host's: no second probe
  int card = 0;
  RateWhy why;
  for (uint32_t i = 0; i < 2 * kReexplore; ++i) card += b.choose(RatePath::Wide, 1, work, 0, 0, &why) == RatePick::Card;
  VCHECK(card == 2);   // the re-exploration, once every kReexplore calls
}

VTEST(reexploration_finds_a_side_that_got_faster) {
  RateBook b;
  const double work = 8192.0 * 8192;
  for (int i = 0; i < 2; ++i) b.note_host(RatePath::Gemv, 1, work, 3.5e-3), b.note_card(RatePath::Gemv, 1, work, 3.2e-3);
  // 3.2 x 1.1 > 3.5: the host by the margin.
  VCHECK(b.choose(RatePath::Gemv, 1, work, 0, 0) == RatePick::Host);
  int at = -1;
  for (uint32_t i = 0; i < kReexplore; ++i)
    if (b.choose(RatePath::Gemv, 1, work, 0, 0) == RatePick::Card) at = static_cast<int>(i);
  VCHECK(at >= 0);
  b.note_card(RatePath::Gemv, 1, work, 0.6e-3);   // the card's kernel became fast (two of three samples now say so)
  b.note_card(RatePath::Gemv, 1, work, 0.6e-3);
  VCHECK(b.choose(RatePath::Gemv, 1, work, 0, 0) == RatePick::Card);
}

VTEST(the_copy_rate_is_measured) {
  RateBook b;
  VCHECK(b.move_per_s == 4e9);
  b.move_note(1000, 1);   // too small to say anything
  VCHECK(b.move_per_s == 4e9);
  b.move_note(double(64 << 20), (64 << 20) / 2.5e10);
  VCHECK(b.move_per_s > 2.4e10 && b.move_per_s < 2.6e10);
  VCHECK(b.move_seconds(1 << 30, 0) < 0.05);
}

VTEST(image_digest_tells_images_apart_and_is_stable) {
  std::vector<unsigned char> a(1 << 20), c;
  for (size_t i = 0; i < a.size(); ++i) a[i] = static_cast<unsigned char>(i * 2654435761u >> 13);
  const uint64_t d = image_digest(a.data(), a.size());
  VCHECK(d == image_digest(a.data(), a.size()));
  c = a;
  c[12345] ^= 1;
  VCHECK(image_digest(c.data(), c.size()) != d);
  c = a;
  c.back() ^= 0x80;   // the tail
  VCHECK(image_digest(c.data(), c.size()) != d);
  VCHECK(image_digest(a.data(), a.size() - 1) != d);
  // Every length up to two blocks and a tail differs from its neighbours.
  for (size_t n = 1; n < 140; ++n) VCHECK(image_digest(a.data(), n) != image_digest(a.data(), n - 1));
}

VTEST(a_large_image_is_sampled_and_still_told_apart) {
  std::vector<unsigned char> a((size_t{40} << 20) + 12345), c;
  for (size_t i = 0; i < a.size(); ++i) a[i] = static_cast<unsigned char>(i * 2654435761u >> 11);
  const uint64_t d = image_sample_digest(a.data(), a.size());
  VCHECK(d == image_sample_digest(a.data(), a.size()));
  VCHECK(image_sample_digest(a.data(), a.size() - 1) != d);   // the length
  c = a;
  c[5] ^= 1;   // the head
  VCHECK(image_sample_digest(c.data(), c.size()) != d);
  c = a;
  c[c.size() - 7] ^= 1;   // the tail
  VCHECK(image_sample_digest(c.data(), c.size()) != d);
  c = a;
  c[(64 << 10) + 3 * (256 << 10) + 100] ^= 1;   // a sampled block
  VCHECK(image_sample_digest(c.data(), c.size()) != d);
  // An image of up to 1 MiB is digested whole: any byte counts.
  std::vector<unsigned char> s(a.begin(), a.begin() + (1 << 20));
  const uint64_t ds = image_sample_digest(s.data(), s.size());
  s[700000] ^= 4;
  VCHECK(image_sample_digest(s.data(), s.size()) != ds);
}

VTEST(no_probe_whose_copy_alone_loses) {
  RateBook b;
  const double work = 4096.0 * 4096;
  b.note_host(RatePath::Gemv, 1, work, 0.33e-3);
  b.note_host(RatePath::Gemv, 1, work, 0.33e-3);
  // A 32 MiB expert never held by the card: 32 MiB / 8 at 4 GB/s is 1 ms, three times the host's call (moe_ergo on the RTX PRO 6000 paid 24 ms for two such probes).
  RateWhy why;
  for (uint32_t i = 0; i < 3 * kReexplore; ++i) VCHECK(b.choose(RatePath::Gemv, 1, work, 0, 32 << 20, &why) == RatePick::Host);
  VCHECK(b.cell(RatePath::Gemv, 1, work).card.n == 0);
  // The same cell with the operand on the card: probed.
  VCHECK(b.choose(RatePath::Gemv, 1, work, 0, 0, &why) == RatePick::Card && why == RateWhy::CardProbe);
}

VTEST(rent_then_buy) {
  // A 4096 x 4096 product whose 32 MiB the card never held: 8.4 ms to copy at 4 GB/s, the host 1.2 ms a call. The card is not tried (nor its copy paid)
  // until the host has spent as much on the cell (7 calls); then it is probed (the copy at 1 / 8, 1.05 ms, is under a host call).
  RateBook b;
  const double work = 4096.0 * 4096;
  int host_calls = 0;
  for (; host_calls < 100; ++host_calls) {
    if (b.choose(RatePath::Gemv, 1, work, 0, 32 << 20) == RatePick::Card) break;
    b.note_host(RatePath::Gemv, 1, work, 1.2e-3);
  }
  VCHECK(host_calls == 7);
  // a short program (four calls) never pays the copy
  RateBook s;
  for (int i = 0; i < 4; ++i) {
    VCHECK(s.choose(RatePath::Gemv, 1, work, 0, 32 << 20) == RatePick::Host);
    s.note_host(RatePath::Gemv, 1, work, 1.2e-3);
  }
}

VTEST_MAIN
