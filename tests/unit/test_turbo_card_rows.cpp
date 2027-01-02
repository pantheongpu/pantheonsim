// Round 23 (patch 0050, docs/card-rows.md): the rent-or-buy rules for a module's card image and a recorded PTX kernel's first push, and the split of a
// pinned copy's read between host threads. No driver needed.
#include "vgpu/host_gpu_rows.hpp"

#include <vector>

#include "vtest.hpp"

using vgpu::hostgpu::ImageRent;
using vgpu::hostgpu::PushRent;
using vgpu::hostgpu::read_part;
using vgpu::hostgpu::read_threads;

VTEST(image_rent_launch_predicted_long_buys_at_once) {
  ImageRent r;
  int key = 0;
  // 1 MiB at the prior costs about 3.1 ms: a launch predicted at 10 ms buys it.
  VCHECK(r.buy(&key, 1 << 20, 0.010));
  VCHECK(r.bought_early == 1);
  VCHECK(r.kept == 0);
  // Bought: every later launch of the module goes to its verdict.
  VCHECK(r.buy(&key, 1 << 20, 0.0));
}

VTEST(image_rent_short_launches_keep_until_paid) {
  ImageRent r;
  int key = 0;
  const size_t bytes = 10u << 20;   // 31 ms at the prior
  const double c = r.cost(bytes);
  VCHECK(c > 0.03 && c < 0.032);
  double spent = 0;
  int kept = 0;
  while (!r.buy(&key, bytes, 0.001)) {
    ++kept;
    r.note_spent(&key, 0.004);
    spent += 0.004;
    VCHECK(kept < 100);
  }
  // Kept until the simulator had spent the image's cost on the module, then bought on the next launch.
  VCHECK(spent >= c);
  VCHECK(spent - 0.004 < c);
  VCHECK(r.bought_paid == 1);
  VCHECK(r.kept == static_cast<uint64_t>(kept));
}

VTEST(image_rent_modules_are_separate) {
  ImageRent r;
  int a = 0, b = 0;
  VCHECK(!r.buy(&a, 10u << 20, 0.0));
  r.note_spent(&a, 1.0);
  VCHECK(r.buy(&a, 10u << 20, 0.0));
  // The other module's spend is its own.
  VCHECK(!r.buy(&b, 10u << 20, 0.0));
}

VTEST(image_rent_measured_rate_replaces_prior) {
  ImageRent r;
  r.note_made(512u << 10, 0.010);   // under 1 MiB: still the prior
  VCHECK(r.s_per_byte == ImageRent::kPrior);
  r.note_made(512u << 10, 0.010);   // 1 MiB in 20 ms
  VCHECK(r.s_per_byte > 1.9e-8 && r.s_per_byte < 1.92e-8);
  r.note_made(0, 1.0);              // nothing made: ignored
  r.note_made(1 << 20, 0.0);
  VCHECK(r.s_per_byte > 1.9e-8 && r.s_per_byte < 1.92e-8);
}

VTEST(push_rent_keeps_until_spent_then_done) {
  PushRent p;
  const uint64_t bytes = 866ull << 20;   // moe grouped's k_swiglu
  const double rate = 5e9;               // 0.18 s to copy
  VCHECK(!p.buy(bytes, rate, 0.0005));
  VCHECK(p.kept == 1);
  VCHECK(p.held_bytes == bytes);
  p.note_spent(0.1);
  VCHECK(!p.buy(bytes, rate, 0.0005));
  p.note_spent(0.1);
  VCHECK(p.buy(bytes, rate, 0.0005));
  VCHECK(p.bought);
  // Done for the process: any later push goes, and spend is no longer counted.
  VCHECK(p.buy(100ull << 30, rate, 0.0));
  const double s = p.spent;
  p.note_spent(1.0);
  VCHECK(p.spent == s);
}

VTEST(push_rent_pays_asks_without_changing) {
  PushRent p;
  VCHECK(!p.pays(1ull << 30, 5e9, 0.001));
  VCHECK(p.kept == 0 && !p.bought);   // (the test before a verdict counts nothing)
  VCHECK(p.pays(1ull << 30, 5e9, 1.0));
  VCHECK(!p.bought);
  p.note_spent(0.25);
  VCHECK(p.pays(1ull << 30, 5e9, 0.0));   // 1 GiB at 5 GB/s is 0.215 s
}

VTEST(push_rent_long_launch_or_small_push_buys_at_once) {
  PushRent a;
  VCHECK(a.buy(1ull << 30, 5e9, 1.0));   // a launch predicted longer than the copy
  PushRent b;
  VCHECK(b.buy(0, 5e9, 0.0));            // nothing to push
  PushRent c;
  VCHECK(c.buy(1 << 20, 0.0, 0.0));      // no rate: never blocks
}

VTEST(read_split_covers_every_byte_once) {
  const uint64_t slice = 1 << 20;
  const uint64_t sizes[] = {1, 1000, slice - 1, slice, slice + 1, 3 * slice + 7, 16 * slice, 16 * slice - 3, 37 * slice + 11};
  const unsigned threads[] = {0, 1, 2, 5, 6, 8, 64};
  for (uint64_t n : sizes)
    for (unsigned th : threads) {
      const unsigned t = read_threads(n, th, slice);
      VCHECK(t >= 1);
      VCHECK(th == 0 || t <= th);
      VCHECK(t <= (n + slice - 1) / slice || t == 1);
      uint64_t at = 0;
      for (unsigned i = 0; i < t; ++i) {
        uint64_t lo = 0, hi = 0;
        read_part(n, t, i, &lo, &hi);
        VCHECK(lo == at || (lo == n && hi == n));
        VCHECK(hi >= lo);
        at = hi;
      }
      VCHECK(at == n);
    }
  // A 16 MiB block at 6 threads and 1 MiB slices uses all 6; a 4 MiB one uses 4.
  VCHECK(read_threads(16 * slice, 6, slice) == 6);
  VCHECK(read_threads(4 * slice, 6, slice) == 4);
}

VTEST(ptx_first_push_is_not_charged) {
  bool done = false;
  VCHECK(vgpu::hostgpu::ptx_charged_push(0, &done) == 0);
  VCHECK(!done);   // (a launch that pushed nothing is not the first push)
  VCHECK(vgpu::hostgpu::ptx_charged_push(454ull << 20, &done) == 0);
  VCHECK(done);
  VCHECK(vgpu::hostgpu::ptx_charged_push(1 << 20, &done) == (1u << 20));
  VCHECK(vgpu::hostgpu::ptx_charged_push(0, &done) == 0);
}

VTEST_MAIN
