// Round 12: the offload policy's rules (include/vgpu/host_gpu.hpp OffloadPolicy, policy_pays, parse_policy_count). No driver, no device.
#include <cstdint>

#include "vgpu/host_gpu.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

namespace {
OffloadPolicy make(uint64_t threads, uint64_t work) {
  OffloadPolicy p;
  p.min_threads = threads;
  p.min_work = work;
  return p;
}
}  // namespace

VTEST(policy_defaults_to_off_in_the_engine) {
  const OffloadPolicy p;
  VCHECK(p.min_threads == 0 && p.min_work == 0 && !p.active());
  VCHECK(p.admits(1, 1, false));
  VCHECK(p.admits(0, 0, true));
}

VTEST(policy_threads_route) {
  const OffloadPolicy p = make(4096, 0);
  VCHECK(p.active());
  VCHECK(!p.admits(4095, 1000000, true));   // no work route: a narrow launch stays however long its code is
  VCHECK(p.admits(4096, 1, false));
  VCHECK(p.admits(1ull << 40, 1, false));
}

VTEST(policy_work_route_counts_loops_more) {
  const OffloadPolicy p = make(0, 1000000);
  VCHECK(p.admits(1024, 999, false));                // 1,022,976 >= 1,000,000
  VCHECK(!p.admits(999, 1000, false));               // 999,000 < 1,000,000
  VCHECK(p.admits(1000, 1000, false));               // exactly the floor
  VCHECK(p.admits(1000, 125, true));                 // a loop counts kPolicyLoopFactor times: 1000 * 125 * 8
  VCHECK(!p.admits(1000, 124, true));
  VCHECK(!p.admits(10, 0, false));                   // no counted instructions: taken for one
  VCHECK(p.admits(UINT64_MAX / 2, 1ull << 40, true));   // no overflow
}

VTEST(policy_either_route_admits) {
  const OffloadPolicy p = make(256, 100000);
  VCHECK(p.admits(256, 1, false));            // wide enough
  VCHECK(p.admits(100, 1000, false));         // narrow but long: 100,000
  VCHECK(!p.admits(255, 392, false));         // 99,960
  VCHECK(!p.admits(10, 100, false));
}

VTEST(policy_counts_parse_digits_only) {
  uint64_t v = 7;
  VCHECK(parse_policy_count("0", &v) && v == 0);
  VCHECK(parse_policy_count("65536", &v) && v == 65536);
  VCHECK(parse_policy_count("18446744073709551615", &v) && v == UINT64_MAX);
  v = 5;
  VCHECK(!parse_policy_count("", &v) && v == 5);
  VCHECK(!parse_policy_count(nullptr, &v) && v == 5);
  VCHECK(!parse_policy_count("12k", &v) && v == 5);
  VCHECK(!parse_policy_count("-1", &v) && v == 5);
  VCHECK(!parse_policy_count("18446744073709551616", &v) && v == 5);
}

VTEST(policy_pays_weighs_the_bytes_against_the_simulators_time) {
  const Costs c = Costs::short_launches();
  VCHECK(!policy_pays(4, 128, 100, 0, true, c));                 // 16 us of simulator time: under the floor whatever else
  VCHECK(policy_pays(65536, 256, 500, 0, true, c));              // 2.6 s of simulator time, nothing to push
  VCHECK(policy_pays(65536, 256, 500, 1ull << 30, true, c));     // 1 GiB each way is about 0.2 s: still pays
  VCHECK(!policy_pays(65536, 256, 500, 20ull << 30, true, c));   // 20 GiB each way: 3.9 s, more than half of 2.6 s
  // The driver start counts until it is up.
  VCHECK(policy_pays(2048, 256, 100, 0, true, c));               // 16 ms of simulator time, over the floor and over 2 x the card path
  VCHECK(!policy_pays(2048, 256, 100, 0, false, c));             // ... but not while the card has to be started first (0.25 s)
  // A launch that pushes much for little code stays (the round 11 decode: a few hundred MiB for kernels of a few ms).
  VCHECK(!policy_pays(320, 512, 272, 248ull << 20, true, c));    // 14 ms of simulator time against about 48 ms of copies
}

VTEST_MAIN
