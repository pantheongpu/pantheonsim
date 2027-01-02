// Round 39 part G (patch 0252, docs/route-r39.md): VGPU_HOST_GPU_FLOORAGAIN (vgpu/host_gpu_r35_settle.hpp): a keep remembered before the kernel was measured does not answer
// once its measured time passes the size floor. No driver, no card.
#include <cstring>

#include "vgpu/host_gpu.hpp"
#include "vgpu/host_gpu_r34_krent.hpp"
#include "vgpu/host_gpu_r35_settle.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

static const char* g_v = nullptr;
static const char* g_defaults = nullptr;
static const char* fake(const char* n) {
  if (!std::strcmp(n, "VGPU_HOST_GPU_FLOORAGAIN")) return g_v;
  if (!std::strcmp(n, "VGPU_HOST_GPU_DEFAULTS")) return g_defaults;
  return nullptr;
}

VTEST(the_switch_is_read_through_r28_env) {
  g_v = g_defaults = nullptr;
  VCHECK(r35st::flooragain_with(fake) == r28_default_on("VGPU_HOST_GPU_FLOORAGAIN"));
  g_defaults = "0";
  VCHECK(!r35st::flooragain_with(fake));
  g_v = "1";
  VCHECK(r35st::flooragain_with(fake));
  g_v = "0";
  g_defaults = nullptr;
  VCHECK(!r35st::flooragain_with(fake));
  g_v = nullptr;
}

VTEST(an_entry_answers_as_its_name_does) {
  SimTimeTable t;
  void* e = t.entry_of("k");
  VCHECK(!SimTimeTable::predict_at(nullptr, 4));
  VCHECK(!SimTimeTable::predict_at(e, 4) && !t.predict("k", 4));
  for (double s : {0.02, 0.01, 0.03}) {
    SimTimeTable::record_at(e, 4, s);
    VCHECK(SimTimeTable::predict_at(e, 8) == t.predict("k", 8));
  }
  VCHECK(SimTimeTable::predict_at(e, 8).has_value());
}

VTEST(a_remembered_keep_ends_when_the_kernel_is_measured_long) {
  SimTimeTable t;
  void* e = t.entry_of("k");
  const double bound = 0.005;
  VCHECK(r35st::keep_stands(true, bound, e, 4));    // not measured
  SimTimeTable::record_at(e, 4, 0.05);
  VCHECK(r35st::keep_stands(true, bound, e, 4));    // one short sample says nothing yet
  SimTimeTable::record_at(e, 4, 0.05);
  VCHECK(!r35st::keep_stands(true, bound, e, 4));   // 50 ms, twice: the floor is asked
  VCHECK(r35st::keep_stands(false, bound, e, 4));   // without the switch: as before
  VCHECK(r35st::keep_stands(true, 0, e, 4));        // SIMFLOOR off
}

VTEST(one_long_sample_is_enough_and_short_kernels_stay) {
  SimTimeTable t;
  void* slow = t.entry_of("slow");
  SimTimeTable::record_at(slow, 4, 4.3);
  VCHECK(!r35st::keep_stands(true, 0.005, slow, 4));
  void* quick = t.entry_of("quick");
  for (int i = 0; i < 100; ++i) SimTimeTable::record_at(quick, 4, 1e-4);
  VCHECK(r35st::keep_stands(true, 0.005, quick, 4));
}

VTEST(the_cost_test_takes_the_measured_time) {
  const Costs c;
  const double bound = 0.005;
  VCHECK(!policy_pays(1, 256, 20, 4096, true, c));                           // the code alone: a loop counts once
  VCHECK(r35st::measured_pays(bound, 0.023, 4096, true, 0, c));              // 23 ms measured
  VCHECK(!r35st::measured_pays(bound, 0.004, 4096, true, 0, c));             // under the floor's bound
  VCHECK(!r35st::measured_pays(bound, std::nullopt, 4096, true, 0, c));
  VCHECK(!r35st::measured_pays(0, 0.023, 4096, true, 0, c));                 // SIMFLOOR off
  VCHECK(!r35st::measured_pays(bound, 0.023, uint64_t{4} << 30, true, 0, c));   // 4 GiB to move each way
  VCHECK(c.start_cost_s > 0.1);
  VCHECK(!r35st::measured_pays(bound, 0.023, 4096, false, 0, c));            // one such launch does not pay for the driver's start
  VCHECK(r35st::measured_pays(bound, 0.023, 4096, false, c.start_cost_s, c));   // after as much in the simulator it does
}

VTEST_MAIN

// aligned-types: 1,000 launches of 22 ms, 48 MiB in and 48 MiB out. One launch does not pay for the memory both ways; its kernel's own rent does.
VTEST(a_kernel_that_does_not_pay_by_the_launch_is_priced_with_its_own_rent) {
  const Costs c;
  const double bound = 0.005;
  const uint64_t bytes = uint64_t{96} << 20;
  VCHECK(!r35st::measured_pays(bound, 0.022, bytes, true, 0, c));
  VCHECK(r35st::rents(true, bound, 0.022));
  VCHECK(!r35st::rents(false, bound, 0.022));         // the switch off
  VCHECK(!r35st::rents(true, bound, 0.004));          // under the floor's bound
  VCHECK(!r35st::rents(true, bound, std::nullopt));   // not measured yet
  r34mp::Rent rent;
  int kept = 0;
  while (kept < 100 && r34krent::price(4096, 256, 40, bytes, bytes, 0.022, 4e9, true, c, &rent).keep) ++kept;
  VCHECK(kept < 5);
}
