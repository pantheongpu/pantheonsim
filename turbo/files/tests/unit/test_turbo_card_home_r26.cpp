// Round 26, part home (patch 0064, docs/card-home-r26.md): what the launch path's bookkeeping decides with patch 0062's queued launches: which allocations
// a push walks, when the noted list is dropped, when a cached card function is the launch's, and when the program's synchronize waits for the card. No
// driver, no card (the launch path itself is tested with the stand-in driver in nvidia/tests/e2e/run_host_gpu_multi_stub.sh, step 13).
#include <cstdint>
#include <cstring>

#include "vgpu/host_gpu_r26_home.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

VTEST(the_noted_list_is_walked_only_when_vouched_for) {
  VCHECK(!home_walk_all(true, 7, 7));   // noted in this epoch
  VCHECK(home_walk_all(true, 6, 7));    // an entry came or went since
  VCHECK(home_walk_all(true, 0, 1));    // dropped (a full list sets the epoch to 0)
  VCHECK(home_walk_all(false, 7, 7));   // VGPU_HOST_GPU_HOME_FAST=0: every allocation, as before
}

VTEST(a_list_longer_than_twice_the_tracked_count_is_dropped) {
  VCHECK(!home_list_full(0, 0));
  VCHECK(!home_list_full(64, 0));
  VCHECK(home_list_full(65, 0));
  VCHECK(!home_list_full(2 * 1000 + 64, 1000));
  VCHECK(home_list_full(2 * 1000 + 65, 1000));
}

VTEST(a_cached_function_is_the_launchs_only_with_its_module_and_name) {
  int m1 = 0, m2 = 0;
  const char* a = "_Z6kernelPf";
  const char* b = "_Z6kernelPi";
  VCHECK(home_fn_same(&m1, &m1, std::strlen(a), a, std::strlen(a), a));
  VCHECK(!home_fn_same(&m1, &m2, std::strlen(a), a, std::strlen(a), a));   // another module at the same EntryFn address
  VCHECK(!home_fn_same(&m1, &m1, std::strlen(a), a, std::strlen(b), b));   // another kernel
  VCHECK(!home_fn_same(&m1, &m1, std::strlen(a), a, 3, a));                // a prefix is not the name
}

VTEST(the_programs_synchronize_waits_only_for_queued_work) {
  VCHECK(!home_sync_settles(false, false));
  VCHECK(home_sync_settles(true, false));
  VCHECK(home_sync_settles(false, true));
  VCHECK(home_sync_settles(true, true));
}

VTEST_MAIN
