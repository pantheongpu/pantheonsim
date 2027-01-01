// Round 30 part F (patch 0105, docs/torchk-r30.md): VGPU_HOST_GPU_LIBQ's switch and the rule of vgpu/host_gpu_r30_libq.hpp: which library calls on the
// card are queued behind the launches instead of waited for. No driver, no card (the card side is nvidia/tests/e2e/run_host_gpu_r30_libq_stub.sh, with
// the stand-in driver and library).
#include <map>
#include <string>

#include "vgpu/host_gpu_r28_launchq.hpp"
#include "vgpu/host_gpu_r30_libq.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

namespace {
std::map<std::string, std::string> g_env;
const char* env(const char* n) {
  const auto it = g_env.find(n);
  return it == g_env.end() ? nullptr : it->second.c_str();
}
R30LibqSwitches with(std::map<std::string, std::string> e) {
  g_env = std::move(e);
  return r30libq_switches(env);
}
}  // namespace

VTEST(the_switch_on_by_default_and_as_asked) {
  VCHECK(with({}).on);   // (0090's list from the round 30 fold, docs/fold-r30.md: on when not set, and LIB2 with it)
  VCHECK(with({}).lib2);
  VCHECK(with({{"VGPU_HOST_GPU_DEFAULTS", "1"}}).on);
  VCHECK(!with({{"VGPU_HOST_GPU_DEFAULTS", "0"}}).on);
  VCHECK(!with({{"VGPU_HOST_GPU_DEFAULTS", "off"}}).on);
  VCHECK(!with({{"VGPU_HOST_GPU_LIBQ", "0"}}).on);
  VCHECK(!with({{"VGPU_HOST_GPU_LIBQ", ""}}).on);
  VCHECK(with({{"VGPU_HOST_GPU_LIBQ", "1"}}).on);
  VCHECK(with({{"VGPU_HOST_GPU_LIBQ", "1"}, {"VGPU_HOST_GPU_DEFAULTS", "0"}}).on);   // (a value that is set is the value)
  VCHECK(r28_default_on("VGPU_HOST_GPU_LIBQ"));
}

VTEST(only_narrow_product_calls_that_the_launch_queue_would_queue) {
  const R30LibqSwitches on = with({{"VGPU_HOST_GPU_LIBQ", "1"}}), off = with({{"VGPU_HOST_GPU_LIBQ", "0"}});
  VCHECK(r30libq_queues(on, LibCall::kGemm, true, false, true));
  VCHECK(r30libq_queues(on, LibCall::kLt, true, false, true));
  VCHECK(!r30libq_queues(off, LibCall::kGemm, true, false, true));
  VCHECK(!r30libq_queues(on, LibCall::kTrsm, true, false, true));   // (patch 0092's solves: their own path)
  VCHECK(!r30libq_queues(on, 0, true, false, true));
  VCHECK(!r30libq_queues(on, LibCall::kGemm, false, false, true));  // (not narrow: the old settle pulls everything back first)
  VCHECK(!r30libq_queues(on, LibCall::kGemm, true, true, true));    // (verify: the result comes back to be compared)
  VCHECK(!r30libq_queues(on, LibCall::kGemm, true, false, false));  // (the launch queue would not queue a product now)
}

VTEST(patch_0073s_calls_under_the_sub_switch) {
  const R30LibqSwitches on = with({{"VGPU_HOST_GPU_LIBQ", "1"}}), no2 = with({{"VGPU_HOST_GPU_LIBQ", "1"}, {"VGPU_HOST_GPU_LIBQ_LIB2", "0"}});
  VCHECK(on.lib2 && !no2.lib2 && with({}).lib2);
  for (int32_t f : {kL2Conv, kL2Norm, kL2Fft}) {
    VCHECK(r30libq_queues_lib2(on, f, true, false, true));
    VCHECK(!r30libq_queues_lib2(no2, f, true, false, true));
    VCHECK(!r30libq_queues_lib2(with({{"VGPU_HOST_GPU_LIBQ", "0"}}), f, true, false, true));
    VCHECK(!r30libq_queues_lib2(on, f, false, false, true));
    VCHECK(!r30libq_queues_lib2(on, f, true, true, true));
    VCHECK(!r30libq_queues_lib2(on, f, true, false, false));
  }
  VCHECK(!r30libq_queues_lib2(on, kL2Solver, true, false, true));   // (their runs read results back for their own use)
  VCHECK(!r30libq_queues_lib2(on, kL2Sparse, true, false, true));
  VCHECK(r30libq_queues(no2, LibCall::kGemm, true, false, true));    // (0061's products stay under LIBQ alone)
}

VTEST(the_launch_queue_answer_it_takes) {
  // r28q::product_queued(LAUNCHQ, patch 0062's batching (VGPU_HOST_GPU_BATCH), verify run, several simulated devices): what lib_call passes in.
  VCHECK(r28q::product_queued(true, true, false, false));
  VCHECK(!r28q::product_queued(false, true, false, false));
  VCHECK(!r28q::product_queued(true, false, false, false));
  VCHECK(!r28q::product_queued(true, true, true, false));
  VCHECK(!r28q::product_queued(true, true, false, true));
  // and when a queued call still waits first: a due write map, or no launch queue at all
  VCHECK(!r28q::product_settles_first(true, false));
  VCHECK(r28q::product_settles_first(true, true));
  VCHECK(r28q::product_settles_first(false, false));
}

VTEST_MAIN
