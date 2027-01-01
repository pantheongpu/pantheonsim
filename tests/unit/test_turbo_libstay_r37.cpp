// Round 37 part H (patch 0202, docs/spmv-r37.md): VGPU_HOST_GPU_LIBSTAY's switch and rules (vgpu/host_gpu_r37_libstay.hpp). No driver, no card.
#include <map>
#include <string>

#include "vgpu/host_gpu_r37_libstay.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

namespace {
std::map<std::string, std::string> g_env;
const char* env(const char* n) {
  const auto it = g_env.find(n);
  return it == g_env.end() ? nullptr : it->second.c_str();
}
bool with(std::map<std::string, std::string> e) {
  g_env = std::move(e);
  return r37ls::switch_with(env);
}
Lib2Call call(int op, int step = 0, int routine = -1, int family = kL2Sparse) {
  Lib2Call c;
  c.family = family;
  c.op = op;
  c.sk.step = step;
  c.sk.routine = routine;
  return c;
}
}  // namespace

VTEST(off_unless_set_to_1) {
  VCHECK(!with({}) || r28_default_on("VGPU_HOST_GPU_LIBSTAY"));
  VCHECK(!with({{"VGPU_HOST_GPU_DEFAULTS", "0"}}));
  VCHECK(with({{"VGPU_HOST_GPU_LIBSTAY", "1"}}));
  VCHECK(with({{"VGPU_HOST_GPU_LIBSTAY", "1"}, {"VGPU_HOST_GPU_DEFAULTS", "0"}}));
  VCHECK(!with({{"VGPU_HOST_GPU_LIBSTAY", "0"}}));
  VCHECK(!with({{"VGPU_HOST_GPU_LIBSTAY", ""}}));
}

VTEST(a_call_settles_by_its_operands) {
  const r37ls::State card_first{0, true, true, false, false, false, true};
  VCHECK(r37ls::by_operands(true, card_first));
  VCHECK(!r37ls::by_operands(false, card_first));   // (as before the patch: nothing is the card's alone)
  for (int k = 0; k < 6; ++k) {   // each condition is needed
    r37ls::State s = card_first;
    if (k == 0) s.all_on = false;
    if (k == 1) s.settle2 = false;
    if (k == 2) s.verify = true;
    if (k == 3) s.dead = true;
    if (k == 4) s.helper = true;
    if (k == 5) s.started = false;
    VCHECK(!r37ls::by_operands(true, s));
    s.resident = 1;   // ... unless the card holds something: the old rule, whatever else
    VCHECK(r37ls::by_operands(true, s));
    VCHECK(r37ls::by_operands(false, s));
  }
}

VTEST(only_calls_that_write_no_host_memory_are_queued) {
  using namespace r36sk;
  VCHECK(r37ls::queues(call(kL2SpMV)));
  VCHECK(r37ls::queues(call(kL2SpMM)));
  for (int r : {kSpMV, kSpMM, kSDDMM, kToDense}) VCHECK(r37ls::queues(call(kL2SpKeep, kOnce, r)));
  for (int r : {kToSparseCount, kToSparse}) VCHECK(!r37ls::queues(call(kL2SpKeep, kOnce, r)));   // (a count comes back)
  VCHECK(r37ls::queues(call(kL2SpKeep, kTriSolve)));
  VCHECK(r37ls::queues(call(kL2SpKeep, kCopy)));
  for (int s : {kGemmKeep, kGemmCopy, kTriKeep, kTriUpdate, kRelease}) VCHECK(!r37ls::queues(call(kL2SpKeep, s)));
  VCHECK(!r37ls::queues(call(kL2SpGemm)));
  VCHECK(!r37ls::queues(call(kL2SpMV, 0, -1, kL2Solver)));   // (another family's operation of the same number)
}

VTEST(the_queue_rule_is_asked_as_for_a_transform) {
  const Lib2Call mv = call(kL2SpMV), ge = call(kL2SpGemm);
  VCHECK_EQ(r37ls::queue_family(mv, mv.family, true), static_cast<int32_t>(kL2Fft));
  VCHECK_EQ(r37ls::queue_family(mv, mv.family, false), static_cast<int32_t>(kL2Sparse));
  VCHECK_EQ(r37ls::queue_family(ge, ge.family, true), static_cast<int32_t>(kL2Sparse));
}

VTEST_MAIN
