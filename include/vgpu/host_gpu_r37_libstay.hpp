// Round 37 part H (patch 0202, docs/spmv-r37.md): VGPU_HOST_GPU_LIBSTAY, a program that only calls the card's libraries keeps its results on the card (off
// unless set).
//
// Patch 0079 leaves a library call's results on the card, and patch 0105 queues a call behind the ones before it, only while the card already holds memory
// alone (card_resident_count > 0). A launch of the program's makes that so. A program whose steps are library calls and nothing else (a sparse product, a dot,
// a triangular solve: an iterative solver) never gets there: every call waited for the card twice and copied its result back, 0.14 ms beside a 0.06 ms step.
// With the switch, two things change while the driver is up and the card-first admission is on (all_on: patch 0080 turns it on at the first library call the card computes):
//   * a call settles by its operands although the card holds nothing alone yet: its result stays there, and the program's next read brings it back;
//   * the cuSPARSE calls that write no host memory (SpMV, SpMM, sampled products, sparse to dense, a solve after its analysis, a copy) are queued, as
//     patch 0185's part `queue` does for some of them.
// Not in a verify run, not while the runtime computes in patch 0158's helper process. No driver here: tests/unit/test_turbo_libstay_r37.cpp.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "vgpu/host_gpu_r28_defaults.hpp"
#include "vgpu/host_gpu_r28_libs2.hpp"
#include "vgpu/host_gpu_r30_libq.hpp"

namespace vgpu::hostgpu::r37ls {

inline bool switch_with(const char* (*get)(const char*)) {
  const char* v = r28_env_with("VGPU_HOST_GPU_LIBSTAY", get);
  return v && v[0] == '1' && !v[1];
}
inline bool on() {
  static const bool b = switch_with([](const char* n) -> const char* { return std::getenv(n); });
  return b;
}

// Whether a library call is settled by its operands (patch 0079's `narrow`): the card holds something alone, or the switch's case above.
struct State {
  int32_t resident = 0;       // allocations with a valid card copy
  bool all_on = false, settle2 = false, verify = false, dead = false, helper = false;
  bool started = false;       // the driver is up. Memory the card holds alone implies it, all_on does not: a refused call would go back to the host through functions not there yet
};
inline bool by_operands(bool on, const State& s) {
  return s.resident > 0 || (on && s.started && s.all_on && s.settle2 && !s.verify && !s.dead && !s.helper);
}

// The cuSPARSE calls that may be queued: their results are device memory only, and what the runtime keeps of them is released behind the queue.
inline bool queues(const Lib2Call& c) {
  if (c.family != kL2Sparse) return false;
  if (c.op == kL2SpMV || c.op == kL2SpMM) return true;
  if (c.op != kL2SpKeep) return false;
  using namespace r36sk;
  if (c.sk.step == kTriSolve || c.sk.step == kCopy) return true;
  return c.sk.step == kOnce && (c.sk.routine == kSpMV || c.sk.routine == kSpMM || c.sk.routine == kSDDMM || c.sk.routine == kToDense);
}
// The family VGPU_HOST_GPU_LIBQ's rule is asked about: a call named above is answered as a cuFFT transform is (patch 0185 does the same).
inline int32_t queue_family(const Lib2Call& c, int32_t family, bool on) { return on && queues(c) ? static_cast<int32_t>(kL2Fft) : family; }

// Whether a shim's wait before an offered call leaves the queued work alone (patch 0185's shim_queues, for this switch).
inline bool shim_queues() {
  static const bool b = [] {
    const auto get = [](const char* n) -> const char* { return std::getenv(n); };
    const char* v = get("VGPU_HOST_GPU");
    const R30LibqSwitches q = r30libq_switches(get);
    return v && !std::strcmp(v, "turbo") && q.on && q.lib2 && on();
  }();
  return b;
}

}  // namespace vgpu::hostgpu::r37ls
