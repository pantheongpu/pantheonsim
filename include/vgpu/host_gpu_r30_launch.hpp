// Round 30 part A (patch 0100, docs/launch-r30.md): the fixed cost of the card path per launch and per library call, VGPU_HOST_GPU_LAUNCH=1.
//
// Measured under the 0090 defaults on the A10G (mini-B decode, VGPU_HOST_GPU_ALL=1): per token 1,875 card launches, 3,245 cuCtxSetCurrent, no dlsym
// (0081's kept answer is in the defaults); the two waits around each cuBLAS call are round 30 part F's (0105, VGPU_HOST_GPU_LIBQ). With the switch on:
//  1. cuCtxSetCurrent is not called again on a thread whose current context is already the one asked for (a per-thread note of the last context
//     this stack made current there; nothing else in the process changes the card's current context: no push, pop, release or reset);
//  2. the walk over every keep entry before a card launch (settle_keeps_for_launch, and r28launchq_steady's test) is not made when the last walk left
//     no entry with kept chunks and keep_mark has marked nothing since: the walk would change nothing (host_gpu_r30_launch_members.inc).
// Nothing here changes which side runs a launch or a call, nor the arguments or the order of anything on the card: the card's bits are the same.
// No driver, no card in this header: unit tested (tests/unit/test_turbo_launch_r30.cpp).
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "vgpu/host_gpu_r28_defaults.hpp"   // r28_env (VGPU_HOST_GPU_DEFAULTS=0 turns this off too, if a fold lists it)

namespace vgpu::hostgpu::r30launch {

// Off unless the text is exactly "1" (the rule for a new switch).
inline bool switch_on(const char* v) { return v && v[0] == '1' && !v[1]; }
inline bool env_on() {
  static const bool on = switch_on(r28_env("VGPU_HOST_GPU_LAUNCH"));
  return on;
}

// ---- 1. cuCtxSetCurrent ----
// The note is per thread and holds the last context this stack made current on it (made: the driver answered 0). A context of another runtime (several
// simulated devices) differs from the note, so the call is made.
class CurrentNote {
 public:
  // `real(ctx)` is the driver's cuCtxSetCurrent; *skipped says whether it was not called.
  template <class Set>
  static int set(void* ctx, Set&& real, bool* skipped) {
    void*& last = slot();
    if (ctx && last == ctx) {
      *skipped = true;
      return 0;
    }
    *skipped = false;
    const int r = real(ctx);
    last = r == 0 ? ctx : nullptr;
    return r;
  }
  static void forget() { slot() = nullptr; }
  static void* const* note() { return &slot(); }   // (patch 0204: this thread's, to be compared later)

 private:
  static void*& slot() {
    static thread_local void* ctx = nullptr;
    return ctx;
  }
};

// What the items did (the exit line).
struct Counts {
  uint64_t setcur_skipped = 0, setcur_made = 0, walks = 0, walks_skipped = 0;
};
inline void summary_line(bool on, const Counts& c, char* out, size_t n) {
  const auto ull = [](uint64_t v) { return static_cast<unsigned long long>(v); };
  std::snprintf(out, n, "host_gpu_launch: on=%d setcur_skipped=%llu setcur_made=%llu keep_walks=%llu keep_walks_skipped=%llu", on ? 1 : 0, ull(c.setcur_skipped),
                ull(c.setcur_made), ull(c.walks), ull(c.walks_skipped));
}

}  // namespace vgpu::hostgpu::r30launch
