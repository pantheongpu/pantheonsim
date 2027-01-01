// Round 29 part C (patch 0093, docs/thin-r29.md): the program's copies into and inside memory the card holds, done on the card, in the card's order.
//
// With card-resident memory a cudaMemcpy host-to-device into a chunk the card holds went: wait for everything queued on the card (settle:
// cuCtxSynchronize), the card's chunk back into the simulator's memory (cuMemcpyDtoH of 64 KiB, the gate's pull), the program's bytes into the
// simulator's chunk, and the chunk back to the card before the next card launch or graph (the push). llama-server writes a few small inputs between
// the CUDA graphs of every token (qwen3.5:4b: about four graphs a token on the RTX PRO 6000), so each graph waited for the one before it to end and the
// card idled while the stack copied. With VGPU_HOST_GPU_THIN=1 such a copy is one cuMemcpyHtoDAsync on the card's default stream, after the work
// already queued there (every card launch, graph and library call of the runtime is on that stream), with no wait; the chunks stay the card's and
// a chunk both sides held becomes the card's alone (the simulator's copy is stale). A device-to-device copy whose two ranges the card holds is the
// same: one cuMemcpyDtoDAsync on that stream.
// No driver, no card in this header: what is decided, unit tested (tests/unit/test_turbo_thin_r29.cpp).
#pragma once

#include <cstdint>
#include <cstdlib>
#include "vgpu/host_gpu_r36_prefill.hpp"   // (round 36 part K5: VGPU_HOST_GPU_PRINTQ)
#include <unordered_set>   // (the runtime's members: chunks written and pulled back)

#include "vgpu/host_gpu.hpp"   // Where
#include "vgpu/host_gpu_r36_cardstay.hpp"   // (round 36 part C4, patch 0166: a pulled chunk's bar)
#include "vgpu/host_gpu_r36_cardmem.hpp"   // (round 36 part V7, patch 0185)
#include "vgpu/host_gpu_r28_defaults.hpp"   // (round 29 fold: on when not set while VGPU_HOST_GPU_ALL is on)

namespace vgpu::hostgpu::r29thin {

// A write map still to be read (queued recorded launches) is no reason to refuse: before the replay every chunk the simulator held was pushed (Both),
// the map read later only turns chunks into Card, and a chunk this copy wrote is Card already, so the two agree.

// Off unless the text is exactly "1" (the rule for a new switch).
inline bool switch_on(const char* v) { return v && v[0] == '1' && !v[1]; }
inline bool env_on() {
  static const bool on = switch_on(r28_env("VGPU_HOST_GPU_THIN"));
  return on;
}

// What the runtime is when the copy is asked for.
struct Ask {
  bool on = false;          // the switch
  bool turbo = false, resident = false;
  bool verify = false, dead = false, sample_copy = false;   // a verify run's truth is the simulator's memory; a failed card; a sample's copy never calls the driver
  bool lazy = false;        // part P's lazy pulls (a chunk of theirs says Host while the card holds it)
  uint64_t len = 0;
};
inline bool wanted(const Ask& a) { return a.on && a.turbo && a.resident && !a.verify && !a.dead && !a.sample_copy && !a.lazy && a.len; }

// The chunks [first, last] of one allocation may be written on the card when the card holds every one of them (Card or Both). A chunk the simulator
// alone holds (Host) has a stale copy on the card, or none: the old way.
template <class At>
inline bool card_holds(uint64_t first, uint64_t last, uint64_t chunks, At&& at) {
  if (first > last || last >= chunks) return false;
  for (uint64_t c = first; c <= last; ++c)
    if (at(c) == Where::Host) return false;
  return true;
}

// [addr, addr + len) lies inside the allocation [base, base + size).
inline bool inside(uint64_t base, uint64_t size, uint64_t addr, uint64_t len) { return len && addr >= base && addr - base < size && len <= size - (addr - base); }

// After the card wrote [first, last]: every chunk is the card's alone (a Both chunk's simulator copy no longer equals the card's).
template <class At, class Set>
inline uint64_t mark_written(uint64_t first, uint64_t last, At&& at, Set&& set) {
  uint64_t changed = 0;
  for (uint64_t c = first; c <= last; ++c)
    if (at(c) == Where::Both) {
      set(c, Where::Card);
      ++changed;
    }
  return changed;
}

// ---- the shim's calls (nvidia/src/runtime_api.cpp cudaMemcpy_body), answered by the host-GPU runtime (src/runtime/host_gpu_r29_thin.inc) ----
// A host-to-device copy of `len` bytes from `src` to [dst, dst + len) of `mem`: true when the copy is queued on the card (the program's buffer may be
// reused at once: the driver stages a pageable source before it returns); false: nothing was done, and the caller copies the old way.
bool write_direct(const void* mem, uint64_t dst, const void* src, uint64_t len);
// A device-to-device copy within `mem` (one device): true when queued on the card; false: nothing was done.
bool copy_direct(const void* mem, uint64_t dst, uint64_t src, uint64_t len);

}  // namespace vgpu::hostgpu::r29thin
