// Round 28 part AA (patch 0083, docs/prefill120-r28.md): a program's device-to-host copy answered by the card itself.
//
// With card-resident memory a cudaMemcpy from device memory the card alone holds went three ways: the card's bytes into the pull buffer (cuMemcpyDtoH),
// from there into the simulator's chunks (the chunks become Both), and from the chunks into the program's buffer. llama-server reads a sequence's state
// back after every prompt (its context checkpoint) and before the next one (its prompt cache): on an RTX PRO 6000 that was 62 of the 104 ms of a warm
// 63-token prefill of qwen3.5:4b. With VGPU_HOST_GPU_PREFILL120=1 such a copy is one cuMemcpyDtoH into the program's buffer; no chunk changes state
// (the card's stay the card's: a later access of the simulator's pulls them as before) and the simulator's memory is not written.
// No driver, no card in this header: what is decided, unit tested (tests/unit/test_turbo_prefill120_r28.cpp).
#pragma once

#include <cstdint>
#include <cstdlib>

#include "vgpu/host_gpu.hpp"   // Where

namespace vgpu::hostgpu::r28pf {

// Off unless the text is exactly "1" (round 28's rule for a new switch).
inline bool switch_on(const char* v) { return v && v[0] == '1' && !v[1]; }

// VGPU_HOST_GPU_PREFILL120_MIN: the smallest copy (bytes) taken this way. A smaller one goes the old way, where its chunk comes back whole once and the
// reads after it are memory copies: a program that reads many small pieces of one chunk would otherwise pay a driver call for each.
constexpr uint64_t kMinBytes = 64 * 1024;
inline uint64_t min_bytes(const char* v) {
  if (!v || !*v) return kMinBytes;
  char* end = nullptr;
  const unsigned long long n = std::strtoull(v, &end, 10);
  return end == v || *end || n == 0 ? kMinBytes : n;
}

// What the runtime is, when the copy is asked for.
struct Ask {
  bool on = false;        // the switch
  bool turbo = false, resident = false;
  bool verify = false, dead = false, sample_copy = false;   // a verify run reads the simulator's memory; a failed card; a sample's copy never calls the driver
  bool lazy = false;      // part P's lazy pulls are running (a chunk of theirs says Host while the card holds it: theirs to answer)
  uint64_t len = 0, min = kMinBytes;
};
inline bool wanted(const Ask& a) { return a.on && a.turbo && a.resident && !a.verify && !a.dead && !a.sample_copy && !a.lazy && a.len >= a.min; }

// The chunks [first, last] of one allocation: the card may answer the copy when it holds every one of them (Card or Both; a chunk the simulator alone
// holds has a stale copy on the card, or none) and the old way would have had to pull (at least one is the card's alone: when all are Both the
// simulator's memory answers with one memory copy and no driver call). `at(c)` is the chunk's Where.
template <class At>
inline bool card_answers(uint64_t first, uint64_t last, uint64_t chunks, At&& at) {
  if (first > last || last >= chunks) return false;
  bool card = false;
  for (uint64_t c = first; c <= last; ++c) {
    const Where w = at(c);
    if (w == Where::Host) return false;
    card |= w == Where::Card;
  }
  return card;
}

// [addr, addr + len) lies inside the allocation [base, base + size).
inline bool inside(uint64_t base, uint64_t size, uint64_t addr, uint64_t len) { return len && addr >= base && addr - base < size && len <= size - (addr - base); }

// ---- the shim's call (nvidia/src/runtime_api.cpp cudaMemcpy_body), answered by the host-GPU runtime (src/runtime/host_gpu_r28_prefill.inc) ----
// A device-to-host copy of [src, src + len) of `mem` into `dst`: true when the card wrote the bytes into `dst` (the copy is done); false: nothing was
// written that the caller may keep, and it copies the old way (MemoryManager::read), which also meets any error.
bool read_direct(const void* mem, uint64_t src, void* dst, uint64_t len);

}  // namespace vgpu::hostgpu::r28pf
