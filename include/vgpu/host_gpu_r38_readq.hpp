// Round 38 part D (patch 0220, docs/ptdecode-r38.md), VGPU_HOST_GPU_READQ: a program's small read is queued behind the launches it follows.
//
// PyTorch's tensor.item(), nonzero and `int(t)` read a few bytes the last launches wrote. Such a read waited for the card first and then asked for the copy: two round trips
// to the card, one after the other (22.7 us behind four short launches on an RTX PRO 6000; docs/ptdecode-r38-data/readorder.tsv). The real driver's order is the copy queued on the default stream, behind every
// launch, and one wait for both (18.8 us). With the switch on the read is made in that order. The launches' own failures are still met at the wait, before the read is answered.
//
// Only a read VGPU_HOST_GPU_LAUNCHPATH answers with its own bytes (r28pf_read, all launches the card's) comes here. No driver and no card in this header:
// tests/unit/test_turbo_readq_r38.cpp.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "vgpu/host_gpu_r28_defaults.hpp"

namespace vgpu::hostgpu::r38rq {

inline bool on_with(const char* (*get)(const char*)) {
  const char* v = r28_env_with("VGPU_HOST_GPU_READQ", get);
  return v && v[0] == '1' && !v[1];
}

struct Ask {
  bool on = false;
  bool inflight = false;   // launches are queued on the card and not waited for (nothing to join otherwise: one copy, no wait)
  bool map_due = false;    // the wait has a write map to read, which may change what the card holds: waited for before the copy
  bool helper = false;     // the card is another process's (patch 0158): its copies go through shared memory
};
inline bool queued(const Ask& a) { return a.on && a.inflight && !a.map_due && !a.helper; }

struct Stats {
  uint64_t queued = 0, refused = 0;
};
inline void line(const Stats& s, char* out, size_t n) {
  std::snprintf(out, n, "host_gpu_readq: on=1 queued=%llu refused=%llu", static_cast<unsigned long long>(s.queued), static_cast<unsigned long long>(s.refused));
}

}  // namespace vgpu::hostgpu::r38rq
