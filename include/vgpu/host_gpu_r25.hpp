// Round 25 (docs/card-rows-r25.md, patch 0058): the turbo rows with a card. No driver here: unit tested (tests/unit/test_turbo_card_rows_r25.cpp).
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#include "vgpu/host_gpu_resident.hpp"

namespace vgpu::hostgpu {

// A switch of the round-25 kind: on unless its text is exactly "0".
inline bool r25_switch_on(const char* v) { return !(v && v[0] == '0' && !v[1]); }

// Before the simulator's launch takes the card's chunks back (reset_for_simulator): a Keep::kShared chunk that is not shared now (`shared_now(c)` false: the card
// wrote it, so the pull writes its pages, or the simulator wrote it through the gate) lapses and will be marked again if it is kept; the others stay kShared and
// keep_mark(..., trust_shared) takes them back as kept without a write-protect call. Returns how many stayed kShared; `lapsed` gets how many lapsed.
template <class SharedNow>
uint64_t keep_unshare(Keep& k, SharedNow&& shared_now, uint64_t* lapsed) {
  uint64_t stayed = 0;
  for (uint64_t c = 0; c < k.state.size(); ++c) {
    if (k.state[c] != Keep::kShared) continue;
    if (shared_now(c)) {
      ++stayed;
    } else {
      k.state[c] = Keep::kLapsed;
      ++*lapsed;
    }
  }
  return stayed;
}

}  // namespace vgpu::hostgpu
