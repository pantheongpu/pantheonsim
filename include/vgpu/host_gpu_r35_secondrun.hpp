// Round 35 part F (patch 0150, docs/secondrun-r35.md): VGPU_HOST_GPU_SECONDRUN (patch 0132) only on a card whose driver finalizes code.
//
// 0132's helper exists for one driver behaviour: on sm_100 and later a CUDA 13 cubin carries Mercury sections that the driver finalizes at load,
// within a per-process budget of about 112 MiB (docs/secondrun-r34.md section 1), so code a run could not finalize is finished by the helper for
// the next run. On an older card there is nothing to finalize: its cubins are plain SASS (no Mercury section, so 0132 notes no image), and the
// card cuBLAS's kernels are SASS the driver loads as they are. Part K's shape replay did not look at the card, though: on the A10G (sm_86)
// mini-B with SECONDRUN=1 noted 213 cuBLAS shapes in run 1 and started a helper that replayed them all for nothing (docs/secondrun-r35.md).
// With this patch the switch counts only on a card of sm_100 or later: below it, no note, no queue and no helper, the same as the switch off.
// The card's model is known once the start thread has run (host_known); asked before that, the answer waits (not cached).
// VGPU_HOST_GPU_SECONDRUN=all skips the gate.
#pragma once

#include <cstring>

#include "vgpu/host_gpu_r28_defaults.hpp"

namespace vgpu::hostgpu::r35sr {

// The first card architecture whose driver finalizes Mercury code (sm_100: B200; sm_103, sm_110, sm_120 and sm_121 after it). [documented for the
// Mercury sections: CUDA 13 cubins for sm_100+; the finalize budget measured on sm_120 only, docs/secondrun-r34.md]
inline constexpr int kFirstFinalizingSm = 100;

enum class Card { kWait, kYes, kNo };
// known: the card's model is read (Impl::host_known); sm: its major*10+minor (Impl::host_sm).
inline Card card_finalizes(bool known, int sm) {
  if (!known) return Card::kWait;
  return sm >= kFirstFinalizingSm ? Card::kYes : Card::kNo;
}

// VGPU_HOST_GPU_SECONDRUN=all: on whatever the card (the helper's own measurements on an older card, and tests); any other "on" value is gated.
inline bool any_card_value(const char* v) { return v && std::strcmp(v, "all") == 0; }
inline bool any_card() { return any_card_value(r28_env("VGPU_HOST_GPU_SECONDRUN")); }

}  // namespace vgpu::hostgpu::r35sr
