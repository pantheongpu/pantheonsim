// Round 36 part Q6 (patch 0180, docs/minib3-r36.md section 6): VGPU_HOST_GPU_TORCHHELP, the card-first admission a library call starts
// brings the helpers the router's card policy brings (on when not set, docs/round36.md; VGPU_HOST_GPU_TORCHHELP=0 or VGPU_HOST_GPU_DEFAULTS=0 turns it off).
//
// VGPU_HOST_GPU_TORCHK (patch 0080) admits a program's launches card-first once a library call ran on the card, and drops the router. The router's own
// card policy turns on BIGCARD, MEMTRACK and MEMTRACK_USER with it (VGPU_HOST_GPU_CARDHELP, patch 0135); this admission did not. vit_b_16's training on
// an RTX PRO 6000: the layer norm's backward kernel has an ENDCOLLECTIVE, is refused without BIGCARD, and every launch of it brings the card's memory
// back: 9 s a step against native's 41 ms.
//
// With the switch ("1") the admission turns the three on, each only where its variable is not set and only with CARDHELP on, and the refusals BIGCARD can
// lift are decided again: a kernel launched before the admission was judged without it, and the table of verdicts keeps the answer for the process.
// It sets MEMTRACK itself and does not leave that to r34kr_card_helpers, so that a tree where the router takes the helpers back when it leaves its card
// policy (VGPU_HOST_GPU_HELPKEEP, patch 0177) keeps them here: the router is gone, and nothing leaves this policy.
// Read through r28_env. No driver in this header (tests/unit/test_turbo_torchhelp_r36.cpp).
#pragma once

#include <cstdint>
#include <cstdlib>

#include "vgpu/host_gpu.hpp"
#include "vgpu/host_gpu_r28_defaults.hpp"

namespace vgpu::hostgpu::r36th {

inline bool on_with(const char* (*get)(const char*)) {
  const char* v = r28_env_with("VGPU_HOST_GPU_TORCHHELP", get);
  return v && v[0] == '1' && !v[1];
}
inline bool on() {
  static const bool o = on_with([](const char* n) -> const char* { return std::getenv(n); });
  return o;
}

// What the admission turns on: a helper is on when it was, or when the user left its variable alone.
struct Helpers {
  bool bigcard = false, memtrack = false, user = false;
};
inline Helpers brought(const Helpers& now, bool bigcard_set, bool memtrack_set, bool user_set) {
  return {now.bigcard || !bigcard_set, now.memtrack || !memtrack_set, now.user || !user_set};
}

// The verdicts BIGCARD may change: refusals for an instruction of class Never. Erased from the table, they are made again at the kernel's next launch.
template <class Table>
uint64_t forget_refused(Table& verdicts) {
  uint64_t n = 0;
  for (auto it = verdicts.begin(); it != verdicts.end();)
    if (!it->second.ok && it->second.rr == TurboRefusal::Never) it = verdicts.erase(it), ++n;
    else ++it;
  return n;
}

}  // namespace vgpu::hostgpu::r36th
