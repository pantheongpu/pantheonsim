// Round 38 part Y (patch 0234, docs/warmbits-r38.md): VGPU_HOST_GPU_WARMBITS, cuBLAS and cuBLASLt calls have the card library's own arithmetic, a shape's first call too (on unless set to 0).
//
// Four ways a product of a program on the card was computed by patch 0029's kernel or the host, which sum in another order than the library:
//  - a new shape's first calls, while a thread had the library load its kernel (VGPU_HOST_GPU_LIBS_WARM, patch 0061). How many was a matter of timing: a first run gave other bits than the card,
//    and other ones each time. Since patch 0125 the load holds the runtime's lock, so the launching thread waited for it anyway;
//  - calls under VGPU_HOST_GPU_LIBS_MIN_WORK (65536 multiply-adds), unless the card held the memory card-first (half of qwen3.5:35b-a3b's products);
//  - calls the measured rule keeps on the host;
//  - calls made while the driver starts.
// With the switch a new shape's first call goes to the library, and in a program whose launches run mostly on the card (on_card) the other three do too; the rule is still asked when more than
// kNear bytes of operands would have to be copied to the card first. A program whose work is not on the card keeps those three on the host: 20000 products of 16 x 16 fed from host memory took
// 1.45 s on the card and 0.22 s on the host (native 1.0 s). A new shape is still put in
// VGPU_HOST_GPU_SAFEWARM's record (patch 0130), so a later run loads it on the driver's start thread, and the time of a shape's first call is a one-time load to the router, not a policy's price.
// Steps aside for VGPU_HOST_GPU_LIBS_WARM set to anything but 0 (the old way is asked for) and for VGPU_HOST_GPU_COLDSTART (patch 0139: its helper needs the old way meanwhile).
// The small ones are offered by the shim while VGPU_HOST_GPU_CARDSTAY's gemm part is on (patch 0166, the default).
// Not changed: calls under the router's CPU policy, the other libraries (VGPU_HOST_GPU_LIBS_SAME forces those too), a minimum work that is set.
// No driver in this header (tests/unit/test_turbo_warmbits_r38.cpp).
#pragma once

#include <cstdint>

#include "vgpu/host_gpu_r28_defaults.hpp"
#include "vgpu/host_gpu_r30_libsame.hpp"

namespace vgpu::hostgpu::r38wb {

inline constexpr uint64_t kNear = 16ull << 20;   // about 1.5 ms of copying; a model that does not fit the card (its weights copied again and again) keeps the measured rule

inline bool on_card(uint64_t on_card, uint64_t simulated) { return on_card > simulated; }

inline bool on(const char* (*get)(const char*)) {
  if (!r30ls::on_value(r28_env_with("VGPU_HOST_GPU_WARMBITS", get))) return false;
  return !r30ls::on_value(get("VGPU_HOST_GPU_LIBS_WARM")) && !r30ls::on_value(r28_env_with("VGPU_HOST_GPU_COLDSTART", get));
}

// Whether a first call of `s` seconds is held (VGPU_HOST_GPU_COLDROUTE, patch 0145): it had the driver finalize the kernel (6.6 s on an RTX PRO 6000), which a later run reads from the
// driver's cache. Plain one-time seconds end a trial that is short beside them (route2's trial_onetime); held ones do not.
inline bool held(bool coldroute, double s, double final_s) { return coldroute && s >= final_s; }

}  // namespace vgpu::hostgpu::r38wb
