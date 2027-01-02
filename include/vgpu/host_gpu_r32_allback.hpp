// Round 32 part C (patch 0119, docs/allback-r32.md): VGPU_HOST_GPU_ALLBACK, all-card backs off when it is losing. Off unless set; read through
// r28_env, so 0090 may turn it on by name.
//
// What it is for (docs/sm120-r31.md section 4.2): under VGPU_HOST_GPU_ALL every launch the card can run goes there, and `fit_send` ignores the side
// rule (section 29, SideChanges) because the size policy stays active. A program whose launches alternate between kernels the card runs and kernels
// it refuses (simulated nvidia/a10g on an sm_120 card: cub's select kernel and gatherTopK refused as class never) then moves its memory at every
// change, and nothing stops it: mini-Ergo B 955-1,100 s under ALL against 7-10 s under the defaults.
//
// With the switch on, under ALL, once the changes of side number at least kMinChanges, at least one per kPerChanges launches on the card, and the side
// rule says they cost (SideChanges::paying), all-card admission ends for the rest of the process: the size rules decide what follows, as without ALL.
// The router's card policy and the torchk engagement do not turn it on again. Nothing else changes: the helpers ALL brought (BIGCARD, MEMTRACK, ...)
// keep their values.
//
// VGPU_HOST_GPU_ALLBACK=cpu backs off further, to the CPU side: from then on every launch, cuBLAS product, card operation and graph replay stays on
// the host (the router's kCpu unit, r27_cpu), whatever the size rules would say. Measured reason (docs/allback-r32.md): with =1 the card's cuBLAS and
// the held products keep the memory on the card after the back-off, and every simulator launch that follows pays a memtrack flip.
// Pure rule and switch reading; no driver, no device (tests/unit/test_turbo_allback_r32.cpp).
#pragma once

#include <cstdint>
#include <cstring>

#include "vgpu/host_gpu_r28_defaults.hpp"

namespace vgpu::hostgpu::r32allback {

inline constexpr uint64_t kMinChanges = 64;    // at least this many changes of side ...
inline constexpr uint64_t kPerChanges = 100;   // ... and at least 1 per this many launches on the card (1%)

// Off unless set to something other than "", "0" or "off"; "cpu" is on, backing off to the CPU side.
inline bool on_value(const char* v) { return v && *v && std::strcmp(v, "0") != 0 && std::strcmp(v, "off") != 0; }
inline bool cpu_value(const char* v) { return v && std::strcmp(v, "cpu") == 0; }
inline bool cpu_on(const char* (*get)(const char*)) { return cpu_value(r28_env_with("VGPU_HOST_GPU_ALLBACK", get)); }
inline bool cpu_on() { return cpu_value(r28_env("VGPU_HOST_GPU_ALLBACK")); }
inline bool switch_on(const char* (*get)(const char*)) { return on_value(r28_env_with("VGPU_HOST_GPU_ALLBACK", get)); }
inline bool switch_on() { return on_value(r28_env("VGPU_HOST_GPU_ALLBACK")); }

// Whether all-card admission ends now. `changes` and `paying` are SideChanges' (changes of side, paying()), `card_launches` the launches that ran on
// the card so far. Not while verifying (every launch runs on both) or after the card is gone.
inline bool backs_off(bool sw, bool all_on, bool verify, bool dead, uint64_t changes, uint64_t card_launches, bool paying) {
  return sw && all_on && !verify && !dead && paying && changes >= kMinChanges && changes * kPerChanges >= card_launches;
}

}  // namespace vgpu::hostgpu::r32allback
