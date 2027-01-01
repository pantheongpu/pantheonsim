// Round 33 part I (patch 0127, docs/multi3-r33.md): VGPU_HOST_GPU_MULTI3's peer grant is checked before it is made.
//
// Why (docs/multi3-r32.md section 2, measured on a RunPod 2x RTX A6000 host): the driver said the pair had a peer path (cuDeviceCanAccessPeer 1 both
// ways, nvidia-smi topo -p2p OK), the grant of each window to the other card (cuMemSetAccess) returned 0, and then every copy between the granted
// windows returned WRONG bytes, with no error, at ~49 ms a copy. The same copies without the grant (0082 as built, which the driver stages) were right.
// A revoke and regrant left the card needing a reset. So a driver's "yes" is not proof of a working peer path.
//
// With VGPU_HOST_GPU_MULTI3=1 and the grant on, the first time a pair is looked up and has a peer path (driver or VGPU_HOST_GPU_MULTI3_P2P=1), the
// runtime first builds a scratch block on each card exactly as the windows are built (cuMemCreate + cuMemMap), grants each to both cards, and copies a
// known pattern each way with cuMemcpyPeerAsync, waiting at most VGPU_HOST_GPU_MULTI3_CHECK_MS (default 2000) for each copy, then reads the
// destination back. Only when both directions come back exact is the pair a peer pair (the windows are then granted as 0111 does). On a mismatch, a
// timeout or a driver error the pair is a "no peer path" pair: the program's windows are never granted (so nothing is revoked: what wedged the
// A6000), and the copies go as 0082's (the driver stages them) or, for an untouched destination, as 0111 (c)'s simulator copy.
//
// VGPU_HOST_GPU_MULTI3_CHECK=0 skips the check (0111 as it was). Read through r28_env: not in 0090's list, so on unless set to "0".
// VGPU_HOST_GPU_MULTI3_CHECK_FAULT=1 (tests and the rig's forced-failure row only): the read-back is spoiled on purpose, as on the A6000 host.
// Pure rules here (tests/unit/test_turbo_multi3chk_r33.cpp); the runtime side is src/runtime/host_gpu_r33_multi3chk.inc; the stand-in side step 18 of
// nvidia/tests/e2e/run_host_gpu_multi_stub.sh.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>

#include "vgpu/host_gpu_r28_defaults.hpp"

namespace vgpu::hostgpu::r33m3chk {

inline constexpr uint64_t kBlockBytes = 2ull << 20;   // one scratch block per card (the window granule)
inline constexpr uint64_t kCopyBytes = 1ull << 20;    // copied each way (both a small and a bulk transfer would show the A6000's fault)
inline constexpr int kDefaultMs = 2000;               // the A6000's bad copies took 49-98 ms each; a good NVLink copy of 1 MiB takes ~20 us

struct Switches {
  bool on = true;          // VGPU_HOST_GPU_MULTI3_CHECK (on unless "0"/"off"; only asked when VGPU_HOST_GPU_MULTI3 and its grant are on)
  int timeout_ms = kDefaultMs;   // VGPU_HOST_GPU_MULTI3_CHECK_MS (1..600000)
  bool fault = false;      // VGPU_HOST_GPU_MULTI3_CHECK_FAULT=1: spoil the read-back (tests)
};

inline bool off_value(const char* v) { return v && ((v[0] == '0' && !v[1]) || std::strcmp(v, "off") == 0); }

inline Switches switches(const char* (*get)(const char*)) {
  Switches s;
  s.on = !off_value(r28_env_with("VGPU_HOST_GPU_MULTI3_CHECK", get));
  if (const char* m = get("VGPU_HOST_GPU_MULTI3_CHECK_MS"); m && *m) {
    char* e = nullptr;
    const long v = std::strtol(m, &e, 10);
    if (e && !*e && v >= 1 && v <= 600000) s.timeout_ms = static_cast<int>(v);
  }
  if (const char* f = get("VGPU_HOST_GPU_MULTI3_CHECK_FAULT"); f && f[0] == '1' && !f[1]) s.fault = true;
  return s;
}

inline const Switches& process_switches() {
  static const Switches s = switches([](const char* n) -> const char* { return std::getenv(n); });
  return s;
}

// The pattern of a direction: 32-bit words that differ from word to word, from direction to direction and from a zeroed or 0xA5-filled block, so a copy
// that did not arrive, arrived in part, arrived shifted or arrived from the wrong card cannot match.
inline uint32_t word(uint64_t i, uint32_t seed) {
  uint64_t x = (i + 1) * 0x9E3779B97F4A7C15ull ^ (uint64_t{seed} << 32 | seed);
  x ^= x >> 29;
  x *= 0xBF58476D1CE4E5B9ull;
  x ^= x >> 32;
  return static_cast<uint32_t>(x);
}
inline std::vector<uint32_t> pattern(uint64_t bytes, uint32_t seed) {
  std::vector<uint32_t> v(bytes / 4);
  for (uint64_t i = 0; i < v.size(); ++i) v[i] = word(i, seed);
  return v;
}
// The first word of `got` that differs from the pattern (`got.size()` when none does).
inline uint64_t first_mismatch(const std::vector<uint32_t>& got, uint32_t seed) {
  for (uint64_t i = 0; i < got.size(); ++i)
    if (got[i] != word(i, seed)) return i;
  return got.size();
}

// What the check found for a pair.
enum class Verdict : uint8_t {
  Ok = 0,        // both directions exact: a peer pair
  Mismatch,      // a copy returned 0 and the bytes were wrong (the A6000 host)
  Timeout,       // a copy did not end within the wait
  DriverError,   // a driver call failed (no scratch block, a refused grant or copy)
  NoSymbols,     // the driver lacks a call the check needs: the check is not made, the driver's answer stands (counted)
  Count
};
inline const char* verdict_name(Verdict v) {
  switch (v) {
    case Verdict::Ok: return "ok";
    case Verdict::Mismatch: return "mismatch";
    case Verdict::Timeout: return "timeout";
    case Verdict::DriverError: return "driver_error";
    case Verdict::NoSymbols: return "no_symbols";
    default: return "?";
  }
}
// Whether a pair the driver (or the override) calls a peer pair stays one after the check: only Ok, or no check possible.
inline bool pair_keeps_p2p(Verdict v) { return v == Verdict::Ok || v == Verdict::NoSymbols; }

// The CUDA error a stream query gives while the work is still running (cuda.h CUDA_ERROR_NOT_READY).
inline constexpr int kNotReady = 600;

inline constexpr const char kSummaryPrefix[] = "host_gpu_multi3_check: ";

}  // namespace vgpu::hostgpu::r33m3chk
