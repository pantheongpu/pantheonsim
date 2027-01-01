// Round 34 part N (patch 0135, no patch file; docs/qwen4speed-r34.md): VGPU_HOST_GPU_KRENT, a kernel's own rent in the launch policy's cost test, on
// one card.
//
// What part N measured (Qwen4-35B-A3B-FP8, transformers generate(), RTX PRO 6000, the 0090 defaults): 97% of the simulator's 708 s was one Triton
// kernel, w8a8_block_dynamic_fp8_matmul_grouped_kernel (352 launches, 1.84 s each), and every launch of it was kept by the cost test (policy_pays):
// "57352 MiB to push, 0 instructions". The test prices the simulator's side with static_sim_seconds, which is 0 for a kernel whose instruction count
// the runtime does not have (a PTX-only module the card path did not read: Triton's), and the card's side with every tracked byte pushed and pulled
// back (the weights, host-only: 57 GB each way, ~10 s at the measured 12 GB/s). A launch it keeps never changes either number, so the kernel stayed in
// the simulator for the whole process. PushRent (patch 0050), which buys such a first push once the simulator has spent what it costs, is asked only
// for recorded PTX kernels; part E's rent (0131 (3)) only on a device that is an end of a card-to-card copy.
//
// With VGPU_HOST_GPU_KRENT on, a launch that the cost test keeps (as it was: same test, same bytes) is priced again by 0131 (3)'s rule, with a rent
// of its own kernel (by name), not of the device:
//   * the simulator's time is the larger of the static bound and the kernel's measured history (SimTimeTable::predict: available after two samples);
//   * the card's is what the launch pushes now, once (no pull back), at the runtime's measured push rate, and the driver's start while unpaid. "Now"
//     is the cost test's push less the chunks the card keeps (push_after_keeps): the test runs before the keeps are settled, so its push counts every
//     kept chunk as the host's (part N's first build: after the buy the expert matmul read "57352 MiB to push" again and pushed 257 MiB);
//   * a launch that still does not pay is kept, and its predicted time is added to its kernel's account; the first launch of the kernel that finds
//     the account at the push's cost goes to the card (bought; the account starts again from 0).
// So a kernel is kept at most about as long as one push would take (rent or buy: at most twice the better of the two), and another kernel's time does
// not buy it: a small kernel that happens to come after the expensive ones is not the one that moves the memory (docs/card-rows.md section 3, the
// lesson of round 18's process-wide rules).
//
// VGPU_HOST_GPU_CARDHELP (the same patch): route3's card policy (r27::kCard, which is VGPU_HOST_GPU_ALL for the launches) turns on ALL's helpers
// (patch 0112: BIGCARD, MEMTRACK, MEMTRACK_USER) the first time it is applied in a process, each only where its variable is not set
// (Impl::r34kr_card_helpers). Part N, Qwen4: the router's card trial without them pulled 5.2 TB back and was ended at 224 s; ALL with them: warm 45 s.
// "1" on; read through r28_env.
//
// Scope: "1" asks it only for kernels the static bound cannot price (static_instrs == 0);
// "all" for every kept launch; "0" or unset (not in 0090's list) not at all. Read through r28_env. No driver here:
// tests/unit/test_turbo_krent_r34.cpp.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "vgpu/host_gpu.hpp"
#include "vgpu/host_gpu_r28_defaults.hpp"
#include "vgpu/host_gpu_r34_multipol.hpp"

namespace vgpu::hostgpu::r34krent {

enum class Scope : uint8_t { Off = 0, Unpriced = 1, All = 2 };

inline Scope parse(const char* v) {
  if (!v || !*v) return Scope::Off;
  if (std::strcmp(v, "all") == 0) return Scope::All;
  if (v[0] == '1' && !v[1]) return Scope::Unpriced;
  return Scope::Off;
}
inline const char* scope_name(Scope s) { return s == Scope::All ? "all" : s == Scope::Unpriced ? "unpriced" : "off"; }

inline Scope scope_with(const char* (*get)(const char*)) { return parse(r28_env_with("VGPU_HOST_GPU_KRENT", get)); }
inline Scope process_scope() {
  static const Scope s = scope_with([](const char* n) -> const char* { return std::getenv(n); });
  return s;
}

inline bool card_helpers_with(const char* (*get)(const char*)) {
  const char* v = r28_env_with("VGPU_HOST_GPU_CARDHELP", get);
  return v && v[0] == '1' && !v[1];
}
inline bool card_helpers_on() {
  static const bool on = card_helpers_with([](const char* n) -> const char* { return std::getenv(n); });
  return on;
}

// The push the card path makes once the keeps are settled, from below: the cost test's push less the kept bytes (a kept chunk the simulator wrote since
// is pushed after all; the estimate is then low by that chunk).
inline uint64_t push_after_keeps(uint64_t push_bytes, uint64_t kept_bytes) { return push_bytes > kept_bytes ? push_bytes - kept_bytes : 0; }

// Whether a launch the cost test kept is priced again.
inline bool applies(Scope s, uint64_t static_instrs) { return s == Scope::All || (s == Scope::Unpriced && static_instrs == 0); }

// The second pricing of a launch the cost test kept (`rent`: its kernel's account). `predicted_s` < 0: no measured history yet. True: still kept.
// (r34mp::policy with `priced`: its first test is policy_pays again, which kept the launch, so it goes straight to the push-once price and the rent.)
inline r34mp::PolicyVerdict price(uint64_t blocks, uint32_t threads_per_block, uint64_t static_instrs, uint64_t policy_bytes, uint64_t push_bytes,
                                  double predicted_s, double move_per_s, bool driver_up, const Costs& c, r34mp::Rent* rent) {
  return r34mp::policy(true, true, blocks, threads_per_block, static_instrs, policy_bytes, push_bytes, predicted_s, move_per_s, driver_up, c, rent);
}

// ---- round 36 part S (docs/keepwalk-r36.md): the guard --------------------------------------------------------------------------------------------
// VGPU_HOST_GPU_KRENT_GUARD: what keeps KRENT's buys out of weight loading. On whenever KRENT is on, unless "0" (or unset under
// VGPU_HOST_GPU_DEFAULTS=0). Round 35 part B's KRENT=all run of Qwen4 stood at 51% of its weights after 263 s (81 s without KRENT): a load-time torch.cat
// paid for a 57 GB push with its own rent, a SASS kernel has no write map, so every tracked chunk was the card's alone after it, and each write of the
// loader's pulled chunks back. A push is worth its rent only when the memory stays where it is put.
// Two rules, both on the launches KRENT itself would send (the cost test's own answers are not touched):
//   * still filling: while the kernel's account ran, the simulator's memory grew by more than 1/kFillShare of the push (backing::ram_bytes: chunks with
//     memory of their own; the tracked bytes may not show it, a loader can reserve the whole model before it loads a tensor). The launch is kept and
//     the account starts again from here. Asked only of a push of at least kGuardMinPush.
//   * did not pay: since the kernel's first launch sent by KRENT, bringing bytes back took longer than its pushes and the simulator's time those
//     launches saved. The kernel gets no more launches from KRENT in this process.
inline bool guard_with(const char* (*get)(const char*)) {
  if (const char* v = get("VGPU_HOST_GPU_KRENT_GUARD"); v && *v) return !(v[0] == '0' && !v[1]) && std::strcmp(v, "off") != 0;
  return !r28_defaults_off(get("VGPU_HOST_GPU_DEFAULTS"));
}
inline bool guard_on() {
  static const bool on = guard_with([](const char* n) -> const char* { return std::getenv(n); });
  return on;
}

inline constexpr uint64_t kFillShare = 16;
inline constexpr uint64_t kGuardMinPush = 256ull << 20;

struct Guard {
  bool started = false, sent = false, barred = false;
  uint64_t ram0 = 0;      // the simulator's memory when the account (re)started
  uint64_t pulled0 = 0;   // the bytes that had come back when KRENT first sent the kernel
  double worth_s = 0;     // what its pushes cost and its launches on the card saved
};
enum class GuardSays : uint8_t { Send, Filling, Barred };

// Asked before a launch is priced: true: the kernel is barred, the launch is kept.
inline bool guard_barred(Guard& g, uint64_t pulled_bytes, double move_per_s) {
  if (!g.barred && g.sent && move_per_s > 0 && pulled_bytes > g.pulled0 && static_cast<double>(pulled_bytes - g.pulled0) / move_per_s > g.worth_s) g.barred = true;
  return g.barred;
}
// A launch was kept and put on the account: where the account started.
inline void guard_kept(Guard& g, uint64_t ram_bytes) {
  if (g.started) return;
  g.started = true;
  g.ram0 = ram_bytes;
}
// The price or the rent sends the launch: whether it goes. `rent`: its account, started again when it does not.
inline GuardSays guard_send(Guard& g, uint64_t push_bytes, uint64_t ram_bytes, uint64_t pulled_bytes, double sim_s, double move_per_s, r34mp::Rent* rent) {
  if (g.barred) return GuardSays::Barred;
  if (push_bytes >= kGuardMinPush && (!g.started || (ram_bytes > g.ram0 && ram_bytes - g.ram0 > push_bytes / kFillShare))) {
    // (not started: sent by its price at the first asking, with nothing known of the memory yet; the next launch is judged)
    g.started = true;
    g.ram0 = ram_bytes;
    if (rent) rent->spent = 0;
    return GuardSays::Filling;
  }
  if (!g.sent) {
    g.sent = true;
    g.pulled0 = pulled_bytes;
  }
  g.started = false;
  if (move_per_s > 0) g.worth_s += static_cast<double>(push_bytes) / move_per_s;
  if (sim_s > 0) g.worth_s += sim_s;
  return GuardSays::Send;
}

}  // namespace vgpu::hostgpu::r34krent
