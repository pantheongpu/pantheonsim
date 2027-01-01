// Host-GPU turbo mode, round 29 part G (patch 0111, docs/multi3-r29.md): several host cards joined by a fast link (NVLink / NVSwitch, or a PCIe
// peer path). Builds on round 28 part Z (patch 0082, vgpu/host_gpu_r28_multi2.hpp), whose card-to-card copies and peer-trust rule this keeps.
//
// What 0082 left (docs/multi2-r28.md section 4):
//   * the launch policy's cost test (policy_pays, vgpu/host_gpu.hpp) prices every tracked byte as pushed AND pulled back. With 0082 a copy between two
//     devices goes card to card, so the bytes do not come back: on two L4s the test kept every launch of all_reduce in the simulator (kept_cost=521 of
//     521), and the 2.24x that 0082 gives with the test off never happened with it on;
//   * the cards' windows are mapped with cuMemCreate/cuMemMap and only the card's own device is granted access (cuMemSetAccess). A peer copy between two
//     such windows cannot use the cards' peer path unless the peer device is granted access too (the probe of scripts/r29-multi3/peer_probe.cu measures
//     what the driver does without it);
//   * with no peer path between the cards (the L4s), a card-to-card copy is staged through the host by the driver at 12.06 GB/s, against 15.2 GB/s for
//     the simulator's own copy of a source the host holds: 0082 lost 0.80x on a copy-only program.
//
// With VGPU_HOST_GPU_MULTI3=1 (implies VGPU_HOST_GPU_MULTI2=1's copy path; VGPU_HOST_GPU_MULTI2_PEER=trust is still its own opt-in):
//   (a) peer grant: when the driver says two cards can reach each other (cuDeviceCanAccessPeer), each card's window is granted to the other card
//       (cuMemSetAccess with the peer's location) the first time a copy joins them, and every range backed later is granted at once. The copy then
//       takes the peer path;
//   (b) peer pricing: a device that has been an end of a copy between two devices with cards (asked of the copy hook, whatever its outcome) prices a
//       launch's bytes as pushed once, not pulled back (r29multi3_policy_pays): the copies keep them on the cards;
//   (c) no peer path: a copy into a destination allocation that holds nothing on its card is the simulator's (the source chunks only the card holds are
//       pulled by the simulator's copy, once), instead of the driver's host-staged copy (why_no_p2p).
// VGPU_HOST_GPU_MULTI3_P2P=0|1 overrides what the driver says about every pair (tests, and the forced "no peer path" row on a rig that has one).
// With the switch off nothing here is asked. Pure rules here (tests/unit/test_turbo_multi3_r29.cpp); the runtime side is
// src/runtime/host_gpu_r29_multi3.inc and host_gpu_r29_multi3_members.inc; the stand-in side step 17 of nvidia/tests/e2e/run_host_gpu_multi_stub.sh.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "vgpu/host_gpu.hpp"
#include "vgpu/host_gpu_r28_multi2.hpp"
#include "vgpu/host_gpu_r33_multi3chk.hpp"   // (round 33 part I, patch 0127: the peer path checked before the grant)
#include "vgpu/host_gpu_r34_multipol.hpp"    // (round 34 part E, patch 0131: the policy of several devices on several cards)
#include "vgpu/host_gpu_r34_krent.hpp"       // (round 34 part N, patch 0135: a kernel's own rent in the cost test, one card)

namespace vgpu::hostgpu {

struct R29Multi3Switches {
  bool on = false;        // VGPU_HOST_GPU_MULTI3 (default 0)
  int p2p_override = -1;  // VGPU_HOST_GPU_MULTI3_P2P: -1 ask the driver, 0 no pair has a peer path, 1 every pair has one
  bool grant = true;      // VGPU_HOST_GPU_MULTI3_GRANT=0: no peer grant (A/B of (a) alone)
  bool price = true;      // VGPU_HOST_GPU_MULTI3_PRICE=0: no peer pricing (A/B of (b) alone)
};

inline R29Multi3Switches r29multi3_switches(const char* (*get)(const char*)) {
  R29Multi3Switches s;
  s.on = r28multi2_flag(get("VGPU_HOST_GPU_MULTI3"));
  if (const char* p = get("VGPU_HOST_GPU_MULTI3_P2P"); p && (p[0] == '0' || p[0] == '1') && !p[1]) s.p2p_override = p[0] - '0';
  if (const char* g = get("VGPU_HOST_GPU_MULTI3_GRANT"); g && g[0] == '0' && !g[1]) s.grant = false;
  if (const char* c = get("VGPU_HOST_GPU_MULTI3_PRICE"); c && c[0] == '0' && !c[1]) s.price = false;
  return s;
}

inline const R29Multi3Switches& r29multi3_process_switches() {
  static const R29Multi3Switches s = r29multi3_switches([](const char* n) -> const char* { return std::getenv(n); });
  return s;
}

// The peer path between two cards: the override, else the driver's answer for both directions (a pair is joined only when each can reach the other).
// `can_ab` / `can_ba`: cuDeviceCanAccessPeer's answers, -1 when the driver does not export it (no peer path).
inline bool r29multi3_pair_p2p(int p2p_override, int can_ab, int can_ba) {
  if (p2p_override >= 0) return p2p_override == 1;
  return can_ab == 1 && can_ba == 1;
}

// (c): a copy 0082's plan would make card to card is the simulator's when the cards have no peer path and the destination allocation holds nothing on its
// card (its next user is not known to be the card; the simulator's copy then moves the bytes once, at the host's memory speed, and pulls a source chunk
// only the card holds once, after which the source is valid on both sides). With a peer path, or a destination that the card already uses, 0082's plan.
inline R28M2Plan r29multi3_plan(const std::vector<Where>& src, const std::vector<Where>& dst, bool first_whole, bool last_whole, uint64_t dst_card_valid, bool p2p,
                                bool* no_p2p_sim) {
  if (no_p2p_sim) *no_p2p_sim = false;
  R28M2Plan p = r28multi2_plan(src, dst, first_whole, last_whole, dst_card_valid);
  if (p.why != R28M2Why::Card || p2p || dst_card_valid != 0) return p;
  if (no_p2p_sim) *no_p2p_sim = true;
  R28M2Plan q;
  q.why = R28M2Why::NothingOnCard;   // (counted as why_no_p2p by the runtime, which knows it came from here)
  return q;
}

// (b): the policy's cost test for a device whose copies to and from other devices go card to card. The bytes this launch would push now are paid once
// (push), nothing is charged for pulling them back (the next user is a launch on this card or a card-to-card copy), the driver start as before. Same
// margin and floor as policy_pays.
inline bool r29multi3_policy_pays(uint64_t blocks, uint32_t threads_per_block, uint64_t static_instrs, uint64_t push_bytes, bool driver_up, const Costs& c) {
  Estimate e;
  e.sim_s = static_sim_seconds(blocks, threads_per_block, static_instrs, c);
  e.push_bytes = push_bytes;
  e.pull_bytes = 0;
  e.start_s = driver_up ? 0.0 : std::max(c.start_cost_s, 0.0);
  return should_offload(e, c);
}

// The launch side: whether the policy test keeps a launch in the simulator, and whether peer pricing is what let it through. `peer_priced`: the device has
// been an end of a copy between two carded devices with the switch on (and VGPU_HOST_GPU_MULTI3_PRICE is not 0). `policy_bytes`: what policy_pays is
// asked with today (every tracked byte under keeping); `push_bytes`: what this launch pushes now.
struct R29M3PolicyVerdict {
  bool keep = false;
  bool admitted_by_price = false;   // kept by policy_pays, sent by r29multi3_policy_pays
};
inline R29M3PolicyVerdict r29multi3_policy(bool peer_priced, uint64_t blocks, uint32_t threads_per_block, uint64_t static_instrs, uint64_t policy_bytes,
                                           uint64_t push_bytes, bool driver_up, const Costs& c) {
  R29M3PolicyVerdict v;
  const bool old_pays = policy_pays(blocks, threads_per_block, static_instrs, policy_bytes, driver_up, c);
  if (!peer_priced || old_pays) {
    v.keep = !old_pays;
    return v;
  }
  const bool pays = r29multi3_policy_pays(blocks, threads_per_block, static_instrs, push_bytes, driver_up, c);
  v.keep = !pays;
  v.admitted_by_price = pays;
  return v;
}

// The peer cards a window has been granted to: a bit per machine card (the driver's device number, 0..63).
inline bool r29multi3_mask_has(uint64_t mask, int card) { return card >= 0 && card < 64 && ((mask >> card) & 1u); }
inline uint64_t r29multi3_mask_add(uint64_t mask, int card) { return card >= 0 && card < 64 ? mask | (uint64_t{1} << card) : mask; }

struct R29Multi3Stats {
  uint64_t pairs_p2p = 0, pairs_no_p2p = 0;         // pairs whose peer path was looked up
  uint64_t grants = 0, grant_bytes = 0, grant_failed = 0;
  uint64_t no_p2p_sim = 0;                          // copies (c) sent to the simulator
  uint64_t endpoints = 0;                           // devices marked for peer pricing
  double grant_s = 0;
};

// The summary line at exit (what each counter means is in docs/multi3-r29.md).
inline constexpr const char kR29M3SummaryPrefix[] = "host_gpu_multi3: ";

// (a) as called by the runtime: the cuMemSetAccess descriptors for granting a range to the peer cards of `mask` (CU_MEM_LOCATION_TYPE_DEVICE = 1,
// CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3). Pure: the cards, in increasing order, that `mask` holds.
inline std::vector<int> r29multi3_mask_cards(uint64_t mask) {
  std::vector<int> v;
  for (int c = 0; c < 64; ++c)
    if ((mask >> c) & 1u) v.push_back(c);
  return v;
}

// The runtime's hooks (src/runtime/host_gpu_r29_multi3.inc), called from 0082's copy hook (src/runtime/host_gpu_r28_multi2.inc).
// The policy hook is the Impl member r29m3_policy_keeps (host_gpu_r29_multi3_members.inc).

}  // namespace vgpu::hostgpu
