// Host-GPU turbo mode, round 28 part Z (patch 0082, docs/multi2-r28.md): more than one host card, the parts the several-card mode of section 19
// (docs/perf-design/12-host-gpu-turbo.md; vgpu/host_gpu_cards.hpp) left out.
//
// What exists before this patch: simulated device N runs on host card N, each device with its own runtime (Runtime::Impl: context, window, residency,
// module cache, gate lock). Two things were left to the simulator:
//   * a copy between two devices (cudaMemcpyPeer, a cudaMemcpy or cuMemcpyDtoD whose two pointers are in two devices' windows) goes through the
//     simulator's memory managers: the chunks only the source card holds are pulled to the host first, the destination's chunks become the
//     simulator's, and the next launch on the destination card pushes them again. Two PCIe crossings and two host copies for one card-to-card copy;
//   * peer access (cudaDeviceEnablePeerAccess) keeps every launch of both devices in the simulator (MemoryManager::card_blocker), because a kernel
//     could reach the peer's memory through a pointer stored in memory, and the card holds only its own device's window (a fault there kills every
//     context of the process: tools/multicard/va_probe.cu step 9).
//
// With VGPU_HOST_GPU_MULTI2=1:
//   (a) a copy between two devices that both have a card is made card to card (cuMemcpyPeer: the driver uses peer-to-peer when the cards can, and
//       stages it through the host when they cannot) when the source range is valid on its card (no chunk is the simulator's alone) and either some
//       of it is only on the card or the destination allocation already holds chunks on its card. The destination's chunks are then the card's
//       (Where::Card), as after a launch that wrote them; a destination chunk the copy covers only in part and whose card copy is stale is pushed first.
//       Anything else (a source chunk the simulator holds alone, a range outside one tracked allocation on either side, a device without a card, a
//       verify run, the write-through path) is the simulator's copy, as before.
//   (b) VGPU_HOST_GPU_MULTI2_PEER=trust (off by default, and only with (a)'s switch): a launch is no longer kept in the simulator because its device
//       has a peer link. A pointer to another device's memory in its arguments still keeps it there (Impl::kernel_eligible); a pointer to another
//       device's memory that the kernel reads from memory would fault on the card and end the process. For programs that enable peer access and then
//       only copy between devices (Pantheon's all_reduce and p2p_thrasher, NCCL-style staging), which is why it is a switch of its own.
// With the switch off nothing here is asked: r28multi2_copy returns false at its first test. No driver in this file: unit tested
// (tests/unit/test_turbo_multi2_r28.cpp); the runtime side is src/runtime/host_gpu_r28_multi2.inc, the stand-in side step 16 of
// nvidia/tests/e2e/run_host_gpu_multi_stub.sh.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "vgpu/host_gpu.hpp"
#include "vgpu/host_gpu_r28_defaults.hpp"
#include "vgpu/memory.hpp"

namespace vgpu::hostgpu {

struct R28Multi2Switches {
  bool on = false;          // VGPU_HOST_GPU_MULTI2 (default 0): copies between devices card to card
  bool peer_trust = false;  // VGPU_HOST_GPU_MULTI2_PEER=trust: a peer link does not keep launches in the simulator (needs `on`)
  bool memo = false;        // VGPU_MEMO is on: the launch cache hears of every host-side copy, which a card copy would bypass (so none is made)
  uint64_t min_bytes = 0;   // VGPU_HOST_GPU_MULTI2_MIN_BYTES: a smaller copy is the simulator's (default 0: any size)
};

inline bool r28multi2_flag(const char* v) { return v && *v && !(v[0] == '0' && !v[1]); }

inline R28Multi2Switches r28multi2_switches(const char* (*get)(const char*)) {
  R28Multi2Switches s;
  s.on = r28multi2_flag(get("VGPU_HOST_GPU_MULTI2")) || r28multi2_flag(get("VGPU_HOST_GPU_MULTI3"));   // (round 29 part G, patch 0111: MULTI3 needs this copy path)
  s.on = s.on || r28multi2_flag(r28_env_with("VGPU_HOST_GPU_MULTIPOLICY", get));   // (round 34 part E, patch 0131: so does MULTIPOLICY, read through r28_env)
  const char* p = get("VGPU_HOST_GPU_MULTI2_PEER");
  s.peer_trust = s.on && p && std::strcmp(p, "trust") == 0;
  s.memo = r28multi2_flag(get("VGPU_MEMO"));
  if (const char* m = get("VGPU_HOST_GPU_MULTI2_MIN_BYTES"); m && *m) {
    uint64_t v = 0;
    bool ok = true;
    for (const char* c = m; *c; ++c) {
      if (*c < '0' || *c > '9') { ok = false; break; }
      v = v * 10 + static_cast<uint64_t>(*c - '0');
    }
    if (ok) s.min_bytes = v;
  }
  return s;
}

// The process's switches, read once (the environment of the process: every device's runtime and the copy hook read the same).
inline const R28Multi2Switches& r28multi2_process_switches() {
  static const R28Multi2Switches s = r28multi2_switches([](const char* n) -> const char* { return std::getenv(n); });
  return s;
}

// Why a copy between two devices is not made card to card (index into R28Multi2Stats::why). Card: it is.
enum class R28M2Why : uint8_t {
  Card,
  Off,            // a switch, or VGPU_MEMO
  SameDevice,     // both pointers in one device's window (not this patch's)
  Small,          // under VGPU_HOST_GPU_MULTI2_MIN_BYTES
  NoRuntime,      // a device the mode serves no card for (no runtime, no card on the machine, its driver did not start)
  Mode,           // dead card, verify run, write-through, exact mode
  SrcRange,       // the source range is not inside one allocation the source device tracks
  DstRange,       // ... the destination's
  SrcHost,        // a source chunk is the simulator's alone: the simulator's copy reads it where it is
  NothingOnCard,  // the source is on both sides and the destination allocation holds nothing on its card: the simulator's copy pulls nothing either
  DstRoom,        // the destination card could not back the range
  Failed,         // the driver refused the copy (the simulator's copy then makes it)
  Count
};

inline const char* r28multi2_why_name(R28M2Why w) {
  switch (w) {
    case R28M2Why::Card: return "card";
    case R28M2Why::Off: return "off";
    case R28M2Why::SameDevice: return "same_device";
    case R28M2Why::Small: return "small";
    case R28M2Why::NoRuntime: return "no_card";
    case R28M2Why::Mode: return "mode";
    case R28M2Why::SrcRange: return "src_range";
    case R28M2Why::DstRange: return "dst_range";
    case R28M2Why::SrcHost: return "src_host";
    case R28M2Why::NothingOnCard: return "nothing_on_card";
    case R28M2Why::DstRoom: return "dst_room";
    case R28M2Why::Failed: return "failed";
    case R28M2Why::Count: break;
  }
  return "?";
}

struct R28Multi2Stats {
  uint64_t asked = 0, card = 0, bytes = 0, edge_pushes = 0, edge_push_bytes = 0;
  uint64_t why[static_cast<unsigned>(R28M2Why::Count)] = {};
  double seconds = 0;   // the card copies, edge pushes included
};

// The plan for one copy: `src` the source chunks' states (first to last chunk the copy reads), `dst` the destination chunks' states, `first_whole` /
// `last_whole` whether the copy covers the first / last destination chunk whole (chunk_span), `dst_card_valid` the destination allocation's chunks whose
// card copy is valid (Card or Both). Pure: the runtime gives it the Residency's states.
struct R28M2Plan {
  R28M2Why why = R28M2Why::Card;
  bool push_first = false, push_last = false;   // the destination's first / last chunk is pushed before the copy (covered in part, card copy stale)
};
inline R28M2Plan r28multi2_plan(const std::vector<Where>& src, const std::vector<Where>& dst, bool first_whole, bool last_whole, uint64_t dst_card_valid) {
  R28M2Plan p;
  if (src.empty() || dst.empty()) {
    p.why = src.empty() ? R28M2Why::SrcRange : R28M2Why::DstRange;
    return p;
  }
  bool any_card = false;
  for (Where w : src) {
    if (w == Where::Host) {
      p.why = R28M2Why::SrcHost;
      return p;
    }
    any_card = any_card || w == Where::Card;
  }
  if (!any_card && dst_card_valid == 0) {
    p.why = R28M2Why::NothingOnCard;
    return p;
  }
  // A chunk the copy covers in part keeps the bytes it does not cover: they must be current on the card before the card's copy is the chunk's truth.
  p.push_first = !first_whole && dst.front() == Where::Host;
  p.push_last = dst.size() > 1 && !last_whole && dst.back() == Where::Host;
  return p;
}

// (b): whether a launch kept off the card by `blocker` (MemoryManager::card_blocker's answer) may go there all the same. Only the peer link's answer
// (card_blocker asks it last, so every other check has passed), only under VGPU_HOST_GPU_MULTI2_PEER=trust.
inline constexpr const char kR28M2PeerBlocker[] = "peer access links";
inline bool r28multi2_peer_admits(const R28Multi2Switches& s, const char* blocker) {
  return s.peer_trust && blocker && std::strncmp(blocker, kR28M2PeerBlocker, sizeof kR28M2PeerBlocker - 1) == 0;
}

// The device slot of a memory manager's window (MemoryManager::va_base), or -1.
inline int r28multi2_slot_of(uint64_t va_base) {
  if (va_base < kDeviceVaBase) return -1;
  const uint64_t s = (va_base - kDeviceVaBase) / kDeviceVaStride;
  return s < kDeviceVaWindows && (va_base - kDeviceVaBase) % kDeviceVaStride == 0 ? static_cast<int>(s) : -1;
}

// Two devices' gate locks are taken in slot order (the lower first), so that two copies in opposite directions cannot each hold one.
inline bool r28multi2_lock_first(int slot_a, int slot_b) { return slot_a < slot_b; }

// The copy hook (src/runtime/host_gpu_r28_multi2.inc): the shim calls it before the simulator's copy between two devices' memory. True: the cards made
// the copy, the program's view of both memories is the copy's result. False: nothing changed, the simulator copies as before.
bool r28multi2_copy(MemoryManager& src_mm, MemoryManager& dst_mm, uint64_t dst, uint64_t src, uint64_t n);
// (b): a launch decision (Impl::kernel_eligible) the trust switch let through, for the summary line.
void r28multi2_note_peer_admitted();

}  // namespace vgpu::hostgpu
