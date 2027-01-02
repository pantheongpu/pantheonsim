// Round 28 part AD (patch 0086, docs/ergocard-r28.md): under VGPU_HOST_GPU_ALL, every launch and card operation the card can run goes to the card.
//
// Found on real Ergo (9 layers, RTX PRO 6000, sm_120): with ALL=1, 576 of 1,440 launches stayed in the simulator and no refusal counter said why.
// They were every launch of the MXFP4 decode kernel (mxfp4_gemv), kept by round 18's order switch (VGPU_HOST_GPU_FP4_ORDER, host first by default,
// patch 0036), which returns before any reason is counted. Each kept launch made the simulator the holder of the card's memory and the next card
// launch pushed it back: 1,152 side changes, 25 GiB moved, 13.4 s per token group against 0.0965 s with no card at all. Two more paths did the
// same with less memory: round 17's card operations (cuDNN attention, patch 0034) bring everything the card alone holds back before they run
// (reset_for_simulator), and so the next cuBLAS product found nothing held and went to the card's cuBLAS, which pushed its 128 MiB operator again.
//
// With VGPU_HOST_GPU_ERGOCARD=1 and the card-first admission on (VGPU_HOST_GPU_ALL=1, or the router's card policy, which sets the same flag):
//   - the order switches do not keep a launch the card can run (the MXFP4 kernel's own image goes to the card, as every other kernel's);
//   - a card operation runs with the memory where it is: the chunks the card holds (alone or shared) are read there, the simulator's alone are
//     pushed, nothing is brought back first; its size/cost rule is not asked;
//   - a cuBLAS / cuBLASLt call the card's library can take is not sent to the host by the measured rule.
// Off (the default), or with ALL off, every path is the one before the patch. The census (which path kept each simulated launch, per kernel) is
// printed in turbo mode either way: it is how the 576 were found.
//
// Pure functions here (unit tested without a driver: tests/unit/test_turbo_r28_ergocard.cpp); the runtime's side is
// src/runtime/host_gpu_r28_ergocard_members.inc.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace vgpu::hostgpu {

// VGPU_HOST_GPU_ERGOCARD: on for any non-empty value but "0".
inline bool r28ergocard_switch(const char* v) { return v && *v && !(v[0] == '0' && v[1] == 0); }

// Engaged only while the card-first admission is on: without it the size and cost rules decide, and this patch has nothing to say.
inline bool r28ergocard_engaged(bool sw, bool all_on, bool dead) { return sw && all_on && !dead; }

// Round 18's order switch keeps a launch two paths could take for the host's path. Engaged: the card's path.
inline bool r28ergocard_order_keeps(bool order_host, bool candidate, bool engaged) { return order_host && candidate && !engaged; }

// Where a chunk's valid bytes are (the runtime's Residency: Host = the simulator's alone, Card = the card's alone, Both = equal on both).
enum class R28Where : uint8_t { Host, Card, Both };

// Before a card operation reads an operand chunk on the card: whether the simulator's bytes are copied to the card first.
//   held (engaged): nothing is brought back first, so a chunk the card holds (alone or shared) is already current there; the simulator's alone
//   is pushed unless the write watch says the card's copy is still equal (kept).
//   not held (before the patch): everything was made the simulator's first (reset_for_simulator), so every chunk is the simulator's, and is
//   pushed unless kept.
inline bool r28ergocard_op_pushes(bool held, R28Where w, bool kept) {
  if (kept) return false;
  return !held || w == R28Where::Host;
}

// ---- the census: why a launch stayed in the simulator --------------------------------------------------------------------------------------------
// Each path that keeps a launch counts it in a counter of its own; the census snapshots those counters before a launch is decided and, when the
// launch ended in the simulator, names the first counter that moved. "other" is a keep no counter saw.
enum R28Reason : int {
  kR28Route = 0,     // the router's CPU side (r27_cpu_units)
  kR28FastKeep,      // round 23's early keep again (fast_hits)
  kR28OrderFp4,      // round 18's MXFP4 order switch (order_kept_fp4): uncounted in host_gpu: / host_gpu_refusals: before this patch
  kR28OrderPtxk,     // round 18's PTX-kernel order switch (order_kept_ptxk): the same
  kR28History,       // the program history (hist_kept)
  kR28Policy,        // the size policy and its cost test (policy_kept, policy_cost_kept)
  kR28Size,          // the size rule after the verdict (refused_size)
  kR28Rent,          // round 23's rent-or-buy rules (image_rent, push_rent)
  kR28Refused,       // not admitted (refused_never, _atomics, _off, _exact, unsupported launch shapes)
  kR28Failed,        // failed on the card
  kR28Other,
  kR28Reasons
};
inline const char* r28ergocard_reason_name(int r) {
  static const char* const n[kR28Reasons] = {"route", "fast_keep", "order_fp4", "order_ptxk", "history", "policy", "size", "rent", "refused", "failed", "other"};
  return r >= 0 && r < kR28Reasons ? n[r] : "?";
}
using R28Counters = std::array<uint64_t, kR28Other>;
inline int r28ergocard_reason(const R28Counters& before, const R28Counters& after) {
  for (int i = 0; i < kR28Other; ++i)
    if (after[static_cast<size_t>(i)] != before[static_cast<size_t>(i)]) return i;
  return kR28Other;
}

struct R28Census {
  std::array<uint64_t, kR28Reasons> total{};
  std::map<std::string, std::array<uint64_t, kR28Reasons>> per_kernel;
  void note(const std::string& kernel, int reason) {
    if (reason < 0 || reason >= kR28Reasons) reason = kR28Other;
    ++total[static_cast<size_t>(reason)];
    ++per_kernel[kernel][static_cast<size_t>(reason)];
  }
  uint64_t sum() const {
    uint64_t s = 0;
    for (uint64_t v : total) s += v;
    return s;
  }
  // " name:reason=n" for the `limit` largest (kernel, reason) cells, largest first, names cut to 48 characters.
  std::string top(size_t limit) const {
    std::vector<std::pair<uint64_t, std::string>> cells;
    for (const auto& [k, a] : per_kernel)
      for (int r = 0; r < kR28Reasons; ++r)
        if (a[static_cast<size_t>(r)]) cells.push_back({a[static_cast<size_t>(r)], k.substr(0, 48) + ":" + r28ergocard_reason_name(r)});
    std::stable_sort(cells.begin(), cells.end(), [](const auto& x, const auto& y) { return x.first > y.first; });
    std::string out;
    for (size_t i = 0; i < cells.size() && i < limit; ++i) out += " " + cells[i].second + "=" + std::to_string(cells[i].first);
    return out;
  }
};

}  // namespace vgpu::hostgpu
