// Round 36 part T7 (patch 0183, docs/torchfirst2-r36.md): VGPU_HOST_GPU_TORCHFIRST's rule for a card of another architecture than the simulated one.
//
// Why. Patch 0176 put a PyTorch program's first run on the card from launch 0 and took it back after 64 changes of side. On an sm_120 card that simulates an
// sm_86 or sm_75 one, the card runs its own build of torch's kernels, and turbo refuses some of those (ENDCOLLECTIVE, a call through a register: admitted only
// in the simulator's own image, patches 0069 and 0085). By mini-B's first refused launch, the 109th, the run had loaded 338 MiB of modules, 13 s.
//
// What it does. The card has the simulated architecture: the card from the first launch, as 0176. Another one: the run begins as the cold run it is without
// the switch, and is watched. Once the simulator has spent kWaitS, or kJudgeUnits launches have begun (before the router's own gate, 2,000), every kernel seen
// is judged against the card's image, and each new one from there on. No module is loaded and nothing is moved for that. Then
//  - Go: the simulator's seconds in admitted kernels have reached what loading their modules would take and twice what the refused launches would move: the
//    rest of the run is the card's. (Twice: the 6-layer GPT on a simulated a10g, 402 refused launches with 1.8 GiB live, is near 1 and gains little.)
//  - Out: the refused launches alone would cost several times the run: the card is not tried, in this run or a later one (Price::lost);
//  - Wait: neither; the run stays the cold run it is, and the answer is asked again at the next launch, until the router's gate.
// After the card was taken, either way, each refused launch is charged what it brings back, and the run goes back once that passes what the simulator is
// predicted to have taken for the launches the card ran.
// No runtime in this header (tests/unit/test_turbo_torchfirst2_r36.cpp).
#pragma once

#include <algorithm>
#include <cstdint>

namespace vgpu::hostgpu::r36tf2 {

inline constexpr double kWaitS = 0.5;            // simulator seconds before the first judgement, and the least a move is worth
inline constexpr uint64_t kJudgeUnits = 1900;    // or this many launches (a program of tiny kernels: before the router's gate at 2,000)
inline constexpr double kPullBytesPerS = 6e9;    // the router's own prior for pulls (VGPU_HOST_GPU_ROUTE_PULL_GBS)
inline constexpr double kOverChanges = 2.0;      // Go: how many times the price of the changes of side the admitted kernels' seconds must cover
inline constexpr double kOutRatio = 3.0;         // Out: that price over the run's own time
// Seconds to load a MiB of card image the first time. sm_100 and newer: the driver finalizes it (measured 0.04 to 0.13 on the RTX PRO 6000, driver 620.70.10);
// older: it only copies it.
inline double load_s_per_mib(int card_sm) { return card_sm >= 100 ? 0.06 : 0.005; }

struct Tally {
  double ok_s = 0;        // simulator seconds of kernels the card admits
  uint64_t refused = 0;   // launches of kernels it refuses
  double load_s = 0;      // what loading the admitted kernels' modules would take
};
// What `refused` launches cost under the card policy: each brings the live memory back once (measured on mini-B: 0.115 s with 654 MiB live).
inline double changes_s(uint64_t refused, uint64_t live_bytes) { return static_cast<double>(refused) * static_cast<double>(live_bytes) / kPullBytesPerS; }

inline bool judge_now(double sim_s, uint64_t units) { return sim_s >= kWaitS || units >= kJudgeUnits; }

enum class Answer : uint8_t { Wait, Go, Out };
// `run_s`: the run so far without its one-time loads.
inline Answer decide(const Tally& t, uint64_t live_bytes, double run_s) {
  const double c = changes_s(t.refused, live_bytes);
  if (t.ok_s >= kWaitS && t.ok_s >= t.load_s + kOverChanges * c) return Answer::Go;
  if (t.refused && c > kOutRatio * std::max(run_s, kWaitS)) return Answer::Out;
  return Answer::Wait;
}

// On the card: `moved_s`, what the refused launches brought back so far; `credit_s`, the simulator's predicted time of the launches since the card was taken.
inline bool back(double moved_s, double credit_s) { return moved_s > kWaitS + std::max(0.0, credit_s); }

}  // namespace vgpu::hostgpu::r36tf2
