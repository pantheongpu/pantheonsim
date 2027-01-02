// Round 38 part U (patch 0232, docs/trial-r38.md): VGPU_HOST_GPU_TRIALBOUND, a trial off the card is held to what a policy can win, not to the program's whole run.
//
// Every program the card has run is run once on the CPU side, held to the card's price (r3::plan3). That trial could fall behind by 5 % (losing ground) or 10 to 25 % of the
// card's WHOLE run before it ended, and a program that builds a model on the host first is mostly that: mini h8192 runs 50.6 s, of which 0.8 s are launches.
// The trial had 2.5 to 5 s to lose, and its launches, the part the user looks at, ran at a fifth of the card's speed until launch 8,192 of 38,037.
//
// With the switch on, a trial of the CPU side, or of the default against the card, ends when, over the launches from the first checkpoint (64) on,
//  * it is behind the reference's run (the card's, below) at the same launch by more than kShare of what the policy could win at all, and kFloorS;
//  * at this rate it ends the run dearer than the card, the card's fixed costs counted for the CPU side (it starts no driver, copies nothing, takes no context down);
//  * and it is still losing: kPace times the card's time since the last but one checkpoint.
// A kernel's first kFreshUses launches are left out of the trial's time: the CPU side compiles them, once. A program that is cheaper on the CPU side passes all of it: a short
// one has less to lose than the card's fixed costs. With the first uses counted it may fall behind by the older hard bound or by the card's fixed costs, if those are more. What
// came before the first checkpoint is held by the older bounds, as before.
//
// A PyTorch program (one whose first run was the card's, r3::card_first) is given no fixed costs: the driver starts beside the import of torch, and what is left of the whole run
// is mostly the program's own exit. Counted, they let a program of 4,502 small launches (0.077 s on the card, 0.177 s in the simulator) run its trial whole; the default was
// tried after it, and every later run stayed in the simulator, 0.05 s slower than on the card.
//
// The same start decided the choice after the trials: whole runs were compared, and on a 190 s program whose policies differ by 4 to 7 s in its launches the host's part varies
// by 30 s. For a program whose start (before the first checkpoint) is kStartShare of its busy time or more, runs are now compared by what is left of the whole run without that
// start: launches, driver, copies, teardown. The whole run kept with a price is then its last run's, as its profile is, so that the start taken off is that run's own.
//
// Read through r28_env. No runtime in this header (tests/unit/test_turbo_trial_r38.cpp).
#pragma once

#include <algorithm>
#include <cstring>

#include "vgpu/host_gpu_r28_defaults.hpp"

namespace vgpu::hostgpu::r38tr {

inline constexpr double kShare = 0.05;
inline constexpr double kFloorS = 0.02;
inline constexpr double kPace = 1.5;
inline constexpr unsigned kFreshUses = 2;
inline constexpr double kStartShare = 0.25;
inline constexpr unsigned long long kStartUnits = 640;   // (fewer launches: the first 64 are too much of the program to leave out)

inline bool on(const char* (*get)(const char*)) {
  const char* v = r28_env_with("VGPU_HOST_GPU_TRIALBOUND", get);
  return v && *v && std::strcmp(v, "0") != 0 && std::strcmp(v, "off") != 0;
}

// Seconds from the first checkpoint on, unless said otherwise.
struct Tail {
  double mine = 0, ref = 0;           // this run and the card's, up to the launch now beginning
  double mine_last = 0, ref_last = 0; // ... of which since the last but one checkpoint
  double ref_all = 0;                 // the card's run to its last launch
  double fixed = 0;                   // the card's whole run beyond its launches, less what this run has paid of the same
};
// How far the trial is behind, when it should end now; else 0.
inline double lost(const Tail& t) {
  if (t.ref <= 0 || t.ref_all <= 0) return 0;
  const double fixed = std::max(0.0, t.fixed), behind = t.mine - t.ref;
  if (behind <= kFloorS + kShare * (fixed + t.ref_all)) return 0;
  if (behind * std::max(1.0, t.ref_all / t.ref) <= fixed + kShare * t.ref_all) return 0;
  return t.mine_last > kPace * t.ref_last ? behind : 0;
}

// Prices (r28route2::Price: wall_n, wall_s, busy_s, prof, ck, units).
template <class P>
inline bool mostly_start(const P& q, bool on) {
  return on && q.wall_n > 0 && q.ck > 0 && q.units >= kStartUnits && q.prof[0] > 0 && q.prof[0] >= kStartShare * q.busy_s;
}
template <class P>
inline double after_start(const P& q) { return q.wall_s - q.prof[0]; }
template <class P>
inline bool after_start_all(const P* p, const int* cand, int n, bool on) {
  for (int i = 0; i < n; ++i)
    if (!mostly_start(p[cand[i]], on) || after_start(p[cand[i]]) <= 0) return false;
  return n > 0;
}

}  // namespace vgpu::hostgpu::r38tr
