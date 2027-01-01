// Round 35 part A (patch 0145, docs/coldroute-r35.md): VGPU_HOST_GPU_COLDROUTE, a router run that waited on held work does not price its policy.
// Read through r28_env (on by default with 0090's list).
//
// Why: VGPU_HOST_GPU_COLDSTART (patch 0139, docs/coldstart-r34.md) cuts run 1 by 59-74% by having a helper process finalize the card library's
// kernels into the driver cache while the program runs. A helper still working when run 1 exits is killed and its shapes stay unmarked, so the first
// later run that meets them starts a helper again and waits for it (the shapes' calls go the old way meanwhile). On mini-B that run is route3's trial
// of the default policy: the router priced the default at 11.8 s instead of 5.4 s, settled on cpu, and every later run was 9% slower.
//
// What it does: the runtime tells the router's Session, at each save, how long this run waited on such work: the coldstart helpers' wait (the time
// in flight included) and the card library's warms whose enqueue took a driver finalization (at least final_s(); with SAFEWARM's hold these run on
// the start thread before the program's first card work, so the program waits for them). When that is at least kMinS and kShare of the run's wall time so far, the run is held: its whole-run price is not merged
// into its policy's record, and a trial of it that the bound ended is not counted as ended; the policy stays open, so a later run tries it again
// (the shapes are marked done by then, and that run is clean). Each policy is held out at most kMaxHeld times (Price::held, the table's H line):
// a program whose every run waits on held work is priced as before after that. The cold run (no plan) is not concerned: it is no policy's sample.
// With the switch off (or DEFAULTS=0) nothing is marked and the tables are written byte for byte as before (no H line).
// No driver in this header (tests/unit/test_turbo_coldroute_r35.cpp).
#pragma once

#include <cstdlib>
#include <cstring>

#include "vgpu/host_gpu_r28_defaults.hpp"

namespace vgpu::hostgpu::r35cr {

inline bool on_value(const char* v) { return v && *v && std::strcmp(v, "0") != 0 && std::strcmp(v, "off") != 0; }
inline bool on(const char* (*get)(const char*)) { return on_value(r28_env_with("VGPU_HOST_GPU_COLDROUTE", get)); }
inline bool on() { return on_value(r28_env("VGPU_HOST_GPU_COLDROUTE")); }

inline constexpr double kMinS = 0.05;      // held seconds below this never hold a run
inline constexpr double kShare = 0.01;     // ... nor below this share of the run's wall time so far (a 1% error in the price is within the margin)
inline constexpr unsigned kMaxHeld = 2;    // runs of one policy held out of its price, at most
inline constexpr double kCardLooseRatio = 1.5;   // Config2::card_loose_ratio with the switch on (VGPU_HOST_GPU_COLDROUTE_CARD_RATIO)

// A warm's enqueue at least this long is a driver finalization (VGPU_HOST_GPU_COLDROUTE_FINAL_S): a warm whose kernel is in the driver cache takes
// about 3 ms (mini-B: 191 warms in 0.55 s), the first product of a process with an empty cache 6-9 s.
inline constexpr double kFinalS = 0.25;
inline double final_s() {
  static const double v = [] {
    const char* e = std::getenv("VGPU_HOST_GPU_COLDROUTE_FINAL_S");
    if (!e || !*e) return kFinalS;
    char* end = nullptr;
    const double x = std::strtod(e, &end);
    return end && !*end && x > 0 ? x : kFinalS;
  }();
  return v;
}

// VGPU_HOST_GPU_COLDROUTE_RETRY=1: a run that waited on COLDSTART's helpers (an indirect cost: the shapes' calls go the old way meanwhile, not
// measurable as seconds the program lost) is held out of its policy's price and the policy tried again (kMaxHeld). Off by default: measured on
// mini-B and mini-h2048 the helpers' work goes on over several runs, so each re-trial was held again and cost a whole trial run more.
inline bool retry() {
  const char* v = std::getenv("VGPU_HOST_GPU_COLDROUTE_RETRY");
  return v && v[0] == '1' && !v[1];
}

// (round 35 part A) COLDSTART from 0090's list (not set by the user) only on cards whose driver finalizes each new cuBLAS kernel at length: sm_100
// and later (RTX PRO 6000, sm_120: 8.7 s for a process's first product). On an A10G (sm_86) the cold run has no such cost, and the helper only
// competed with it (mini-B run 1 12.2-13.8 s against 10.6-11.4 s, 8 series each). VGPU_HOST_GPU_COLDSTART set: as set, on every card.
inline constexpr int kColdstartMinSm = 100;
inline bool coldstart_card_ok(int host_sm, bool user_set) { return user_set || host_sm >= kColdstartMinSm; }
inline bool coldstart_user_set() { const char* v = std::getenv("VGPU_HOST_GPU_COLDSTART"); return v && *v; }

// Whether a run that waited `held_s` seconds on held work, `wall_s` seconds into it (< 0 unknown: the share is not checked), is held.
inline bool held(double held_s, double wall_s) { return held_s >= kMinS && (wall_s <= 0 || held_s >= kShare * wall_s); }

}  // namespace vgpu::hostgpu::r35cr
