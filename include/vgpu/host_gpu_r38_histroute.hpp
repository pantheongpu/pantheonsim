// Round 38 part U (patch 0236, docs/trial-r38.md): VGPU_HOST_GPU_HISTROUTE, the kernel history does not keep a run off the card that the router put there.
//
// The kernel history (host_gpu_history.hpp) holds a program it calls "tiny" or "candidate" in the simulator, and the driver is not started for it. The router's plan did not
// matter: with such a verdict a run planned as the card's trial was priced on launches of the simulator, so the router compared the simulator with itself, and the held run
// confirmed the verdict. Such a program never reached the card again (4,502 launches of a PyTorch program: 0 on the card, at 0.4 of the card's rate). The verdict comes from
// any run the router planned on the CPU side that ended there after less than half the driver's start in the simulator (r28q::planned_cpu_short).
//
// With the switch on, a held run gives the hold up when the router's policy is the card: by its plan, when a trial goes back to the card, or for a PyTorch program with no
// route record, which the card gets first (VGPU_HOST_GPU_TORCHFIRST). The verdict it had is dropped then; what the run itself shows may give a new one. A run on the default
// or the cpu policy is held as before, so a program that is shorter than the driver's start still ends without one. Kernels that failed on the card stay in the simulator.
//
// Off by default. A very short PyTorch program (302 and 902 launches) runs its launches faster on the card but its whole process 0.1 s longer (1.79 to 1.91 s), and the
// router does not see that: its clock stops before the process has ended. Held by mistake, such a program was better off.
//
// Read through r28_env. No runtime in this header (tests/unit/test_turbo_histroute_r38.cpp).
#pragma once

#include <cstring>

#include "vgpu/host_gpu_history.hpp"
#include "vgpu/host_gpu_r28_defaults.hpp"
#include "vgpu/host_gpu_r28_route2.hpp"

namespace vgpu::hostgpu::r38hr {

inline bool on(const char* (*get)(const char*)) {
  const char* v = r28_env_with("VGPU_HOST_GPU_HISTROUTE", get);
  return v && *v && std::strcmp(v, "0") != 0 && std::strcmp(v, "off") != 0;
}

// Whether the router has this run on the card now. `ended`: its trial went back to the plan's reference. `asks`: the card is to get the first launch (r36tf's Ask).
inline bool wants_card(const r28route2::Plan& p, bool ended, bool asks) {
  if (p.kind == r28route2::Plan::Cold) return asks;
  return (ended ? p.ref : p.policy) == static_cast<int>(r27::kCard);
}

// The verdict a run that gave the hold up starts its own from (history::update).
inline history::Verdict dropped(bool gave_up, history::Verdict v) {
  return gave_up && (v == history::Verdict::Tiny || v == history::Verdict::Candidate) ? history::Verdict::Unknown : v;
}

}  // namespace vgpu::hostgpu::r38hr
