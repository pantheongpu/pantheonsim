// Round 38 part D (patch 0220, docs/ptdecode-r38.md), VGPU_HOST_GPU_LATESITE: launch sites (VGPU_HOST_GPU_LAUNCHPATH) in a run VGPU_HOST_GPU_TORCHFIRST put on the card.
//
// That rule puts a PyTorch program with no route record on the card from its first launch. LAUNCHPATH stayed closed for the whole of such a run, for two questions each of its
// launches has to answer: whether the changes of side have come to cost more than the card saves (the run then leaves it), and what the launch would cost on the CPU side (added
// up, the next run's plan is made from it). A program that opens its model after its first launch (transformers' from_pretrained) begins every run so: its record is found
// under its late key a few launches later. Qwen4-35B, 425,414 launches: none from a site in any run.
//
// With the switch a site's launch answers both itself (Runtime::Impl::r38ls_unit), and once a record has replaced the rule's plan there is nothing left to answer.
// No runtime in this header: tests/unit/test_turbo_latesite_r38.cpp.
#pragma once

#include "vgpu/host_gpu_r28_defaults.hpp"

namespace vgpu::hostgpu::r38ls {

inline bool on_with(const char* (*get)(const char*)) {
  const char* v = r28_env_with("VGPU_HOST_GPU_LATESITE", get);
  return v && v[0] == '1' && !v[1];
}

// Whether TORCHFIRST still has something to ask of every launch. `acted`: it chose the card in this run; `moved`: in the middle of it; `recorded`: the run is planned from a record.
inline bool first_rule_asks(bool on, bool acted, bool moved, bool recorded) { return acted && !(on && recorded && !moved); }


// Whether a run the rule put on the card, and has not taken off it, may use the sites though something is still asked of its launches.
inline bool sites_in_first_run(bool on, bool rules_run, bool left) { return on && rules_run && !left; }

}  // namespace vgpu::hostgpu::r38ls
