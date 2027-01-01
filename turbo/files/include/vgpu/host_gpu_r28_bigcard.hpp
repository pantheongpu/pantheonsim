// Round 28 part M (patch 0069, docs/bigcard-r28.md): the card-local sm_90-and-later instructions, admitted when the card runs the simulator's own image.
//
// turbo_class (vgpu/host_gpu.hpp, unmeasured_private_mnemonic) makes every sm_90-and-later form class Never "until a card run shows one safe". On an
// sm_120 card running a program built for sm_120 (the simulated profile of the card's own generation), the card is given the very cubin the simulator
// runs, and PyTorch's sm_120 build uses some of these forms in common kernels: ENDCOLLECTIVE in cub's DeviceSelectSweepKernel (torch.nonzero) and
// gatherTopK (torch.topk), SYNCS and UTMACMDFLUSH in tma_scatter_add_kernel
// (scatter_add; its bulk reduction is UBLKRED, global addresses in registers). Each such launch then stays in the simulator, and under
// VGPU_HOST_GPU_ALL=1 every one of them moves the memory back from the card and out again (mini-B: 1,845 launches, 3,690 side changes, 1.27 TB moved,
// decode 0.033 tok/s).
//
// The forms admitted here touch only what the card itself holds for the launch: the warp's own collective state (ENDCOLLECTIVE, ELECT), the block's
// shared-memory barriers (SYNCS, ARRIVES), the warp's register allocation (USETMAXREG), and bulk copies between shared memory and global addresses
// given in registers (UBLKCP, UBLKRED; no descriptor) and the commit of such copies (UTMACMDFLUSH, the bulk-group commit: the
// tensor-map loads and stores themselves stay Never, so a kernel that has one is still refused by it). They are admitted as class Extra, only when the card's image is the simulator's own image (the
// same SASS the simulator decoded: no retarget, no other build) and never for the forms that read a tensor map (UTMA*: the shim's CUtensorMap is the
// simulator's own layout), cluster or distributed shared memory (UCGABAR, the .CLUSTER-scoped forms), tensor memory (UTC*, LDTM, STTM), the
// warpgroup MMAs, work stealing, or JMP. The card evidence is the verify switch on every launch (docs/bigcard-r28.md section 4).
//
// Switch: VGPU_HOST_GPU_BIGCARD=1 turns it on (off by default, wave 2's rule); unit test tests/unit/test_turbo_bigcard_r28.cpp. Round 31 part A (patch 0112):
// read through r28_env, so it is on when not set while VGPU_HOST_GPU_ALL is on (kR29DefaultWith; not under VGPU_HOST_GPU_DEFAULTS=0).
#pragma once

#include <cstdlib>
#include <string>
#include <vector>

#include "vgpu/host_gpu.hpp"
#include "vgpu/host_gpu_r28_defaults.hpp"

namespace vgpu::hostgpu {

inline bool r28bigcard_env_on() {
  const char* v = r28_env("VGPU_HOST_GPU_BIGCARD");
  return v && v[0] == '1' && !v[1];
}

// The card-local forms (see above). A modifier naming a cluster scope or a tensor map keeps the instruction Never.
inline bool r28bigcard_card_local(const std::string& mnemonic, const std::vector<std::string>& mods) {
  static const char* const k[] = {"ENDCOLLECTIVE", "ELECT", "SYNCS", "ARRIVES", "USETMAXREG", "UBLKCP", "UBLKRED", "UTMACMDFLUSH"};
  bool listed = false;
  for (const char* t : k) listed = listed || mnemonic == t;
  if (!listed) return false;
  for (const std::string& m : mods)
    if (m.find("CLUSTER") != std::string::npos || m.find("CTAPAIR") != std::string::npos || m.find("MULTICAST") != std::string::npos ||
        m.find("TMA") != std::string::npos || m[0] == '(' || m.find(".(") != std::string::npos)
      return false;
  return true;
}

// The class turbo gives the instruction: `c` (turbo_class's) unless it is Never for a card-local form and the card runs the simulator's own image.
inline InsnClass r28bigcard_class(InsnClass c, const std::string& mnemonic, const std::vector<std::string>& mods, bool same_image, bool on) {
  if (!on || !same_image || c != InsnClass::Never) return c;
  return r28bigcard_card_local(mnemonic, mods) ? InsnClass::Extra : c;
}

}  // namespace vgpu::hostgpu
