// Round 39 part c (patch 0253, docs/splitbig-r39.md): VGPU_HOST_GPU_SAMECODE, "the simulator's own code" asked of the kernel's section, not of the file it lies in.
//
// BIGCARD (patch 0069) admits the sm_90-and-later forms that touch only what the card holds for the launch (ENDCOLLECTIVE in cub's select sweep and gatherTopK, SYNCS.CCTL.IVALL in
// tma_scatter_add_kernel) when the card's image is byte for byte the simulator's. Since FIRSTFWD (patch 0107) that is often no longer so for the same code: the simulator loads a cut of the
// module that holds one kernel, and the card gets the whole module when the two cards are of different architecture (a GB10, sm_121, on an RTX PRO 6000, sm_120: both run the sm_120 cubin)
// or when its driver has refused a cut before the kernel was judged. 15,734 launches of one mini-Ergo run with the split were refused that way, each moving memory.
//
// With the switch such an instruction is also admitted when the section it stands in is the simulator's: the same architecture, the same section name and the same bytes in both cubins. The
// list of forms, the switch BIGCARD and everything else a verdict asks stay as they are; PTX never qualifies (the driver compiles it), nor a section whose relocations the simulator filled
// in otherwise (its bytes differ then). VGPU_HOST_GPU_SAMECODE=1; off unless set (read through r28_env).
// No driver, no runtime: tests/unit/test_turbo_samecode_r39.cpp; the verdicts: run_host_gpu_r39_samecode_stub.sh.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "vgpu/host_gpu_r28_defaults.hpp"

namespace vgpu::hostgpu::r39sc {

inline bool on_with(const char* (*get)(const char*)) {
  const char* v = r28_env_with("VGPU_HOST_GPU_SAMECODE", get);
  return v && v[0] == '1' && !v[1];
}
inline bool on() {
  const char* v = r28_env("VGPU_HOST_GPU_SAMECODE");
  return v && v[0] == '1' && !v[1];
}

// Code: sass::Code (sm, section, bytes: the section's in its cubin).
template <class Code>
bool same(const Code& a, const Code& b) {
  return a.sm != 0 && a.sm == b.sm && a.section == b.section && a.bytes && b.bytes && !a.bytes->empty() && *a.bytes == *b.bytes;
}

}  // namespace vgpu::hostgpu::r39sc
