// Round 38 part H (patch 0225, docs/pttrain-r38.md): VGPU_HOST_GPU_SIBLING, a kernel the card's build of a module has only as a stub, and its sibling that works there.
// On by default (kR28DefaultOn); 0 or VGPU_HOST_GPU_DEFAULTS=0: such a launch stays in the simulator, as before.
//
// Why. Turbo gives the card the module's image for the CARD's architecture. PyTorch compiles some kernels for a range of architectures only: in every other image the
// kernel is a stub that says so and fails ("FATAL: kernel `fmha_cutlassF_f32_aligned_64x64_rf_sm75` is for sm75-sm79, but was built for sm86", "Fatal!
// vectorized_elementwise_kernel<8,...> supports only sm_90 and sm_10x"). PyTorch's host side picks the kernel by the architecture the SIMULATED card reports, so on a
// card of another one every such launch was refused (rightly: host_gpu_r27_vars.hpp) and ran in the simulator, and the memory moved for it. Training a 4-layer GPT as
// a T4 on an A10G did not end: attention, forward and backward, is such a kernel there.
//
// What it does. The launch goes to the card as the sibling PyTorch itself would have picked for that card: the same template with another architecture tag or vector
// width, in the same module, called with the same arguments, grid and block:
//  - memory-efficient attention (fmha_cutlass{F,B}_*_sm75): the same block sizes' _sm80, which is for sm80 to sm121. Its shared memory is the launch's
//    choice and another amount than the older one's; both amounts are known for the kernels of kFmha, and no other kernel or amount is taken;
//  - vectorized_elementwise_kernel<8, ..., false>: the one of width 4. The elements a thread takes do not depend on the width (aten/src/ATen/native/cuda/CUDALoops.cuh,
//    elems_per_thread<io_size>), so the grid is the same. The form with 128 bytes a thread (<8, ..., true>) has another grid and no sibling.
// The verdict is then the sibling's own: parameters, launch bound, code classes. A launch it refuses runs in the simulator as the kernel the program asked for.
// The attention's arithmetic is the card's kernel's, whose sums are in another order than the older kernel's: turbo mode only, never exact mode.
// No runtime in this header (tests/unit/test_turbo_sibling_r38.cpp).
#pragma once

#include <cstdint>
#include <cstring>
#include <string>

#include "vgpu/host_gpu_r28_defaults.hpp"

namespace vgpu::hostgpu::r38sb {

inline bool on(const char* (*get)(const char*)) {
  const char* v = r28_env_with("VGPU_HOST_GPU_SIBLING", get);
  return v && *v && std::strcmp(v, "0") != 0 && std::strcmp(v, "off") != 0;
}

struct Fmha {
  const char* kernel;        // without its architecture
  uint32_t asked, needed;    // dynamic shared memory: what the host asks for the _sm75 kernel, and for the _sm80 one (PyTorch 2.14.1)
  bool preload;              // the _sm80 one fills its shared memory ahead (AttentionBackwardKernel's kPreload), which its name says; nothing the host sees depends on it
};
inline constexpr Fmha kFmha[] = {
    {"fmha_cutlassB_f16_aligned_128x64_k65536", 54784, 60928, false},
    {"fmha_cutlassB_f16_aligned_128x64_k65536_dropout", 54784, 60928, false},
    {"fmha_cutlassB_f16_aligned_64x64_k32", 27904, 40192, true},
    {"fmha_cutlassB_f16_aligned_64x64_k32_dropout", 27904, 40192, true},
    {"fmha_cutlassB_f16_aligned_64x64_k64", 27904, 44288, true},
    {"fmha_cutlassB_f16_aligned_64x64_k64_dropout", 27904, 52480, true},
    {"fmha_cutlassB_f32_aligned_64x64_k128", 37120, 67840, false},
    {"fmha_cutlassB_f32_aligned_64x64_k128_dropout", 37120, 67840, false},
    {"fmha_cutlassB_f32_aligned_64x64_k32", 37120, 53504, false},
    {"fmha_cutlassB_f32_aligned_64x64_k32_dropout", 37120, 53504, false},
    {"fmha_cutlassB_f32_aligned_64x64_k64", 37120, 53504, false},
    {"fmha_cutlassB_f32_aligned_64x64_k64_dropout", 37120, 53504, false},
    {"fmha_cutlassB_f32_aligned_64x64_k65536", 37120, 67840, false},
    {"fmha_cutlassB_f32_aligned_64x64_k65536_dropout", 37120, 67840, false},
    {"fmha_cutlassF_f16_aligned_32x128_gmem", 34816, 51200, false},
    {"fmha_cutlassF_f16_aligned_64x64_rf", 18944, 18944, false},
    {"fmha_cutlassF_f32_aligned_32x128_gmem", 27920, 76288, false},
    {"fmha_cutlassF_f32_aligned_64x64_rf", 22016, 36352, false},
    {nullptr, 0, 0, false},
};

struct Answer {
  std::string name;         // the sibling ("": none)
  uint32_t shared = 0;      // the shared memory to launch it with
  const char* why = "";     // none, for a kernel that has the form of one: why not
};

inline size_t once(const std::string& s, const std::string& t) {   // where t is in s, npos when it is not there exactly once
  const size_t at = s.find(t);
  return at == std::string::npos || s.find(t, at + 1) != std::string::npos ? std::string::npos : at;
}

// `sim_sm`: the architecture of the image the simulator runs; `card_sm`: the card's.
inline Answer sibling(const std::string& name, uint32_t shared, int sim_sm, int card_sm) {
  Answer a;
  if (sim_sm == card_sm || sim_sm <= 0 || card_sm <= 0) return a;
  static const std::string kVec = "_ZN2at6native29vectorized_elementwise_kernelILi8E";
  if (name.compare(0, kVec.size(), kVec) == 0) {
    static const std::string kTail = "ELb0EEEviT0_T1_";
    const bool sm9_10 = card_sm / 10 == 9 || card_sm / 10 == 10;
    if (sm9_10 || name.size() < kVec.size() + kTail.size() || name.compare(name.size() - kTail.size(), kTail.size(), kTail) != 0) return a;
    a.name = name;
    a.name[kVec.size() - 2] = '4';
    a.shared = shared;
    return a;
  }
  const size_t f = name.find("fmha_cutlass");
  if (f == std::string::npos || f > 5 || name.compare(0, 2, "_Z") != 0 || card_sm < 80 || card_sm > 121) return a;
  const size_t end = once(name, "_sm75N22PyTorchMemEffAttention"), tag = once(name, "4arch4Sm75E");
  if (end == std::string::npos || tag == std::string::npos) return a;
  const std::string kernel = name.substr(f, end - f);
  for (const Fmha* k = kFmha; k->kernel; ++k) {
    if (kernel != k->kernel) continue;
    if (shared != k->asked) return a.why = "another amount of shared memory than PyTorch 2.14.1 asks for", a;
    a.name = name;
    a.name.replace(end + 3, 2, "80");
    a.name.replace(tag + 8, 2, "80");
    if (k->preload) {
      const size_t at = once(a.name, "ELb0ELi64ELi64ELi");
      if (at == std::string::npos) return Answer{};
      a.name[at + 3] = '1';
    }
    a.shared = k->needed;
    return a;
  }
  return a.why = "no known sibling", a;
}

}  // namespace vgpu::hostgpu::r38sb
