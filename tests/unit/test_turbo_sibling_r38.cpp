// Round 38 part H (patch 0225, docs/pttrain-r38.md): which kernel stands in for one the card's image has only as a stub. No card.
#include "vgpu/host_gpu_r38_sibling.hpp"
#include "vtest.hpp"

namespace sb = vgpu::hostgpu::r38sb;

static const std::string kF75 =
    "_Z39fmha_cutlassF_f32_aligned_64x64_rf_sm75N22PyTorchMemEffAttention15AttentionKernelIfN7cutlass4arch4Sm75ELb1ELi64ELi64ELi64ELb1ELb1EE6ParamsE";
static const std::string kF80 =
    "_Z39fmha_cutlassF_f32_aligned_64x64_rf_sm80N22PyTorchMemEffAttention15AttentionKernelIfN7cutlass4arch4Sm80ELb1ELi64ELi64ELi64ELb1ELb1EE6ParamsE";
static const std::string kVec8 = "_ZN2at6native29vectorized_elementwise_kernelILi8ENS0_11FillFunctorIjEESt5arrayIPcLm1EELb0EEEviT0_T1_";
static const std::string kVec4 = "_ZN2at6native29vectorized_elementwise_kernelILi4ENS0_11FillFunctorIjEESt5arrayIPcLm1EELb0EEEviT0_T1_";

static uint32_t asked(const char* kernel) {
  for (const sb::Fmha* k = sb::kFmha; k->kernel; ++k)
    if (std::string(k->kernel) == kernel) return k->asked;
  return ~0u;
}
static uint32_t needed(const char* kernel) {
  for (const sb::Fmha* k = sb::kFmha; k->kernel; ++k)
    if (std::string(k->kernel) == kernel) return k->needed;
  return ~0u;
}

VTEST(on_unless_switched_off) {
  VCHECK(sb::on([](const char*) -> const char* { return nullptr; }));
  VCHECK(!sb::on([](const char* n) -> const char* { return std::string(n) == "VGPU_HOST_GPU_DEFAULTS" ? "0" : nullptr; }));
  VCHECK(!sb::on([](const char* n) -> const char* { return std::string(n) == "VGPU_HOST_GPU_SIBLING" ? "0" : nullptr; }));
  VCHECK(sb::on([](const char* n) -> const char* { return std::string(n) == "VGPU_HOST_GPU_SIBLING" ? "1" : nullptr; }));
}

VTEST(attention_of_an_older_card_goes_on_as_the_sm80_one) {
  const uint32_t a = asked("fmha_cutlassF_f32_aligned_64x64_rf"), n = needed("fmha_cutlassF_f32_aligned_64x64_rf");
  VCHECK(n == 36352);
  const sb::Answer r = sb::sibling(kF75, a, 75, 86);
  VCHECK(r.name == kF80);
  VCHECK(r.shared == n);
  for (const int card : {80, 86, 89, 90, 120}) VCHECK(sb::sibling(kF75, a, 75, card).name == kF80);
}

VTEST(half_precision_and_backward_names) {   // (as they are in libtorch_cuda.so of PyTorch 2.14.1)
  const struct { const char *kernel, *asks, *gets; } k[] = {
      {"fmha_cutlassF_f16_aligned_64x64_rf",
       "_Z39fmha_cutlassF_f16_aligned_64x64_rf_sm75N22PyTorchMemEffAttention15AttentionKernelIN7cutlass6half_tENS1_4arch4Sm75ELb1ELi64ELi64ELi64ELb1ELb1EE6ParamsE",
       "_Z39fmha_cutlassF_f16_aligned_64x64_rf_sm80N22PyTorchMemEffAttention15AttentionKernelIN7cutlass6half_tENS1_4arch4Sm80ELb1ELi64ELi64ELi64ELb1ELb1EE6ParamsE"},
      {"fmha_cutlassB_f16_aligned_64x64_k64_dropout",
       "_Z48fmha_cutlassB_f16_aligned_64x64_k64_dropout_sm75N22PyTorchMemEffAttention23AttentionBackwardKernelIN7cutlass4arch4Sm75ENS1_6half_tELb1ELb1ELb0ELi64ELi64ELi64ELb0EE6ParamsE",
       "_Z48fmha_cutlassB_f16_aligned_64x64_k64_dropout_sm80N22PyTorchMemEffAttention23AttentionBackwardKernelIN7cutlass4arch4Sm80ENS1_6half_tELb1ELb1ELb1ELi64ELi64ELi64ELb0EE6ParamsE"},
      {"fmha_cutlassB_f16_aligned_128x64_k65536",
       "_Z44fmha_cutlassB_f16_aligned_128x64_k65536_sm75N22PyTorchMemEffAttention23AttentionBackwardKernelIN7cutlass4arch4Sm75ENS1_6half_tELb1ELb0ELb0ELi128ELi64ELi65536ELb0EE6ParamsE",
       "_Z44fmha_cutlassB_f16_aligned_128x64_k65536_sm80N22PyTorchMemEffAttention23AttentionBackwardKernelIN7cutlass4arch4Sm80ENS1_6half_tELb1ELb0ELb0ELi128ELi64ELi65536ELb0EE6ParamsE"}};
  for (const auto& x : k) {
    const sb::Answer r = sb::sibling(x.asks, asked(x.kernel), 75, 86);
    VCHECK(r.name == x.gets);
    VCHECK(r.shared == needed(x.kernel));
  }
}

VTEST(attention_that_has_no_sibling_stays) {
  const uint32_t a = asked("fmha_cutlassF_f32_aligned_64x64_rf");
  VCHECK(sb::sibling(kF75, a, 75, 75).name.empty());       // (the card's own architecture)
  VCHECK(sb::sibling(kF80, a, 86, 75).name.empty());       // (an older card: not known there)
  VCHECK(sb::sibling(kF75, a, 75, 72).name.empty());
  VCHECK(sb::sibling(kF75, a, 75, 130).name.empty());      // (past what PyTorch says the sm80 one is for)
  VCHECK(sb::sibling(kF75, a, 0, 86).name.empty());
  const sb::Answer other = sb::sibling(kF75, a + 256, 75, 86);   // (another PyTorch: its kernels' shared memory is not known)
  VCHECK(other.name.empty() && *other.why);
  std::string rf128 = kF75;                                // (T4: 32 queries a block, the newer one 64: another grid)
  rf128.replace(rf128.find("64x64"), 5, "32x128");
  VCHECK(sb::sibling(rf128, a, 75, 86).name.empty());
  std::string twice = kF75 + kF75;
  VCHECK(sb::sibling(twice, a, 75, 86).name.empty());
  std::string notag = kF75;
  notag.replace(notag.find("4arch4Sm75"), 10, "4arch4Sm99");
  VCHECK(sb::sibling(notag, a, 75, 86).name.empty());
}

VTEST(width_eight_goes_on_as_width_four_off_sm90_and_sm10x) {
  for (const int card : {75, 80, 86, 89, 120}) {
    const sb::Answer r = sb::sibling(kVec8, 0, 90, card);
    VCHECK(r.name == kVec4 && r.shared == 0);
  }
  VCHECK(sb::sibling(kVec8, 0, 90, 100).name.empty());     // (it has the real one)
  VCHECK(sb::sibling(kVec8, 0, 100, 90).name.empty());
  VCHECK(sb::sibling(kVec8, 0, 90, 90).name.empty());
  std::string wide = kVec8;                                // (128 bytes a thread: another grid)
  wide.replace(wide.rfind("Lb0"), 3, "Lb1");
  VCHECK(sb::sibling(wide, 0, 107, 86).name.empty());
  VCHECK(sb::sibling(kVec4, 0, 90, 86).name.empty());
}

VTEST(other_kernels_are_left_alone) {
  for (const char* n : {"", "_Z4axpyPfPKff", "fmha_cutlassF", "_Z3fmha_cutlass", "_ZN2at6native29vectorized_elementwise_kernelILi8E"}) {
    const sb::Answer r = sb::sibling(n, 0, 90, 86);
    VCHECK(r.name.empty() && !*r.why);
  }
}
VTEST_MAIN
