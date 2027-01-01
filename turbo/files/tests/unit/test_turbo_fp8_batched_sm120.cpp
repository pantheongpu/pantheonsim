// Patch 0233 (docs/cpubig-r38.md): test_turbo_fp8_batched.cpp on the sm_120a build of the kernel, on the RTX PRO 6000's profile.
#define VGPU_FP8_SM120 1
#include "test_turbo_fp8_batched.cpp"
