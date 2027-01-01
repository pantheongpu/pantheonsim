// Round 30 part I (patch 0108, docs/moe35-r30.md): VGPU_HOST_GPU_LIBS_SAME, the card's bits for every library call (off unless set).
//
// qwen3.5:35b-a3b under Ollama on the RTX PRO 6000 makes 78 cublasSgemm calls in its prefill, with the handle in CUBLAS_TF32_TENSOR_OP_MATH: 39 of
// 256 x 62 x 2048 (the MoE router's logits) and 39 of 1 x 4 x 2048 (8192 multiply-adds). The card path gave the card's cuBLAS only some of them:
//  - calls under VGPU_HOST_GPU_LIBS_MIN_WORK (65536 multiply-adds) are never offered: the shim computes them itself;
//  - a new shape's first calls go the old way while the library loads its kernel (VGPU_HOST_GPU_LIBS_WARM);
//  - the measured rule may keep a call on the host.
// The shim's product of a TF32-mode SGEMM is not the card cuBLAS's (another kernel, another order of sums), and the router's top-k expert choice and
// the shared-expert gate carry the difference to the logits: token 0's logprob off by 0.045, and a flip at token 14, where native's top two are 0.011
// apart. With every call on the card's cuBLAS the run is bit for bit native's (docs/moe35-r30.md).
//
// With the switch (1): the library calls the card can take all go to the card's library, as VGPU_HOST_GPU_LIBS_FORCE (no measured rule, no warm-up
// on the old path, no call around a starting driver), and the minimum work is 0 unless VGPU_HOST_GPU_LIBS_MIN_WORK is set; the same for the
// round 28 libraries (VGPU_HOST_GPU_LIBS2_FORCE, VGPU_HOST_GPU_LIBS2_MIN_WORK). Read through r28_env (VGPU_HOST_GPU_DEFAULTS=0 turns it off once it
// is a default). What it does not change: a call made while a stream is captured, a call the router's CPU policy takes, and the held product of
// VGPU_HOST_GPU_ALL without TORCHK (r27_libs_step_aside) stay where they were.
// No driver in this header (tests/unit/test_turbo_libsame_r30.cpp).
#pragma once

#include <cstdlib>

#include "vgpu/host_gpu_r28_defaults.hpp"

namespace vgpu::hostgpu::r30ls {

inline bool on_value(const char* v) { return v && *v && !(v[0] == '0' && !v[1]) && !(v[0] == 'o' && v[1] == 'f' && v[2] == 'f' && !v[3]); }

// The switch, with `get` as the environment (getenv, or r28_env itself: the switch is not one of 0090's defaults).
inline bool same_on(const char* (*get)(const char*)) { return on_value(r28_env_with("VGPU_HOST_GPU_LIBS_SAME", get)); }

// The minimum work of a call that is offered: the variable's value when set, else 0 with the switch on, else `dflt`.
inline double min_work(bool same, const char* min_work_env, double dflt) {
  if (min_work_env && *min_work_env) return std::strtod(min_work_env, nullptr);
  return same ? 0.0 : dflt;
}

}  // namespace vgpu::hostgpu::r30ls
