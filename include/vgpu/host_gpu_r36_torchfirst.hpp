// Round 36 part L5 (patch 0176, docs/torchfirst-r36.md): VGPU_HOST_GPU_TORCHFIRST, a PyTorch program's first run does not start in the simulator.
// Off unless set (or in kR28DefaultOn); read through r28_env.
//
// Why. TORCHK (patch 0080) starts the card-first admission at the first cuDNN, cuFFT, cuSOLVER or cuSPARSE call the card computed. A model with no
// convolution makes none, so its first run is the router's cold run: today's size rules until 2,000 units and 2 s have passed. A program of large kernels,
// a few hundred launches a step, stays there for many steps, and the size rules price every tracked byte against a lower bound of the simulator's time.
//
// What it does. A program that has libtorch_cuda.so mapped, has no record in the route table and has not chosen a policy itself runs its first run under
// the card policy from the first launch. The run is priced as the card's first run. The next one tries the CPU side against it, held to a tenth of the
// card's run (Session::kFirstTrialHard), and a later one the default, unless the CPU side was out (r3::plan3).
// The first run goes back to today's rules once changes of side cost it (patch 0119's rule, r32allback::backs_off): it is then a cold run, and recorded
// as one, so the later runs are planned as without the switch.
// A program with a record is planned as before. No runtime in this header (tests/unit/test_turbo_torchfirst_r36.cpp).
#pragma once

#include <link.h>

#include <cstring>

#include "vgpu/host_gpu_r28_defaults.hpp"
#include "vgpu/host_gpu_r36_torchfirst2.hpp"   // (round 36 part T7, patch 0183: the rule for a card of another architecture)

namespace vgpu::hostgpu::r36tf {

inline bool on_value(const char* v) { return v && *v && std::strcmp(v, "0") != 0 && std::strcmp(v, "off") != 0; }
inline bool on(const char* (*get)(const char*)) { return on_value(r28_env_with("VGPU_HOST_GPU_TORCHFIRST", get)); }

// The file name of a mapped object's path is PyTorch's CUDA library.
inline bool is_torch(const char* path) {
  if (!path) return false;
  const char* s = std::strrchr(path, '/');
  return std::strcmp(s ? s + 1 : path, "libtorch_cuda.so") == 0;
}
inline bool torch_loaded() {
  return ::dl_iterate_phdr([](dl_phdr_info* i, size_t, void*) { return is_torch(i->dlpi_name) ? 1 : 0; }, nullptr) != 0;
}

}  // namespace vgpu::hostgpu::r36tf
