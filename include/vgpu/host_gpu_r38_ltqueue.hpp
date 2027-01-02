// Round 38 part Z (patch 0235, docs/firstreq-r38.md): a cuBLASLt product queued behind the launches of the host GPU.
//
// The shim's cublasLtMatmul began with cudaStreamSynchronize, because its own code reads the operands on the host. Under turbo that call waits for every launch queued on
// the card (patch 0062), so a program was stopped at each product, though the product itself is queued there since patch 0105 (VGPU_HOST_GPU_LIBQ): PyTorch's
// decode of a small model has about 15 a token. With VGPU_HOST_GPU_LTQUEUE (on when not set; needs LIBQ) the shim waits for the simulator's work on the stream only, as cuDNN's
// does since 0105, and offers the product to the card; it makes the whole wait when the card's side does not take it, before the host's code reads anything.
// r26_lt reads no device memory, and what a call settles before it is queued is lib_call's rule, unchanged.
//
// No driver here (tests/unit/test_turbo_firstreq_r38.cpp).
#pragma once

#include <cstdlib>
#include <string>

#include "vgpu/host_gpu_r28_defaults.hpp"
#include "vgpu/host_gpu_r30_libq.hpp"

namespace vgpu::hostgpu::r38lt {

inline bool on_with(const char* (*get)(const char*)) {
  const char* mode = get("VGPU_HOST_GPU");
  const char* v = r28_env_with("VGPU_HOST_GPU_LTQUEUE", get);
  return mode && std::string(mode) == "turbo" && v && *v && std::string(v) != "0" && std::string(v) != "off" && r30libq_switches(get).on;
}
inline bool on() {
  static const bool v = on_with([](const char* n) -> const char* { return std::getenv(n); });
  return v;
}

}  // namespace vgpu::hostgpu::r38lt
