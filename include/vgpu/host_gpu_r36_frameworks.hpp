// Round 36 part C7 (patch 0192, docs/frameworks-r36.md): VGPU_HOST_GPU_FRAMEWORKS=1 (off when not set; read through r28_env). What JAX needs that the
// simulator answers wrongly without it, measured on an A10G (driver 620.70):
//   - the pointer queries know memory mapped with cuMemMap (XLA's default allocator): cuPointerGetAttribute(s) and cuMemGetAddressRange;
//   - cp.async's fourth operand may be a predicate (XLA's matmul kernels): true writes zeros, false copies. It was read as the 32-bit register that has
//     the predicate's number, a silently wrong size. And a size of 3, 5, 6 or 7 (up to 15) bytes is copied, not refused;
//   - the card's cuDNN is found in the wheels beside TensorFlow and JAX, as it is beside PyTorch (without it their convolutions ran on the host);
//   - cuGraphExecNodeSetParams takes a child graph (a library call inside XLA's command buffer) as cuGraphExecChildGraphNodeSetParams does;
//   - a cuDNN execution plan can be built again from its text (cudnn_r36_frameworks.inc).
#pragma once

#include <cstdint>
#include <cstring>
#include <string>

#include "vgpu/host_gpu_r28_defaults.hpp"

namespace vgpu::hostgpu::r36fw {

inline bool on_value(const char* v) { return v && *v && !(v[0] == '0' && !v[1]) && std::strcmp(v, "off") != 0; }
inline bool on(const char* (*get)(const char*)) { return on_value(r28_env_with("VGPU_HOST_GPU_FRAMEWORKS", get)); }
inline bool on() {
  static const bool v = on_value(r28_env("VGPU_HOST_GPU_FRAMEWORKS"));
  return v;
}

// The bytes of the next load of a copy with `left` bytes to go: 8, 4, 2 or 1. The source of a cp.async is aligned to its size, so each load is aligned.
inline uint32_t chunk_of(uint64_t left) { return left >= 8 ? 8 : left >= 4 ? 4 : left >= 2 ? 2 : 1; }

// What MemoryManager::vmm_range finds at an address: the reservation around it and the mapping under it (map_size 0: nothing is mapped there).
struct VmmRange {
  uint64_t res_base = 0, res_size = 0, map_base = 0, map_size = 0;
  bool readable = false;   // cuMemSetAccess granted a device access to the mapping
};

// <site-packages>/nvidia/cudnn of the process whose /proc/self/maps text is `maps`, when it has loaded TensorFlow or JAX ("" otherwise): a directory from which
// ../../nvidia/<wheel>/lib leads to NVIDIA's wheels, which is what lib2_dirs (vgpu/host_gpu_r28_libs2.hpp) does with PyTorch's lib directory.
inline std::string wheel_dir(const std::string& maps) {
  for (const char* tail : {"/tensorflow/libtensorflow_framework.so.2", "/jaxlib/_jax.so"}) {
    const size_t at = maps.find(tail);
    if (at == std::string::npos) continue;
    const size_t line = maps.rfind('\n', at) + 1;   // (npos + 1 is 0: the first line)
    const size_t slash = maps.find('/', line);
    return maps.substr(slash, at - slash) + "/nvidia/cudnn";
  }
  return "";
}

}  // namespace vgpu::hostgpu::r36fw
