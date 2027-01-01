// Round 33 part C (patch 0123, docs/tf32warm-r33.md): VGPU_HOST_GPU_LIBS_TF32_WARM, a narrower form of VGPU_HOST_GPU_LIBS_SAME_TF32 (off unless set).
//
// VGPU_HOST_GPU_LIBS_SAME_TF32 (0114, docs/same35-r31.md) gives the reduced-precision f32 products (r31st::call_reduced: Ollama's cublasSgemm in TF32
// math) LIBS_SAME's treatment: no minimum work, no measured rule, and no old way while the driver starts or while the library warms a new shape. Round 32
// (docs/tf32default-r32.md) found the last part costly: every fresh Ollama server waits for the driver and the library's first call of each shape on the
// calling thread (granite3.1-moe:1b first token +3%), and a series' first run pays the library's kernel set-up there (+3-10 s).
//
// With this switch a call of the same class skips the minimum work and the measured rule as under SAME_TF32, but keeps the old way(s) every other call has:
//   1 (or on)  both: the driver still starting (the call on the host now) and a new shape (the old way while the library warms it on its own thread);
//   start      only while the driver starts (a new shape's first call waits for the library on the calling thread);
//   shape      only while a new shape warms (the call waits for the starting driver).
// VGPU_HOST_GPU_LIBS_SAME_TF32=1 or VGPU_HOST_GPU_LIBS_SAME=1 still force the class (no old way). Read through r28_env (VGPU_HOST_GPU_DEFAULTS=0 turns
// it off if it becomes a default). No driver in this header (tests/unit/test_turbo_tf32warm_r33.cpp).
#pragma once

#include <cstring>

#include "vgpu/host_gpu_r28_defaults.hpp"

namespace vgpu::hostgpu::r33tw {

inline constexpr int kStart = 1, kShape = 2;   // the old ways kept (bits)

// 0: off; kStart | kShape: "1" / "on" (or any other set value but "0" / "off"); kStart: "start"; kShape: "shape".
inline int mode_of(const char* v) {
  if (!v || !*v || (v[0] == '0' && !v[1]) || !std::strcmp(v, "off")) return 0;
  if (!std::strcmp(v, "start")) return kStart;
  if (!std::strcmp(v, "shape")) return kShape;
  return kStart | kShape;
}
inline int mode(const char* (*get)(const char*)) { return mode_of(r28_env_with("VGPU_HOST_GPU_LIBS_TF32_WARM", get)); }
inline const char* mode_name(int m) { return m == kStart ? "start" : m == kShape ? "shape" : m ? "1" : "0"; }

}  // namespace vgpu::hostgpu::r33tw
