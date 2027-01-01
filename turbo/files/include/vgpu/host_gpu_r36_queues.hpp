// Round 36 part X7 (patch 0187, docs/queues-r36.md): VGPU_HOST_GPU_QUEUES, how many hardware work queues turbo asks the card's driver for
// (CUDA_DEVICE_MAX_CONNECTIONS, which the driver reads once, at cuInit).
//
// Turbo has asked for one since round 12, for one reason: every queue costs time when the context is made and taken down (A10G, driver 620: a process that only
// makes the context takes 0.17 s with 1, 0.19 with 2, 0.22 with 4, 0.25 with the driver's own count, 0.29 with 8) and about 16 MiB of host memory. It was never
// there for ordering: every launch, graph and copy of the runtime goes to the context's null stream, which the driver keeps in order whatever the count. The
// card's own libraries do use streams of their own (cuDNN runs parts of one convolution side by side), and with one queue those parts wait for one another.
//
//   not set     auto (kNotSet; round 37 part F, docs/queues-r37.md); 1 with VGPU_HOST_GPU_DEFAULTS=0
//   auto        kAutoLibs for a program that has cuDNN loaded when the driver starts, 1 for any other
//   1 to 32     that many (32 is the driver's own limit)
//   driver      nothing is asked for: the driver's own count
//   anything else reads as not set. A CUDA_DEVICE_MAX_CONNECTIONS the user set wins over all of these.
//
// No driver, no device (tests/unit/test_turbo_queues_r36.cpp).
#pragma once

#include <cstdlib>
#include <cstring>

#include "vgpu/host_gpu_r28_defaults.hpp"

namespace vgpu::hostgpu::r36q {

inline constexpr int kDefault = 1, kMax = 32, kAutoLibs = 2;
inline constexpr int kDriver = 0, kAuto = -1;   // (what parse gives besides a count)
inline constexpr int kNotSet = kAuto;

inline int parse(const char* v, bool defaults_off = false) {
  const int unset = defaults_off ? kDefault : kNotSet;
  if (!v || !*v) return unset;
  if (std::strcmp(v, "auto") == 0) return kAuto;
  if (std::strcmp(v, "driver") == 0) return kDriver;
  int n = 0;
  for (const char* p = v; *p; ++p) {
    if (*p < '0' || *p > '9' || n > kMax) return unset;
    n = 10 * n + (*p - '0');
  }
  return n >= 1 && n <= kMax ? n : unset;
}
inline int setting() { return parse(std::getenv("VGPU_HOST_GPU_QUEUES"), r28_defaults_off(std::getenv("VGPU_HOST_GPU_DEFAULTS"))); }

// A loaded file that is cuDNN (the program's: the simulator's shim has the same name). Its parts (libcudnn_graph, ...) are only there with it.
inline bool is_cudnn(const char* path) {
  if (!path) return false;
  const char* s = std::strrchr(path, '/');
  s = s ? s + 1 : path;
  return std::strncmp(s, "libcudnn.so", 11) == 0;
}

// The count to ask for; 0: ask for nothing.
inline int count(int parsed, bool cudnn_loaded) { return parsed == kAuto ? (cudnn_loaded ? kAutoLibs : kDefault) : parsed; }

}  // namespace vgpu::hostgpu::r36q
