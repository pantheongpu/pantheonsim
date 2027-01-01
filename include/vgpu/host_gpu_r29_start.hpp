// Round 29 part E (patch 0095, docs/start-r29.md): VGPU_HOST_GPU_START=1, the once-only work of a process's first forward made cheaper.
//
//  1. The SASS "runs in full" cache (src/sass/ok_cache.cpp) lives in a directory of its own, <cache>/pantheonsim/sass-ok/, made 0700. Its old
//     place, <cache>/pantheonsim/, is made by the host-GPU history (host_gpu_history.hpp) with mode 0777 less the umask: 0775 under Ubuntu's
//     umask 002, which the cache rightly refuses to trust (a directory others could write), so the cache was never read nor written and every
//     process decoded every word of every cubin it loaded again (measured on the A10G: 0.5 s of mini-Ergo's first forward).
//  2. pick_cubin decompresses only the cubins of the architecture it will pick (nvidia/src/fatbin.cpp best_elf_arch, read from the entry
//     headers), not every cubin of the same major no newer than the device: PyTorch's fatbins hold an sm_80 and an sm_86 cubin of each module.
// Off unless VGPU_HOST_GPU_START=1; the round 29 fold turns it on when not set (host_gpu_r28_defaults.hpp; any mode: both pieces are the simulator's loader, and neither changes what runs: the cache keys are of the
// image's bytes and only passes are kept; the cubin picked is the one the old walk picked).
#pragma once

#include <cstdlib>

#include "vgpu/host_gpu_r28_defaults.hpp"   // (round 29 fold: on when not set)

namespace vgpu::hostgpu {

// Read once per process.
inline bool r29_start_on() {
  static const bool on = [] {
    const char* v = r28_env("VGPU_HOST_GPU_START");
    return v && v[0] == '1' && v[1] == '\0';
  }();
  return on;
}

}  // namespace vgpu::hostgpu
