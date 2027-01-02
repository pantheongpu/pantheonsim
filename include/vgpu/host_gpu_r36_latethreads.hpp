// Round 36 part H4 (patch 0171, docs/cardvisible-r36.md): VGPU_HOST_GPU_LATETHREADS, no thread of the card path before the card's driver is wanted.
//
// With a card visible, turbo mode made two threads before main() even when the run was planned in the simulator: HEAPWARM's helper (patch 0149) and
// LOAD's text worker (patch 0074). Both only help launches on the card, and neither is free for the program's own code: glibc takes a stdio lock with
// atomic instructions, and libstdc++ counts a shared_ptr with them, from the process's first thread on. On the A10G rig (EPYC 7R32) an fputc went from
// 3.2 to 13.4 ns; pathfinder, which prints 10 million numbers before its first allocation on the device, lost 0.10 to 0.12 s of 0.93. HEAPWARM's first
// pass, a second after its start, also faulted in up to 128 MiB of heap that a program without card launches never uses.
//
// With the switch both wait for the driver's start (Impl::begin_start): at the program's start when the run is planned on the card (that start is a
// thread itself, so nothing is gained or lost there), at the launch that first goes to the card otherwise, never in a run that stays in the simulator.
// A module whose text was not prepared is read by the launching thread, as before patch 0074. No byte any program or kernel computes can differ.
//   VGPU_HOST_GPU_LATETHREADS   off unless "1" (r28_env)
// The line `host_gpu_latethreads:` at exit says whether the driver was wanted and how many modules were waiting for it at the most.
// No runtime in this header (tests/unit/test_turbo_latethreads_r36.cpp).
#pragma once

#include <atomic>
#include <cstdint>

#include "vgpu/host_gpu_r28_defaults.hpp"

namespace vgpu::hostgpu::r36lt {

using Get = const char* (*)(const char*);
inline bool switch_on(Get get) {
  const char* v = r28_env_with("VGPU_HOST_GPU_LATETHREADS", get);
  return v && v[0] == '1' && !v[1];
}

// Whether some simulated device has begun its driver's start. One for the process: its threads are the process's.
struct Gate {
  bool on = false;                    // set before any thread exists, then only read
  std::atomic<bool> begun{false};
  std::atomic<uint64_t> held{0};      // modules queued with no worker
  bool waits() const { return on && !begun.load(std::memory_order_acquire); }
  // The driver's start begins. True: the first time (the caller starts what waited).
  bool begin() { return !begun.exchange(true, std::memory_order_acq_rel) && on; }
};

}  // namespace vgpu::hostgpu::r36lt

namespace vgpu::hostgpu {
// The process's gate, and the driver's start beginning (src/runtime/host_gpu_r28_load_rt.inc).
r36lt::Gate& r36lt_gate();
void r36lt_begin();
}  // namespace vgpu::hostgpu
