// Round 36 part U (patch 0157, docs/qwen4-r36.md): VGPU_HOST_GPU_EVENTTIME.
//
// Turbo mode queues launches on the card and returns; an event is stamped with the host's clock when it is recorded. cudaEventElapsedTime over queued
// launches is then the time it took to queue them, not to run them. A program that sizes its work by that time does too much of it: Triton's autotuner
// (triton.testing.do_bench: repeats = 100 ms / measured time) made 129,221 launches for Qwen4-35B-A3B where the card alone makes 24,356.
//
// VGPU_HOST_GPU_EVENTTIME=1 (read through r28_env; off when not set): an event made with timing, recorded outside a capture, waits for the launches queued on
// the card before it is stamped. Events made with cudaEventDisableTiming (CU_EVENT_DISABLE_TIMING) never wait, so programs that use events for order only
// (PyTorch's default) keep their queue. Nothing in exact mode or without a card: the wait is Device::card_settle, which does nothing there.
// The summary line at exit: host_gpu_eventtime: on=1 waits=<timing records that waited> wait_s=<their time>. No driver in this header.
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>

#include "vgpu/host_gpu_r28_defaults.hpp"

namespace vgpu::hostgpu::r36et {

inline bool on_value(const char* v) { return v && v[0] == '1' && !v[1]; }
inline bool on_with(const char* (*get)(const char*)) { return on_value(r28_env_with("VGPU_HOST_GPU_EVENTTIME", get)); }
inline bool on() {
  static const bool v = on_value(r28_env("VGPU_HOST_GPU_EVENTTIME"));
  return v;
}
// Whether a record waits first: the switch, an event that can be timed, and work that runs now (a capture only notes a position).
inline bool waits(bool on, bool timing, bool capturing) { return on && timing && !capturing; }

struct Stats {
  std::atomic<uint64_t> waits{0}, ns{0};
};
inline Stats& stats() {
  static Stats s;
  return s;
}
// Runs `settle` (the wait for the card) and counts it.
template <class F>
inline void wait(F&& settle) {
  const auto t0 = std::chrono::steady_clock::now();
  settle();
  stats().ns.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count()), std::memory_order_relaxed);
  stats().waits.fetch_add(1, std::memory_order_relaxed);
}
inline void summary() {
  if (!on()) return;
  std::fprintf(stderr, "host_gpu_eventtime: on=1 waits=%llu wait_s=%.6f\n", static_cast<unsigned long long>(stats().waits.load()), static_cast<double>(stats().ns.load()) * 1e-9);
}

}  // namespace vgpu::hostgpu::r36et
