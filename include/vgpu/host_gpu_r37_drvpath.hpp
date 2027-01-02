// Round 37 part J (patch 0204, docs/qwen4bypass-r37.md), VGPU_HOST_GPU_DRVPATH: patch 0184's launch sites for a program's cuLaunchKernel and cuLaunchKernelEx. On when not set since round 38 (patch 0221); "0" turns it off
// (read through r28_env), and nothing without VGPU_HOST_GPU_LAUNCHPATH, whose card half (Runtime::learn_site, try_site) it uses as it is.
//
// Triton's launchers call the driver's cuLaunchKernelEx, not cudaLaunchKernel, so 0184's sites, kept by libcudart's shim, never saw them.
// libcuda's shim keeps its own table here. A site is named by the function's handle with the launch's shape. Handles are never given twice and a function
// goes only with its module, which moves the device's unload epoch; a change to a function's attributes moves attr_gen. nvidia/src/driver_r37_drvpath.inc
// has the driver's half. No driver and no card in this header: tests/unit/test_turbo_drvpath_r37.cpp.
#pragma once

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "vgpu/env_r37.hpp"   // (driver_r37_drvpath.inc: the environment as the thread last checked it)
#include "vgpu/host_gpu_r28_defaults.hpp"
#include "vgpu/host_gpu_r36_launchpath.hpp"

namespace vgpu::hostgpu::r37dp {

inline bool on_with(r36lp::Get get) {
  const char* v = r28_env_with("VGPU_HOST_GPU_DRVPATH", get);
  return v && v[0] == '1' && !v[1] && r36lp::on_with(get);
}
inline bool on() {
  static const bool v = on_with(&r36lp::process_env);
  return v;
}

// What the launch call itself says for a site: the legacy, the default and the per-thread stream (0, 1, 2), an argument array, no more shared memory than
// every function may ask for. With `any_stream` a stream the program made too: this engine runs every stream in the order of the calls, and r37dp_launch waits for
// the stream's own host functions and asks whether it is capturing, as cuLaunchKernel_impl does.
inline bool plain_call(uintptr_t stream, bool extra, size_t shared, bool any_stream = false) { return (stream <= 2 || any_stream) && !extra && shared <= r36lp::kMaxShared; }
// Round 39 part f (patch 0246, docs/frameworks-r39.md), VGPU_HOST_GPU_DRVSTREAM=1 (off when not set): XLA, TensorFlow and CuPy launch on streams of their own.
inline bool any_stream_with(r36lp::Get get) {
  const char* v = r28_env_with("VGPU_HOST_GPU_DRVSTREAM", get);
  return v && v[0] == '1' && !v[1];
}
inline bool any_stream() {
  static const bool v = any_stream_with(&r36lp::process_env);
  return v;
}

// An attribute of cuLaunchKernelEx that changes nothing here (cuLaunchKernelEx_impl): all but a cluster shape (4) and a cooperative launch (2, when its value says so).
// Triton gives CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION.
inline bool inert_attribute(uint32_t id, int cooperative) { return id != 4 && (id != 2 || cooperative == 0); }

// A function the kernel calls that needs the launch prepared (the device heap, printf's buffer) or refused (a graph launched from the device).
inline bool bars(const std::string& callee, bool heap) { return heap || callee == "malloc" || callee == "free" || callee == "vprintf" || callee == "cudaGraphLaunch"; }

struct Counts {   // (the driver shim's lock held)
  uint64_t sent = 0, learned = 0, ordinary = 0;   // ordinary: plain calls the sites did not send
};
inline Counts g_counts;
inline std::atomic<uint64_t> g_attr_gen{1};
inline void attributes_changed() { g_attr_gen.fetch_add(1, std::memory_order_acq_rel); }
inline void line(const Counts& c, char* out, size_t n) {
  std::snprintf(out, n, "host_gpu_drvpath: on=1 sent=%llu learned=%llu ordinary=%llu", static_cast<unsigned long long>(c.sent), static_cast<unsigned long long>(c.learned), static_cast<unsigned long long>(c.ordinary));
}

}  // namespace vgpu::hostgpu::r37dp
