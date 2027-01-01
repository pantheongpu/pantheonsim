// Round 36 part K (patch 0173, docs/stubflake-r36.md section 7): when the exit lines that a program did not ask for are printed.
//
// host_gpu_lean: and host_gpu_launchcost_cut: count what two rules of the card path did. Their switches are on by default in turbo mode, so on a machine with
// no card every program ended with two lines about a card it never had. They are said when the card's driver was started in this process (an attempt counts:
// that is what the lines are read for when it fails), or when VGPU_HOST_GPU_LOG asks for the host-GPU log. VGPU_QUIET hides them, as before.
#pragma once

#include <atomic>
#include <cstdlib>

namespace vgpu::hostgpu::r36el {

inline std::atomic<bool> g_driver_started{false};   // (set once by Runtime::Impl::begin_start, never cleared; read in destructors at exit)
inline void note_driver_start() { g_driver_started.store(true, std::memory_order_relaxed); }
inline bool driver_started() { return g_driver_started.load(std::memory_order_relaxed); }

inline bool log_value_on(const char* v) { return v && *v && *v != '0'; }   // (as logging() in host_gpu.cpp reads it)
inline bool say(bool driver, bool log, bool quiet) { return !quiet && (driver || log); }
inline bool say_exit_line(bool quiet) { return say(driver_started(), log_value_on(std::getenv("VGPU_HOST_GPU_LOG")), quiet); }

}  // namespace vgpu::hostgpu::r36el
