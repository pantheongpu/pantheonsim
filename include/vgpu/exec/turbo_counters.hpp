// Round 27, patch 0066 (docs/turbo-jit-r27.md): turbo does not keep the SASS executor's memory counters when nothing reads them.
//
// The memory counters are the LaunchStats fields the executor's count_* functions keep (src/sass/exec_ops.inc): global, shared and local
// loads and stores, their bytes, the 32-byte sectors and requests, the shared-memory bank conflicts. Working them out is a large part of a
// memory-bound kernel's time on the simulator (the bank passes of every shared access, the distinct sectors of every global one): 1.10x
// geometric mean over the 22 programs of the engine's round 15, up to 1.64x. Turbo promises no counters, so it skips them, except where
// something reads them. The instruction counters (inst_executed, the mix, divergent branches), the atomics and the barriers are kept: they
// are cheap, and the simulator's own rules (the JIT's share rule, the step budget) use them.
//
// What reads the memory counters, each of which keeps them (the doc's list):
//   * VGPU_COUNTERS (the per-launch report on stderr, src/runtime/runtime.cpp report_counters);
//   * VGPU_COUNTERS_FILE (record_counters, what `vgpu ncu` reads);
//   * VGPU_TURBO_COUNTERS=1 (keep them, nothing else changed);
//   * the turbo direct paths' trust checks (vgpu/sass/fp4_direct.hpp, small_direct.hpp, fp4_gemm_direct.hpp): a launch whose simulator
//     run is the check of a host result keeps them (Runner::keep_memory_counts in sass::launch);
//   * the result cache (src/runtime/memo.cpp): it stores a launch's counters and gives them back on a hit, so the key of a process that
//     skips them holds that fact, and a run that reads counters never gets an entry stored without them.
// Not readers: the CUPTI shim (it reports no metrics: nvidia/src/cupti_api.cpp), VGPU_KERNEL_DIGEST (a hash of memory, not of counters),
// the PTX interpreter (it keeps its own counters, untouched here), the tier's and the JIT's statistics (instruction counts).
//
// Simple mode never skips: the rule needs turbo (vgpu::simd::turbo::cpu_turbo_enabled(), the one gate).
#pragma once

#include <cstdlib>

namespace vgpu::simd::turbo {
bool cpu_turbo_enabled();
}

namespace vgpu::exec::turbo_counters {

// A variable that is set to something other than "0" (the way VGPU_COUNTERS is read).
inline bool on(const char* v) { return v && v[0] && v[0] != '0'; }

// The rule, on its inputs (tests/unit/test_turbo_counters.cpp checks it case by case): skip only in turbo, and only when no reader asked.
inline bool skip_rule(bool turbo, const char* turbo_counters, const char* counters, const char* counters_file) {
  if (!turbo) return false;
  if (on(turbo_counters) || on(counters)) return false;
  if (counters_file && *counters_file) return false;
  return true;
}

// The process's answer, latched at its first launch (VGPU_COUNTERS and VGPU_COUNTERS_FILE are latched the same way by the runtime).
inline bool skip_memory_counts() {
  static const bool v = skip_rule(vgpu::simd::turbo::cpu_turbo_enabled(), std::getenv("VGPU_TURBO_COUNTERS"), std::getenv("VGPU_COUNTERS"),
                                  std::getenv("VGPU_COUNTERS_FILE"));
  return v;
}

}  // namespace vgpu::exec::turbo_counters
