// Turbo (patch 0248, docs/cpuollama-r39.md section 11): whether a launch the simulator runs belongs to a process that uses a host card.
//
// Why it is asked: the card's side counts the simulator's measured seconds. PushRent (vgpu/host_gpu_rows.hpp) keeps every launch here until those seconds
// reach the time the copy of the program's memory to the card would take, and the run history keeps them by kernel. Kernels that became cheap here therefore
// hold a program off its card for more launches: llama3.1:8b's second load on an A10G took 5.2 s, not 4.0 s, with 771 launches in the simulator, not 51.
// So the kernels patch 0248 added run only when no card is in use. What patch 0228 had runs as before, with a card or without.
//
// VGPU_TURBO_OLL40_CARD=1: patch 0248's kernels with a card too; =0: never, as if a card were in use (tests). Not set: by the card.
#ifndef VGPU_EXEC_OLL40_CARD_HPP
#define VGPU_EXEC_OLL40_CARD_HPP

namespace vgpu::exec {

// May the card still run launches? Yes until its driver is known not to start (begun: the start was asked for; done, ok: it ended, and how;
// failed: it was given up).
constexpr bool card_possible(bool begun, bool done, bool ok, bool failed) { return !failed && !(begun && done && !ok); }

// Set by Device::launch around what the simulator runs itself, on the thread that runs it.
inline thread_local bool t_host_card = false;
struct HostCardScope {
  const bool before;
  explicit HostCardScope(bool card) : before(t_host_card) { t_host_card = card; }
  ~HostCardScope() { t_host_card = before; }
  HostCardScope(const HostCardScope&) = delete;
  HostCardScope& operator=(const HostCardScope&) = delete;
};

// Patch 0248's kernels stay out of this launch.
inline bool oll40_added_stay_out(const char* value, bool card) { return value && *value ? *value == '0' : card; }

}  // namespace vgpu::exec

#endif  // VGPU_EXEC_OLL40_CARD_HPP
