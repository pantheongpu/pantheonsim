// Round 28 part O (turbo patch 0071, docs/launchq-r28.md): the fixed cost of a launch on the card.
// No driver, no card in this header: what is decided, unit tested (tests/unit/test_turbo_launchq_r28.cpp).
#pragma once

#include <cstddef>
#include <cstdint>

namespace vgpu::hostgpu::r28q {

// A switch of this part: unset or empty gives `unset`; "0" is off; anything else is on.
inline bool switch_on(const char* v, bool unset) {
  if (!v || !*v) return unset;
  return !(v[0] == '0' && !v[1]);
}

// ---- (2) the passes over the tracked allocations, per launch on the card ---------------------------------------------------------------------------
// After a launch of a kernel whose stores are not recorded, every chunk of every tracked allocation is the card's. The next such launch has to mark
// again only the allocations that changed in between (the gate pulled or dropped chunks, a push made chunks shared). The runtime notes them at
// update_slot. The list is trusted only when it is complete, and that is checked, not assumed: Residency counts the objects that changed since the
// last mark (Residency::rebase / changed_objects), and the list must name exactly that many changed allocations. Anything else (a change that did not
// pass update_slot, a temporary Residency assigned over a changed one, entries that came or went, a second runtime) gives the full pass.

// The noted list is dropped past this many entries (the full pass is then no dearer), until the next full mark.
inline constexpr size_t kMaxNoted = 512;

struct MarkState {
  bool on = false;           // VGPU_HOST_GPU_LAUNCHQ
  bool based = false;        // a mark was made and its count runs (rebase)
  bool list_ok = false;      // the noted list was not dropped since
  uint64_t noted_entries_epoch = 0, entries_epoch = 0;   // the table's entries at the mark, and now (home_epoch)
  uint64_t changed_objects = 0;   // Residency::changed_objects()
  uint64_t listed_changed = 0;    // distinct noted allocations whose Residency changed since the mark
  bool several_runtimes = false;  // the count is the process's: with two runtimes it is not this table's
  bool verify = false;
};
// Whether the marks after a launch may be made on the noted allocations alone.
inline bool marks_listed(const MarkState& m) {
  return m.on && m.based && m.list_ok && !m.verify && !m.several_runtimes && m.noted_entries_epoch == m.entries_epoch && m.changed_objects == m.listed_changed;
}
// Whether the byte sums of a launch (to push, only on the card) may be skipped: they feed the size rules and the log only.
inline bool sums_unused(bool on, bool fit_send, bool size_rules, bool verify, bool logging) { return on && fit_send && !size_rules && !verify && !logging; }

// ---- (3) a cuBLAS product while the card holds the memory: queued like a launch --------------------------------------------------------------------
// Not waited for when launches are (patch 0062's rule: batching on, not verifying, one runtime); the wait is the next settle's.
inline bool product_queued(bool on, bool batch, bool verify, bool several_runtimes) { return on && batch && !verify && !several_runtimes; }
// The settle before the product is needed only for a write map that is due (its chunks are marked from it); queued kernels need none: the product
// is ordered after them on the card's stream.
inline bool product_settles_first(bool on, bool map_due) { return !on || map_due; }

// ---- (4) the history of a program that never used the driver ---------------------------------------------------------------------------------------
// A run that was not held, whose record says nothing yet, and that never waited for the driver (no launch, product, operation or library call went to
// the card) prestarted it for nothing (0.08 s of every run on the L4). Its record becomes "candidate": the next run holds the driver back, and its
// own verdict (tiny or long, by the simulator's time) then stands, as for any candidate.
inline bool never_used_candidate(bool on, bool held, bool verdict_unknown, bool driver_awaited, bool any_fault) {
  return on && !held && verdict_unknown && !driver_awaited && !any_fault;
}
// (round 37 part C, patch 0198, docs/settle-r37.md) A run that the router planned on the CPU never used the driver by the router's choice: only its own time says
// whether the program is short. It is when its kernels took the simulator some time and less than `tiny_s` (the history's bound for a tiny program), and no library call
// was computed on the host: the hold ends by simulator time, which library calls do not spend. (Such a run's launches are not in the history's own count.)
inline bool planned_cpu_short(double sim_s, double lib_host_s, double tiny_s) { return sim_s > 0 && sim_s < tiny_s && lib_host_s <= 0; }
// A held run's own verdict is by the simulator's time alone, so a program of library calls stayed "tiny" for good, whatever they took on the host (m @ m, 200 times: 0.16 to
// 0.27 s). With the calls' time counted such a run is long, which also mends a record made before this patch.
inline bool held_is_long(double sim_s, double lib_host_s, double tiny_s) { return lib_host_s > 0 && sim_s + lib_host_s >= tiny_s; }

}  // namespace vgpu::hostgpu::r28q
