// Round 35 part B (patch 0146, docs/qwen4b-r35.md): Qwen4's remaining simulator time on a cold run. Two switches.
//
// VGPU_HOST_GPU_SETTLESCAN: the keep walk (Impl::settle_keeps_for_launch) in few scans.
// Before a launch of the program's on the card, every chunk the card keeps (round 15) is judged: a chunk whose pages the simulator did not write is
// shared again, the others are pushed (keep_settle, vgpu/host_gpu_resident.hpp). keep_settle asks the kernel (PAGEMAP_SCAN) once for every run of
// chunks whose host memory is contiguous, with a 64-region answer that lists every region of the run, written or not. The simulator's heap hands out
// chunks in 2 MiB blocks, so Qwen4-35B-A3B-FP8's 57 GB of weights are ~28,000 runs: a walk made ~40,000 ioctls, and the cold default policy made 514
// walks (20.3M ioctls in one run, round 35 part B's census). Sending the batched FP8 matmul to the card (one more walk per launch, 173 more walks)
// moved its 16 s of simulator time into these scans: 61% of the decode's samples, the tokens no faster (docs/qwen4b-r35.md section 2).
// With SETTLESCAN on, settle_runs below:
//   * gathers the runs of every kept range first (the same runs keep_settle makes, the same chunks lapse or are still kept before any scan: another
//     host pointer, no memory of its own);
//   * sorts them by host address and joins neighbours that one registration of the write watch covers (WriteWatch::covers: a joined span holds no
//     page outside a watched mapping, so the kernel's check of the mappings is the one keep_settle's scans pass);
//   * asks one scan per joined span for the CHANGED pages only (scan_changed: not write-protected, written, or not present), with a large answer;
//     a page of the span that belongs to no run is passed over;
//   * a span the kernel does not answer is judged again run by run with keep_settle's own scan (WriteWatch::scan), and a run that fails that too
//     lapses whole, as before.
// What is kept is what keep_settle keeps, except a page that is swapped out (keep_settle keeps it, this lapses its chunk: a push more, never a chunk
// whose bytes changed). "1" on; read through r28_env.
//
// VGPU_HOST_GPU_SIMFLOOR: a launch under the size policy's floor (VGPU_HOST_GPU_MIN_THREADS / _MIN_WORK, OffloadPolicy::admits) whose kernel's
// measured simulator time for this grid (SimTimeTable::predict: two whole launches, or one long one) is at least the bound passes the floor. The
// floor stands for "small launches cost more on the card path than in the simulator", with the static count as the size; a looping kernel's count
// says little (Qwen4's batched FP8 matmul: 4096-8192 threads x 322-662 instructions x 8 for the loop, under the 64M floor, and 84 ms a launch
// measured, 191 launches, 16-17 s). The launch then goes on to the cost test and the size rules as any other. "1" = 5 ms; a number = that many
// milliseconds; "0"/unset off. Read through r28_env.
//
// No driver here: tests/unit/test_turbo_settle_r35.cpp (a fake watch).
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <vector>

#include "vgpu/host_gpu.hpp"   // (round 39 part G: SimTimeTable)
#include "vgpu/host_gpu_r28_defaults.hpp"
#include "vgpu/host_gpu_resident.hpp"

#if defined(__linux__)
#include <sys/ioctl.h>
#endif

namespace vgpu::hostgpu::r35st {

inline bool flag_with(const char* name, const char* (*get)(const char*)) {
  const char* v = r28_env_with(name, get);
  return v && v[0] == '1' && !v[1];
}
inline bool settlescan_with(const char* (*get)(const char*)) { return flag_with("VGPU_HOST_GPU_SETTLESCAN", get); }
inline bool settlescan_on() {
  static const bool on = settlescan_with([](const char* n) -> const char* { return std::getenv(n); });
  return on;
}

inline constexpr double kSimFloorDefaultSeconds = 0.005;
// The bound in seconds; 0: off.
inline double simfloor_parse(const char* v) {
  if (!v || !*v || (v[0] == '0' && !v[1])) return 0;
  if (v[0] == '1' && !v[1]) return kSimFloorDefaultSeconds;
  char* end = nullptr;
  const double ms = std::strtod(v, &end);
  if (end == v || *end || !(ms > 0) || ms > 1e6) return 0;
  return ms / 1e3;
}
inline double simfloor_with(const char* (*get)(const char*)) { return simfloor_parse(r28_env_with("VGPU_HOST_GPU_SIMFLOOR", get)); }
inline double simfloor_seconds() {
  static const double s = simfloor_with([](const char* n) -> const char* { return std::getenv(n); });
  return s;
}
// Whether a launch the floor keeps passes it on its kernel's measured time (`predicted`: SimTimeTable::predict for this grid).
inline bool simfloor_passes(double bound_s, const std::optional<double>& predicted) { return bound_s > 0 && predicted && *predicted >= bound_s; }

// VGPU_HOST_GPU_FLOORAGAIN (round 39 part G, patch 0252, docs/route-r39.md): the remembered keep of the early size policy (FastKeep) asks SIMFLOOR again. A kernel's first
// launch has no measured time, so the floor keeps it, and that keep was remembered: every later launch stayed without the floor being asked, whatever the kernel had been
// measured at (concurrentKernels, 4.3 s a launch). "1" on; read through r28_env.
inline bool flooragain_with(const char* (*get)(const char*)) { return flag_with("VGPU_HOST_GPU_FLOORAGAIN", get); }
// Whether a remembered keep still answers for a launch of `blocks`: not once the measured time (`times`: SimTimeTable::entry_of) passes the floor.
inline bool keep_stands(bool again, double bound_s, const void* times, uint64_t blocks) {
  return !again || bound_s <= 0 || !simfloor_passes(bound_s, SimTimeTable::predict_at(times, blocks));
}

// ... And the cost test that comes after the floor takes the measured time too. It took the time from the code, in which a loop counts once: a kernel of 23 ms a launch passed the
// floor and was kept there. The driver's start is charged less what the simulator has spent in the process so far (rent or buy, as should_offload_with_start).
//
// A kernel whose one launch does not pay for its memory there and back is priced with its own rent (patch 0135's rule and guard), whatever VGPU_HOST_GPU_KRENT says: the memory is moved
// once, for all the launches after it (aligned-types: 1,000 launches of 22 ms, each with 48 MiB, were kept one by one).
inline bool rents(bool again, double bound_s, const std::optional<double>& predicted) { return again && simfloor_passes(bound_s, predicted); }
inline bool measured_pays(double bound_s, const std::optional<double>& predicted, uint64_t bytes, bool driver_up, double spent_s, const Costs& c) {
  if (!simfloor_passes(bound_s, predicted)) return false;
  Estimate e;
  e.sim_s = *predicted;
  e.push_bytes = e.pull_bytes = bytes;
  e.start_s = driver_up ? 0.0 : std::max(0.0, c.start_cost_s - spent_s);
  return should_offload(e, c);
}

// One run of kept chunks [first, last] of `keep` whose host memory is [lo, hi).
struct Run {
  uint64_t lo = 0, hi = 0;
  Keep* keep = nullptr;
  uint64_t first = 0, last = 0;
};

struct Stats {
  uint64_t walks = 0, runs = 0, spans = 0, scans = 0, fallback_runs = 0, changed_ranges = 0;
};

// keep_settle's judgement before its scans, for chunks [first, last] of `k` with host pointers now[0 .. last - first]: lapses what keep_settle lapses
// without asking the kernel and appends the runs it would scan. Returns the chunks still kept without a scan (no memory of their own).
inline uint64_t collect_runs(Keep& k, uint64_t first, uint64_t last, const uint8_t* const* now, uint64_t chunk, std::vector<Run>* runs) {
  uint64_t still = 0;
  for (uint64_t c = first; c <= last;) {
    if (k.state[c] != Keep::kKept) {
      ++c;
      continue;
    }
    const uint8_t* const p = now[c - first];
    if (p != k.ptr[c]) {
      k.lapse(c);
      ++c;
      continue;
    }
    if (!chunk_has_memory(p)) {
      ++still;
      ++c;
      continue;
    }
    uint64_t e = c;
    while (e < last && k.state[e + 1] == Keep::kKept && now[e + 1 - first] == k.ptr[e + 1] && now[e + 1 - first] == now[e - first] + chunk) ++e;
    const uint64_t lo = reinterpret_cast<uintptr_t>(p);
    runs->push_back(Run{lo, lo + (e - c + 1) * chunk, &k, c, e});
    c = e + 1;
  }
  return still;
}

// Lapses the chunks of `r` that [a, b) touches.
inline void lapse_in(Run& r, uint64_t a, uint64_t b, uint64_t chunk) {
  const uint64_t s = std::max(a, r.lo), e = std::min(b, r.hi);
  if (s >= e) return;
  const uint64_t c0 = r.first + (s - r.lo) / chunk, c1 = r.first + (e - 1 - r.lo) / chunk;
  for (uint64_t c = c0; c <= c1 && c <= r.last; ++c) r.keep->lapse(c);
}

// Judges every run (WriteWatch-like `w`: covers(lo, hi), scan_changed(lo, hi, f) -> bool, scan(p, len, f) -> bool). Runs are reordered.
template <class Watch>
void settle_runs(Watch& w, std::vector<Run>& runs, uint64_t chunk, Stats* st) {
  ++st->walks;
  st->runs += runs.size();
  std::sort(runs.begin(), runs.end(), [](const Run& x, const Run& y) { return x.lo < y.lo; });
  for (size_t i = 0; i < runs.size();) {
    size_t j = i;
    while (j + 1 < runs.size() && runs[j + 1].lo >= runs[j].hi && w.covers(runs[i].lo, runs[j + 1].hi)) ++j;
    const uint64_t lo = runs[i].lo, hi = runs[j].hi;
    ++st->spans;
    ++st->scans;
    size_t at = i;   // the answer comes in address order: the first run that can still meet a changed range
    const bool answered = w.scan_changed(lo, hi, [&](uint64_t a, uint64_t b) {
      ++st->changed_ranges;
      while (at <= j && runs[at].hi <= a) ++at;
      for (size_t r = at; r <= j && runs[r].lo < b; ++r) lapse_in(runs[r], a, b, chunk);
    });
    if (!answered) {
      for (size_t r = i; r <= j; ++r) {
        Run& run = runs[r];
        ++st->fallback_runs;
        ++st->scans;
        const bool ok = w.scan(reinterpret_cast<const void*>(run.lo), run.hi - run.lo, [&](uint64_t a, uint64_t b) { lapse_in(run, a, b, chunk); });
        if (!ok) lapse_in(run, run.lo, run.hi, chunk);
      }
    }
    i = j + 1;
  }
}

// The kernel's answer for [lo, hi) with only the changed pages listed: a page matches when it is not write-protected, or written, or not present
// (PAGEMAP_SCAN: category_inverted WP_ALLOWED | PRESENT, any of WP_ALLOWED | WRITTEN | PRESENT). `changed(a, b)` in address order. False: the kernel
// did not answer (the caller judges the span another way). `pagemap`: /proc/self/pagemap's descriptor.
template <class Changed>
bool scan_changed(int pagemap, uint64_t page, uint64_t lo, uint64_t hi, uint64_t* scans, Changed&& changed) {
#if defined(__linux__)
  using namespace watchabi;
  if (pagemap < 0 || lo >= hi || ((lo | hi) & (page - 1))) return false;
  static thread_local std::vector<PageRegion> vec(1024);
  uint64_t at = lo;
  while (at < hi) {
    PmScanArg a{};
    a.size = sizeof a;
    a.flags = kScanCheckWpAsync;
    a.start = at;
    a.end = hi;
    a.vec = reinterpret_cast<uintptr_t>(vec.data());
    a.vec_len = vec.size();
    a.category_inverted = kPageWpAllowed | kPagePresent;
    a.category_anyof_mask = kPageWpAllowed | kPageWritten | kPagePresent;
    a.return_mask = kPageWpAllowed | kPageWritten | kPagePresent;
    const long n = ::ioctl(pagemap, kIoctlPagemapScan, &a);
    if (n < 0) return false;
    ++*scans;
    for (long i = 0; i < n; ++i) {
      const uint64_t s = std::max<uint64_t>(vec[i].start, at), e = std::min<uint64_t>(vec[i].end, hi);
      if (s < e) changed(s, e);
    }
    const uint64_t walked = a.walk_end > at ? std::min<uint64_t>(a.walk_end, hi) : hi;
    at = walked;
  }
  return true;
#else
  (void)pagemap; (void)page; (void)lo; (void)hi; (void)scans; (void)changed;
  return false;
#endif
}

}  // namespace vgpu::hostgpu::r35st
