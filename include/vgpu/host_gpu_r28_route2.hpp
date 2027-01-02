// Round 28 part V (patch 0078, docs/route2-r28.md): the router's measured shortfalls (patch 0067, docs/route-r27.md sections 4 and 10), fixed behind
// VGPU_HOST_GPU_ROUTE2=1. No driver and no simulator state here: unit tested on any machine (tests/unit/test_turbo_route2_r28.cpp).
//
// What 0067 does and where it fell short. It picks one of three policies for a program (default: today's rules; card: the card first; cpu: nothing
// on the card), learned over runs: run 1 default, runs 2 and 3 one whole run of card and of cpu, then the cheapest by seconds per unit.
//  1. A trial had no bound. A whole run of cpu on a program whose kernels have no host path ran in the interpreter (Ollama granite: 28.9 s
//     against 5.8 s), and an exploring window's budget is only asked between units, so one unit could cost seconds.
//  2. The price was seconds per unit from unit 64 to the last unit: it left out the program's start and exit (the card's are dearer), it never
//     priced a program with fewer than 128 units, and a server's idle time between requests was shared out over its units.
//  3. A program that learned a steady policy ran its gate on the gate's cheapest policy and switched after it; on long decodes the switch cost more
//     than it saved.
//  4. Inside the default policy, patch 0061's cuBLAS products are routed call by call from the clock (the measured rule, the warm race), so the low
//     bits of the output change from run to run.
//
// What changes with the switch on.
//  * The run's plan (plan()). A program with a record runs ONE policy from its first launch to its last: no gate, no switch in the middle. The
//    order: the steady policy an exploring first run settled on; then each policy not yet priced and not ruled out, one whole run each (a trial);
//    then the cheapest, and it keeps the last choice unless another is cheaper by the margin (so two near-tied policies do not flip).
//  * The price of a run (Meter). A program that exits is priced by its whole wall time, process start to exit: start + units + exit, whatever
//    its number of units. A program that is killed (a server's runner) is priced by its busy time at the units both policies reached: the time
//    between units minus idle time (wall time the process spent neither on a CPU nor waiting for the card).
//  * A trial is bounded (Meter::behind). The reference is the best priced policy's profile (its busy time at fixed unit counts). A trial that has
//    fallen behind the reference by more than `trial_share` of the reference's whole run ends: the rest of the run goes back to the reference's
//    policy, and the trial's policy is ruled out. The card's one-time loads (the driver's start, module and library loads) are not counted as
//    being behind (they are in the price). A cpu trial is not started at all when the first run's units, priced at the simulator's static rate for
//    kernels with no host path, already come to `trial_ratio` times that run.
//  * In a first run's exploring windows (r27::Router, Config::route2), a cpu window is skipped when the reference window's units are predicted to
//    cost `trial_ratio` times the incumbent's, and ends before a unit predicted to cost more than the budget has left.
//  * The library products (LibFix). Each cell of 0061's measured rule (path, rows class, log2 of the work) is decided once, after a fixed number of
//    calls, and kept for the run and, in the record, for the next runs; a new shape takes the old way for a fixed number of calls and then goes
//    to the library whether its warm-up thread has finished or not.
//
// The table is a file of its own (<dir>/<hex>.route2, "pantheonsim-route2 1"), in the same directory and with the same program key as 0067's. It
// holds the key's hash and numbers only. With the switch off nothing here is used and 0067's table is read and written as before.
#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

#include "vgpu/host_gpu_r27_route_table.hpp"
#include "vgpu/host_gpu_r38_trial.hpp"   // (round 38 part U, patch 0232: VGPU_HOST_GPU_TRIALBOUND)
#include "vgpu/host_gpu_r38_routekey.hpp"   // (round 38 part T, patch 0230: VGPU_HOST_GPU_ROUTEKEY)

namespace vgpu::hostgpu::r28route2 {

using r27::kCard;
using r27::kCpu;
using r27::kDefault;
inline constexpr int kPure = 3;          // the pure policies: default, card, cpu
inline constexpr int kCheckpoints = 44;  // unit counts 64 * 2^(j/2): 64, 91, 128, ... (the last is about 190 million units)

// VGPU_HOST_GPU_ROUTE2: "1" on; unset, empty or anything else off (the round's rule: off until the A/B).
inline bool switch_on(const char* v) { return v && v[0] == '1' && !v[1]; }

inline uint64_t checkpoint_units(int j) {
  const uint64_t base = uint64_t{64} << (j / 2);
  return j % 2 ? static_cast<uint64_t>(std::llround(static_cast<double>(base) * 1.4142135623730951)) : base;
}

struct Config2 {
  double margin = 0.03;        // a policy replaces the last choice when cheaper by more than this
  double wall_noise = 0.005;   // two whole runs of one policy differ by less than this share (choose: the second rule)
  double trial_share = 0.05;   // a trial may fall behind the reference by this share of the reference's whole run ...
  double trial_floor_s = 0.02; // ... plus this
  double trial_pace = 1.5;     // at a checkpoint: ... and only while it is clearly losing ground (its last interval this much slower than the
                               // reference's: a trial 1.3x dearer is cheaper to finish than to end, the switch moves the memory)
  double trial_hard = 0.25;    // behind by this share whatever its pace: the trial ends
  double trial_onetime = 1.0;  // the one-time loads on the card (module loads, a cold compile cache) are not "behind", but a trial whose loads alone
                               // pass this share of the reference's whole run (and trial_onetime_floor_s) ends: round 28 part M, RTX PRO 6000, a
                               // card trial of 17.8 s on a 3.0 s program, 14.2 s of it module loads. What was compiled stays in the driver's cache,
                               // so the policy's second trial starts further on. 0: no such bound
  double trial_onetime_floor_s = 1.0;   // ... and at least this (loads under a second never end a trial)
  double trial_ratio = 3.0;    // a cpu trial is not started when its predicted cost is this many times the default run's
  double idle_min_s = 0.05;    // a gap between units shorter than this is never idle
  double cpu_sample_s = 0.01;  // the process's CPU clock is read at most this often
  uint32_t lib_fix_calls = 16; // calls of a cell before its route is fixed
  int lib_warm_calls = -1;     // (>= 0: a fixed number; -1: the record's, see LibFix::old_way) // calls of a new shape that take the old way while the library warms it
  // Round 29 part A (patch 0091, vgpu/host_gpu_r29_router3.hpp; VGPU_HOST_GPU_ROUTE3=1). false: nothing below is used and route2 is as it was.
  bool route3 = false;
  double skip_ratio = 2.0;     // a policy the record shows this many times dearer than the best priced one is not tried (nor tried again)
  double retry_ratio = 1.10;   // (route3) an ended card trial, or a policy whose one priced run lost, is tried again only within this ratio
  double load_share = 0.10;    // a program whose steady part is under this share of its whole run in every priced run is judged by the steady part
  double load_peak = 0.95;     // the steady part starts at the checkpoint where the tracked allocations reached this share of their peak
  double steady_floor_s = 0.01;// ... and a steady saving under this many seconds changes no choice
  double elig_share = 0.5;     // card-eligible: this share of the cold run's busy time simulated
  double again_min_frac = 0.02;// the default's second run is not ended before this share of its own units
  // Round 30 part G (patch 0106, vgpu/host_gpu_r30_router.hpp; VGPU_HOST_GPU_ROUTE3_ASFIXED=1, with route3 only). false: as round 29.
  bool lib_free = false;       // the library calls follow the driver's and the library's state, as under a fixed setting (no recorded counts, no fixed cells)
  double again_ratio = 0;      // > 0: the default's second run only within this ratio of the best (0: skip_ratio, round 29); ASFIXED sets retry_ratio's 1.10
  bool first_cheapest = false; // the first choice (no last choice yet) is the cheapest priced policy, with no margin for the default (ASFIXED)
  // (round 35 part A, patch 0145, VGPU_HOST_GPU_COLDROUTE) > 0: a card the cold run never scored (its windows aborted, or held work dropped the
  // score) whose one trial ended within this ratio of its reference gets a second trial, held loosely (rule 2's bound: only when clearly losing).
  // Part C's A10G mini-B flake: the card trial ended at 1.16x the cpu's pace in its dear start, retry_ratio (1.10) ruled out a second one, and the
  // program stayed on cpu at 9.9 s while the card's whole run is 6.3 s.
  double card_loose_ratio = 0;
  bool end_cost = false;       // (round 36 part B4, VGPU_HOST_GPU_ROUTE_ENDCOST, docs/cutdrv-r36.md; route3 only) a CPU run may fall behind by the driver's start as well
  // (round 37 part K, patch 0205, docs/helpkeep-r37.md; route3 only) A run planned whole on the card with no reference (a steady run) is ended by nothing. It
  // leaves the card once its copies back alone took this many times the other policy's whole work, and cardback_floor_s; 0: never.
  double cardback_ratio = 1.0, cardback_floor_s = 2.0;
  bool back_to_card = false;   // (round 39 part G, patch 0254: VGPU_HOST_GPU_ROUTE_CARDOPEN) r3::back_policy
  bool trial_tail = false;     // (round 38 part U, patch 0232, VGPU_HOST_GPU_TRIALBOUND; route3 only) a trial is held by its launches, and runs are compared without what came before them
  bool first_use = false;      // (round 37 part C, patch 0198, VGPU_HOST_GPU_ROUTE_FIRSTUSE; route3 only) a run lost through its one-time loads alone is run once more
  bool lengths = false;        // (round 38 part T, patch 0230, ROUTEKEY) the priced runs may differ in length: whole runs are compared only between runs of about as many units
  bool server = false;         // (round 38 part S, patch 0229, VGPU_HOST_GPU_ROUTE_SERVER; route3 only) the whole-run bound leaves idle time out and grows with the units run
  uint64_t cold_min_units = 0; // (round 30 fold, ASFIXED) a cold-run score from fewer of the policy's own units is recorded as unknown (r30router)
};

// What the runs of one program under one policy measured.
struct Price {
  uint32_t n = 0;         // priced runs (pure: the policy from the first launch to the last)
  uint32_t wall_n = 0;    // ... of which ended with the program's exit
  double wall_s = 0;      // whole wall time, process start to exit: the smaller of the first two runs (a first run with the card pays the driver's
                          // cold compile cache), then each new run at half weight
  uint64_t units = 0;     // units of the last priced run
  double busy_s = 0;      // its busy seconds at the last unit
  uint32_t aborted = 0;   // trials that ended early
  uint8_t lost = 0;       // ruled out by hand or by a later version (an ended trial counts in `aborted`)
  uint32_t ck = 0;        // checkpoints in prof
  double prof[kCheckpoints] = {};   // busy seconds at checkpoint_units(j) units
  // (route3, patch 0091: in its own table, never in route2's; prof and busy_s are then less the one-time costs)
  double steady_s = 0;    // the steady part of a whole run (busy after the allocations' peak, less one-time costs): the smaller of the first two, then half weight
  uint32_t steady_n = 0;
  uint32_t sides = 0;     // changes of side in the last priced run, and the MiB they moved
  double side_mib = 0;
  double end_ratio = 0;   // an ended trial: its busy time over the reference's at the same unit when it ended (the largest), 0 none
  int start_calls = -1;   // library calls that went around the starting driver in this policy's first run (LibFix::divert), -1 none yet
  uint32_t held = 0;      // (round 35 part A, patch 0145) runs of this policy held out of its price: they waited on held work (the table's H line)
  double once_s = 0;      // (round 37 part C, patch 0198) while one whole run is priced: its one-time seconds, in wall_s (the table's L line)
};

// (round 38 part T, patch 0230) Whether the whole runs of two prices say which policy is the cheaper.
inline bool comparable(const Price& a, const Price& b, const Config2& c) { return !c.lengths || r38rk::same_length(a.units, b.units); }

struct LibCell {
  uint8_t pick = 0;   // 0 host, 1 card
};

inline constexpr size_t kTable2MaxShapes = 2048;

struct Record2 {
  Price p[kPure];
  std::map<uint64_t, uint32_t> shapes;   // per library shape: its calls that took the old way while its kernel warmed (LibFix::old_way)
  int start_calls = -1;   // library calls that went around the starting driver in the run that made the record (LibFix::divert)
  int steady = -1;        // the incumbent an exploring first run settled on
  int choice = -1;        // the last choice among the priced policies
  uint32_t runs = 0;
  double pred_cpu_s = 0;  // the first run's units at the simulator's static rate, for kernels with no host path ...
  double pred_base_s = 0; // ... and what those units took in that run
  std::map<uint32_t, LibCell> cells;   // 0061's rule cells with a fixed route (lib_cell_id)
  // (route3, patch 0091) What the cold run saw: its whole run, busy time (less one-time costs) and profile, the incumbent it settled on, its windows'
  // scores against that incumbent (0 unknown), whether the program is card-eligible, and whether a kernel was refused (the card is still priced).
  double cold_wall_s = 0, cold_busy_s = 0;
  double start_s = 0;     // (round 36 part B4, ROUTE_ENDCOST: the table's S line) what the driver's start took in the last run that started it, 0 unknown
  uint64_t cold_units = 0;
  int cold_inc = -1;
  uint8_t cold_elig = 0, refused3 = 0;
  double cold_score[kPure] = {};
  uint32_t cold_ck = 0;
  double cold_prof[kCheckpoints] = {};
  // (round 37 part I, patch 0211: the table's M line) With a policy at kLostMemory: what backing::last_shortage said of the run that set it aside.
  uint64_t mem_got = 0, mem_settings = 0;
  uint8_t mem_limited = 0;
};

using Table2 = std::unordered_map<uint64_t, Record2>;

inline constexpr uint8_t kLostMemory = 3;    // ... of a policy under which the simulator ran out of host memory for the program (Session::store, round 37 part I)
inline constexpr uint8_t kLostRefused = 2;   // Price::lost of the card: turbo refused a kernel of the program (Session::refused)
inline bool lost(const Price& p, int policy) { return p.lost != 0 || p.aborted >= (policy == kCard ? 2u : 1u); }

inline bool memory_marks(const Record2& r) {
  bool any = false;
  for (const Price& q : r.p) any = any || q.lost == kLostMemory;
  return any;
}
inline void drop_memory_marks(Record2& r) {
  for (Price& q : r.p)
    if (q.lost == kLostMemory) q.lost = 0;
}
inline bool all_lost(const Record2& r) {
  for (int p = 0; p < kPure; ++p)
    if (!lost(r.p[p], p)) return false;
  return true;
}

// The busy time of `p` at `units` units, from its profile; -1 when the profile does not reach that far (and the run was shorter).
inline double profile_at(const Price& p, uint64_t units) {
  if (p.ck == 0 || units < checkpoint_units(0)) return -1;
  int j = 0;
  while (j + 1 < static_cast<int>(p.ck) && checkpoint_units(j + 1) <= units) ++j;
  const uint64_t u0 = checkpoint_units(j);
  if (units == u0) return p.prof[j];
  if (j + 1 < static_cast<int>(p.ck)) {
    const uint64_t u1 = checkpoint_units(j + 1);
    return p.prof[j] + (p.prof[j + 1] - p.prof[j]) * static_cast<double>(units - u0) / static_cast<double>(u1 - u0);
  }
  if (p.units > u0 && units <= p.units && p.busy_s >= p.prof[j])
    return p.prof[j] + (p.busy_s - p.prof[j]) * static_cast<double>(units - u0) / static_cast<double>(p.units - u0);
  return -1;
}

namespace r3 {
inline int choose_steady(const Record2& r, const Config2& c, const int* cand, int n, double* price);   // (vgpu/host_gpu_r29_router3.hpp)
}

// The cheapest of the priced policies that are not ruled out, or -1 when none is priced. By whole wall time when every candidate has one; else by
// busy time at the last checkpoint all of them reached. The last choice (else default, else the first candidate) stays unless another is cheaper by
// the margin.
inline int choose(const Record2& r, const Config2& c, double* price = nullptr) {
  int cand[kPure], n = 0;
  for (int p = 0; p < kPure; ++p)
    if (r.p[p].n > 0 && !lost(r.p[p], p)) cand[n++] = p;
  if (n == 0) return -1;
  if (c.route3)
    if (const int s = r3::choose_steady(r, c, cand, n, price); s >= 0) return s;
  bool wall = true;
  uint32_t ck = kCheckpoints;
  for (int i = 0; i < n; ++i) {
    wall = wall && r.p[cand[i]].wall_n > 0 && comparable(r.p[cand[i]], r.p[cand[0]], c);
    ck = std::min(ck, r.p[cand[i]].ck);
  }
  double m[kPure] = {};
  for (int i = 0; i < n; ++i) {
    const Price& q = r.p[cand[i]];
    m[cand[i]] = wall ? q.wall_s : ck > 0 ? q.prof[ck - 1] : 0;
  }
  int cur = -1;
  for (int i = 0; i < n; ++i)
    if (cand[i] == r.choice) cur = r.choice;
  const bool first = cur < 0;
  if (cur < 0)
    for (int i = 0; i < n; ++i)
      if (cand[i] == kDefault) cur = kDefault;
  if (cur < 0) cur = cand[0];
  if (wall && r38tr::after_start_all(r.p, cand, n, c.trial_tail))   // (round 38 part U, patch 0232: less what the host did before the launches)
    for (int i = 0; i < n; ++i) m[cand[i]] = r38tr::after_start(r.p[cand[i]]);
  if (wall || ck > 0) {
    int best = cur;
    for (int i = 0; i < n; ++i)
      if (m[cand[i]] < m[best]) best = cand[i];
    // (round 30 part G, ASFIXED: the margin keeps a last choice; with none yet the default is not favoured. A10G mini-h2048: the card 1.5% under
    // the default by route3's whole run (3.5% by the program's), inside the margin, and route3 kept the default for good)
    if (m[best] < m[cur] * (1 - c.margin) || (c.first_cheapest && first)) cur = best;
    // A program whose run is mostly its own start (moe-cublas: 17.5 s of which 0.25 s are its launches): the margin on the whole run hides a
    // policy that halves the part the policy decides. Such a policy also replaces the choice when both are priced twice, its whole run is the
    // cheaper by more than the runs' noise (`wall_noise`), its units' time is under the choice's by the margin, and the whole-run saving is over
    // the margin of the choice's units' time (so the saving is of the size of what the policy changes, not a difference in the start).
    if (wall && cur != best && best != cur) {
      const Price& a = r.p[cur];
      const Price& b = r.p[best];
      const double saving = m[cur] - m[best];
      if (a.wall_n >= 2 && b.wall_n >= 2 && a.busy_s > 0 && saving > c.wall_noise * m[cur] && b.busy_s < a.busy_s * (1 - c.margin) && saving > c.margin * a.busy_s) cur = best;
    }
  }
  if (price) *price = m[cur];
  return cur;
}

// A cpu trial is not worth starting: the default run's units, at the simulator's static rate for the kernels with no host path alone, already come
// to trial_ratio times what the whole of that run took.
inline bool cpu_predicted_out(const Record2& r, const Config2& c) { return r.pred_base_s > 0 && r.pred_cpu_s > c.trial_ratio * r.pred_base_s; }

// What this run does.
struct Plan {
  enum Kind : uint8_t { Cold, Steady, Trial, Choice, First };   // First: no record, but a policy from the start (round 36 part L5, patch 0176: VGPU_HOST_GPU_TORCHFIRST)
  Kind kind = Cold;
  int policy = kDefault;
  int ref = -1;   // a trial's reference (the policy the run goes back to when the trial ends early), or -1
};
inline const char* plan_name(Plan::Kind k) {
  static const char* const n[] = {"cold", "steady", "trial", "choice", "first"};
  return n[k];
}
}  // namespace vgpu::hostgpu::r28route2
#include "vgpu/host_gpu_r29_router3.hpp"   // (round 29 part A, patch 0091: route3's plan, choice and cold record)
namespace vgpu::hostgpu::r28route2 {

inline Plan plan(const Record2* r, const Config2& c) {
  Plan pl;
  if (!r || r->runs == 0) return pl;   // (no record: today's default, exploring after the gate as 0067 does)
  if (c.route3) return r3::plan3(*r, c);
  // The steady policy of an exploring first run, from the first launch, until it is priced.
  if (r->steady >= 0 && r->steady < kPure && r->p[r->steady].n == 0 && !lost(r->p[r->steady], r->steady)) {
    pl.kind = Plan::Steady;
    pl.policy = r->steady;
    pl.ref = choose(*r, c);
    return pl;
  }
  // Each policy not priced and not ruled out, a whole run each: default first (the reference of the others), then the card, then cpu.
  for (int p : {kDefault, kCard, kCpu}) {
    const Price& q = r->p[p];
    if (q.n > 0 || lost(q, p) || q.aborted > 0) continue;
    if (p == kCpu && cpu_predicted_out(*r, c)) continue;
    pl.kind = Plan::Trial;
    pl.policy = p;
    pl.ref = choose(*r, c);
    return pl;
  }
  const int best = choose(*r, c);
  // The card's second trial, after the others, when its first ended early.
  if (r->p[kCard].n == 0 && r->p[kCard].aborted == 1 && !lost(r->p[kCard], kCard)) {
    pl.kind = Plan::Trial;
    pl.policy = kCard;
    pl.ref = best;
    return pl;
  }
  // Once more each policy whose one priced run lost: a first run pays what later ones do not (the driver's compile of every kernel on a cold cache,
  // the libraries' and the page cache's first use), and one such run would rule the policy out for good. The price is the smaller of the two.
  for (int p : {kDefault, kCard, kCpu})
    if (best >= 0 && best != p && r->p[p].n == 1 && r->p[p].aborted == 0 && !lost(r->p[p], p)) {
      pl.kind = Plan::Trial;
      pl.policy = p;
      pl.ref = best;
      return pl;
    }
  pl.kind = Plan::Choice;
  pl.policy = best >= 0 ? best : kDefault;
  // A learned choice other than the default is kept only while it stays under the default's price: the run is held to the default's recorded
  // profile by the trial's bound, and a run that falls behind it goes back to the default and is counted against the choice (Price::aborted: cpu is
  // out after one such run, the card after two). Round 28 part N: a trained table decoded at 14.5 tok/s where a first run gave 31.9.
  if (pl.policy != kDefault && r->p[kDefault].n > 0) pl.ref = kDefault;
  return pl;
}

// The driver is not started at load when the run's plan is the host alone (round 28 part M, RTX PRO 6000: mini-A and bw-h1024 on a learned
// cpu policy were 0.15 to 0.25 s behind a host with no card; on the L4 the start thread still opened the driver library and ran cuInit, which the
// program then never used). A launch or a library call that needs the card after all (the run fell behind the default and went back to it)
// starts the driver then, as after a history that says "not needed yet".
// A trial and a steady run of the host alone skip it too: the trial's price is then what the choice will cost (with the start thread a cpu run of
// mini-A on the L4 is 3.32 s, without it 3.21 s), and a trial that ends pays the driver's start when it goes back to its reference.
inline bool skips_prestart(const Plan& p) { return p.kind != Plan::Cold && p.policy == kCpu; }

// One run's measurements: busy time, the profile, the trial's bound. Times are seconds on any monotonic clock; `cpu` is the process's CPU clock.
class Meter {
 public:
  Meter() = default;
  explicit Meter(const Config2& c) : c_(c) {}

  // A trial against `ref` (its priced profile and whole run).
  // (round 36 part L5, patch 0176) `hard`: this trial's hard bound, a share of the reference's whole run (Config2::trial_hard).
  void set_hard(double hard) { c_.trial_hard = std::min(c_.trial_hard, hard); }
  void set_reference(const Price& ref) {
    ref_ = ref;
    has_ref_ = ref.n > 0;
  }
  // (route3, rule 2) The default's second run against `ref`: ended only when clearly behind (behind_loose). `own_units`: the units of this policy's
  // priced run (progress is compared as a share of each policy's own count).
  void set_loose_reference(const Price& ref, uint64_t own_units) {
    set_reference(ref);
    loose_ = true;
    own_units_ = own_units;
  }
  // (route3, rule 4) The tracked allocations' bytes now, given at a checkpoint (the steady part starts where they reach load_peak of their peak).
  void note_live(uint64_t bytes) {
    if (ck_ > 0 && live_[ck_ - 1] == 0) live_[ck_ - 1] = bytes ? bytes : 1;
    live_max_ = std::max(live_max_, bytes);
  }
  // The steady part so far: busy time less one-time costs, from the first checkpoint where the allocations had reached load_peak of their peak.
  double steady() const {
    const double net = busy_ - onetime_;
    if (live_max_ == 0) return net;
    for (uint32_t j = 0; j < ck_; ++j)
      if (live_[j] && static_cast<double>(live_[j]) >= c_.load_peak * static_cast<double>(live_max_)) return std::max(0.0, net - (prof_[j] - one_[j]));
    return net;
  }
  bool has_reference() const { return has_ref_; }
  // (round 38 part U, patch 0232) A trial of the CPU side, or of another policy against the card: r38tr::lost ends it.
  // `parallel_start`: the card's fixed costs are not counted for it (r38tr, below "A PyTorch program").
  void set_tail(bool on, bool parallel_start) { tail_ = on, no_fixed_ = parallel_start; }
  // ... The unit about to begin is one of its kernel's first (r38tr::kFreshUses): its time is not the policy's pace.
  void note_fresh() { fresh_next_ = true; }
  void no_reference() { has_ref_ = loose_ = false; }   // (round 38 part T, patch 0230)
  // (round 36 part B4, VGPU_HOST_GPU_ROUTE_ENDCOST) A run on the CPU side never started the driver: ending it starts the driver in the middle of the
  // program, seconds that a run which goes on does not pay (mini-h2048 on the RTX PRO 6000: a cpu trial ended 0.25 s behind paid 1.1 s). The bound
  // lets such a run fall behind by that much more.
  void set_end_cost(double s) { end_cost_ = std::max(0.0, s); }
  // (round 35 part A, patch 0145, VGPU_HOST_GPU_COLDROUTE) Seconds of driver finalizations this run waited for so far: `in_onetime` already counted in
  // the caller's one-time costs (SAFEWARM's warms on the driver's start thread: the program's wait for the start), `outside` not (warms on the warm
  // thread under the runtime's lock), which then join the one-time costs. Both are left out of the one-time-alone bound (a later run reads those
  // kernels from the driver cache: they are no policy's cost) and out of the whole-run price (Session::store).
  void set_held(double in_onetime, double outside) {
    held_in_ = std::max(0.0, in_onetime);
    held_out_ = std::max(0.0, outside);
  }
  double held() const { return held_in_ + held_out_; }

  // True when the CPU clock should be read for this unit (the caller then passes it to unit()).
  bool wants_cpu(double t) const { return !started_ || t - cpu_t_ >= c_.cpu_sample_s || t - last_t_ >= c_.idle_min_s; }

  // A unit begins at `t`. `cpu`: the CPU clock now, or < 0 when not read. `waits`: seconds spent waiting for the card so far (in total); `onetime`:
  // seconds of the card's one-time loads so far (in total).
  void unit(double t, double cpu, double waits, double onetime) {
    if (!started_) {
      started_ = true;
      t0_ = last_t_ = cpu_t_ = t;
      cpu_ = cpu;
      waits_ = waits;
    }
    const double gap = t - last_t_;
    double idle = 0;
    if (gap >= c_.idle_min_s && cpu >= 0 && cpu_ >= 0) {
      // Since the last CPU sample: wall time the process spent neither on a CPU nor waiting for the card.
      idle = std::clamp((t - cpu_t_) - (cpu - cpu_) - (waits - waits_), 0.0, gap);
      if (idle < 0.5 * gap) idle = 0;   // (a gap is idle or it is not: a busy gap with some sleep in it is the program's own time)
    }
    busy_ += gap - idle;
    // (round 38 part U; round 39, patch 0238: less the one-time cost booked in the same launch, a kernel's or a library's load. tail() takes that off as such,
    // and with both the trial looked less far behind than it was)
    if (fresh_now_) fresh_ += std::max(0.0, gap - idle - std::max(0.0, onetime + held_out_ - onetime_));
    fresh_now_ = fresh_next_;
    fresh_next_ = false;
    idle_ += idle;
    if (cpu >= 0) {
      cpu_ = cpu;
      cpu_t_ = t;
      waits_ = waits;
    }
    last_t_ = t;
    onetime_ = onetime + held_out_;   // (round 35 part A: the warm thread's finalizations, set_held)
    ++units_;
    while (ck_ < kCheckpoints && checkpoint_units(static_cast<int>(ck_)) == units_) {
      prof_[ck_] = busy_;
      one_[ck_] = onetime_;
      fresh_at_[ck_] = fresh_;
      ++ck_;
      fresh_ck_ = true;
    }
  }
  // A checkpoint was reached since the last call (the runtime saves the record then: a server is killed, it never exits).
  bool take_checkpoint() {
    const bool f = fresh_ck_;
    fresh_ck_ = false;
    return f;
  }

  // How far this run is behind the reference, in seconds (a lower bound between checkpoints), and whether the trial should end now. Asked at a unit's
  // start, after unit(). `wall`: the process's wall time so far (for a program priced by its whole run), < 0 unknown.
  bool behind(double wall, double* by = nullptr) const {
    if (by) *by = 0;
    if (!has_ref_) return false;
    // (route3, rule 4) A reference that is mostly its load is held by its busy time, not its whole run (Ergo: 6 s busy in a 410 s run).
    const bool steady_ref = c_.route3 && ref_.wall_n > 0 && ref_.steady_n > 0 && ref_.wall_s > 0 && ref_.steady_s < c_.load_share * ref_.wall_s;
    const double whole = ref_.wall_n > 0 && !steady_ref ? ref_.wall_s : ref_.busy_s;
    const double cap = c_.trial_share * whole + c_.trial_floor_s + end_cost_, hard = std::max(c_.trial_hard * whole + end_cost_, cap);
    if (c_.lengths && units_ > (loose_ ? own_units_ : ref_.units) && ref_.units > 0) return false;   // (round 38 part T, patch 0230: a longer run than the reference's is not behind it by that)
    if (loose_) return behind_loose(wall, hard, by);
    // The one-time loads alone (they are left out of everything below).
    if (c_.trial_onetime > 0 && onetime_ - held() > std::max(c_.trial_onetime * whole, c_.trial_onetime_floor_s)) {   // (round 35 part A: held finalizations left out)
      if (by) *by = onetime_ - held();
      return true;
    }
    // The whole run: more wall time than the reference's whole run and the hard bound (the units still to come are not even counted).
    wall = awake(wall);
    const double ref_wall = ref_.wall_s * longer();   // (round 38 part S, patch 0229)
    if (ref_.wall_n > 0 && wall >= 0 && wall - onetime_ > ref_wall + std::max(hard, steady_ref ? c_.trial_hard * ref_.wall_s : 0.0)) {
      if (by) *by = wall - onetime_ - ref_wall;
      return true;
    }
    if (units_ > ref_.units || ref_.ck == 0) return false;   // (past what the reference ran, or it reached no checkpoint: nothing to compare)
    if (tail_ && ck_ > 0) {   // (round 38 part U, patch 0232: the launches alone, whatever came before the first checkpoint)
      const double lost = r38tr::lost(tail(wall));
      if (lost > 0) {
        if (by) *by = lost;
        return true;
      }
    }
    // (route3) Not behind while its busy time from the start (less one-time costs) is under the reference's at this unit: the gap below counts from
    // each run's first checkpoint, and a run whose dear part comes in the middle is not losing (granite3.1-moe:1b: the card trial ended at unit 1024,
    // 0.23 s behind from the first checkpoint while at 0.75x the default's busy time from the start; the card is 20% faster over the run).
    if (c_.route3 && pace_vs_ref() > 0 && pace_vs_ref() <= 1.0) return false;
    if (ck_ == 0) {   // (before the first checkpoint: the reference's whole time to its first one, its start included, and the hard bound)
      const double over = (busy_ - onetime_) - ref_.prof[0];
      if (by) *by = std::max(0.0, over);
      return over > hard;
    }
    // Both runs from their first checkpoint on: what comes before it is the program's start (a model's weights made and placed), dearer with
    // the card and paid once; ending a trial there costs more than it saves (measured: docs/route2-r28.md).
    const double mine = (busy_ - onetime_) - (prof_[0] - one_[0]);
    if (tail_) {   // (round 38 part U, patch 0232) Its kernels' first uses included, it may fall behind by the hard bound or by what the card's fixed costs are, if more.
      const r38tr::Tail tl = tail(wall);
      const double gap = mine - tl.ref;
      if (by) *by = std::max(0.0, gap);
      return gap > std::max(hard, tl.fixed);
    }
    // At a checkpoint: the exact gap, and the pace of the last interval.
    if (ck_ <= ref_.ck && checkpoint_units(static_cast<int>(ck_) - 1) == units_) {
      const int j = static_cast<int>(ck_) - 1;
      if (j == 0) return false;
      const double gap = mine - (ref_.prof[j] - ref_.prof[0]);
      if (by) *by = gap;
      if (gap > hard) return true;
      const double d_mine = (prof_[j] - one_[j]) - (prof_[j - 1] - one_[j - 1]), d_ref = ref_.prof[j] - ref_.prof[j - 1];
      return gap > cap && d_mine > c_.trial_pace * d_ref;
    }
    // Between checkpoints: against the reference's profile read at this unit count (a straight line between its checkpoints), the hard bound only.
    double next = profile_at(ref_, units_);
    if (next < 0) next = ref_.busy_s;
    next -= ref_.prof[0];
    if (by) *by = std::max(0.0, mine - next);
    return mine - next > hard;
  }

  // (round 38 part S, patch 0229) A server is alive for as long as someone may ask it something. Its whole run was held against the reference's (a server
  // stopped after a few requests): one that waited longer for its next request than the reference had lived, or that was asked more, ended its settled plan,
  // and the second such run ruled the card out for the program. With the switch the time no one asked for anything is left out, and a run that has done
  // more units than the reference may take as much longer. A run that is slower for the same work ends as before.
  double awake(double wall) const { return c_.server && wall >= 0 ? std::max(0.0, wall - idle_) : wall; }
  double longer() const { return c_.server && ref_.units > 0 && units_ > ref_.units ? static_cast<double>(units_) / static_cast<double>(ref_.units) : 1.0; }

  // (route3, rule 2) Ends only (a) when the whole run so far, less one-time costs, is past the reference's whole run and the hard bound, or (b) at a
  // checkpoint past again_min_frac of this policy's own units, where this run's busy time (less one-time costs) is behind the reference's at the same
  // share of its own units by more than the hard bound, and its last interval took over trial_pace times the reference's for the same share. Not
  // between checkpoints: a slow start is not ended.
  bool behind_loose(double wall, double hard, double* by) const {
    wall = awake(wall);
    const double ref_wall = ref_.wall_s * longer();   // (round 38 part S, patch 0229)
    if (ref_.wall_n > 0 && wall >= 0 && wall - onetime_ > ref_wall + hard) {
      if (by) *by = wall - onetime_ - ref_wall;
      return true;
    }
    if (ck_ < 2 || checkpoint_units(static_cast<int>(ck_) - 1) != units_ || own_units_ == 0 || ref_.units == 0) return false;
    const double f = static_cast<double>(units_) / static_cast<double>(own_units_);
    if (f < c_.again_min_frac) return false;
    const int j = static_cast<int>(ck_) - 1;
    const auto ref_at = [&](double share) {
      const double v = profile_at(ref_, static_cast<uint64_t>(std::min(1.0, share) * static_cast<double>(ref_.units)));
      return v < 0 ? ref_.busy_s : v;
    };
    const double f0 = static_cast<double>(checkpoint_units(j - 1)) / static_cast<double>(own_units_);
    const double gap = (busy_ - onetime_) - ref_at(f);
    if (by) *by = std::max(0.0, gap);
    // Clearly losing: behind by the hard bound, and its last interval more than trial_pace times the reference's over the same share of the run.
    const double d_mine = (prof_[j] - one_[j]) - (prof_[j - 1] - one_[j - 1]), d_ref = ref_at(f) - ref_at(f0);
    return gap > hard && d_mine > c_.trial_pace * std::max(d_ref, 0.0);
  }

  // (round 38 part U, patch 0232) This trial's launches from the first checkpoint on, beside the reference's.
  r38tr::Tail tail(double wall) const {
    r38tr::Tail t;
    if (ck_ == 0 || ref_.ck == 0) return t;
    const auto ref_at = [&](uint64_t u) {
      const double v = profile_at(ref_, u);
      return std::max(0.0, (v < 0 ? ref_.busy_s : v) - ref_.prof[0]);
    };
    const auto at = [&](int j) { return prof_[j] - one_[j] - fresh_at_[j]; };
    const int k = std::max(0, static_cast<int>(ck_) - 2);
    const double now = busy_ - onetime_ - fresh_;
    t.mine = now - at(0);
    t.ref = ref_at(units_);
    t.mine_last = now - at(k);
    t.ref_last = t.ref - ref_at(checkpoint_units(k));
    t.ref_all = std::max(0.0, ref_.busy_s - ref_.prof[0]);
    // The card's start, copies, loads and teardown, and both programs' own time outside the launches (this run's so far is taken off again).
    if (!no_fixed_ && ref_.wall_n > 0 && wall >= 0) t.fixed = (ref_.wall_s - ref_.busy_s) - (wall - (busy_ + idle_) + onetime_);
    return t;
  }

  // (route3) This run's busy time (less one-time costs) over the reference's at the same unit count; 0 without a reference.
  double pace_vs_ref() const {
    if (!has_ref_ || units_ == 0) return 0;
    double ref = profile_at(ref_, units_);
    if (ref < 0) ref = ref_.units > 0 ? ref_.busy_s * std::min(1.0, static_cast<double>(units_) / static_cast<double>(ref_.units)) : 0;
    return ref > 0 ? (busy_ - onetime_) / ref : 0;
  }
  double busy() const { return busy_; }
  double idle() const { return idle_; }
  double onetime() const { return onetime_; }
  uint64_t units() const { return units_; }
  uint32_t checkpoints() const { return ck_; }
  double profile(int j) const { return prof_[j]; }
  double net_profile(int j) const { return prof_[j] - one_[j]; }   // (route3: busy time less one-time costs at checkpoint j)

  // This run's price merged into `q` (pure runs only; the caller decides that). `wall`: the whole wall time at the program's exit, or < 0 when the
  // program has not exited (a save at a checkpoint). `first`: this run's first save. A run that reached no checkpoint and has no wall time prices
  // nothing.
  void merge(Price& q, double wall, bool first) const {
    if (ck_ == 0 && wall < 0) return;
    if (first) ++q.n;
    for (uint32_t j = 0; j < ck_; ++j) q.prof[j] = c_.route3 ? std::max(j ? q.prof[j - 1] : 0.0, prof_[j] - one_[j]) : prof_[j];   // (the profile is the last run's: one run's times, in order; route3: less one-time costs)
    if (c_.lengths && wall >= 0 && q.wall_n > 0 && !r38rk::same_length(q.units, units_)) q.wall_n = q.steady_n = 0;   // (round 38 part T, patch 0230: no mean of two lengths)
    q.ck = ck_;
    q.units = units_;
    q.busy_s = c_.route3 ? std::max(0.0, busy_ - onetime_) : busy_;
    if (wall >= 0) {
      q.once_s = c_.first_use && q.wall_n == 0 ? std::max(0.0, onetime_ - held()) : 0;   // (round 37 part C; held() is not in `wall`)
      q.wall_s = q.wall_n == 0 ? wall : q.wall_n == 1 ? std::min(q.wall_s, wall) : 0.5 * q.wall_s + 0.5 * wall;
      if (r38tr::mostly_start(q, c_.trial_tail)) q.wall_s = wall;   // (round 38 part U, patch 0232: of the run its profile is of; the start is then taken off)
      ++q.wall_n;
      if (c_.route3) {
        // (round 37 part L: a start the program waited for and then did not use is one-time cost without busy time, a sum below 0; parse_table2 refuses such a
        // line, and with it every program's record)
        const double st = std::max(0.0, steady());
        q.steady_s = q.steady_n == 0 ? st : q.steady_n == 1 ? std::min(q.steady_s, st) : 0.5 * q.steady_s + 0.5 * st;
        ++q.steady_n;
      }
    }
  }

 private:
  Config2 c_;
  Price ref_;
  bool has_ref_ = false, started_ = false, fresh_ck_ = false;
  double t0_ = 0, last_t_ = 0, cpu_t_ = 0, cpu_ = -1, waits_ = 0, onetime_ = 0, busy_ = 0, idle_ = 0;
  double held_in_ = 0, held_out_ = 0;   // (round 35 part A, set_held)
  uint64_t units_ = 0;
  uint32_t ck_ = 0;
  double prof_[kCheckpoints] = {}, one_[kCheckpoints] = {};
  // (route3)
  bool loose_ = false;
  bool tail_ = false, no_fixed_ = false, fresh_next_ = false, fresh_now_ = false;   // (round 38 part U, patch 0232)
  double fresh_ = 0, fresh_at_[kCheckpoints] = {};
  double end_cost_ = 0;   // (round 36 part B4)
  uint64_t own_units_ = 0, live_max_ = 0;
  uint64_t live_[kCheckpoints] = {};
};

// ---- the library products (patch 0061's measured rule): a cell's route fixed after a fixed number of calls -----------------------------------------
inline uint32_t lib_cell_id(int path, int rows_class, int bucket) { return static_cast<uint32_t>(path) * 10000u + static_cast<uint32_t>(rows_class) * 100u + static_cast<uint32_t>(bucket); }

class LibFix {
 public:
  struct State {
    uint32_t calls = 0, host_calls = 0;
    int8_t pick = -1;   // -1 not fixed yet; 0 host; 1 card
  };
  // The fixed route of `cell`, or -1 (the measured rule decides this call).
  int pick(uint32_t cell) const {
    if (free_) return -1;   // (round 30 part G: the measured rule decides every call, as under a fixed setting)
    const auto it = cells_.find(cell);
    return it == cells_.end() ? -1 : it->second.pick;
  }
  // A call of a cell that is not fixed went through the rule. `card_n`, `host_n`: the rule's samples of each side; `card_s`, `host_s`: its estimates
  // (seconds per unit of work); `margin`: the rule's. After `fix_calls` calls the cell is fixed: the card when it has a sample and is the faster by
  // the margin or the host was never worth a probe; the host otherwise, once the card has had four times as many calls to be probed in.
  // `rule_host`: the rule kept this call on the host. A cell is fixed on the host only by calls the rule itself kept there: calls it sent to the card
  // that took the old way while the kernel warmed leave no card sample and say nothing against the card (measured: lib-gemm_bf16_32 fixed on the
  // host, 5.3 ms a call against 0.12).
  void note(uint32_t cell, uint32_t card_n, uint32_t host_n, double card_s, double host_s, double margin, uint32_t fix_calls, bool rule_host = true) {
    State& s = cells_[cell];
    if (s.pick >= 0) return;
    ++s.calls;
    if (rule_host) ++s.host_calls;
    if (s.calls < fix_calls) return;
    if (card_n > 0 && (host_n == 0 || card_s * margin < host_s)) s.pick = 1;
    else if (rule_host && (card_n > 0 || s.host_calls >= 4 * fix_calls)) s.pick = 0;
    if (s.pick >= 0) ++fixed_;
  }
  void load(const std::map<uint32_t, LibCell>& cells, int start_calls = -1) {
    for (const auto& [id, c] : cells) cells_[id].pick = c.pick ? 1 : 0;
    loaded_ = cells.size();
    start_plan_ = start_calls;
  }
  // The library calls that go around the driver while it starts (the host, or the old way): timing decides them in a first run (those that find the
  // driver still starting, `up` false), and the count goes in the record; later runs send the same number around it whatever the driver's state, so
  // the same calls take the same path in every run (a call past the count waits for the driver).
  bool start_planned() const { return !free_ && start_plan_ >= 0; }
  bool divert(bool up) {
    const uint32_t i = start_seen_++;
    if (no_wait_ && !up) return true;   // (route3: see no_wait)
    if (start_plan_ < 0 || free_) {   // (round 30 part G, free: the calls that find the driver starting, every run)
      if (!up) ++start_diverted_;
      return !up;
    }
    return i < static_cast<uint32_t>(start_plan_);
  }
  int start_calls() const { return start_plan_ >= 0 ? start_plan_ : static_cast<int>(start_diverted_); }
  // (round 29 part A) A call that finds the driver still starting goes around it even past the recorded count. Tried for route3 and NOT used: with it
  // granite3.1-moe:1b's card trial ended at unit 1024 every time (0.23-0.26 s behind at that checkpoint while 0.75x the default's busy time over the
  // run) and route3 chose the default (+32%); without it the card trial passes and the choice card's first request waits ~0.25 s for the driver
  // (+4-6% against the card setting). Kept for a later round; nothing calls it.
  void no_wait(bool on) { no_wait_ = on; }
  // (round 30 part G, patch 0106, VGPU_HOST_GPU_ROUTE3_ASFIXED) The record's counts and cells are kept and still stored, but not applied: a call that
  // finds the driver starting goes around it, a new shape takes the old way until the library has run it, and the measured rule routes every call,
  // as under VGPU_HOST_GPU_ROUTE=<policy>. Measured on the A10G (docs/router-r30.md): mini-B's choice-default runs sent 3 calls of new shapes straight
  // to the library (a synchronous kernel load each, +0.18 s of library time) or waited 0.18 s for the driver at the recorded start count.
  void set_free(bool on) { free_ = on; }
  bool free() const { return free_; }
  void store(std::map<uint32_t, LibCell>* cells) const {
    for (const auto& [id, s] : cells_)
      if (s.pick >= 0) (*cells)[id].pick = static_cast<uint8_t>(s.pick);
  }
  size_t fixed() const { return fixed_; }
  size_t loaded() const { return loaded_; }
  size_t size() const { return cells_.size(); }

  // A shape's calls while the library warms its kernel on a thread: true when this call takes the old way (0029's kernel, other bits than the
  // library's). `seen`: the library has run the shape (its warm ended). `warm_calls` >= 0: the shape's first `warm_calls` calls, a fixed number.
  // < 0 (the default): in a run with no record of the shape, the calls that find the warm still running, as before the switch, and their number
  // goes in the record; in later runs that many, whatever the warm's state (a call past the number goes to the library, which loads the kernel
  // itself if the warm has not). So the same calls take the same path in every run, and the warm still runs beside the program.
  bool old_way(uint64_t shape, bool seen, int warm_calls) {
    Shape& s = shapes_[shape];
    const uint32_t i = s.calls++;
    if (warm_calls >= 0) return !seen && i < static_cast<uint32_t>(warm_calls);
    if (s.plan >= 0 && !free_) return i < static_cast<uint32_t>(s.plan);
    if (seen) return false;
    ++s.old;
    return true;
  }
  void load_shapes(const std::map<uint64_t, uint32_t>& shapes) {
    for (const auto& [id, n] : shapes) shapes_[id].plan = static_cast<int>(n);
  }
  // The shapes of this run with no plan (new to the record): how many of their calls took the old way.
  void store_shapes(std::map<uint64_t, uint32_t>* shapes, size_t cap) const {
    for (const auto& [id, s] : shapes_)
      if (s.plan < 0 && s.calls > 0 && (shapes->count(id) || shapes->size() < cap)) (*shapes)[id] = s.old;
  }

 private:
  std::map<uint32_t, State> cells_;
  struct Shape {
    uint32_t calls = 0, old = 0;
    int plan = -1;
  };
  std::unordered_map<uint64_t, Shape> shapes_;
  size_t fixed_ = 0, loaded_ = 0;
  int start_plan_ = -1;
  uint32_t start_seen_ = 0, start_diverted_ = 0;
  bool no_wait_ = false;
  bool free_ = false;   // (round 30 part G)
};

// The library calls a run sends around the starting driver (LibFix::load). route2: the count of the run that made the record. route3: the count of
// the planned policy's own first run, the cold run's for the default, and none (timed, and recorded) for a policy's first run: the driver starts
// at another time on another policy, and a count of 0 from the default made every request of granite3.1-moe:1b's choice card wait ~0.25 s for it.
inline int start_calls_for(const Record2& rec, const Plan& pl, bool route3) {
  if (!route3 || pl.policy < 0 || pl.policy >= kPure) return rec.start_calls;
  if (rec.p[pl.policy].start_calls >= 0) return rec.p[pl.policy].start_calls;
  return pl.policy == kDefault ? rec.start_calls : -1;
}

// ---- one run: the plan applied to 0067's router, the meter, the trial's bound, what the run leaves in the record -----------------------------------
class Session {
 public:
  // `user`: the user fixed the policy (VGPU_HOST_GPU_ROUTE=default|card|cpu): nothing is planned or priced; the library cells are still kept.
  Session(const Config2& c, r27::Router* router, bool user) : c_(c), r_(router), user_(user), meter_(c) { lib.set_free(c.route3 && c.lib_free && !user); }

  // The program's record was found (before the first unit, or at the signature's units for a program whose data files open late): its library
  // cells, and its plan from here on.
  // `retry` (VGPU_HOST_GPU_ROUTE2_RETRY=1): every policy ruled out by an ended trial or a refused kernel may be tried again.
  // `memory_back` (patch 0211): what set policies aside for memory is over (backing::shortage_over): they are open again.
  void take(const Record2& rec, bool retry = false, bool memory_back = false) {
    first_back();   // (round 36 part L5: a record found late, by its data files, plans the run)
    rec_ = rec;
    if (memory_marks(rec_) && (memory_back || all_lost(rec_))) {   // (or nothing else is left: the card was ruled out since)
      drop_memory_marks(rec_);
      drop_marks_ = true;
    }
    if (retry)
      for (Price& q : rec_.p) q.aborted = q.lost = 0;
    retry_ = retry;
    has_rec_ = true;
    lib.load_shapes(rec.shapes);
    if (user_) {
      lib.load(rec.cells, rec.start_calls);
      return;
    }
    plan_ = plan(&rec_, c_);
    if (defer_ && c_.route3) {   // (round 36 part Q, patch 0152)
      const Plan q = r3::defer_card(plan_, rec_, c_, kMaxDefer);
      if (q.policy != plan_.policy) deferred_ = plan_.policy, plan_ = q;
    }
    lib.load(rec.cells, start_calls_for(rec_, plan_, c_.route3));
    if (lost(rec_.p[kCard], kCard)) r_->rule_out(r27::kCard);
    if (plan_.kind == Plan::Cold) return;
    r_->fix(static_cast<r27::Policy>(plan_.policy));
    applied_ = true;
    // The default's second run (its one priced run lost) is never ended: a whole run of it has been paid once already, so its cost is known, and
    // ending it leaves the default priced by a first run on cold caches alone (h2048-p256 with part P's MEMTRACK: the default's second run was
    // behind the card's profile by 0.25 s at unit 1448 and ahead of it at the exit; ended there, the program stayed on the card, 2.1% dearer).
    const bool again = plan_.kind == Plan::Trial && plan_.policy == kDefault && rec.p[kDefault].n > 0;
    const bool card_again = c_.route3 && r3::card_loose_again(rec, c_) && plan_.kind == Plan::Trial && plan_.policy == kCard;   // (round 35 part A)
    if (c_.end_cost && c_.route3 && skips_prestart(plan_)) meter_.set_end_cost(rec.start_s);   // (round 36 part B4)
    if (c_.route3) {   // (round 29 part A: the second run is held loosely (rule 2); a trial with nothing priced is held to the cold run (rule 3))
      if (again && plan_.ref >= 0 && plan_.ref != kDefault) meter_.set_loose_reference(rec.p[plan_.ref], rec.p[kDefault].units);
      else if (card_again && plan_.ref >= 0 && plan_.ref != kCard) meter_.set_loose_reference(rec.p[plan_.ref], rec.p[plan_.ref].units);
      else if (plan_.ref == kColdRef) meter_.set_reference(r3::cold_price(rec));
      else if (plan_.ref >= 0 && plan_.ref != plan_.policy && !again) meter_.set_reference(rec.p[plan_.ref]);
      if (plan_.kind == Plan::Trial && plan_.policy == kCpu && r3::card_first(rec)) meter_.set_hard(kFirstTrialHard);   // (round 36 part L5)
      meter_.set_tail(c_.trial_tail && plan_.kind == Plan::Trial && (plan_.policy == kCpu ? plan_.ref >= 0 : plan_.ref == kCard), r3::card_first(rec));   // (round 38 part U, patch 0232)
      return;
    }
    if (plan_.ref >= 0 && plan_.ref != plan_.policy && !again) meter_.set_reference(rec.p[plan_.ref]);
  }
  // (route3) From the runtime before a save: what a cold run records of itself (card-eligible, the windows' scores, its incumbent), and the run's
  // changes of side.
  void set_cold_info(bool eligible, const double* scores, int incumbent) {
    cold_elig_ = eligible;
    for (int p = 0; p < kPure; ++p) cold_score_[p] = scores ? scores[p] : 0;
    cold_inc_ = incumbent;
  }
  // (round 35 part A, patch 0145) A cold run that waited on held work (driver finalizations, COLDSTART's helpers): its windows' scores of the
  // policies that use the card are not trusted (0: unknown, never predicted out), so route3 tries them instead of ruling them out from the cold run.
  void untrust_card_scores() {
    for (int p = 0; p < kPure; ++p)
      if (p != kCpu) cold_score_[p] = 0;
  }
  void set_sides(uint64_t changes, double mib) {
    sides_ = static_cast<uint32_t>(std::min<uint64_t>(changes, UINT32_MAX));
    side_mib_ = mib;
  }
  Meter& meter_mut() { return meter_; }
  // (round 36 part L5, patch 0176, VGPU_HOST_GPU_TORCHFIRST) A run with no record, before its first unit: a whole run of `p`, priced so.
  bool first(int p) {
    if (user_ || has_rec_ || applied_ || meter_.units() > 0) return false;
    plan_ = Plan{};
    plan_.kind = Plan::First;
    plan_.policy = p;
    applied_ = true;
    r_->fix(static_cast<r27::Policy>(p));
    return true;
  }
  // ... and leaves it when it is losing there (the caller's rule): the run goes on as the cold run it would have been, and its record is a cold run's, so
  // the next runs are planned as without the switch (the card is tried, held to this run).
  bool first_back() {
    if (plan_.kind != Plan::First || !applied_) return false;
    plan_ = Plan{};
    applied_ = pure_ = false;
    dirty_ = first_left_ = true;
    r_->unfix(kDefault);
    return true;
  }
  // (round 38 part T, patch 0230, VGPU_HOST_GPU_ROUTEKEY) The record taken was another workload's. disown: the run goes on as one with no record, in no policy's
  // price (its first units were the lent plan's). first_from_start: ... which ran under `p` from its first launch: a whole run of `p`, as first(). move_to: on by
  // `rec`, the record of the workload it is, under what that settled on.
  bool whole_run_of(int p) const { return applied_ && !ended_ && plan_.policy == p; }
  void disown() {
    rec_ = Record2{};
    plan_ = Plan{};
    has_rec_ = applied_ = ended_ = end_saved_ = counted_ = priced_ = pure_ = false;
    held_count_ = held_capped_ = end_undone_ = defer_counted_ = drop_marks_ = set_aside_ = false;
    deferred_ = -1;
    end_ratio_ = end_by_ = 0;
    end_unit_ = 0;
    dirty_ = true;
    meter_.no_reference();
    r_->unrule();
    r_->unfix(kDefault);
  }
  bool first_from_start(int p) {
    if (user_ || has_rec_ || applied_) return false;
    plan_.kind = Plan::First;
    plan_.policy = p;
    applied_ = pure_ = true;
    r_->fix(static_cast<r27::Policy>(p));
    return true;
  }
  void move_to(const Record2& rec) {
    disown();
    rec_ = rec;
    has_rec_ = applied_ = true;
    const Plan q = plan(&rec_, c_);
    const int best = choose(rec_, c_);
    plan_.kind = Plan::Steady;
    plan_.policy = q.kind == Plan::Trial && best >= 0 ? best : q.policy;
    if (lost(rec_.p[kCard], kCard)) r_->rule_out(r27::kCard);
    r_->fix(static_cast<r27::Policy>(plan_.policy));
  }
  // A run chosen for the CPU side with nothing to hold it to: far slower than the policy's own priced run was at as many units.
  bool slower_than_before() const {
    if (!applied_ || ended_ || plan_.policy != kCpu || meter_.has_reference()) return false;
    const Price& q = rec_.p[kCpu];
    if (q.n == 0 || q.ck == 0 || meter_.units() > q.units) return false;
    const double at = std::max(q.prof[0], profile_at(q, meter_.units()));
    return meter_.busy() - meter_.onetime() > kSlower * at + kSlowerFloor_s;
  }
  static constexpr double kSlower = 2.5, kSlowerFloor_s = 0.5;
  // (round 36 part T7, patch 0183, VGPU_HOST_GPU_TORCHFIRST) A cold run before its gate goes on under `p` to its end. It stays a cold run, not a price of
  // `p`, and `p` is what it settled on: the next run is a whole one of `p`.
  bool go(int p) {
    if (user_ || has_rec_ || applied_ || plan_.kind != Plan::Cold || r_->is_fixed() || r_->past_gate()) return false;
    went_ = p;
    pure_ = false;
    dirty_ = true;
    r_->fix(static_cast<r27::Policy>(p));
    return true;
  }
  bool go_back() {
    if (went_ < 0) return false;
    went_ = -1;
    dirty_ = true;
    r_->unfix(kDefault);
    return true;
  }
  // The card's side changes would cost this program several times its run: no window of it in this run, no trial in a later one.
  void card_out() {
    if (user_ || has_rec_ || applied_) return;
    card_out_ = dirty_ = true;
    r_->rule_out(r27::kCard);
  }
  // (round 35 part A, patch 0145, VGPU_HOST_GPU_COLDROUTE) Before each save: whether the run so far waited on held work (vgpu/host_gpu_r35_coldroute.hpp),
  // and how many runs of a policy may be held out of its price. A planned run that is held leaves its policy's price as it was (store).
  void set_held(bool held, unsigned cap) {
    held_now_ = held;
    held_cap_ = cap;
  }
  // (round 36 part Q, patch 0152) Before take(): a helper of an earlier run is still finalizing the card library's kernels, so a trial that uses the
  // card is put off to a later run (r3::defer_card), counted with the held runs (Price::held).
  void set_defer(bool on) { defer_ = on; }
  bool deferred() const { return deferred_ >= 0; }
  // The whole run a planned run is judged against: the cheapest other policy's, else the cold run's; 0 unknown.
  double other_wall() const {
    double best = 0;
    for (int p = 0; p < kPure; ++p)
      if (p != plan_.policy && rec_.p[p].wall_n > 0 && !lost(rec_.p[p], p) && (best <= 0 || rec_.p[p].wall_s < best)) best = rec_.p[p].wall_s;
    return best > 0 ? best : rec_.cold_wall_s;
  }
  bool held_out() const { return held_count_; }
  // (round 38 part S, patch 0229, Config2::server) Whether this run of the settled policy did another amount of work than its priced run (a quarter more or less).
  bool other_work(int pol) const {
    if (!c_.server || !applied_ || plan_.kind != Plan::Choice || rec_.p[pol].wall_n == 0 || rec_.p[pol].units == 0) return false;
    const double f = static_cast<double>(meter_.units()) / static_cast<double>(rec_.p[pol].units);
    return f > 1.25 || f < 0.75;
  }
  // (round 36 part B4, ROUTE_ENDCOST) Before each save: what the driver's start took in this run, 0 when it was not started.
  void set_start_s(double s) { start_s_ = s; }
  bool held_capped() const { return held_capped_; }

  bool wants_cpu(double t) const { return meter_.wants_cpu(t); }
  // Whether a prediction of the CPU side's price is of any use for the unit about to begin (a first run, or a default run).
  bool wants_prediction() const { return !user_ && (!applied_ || plan_.policy == kDefault || plan_.kind == Plan::First); }

  // A unit began at `t` (after the router's begin). True when the trial ended here: the router is now fixed on the reference's policy.
  bool unit(double t, double cpu, double waits, double onetime, double wall, double pred) {
    see_stops();
    meter_.unit(t, cpu, waits, onetime);
    pred_cpu_ += pred;
    if (user_) return false;
    if (pure_ && !r_->is_fixed() && r_->past_gate()) {   // (a first run that explores: not one policy's run)
      pure_ = false;
      dirty_ = true;
    }
    return check(wall);
  }
  // (round 36 part U7, patch 0184, vgpu/host_gpu_r36_launchpath.hpp) unit() with no prediction, the trial's bound asked only every `every` seconds:
  // the comparison is most of what a unit costs, and an end that much later is far inside the bound.
  bool unit_every(double every, double t, double cpu, double waits, double onetime, double wall, double pred = 0) {   // (`pred`: round 38 part D, a first run's)
    if (t - last_check_ >= every || t < last_check_) {
      last_check_ = t;
      return unit(t, cpu, waits, onetime, wall, pred);
    }
    pred_cpu_ += pred;
    see_stops();
    meter_.unit(t, cpu, waits, onetime);
    return false;
  }
  // (round 37 part J, patch 0204, vgpu/host_gpu_r37_lane.hpp) unit() for a launch written down later: the bound is the next unit_every's.
  void unit_kept(double t, double cpu, double waits, double onetime) { meter_.unit(t, cpu, waits, onetime); }
  // The trial's bound (at a unit, or at a library call of a program with no launches).
  bool check(double wall) {
    if (!applied_ || ended_ || !meter_.has_reference()) return false;
    double by = 0;
    if (!meter_.behind(wall, &by)) return false;
    ended_ = true;
    pure_ = false;
    end_by_ = by;
    end_unit_ = meter_.units();
    end_ratio_ = c_.route3 ? meter_.pace_vs_ref() : 0;
    r_->fix(static_cast<r27::Policy>(c_.route3 ? r3::back_policy(plan_, rec_, c_) : plan_.ref));
    return true;
  }
  // Turbo refused a kernel of the program for its code (class never, a class switched off, atomics): under the card policy every launch of it pulls
  // the card's memory back for the simulator and the next launch pushes it again (round 28 part M: one card trial of 652 s against 4.2 s). The card
  // policy is ruled out for this program, in this run (a trial, steady or chosen run of the card ends now: the rest is the reference's, or today's
  // default; a first run explores no card window) and in the record (`lost` = kLostRefused). True: the run just left the card policy.
  bool refused() {
    if (user_ || refused_) return false;
    refused_ = dirty_ = true;
    if (c_.route3) return false;   // (round 29 part A, rule 1: the card is priced with its side changes, by the trial's bound, not ruled out)
    r_->rule_out(r27::kCard);
    if (!applied_ || ended_ || plan_.policy != kCard) return false;
    ended_ = true;
    pure_ = false;
    end_by_ = 0;
    end_unit_ = meter_.units();
    r_->fix(static_cast<r27::Policy>(plan_.ref >= 0 && plan_.ref != kCard ? plan_.ref : kDefault));
    return true;
  }
  bool saw_refusal() const { return refused_; }
  // (round 37 part K, patch 0205) `back_s`: this run's copies back from the card so far; the other policy's work (its cheapest whole run's, else the cold run's,
  // without one-time loads) is taken for as many units as this run has reached. Such a run loses whatever else it does: it goes on under the policy an ended
  // trial would go back to, and is counted as one. `wall`: the run so far. True: the run just left the card.
  bool copies_back(double back_s, double wall) {
    if (!c_.route3 || c_.cardback_ratio <= 0 || back_s <= c_.cardback_floor_s) return false;
    if (user_ || !applied_ || ended_ || plan_.policy != kCard || plan_.kind == Plan::First || meter_.has_reference()) return false;
    double other = 0, whole = 0;
    uint64_t units = 0;
    for (int p = 0; p < kPure; ++p) {
      const Price& q = rec_.p[p];
      if (p != kCard && q.wall_n > 0 && !lost(q, p) && (whole <= 0 || q.wall_s < whole)) other = q.busy_s, units = q.units, whole = q.wall_s;
    }
    if (whole <= 0) other = rec_.cold_busy_s, units = rec_.cold_units, whole = rec_.cold_wall_s;
    if (other <= 0 || units == 0) return false;
    const double longer = std::max(1.0, static_cast<double>(meter_.units()) / static_cast<double>(units));
    if (back_s <= c_.cardback_ratio * other * longer) return false;
    ended_ = dirty_ = true;
    pure_ = false;
    end_by_ = back_s - other * longer;
    end_unit_ = meter_.units();
    end_ratio_ = whole > 0 ? std::max(1.0, wall / (whole * longer)) : 0;
    r_->fix(static_cast<r27::Policy>(r3::back_policy(plan_, rec_, c_)));
    return true;
  }
  // The record should be stored now: a checkpoint was reached (a server is killed, it never exits), or the run stopped being one policy's.
  bool take_checkpoint() {
    const bool d = dirty_;
    dirty_ = false;
    return meter_.take_checkpoint() || d;
  }

  // (round 37 part I, patch 0211, docs/coldrun-r37.md) The process's counts of what ends a program for the engine's own reason: device memory the host
  // could not back (backing::refusals) and kernels that faulted (kernel_faults). A run that stopped there covered part of the program: its time is no price.
  void watch_stops(const std::atomic<uint64_t>* memory, const std::atomic<uint64_t>* faults) {
    stops_[0] = memory;
    stops_[1] = faults;
    for (int i = 0; i < 2; ++i) stop_seen_[i] = stops_[i] ? stops_[i]->load(std::memory_order_relaxed) : 0;
  }
  void see_stops() {
    for (int i = 0; i < 2; ++i)
      if (stops_[i])
        if (const uint64_t n = stops_[i]->load(std::memory_order_relaxed); n != stop_seen_[i]) [[unlikely]] {
          stop_seen_[i] = n;
          stop_ = true;
          stop_memory_ = i == 0;
          stop_unit_ = meter_.units();
        }
  }
  // A program that caught the error and went on for longer than it had run before is priced as ever.
  bool stopped() const { return stop_ && meter_.units() - stop_unit_ <= stop_unit_; }
  bool stopped_by_memory() const { return stopped() && stop_memory_; }
  bool set_aside() const { return set_aside_; }   // (after a store: this run set its policy aside)
  // Before each save of a run stopped by memory: backing::last_shortage.
  void set_shortage(uint64_t got, uint64_t settings, bool limited) {
    mem_got_ = got;
    mem_settings_ = settings;
    mem_limited_ = limited;
  }

  // This run merged into the record `r` (as read from the table now). `exit_wall`: the whole wall time at the program's exit, < 0 before it.
  // r.runs is 0 after it when nothing of the program is known: the record is not to be written.
  void store(Record2& r, double exit_wall) {
    if (exit_wall >= 0) exit_wall = meter_.awake(exit_wall);   // (round 38 part S, patch 0229)
    see_stops();
    if (drop_marks_) {   // (once: the next save reads what this one wrote)
      drop_memory_marks(r);
      drop_marks_ = false;
    }
    if (!user_ && stopped()) {
      store_stopped(r);
      return;
    }
    if (set_aside_) {   // (it went on after all)
      for (int p = 0; p < kPure; ++p) r.p[p].lost = rec_.p[p].lost;
      set_aside_ = false;
    }
    if (!counted_) ++r.runs;
    counted_ = true;
    if (start_s_ > 0) r.start_s = start_s_;   // (round 36 part B4)
    if (retry_ && !retried_) {
      for (Price& q : r.p) q.aborted = q.lost = 0;
      retried_ = true;
    }
    if (refused_) {
      if (c_.route3) r.refused3 = 1;
      else r.p[kCard].lost = kLostRefused;
    }
    if (card_out_) r.p[kCard].lost = kLostRefused;   // (round 36 part T7)
    if (went_ >= 0) r.steady = went_;
    if (first_left_) {   // (round 36 part L5: priced as the card's at its first checkpoints, then not the card's run after all)
      if (priced_) r.p[kCard] = rec_.p[kCard];
      first_left_ = priced_ = false;
    }
    if (!user_ && c_.route3 && plan_.kind == Plan::Cold && !applied_) {   // (round 29 part A: the cold run's own record, rule 3)
      const Meter& m = meter_;
      if (exit_wall >= 0) r.cold_wall_s = exit_wall;
      r.cold_busy_s = std::max(0.0, m.busy() - m.onetime());
      r.cold_units = m.units();
      r.cold_ck = m.checkpoints();
      for (uint32_t j = 0; j < r.cold_ck; ++j) r.cold_prof[j] = std::max(j ? r.cold_prof[j - 1] : 0.0, m.net_profile(static_cast<int>(j)));
      r.cold_inc = cold_inc_;
      r.cold_elig = cold_elig_ ? 1 : 0;
      for (int p = 0; p < kPure; ++p) r.cold_score[p] = cold_score_[p];
      // The cpu trial's prediction from the whole cold run (route2 takes it from a pure default run only; a cold run that explores is not one, and
      // Qwen4's cold run, 2414 s predicted against 538 s busy, then left only its first checkpoints' 1.5 / 17 s in the record).
      r.pred_cpu_s = pred_cpu_;
      r.pred_base_s = m.busy();
    }
    if (plan_.kind == Plan::First && exit_wall >= 0) {   // (round 36 part L5: the cpu trial's prediction comes from this run)
      r.pred_cpu_s = pred_cpu_;
      r.pred_base_s = meter_.busy();
    }
    if (deferred_ >= 0 && !defer_counted_) {   // (round 36 part Q, patch 0152)
      ++r.p[deferred_].held;
      defer_counted_ = true;
    }
    if (!user_) {
      const int pol = applied_ ? plan_.policy : kDefault;
      // (round 35 part A, patch 0145) A planned run that waited on held work: counted once in Price::held (at most held_cap_ runs a policy; past that
      // it is priced as before); a run whose share of held time fell under the rule by its exit is priced after all.
      if (applied_ && held_now_ && !held_count_ && !held_capped_) {
        if (r.p[pol].held >= held_cap_) held_capped_ = true;
        else {
          ++r.p[pol].held;
          held_count_ = true;
        }
      } else if (held_count_ && !held_now_ && exit_wall >= 0) {
        if (r.p[pol].held > 0) --r.p[pol].held;
        held_count_ = false;
        if (end_undone_) {
          ++r.p[plan_.policy].aborted;
          end_undone_ = false;
        }
      }
      const bool held = held_count_;
      if (held && end_saved_ && !end_undone_) {   // (an ended trial counted at an earlier save, before the held time was seen)
        if (r.p[plan_.policy].aborted > 0) --r.p[plan_.policy].aborted;
        end_undone_ = true;
      }
      if (!applied_ && r_->settled() && !r_->is_fixed()) {   // (a first run past its gate: what its windows settled on)
        const int steady = r_->incumbent() == r27::kMix ? r_->base() : r_->incumbent();
        if (steady >= 0 && steady < kPure) r.steady = steady;
      }
      if ((!pure_ || held) && priced_) {   // (priced at its first checkpoints, then it explored or its trial ended: not one policy's run after all; or held)
        const uint32_t h = r.p[pol].held;
        r.p[pol] = rec_.p[pol];
        r.p[pol].held = h;
        priced_ = false;
      }
      // (round 38 part S, patch 0229) A settled run asked for more or less than the priced one says nothing about its policy's price: it keeps its choice and prices nothing.
      if (pure_ && !ended_ && !held && other_work(pol)) {
        if (priced_) r.p[pol] = rec_.p[pol];
        priced_ = false;
        r.choice = pol;
      } else if (pure_ && !ended_ && !held) {
        const uint32_t before = r.p[pol].n;
        // (round 35 part A: the whole run less the driver finalizations it waited for, Meter::set_held; 0 with the switch off)
        meter_.merge(r.p[pol], exit_wall >= 0 && applied_ ? std::max(0.0, exit_wall - meter_.held()) : exit_wall, !priced_);
        priced_ = priced_ || r.p[pol].n != before;
        if (c_.route3) {
          r.p[pol].sides = sides_;
          r.p[pol].side_mib = side_mib_;
        }
        if (applied_ && plan_.kind == Plan::Choice) r.choice = pol;
        // (the prediction for the cpu trial: this run's units at the CPU side's predicted prices, against the run; route3: from a whole run only, not
        // from a trial's first checkpoints that may end later: Qwen4's default trial left 1.5 s against 17 s and cpu was tried)
        if (pol == kDefault && (!c_.route3 || exit_wall >= 0)) {
          r.pred_cpu_s = pred_cpu_;
          r.pred_base_s = meter_.busy();
        }
      }
      if (ended_ && !end_saved_ && !held) {
        ++r.p[plan_.policy].aborted;
        if (c_.route3) r.p[plan_.policy].end_ratio = std::max(r.p[plan_.policy].end_ratio, end_ratio_);
        end_saved_ = true;
      }
    }
    lib.store(&r.cells);
    lib.store_shapes(&r.shapes, kTable2MaxShapes);
    if (r.start_calls < 0 || !has_rec_) r.start_calls = lib.start_calls();
    if (c_.route3 && plan_.policy >= 0 && plan_.policy < kPure && r.p[plan_.policy].start_calls < 0) r.p[plan_.policy].start_calls = lib.start_calls();
  }

  const Plan& the_plan() const { return plan_; }
  const Record2& record() const { return rec_; }
  const Meter& meter() const { return meter_; }
  bool user() const { return user_; }
  bool applied() const { return applied_; }
  bool has_record() const { return has_rec_; }
  bool pure() const { return pure_; }
  bool ended() const { return ended_; }
  double ended_by() const { return end_by_; }
  uint64_t ended_at() const { return end_unit_; }
  double predicted_cpu() const { return pred_cpu_; }
  // The plan's policy (for the summary; a trial that ended went back to the_plan().ref).
  int policy() const { return applied_ ? plan_.policy : r_->incumbent(); }

  LibFix lib;
  bool first_left_ = false;   // (round 36 part L5)
  bool card_out_ = false;     // (round 36 part T7, patch 0183)
  int went_ = -1;
  static constexpr double kFirstTrialHard = 0.1;   // (round 36 part L5, patch 0176: the cpu trial after a card first run; every program pays it once)
  static constexpr uint32_t kMaxDefer = 3;   // (round 36 part Q, patch 0152: the runs one policy's trial is put off, held ones included)

 private:
  // What an earlier save of this run (a checkpoint) wrote of its price goes back to what it was. A fault is the program's under any policy: nothing is
  // left of the run, the next one is planned as this one was. Memory is the policy's: a program that needs the card's memory on the host may fit when it stays on
  // the card, so the policy is set aside (and the cpu's with the default's: it keeps at least as much on the host), unless it has run whole before: then the host
  // was short this time. When that leaves no policy the marks go, and the next run starts over.
  void store_stopped(Record2& r) {
    const int pol = applied_ ? plan_.policy : kDefault;
    if (priced_) {
      const uint32_t h = r.p[pol].held;
      r.p[pol] = rec_.p[pol];
      r.p[pol].held = h;
      priced_ = false;
    }
    if (counted_) {
      if (r.runs > 0) --r.runs;
      counted_ = false;
      r.choice = rec_.choice;
      r.steady = rec_.steady;
      r.pred_cpu_s = rec_.pred_cpu_s;
      r.pred_base_s = rec_.pred_base_s;
      r.cold_wall_s = rec_.cold_wall_s;
      r.cold_busy_s = rec_.cold_busy_s;
      r.cold_units = rec_.cold_units;
      r.cold_ck = rec_.cold_ck;
      std::copy(std::begin(rec_.cold_prof), std::end(rec_.cold_prof), std::begin(r.cold_prof));
      r.cold_inc = rec_.cold_inc;
      r.cold_elig = rec_.cold_elig;
      std::copy(std::begin(rec_.cold_score), std::end(rec_.cold_score), std::begin(r.cold_score));
    }
    if (!stop_memory_ || ended_ || r.p[pol].n > 0) return;
    ++r.runs;
    counted_ = set_aside_ = true;
    r.p[pol].lost = kLostMemory;
    if (pol == kDefault && r.p[kCpu].n == 0) r.p[kCpu].lost = kLostMemory;
    r.mem_got = mem_got_;
    r.mem_settings = mem_settings_;
    r.mem_limited = mem_limited_ ? 1 : 0;
    if (all_lost(r)) drop_memory_marks(r);
  }

  const std::atomic<uint64_t>* stops_[2] = {};
  uint64_t stop_seen_[2] = {}, stop_unit_ = 0, mem_got_ = 0, mem_settings_ = 0;
  bool stop_ = false, stop_memory_ = false, set_aside_ = false, mem_limited_ = false, drop_marks_ = false;
  Config2 c_;
  r27::Router* r_;
  bool user_;
  Meter meter_;
  Plan plan_;
  Record2 rec_;
  bool refused_ = false, retry_ = false, retried_ = false;
  bool cold_elig_ = false;   // (route3)
  double cold_score_[kPure] = {}, side_mib_ = 0;
  int cold_inc_ = -1;
  uint32_t sides_ = 0;
  double last_check_ = -1;   // (unit_every)
  bool has_rec_ = false, applied_ = false, pure_ = true, ended_ = false, end_saved_ = false, counted_ = false, priced_ = false, dirty_ = false;
  bool held_now_ = false, held_count_ = false, held_capped_ = false, end_undone_ = false;   // (round 35 part A, patch 0145)
  unsigned held_cap_ = 0;
  bool defer_ = false, defer_counted_ = false;   // (round 36 part Q, patch 0152)
  int deferred_ = -1;
  double pred_cpu_ = 0, end_by_ = 0, end_ratio_ = 0, start_s_ = 0;
  uint64_t end_unit_ = 0;
};

// ---- the table: <dir>/<hex>.route2 ------------------------------------------------------------------------------------------------------------------
inline constexpr const char* kTable2Magic = "pantheonsim-route2 1";
inline constexpr const char* kTable3Magic = "pantheonsim-route3 1";   // (round 29 part A: <hex>.route3, with the X and Q lines)
inline constexpr size_t kTable2MaxRecords = 4096, kTable2MaxCells = 512;

inline std::string format_table2(const Table2& t, bool r3 = false) {
  std::string s = std::string(r3 ? kTable3Magic : kTable2Magic) + "\n";
  char buf[256];
  for (const auto& [key, r] : t) {
    const unsigned long long k = static_cast<unsigned long long>(key);
    std::snprintf(buf, sizeof buf, "R %016llx %u %d %d %.9g %.9g %d\n", k, r.runs, r.steady, r.choice, r.pred_cpu_s, r.pred_base_s, r.start_calls);
    s += buf;
    for (int p = 0; p < kPure; ++p) {
      const Price& q = r.p[p];
      if (!q.n && !q.aborted && !q.lost) continue;
      std::snprintf(buf, sizeof buf, "P %016llx %d %u %u %.9g %llu %.9g %u %u %u", k, p, q.n, q.wall_n, q.wall_s, static_cast<unsigned long long>(q.units), q.busy_s, q.aborted,
                    static_cast<unsigned>(q.lost), q.ck);
      s += buf;
      for (uint32_t j = 0; j < q.ck; ++j) {
        std::snprintf(buf, sizeof buf, " %.9g", q.prof[j]);
        s += buf;
      }
      s += "\n";
    }
    if (r3) {   // X: the cold run; its profile follows. Q: a policy's steady part and side changes (after its P line)
      std::snprintf(buf, sizeof buf, "X %016llx %.9g %.9g %llu %d %u %u %.9g %.9g %.9g %u", k, r.cold_wall_s, r.cold_busy_s, static_cast<unsigned long long>(r.cold_units), r.cold_inc,
                    static_cast<unsigned>(r.cold_elig), static_cast<unsigned>(r.refused3), r.cold_score[0], r.cold_score[1], r.cold_score[2], r.cold_ck);
      s += buf;
      for (uint32_t j = 0; j < r.cold_ck; ++j) {
        std::snprintf(buf, sizeof buf, " %.9g", r.cold_prof[j]);
        s += buf;
      }
      s += "\n";
      for (int p = 0; p < kPure; ++p) {
        const Price& q = r.p[p];
        if (!q.n && !q.aborted && !q.lost) continue;
        std::snprintf(buf, sizeof buf, "Q %016llx %d %.9g %u %u %.9g %.9g %d\n", k, p, q.steady_s, q.steady_n, q.sides, q.side_mib, q.end_ratio, q.start_calls);
        s += buf;
      }
    }
    for (int p = 0; p < kPure; ++p)   // (round 35 part A, patch 0145: only when a run was held out; a table without one is as before)
      if (r.p[p].held) {
        std::snprintf(buf, sizeof buf, "H %016llx %d %u\n", k, p, r.p[p].held);
        s += buf;
      }
    for (int p = 0; p < kPure; ++p)   // (round 37 part C, patch 0198: only with ROUTE_FIRSTUSE)
      if (r3 && r.p[p].once_s > 0) {
        std::snprintf(buf, sizeof buf, "L %016llx %d %.9g\n", k, p, r.p[p].once_s);
        s += buf;
      }
    if (r3 && r.start_s > 0) {   // (round 36 part B4: only once a run with ROUTE_ENDCOST started the driver)
      std::snprintf(buf, sizeof buf, "S %016llx %.9g\n", k, r.start_s);
      s += buf;
    }
    if (memory_marks(r)) {
      std::snprintf(buf, sizeof buf, "M %016llx %llu %llu %u\n", k, static_cast<unsigned long long>(r.mem_got), static_cast<unsigned long long>(r.mem_settings), static_cast<unsigned>(r.mem_limited));
      s += buf;
    }
    for (const auto& [id, c] : r.cells) {
      std::snprintf(buf, sizeof buf, "C %016llx %u %u\n", k, id, static_cast<unsigned>(c.pick));
      s += buf;
    }
    for (const auto& [id, n] : r.shapes) {
      std::snprintf(buf, sizeof buf, "W %016llx %016llx %u\n", k, static_cast<unsigned long long>(id), n);
      s += buf;
    }
  }
  return s;
}

// Parses a whole file. False, and `out` empty, when anything in it is not what this version wrote (the file is then ignored whole).
inline bool parse_table2(const std::string& text, Table2* out, bool r3 = false) {
  out->clear();
  const auto bad = [&] {
    out->clear();
    return false;
  };
  size_t pos = text.find('\n');
  if (pos == std::string::npos || text.compare(0, pos, r3 ? kTable3Magic : kTable2Magic) != 0) return false;
  ++pos;
  const auto fin = [](double v) { return std::isfinite(v) && v >= 0 && v < 1e12; };
  while (pos < text.size()) {
    size_t end = text.find('\n', pos);
    if (end == std::string::npos) end = text.size();
    const std::string line = text.substr(pos, end - pos);
    pos = end + 1;
    if (line.empty()) continue;
    unsigned long long key = 0;
    int n = 0;
    if (line[0] == 'R') {
      unsigned runs = 0;
      int steady = -2, choice = -2, sc = -2;
      double pc = -1, pb = -1;
      if (std::sscanf(line.c_str(), "R %llx %u %d %d %lf %lf %d%n", &key, &runs, &steady, &choice, &pc, &pb, &sc, &n) != 7 || static_cast<size_t>(n) != line.size()) return bad();
      if (steady < -1 || steady >= kPure || choice < -1 || choice >= kPure || !fin(pc) || !fin(pb) || sc < -1 || sc > 100000000) return bad();
      if (out->size() >= kTable2MaxRecords && !out->count(key)) continue;
      Record2& r = (*out)[key];
      r.runs = runs;
      r.steady = steady;
      r.choice = choice;
      r.pred_cpu_s = pc;
      r.pred_base_s = pb;
      r.start_calls = sc;
    } else if (line[0] == 'P') {
      int p = -1;
      unsigned pn = 0, wn = 0, ab = 0, lost_v = 0, ck = 0;
      unsigned long long units = 0;
      double wall = -1, busy = -1;
      if (std::sscanf(line.c_str(), "P %llx %d %u %u %lf %llu %lf %u %u %u%n", &key, &p, &pn, &wn, &wall, &units, &busy, &ab, &lost_v, &ck, &n) != 10) return bad();
      if (p < 0 || p >= kPure || !fin(wall) || !fin(busy) || lost_v > 3 || ck > static_cast<unsigned>(kCheckpoints) || wn > pn || !out->count(key)) return bad();
      Price& q = (*out)[key].p[p];
      q.n = pn;
      q.wall_n = wn;
      q.wall_s = wall;
      q.units = units;
      q.busy_s = busy;
      q.aborted = ab;
      q.lost = static_cast<uint8_t>(lost_v);
      q.ck = ck;
      const char* s = line.c_str() + n;
      double prev = 0;
      for (unsigned j = 0; j < ck; ++j) {
        char* e = nullptr;
        const double v = std::strtod(s, &e);
        if (e == s || !fin(v) || v < prev) return bad();
        q.prof[j] = prev = v;
        s = e;
      }
      if (*s) return bad();
    } else if (line[0] == 'M') {
      unsigned long long got = 0, set = 0;
      unsigned lim = 9;
      if (std::sscanf(line.c_str(), "M %llx %llu %llu %u%n", &key, &got, &set, &lim, &n) != 4 || static_cast<size_t>(n) != line.size() || lim > 1 || !out->count(key)) return bad();
      Record2& r = (*out)[key];
      r.mem_got = got;
      r.mem_settings = set;
      r.mem_limited = static_cast<uint8_t>(lim);
    } else if (r3 && line[0] == 'X') {
      double cw = -1, cb = -1, s0 = -1, s1 = -1, s2 = -1;
      unsigned long long cu = 0;
      int inc = -2;
      unsigned el = 9, rf = 9, ck = 0;
      if (std::sscanf(line.c_str(), "X %llx %lf %lf %llu %d %u %u %lf %lf %lf %u%n", &key, &cw, &cb, &cu, &inc, &el, &rf, &s0, &s1, &s2, &ck, &n) != 11) return bad();
      if (!fin(cw) || !fin(cb) || !fin(s0) || !fin(s1) || !fin(s2) || inc < -1 || inc >= kPure || el > 1 || rf > 1 || ck > static_cast<unsigned>(kCheckpoints) || !out->count(key)) return bad();
      Record2& r = (*out)[key];
      r.cold_wall_s = cw;
      r.cold_busy_s = cb;
      r.cold_units = cu;
      r.cold_inc = inc;
      r.cold_elig = static_cast<uint8_t>(el);
      r.refused3 = static_cast<uint8_t>(rf);
      r.cold_score[0] = s0;
      r.cold_score[1] = s1;
      r.cold_score[2] = s2;
      r.cold_ck = ck;
      const char* s = line.c_str() + n;
      double prev = 0;
      for (unsigned j = 0; j < ck; ++j) {
        char* e = nullptr;
        const double v = std::strtod(s, &e);
        if (e == s || !fin(v) || v < prev) return bad();
        r.cold_prof[j] = prev = v;
        s = e;
      }
      if (*s) return bad();
    } else if (r3 && line[0] == 'Q') {
      int p = -1;
      double st = -1, mib = -1, er = -1;
      unsigned sn = 0, sd = 0;
      int sc = -1;
      if (std::sscanf(line.c_str(), "Q %llx %d %lf %u %u %lf %lf %d%n", &key, &p, &st, &sn, &sd, &mib, &er, &sc, &n) != 8 || static_cast<size_t>(n) != line.size()) return bad();
      if (p < 0 || p >= kPure || !fin(st) || !fin(mib) || !fin(er) || sc < -1 || !out->count(key)) return bad();
      Price& q = (*out)[key].p[p];
      q.steady_s = st;
      q.steady_n = sn;
      q.sides = sd;
      q.side_mib = mib;
      q.end_ratio = er;
      q.start_calls = sc;
    } else if (line[0] == 'H') {   // (round 35 part A, patch 0145)
      int p = -1;
      unsigned h = 0;
      if (std::sscanf(line.c_str(), "H %llx %d %u%n", &key, &p, &h, &n) != 3 || static_cast<size_t>(n) != line.size() || p < 0 || p >= kPure || h > 1000 || !out->count(key)) return bad();
      (*out)[key].p[p].held = h;
    } else if (r3 && line[0] == 'L') {   // (round 37 part C, patch 0198)
      int p = -1;
      double o = -1;
      if (std::sscanf(line.c_str(), "L %llx %d %lf%n", &key, &p, &o, &n) != 3 || static_cast<size_t>(n) != line.size() || p < 0 || p >= kPure || !fin(o) || !out->count(key)) return bad();
      (*out)[key].p[p].once_s = o;
    } else if (r3 && line[0] == 'S') {   // (round 36 part B4)
      double st = -1;
      if (std::sscanf(line.c_str(), "S %llx %lf%n", &key, &st, &n) != 2 || static_cast<size_t>(n) != line.size() || !fin(st) || !out->count(key)) return bad();
      (*out)[key].start_s = st;
    } else if (line[0] == 'C') {
      unsigned id = 0, pick = 9;
      if (std::sscanf(line.c_str(), "C %llx %u %u%n", &key, &id, &pick, &n) != 3 || static_cast<size_t>(n) != line.size() || pick > 1 || !out->count(key)) return bad();
      Record2& r = (*out)[key];
      if (r.cells.size() < kTable2MaxCells) r.cells[id].pick = static_cast<uint8_t>(pick);
    } else if (line[0] == 'W') {
      unsigned long long id = 0;
      unsigned cnt = 0;
      if (std::sscanf(line.c_str(), "W %llx %llx %u%n", &key, &id, &cnt, &n) != 3 || static_cast<size_t>(n) != line.size() || !out->count(key)) return bad();
      Record2& r = (*out)[key];
      if (r.shapes.size() < kTable2MaxShapes) r.shapes[id] = cnt;
    } else {
      return bad();
    }
  }
  return true;
}

inline Table2 read_table2(const std::string& path, bool r3 = false) {
  Table2 t;
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return t;
  std::string text;
  char buf[4096];
  size_t n;
  while ((n = std::fread(buf, 1, sizeof buf, f)) > 0 && text.size() < (1u << 23)) text.append(buf, n);
  std::fclose(f);
  if (!parse_table2(text, &t, r3)) t.clear();
  return t;
}

inline bool write_table2(const std::string& dir, const std::string& path, const Table2& t, bool r3 = false) {
  if (!r27::make_dirs(dir)) return false;
  const std::string tmp = path + ".tmp." + std::to_string(static_cast<long>(::getpid()));
  FILE* f = std::fopen(tmp.c_str(), "wb");
  if (!f) return false;
  const std::string s = format_table2(t, r3);
  const bool ok = std::fwrite(s.data(), 1, s.size(), f) == s.size();
  if (std::fclose(f) != 0 || !ok || std::rename(tmp.c_str(), path.c_str()) != 0) {
    ::unlink(tmp.c_str());
    return false;
  }
  return true;
}

// The process's wall time so far, from its start as the kernel recorded it (/proc/self/stat field 22, clock ticks since boot) to now on the
// boot clock; < 0 when it cannot be read. `stat`: the file's text (for the test).
inline double process_start_ticks(const std::string& stat) {
  const size_t rp = stat.rfind(')');   // (the command name may hold spaces and parentheses: fields are counted after its last ')')
  if (rp == std::string::npos) return -1;
  const char* s = stat.c_str() + rp + 1;
  for (int field = 3; field <= 22; ++field) {
    while (*s == ' ') ++s;
    if (!*s) return -1;
    if (field == 22) return std::strtod(s, nullptr);
    while (*s && *s != ' ') ++s;
  }
  return -1;
}

}  // namespace vgpu::hostgpu::r28route2

#include "vgpu/host_gpu_r30_router.hpp"   // (round 30 part G, patch 0106: VGPU_HOST_GPU_ROUTE3_ASFIXED)
#include "vgpu/host_gpu_r35_coldroute.hpp"   // (round 35 part A, patch 0145: VGPU_HOST_GPU_COLDROUTE)
