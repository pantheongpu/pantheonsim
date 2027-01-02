// Round 27 part J (patch 0067, docs/route-r27.md): one router that sends each unit of a program's work to the faster route, measured while the program
// runs. No driver and no simulator state here: unit tested on any machine (tests/unit/test_turbo_route_r27.cpp).
//
// The routes. Turbo with a card has three ways to run a launch: the card (patches 0029 to 0064), the CPU host paths (0024 to 0057: host code with the
// simulator's bits for kernels the build knows) and the simulator (interpreter or JIT). Until this round separate rules each decided a piece: the size
// policy (0020) and its early form (0036), the rent-or-buy rules (0050), the libraries' measured rule (0061), and VGPU_HOST_GPU_ALL (0060), which sends
// every launch the card can run to the card and asks the host paths only after the card refused. Measured on the L4 and the A10G (the doc's first table),
// no one of them is best on every program: ALL wins Ollama and the large mini-Ergo rows, today's default wins the small mini-Ergo decodes, and turbo
// without the card wins a few rows outright.
//
// What the router chooses between are those three whole ways of running a program, called policies here: kDefault (today's rules: the size policy, the
// rent rules, host paths before the card), kCard (VGPU_HOST_GPU_ALL: the card first) and kCpu (nothing on the card: the host paths and the simulator,
// and the libraries' products on the host). A policy and not a route per launch, because a launch's cost depends on where its neighbours ran: a kernel
// cheaper on the CPU alone pulls the card's results back before it and pushes its own after it when its neighbours are on the card. Trying one launch on
// the other side pays those copies and never finds the cheaper state; trying a whole policy for a window of the program does. kMix (each key on the
// route of the policy where it measured cheapest) is tried as a fourth policy once the three are measured, and kept only if it measures cheaper.
//
// What is measured. A unit is one launch, or one replay of a CUDA graph (patch 0062: one graph launch on the card, or its nodes one by one). Its cost is
// the wall time from its start to the next unit's start: the push before it, the launch, the host path or the simulator, the pulls a host read makes
// before the next launch, the program's own work in between. A wait for the card's queue (patch 0062 queues launches) is taken out of the unit it falls
// in and shared out over the units it waited for, so a queued launch pays for its own card time and not the launch that happened to come before the
// program's synchronize. Units are keyed by kernel and shape class (log2 of the grid's blocks, the block's threads, log2 of the argument bytes); a policy is
// scored against the incumbent on the keys both have measured, each key weighted by how often it ran lately: the same work, priced both ways.
//
// The windows. A window runs one policy for a while; its first units are not recorded (the copies of a change of side, the card's first load of a
// module), a key's first unit in a window neither. The program starts on the prior (kDefault: today's rules, which already price the card with the
// device's measured rates), explores once it has run `gate_units` units and `gate_s` seconds (a short program keeps today's rules and pays no
// exploration), tries each other policy for one window, keeps the cheapest by more than `margin`, and re-checks the runner-up after a while, the interval
// doubling while the choice holds (drift, warm-up, memory moving between sides). A window that is clearly losing ends early (`abort_ratio` over the
// incumbent's prices for the same units). A program whose keys change (a new phase) is explored again soon.
//
// The route table (host_gpu_r27_route_table.hpp). What a run learned is kept on disk, one record per program, so the next run of the same program starts
// on it: the gate (a model's warm-up and prefill) on the policy whose gate measured cheapest per unit, each pure policy tried for the gate once first,
// and the steady part on the incumbent the last run settled on, with no exploration and re-checks 8x further apart. A cold run (no record) chooses the
// gate's policy from the static-rate prior at the signature's units: kCard when they averaged `prior_unit_s` or more (large kernels), else kDefault.
// The record is advice: a policy is a way of asking the rules, each launch still passes the card's own eligibility checks under it.
//
// Overrides: VGPU_HOST_GPU_ROUTE=0 gives back today's rules; =default|card|cpu fixes one policy; VGPU_HOST_GPU_ALL set either way, VGPU_HOST_GPU_VERIFY
// and exact mode turn the router off (each rule's own switch then decides, as before). VGPU_HOST_GPU_ROUTE_LOG=1 prints the per-key table at exit.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace vgpu::hostgpu::r27 {

enum Policy : uint8_t { kDefault = 0, kCard = 1, kCpu = 2, kMix = 3 };
inline constexpr int kPolicies = 4;
inline const char* policy_name(int p) {
  static const char* const n[] = {"default", "card", "cpu", "mix"};
  return p >= 0 && p < kPolicies ? n[p] : "?";
}

struct Config {
  uint64_t gate_units = 2000;    // units before the first exploration (a model's first forward: its warm-up, and a prefill, run on the prior)
  double gate_s = 2.0;           // ... and then this many seconds of the program's (a program that ends sooner keeps the prior: trying a route costs
                                 // moves of the memory both ways, more than a second of work can win back)
  uint64_t sig_units = 64;       // units whose keys make the program's signature (the route table's record)
  double prior_unit_s = 1e9;     // cold, no record: the gate runs under kCard when the signature's units took this long on average (large kernels, the
                                 // static rates say the card's). Off by default: the switch can only come after the signature, the memory already
                                 // placed in the simulator, and measured on the L4 it lost on every row it fired on (docs/route-r27.md); 25e-3 was tried
  double gate_max_s = 1e9;       // ... or, with fewer units but a sixteenth of them, this many seconds (off: a model's first steps, its weights' init
                                 // among them, can take minutes on the simulator with a hundred units; VGPU_HOST_GPU_ROUTE_GATE_MAX_S for a program of
                                 // graph replays, one unit a step)
  uint32_t settle_units = 24;    // units at a window's start that are not recorded ...
  double settle_s = 0.03;        // ... or until this many seconds have passed (a slow policy's units are long)
  uint32_t window_units = 300;   // recorded units that end a window (with window_min_s and window_cover)
  double window_cover = 0.9;     // ... and the keys it recorded carry this share of the incumbent's recent time (a decode step's every kernel, not its first third)
  double window_min_s = 0.05;
  double window_max_s = 1.5;     // a window ends after this long whatever it has recorded
  uint32_t abort_min = 8;        // recorded units (with prices to compare) before the early end is asked
  double abort_ratio = 1.3;      // a window costing more than this times the incumbent's prices for the same units ends early
  double abort_floor_s = 0.004;  // ... and by more than this many seconds (the noise of a few units)
  double margin = 0.03;          // a challenger replaces the incumbent when cheaper by more than this
  double mix_margin = 0.1;       // a key leaves the mix's base policy only for a route this much cheaper for it
  double min_coverage = 0.5;     // share of the recent weight both sides must have measured
  uint64_t recheck_units = 3000; // units of the incumbent before the runner-up is tried again (doubles while the choice holds, up to recheck_max)
  uint64_t recheck_max = 96000;
  double recheck_s = 4.0;        // ... and at most this many seconds (doubling, up to recheck_max_s)
  double recheck_max_s = 60.0;
  uint32_t phase_span = 256;     // units over which new keys are counted
  double phase_new = 0.5;        // share of new keys in a span that starts a new exploration
  bool mix = true;               // try kMix after the pure policies
  // The exploration budget: what the challengers' windows cost over the incumbent's price for the same number of units stays under this share of the
  // program's time so far (plus budget_floor_s). A window that would go over it ends; a round that has no room left waits for the next re-check. So a
  // short program pays at most a few per cent for what it tries, and a long one can afford a policy with a large first cost (the card's module loads).
  double budget = 0.03;
  double budget_floor_s = 0.005;
  // (round 37 part I, patch 0203, docs/coldrun-r37.md; with route3) What a card window spends on loads that are paid once (one_time) has room of its own, this
  // share of the program's time so far: a window over the budget by its loads alone goes on, unless what it recorded is losing.
  // In seconds the window's own bound holds (window_max_s), however long the program has run; the loads stay in what the exploration has spent.
  double load_budget = 0.10;
  // Round 28 part V (patch 0078, docs/route2-r28.md; VGPU_HOST_GPU_ROUTE2): a window of the CPU side is bounded by what its units are predicted to cost
  // (begin's cpu_pred_s). Off: nothing below changes.
  bool route2 = false;
  double trial_ratio = 3.0;      // a cpu window is skipped when the reference window's units are predicted to cost this many times the incumbent's
  // Round 29 part A (patch 0091, docs/router3-r29.md). route3 (VGPU_HOST_GPU_ROUTE3): a card window needs one move of the memory in the budget's
  // room, not two (a card that wins does not move it back; round 28: Qwen4's cold run never tried the card, 58 GB twice did not fit).
  bool route3 = false;
  // gate_bound (VGPU_HOST_GPU_ROUTE_GATEBOUND, 0067 without ROUTE2): a learned run's gate tried on the CPU side ends once its seconds pass gate_bound_ratio
  // times the cheapest recorded gate's price for the same units plus gate_bound_floor_s; the gate is recorded at what it had cost (dearer), and the
  // run goes on under the cheapest recorded gate. Round 29 part F: 0067's third run (its cpu gate) was 23.9 s against 6.3 on granite.
  bool gate_bound = false;
  double gate_bound_ratio = 1.5;
  double gate_bound_floor_s = 0.25;
  double gate_bound_card_floor_s = 2.0;   // a learned gate on the card (its driver start and module loads come first): this floor at least
                                           // (mini-B on the RTX PRO 6000: the card's gate ran 57-69 s against 6.6 s runs)
  // Round 39 part G (patch 0247, docs/route-r39.md; with route3; VGPU_HOST_GPU_ROUTE_RENT): rent or buy in a first run. Once not being on the card has cost rent_s (the simulator's time, the memory's moves between the sides) and what
  // moving the program's memory to the card is estimated to take, the gate ends early for one window of the card. The window may cost as much over the
  // default as had been spent; a card that does not win puts the run back before its gate, as if nothing had been tried. 0: off.
  double rent_s = 0;
  // Round 39 part G (patch 0254, docs/route-r39.md; with route3; VGPU_HOST_GPU_ROUTE_CARDOPEN): a run past its gate that ends before the card's window was judged records no choice.
  bool card_open = false;
  double card_open_s = 0.25;   // ... unless not being on the card cost it less than this (r39rt::kRentS)
};

// The key of a unit: kernel (or graph) identity and shape class.
inline unsigned log2u(uint64_t v) { return v ? 63u - static_cast<unsigned>(__builtin_clzll(v)) : 0u; }
inline uint64_t mix64(uint64_t x) {
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdull;
  x ^= x >> 33;
  x *= 0xc4ceb9fe1a85ec53ull;
  x ^= x >> 33;
  return x;
}
inline uint64_t launch_key(const void* kernel, uint64_t blocks, uint64_t threads_per_block, uint64_t arg_bytes) {
  const uint64_t shape = (uint64_t{log2u(blocks)} << 40) ^ (threads_per_block << 8) ^ log2u(arg_bytes + 1);
  return mix64(reinterpret_cast<uintptr_t>(kernel) * 0x9e3779b97f4a7c15ull ^ mix64(shape + 1));
}
inline uint64_t graph_key(const void* exec) { return mix64(reinterpret_cast<uintptr_t>(exec) ^ 0x5bd1e9955bd1e995ull) | 1; }

struct KeyStat {
  std::string name;              // for the log (filled by the caller when logging)
  uint64_t n = 0;                // units of this key
  double recent = 0;             // decayed count (the weight in a comparison)
  double sum[kPolicies] = {};    // recorded seconds per policy
  double cnt[kPolicies] = {};    // recorded units per policy
  uint64_t launches[kPolicies] = {};   // units run under each policy
  uint32_t window = ~0u;         // last window the key was seen in
  uint32_t covered = ~0u;        // last window the key was recorded in
  uint32_t ref = ~0u;            // last reference window (the incumbent's, in a round) the key was seen in
  uint8_t mix_route = kDefault;  // its route under kMix
  double pred_cpu = 0;           // (round 28 part V) the caller's prediction of one unit on the CPU side, seconds; 0: none
  bool has(int p) const { return cnt[p] > 0; }
  double mean(int p) const { return cnt[p] > 0 ? sum[p] / cnt[p] : 0; }
};

struct WindowRec {   // (VGPU_HOST_GPU_ROUTE_LOG)
  uint8_t policy;
  char end;          // 'e' enough, 'l' too long, 'a' losing, 'b' over budget, 'd' the incumbent's (until a decision)
  double t0, t1, excess;
  uint32_t units, recorded;
  double loads = 0;  // (round 37 part I: of the excess, seconds of loads that are paid once)
};

struct Pending {   // a unit queued on the card, waiting for its share of the next wait
  KeyStat* k;
  uint8_t slot;
  bool recorded;
};

// What earlier runs of the same program on the same card, driver, simulated profile and build learned (the route table, docs/route-r27.md section
// 4; vgpu/host_gpu_r27_route_table.hpp reads and writes it). Advice only: the router still checks every choice while it runs.
struct Learned {
  double gate_s[kPolicies] = {};   // the gate's seconds (its units from sig_units to gate_units: a model's first forward, a prefill) under each policy
  uint32_t gate_n[kPolicies] = {}; // ... and how many runs measured it
  int steady = -1;                 // the incumbent the last run had settled on
  int prior = -1;                  // the gate's policy the first run's prior chose (from its signature's units)
  uint32_t runs = 0;
};

class Router {
 public:
  explicit Router(Config c = {}, Policy prior = kDefault, int fixed = -1) : c_(c), inc_(prior), cur_(prior), fixed_(fixed) {
    if (fixed_ >= 0) inc_ = cur_ = static_cast<Policy>(fixed_);
    next_check_units_ = c_.recheck_units;
    next_check_s_ = c_.recheck_s;
    for (int p = 0; p < kPolicies; ++p) {
      tried_[p] = p == cur_;
      score_[p] = p == cur_ ? 1.0 : 0.0;
    }
  }

  // A unit begins at `t` seconds (any monotonic clock): the previous unit ends here. `cpu_only`: this unit cannot run on the card (its route is the CPU's
  // whatever the policy; it is still a unit: it is priced, under the policy of its window). Returns the policy this unit runs under.
  // `stable`: the key is the same in every run of the program (a kernel's name and shape class; not a graph's address): part of the signature.
  // `cpu_pred_s` (round 28 part V, with Config::route2): what this unit is predicted to cost on the CPU side (the simulator's static rate for a kernel
  // with no host path, or its measured time), 0 when not known.
  Policy begin(uint64_t key, double t, bool cpu_only = false, bool stable = true, double cpu_pred_s = 0) {
    close(t);
    if (!started_) {
      started_ = true;
      t0_ = t;
      win_t0_ = t;
    }
    ++units_;
    last_t_ = t;
    step(t);
    if (units_ <= c_.sig_units) {
      sig_ = mix64(sig_ ^ (stable ? key : 0x6772617068ull));
      if (units_ == c_.sig_units && on_signature && fixed_ < 0) on_signature(sig_, (t - t0_) / static_cast<double>(c_.sig_units));
    }
    KeyStat& k = table_[key];
    if (c_.route2 && fixed_ < 0) {
      if (cpu_pred_s > 0) k.pred_cpu = cpu_pred_s;
      // (rule_out) A window of a policy ruled out during the last unit ends here, before another unit of it; an incumbent ruled out gives way to
      // today's default for the rest of the run.
      if (ruled_new_) {
        ruled_new_ = false;
        if (ruled_[inc_]) {
          fix(kDefault);
        } else if (phase_ == Phase::Explore && cur_ != inc_ && ruled_[cur_]) {
          ++aborts_;
          end_ = 'r';
          next_window(t);
        }
      }
    }
    if (c_.route2 && fixed_ < 0) {
      // A challenger's window that would run this unit on the CPU side ends before it when the unit is predicted to cost several times the
      // incumbent's price and more than the budget has left: the budget is otherwise only asked after the unit has been paid.
      if (phase_ == Phase::Explore && cur_ != inc_ && k.pred_cpu > 0 && !cpu_only && (cur_ == kCpu || (cur_ == kMix && k.mix_route == kCpu))) {
        const double ref = k.has(inc_) ? k.mean(inc_) : inc_unit_s_;
        if (k.pred_cpu > c_.trial_ratio * ref && spend_ + win_excess_ + (k.pred_cpu - ref) > room(t)) {
          ++aborts_;
          ++pred_skips_;
          lost_[cur_] = true;
          end_ = 'p';
          next_window(t);
        }
      }
    }
    const bool fresh = k.n < 2;
    ++k.n;
    k.recent += 1;
    span_new_ += fresh;
    if (++span_units_ >= c_.phase_span) phase_check();
    Policy route = cur_ == kMix ? static_cast<Policy>(k.mix_route) : cur_;
    if (cpu_only) route = kCpu;
    ++k.launches[route];
    // Recorded: past the window's settling units, not the key's first unit in this window, and in a window that measures (the gate's and the
    // incumbent's windows record too: they are the incumbent's prices).
    const bool first_here = k.window != window_;
    k.window = window_;
    if (first_here) {
      win_seen_ += cover_weight(k);
      win_last_new_ = win_units_;
      if (cur_ == inc_ && phase_ == Phase::Explore) k.ref = window_;
    }
    open_ = &k;
    open_t_ = t;
    open_wait_ = 0;
    open_slot_ = cur_;
    open_rec_ = (win_units_ >= c_.settle_units || t - win_t0_ >= c_.settle_s) && !first_here && fixed_ < 0;
    open_covers_ = false;
    open_cover_ = 0;
    if (open_rec_ && k.covered != window_) {
      k.covered = window_;
      open_covers_ = true;
      if (cur_ == inc_ || k.ref == ref_win_) open_cover_ = cover_weight(k);
      win_cover_ += open_cover_;
    }
    ++win_units_;
    return route;
  }
  // (round 36 part U7, patch 0184, vgpu/host_gpu_r36_launchpath.hpp) The run is fixed on `p` and past its signature: a unit of a key already in the table is begin_known's.
  bool steady_on(Policy p) const { return fixed_ == p && cur_ == p && started_ && units_ >= c_.sig_units && !ruled_new_; }
  // ... begin(), as it is for such a unit (stable, not the CPU's alone, nothing predicted), without the table's lookup. `k`: stat(key)'s.
  KeyStat* stat(uint64_t key) { return &table_[key]; }   // (an unordered_map's value: it stays where it is, and none is erased)
  void begin_known(KeyStat& k, double t) {
    close(t);
    ++units_;
    last_t_ = t;
    const bool fresh = k.n < 2;
    ++k.n;
    k.recent += 1;
    span_new_ += fresh;
    if (++span_units_ >= c_.phase_span) phase_check();
    ++k.launches[cur_];
    const bool first_here = k.window != window_;
    k.window = window_;
    if (first_here) {
      win_seen_ += cover_weight(k);
      win_last_new_ = win_units_;
    }
    open_ = &k;
    open_t_ = t;
    open_wait_ = 0;
    open_slot_ = cur_;
    open_rec_ = false;
    ++win_units_;
  }
  // The unit begun last was queued on the card: it gets its share of the next wait.
  void queued() {
    if (open_) pending_.push_back({open_, open_slot_, open_rec_});
  }
  // (round 36 part Y7, patch 0188, docs/firstmove-r36.md; with Config::route3) The open unit paid a load that is paid once (a module put on the card, the
  // driver's start, a library's load): it is no sample of its policy's price. Its key is recorded, and covers its window, from its next unit on. The
  // seconds still count against the exploration's budget. mini-B: the kernel a card window opened on had its module loaded by its second launch, a
  // recorded one; those 2.7 ms ended the window as losing, and the program stayed off the card for the whole run.
  // `s`: the load's seconds (round 37 part I, patch 0203: they have room of their own, over_by_loads).
  void one_time(double s = 0) {
    if (!c_.route3 || !open_) return;
    if (open_slot_ == cur_ && cur_ != inc_) win_load_ += std::max(0.0, s);
    if (!open_rec_) return;
    ++unsampled_;
    open_rec_ = false;
    if (open_covers_) {
      win_cover_ -= open_cover_;
      open_->covered = ~0u;
      open_covers_ = false;
    }
    if (!pending_.empty() && pending_.back().k == open_) pending_.back().recorded = false;
  }
  uint64_t unsampled() const { return unsampled_; }
  uint64_t load_windows() const { return load_windows_; }   // (round 37 part I: windows that went on past the budget because of their loads)
  // A wait for the card's queue took `s` seconds inside the open unit: taken out of it and shared out over the queued units.
  void wait(double s) {
    if (pending_.empty() || s <= 0) return;
    open_wait_ += s;
    const double share = s / static_cast<double>(pending_.size());
    for (const Pending& p : pending_) {
      if (p.recorded) {
        p.k->sum[p.slot] += share;
        if (p.slot == cur_ && win_rec_) win_cost_ += share;   // (an early end sees it)
      }
      if (p.slot != inc_) (p.slot == cur_ ? win_excess_ : spend_) += share;   // (a challenger's wait is the challenger's spend)
    }
    pending_.clear();
  }
  // The run ends: the open unit closes.
  void finish(double t) { close(t); }

  // Round 28 part V: from here on the run stays on `p` (the route table's plan for a program found late, or a trial that ended early): no
  // exploration, nothing recorded.
  void fix(Policy p) {
    fixed_ = p;
    inc_ = cur_ = p;
    plan_.clear();
    phase_ = Phase::Exploit;
  }
  bool is_fixed() const { return fixed_ >= 0; }
  // (round 36 part L5, patch 0176) A fixed run goes on as one that was not: on `p`, before its gate (a gate long past waits gate_s from here).
  void unfix(Policy p) {
    if (fixed_ < 0) return;
    fixed_ = -1;
    inc_ = p;
    phase_ = Phase::Gate;
    rent_done_ = true;   // (round 39 part G: the card has just been left)
    gate_t_ = last_t_;
    set(p, last_t_);
  }
  // Round 28 part V: `p` is not to be explored in this run (the card when turbo refuses one of the program's kernels: every launch of it under the
  // card policy pulls the whole memory back and pushes it again). Its open window ends at the next unit, no window of it is planned.
  void rule_out(Policy p) {
    if (!c_.route2 || ruled_[p]) return;
    ruled_[p] = ruled_new_ = true;
    tried_[p] = lost_[p] = true;
  }
  // (round 38 part T, patch 0230) What a record ruled out is open again: the record was another workload's.
  void unrule() {
    ruled_new_ = false;
    for (int p = 0; p < kPolicies; ++p)
      if (ruled_[p]) ruled_[p] = tried_[p] = lost_[p] = false;
  }
  bool past_gate() const { return phase_ != Phase::Gate; }
  // (round 39 part G, patch 0247) What the run is on is its choice: past its gate, and with the early window on, past its exploration too. (A run that ended inside a
  // window left the policy it started with in the record, and the next run was that policy's from start to end: JACOBI1D, LU.)
  bool settled() const { return card_open() ? false : c_.rent_s > 0 ? phase_ == Phase::Exploit || exploit_from_ > 0 : past_gate(); }   // (a later look at the others does not unsettle it)
  // (round 39 part G, patch 0254) The run is past its gate and has not judged the card: no window of it was finished, or the round it was in was not decided and what it
  // measured does not say the card is the dearer. What such a run was on is no choice for the next one, which tries the card. (Refused kernels: as before. So is a run whose launches were the card's anyway: trying the card first gains
  // nothing there, and put off the day a program of large launches settled by a run or two.)
  bool card_open() const {
    if (!c_.card_open || !c_.route3 || fixed_ >= 0 || !past_gate() || inc_ == kCard || ruled_[kCard] || paid_s_ < c_.card_open_s) return false;
    if (!tried_[kCard]) return true;
    if (exploit_from_ > 0) return false;   // (a round was decided, and the card lost it)
    return relative(kCard, inc_, nullptr) < 1;   // (0: no unit ran on both)
  }
  // The early window did not say the card loses: it won, or the program ended inside it. The next run tries the card first.
  bool rent_open() const { return rent_said_.acted && (rent_said_.won || renting_); }
  // (round 39 part G, patch 0247) Seconds a launch cost for not being the card's: the simulator's, and the moves of the memory it caused.
  void note_sim(double s) { paid_s_ += std::max(0.0, s); }
  // The next unit opens the early card window.
  bool rent_due() {
    if (c_.rent_s <= 0 || paid_s_ < std::max(c_.rent_s, rent_next_s_) || !c_.route3 || rent_done_ || fixed_ >= 0 || phase_ != Phase::Gate || has_learned_ || trial_ || !started_ ||
        inc_ != kDefault || cur_ != kDefault || ruled_[kCard])
      return false;
    const double need = c_.rent_s + (move_estimate ? move_estimate(kCard) : 0);
    if (paid_s_ >= need) return true;
    rent_next_s_ = need;   // (not asked again before: the estimate walks the program's allocations)
    return false;
  }
  struct RentSaid { bool acted = false, won = false; uint64_t unit = 0; double t = 0, paid_s = 0, excess_s = 0; char end = '-'; };
  const RentSaid& rent_said() const { return rent_said_; }
  bool gate_cut() const { return gate_cut_; }   // (round 29 part A, gate_bound: this run's cpu gate was ended)
  uint64_t predicted_skips() const { return pred_skips_; }
  // The reference window's units at the CPU side's predicted prices over the same units at the incumbent's: 0 when nothing is predicted.
  double predicted_cpu_ratio() const {
    double a = 0, b = 0;
    bool any = false;
    for (const auto& [key, k] : table_) {
      if (k.ref != ref_win_ || !k.has(inc_)) continue;
      const double m = k.mean(inc_);
      any = any || k.pred_cpu > 0;
      a += k.recent * (k.pred_cpu > 0 ? k.pred_cpu : m);
      b += k.recent * m;
    }
    return any && b > 0 ? a / b : 0;
  }

  // Seconds a window of policy `to` would spend moving memory before its first unit (the runtime's estimate from what lives on the card only);
  // unset: no estimate.
  std::function<double(int to)> move_estimate;

  // The program's signature is ready (after sig_units units): `sig`, and the mean seconds of those units. The runtime looks the record up and calls learn.
  std::function<void(uint64_t sig, double unit_s)> on_signature;
  // A record of earlier runs (has: there is one). The gate's policy: the cheaper of those measured (by the margin); one not yet measured, kDefault and
  // kCard, is tried once (a run of its own: no other way to price a whole first forward); no record: the prior (prior_unit_s).
  // unit_s < 0: before the first unit (the program's record found by its command line, docs/route-r27.md section 4); without a record the prior then
  // waits for the signature's units.
  void learn(bool has, const Learned& l, double unit_s) {
    if (fixed_ >= 0 || phase_ != Phase::Gate || learned_gate_) return;
    if (!has && unit_s < 0) return;
    has_learned_ = has;
    learned_ = l;
    // A gate's price counts only when its policy ran from the program's start (a record read before the first allocation); a cold run's prior switches
    // after the signature's units, its memory already placed, so it is not stored, but its choice is: the next run takes it from the start.
    Policy g = unit_s >= c_.prior_unit_s ? kCard : kDefault;
    if (has) {
      // Each of the three pure policies once (the prior's first, from the start), then the cheapest (kDefault unless another is cheaper by the margin).
      bool any = false, all = true;
      for (int p : {kDefault, kCard, kCpu}) {
        any = any || l.gate_n[p] > 0;
        all = all && l.gate_n[p] > 0;
      }
      if (!any) {
        g = l.prior == kCard ? kCard : kDefault;
        trial_ = l.steady < 0;   // (no steady policy learned: the run stays on the trial's policy to its end, priced whole)
      } else if (!all) {
        for (int p : {kDefault, kCard, kCpu})
          if (l.gate_n[p] == 0) {
            g = static_cast<Policy>(p);
            break;
          }
        trial_ = l.steady < 0;   // (no steady policy learned: the run stays on the trial's policy to its end, priced whole)
      } else {
        g = kDefault;
        for (int p : {kCard, kCpu})
          if (l.gate_s[p] < l.gate_s[g] * (1 - c_.margin)) g = static_cast<Policy>(p);
      }
    } else {
      cold_prior_ = g;
    }
    // (kDefault: what ran before the switch too; a record found only at the signature, a server's model known late, prices its gates as every run of
    // that program pays them, switched at the same unit)
    gate_from_init_ = has || units_ == 0 || g == kDefault;
    gate_policy_ = g;
    sig_unit_s_ = std::max(0.0, unit_s);
    gate_from_ = units_;
    gate_from_t_ = last_t_;
    cur_ = g;
    learned_gate_ = true;
    if (units_ == 0) gate_from_ = c_.sig_units;   // (the gate's price is taken from the same unit in every run)
  }
  // Something worth keeping changed (the gate measured, a decision made): the runtime writes the record (take_dirty clears it).
  bool take_dirty() {
    const bool d = dirty_;
    dirty_ = false;
    return d;
  }
  // The record this run would leave: `base` merged with what it measured.
  Learned record() const {
    Learned l = learned_;
    if (cold_prior_ >= 0) l.prior = cold_prior_;
    const double gs = gate_seconds();
    if (gs > 0 && gate_from_init_) {
      const int g = gate_policy_;
      l.gate_s[g] = l.gate_n[g] ? 0.5 * l.gate_s[g] + 0.5 * gs : gs;
      ++l.gate_n[g];
    }
    if (phase_ != Phase::Gate) l.steady = inc_ == kMix ? mix_base_ : inc_;   // (a mix's routes are this run's prices: the next run starts on its base)
    l.runs = learned_.runs + 1;
    return l;
  }
  bool has_learned() const { return has_learned_; }
  int gate_policy() const { return gate_policy_; }
  // The run's price under its gate's policy: seconds per unit from the signature's units to the last unit, when the whole run stayed on that policy
  // (a policy dearer in a prefill and cheaper in the decode after it is priced by both, as the program runs them). A run that explored or switched to
  // a learned steady policy is not priced.
  // A program that learned a steady policy (its runs go past the gate and switch to it) prices the gate alone, to the gate's end, as before.
  double gate_seconds() const {
    if (learned_gate_ && gate_done_s_ > 0 && (learned_.steady >= 0 || phase_ != Phase::Gate))
      return gate_pure_ ? gate_done_s_ / static_cast<double>(c_.gate_units - gate_from_) : 0;
    if (!learned_gate_ || !pure_ || units_ < gate_from_ + c_.sig_units || last_t_ <= gate_from_t_) return 0;
    return (last_t_ - gate_from_t_) / static_cast<double>(units_ - gate_from_);
  }
  double signature_unit_s() const { return sig_unit_s_; }

  Policy policy() const { return cur_; }
  // The policy whose rules the work between units follows (the library products, the card operations): under kMix the pure policy the mix was made
  // from, so that a mix of launches does not also move every product from side to side.
  Policy base() const { return cur_ == kMix ? mix_base_ : cur_; }
  Policy incumbent() const { return inc_; }
  double incumbent_unit_s() const { return inc_unit_s_; }   // (round 34 part V, patch 0142: the incumbent's running price of a unit, 0 unknown)
  bool exploring() const { return cur_ != inc_; }
  // (round 36 part L, patch 0161) The CPU side's window as a challenger is open, or is the next one of the round.
  bool cpu_due() const {
    if (fixed_ >= 0 || phase_ != Phase::Explore || inc_ == kCpu || ruled_[kCpu]) return false;
    return cur_ == kCpu || (!plan_.empty() && plan_.front() == kCpu);
  }
  uint64_t units() const { return units_; }
  uint32_t windows() const { return window_; }
  uint64_t switches() const { return switches_; }
  uint64_t aborts() const { return aborts_; }
  uint64_t explored_units() const { return explored_units_; }
  double spent() const { return spend_; }
  uint64_t postponed() const { return postponed_; }
  const std::vector<WindowRec>& windows_log() const { return log_; }
  double score(int p) const { return score_[p]; }
  bool tried(int p) const { return tried_[p]; }
  const std::unordered_map<uint64_t, KeyStat>& table() const { return table_; }
  KeyStat* find(uint64_t key) {
    auto it = table_.find(key);
    return it == table_.end() ? nullptr : &it->second;
  }
  const Config& config() const { return c_; }

  // The cost of policy `p` against policy `q` over the keys both measured, weighted by the recent counts: sum w * mean_p / sum w * mean_q. `coverage`:
  // the share of the recent weight in those keys. 0 when nothing to compare.
  double relative(int p, int q, double* coverage = nullptr) const {
    double a = 0, b = 0, w_both = 0, w_all = 0;
    for (const auto& [key, k] : table_) {
      w_all += k.recent;
      if (!k.has(p) || !k.has(q)) continue;
      a += k.recent * k.mean(p);
      b += k.recent * k.mean(q);
      w_both += k.recent;
    }
    if (coverage) *coverage = w_all > 0 ? w_both / w_all : 0;
    return b > 0 ? a / b : 0;
  }

 private:
  void close(double t) {
    if (!open_) return;
    const double cost = std::max(0.0, t - open_t_ - open_wait_);
    if (fixed_ < 0) {
      if (open_slot_ == inc_) inc_unit_s_ = inc_unit_s_ > 0 ? 0.98 * inc_unit_s_ + 0.02 * cost : cost;   // (the incumbent's price of a unit)
      else {
        win_excess_ += cost - inc_unit_s_;
        win_top_ = std::max(win_top_, cost - inc_unit_s_);
      }
    }
    if (open_rec_) {
      open_->sum[open_slot_] += cost;
      open_->cnt[open_slot_] += 1;
      if (open_slot_ == cur_) {
        ++win_recorded_;
        if (cur_ != inc_ && open_->has(inc_)) {   // (the early end: the same units at the incumbent's prices)
          win_rec_ = true;
          win_cost_ += cost;
          win_ref_ += open_->mean(inc_);
          ++win_cmp_;
          if (cost - open_->mean(inc_) > win_worst_ - win_worst_ref_) win_worst_ = cost, win_worst_ref_ = open_->mean(inc_);
        }
      }
    }
    if (cur_ != inc_ && phase_ != Phase::Gate) ++explored_units_;
    open_ = nullptr;
  }

  // The window state machine, before the unit at `t`.
  void step(double t) {
    if (fixed_ >= 0) return;
    const double win_s = t - win_t0_;
    if (rent_due()) {   // (round 39 part G)
      rent_done_ = renting_ = true;
      rent_said_ = {true, false, units_, t - t0_, paid_s_, 0, '-'};
      phase_ = Phase::Explore;
      plan_.clear();
      set(kCard, t);
      return;
    }
    if (phase_ == Phase::Gate) {
      if (units_ == c_.gate_units) gate_t_ = t;
      if (units_ == gate_from_ && gate_from_ > 0) gate_from_t_ = t;
      if (units_ == c_.gate_units && learned_gate_) {   // (the gate's own price, for the next run)
        gate_done_s_ = t - gate_from_t_;
        gate_pure_ = pure_;
        dirty_ = true;
      }
      if (c_.gate_bound && gate_bounded(t)) return;
      if (trial_) return;   // (a trial run: one pure policy from start to end, priced whole)
      if ((units_ >= c_.gate_units && t - gate_t_ >= c_.gate_s) || (units_ < c_.gate_units && units_ >= c_.gate_units / 16 && t - t0_ >= c_.gate_max_s)) {
        if (has_learned_ && learned_.steady >= 0 && learned_.steady < kPolicies) {
          // A record: the last run's choice from here, no exploration; re-checked now and then (recheck intervals 8x longer).
          inc_ = static_cast<Policy>(learned_.steady);
          tried_[inc_] = true;
          score_[inc_] = 1.0;
          if (inc_ == kMix) derive_mix();
          phase_ = Phase::Exploit;
          set(inc_, t);
          exploit_from_ = units_;
          exploit_t_ = t;
          next_check_units_ = std::min(c_.recheck_units * 8, c_.recheck_max);
          next_check_s_ = std::min(c_.recheck_s * 8, c_.recheck_max_s);
          dirty_ = true;
          return;
        }
        phase_ = Phase::Explore;
        if (cur_ != inc_) set(inc_, t);   // (the gate ran under the card: the rounds start from the prior)
        plan_round();
        next_window(t);
      }
      return;
    }
    if (phase_ == Phase::Exploit) {
      const bool room_again = waiting_room_ && spend_ < 0.5 * room(t) && move_need_ <= room(t);   // (a round put off for the budget: as soon as there is room)
      if (room_again || units_ - exploit_from_ >= next_check_units_ || (t - exploit_t_ >= next_check_s_ && units_ - exploit_from_ >= c_.settle_units * 4u) || phase_due_) {
        waiting_room_ = false;
        move_need_ = 0;
        phase_due_ = false;
        phase_ = Phase::Explore;
        plan_round();
        next_window(t);
      }
      return;
    }
    // Explore: the window of a challenger ends when it has recorded enough, when it is too long, or early when it is clearly losing.
    // Covered: a reference window, when its keys are recorded and no new key came in its second half (a whole step seen, twice); a challenger, when
    // it has recorded the keys of the reference window before it (the same step, not the cheap first third of it).
    const bool covered = cur_ == inc_ ? win_cover_ >= c_.window_cover * win_seen_ && win_units_ >= 2 * win_last_new_
                                      : win_cover_ >= c_.window_cover * ref_total_;
    const bool enough = win_recorded_ >= c_.window_units && win_s >= c_.window_min_s && covered;
    const bool too_long = win_s >= c_.window_max_s;
    // (round 36 part Y7: losing without its one dearest unit too; one slow unit of the first few is a first use, not the policy's price)
    const double worst = c_.route3 ? win_worst_ : 0, worst_ref = c_.route3 ? win_worst_ref_ : 0, lose_cost = win_cost_ - worst, lose_ref = win_ref_ - worst_ref;
    const bool losing = win_cmp_ >= c_.abort_min && lose_cost > c_.abort_ratio * lose_ref && lose_cost - lose_ref > c_.abort_floor_s;
    if (cur_ == inc_) {   // (the reference window)
      if ((win_recorded_ >= c_.window_units && win_s >= c_.window_min_s && covered) || win_s >= c_.window_max_s) {
        end_ = 'r';
        ref_win_ = window_;
        next_window(t);
      }
      return;
    }
    const bool broke = renting_ ? win_excess_ > rent_said_.paid_s : spend_ + win_excess_ > room(t) && !over_by_loads(t);   // (round 39 part G: the rent's own bound)
    if (enough || too_long || losing || broke) {
      if (losing || broke) {
        ++aborts_;
        if (losing || win_cmp_ < c_.abort_min || win_cost_ > win_ref_) lost_[cur_] = true;
      }
      end_ = losing ? 'a' : broke ? 'b' : enough ? 'e' : 'l';
      next_window(t);
    }
  }
  double room(double t) const { return c_.budget * (t - t0_) + c_.budget_floor_s; }
  // (round 37 part I, patch 0203, docs/coldrun-r37.md) The card window's seconds are over the budget only by its loads, and those fit their own room. (A card
  // that is clearly dearer ends the window as losing, as before.) mini-B's first run on the RTX PRO 6000: the window opened 18 s into the run, the card's 44 modules took 0.85 s to
  // load and the budget had 0.6; the window ended with 1 to 108 units recorded, and whether those covered enough of a decode step to compare was chance.
  bool over_by_loads(double t) {
    if (!c_.route3 || cur_ != kCard || win_load_ <= 0) return false;
    if (spend_ + win_excess_ - win_load_ > room(t) || win_load_ > c_.load_budget * (t - t0_)) return false;
    if (load_window_ != window_) {
      load_window_ = window_;
      ++load_windows_;
    }
    return true;
  }

  // (gate_bound) The learned gate on the CPU side, behind the cheapest recorded gate: ended here. True: the gate now runs under that gate's policy.
  bool gate_bounded(double t) {
    const Policy g = gate_policy_;
    if (!learned_gate_ || !has_learned_ || gate_cut_ || (g != kCpu && g != kCard) || cur_ != g || units_ <= gate_from_ || units_ >= c_.gate_units) return false;
    double best = 0;
    int bp = -1;
    for (int p : {kDefault, kCard, kCpu})
      if (p != g && learned_.gate_n[p] > 0 && learned_.gate_s[p] > 0 && (bp < 0 || learned_.gate_s[p] < best)) {
        best = learned_.gate_s[p];
        bp = p;
      }
    if (bp < 0) return false;
    const double from_t = gate_from_ > 0 && gate_from_t_ > 0 ? gate_from_t_ : t0_;
    const uint64_t u = units_ - gate_from_;
    const double spent = t - from_t;
    const double floor = g == kCard ? std::max(c_.gate_bound_floor_s, c_.gate_bound_card_floor_s) : c_.gate_bound_floor_s;
    if (spent <= c_.gate_bound_ratio * best * static_cast<double>(u) + floor) return false;
    gate_cut_ = true;
    learned_.gate_s[g] = std::max(spent / static_cast<double>(u), c_.gate_bound_ratio * best);   // (a lower bound of its price, dearer than the best)
    learned_.gate_n[g] = std::max<uint32_t>(learned_.gate_n[g], 1);
    gate_from_init_ = false;   // (record() keeps the price set here, not this run's mixed gate)
    gate_policy_ = static_cast<Policy>(bp);
    set(static_cast<Policy>(bp), t);
    pure_ = false;
    dirty_ = true;
    return true;
  }

  // The challengers of one exploration round: every policy never tried, else the runner-up (the cheapest of the others by the last scores).
  void plan_round() {
    plan_.clear();
    // (the CPU first: trying it costs a pull of what the card holds and nothing else; the card's first window pays its module loads and may spend the
    // budget on its own)
    for (int p : {kCpu, kCard, kDefault})
      if (p != inc_ && !tried_[p]) plan_.push_back(static_cast<Policy>(p));
    if (plan_.empty()) {
      int best = -1;
      for (int p : {kDefault, kCard, kCpu})
        if (p != inc_ && (best < 0 || rank(p) < rank(best))) best = p;
      // (the mix first: it is the router's product, each key on its cheapest route; the runner-up after it)
      if (c_.mix && mix_differs() && !(tried_[kMix] && lost_[kMix] && rechecks_ % 4 != 3)) plan_.push_back(kMix);
      if (best >= 0) plan_.push_back(static_cast<Policy>(best));
    }
    // A reference window of the incumbent first, its prices measured afresh: the challengers are compared with the program as it runs now, not with
    // its warm-up (the first forward of a model is the gate's window, and costs several times a later step per unit).
    // And one after them (A-B-A): the incumbent's prices that decide are its latest, measured after the challengers, so a program that changed its
    // phase during the round (a prefill's reference, a decode's challenger) is not read as a challenger that is cheaper.
    if (!plan_.empty()) {
      plan_.insert(plan_.begin(), inc_);
      plan_.push_back(inc_);
    }
    ++rechecks_;
  }
  double rank(int p) const { return tried_[p] ? (score_[p] > 0 ? score_[p] : 1e9) : -1; }

  // (round 39 part G) The early card window ends: the card stays when it was cheaper on the units both ran, or, with too few of those, when the window as a
  // whole cost less than the default's units. Otherwise the run is before its gate again.
  void rent_end(double t) {
    renting_ = false;
    double cov = 0;
    const double rel = relative(kCard, inc_, &cov);
    const bool win = !ruled_[kCard] && end_ != 'a' && end_ != 'b' && end_ != 'r' && (rel > 0 && cov >= c_.min_coverage ? rel < 1 - c_.margin : win_excess_ < 0);
    rent_said_.won = win;
    rent_said_.excess_s = win_excess_;
    rent_said_.end = end_;
    note_window(t);
    if (!win) {
      if (!ruled_[kCard]) tried_[kCard] = lost_[kCard] = false;
      phase_ = Phase::Gate;
      if (units_ >= c_.gate_units) gate_t_ = t;
      set(inc_, t);
      return;
    }
    tried_[kCard] = true;
    lost_[kCard] = false;
    score_[inc_] = rel > 0 ? 1.0 / rel : 0;
    score_[kCard] = 1.0;
    inc_ = kCard;
    ++switches_;
    dirty_ = true;
    phase_ = Phase::Exploit;
    set(inc_, t);
    exploit_from_ = units_;
    exploit_t_ = t;
    decay();
  }

  void next_window(double t) {
    if (renting_) return rent_end(t);
    // The window that ends: its policy is now measured.
    if (cur_ != inc_) {
      // (a window the budget ended before it recorded anything to compare, typically the card's first units paying its module loads, which are not
      // paid again: tried again once the budget has room)
      const bool cut = end_ == 'b' && win_recorded_ < c_.abort_min && win_top_ >= 0.5 * win_excess_;   // (one unit paid most of it)
      if (cut && cuts_[cur_]++ < 3) waiting_room_ = true;
      else tried_[cur_] = true;
      spend_ = std::max(0.0, spend_ + win_excess_);
    }
    note_window(t);
    // A challenger starts only with half the budget's room left (the rest is its window's).
    if (!plan_.empty() && spend_ > 0.5 * room(t)) {
      bool untried = false;
      for (Policy p : plan_) untried = untried || (p != inc_ && !tried_[p]);
      plan_.clear();
      if (cur_ != inc_) plan_.push_back(inc_);   // (a challenger has run: the incumbent's window after it still comes)
      ++postponed_;
      waiting_room_ = untried;
    }
    // (round 28 part V) A cpu window whose units are predicted to cost trial_ratio times the incumbent's is not run: it is marked tried and lost.
    while (c_.route2 && !plan_.empty() && plan_.front() != inc_ && ruled_[plan_.front()]) plan_.erase(plan_.begin());
    while (c_.route2 && !plan_.empty() && plan_.front() == kCpu && inc_ != kCpu) {
      const double ratio = predicted_cpu_ratio();
      if (ratio <= c_.trial_ratio) break;
      tried_[kCpu] = true;
      lost_[kCpu] = true;
      ++pred_skips_;
      plan_.erase(plan_.begin());
    }
    // A challenger that would move the memory (the card's only copies pulled back for the simulator, then pushed again on the way back) starts only
    // when the move's estimate, twice, fits the budget's room: one unit of it can cost seconds (a large model's weights), more than the round.
    while (!plan_.empty() && plan_.front() != inc_ && move_estimate) {
      const double move = (c_.route3 && plan_.front() == kCard ? 1 : 2) * move_estimate(plan_.front() == kMix ? kCpu : plan_.front());   // (a mix: as if every key left the card)
      if (spend_ + move <= room(t)) break;
      move_need_ = std::max(move_need_, spend_ + move);
      waiting_room_ = waiting_room_ || !tried_[plan_.front()];
      ++postponed_;
      plan_.erase(plan_.begin());
    }
    if (plan_.size() == 1 && plan_.front() == inc_ && cur_ == inc_) plan_.clear();   // (only the reference window left: nothing to compare)
    if (!plan_.empty()) {
      set(plan_.front(), t);
      plan_.erase(plan_.begin());
      if (cur_ == kMix) derive_mix();
      return;
    }
    decide(t);
  }

  void decide(double t) {
    int best = inc_;
    double best_rel = 1.0;
    for (int p = 0; p < kPolicies; ++p) {
      if (p == inc_ || !tried_[p]) continue;
      double cov = 0;
      const double rel = relative(p, inc_, &cov);
      score_[p] = rel > 0 && cov >= c_.min_coverage ? rel : 0;
      if (score_[p] > 0 && score_[p] < best_rel * (1 - c_.margin)) {
        best = p;
        best_rel = score_[p];
      }
    }
    if (best != inc_) {
      // Scores are against the incumbent: re-base them on the new one.
      for (int p = 0; p < kPolicies; ++p)
        if (p != best && score_[p] > 0) score_[p] /= best_rel;
      score_[inc_] = 1.0 / best_rel;
      score_[best] = 1.0;
      inc_ = static_cast<Policy>(best);
      ++switches_;
      next_check_units_ = c_.recheck_units;
      next_check_s_ = c_.recheck_s;
    } else {
      next_check_units_ = std::min(next_check_units_ * 2, c_.recheck_max);
      next_check_s_ = std::min(next_check_s_ * 2, c_.recheck_max_s);
    }
    lost_[inc_] = false;
    dirty_ = true;
    phase_ = Phase::Exploit;
    set(inc_, t);
    exploit_from_ = units_;
    exploit_t_ = t;
    decay();
  }

  void note_window(double t) {
    if (log_.size() < 400) log_.push_back({static_cast<uint8_t>(cur_), end_, win_t0_, t, cur_ == inc_ ? 0.0 : win_excess_, win_units_, win_recorded_, win_load_});
    end_ = 'd';
  }
  void set(Policy p, double t) {
    if (learned_gate_ && p != gate_policy_) pure_ = false;
    cur_ = p;
    win_excess_ = 0;
    win_top_ = 0;
    win_load_ = 0;
    win_cover_ = 0;
    win_seen_ = 0;
    win_last_new_ = 0;
    ref_total_ = 0;
    if (p != inc_)
      for (const auto& [key, k] : table_)
        if (k.ref == ref_win_) ref_total_ += cover_weight(k);
    if (phase_ == Phase::Explore && p != kMix)   // (a window of an exploration round measures its policy's prices afresh: the old ones fade to a tenth)
      for (auto& [key, k] : table_) {
        k.sum[p] *= 0.1;
        k.cnt[p] *= 0.1;
      }
    ++window_;
    win_t0_ = t;
    win_units_ = 0;
    win_recorded_ = 0;
    win_cost_ = win_ref_ = 0;
    win_worst_ = win_worst_ref_ = 0;
    win_cmp_ = 0;
    win_rec_ = false;
  }

  // A key's share of the incumbent's time (its recent count at the incumbent's price; a key without one counts at the average): a window covers
  // the program when the keys it recorded carry window_cover of the keys it saw (each key is recorded from its second unit in a window, so a
  // covered window has seen every kernel of a decode step twice, with the products between them, not the cheap first part of a step).
  double cover_weight(const KeyStat& k) const {
    const double price = k.has(inc_) ? k.mean(inc_) : inc_unit_s_;
    return k.recent * price;
  }

  // kMix: each key on the pure policy where it measured cheapest (keys with one price keep the incumbent's route).
  bool mix_differs() const {
    for (const auto& [key, k] : table_)
      if (best_route(k) != inc_ && k.recent >= 1) return true;
    return false;
  }
  // A key leaves the base policy only for a route that is clearly cheaper for it (mix_margin), never for the card when the base is not the card (one
  // key on the card makes the next simulated key pull its output: a cost the key's own price does not show), and not again once a mix window
  // measured it dearer than its base (the cross-key costs land there).
  uint8_t best_route(const KeyStat& k) const {
    const int base = inc_ == kMix ? mix_base_ : inc_;
    int best = base;
    if (!k.has(base)) return static_cast<uint8_t>(base);
    const double m0 = k.mean(base);
    if (k.has(kMix) && k.mix_route != base && k.mean(kMix) > m0) return static_cast<uint8_t>(base);
    double m = m0 * (1 - c_.mix_margin);
    for (int p : {kDefault, kCard, kCpu}) {
      if (p == base || (p == kCard && base != kCard)) continue;
      if (k.has(p) && k.mean(p) < m) {
        best = p;
        m = k.mean(p);
      }
    }
    return static_cast<uint8_t>(best);
  }
  void derive_mix() {
    mix_base_ = inc_ == kMix ? mix_base_ : inc_;
    for (auto& [key, k] : table_) k.mix_route = best_route(k);
  }

  // The weights and the prices decay once per decision, so the comparison follows what the program runs now (a warm-up's prices fade).
  void decay() {
    for (auto& [key, k] : table_) {
      k.recent *= 0.5;
      for (int p = 0; p < kPolicies; ++p) {
        k.sum[p] *= 0.5;
        k.cnt[p] *= 0.5;
      }
    }
  }

  void phase_check() {
    if (phase_ == Phase::Exploit && span_new_ >= c_.phase_new * span_units_) phase_due_ = true;
    span_new_ = 0;
    span_units_ = 0;
  }

  enum class Phase : uint8_t { Gate, Explore, Exploit };
  Config c_;
  Policy inc_, cur_;
  int fixed_;
  Phase phase_ = Phase::Gate;
  std::unordered_map<uint64_t, KeyStat> table_;
  std::vector<Pending> pending_;
  std::vector<Policy> plan_;
  KeyStat* open_ = nullptr;
  double open_t_ = 0, open_wait_ = 0;
  uint8_t open_slot_ = 0;
  bool open_rec_ = false;
  bool open_covers_ = false;                         // (round 36 part Y7: the open unit covers its key in this window, with this weight)
  double open_cover_ = 0, win_worst_ = 0, win_worst_ref_ = 0;   // (and the window's compared unit that lost the most, its price and the incumbent's)
  uint64_t unsampled_ = 0;
  double win_load_ = 0;                              // (round 37 part I: this challenger's window's loads, seconds)
  uint64_t load_windows_ = 0;
  uint32_t load_window_ = ~0u;
  bool started_ = false;
  double t0_ = 0, win_t0_ = 0, exploit_t_ = 0;
  uint64_t units_ = 0, exploit_from_ = 0, explored_units_ = 0, switches_ = 0, aborts_ = 0, rechecks_ = 0;
  uint64_t next_check_units_ = 0;
  double next_check_s_ = 0;
  uint32_t window_ = 0, win_units_ = 0, win_recorded_ = 0, win_cmp_ = 0, span_units_ = 0, span_new_ = 0;
  double win_cover_ = 0, win_seen_ = 0, gate_t_ = 0, win_top_ = 0, move_need_ = 0, ref_total_ = 0;
  uint64_t sig_ = 0x9e3779b97f4a7c15ull, gate_from_ = 0;
  double last_t_ = 0, gate_from_t_ = 0, gate_done_s_ = 0, sig_unit_s_ = 0;
  Learned learned_;
  bool has_learned_ = false, learned_gate_ = false, dirty_ = false, gate_from_init_ = false, pure_ = true, trial_ = false, gate_pure_ = false;
  int cold_prior_ = -1;
  Policy gate_policy_ = kDefault;
  uint64_t win_last_new_ = 0;
  uint32_t ref_win_ = ~0u;
  double win_cost_ = 0, win_ref_ = 0, win_excess_ = 0, spend_ = 0, inc_unit_s_ = 0;
  Policy mix_base_ = kDefault;
  uint64_t postponed_ = 0, pred_skips_ = 0;
  bool waiting_room_ = false;
  uint8_t cuts_[kPolicies] = {};
  char end_ = 'd';
  std::vector<WindowRec> log_;
  bool win_rec_ = false, phase_due_ = false;
  bool tried_[kPolicies] = {}, lost_[kPolicies] = {};
  bool ruled_[kPolicies] = {}, ruled_new_ = false;   // (round 28 part V, rule_out)
  bool gate_cut_ = false;                            // (round 29 part A, gate_bound)
  double paid_s_ = 0, rent_next_s_ = 0;               // (round 39 part G)
  bool renting_ = false, rent_done_ = false;
  RentSaid rent_said_;
  double score_[kPolicies] = {};
};

// The cuBLAS / cuBLASLt calls under the card-first admission (VGPU_HOST_GPU_ALL, or the router's kCard) while the card holds memory the simulator does not:
// they step aside from patch 0061's library call, which first pulled the whole live memory back (its reset_for_simulator), for 0060's held product. Never
// with the card-first admission off: today's default is unchanged.
inline bool held_product_first(bool all_on, bool dead, int64_t card_resident) { return all_on && !dead && card_resident > 0; }

// VGPU_HOST_GPU_ROUTE: unset or "1": the router; "0": off (today's rules); "default", "card", "cpu": that policy for the whole run.
inline int route_setting(const char* v) {
  if (!v || !*v || (v[0] == '1' && !v[1])) return -1;
  if (v[0] == '0' && !v[1]) return -2;
  if (!std::strcmp(v, "default")) return kDefault;
  if (!std::strcmp(v, "card")) return kCard;
  if (!std::strcmp(v, "cpu")) return kCpu;
  return -1;
}

}  // namespace vgpu::hostgpu::r27
