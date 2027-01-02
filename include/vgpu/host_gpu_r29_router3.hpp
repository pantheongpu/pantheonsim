// Round 29 part A (patch 0091, docs/router3-r29.md): the four route2 rules round 28 found missing, behind VGPU_HOST_GPU_ROUTE3=1 (which implies
// VGPU_HOST_GPU_ROUTE2=1). No driver and no simulator state here: unit tested on any machine (tests/unit/test_turbo_router3_r29.cpp).
//
// Included from host_gpu_r28_route2.hpp after its Plan (route2's plan() and choose() call in here when Config2::route3 is set; with it unset nothing
// below is reached and route2 is unchanged, byte for byte in its table and its choices).
//
//  1. A refused kernel prices a card trial instead of ruling the card out for good (route2's kLostRefused). Under the card policy each launch of a
//     refused kernel moves the memory back and forth; that time is in the trial's busy time, which the trial's bound already compares with the
//     reference, and the side changes are kept with the price (Price::sides). A card trial that loses by them ends, and counts as an ended trial.
//     Round 28 part AC: Qwen4 with one refused kernel (460 of ~260k launches) ran 154-199 s on the card against 888 s on the host; route2 never tried.
//  2. The default's second run is bounded, loosely: it ends at the first checkpoint where it is behind the best priced policy by the hard share of
//     that policy's whole run AND further behind than at the checkpoint before (clearly losing, not a slow start). Progress is compared as a share of
//     each policy's own unit count (a policy's units differ: Triton's autotune repeats a kernel as often as its timer allows, so the card ran 229-265k
//     units of Qwen4 against 56,205 under default and cpu). Round 28 part AC: run 5, 887 s while 7x behind the card from its first checkpoint.
//  3. The cold run records what it saw (its profile, the incumbent it settled on, the windows' scores, whether the program is card-eligible: at least
//     `elig_share` of its busy time simulated, refused kernels or not). A card-eligible program prices the card first, bounded by
//     the cold run's profile; a policy the cold run measured `skip_ratio` times dearer than the best priced one is not tried at all. A second run of
//     the card or the cpu (after an ended trial, or a lost whole run) only within `retry_ratio`; the default's second run within `skip_ratio` (rule 2).
//     Each policy keeps its own count of library calls sent around the starting driver (start_calls_for). Round 28 part AC: two ~890 s runs came
//     before the card was ever tried. In the cold run's windows
//     the card needs one move of the memory in the budget's room, not two.
//  4. One-time costs are out of the price: busy time leaves out the card's first push of each allocation (with the driver's start, module and library
//     loads, which route2 already left out), and a program whose steady part (busy time after its allocations reached `load_peak` of their peak,
//     less one-time costs) is under `load_share` of its whole run in every priced run is judged by that steady part, not by the whole run, which is
//     then its weight load and its check. Round 28 part AD: real Ergo, two token groups after ~370 s of loading; the card's 0.15 s of saving was
//     inside the load's 30 s of noise, and its first 84 GiB push made its busy time the larger.
//     Every other program is still judged by its whole run (route2): there the driver's start, the module loads and the first push recur in every
//     run, and leaving them out would pick the card where it is slower over the run (mini-h2048-p256 on the L4: 3.4%).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_set>   // (the runtime's members: allocations pushed once)

#include "vgpu/host_gpu_r37_firstuse.hpp"   // (round 37 part C, patch 0198: VGPU_HOST_GPU_ROUTE_FIRSTUSE)
#include "vgpu/host_gpu_r35_steadyload.hpp"   // (round 35 part C: VGPU_HOST_GPU_STEADYLOAD, rule 4 only over a common load)

namespace vgpu::hostgpu::r28route2 {

// VGPU_HOST_GPU_ROUTE3: "1" on; unset, empty or anything else off.
inline bool route3_switch_on(const char* v) { return v && v[0] == '1' && !v[1]; }

inline constexpr int kColdRef = -2;   // Plan::ref: the trial is held to the cold run's profile (nothing priced yet)

namespace r3 {

// The cold run as a reference price (Meter::set_reference): its profile and whole run, as if it were one policy's run.
inline Price cold_price(const Record2& r) {
  Price q;
  if (r.cold_ck == 0 && r.cold_wall_s <= 0) return q;
  q.n = 1;
  q.wall_n = r.cold_wall_s > 0 ? 1 : 0;
  q.wall_s = r.cold_wall_s;
  q.units = r.cold_units;
  q.busy_s = r.cold_busy_s;
  q.ck = r.cold_ck;
  for (uint32_t j = 0; j < r.cold_ck && j < static_cast<uint32_t>(kCheckpoints); ++j) q.prof[j] = r.cold_prof[j];
  return q;
}

// Mostly its load (rule 4): a whole run whose steady part is under load_share of it.
inline bool load_bound(const Price& q, const Config2& c) {
  return c.load_share > 0 && q.wall_n > 0 && q.steady_n > 0 && q.wall_s > 0 && q.steady_s < c.load_share * q.wall_s;
}

// How many times dearer `a` is than `b`: by the steady part when both are mostly their load (rule 4), else by whole run when both have one, else by
// busy time at the last checkpoint both reached; 0 unknown.
inline double ratio(const Price& a, const Price& b, const Config2& c) {
  if (load_bound(a, c) && load_bound(b, c) && b.steady_s > 0 && comparable(a, b, c) && r35sl::common_load(a, b)) return a.steady_s / b.steady_s;
  if (r38tr::mostly_start(a, c.trial_tail) && r38tr::mostly_start(b, c.trial_tail) && r38tr::after_start(b) > 0 && comparable(a, b, c)) return r38tr::after_start(a) / r38tr::after_start(b);   // (round 38 part U)
  if (a.wall_n > 0 && b.wall_n > 0 && b.wall_s > 0 && comparable(a, b, c)) return a.wall_s / b.wall_s;
  const uint32_t ck = std::min(a.ck, b.ck);
  if (ck > 0 && b.prof[ck - 1] > 0) return a.prof[ck - 1] / b.prof[ck - 1];
  return 0;
}

// Policy `p`, not priced, predicted to cost more than skip_ratio times the best priced policy `best` (rule 3). From the cold run: its whole run when
// `p` is what it settled on, else its windows' score of `p` against the cold incumbent, times the incumbent's price against `best`. Never predicted
// without a cold record or a best.
inline bool predicted_out(const Record2& r, const Config2& c, int p, int best) {
  if (best < 0 || best == p || c.skip_ratio <= 0 || r.cold_inc < 0 || r.cold_inc >= kPure) return false;
  const Price cold = cold_price(r);
  if (cold.n == 0) return false;
  // The cold incumbent against the best: priced, or the cold run itself (which ran mostly on it).
  double inc_vs_best = r.cold_inc == best ? 1.0 : r.p[r.cold_inc].n > 0 ? ratio(r.p[r.cold_inc], r.p[best], c) : ratio(cold, r.p[best], c);
  if (inc_vs_best <= 0) return false;
  if (p == r.cold_inc) return inc_vs_best > c.skip_ratio;
  const double s = r.cold_score[p];
  return s > 0 && s * inc_vs_best > c.skip_ratio;
}

// rule 4: by the steady part, when every candidate is mostly its load. -1: not that case (route2's choose decides).
inline int choose_steady(const Record2& r, const Config2& c, const int* cand, int n, double* price) {
  if (n == 0 || c.load_share <= 0) return -1;
  for (int i = 0; i < n; ++i) {
    const Price& q = r.p[cand[i]];
    if (q.wall_n == 0 || q.steady_n == 0 || q.wall_s <= 0 || q.steady_s > c.load_share * q.wall_s || !comparable(q, r.p[cand[0]], c)) return -1;
  }
  if (!r35sl::common_load_all(r.p, cand, n)) return -1;   // (round 35 part C, STEADYLOAD: what comes before the steady parts is one load, not the work)
  int cur = -1;
  for (int i = 0; i < n; ++i)
    if (cand[i] == r.choice) cur = r.choice;
  if (cur < 0)
    for (int i = 0; i < n; ++i)
      if (cand[i] == kDefault) cur = kDefault;
  if (cur < 0) cur = cand[0];
  int best = cur;
  for (int i = 0; i < n; ++i)
    if (r.p[cand[i]].steady_s < r.p[best].steady_s) best = cand[i];
  const bool first = r.choice < 0 || cur != r.choice;
  if ((r.p[best].steady_s < r.p[cur].steady_s * (1 - c.margin) || (c.first_cheapest && first)) && r.p[cur].steady_s - r.p[best].steady_s > c.steady_floor_s) cur = best;
  if (price) *price = r.p[cur].steady_s;
  return cur;
}

// The policy an ended trial goes back to: its reference, or (held to the cold run) the policy the cold run settled on, else the default.
// (round 39 part G, patch 0254) The default's own trial, held to a cold run that was the default's too, went back to the cpu, also where the record predicts the cpu far out of the
// running: aligned-types' second run, 112 s instead of 3.8 (its cold run's one card window had covered the launches the default keeps). It goes to the card then, unless that is out.
inline int back_policy(const Plan& pl, const Record2& r, const Config2& c) {
  if (pl.ref >= 0) return pl.ref;
  if (pl.ref == kColdRef && r.cold_inc >= 0 && r.cold_inc < kPure && r.cold_inc != pl.policy) return r.cold_inc;
  if (pl.policy == kDefault && c.back_to_card && cpu_predicted_out(r, c) && r.p[kCard].aborted == 0 && !lost(r.p[kCard], kCard)) return kCard;
  return pl.policy == kDefault ? kCpu : kDefault;
}

// (round 35 part A, patch 0145) The card's second trial, held loosely: the cold run never scored the card, its one trial ended (not priced, not
// lost) within card_loose_ratio of its reference. Config2::card_loose_ratio 0 (the switch off): never.
inline bool card_loose_again(const Record2& r, const Config2& c) {
  const Price& q = r.p[kCard];
  return c.card_loose_ratio > 0 && r.cold_score[kCard] == 0 && q.n == 0 && q.aborted == 1 && q.lost == 0 && q.end_ratio > 0 && q.end_ratio <= c.card_loose_ratio;
}

// (round 36 part L5, patch 0176, VGPU_HOST_GPU_TORCHFIRST) The program's first run was the card's (every other first run leaves a cold record).
// Priced, or held out of its price (it waited on held loads). Only until the default has a price of its own: the usual rules apply from there.
inline bool card_first(const Record2& r) { return cold_price(r).n == 0 && r.p[kDefault].n == 0 && (r.p[kCard].n > 0 || r.p[kCard].held > 0); }

// (round 37 part C, patch 0198, VGPU_HOST_GPU_ROUTE_FIRSTUSE) The policy's one whole run lost to `best`, but not without its one-time loads.
inline bool lost_by_first_use(const Price& q, const Price& best, const Config2& c) {
  return c.first_use && q.n == 1 && q.wall_n == 1 && best.wall_n > 0 && comparable(q, best, c) && r37fu::explains(q.wall_s, q.once_s, best.wall_s);
}

// The run's plan with the switch on (route2's plan() otherwise). A record with runs > 0.
inline Plan plan3(const Record2& r, const Config2& c) {
  Plan pl;
  const int best = choose(r, c);
  const bool cold = cold_price(r).n > 0;
  const auto open = [&](int p) {   // not priced, not ruled out, no ended trial
    const Price& q = r.p[p];
    return q.n == 0 && q.aborted == 0 && !lost(q, p);
  };
  const auto ref_for = [&](int p) { return best >= 0 && best != p ? best : cold ? kColdRef : -1; };
  pl.kind = Plan::Trial;
  // (3) A card-eligible program prices the card first, held to the best priced policy or to the cold run.
  if (r.cold_elig && open(kCard)) {
    pl.policy = kCard;
    pl.ref = ref_for(kCard);
    return pl;
  }
  // The steady policy of the cold run (route2's order), unless the cold run itself shows it out of the running.
  if (r.steady >= 0 && r.steady < kPure && open(r.steady) && !predicted_out(r, c, r.steady, best)) {
    pl.kind = Plan::Steady;
    pl.policy = r.steady;
    pl.ref = best >= 0 && best != r.steady ? best : -1;
    return pl;
  }
  // (round 36 part L5, patch 0176) After a card first run the card runs once more, its loads now warm: the first run is dearer than any later one (h2048:
  // 6.4 s against 5.6 s) and a trial held to it is a whole run. Then the cpu is tried, and when it is out (its trial ended, or predicted) the default, which
  // keeps part of the launches there, is not tried: no cold run says what it is worth.
  const bool first = card_first(r);
  const bool cpu_out = cpu_predicted_out(r, c);
  if (first && r.p[kCard].aborted == 0 && !lost(r.p[kCard], kCard) && (r.p[kCard].n == 0 || (r.p[kCard].n == 1 && open(kCpu) && !cpu_out))) {
    pl.policy = kCard;
    return pl;
  }
  if (first && open(kCpu) && !cpu_out) {
    pl.policy = kCpu;
    pl.ref = ref_for(kCpu);
    return pl;
  }
  for (int p : {kDefault, kCard, kCpu}) {
    if (!open(p) || predicted_out(r, c, p, best)) continue;
    if (first && p == kDefault && r.p[kCpu].n == 0) continue;
    if (p == kCpu && cpu_predicted_out(r, c)) continue;
    pl.policy = p;
    pl.ref = ref_for(p);
    return pl;
  }
  // The card's second trial when its first ended early (route2), unless the record shows it far out of the running.
  // Nor when the first ended more than retry_ratio behind its reference (mini-B: the card, 150x the default over a run, ended 1.6x behind at its
  // checkpoint; its second trial cost a run again).
  if (r.p[kCard].n == 0 && r.p[kCard].aborted == 1 && !lost(r.p[kCard], kCard) && !predicted_out(r, c, kCard, best) &&
      (!(c.retry_ratio > 0 && r.p[kCard].end_ratio > c.retry_ratio) || card_loose_again(r, c))) {
    pl.policy = kCard;
    pl.ref = ref_for(kCard);
    return pl;
  }
  // Once more each policy whose one priced run lost (a first run pays cold caches): the default within skip_ratio (its second run is bounded loosely,
  // rule 2), the card and the cpu within retry_ratio (mini-B: the cpu lost by 1.12 and its second whole run cost a kept run).
  for (int p : {kDefault, kCard, kCpu}) {
    if (best < 0 || best == p || r.p[p].n != 1 || r.p[p].aborted != 0 || lost(r.p[p], p)) continue;
    const double rr = ratio(r.p[p], r.p[best], c);
    const double lim = p == kDefault ? (c.again_ratio > 0 ? c.again_ratio : c.skip_ratio) : c.retry_ratio;   // (the default's second run is rule 2's, held by the loose bound; round 30 part G: within again_ratio with ASFIXED)
    if (lim > 0 && rr > lim && !lost_by_first_use(r.p[p], r.p[best], c)) continue;
    pl.policy = p;
    pl.ref = best;
    return pl;
  }
  pl.kind = Plan::Choice;
  pl.policy = best >= 0 ? best : kDefault;
  if (pl.policy != kDefault && r.p[kDefault].n > 0) pl.ref = kDefault;
  return pl;
}

// (round 36 part Q, patch 0152) The plan while a helper of an earlier run still finalizes the card library's kernels: a trial of a policy that uses the
// card would wait for them and be priced by that. Instead the best priced policy runs (as a steady run: no choice is recorded), else the cpu's trial
// if it is open; else, or once the policy was put off `cap` times, the plan as it was.
inline Plan defer_card(const Plan& pl, const Record2& r, const Config2& c, uint32_t cap) {
  if (card_first(r) && r.p[kCard].n < 2) return pl;   // (round 36 part L5: not put off for a cpu run held to nothing)
  if (pl.kind != Plan::Trial || pl.policy == kCpu || r.p[pl.policy].held >= cap) return pl;
  Plan q;
  const int best = choose(r, c);
  if (best >= 0) {
    if (best == pl.policy) return pl;
    q.kind = Plan::Steady;
    q.policy = best;
    return q;
  }
  const Price& u = r.p[kCpu];
  if (u.n > 0 || u.aborted > 0 || lost(u, kCpu) || cpu_predicted_out(r, c)) return pl;
  q.kind = Plan::Trial;
  q.policy = kCpu;
  q.ref = cold_price(r).n > 0 ? kColdRef : -1;
  return q;
}

}  // namespace r3
}  // namespace vgpu::hostgpu::r28route2
