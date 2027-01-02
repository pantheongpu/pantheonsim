// Round 38 part U (patch 0236, docs/trial-r38.md): VGPU_HOST_GPU_HISTROUTE (vgpu/host_gpu_r38_histroute.hpp): the kernel history's hold and the router's plan. No card.
#include <map>
#include <string>

#include "vgpu/host_gpu_r28_launchq.hpp"
#include "vgpu/host_gpu_r38_histroute.hpp"
#include "vtest.hpp"

namespace hr = vgpu::hostgpu::r38hr;
namespace hy = vgpu::hostgpu::history;
namespace r27 = vgpu::hostgpu::r27;
namespace r2 = vgpu::hostgpu::r28route2;
using hy::Verdict;

static std::map<std::string, std::string> g_env;
static const char* get(const char* n) {
  auto it = g_env.find(n);
  return it == g_env.end() ? nullptr : it->second.c_str();
}
static r2::Plan plan(r2::Plan::Kind k, int policy, int ref = -1) {
  r2::Plan p;
  p.kind = k, p.policy = policy, p.ref = ref;
  return p;
}

// scripts/r38-trial/tiny.py: 4,502 launches, 0.085 s in the simulator, 0.012 s on the card.
static hy::Observed run(bool held, double sim_s, double card_s, uint32_t launches = 4502) {
  hy::Observed o;
  o.held = held, o.sim_s = sim_s, o.card_s = card_s, o.launches = launches;
  hy::Kernel k;
  k.name = "roll", k.launches = launches, k.max_threads = 512, k.sim_s = sim_s, k.card_s = card_s, k.card_ok = card_s > 0;
  o.kernels.push_back(k);
  return o;
}
// One process, as hist_init, hist_keeps and hist_commit put it together: whether the driver started for it, and the record it leaves.
static bool process(hy::Record* rec, const r2::Plan& p, bool on, double sim_s = 0.085, double card_s = 0.012, uint32_t launches = 4502) {
  const hy::Limits lim;
  bool hold = hy::decide_start(rec->runs ? rec : nullptr).hold;
  const bool gave_up = on && hold && hr::wants_card(p, false, false);
  if (gave_up) hold = false;
  const bool cpu = p.kind != r2::Plan::Cold && p.policy == r27::kCpu, card = !hold && !cpu;
  rec->verdict = hr::dropped(gave_up, rec->verdict);
  hy::update(rec, run(hold, card ? 0 : sim_s, card ? card_s : 0, launches), lim);
  if (!hold && cpu && vgpu::hostgpu::r28q::planned_cpu_short(sim_s, 0, lim.tiny_s) && vgpu::hostgpu::r28q::never_used_candidate(true, false, rec->verdict == Verdict::Unknown, false, false))
    rec->verdict = Verdict::Candidate;
  return card;
}

VTEST(the_switch_reads_through_r28_env) {
  g_env.clear();
  VCHECK(hr::on(get) == vgpu::hostgpu::r28_default_on("VGPU_HOST_GPU_HISTROUTE"));
  g_env["VGPU_HOST_GPU_DEFAULTS"] = "0";
  VCHECK(!hr::on(get));
  g_env["VGPU_HOST_GPU_HISTROUTE"] = "1";
  VCHECK(hr::on(get));
  g_env.clear();
  for (const char* v : {"", "0", "off"}) {
    g_env["VGPU_HOST_GPU_HISTROUTE"] = v;
    VCHECK(!hr::on(get));
  }
}

VTEST(which_runs_want_the_card) {
  using P = r2::Plan;
  for (auto k : {P::Steady, P::Trial, P::Choice, P::First}) {
    VCHECK(hr::wants_card(plan(k, r27::kCard), false, false));
    VCHECK(!hr::wants_card(plan(k, r27::kCpu, r27::kCard), false, false));
    VCHECK(!hr::wants_card(plan(k, r27::kDefault, r27::kCard), false, false));
  }
  VCHECK(hr::wants_card(plan(P::Trial, r27::kCpu, r27::kCard), true, false));       // a cpu trial that went back to the card
  VCHECK(!hr::wants_card(plan(P::Trial, r27::kCard, r27::kDefault), true, false));  // a card trial that went back to the default
  VCHECK(!hr::wants_card(plan(P::Cold, r27::kDefault), false, false));
  VCHECK(hr::wants_card(plan(P::Cold, r27::kDefault), false, true));                // a PyTorch program with no route record
}

VTEST(a_run_planned_on_the_cpu_writes_the_verdict) {   // (how a program gets it: the card's run, then a cpu trial that ends there)
  hy::Record rec;
  VCHECK(process(&rec, plan(r2::Plan::First, r27::kCard), true) && rec.verdict == Verdict::Unknown);
  VCHECK(!process(&rec, plan(r2::Plan::Trial, r27::kCpu, r27::kCard), true) && rec.verdict == Verdict::Candidate);
}

VTEST(the_cards_trial_starts_the_driver_whatever_the_verdict) {
  for (Verdict v : {Verdict::Tiny, Verdict::Candidate}) {
    hy::Record before, now;
    before.runs = now.runs = 24, before.verdict = now.verdict = v;
    const r2::Plan p = plan(r2::Plan::Trial, r27::kCard, r27::kDefault);
    for (int i = 0; i < 5; ++i) VCHECK(!process(&before, p, false) && before.verdict == Verdict::Tiny);   // (the simulator priced as the card, run after run)
    VCHECK(process(&now, p, true) && now.verdict == Verdict::Unknown);
    VCHECK(process(&now, plan(r2::Plan::Cold, r27::kDefault), true));   // and it is not held after it
  }
}

VTEST(a_short_program_is_still_held_off_the_card) {
  hy::Record rec;
  rec.runs = 3, rec.verdict = Verdict::Tiny;
  for (int policy : {int(r27::kDefault), int(r27::kCpu)}) VCHECK(!process(&rec, plan(r2::Plan::Choice, policy), true, 0.02) && rec.verdict == Verdict::Tiny);
  VCHECK(!process(&rec, plan(r2::Plan::Cold, r27::kDefault), true, 0.02));
  // Its trial on the card shows it short there too: a candidate again, by what that run saw.
  VCHECK(process(&rec, plan(r2::Plan::Trial, r27::kCard, r27::kDefault), true, 0.02, 0.002, 300) && rec.verdict == Verdict::Candidate);
}

VTEST(the_other_verdicts_and_the_failed_kernels_stay) {
  for (Verdict v : {Verdict::Unknown, Verdict::Long}) VCHECK(hr::dropped(true, v) == v);
  for (Verdict v : {Verdict::Unknown, Verdict::Candidate, Verdict::Tiny, Verdict::Long}) VCHECK(hr::dropped(false, v) == v);
  hy::Record rec;
  hy::note_fault(&rec, "roll");
  rec.runs = 1;
  VCHECK(!hy::decide_start(&rec).hold && hy::known_faulted(&rec, "roll"));   // (no hold to give up: the kernels are kept one by one)
}

VTEST_MAIN
