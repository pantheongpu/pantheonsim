// Round 38 part U (patch 0232, docs/trial-r38.md): VGPU_HOST_GPU_TRIALBOUND (vgpu/host_gpu_r38_trial.hpp) and the router's Session under it. No card.
#include <algorithm>
#include <map>
#include <string>

#include "vgpu/host_gpu_r27_route.hpp"
#include "vgpu/host_gpu_r28_route2.hpp"
#include "vgpu/host_gpu_r38_trial.hpp"
#include "vtest.hpp"

namespace tr = vgpu::hostgpu::r38tr;
namespace r27 = vgpu::hostgpu::r27;
namespace r2 = vgpu::hostgpu::r28route2;

static std::map<std::string, std::string> g_env;
static const char* get(const char* n) {
  auto it = g_env.find(n);
  return it == g_env.end() ? nullptr : it->second.c_str();
}
static r2::Config2 config(bool on) {
  r2::Config2 c;
  c.route3 = true;
  c.trial_tail = on;
  return c;
}

// A program: `start_s` before its first launch is over (the host builds a model), then `units` launches. A policy's cost: seconds a launch, seconds outside the
// launches (`fixed_s`: the process, the driver), and what a kernel's first use adds (`fresh_s`, the first `kernels` launches after unit 64).
struct Cost {
  double unit_s, fixed_s, fresh_s = 0;
  double early_s = 0;   // a launch up to unit `early_n`, when not 0
  int early_n = 0;
};
struct Program {
  double start_s;
  int units;
  int kernels = 0;
};
struct Ran {
  bool ended;
  uint64_t at;
  double wall;
  r2::Plan plan;
  r2::Record2 rec;
};
// One run under the plan the record gives; a trial that ends goes on at `card`'s price a launch.
static Ran one(const Program& p, const r2::Record2& rec, const Cost& mine, const Cost& card, bool on, bool exits = true) {
  r27::Router r(r27::Config{}, r27::kDefault);
  r2::Session s(config(on), &r, false);
  s.take(rec);
  double t = 0;
  for (int i = 1; i <= p.units; ++i) {
    const bool fresh = i > 64 && i <= 64 + p.kernels;
    if (fresh) s.meter_mut().note_fresh();
    r.begin(1, t);
    s.unit(t, -1, 0, 0, exits ? mine.fixed_s + t : -1, 0);
    const Cost& c = s.ended() ? card : mine;
    t += (i == 1 ? p.start_s : 0) + (i <= c.early_n ? c.early_s : c.unit_s) + (fresh && !s.ended() ? mine.fresh_s : 0);
  }
  r2::Record2 out = rec;
  s.store(out, exits ? mine.fixed_s + t : -1);
  return {s.ended(), s.ended_at(), mine.fixed_s + t, s.the_plan(), out};
}
// The record after the card's first run and its second.
static r2::Record2 after_card(const Program& p, const Cost& card, bool exits = true) {
  r27::Router r(r27::Config{}, r27::kDefault);
  r2::Session s(config(true), &r, false);
  VCHECK(s.first(r27::kCard));
  double t = 0;
  for (int i = 1; i <= p.units; ++i) {
    r.begin(1, t);
    s.unit(t, -1, 0, 0, exits ? card.fixed_s + t : -1, 0);
    t += (i == 1 ? p.start_s : 0) + card.unit_s;
  }
  r2::Record2 rec;
  s.store(rec, exits ? card.fixed_s + t : -1);
  const Ran again = one(p, rec, card, card, true, exits);
  VCHECK(again.plan.kind == r2::Plan::Trial && again.plan.policy == r27::kCard && !again.ended);
  return again.rec;
}

VTEST(the_switch_reads_through_r28_env) {
  g_env.clear();
  VCHECK(tr::on(get) == vgpu::hostgpu::r28_default_on("VGPU_HOST_GPU_TRIALBOUND"));
  g_env["VGPU_HOST_GPU_DEFAULTS"] = "0";
  VCHECK(!tr::on(get));
  g_env["VGPU_HOST_GPU_TRIALBOUND"] = "1";
  VCHECK(tr::on(get));
  g_env.clear();
  for (const char* v : {"", "0", "off"}) {
    g_env["VGPU_HOST_GPU_TRIALBOUND"] = v;
    VCHECK(!tr::on(get));
  }
}

VTEST(a_model_built_on_the_host_does_not_lengthen_the_trial) {
  // mini h8192 on the A10G: 46.3 s before the launches, then 38,037 of them in 0.8 s on the card; 0.44 ms each on the CPU side.
  const Program p{46.3, 38037, 40};
  const Cost card{0.021e-3, 3.4}, cpu{0.44e-3, 2.0, 0.5e-3};
  const r2::Record2 rec = after_card(p, card);
  const Ran before = one(p, rec, cpu, card, false), now = one(p, rec, cpu, card, true);
  for (const Ran* r : {&before, &now}) VCHECK(r->plan.kind == r2::Plan::Trial && r->plan.policy == r27::kCpu && r->plan.ref == r27::kCard && r->ended);
  VCHECK(before.at == 8192);   // (what was seen on the card: 8,191 launches in the simulator)
  VCHECK(now.at < 800);
  // The card is the choice from then on, in either case, and the cpu is not tried again.
  VCHECK(now.rec.p[r27::kCpu].aborted == 1);
  r2::Record2 rec2 = now.rec;
  for (int i = 0; i < 20; ++i) {
    const Ran n = one(p, rec2, card, card, true);
    VCHECK(n.plan.kind == r2::Plan::Choice && n.plan.policy == r27::kCard && !n.ended);
    rec2 = n.rec;
  }
}

VTEST(a_program_that_is_cheaper_on_the_cpu_side_ends_there) {
  // Short: twice the card's time a launch, but no driver to start: 1.4 s less to pay for 0.06 s more. A plain CUDA program: the default was its first run.
  const Program p{0.2, 3000, 10};
  const Cost card{0.02e-3, 3.4}, cpu{0.04e-3, 2.0, 5e-3};
  r2::Record2 first = after_card(p, card);
  first.p[r27::kDefault].n = first.p[r27::kDefault].wall_n = 2, first.p[r27::kDefault].wall_s = 5;
  VCHECK(one(p, first, cpu, card, false).at == 91);   // (the older bounds end it at its kernels' first uses; at 72 with kFirstTrialHard, which is for a PyTorch program)
  const Ran t = one(p, first, cpu, card, true);
  VCHECK(t.plan.policy == r27::kCpu && !t.ended && t.rec.p[r27::kCpu].n == 1);
  r2::Record2 rec = t.rec;
  r2::Plan last;
  for (int i = 0; i < 6; ++i) {
    last = r2::plan(&rec, config(true));
    rec = one(p, rec, last.policy == r27::kCpu ? cpu : card, card, true).rec;
  }
  VCHECK(last.kind == r2::Plan::Choice && last.policy == r27::kCpu);
}

VTEST(a_pytorch_programs_exit_is_not_the_cards_cost) {
  // scripts/r38-trial/tiny.py on the A10G: 4,502 launches, 0.077 s on the card and 0.177 s in the simulator; 1.66 s outside them with either.
  const Program p{0.02, 4502, 10};
  const Cost card{0.0127e-3, 1.66}, cpu{0.035e-3, 1.66, 0.1e-3};
  r2::Record2 rec = after_card(p, card);
  const Ran t = one(p, rec, cpu, card, true);
  VCHECK(t.plan.policy == r27::kCpu && t.ended && t.at < 1600);
  // Then the card, and no trial of the default.
  const r2::Plan next = r2::plan(&t.rec, config(true));
  VCHECK(next.kind == r2::Plan::Choice && next.policy == r27::kCard);
  // One that is cheaper in its launches on the CPU side is run there whole and chosen.
  const Cost cheap{0.006e-3, 1.60, 0.1e-3};
  r2::Record2 r = one(p, rec, cheap, card, true).rec;
  VCHECK(r.p[r27::kCpu].n == 1 && r2::choose(r, config(true)) == r27::kCpu);
}

VTEST(kernels_compiled_at_their_first_use_do_not_end_a_trial) {
  // Long and 20 % cheaper on the CPU side, after 60 kernels of 10 ms each. Counted as the policy's pace they end it.
  const Program p{1.0, 60000, 60};
  const Cost card{0.1e-3, 2.0}, cpu{0.08e-3, 2.0, 10e-3};
  VCHECK(!one(p, after_card(p, card), cpu, card, true).ended);
  tr::Tail t{0.6, 0.01, 0.6, 0.01, 6.0, 0.0};
  VCHECK(tr::lost(t) > 0);
}

VTEST(first_uses_are_not_free_without_end) {
  // The same with 100 ms a kernel: past a tenth of the card's whole run (kFirstTrialHard) the trial ends.
  const Program p{1.0, 60000, 60};
  const Cost card{0.1e-3, 2.0}, cpu{0.08e-3, 2.0, 100e-3};
  const Ran t = one(p, after_card(p, card), cpu, card, true);
  VCHECK(t.ended && t.at < 64 + 12);
}

VTEST(a_trial_that_has_caught_up_its_pace_goes_on) {
  // Behind over the first launches, now at the card's pace: the third condition.
  tr::Tail t{1.0, 0.5, 0.21, 0.2, 5.0, 0.0};
  VCHECK(tr::lost(t) == 0);
  t.mine_last = 0.4;
  VCHECK(tr::lost(t) == 0.5);
  // The card's fixed costs count for the trial: with 10 s of them it would still win.
  t.fixed = 10;
  VCHECK(tr::lost(t) == 0);
  VCHECK(tr::lost(tr::Tail{}) == 0);
}

VTEST(a_server_is_held_by_its_launches) {   // (no whole run: killed, never exits)
  const Program p{3.0, 20000, 0};
  const Cost card{0.05e-3, 0}, cpu{0.5e-3, 0};
  const Ran t = one(p, after_card(p, card, false), cpu, card, true, false);
  VCHECK(t.plan.policy == r27::kCpu && t.ended && t.at < 400);
}

// A priced policy of a program with a start: seconds before its launches, in them, and outside both.
static r2::Price priced(double start_s, double launches_s, double fixed_s, unsigned n = 2) {
  r2::Price q;
  q.n = q.wall_n = n;
  q.units = 32997;
  q.ck = 19;
  for (int j = 0; j < 19; ++j) q.prof[j] = start_s + launches_s * static_cast<double>(r2::checkpoint_units(j) - 64) / 32933;
  q.busy_s = start_s + launches_s;
  q.wall_s = q.busy_s + fixed_s;
  return q;
}

VTEST(the_hosts_part_does_not_decide_the_choice) {
  // mini h8192x6 on the A10G (30.4 GiB on a 24 GB card): 7.4 s of launches with library products on the card, 11.4 s on the CPU side; making the weights took 180 s in
  // one run and 150 s in the other.
  for (int card : {static_cast<int>(r27::kDefault), static_cast<int>(r27::kCard)}) {
    r2::Record2 rec;
    rec.runs = 5;
    rec.p[card] = priced(180, 7.4, 2.5);
    rec.p[r27::kCpu] = priced(150, 11.4, 2.3);
    for (int last : {-1, card, static_cast<int>(r27::kCpu)}) {
      rec.choice = last;
      VCHECK(r2::choose(rec, config(true)) == card);
    }
    rec.choice = card;
    VCHECK(r2::choose(rec, config(false)) == r27::kCpu);   // (as it was: 164 s against 190 s)
    // The other way round: a cheaper CPU side is still chosen when the card's host part was the shorter.
    rec.p[card] = priced(150, 11.4, 2.5);
    rec.p[r27::kCpu] = priced(180, 7.4, 2.3);
    VCHECK(r2::choose(rec, config(true)) == r27::kCpu);
  }
  // A program with no start to speak of, or of few launches, is compared by its whole run.
  r2::Record2 rec;
  rec.runs = 5;
  rec.p[r27::kCard] = priced(0.5, 7.4, 2.5);
  rec.p[r27::kCpu] = priced(0.1, 7.0, 0.5);
  VCHECK(!tr::mostly_start(rec.p[r27::kCard], true));
  VCHECK(r2::choose(rec, config(true)) == r27::kCpu && r2::choose(rec, config(false)) == r27::kCpu);
  r2::Price few = priced(100, 1, 1);
  few.units = 100;
  VCHECK(!tr::mostly_start(few, true) && tr::mostly_start(priced(100, 1, 1), true) && !tr::mostly_start(priced(100, 1, 1), false));
}

VTEST(a_cpu_trial_against_the_default_is_held_by_its_launches_and_not_run_again) {
  // h8192x6 under nvidia/rtx-pro-6000-server: the CPU side lost by 4 s of 187 s, so its trial ran whole, and once more (within retry_ratio): two of five runs.
  r2::Record2 rec;
  rec.runs = 2;
  rec.p[r27::kDefault] = priced(177, 7.4, 2.5, 1);
  rec.p[r27::kCard].lost = r2::kLostRefused;
  const Program p{177, 32997, 0};
  const Cost def{7.4 / 32933, 2.5}, cpu{13.9 / 32933, 2.3};
  const Ran old = one(p, rec, cpu, def, false), now = one(p, rec, cpu, def, true);
  VCHECK(old.plan.policy == r27::kCpu && old.plan.ref == r27::kDefault && !old.ended);
  VCHECK(r2::plan(&old.rec, config(false)).kind == r2::Plan::Trial && r2::plan(&old.rec, config(false)).policy == r27::kCpu);
  VCHECK(now.ended && now.at < 32997 / 8);
  VCHECK(r2::plan(&now.rec, config(true)).kind == r2::Plan::Choice && r2::plan(&now.rec, config(true)).policy == r27::kDefault);
  // A record that already holds such a whole trial: not once more.
  VCHECK(r2::plan(&old.rec, config(true)).kind == r2::Plan::Choice);
}

// Round 39 (patch 0238, docs/fixes-r39.md): 200 launches of 1 ms; launch 100 takes 5 ms more and has a one-time load of `load_s` in it.
static r2::Meter one_load(double load_s, bool fresh, bool held) {
  r2::Meter m(config(true));
  m.set_reference(priced(1, 1, 1));
  m.set_tail(true, true);
  double t = 0, once = 0;
  for (int i = 1; i <= 200; ++i) {
    if (fresh && i == 100) m.note_fresh();
    if (held) m.set_held(0, once);   // (a finalization the caller did not count: it joins the one-time costs in unit())
    m.unit(t, -1, 0, held ? 0 : once);
    t += 1e-3;
    if (i == 100) t += 5e-3 + load_s, once += load_s;
  }
  return m;
}

VTEST(a_load_in_a_kernels_first_launch_is_taken_off_once) {
  const auto near = [](double a, double b) { return a - b < 1e-9 && b - a < 1e-9; };
  for (bool held : {false, true})
    for (double load : {0.0, 0.003, 0.2, 3.0}) {
      // From launch 64 to 200: 136 launches of 1 ms. A first launch is left out whole, its load with it; any other counts without its load.
      VCHECK(near(one_load(load, true, held).tail(-1).mine, 0.135));
      VCHECK(near(one_load(load, false, held).tail(-1).mine, 0.141));
    }
  // 1 ms a launch against the card's 0.03 ms is behind, whatever was loaded (with 3 s taken off twice it was not).
  VCHECK(tr::lost(one_load(0, true, false).tail(-1)) > 0);
  VCHECK(tr::lost(one_load(3.0, true, false).tail(-1)) > 0);
}

VTEST(the_whole_run_kept_is_the_profiles_own) {
  r2::Record2 rec;
  const Cost card{0.2e-3, 2.5};
  rec = after_card({180, 32997, 0}, card);
  for (double start : {150.0, 190.0, 160.0}) {
    const Program p{start, 32997, 0};
    rec.p[r27::kCpu].aborted = 1;   // (nothing to try: the choice)
    const Ran r = one(p, rec, card, card, true);
    VCHECK(r.plan.kind == r2::Plan::Choice);
    rec = r.rec;
    const double left = tr::after_start(rec.p[r27::kCard]);
    VCHECK(left > 9.0 && left < 9.2);
  }
}

VTEST_MAIN
