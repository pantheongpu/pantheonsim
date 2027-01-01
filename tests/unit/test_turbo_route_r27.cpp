// Round 27 part J (patch 0067, docs/route-r27.md): the router's choice on synthetic cost streams. No driver, no card (the stand-in driver's step is
// nvidia/tests/e2e/run_host_gpu_stub.sh step 67). A "program" here is a repeated sequence of keys; each policy prices every unit by a table, and the
// clock advances by the price of the policy the router gave the unit.
#include <cmath>
#include <cstdint>
#include <functional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "vgpu/host_gpu_r27_route_table.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu::r27;

namespace {

struct Run {
  double t = 0;
  uint64_t units = 0;
  uint64_t per_policy[kPolicies] = {};
  double wall = 0;
};

// `cost(policy, key index, unit index)`: seconds of one unit. `queued_wait`: seconds a kCard unit leaves for the program's next wait (paid at the end of each
// step, as a synchronize after a decode step).
Run drive(Router& r, int steps, int keys_per_step, const std::function<double(int, int, uint64_t)>& cost, double queued_wait = 0) {
  Run run;
  for (int s = 0; s < steps; ++s) {
    double owed = 0;
    for (int k = 0; k < keys_per_step; ++k) {
      const Policy p = r.begin(static_cast<uint64_t>(k + 1) * 0x1000193ull, run.t);
      ++run.per_policy[p];
      run.t += cost(p, k, run.units);
      if (p == kCard && queued_wait > 0) {
        r.queued();
        owed += queued_wait;
      }
      ++run.units;
    }
    if (owed > 0) {   // the step's synchronize, inside the last unit
      r.wait(owed);
      run.t += owed;
    }
  }
  r.finish(run.t);
  run.wall = run.t;
  return run;
}

Config small() {
  Config c;
  c.gate_units = 200;
  c.gate_s = 0;
  c.settle_units = 8;
  c.window_units = 120;
  c.window_min_s = 0;
  c.window_max_s = 1e9;
  c.recheck_units = 2000;
  c.recheck_s = 1e9;
  c.recheck_max_s = 1e9;
  c.prior_unit_s = 25e-3;   // (the cold prior on, as VGPU_HOST_GPU_ROUTE_PRIOR_UNIT_S=0.025: the tests pin what it does when asked for)
  return c;
}

}  // namespace

VTEST(the_setting_reads_off_fixed_and_on) {
  VCHECK(route_setting(nullptr) == -1);
  VCHECK(route_setting("") == -1);
  VCHECK(route_setting("1") == -1);
  VCHECK(route_setting("0") == -2);
  VCHECK(route_setting("card") == kCard);
  VCHECK(route_setting("cpu") == kCpu);
  VCHECK(route_setting("default") == kDefault);
}

VTEST(the_held_product_goes_first_only_card_first_with_memory_on_the_card) {
  // The fold bug of round 26 (docs/route-r27.md section 1): with VGPU_HOST_GPU_ALL the library call pulled the whole memory back before every product.
  VCHECK(held_product_first(true, false, 3));
  VCHECK(!held_product_first(true, false, 0));    // nothing only on the card: the library call as before
  VCHECK(!held_product_first(false, false, 3));   // today's default (ALL off): unchanged
  VCHECK(!held_product_first(true, true, 3));     // the mode is off
}

VTEST(a_short_program_keeps_the_prior_and_pays_no_exploration) {
  Router r(small());
  const Run run = drive(r, 10, 15, [](int p, int, uint64_t) { return p == kCard ? 1e-5 : 1e-4; });   // 150 units: under the gate
  VCHECK(run.per_policy[kDefault] == 150);
  VCHECK(r.explored_units() == 0);
  VCHECK(r.incumbent() == kDefault);
}

VTEST(the_cheaper_policy_wins_and_exploration_is_bounded) {
  for (int cheap : {kCard, kCpu}) {
    Router r(small());
    const Run run = drive(r, 400, 30, [&](int p, int, uint64_t) { return p == cheap ? 20e-6 : p == kDefault ? 50e-6 : 400e-6; });
    VCHECK(r.incumbent() == cheap);
    // Exploration: at most a few windows of the losing policies (the 400 us one ends early), out of 12,000 units.
    VCHECK(r.explored_units() < 1500);
    VCHECK(run.per_policy[cheap] > 6000);   // (the dear challenger's window spends the budget first; the cheap one waits for room)
  }
}

VTEST(a_clearly_losing_window_ends_early) {
  Router r(small());
  drive(r, 200, 30, [](int p, int, uint64_t) { return p == kDefault ? 20e-6 : 2e-3; });   // card and cpu 100x worse
  VCHECK(r.incumbent() == kDefault);
  VCHECK(r.aborts() >= 1);   // (the first one spends the budget; the second waits for room)
  VCHECK(r.switches() == 0);
}

VTEST(it_sticks_with_noise) {
  // Three policies within 1 % of each other, 10 % noise per unit: no switch away from the prior (the margin is 3 %).
  Router r(small());
  std::mt19937 g(7);
  std::uniform_real_distribution<double> u(0.9, 1.1);
  drive(r, 600, 30, [&](int p, int, uint64_t) { return (p == kCard ? 99e-6 : p == kCpu ? 100.5e-6 : 100e-6) * u(g); });
  VCHECK(r.switches() <= 1);
}

VTEST(it_switches_when_costs_cross) {
  // The card is dearer first (its modules warming, say), cheaper after unit 6,000: the re-check finds it.
  Router r(small());
  const Run run = drive(r, 800, 30, [](int p, int, uint64_t i) {
    if (p == kCard) return i < 6000 ? 200e-6 : 20e-6;
    return p == kDefault ? 60e-6 : 300e-6;
  });
  VCHECK(r.incumbent() == kCard);
  VCHECK(r.switches() >= 1);
  VCHECK(run.per_policy[kCard] > 6000);   // (the re-check interval doubles while the choice holds: the switch comes some re-checks later)
}

VTEST(a_queued_launch_pays_its_wait_not_the_unit_before_the_synchronize) {
  // kCard looks free per launch but owes 80 us per launch at the step's synchronize: 80 us against kDefault's 50 us. Without the shares it would win.
  Router r(small());
  drive(r, 400, 30, [](int p, int, uint64_t) { return p == kCard ? 2e-6 : p == kDefault ? 50e-6 : 500e-6; }, 80e-6);
  VCHECK(r.incumbent() == kDefault);
  // And when the wait is small, the card wins.
  Router r2(small());
  drive(r2, 400, 30, [](int p, int, uint64_t) { return p == kCard ? 2e-6 : p == kDefault ? 50e-6 : 500e-6; }, 10e-6);
  VCHECK(r2.incumbent() == kCard);
}

VTEST(mix_is_kept_only_when_it_measures_cheaper) {
  // Keys 0-14 cheaper on the card, 15-29 on the CPU, and no cost for mixing: kMix beats every pure policy.
  Router r(small());
  drive(r, 1200, 30, [](int p, int k, uint64_t) {
    const bool card_key = k < 15;
    if (p == kCard) return card_key ? 10e-6 : 100e-6;
    if (p == kCpu) return card_key ? 100e-6 : 10e-6;
    return 80e-6;
  });
  VCHECK(r.tried(kMix));
  VCHECK(r.incumbent() == kMix);
}

VTEST(exploration_stays_within_its_budget) {
  // Both challengers 50x dearer: what the program pays over running the incumbent alone stays near the budget's share (3 %) of its time.
  Router r(small());
  const Run run = drive(r, 300, 30, [](int p, int, uint64_t) { return p == kDefault ? 30e-6 : 1.5e-3; });
  const double alone = 9000 * 30e-6;
  VCHECK(r.incumbent() == kDefault);
  VCHECK(run.wall < alone * 1.06 + 0.006);
}

VTEST(a_fixed_policy_never_explores) {
  Router r(small(), kDefault, kCard);
  const Run run = drive(r, 100, 30, [](int p, int, uint64_t) { return p == kCard ? 1e-3 : 1e-6; });
  VCHECK(run.per_policy[kCard] == 3000);
  VCHECK(r.explored_units() == 0);
}

VTEST(keys_separate_kernels_and_shape_classes) {
  int a = 0, b = 0;
  VCHECK(launch_key(&a, 64, 128, 48) == launch_key(&a, 127, 128, 60));    // same log2 classes
  VCHECK(launch_key(&a, 64, 128, 48) != launch_key(&a, 128, 128, 48));   // another grid class
  VCHECK(launch_key(&a, 64, 128, 48) != launch_key(&a, 64, 256, 48));    // another block
  VCHECK(launch_key(&a, 64, 128, 48) != launch_key(&b, 64, 128, 48));    // another kernel
  VCHECK(graph_key(&a) != launch_key(&a, 1, 1, 0));
}

VTEST(a_window_the_budget_cut_is_tried_again) {
  // The card's first unit pays a one-time cost (its modules) larger than the budget's room; later units are 4x cheaper than the prior's. The window the
  // budget cut recorded nothing: the card is tried again once there is room, and wins.
  Router r(small());
  bool first = true;
  const Run run = drive(r, 1500, 30, [&](int p, int, uint64_t) {
    if (p != kCard) return p == kDefault ? 100e-6 : 400e-6;
    if (first) {
      first = false;
      return 0.05;
    }
    return 25e-6;
  });
  VCHECK(r.incumbent() == kCard);
  VCHECK(run.per_policy[kCard] > 5000);   // (from when the budget has room for the first try again: 3 % of the time so far)
}

VTEST(a_move_that_does_not_fit_the_budget_waits) {
  // The CPU would be cheaper per unit, but leaving the card would move more memory than the budget allows: it is not tried while that holds.
  for (double move : {10.0, 0.0}) {
    Router r(small(), kCard);
    r.move_estimate = [move](int to) { return to == kCard ? 0.0 : move; };
    drive(r, 400, 30, [](int p, int, uint64_t) { return p == kCpu ? 50e-6 : p == kCard ? 100e-6 : 400e-6; });
    VCHECK(r.tried(kCpu) == (move == 0.0));
    VCHECK(r.incumbent() == (move == 0.0 ? kCpu : kCard));
  }
}

VTEST(a_phase_change_during_the_round_is_not_read_as_a_cheaper_challenger) {
  // The prior's units cost 100 us until unit 330 (a prefill) and 20 us after it (a decode); the CPU's cost 30 us throughout. The CPU's window comes after
  // the change, the reference window before it: the incumbent's window after the challengers (A-B-A) sees the change, and the prior stays.
  Router r(small());
  drive(r, 300, 30, [](int p, int, uint64_t u) { return p == kDefault ? (u < 330 ? 100e-6 : 20e-6) : p == kCpu ? 30e-6 : 2e-3; });
  VCHECK(r.incumbent() == kDefault);
}

VTEST(the_table_reads_back_what_it_wrote_and_ignores_a_corrupt_file) {
  Table t;
  Learned l;
  l.runs = 3;
  l.steady = kCpu;
  l.gate_s[kCard] = 0.75;
  l.gate_n[kCard] = 2;
  t[0x1234] = l;
  Table back;
  VCHECK(parse_table(format_table(t), &back));
  VCHECK(back.size() == 1 && back[0x1234].steady == kCpu && back[0x1234].runs == 3 && back[0x1234].gate_n[kCard] == 2);
  VCHECK(std::fabs(back[0x1234].gate_s[kCard] - 0.75) < 1e-12);
  const std::string good = format_table(t);
  VCHECK(!parse_table("pantheonsim-route 1\n", &back) && back.empty());                      // an older version
  VCHECK(!parse_table(good + "zz 1 2\n", &back) && back.empty());                            // a line that does not parse: the whole file
  VCHECK(!parse_table(good.substr(0, good.size() - 5) + "x\n", &back));                      // cut short
  VCHECK(!parse_table(std::string(kTableMagic) + "\n1 1 7 -1 0 0 0 0 0 0 0 0\n", &back));     // a policy out of range
  VCHECK(!parse_table(std::string(kTableMagic) + "\n1 1 0 -1 -1 1 0 0 0 0 0 0\n", &back));    // a negative price
  VCHECK(!parse_table(std::string(kTableMagic) + "\n1 1 0 -1 nan 1 0 0 0 0 0 0\n", &back));   // not finite
  VCHECK(table_dir("off", "/x", "/h").empty());
  VCHECK(table_dir("/d", "/x", "/h") == "/d");
  VCHECK(table_dir(nullptr, "/x", "/h") == "/x/pantheonsim/route");
  VCHECK(table_dir(nullptr, nullptr, "/h") == "/h/.cache/pantheonsim/route");
}

namespace {
// A run as the runtime makes it: the program's record (one program here: key 1) read before its first unit; without one, the prior at the signature.
Run run_with_table(Table& t, int steps, const std::function<double(int, int, uint64_t)>& cost, double unit_s = 1e-4, Router* out = nullptr) {
  Router r(small());
  if (t.count(1)) r.learn(true, t[1], -1);
  r.on_signature = [&](uint64_t, double u) { r.learn(false, Learned{}, unit_s >= 0 ? unit_s : u); };
  const Run run = drive(r, steps, 30, cost);
  t[1] = r.record();
  if (out) *out = r;
  return run;
}
}  // namespace

VTEST(a_second_run_starts_on_what_the_first_learned_and_does_not_explore) {
  Table t;
  const auto cost = [](int p, int, uint64_t) { return p == kCpu ? 20e-6 : p == kDefault ? 50e-6 : 400e-6; };
  run_with_table(t, 400, cost);   // the first run explores and settles on the CPU
  VCHECK(t.size() == 1 && t[1].steady == kCpu);
  Router r(small());
  r.learn(true, t[1], -1);
  const Run run = drive(r, 20, 30, cost);   // a short second run: 600 units
  VCHECK(r.has_learned());
  VCHECK(r.incumbent() == kCpu);
  VCHECK(r.explored_units() == 0);
  VCHECK(run.per_policy[kCpu] > 350);   // (from the gate's end, unit 200)
}

VTEST(the_gate_runs_the_prior_cold_then_each_policy_once_then_the_cheapest) {
  // The gate (a model's first forward) under each policy is priced by whole runs: unit costs here make kCard's gate 4x cheaper.
  Table t;
  const auto cost = [](int p, int, uint64_t) { return p == kCard ? 25e-6 : 100e-6; };
  Router r1(small());
  r1.on_signature = [&](uint64_t s, double) { r1.learn(false, Learned{}, 1e-4); };   // cold, small units: the prior is kDefault
  drive(r1, 10, 30, cost);
  VCHECK(r1.gate_policy() == kDefault);
  Router big(small());
  big.on_signature = [&](uint64_t, double) { big.learn(false, Learned{}, 1.0); };   // cold, large units: the prior is kCard
  drive(big, 10, 30, cost);
  VCHECK(big.gate_policy() == kCard);
  run_with_table(t, 10, cost);   // run 1 (prior kDefault: it ran from the start, its gate is priced)
  run_with_table(t, 10, cost);   // run 2: kCard, once, from the start
  run_with_table(t, 10, cost);   // run 3: kCpu, once
  VCHECK(t[1].gate_n[kDefault] == 1 && t[1].gate_n[kCard] == 1 && t[1].gate_n[kCpu] == 1);
  Router r3(small());
  r3.learn(true, t[1], -1);
  drive(r3, 10, 30, cost);
  VCHECK(r3.gate_policy() == kCard);
  // A cold prior of kCard switches late (after the signature): not priced, but the next run takes it from the start, then tries kDefault.
  Table u;
  run_with_table(u, 10, cost, 1.0);
  VCHECK(u[1].prior == kCard && u[1].gate_n[kCard] == 0 && u[1].gate_n[kDefault] == 0);
  Router r2(small());
  run_with_table(u, 10, cost, 1.0, &r2);
  VCHECK(r2.gate_policy() == kCard && u[1].gate_n[kCard] == 1);
  run_with_table(u, 10, cost, 1.0, &r2);
  VCHECK(r2.gate_policy() == kDefault && u[1].gate_n[kDefault] == 1);
  run_with_table(u, 10, cost, 1.0, &r2);
  VCHECK(r2.gate_policy() == kCpu);
  run_with_table(u, 10, cost, 1.0, &r2);
  VCHECK(r2.gate_policy() == kCard);
}

VTEST(the_program_key_is_its_command_line_without_the_port_and_its_data_files) {
  using F = std::vector<std::pair<std::string, uint64_t>>;
#define ARGV(lit) std::string(lit, sizeof(lit) - 1)   // (a command line: NUL-separated)
  const std::string runner = ARGV("ollama\0runner\0--ollama-engine\0--port\0");
  const uint64_t a = program_key(runner + "41234", {}), b = program_key(runner + "39245", {});
  VCHECK(a == b);                                                                                   // a new port: the same program
  VCHECK(program_key(ARGV("ollama\0runner\0--port=1"), {}) == program_key(ARGV("ollama\0runner\0--port=2"), {}));
  const F granite{{"/m/blobs/sha256-aa", 800u << 20}}, smollm{{"/m/blobs/sha256-bb", 270u << 20}};
  VCHECK(program_key(runner, granite) != program_key(runner, smollm));                             // the same runner, two models: two records
  VCHECK(program_key(runner, granite) != program_key(runner, {}));
  VCHECK(program_key(runner, {{"/m/x", 1}, {"/m/y", 2}}) == program_key(runner, {{"/m/y", 2}, {"/m/x", 1}, {"/m/x", 1}}));   // order, repeats
  VCHECK(program_key(ARGV("python\0a.py\0--new\0" "16"), {}) != program_key(ARGV("python\0a.py\0--new\0" "64"), {}));                // other arguments
  VCHECK(!data_file_path("/usr/lib/libcuda.so.1") && !data_file_path("/tmp/vgpu-mem.123") && !data_file_path("/dev/nvidia0"));
  VCHECK(!data_file_path("/m/blob (deleted)") && data_file_path("/home/u/.ollama/models/blobs/sha256-aa"));
  // The table holds the key's hash, never the command line or a path (user names, prompts): a record written for a program with both reads back
  // with neither in the file's text.
  Table t;
  t[program_key(ARGV("python\0/home/alice/secret_prompt.py\0--prompt\0tell no one"), {{"/home/alice/.ollama/models/blobs/sha256-cc", 900u << 20}})] = Learned{};
  const std::string text = format_table(t);
  for (const char* s : {"alice", "secret", "prompt", "tell no one", "ollama", "sha256", "/home", "python"}) VCHECK(text.find(s) == std::string::npos);
#undef ARGV
}

VTEST(a_record_found_late_prices_its_gate_and_is_kept) {
  // A server's model is known only at the signature: the record read then decides the gate (each pure policy once, then the cheapest), priced as runs pay.
  Table t;
  const auto cost = [](int p, int, uint64_t) { return p == kCard ? 25e-6 : 100e-6; };
  for (int run = 0; run < 4; ++run) {
    Router r(small());
    r.on_signature = [&](uint64_t, double u) { r.learn(t.count(1) > 0, t.count(1) ? t[1] : Learned{}, u); };
    drive(r, 10, 30, cost);
    t[1] = r.record();
    if (run == 3) VCHECK(r.gate_policy() == kCard);
  }
  VCHECK(t[1].gate_n[kCard] >= 1 && t[1].gate_n[kCpu] >= 1);
}

VTEST(a_policy_cheaper_in_the_prefill_and_dearer_after_it_is_priced_by_the_whole_run) {
  // The card is 3x cheaper in the first 300 units (a prefill) and 2.5x dearer after them; the runs end before the gate's seconds pass (no
  // exploration, no steady policy): each pure policy runs one whole run and the cheapest whole run wins, not the cheapest first 200 units.
  Config c = small();
  c.gate_s = 1e9;
  Table t;
  const auto cost = [](int p, int, uint64_t u) { return p == kCard ? (u < 300 ? 10e-6 : 100e-6) : p == kCpu ? 60e-6 : (u < 300 ? 30e-6 : 40e-6); };
  int last = -1;
  for (int run = 0; run < 5; ++run) {
    Router r(c);
    if (t.count(1)) r.learn(true, t[1], -1);
    r.on_signature = [&](uint64_t, double u) { r.learn(false, Learned{}, u); };
    const Run x = drive(r, 40, 30, cost);
    VCHECK(r.explored_units() == 0);
    if (run > 0 && run < 3) VCHECK(x.per_policy[r.gate_policy()] > 1100);   // (a trial: one policy from start to end)
    t[1] = r.record();
    last = r.gate_policy();
  }
  VCHECK(t[1].gate_n[kDefault] >= 1 && t[1].gate_n[kCard] == 1 && t[1].gate_n[kCpu] == 1 && t[1].steady == -1);
  VCHECK(last == kDefault);
}

VTEST_MAIN
