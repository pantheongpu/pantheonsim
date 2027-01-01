// Round 34 part T (patch 0140, docs/launchcost-r34.md): what VGPU_HOST_GPU_LAUNCHCOST_PROF's record does without a driver or a card: the switch
// (off unless "1"), stamps outside a record add nothing, a nested record adds nothing, the tail stamp and the counts, and the exit line; and
// VGPU_HOST_GPU_LAUNCHCOST's helpers (off by default, the module note, the check table, the slot notes, the environment note, the cut line).
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

#include "vgpu/host_gpu_r34_launchcost.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu::r34lc;

VTEST(the_switch_is_off_unless_exactly_one) {
  VCHECK(!switch_on(nullptr));
  VCHECK(!switch_on(""));
  VCHECK(!switch_on("0"));
  VCHECK(!switch_on("on"));
  VCHECK(!switch_on("11"));
  VCHECK(switch_on("1"));
}

VTEST(phase_names) {
  VCHECK(std::strcmp(phase_name(kShimEntry), "shim_entry") == 0);
  VCHECK(std::strcmp(phase_name(kDriver), "driver") == 0);
  VCHECK(std::strcmp(phase_name(kShimTail), "shim_tail") == 0);
  VCHECK(std::strcmp(phase_name(kPhases), "?") == 0);
  VCHECK(std::strcmp(phase_name(-1), "?") == 0);
}

// The record itself runs only with the switch on, which is read once a process: this binary sets it before the first read (its main is vtest's).
VTEST(record_stamps_and_counts) {
  setenv("VGPU_HOST_GPU_LAUNCHCOST_PROF", "1", 1);
  VCHECK(on());
  Totals& t = totals();
  const uint64_t l0 = t.launches.load(), pt0 = t.where[kWherePt].load(), sim0 = t.where[kWhereSim].load();
  const uint64_t drv0 = t.ns[kDriver].load();
  stamp(kDriver);   // (no record open: nothing)
  VCHECK(t.ns[kDriver].load() == drv0);
  {
    Scope s;
    volatile uint64_t x = 0;
    for (int i = 0; i < 100000; ++i) x = x + i;
    stamp(kDriver);
    {
      Scope nested;   // (a launch inside a launch: not recorded)
      const uint64_t before = t.ns[kArgs].load();
      stamp(kArgs);
      VCHECK(t.ns[kArgs].load() == before);
    }
    where(kWherePt);
  }
  VCHECK(t.ns[kDriver].load() > drv0);
  VCHECK(t.launches.load() == l0 + 1);   // (the nested scope is not a second launch)
  VCHECK(t.where[kWherePt].load() == pt0 + 1);
  {
    Scope s;   // (a launch that set no place counts as the simulator's)
  }
  VCHECK(t.launches.load() == l0 + 2);
  VCHECK(t.where[kWhereSim].load() == sim0 + 1);
}

VTEST(exit_line) {
  Totals t;
  t.launches = 4;
  t.where[kWherePt] = 3;
  t.where[kWhereOrdinary] = 1;
  t.ns[kDriver] = 8000;
  t.ns[kArgs] = 400;
  char line[1400];
  summary_line(t, line, sizeof line);
  const std::string s(line);
  VCHECK(s.rfind("host_gpu_launchcost: launches=4 pt=3 ordinary=1 sim=0", 0) == 0);
  VCHECK(s.find(" driver=0.000008s/2000ns") != std::string::npos);
  VCHECK(s.find(" args=0.000000s/100ns") != std::string::npos);
  VCHECK(s.find(" total=0.000008s/2100ns") != std::string::npos);
  char small[40];
  summary_line(t, small, sizeof small);   // (truncated, not overrun)
  VCHECK(std::strlen(small) < sizeof small);
}

// ---- the cuts (VGPU_HOST_GPU_LAUNCHCOST) ----

// (round 34 fold: LAUNCHCOST is a 0090 default; DEFAULTS=0 or "0" turns it off)
VTEST(cut_switch_reads_through_r28_env_and_is_on_by_default) {
  const auto none = [](const char*) -> const char* { return nullptr; };
  VCHECK(switch_on(vgpu::hostgpu::r28_env_with("VGPU_HOST_GPU_LAUNCHCOST", none)));
  VCHECK(vgpu::hostgpu::r28_default_on("VGPU_HOST_GPU_LAUNCHCOST"));
  const auto d0 = [](const char* n) -> const char* { return std::strcmp(n, "VGPU_HOST_GPU_DEFAULTS") == 0 ? "0" : nullptr; };
  VCHECK(!switch_on(vgpu::hostgpu::r28_env_with("VGPU_HOST_GPU_LAUNCHCOST", d0)));
  const auto zero = [](const char* n) -> const char* { return std::strcmp(n, "VGPU_HOST_GPU_LAUNCHCOST") == 0 ? "0" : nullptr; };
  VCHECK(!switch_on(vgpu::hostgpu::r28_env_with("VGPU_HOST_GPU_LAUNCHCOST", zero)));
  const auto one = [](const char* n) -> const char* { return std::strcmp(n, "VGPU_HOST_GPU_LAUNCHCOST") == 0 ? "1" : nullptr; };
  VCHECK(switch_on(vgpu::hostgpu::r28_env_with("VGPU_HOST_GPU_LAUNCHCOST", one)));
}

VTEST(module_note_holds_only_its_module_generation_and_epoch) {
  int a = 0, b = 0;
  ModuleNote n;
  VCHECK(!n.holds(nullptr, 0, 0));   // (nothing kept)
  n = ModuleNote{&a, 5, 2, 77};
  VCHECK(n.holds(&a, 5, 2));
  VCHECK(!n.holds(&b, 5, 2));   // another registered module (re-registration, alts)
  VCHECK(!n.holds(&a, 6, 2));   // the maps' answers changed (a reset, a module made whole)
  VCHECK(!n.holds(&a, 5, 3));   // a module was unloaded since
  const uint64_t g = g_module_gen.load();
  module_answers_changed();
  VCHECK(g_module_gen.load() == g + 1);
}

VTEST(check_memo_keeps_only_what_passed_with_every_field) {
  CheckMemo m;
  int dev = 0, fn = 0, fn2 = 0;
  CheckKey k;
  k.dev = &dev;
  k.fn = &fn;
  k.epoch = 1;
  k.grid = {4, 1, 1};
  k.block = {128, 1, 1};
  k.shared = 0;
  VCHECK(!m.passed(k));
  m.pass(k);
  VCHECK(m.passed(k));
  // every field the check reads is part of the key
  CheckKey o = k; o.fn = &fn2; VCHECK(!m.passed(o));
  o = k; o.dev = &fn2; VCHECK(!m.passed(o));
  o = k; o.epoch = 2; VCHECK(!m.passed(o));
  o = k; o.grid[2] = 2; VCHECK(!m.passed(o));
  o = k; o.block[1] = 2; VCHECK(!m.passed(o));
  o = k; o.cluster = {2, 1, 1}; VCHECK(!m.passed(o));
  o = k; o.shared = 16; VCHECK(!m.passed(o));
  o = k; o.warp = 64; VCHECK(!m.passed(o));
  o = k; o.nonportable = true; VCHECK(!m.passed(o));
  // a full table: an entry is replaced only by one in the same place; whatever is found equals the key asked
  for (uint32_t g = 1; g < 1000; ++g) {
    CheckKey x = k;
    x.grid[0] = g;
    m.pass(x);
    VCHECK(m.passed(x));
  }
  size_t found = 0;
  for (uint32_t g = 1; g < 1000; ++g) {
    CheckKey x = k;
    x.grid[0] = g;
    found += m.passed(x) ? 1 : 0;
  }
  VCHECK(found > 0 && found <= CheckMemo::kSize);
}

VTEST(slot_notes_keep_only_runtimes_in_range) {
  SlotNotes<int, 4> s;
  int a = 1, b = 2;
  VCHECK(s.get(0) == nullptr);
  s.put(0, &a);
  s.put(3, &b);
  s.put(4, &b);   // (past the table: not kept)
  s.put(-1, &b);
  s.put(1, nullptr);   // (no runtime: not kept)
  VCHECK(s.get(0) == &a);
  VCHECK(s.get(3) == &b);
  VCHECK(s.get(1) == nullptr);
  VCHECK(s.get(4) == nullptr);
  VCHECK(s.get(-1) == nullptr);
}

VTEST(env_note_reads_again_when_the_environment_changes) {
  char x1[] = "VGPU_A=1", x2[] = "B=2", x3[] = "VGPU_A=2";
  char* env1[] = {x1, x2, nullptr};
  int reads = 0;
  EnvNote<int> n;
  const auto rd = [&] { return ++reads; };
  VCHECK(n.get(env1, rd) == 1);
  VCHECK(n.get(env1, rd) == 1);   // unchanged: kept
  VCHECK(reads == 1);
  env1[0] = x3;   // (setenv of an existing name puts a new string in its place)
  VCHECK(n.get(env1, rd) == 2);
  char* env2[] = {x3, x2, x1, nullptr};   // (a new name: a longer array)
  VCHECK(n.get(env2, rd) == 3);
  char* env3[] = {x3, nullptr};   // (unsetenv)
  VCHECK(n.get(env3, rd) == 4);
  VCHECK(n.get(env3, rd) == 4);
  VCHECK(n.get(nullptr, rd) == 5);   // (an empty environment)
  size_t len = 7;
  env_stamp(nullptr, &len);
  VCHECK(len == 0);
}

VTEST(cut_line) {
  CutCounts c;
  c.module_kept = 9;
  c.env_made = 1;
  char line[400];
  cut_line(c, line, sizeof line);
  VCHECK(std::string(line) == "host_gpu_launchcost_cut: on=1 module_kept=9 module_made=0 check_kept=0 check_made=0 slot_kept=0 slot_made=0 env_kept=0 env_made=1 async_kept=0");
}

VTEST_MAIN
