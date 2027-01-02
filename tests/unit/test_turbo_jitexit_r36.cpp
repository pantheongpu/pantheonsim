// Round 36 wave 4 part F (patch 0169, src/sass/jit_exit.hpp): a JIT compile the program does not live long enough to use. The policy (switch, notes, delays) is
// checked by itself; the rest runs this executable as a child process (JXT_CHILD), as a user's program: it asks for one section's compile from a compiler that
// takes JXT_SLEEP seconds before it runs the real one, and ends at once or after JXT_LINGER ms. The parent reads the cache directory afterwards.
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "../../src/sass/jit.hpp"
#include "../../src/sass/tier.hpp"
#include "vgpu/sass/sass.hpp"
#include "vtest.hpp"

namespace fs = std::filesystem;
using namespace vgpu::sass;
namespace je = vgpu::sass::jit::r36je;

namespace {

void dummy_handler(void*, const tier::MOp&, uint32_t) {}
struct FakeProgram {   // a section of eight MOVs and an op with no handler, as in test_jit_cold.cpp
  std::vector<Instr> instrs;
  tier::Program prog;
  explicit FakeProgram(uint64_t salt, const std::string& kinds = "ggggggggx") {
    instrs.resize(kinds.size());
    prog.ops.resize(kinds.size());
    prog.pool.resize(1);
    for (size_t i = 0; i < kinds.size(); ++i) {
      Instr& in = instrs[i];
      in.w.lo = 0x5555000000000000ull + (salt << 16) + i;
      in.w.hi = 0x6666;
      in.op = Op::IADD3;
      tier::MOp& op = prog.ops[i];
      op.ins = &instrs[i];
      op.straight = true;
      op.fn = kinds[i] == 'x' ? nullptr : &dummy_handler;
      op.form = kinds[i] == 'g' ? tier::Form::Mov : tier::Form::None;
      op.unguarded = true;
      op.maxreg = static_cast<uint16_t>(4 + i);
    }
  }
};

// JXT_CHILD=count: the counting, in a process of its own (the manager reads the switch once). Prints what the test compares.
void count_child() {
  if (!jit::requested()) std::exit(4);
  static FakeProgram fp(9);
  const auto u = jit::make_unit(fp.prog, 80);
  const int s0 = u->state.load();
  if (s0 == static_cast<int>(jit::State::Waiting)) u->wait_note(u->wait_for.load());
  const int s1 = u->state.load();
  u->note(0, 8);
  const auto counted = [&] { return static_cast<unsigned long long>(u->counts[0].load()); };
  const auto sampling = counted();   // (while the sample is taken every count is shared at once: the share rule reads them)
  u->note(0, 40000);
  u->sample(50000);   // (four fifths of it generated code: kept; VGPU_JIT_PROFILE=0: no wait before the lookup)
  for (int i = 0; i < 100; ++i) u->note(0, 8);
  const auto part = counted();
  std::vector<std::thread> th;
  for (int t = 0; t < 8; ++t) th.emplace_back([&] { for (int i = 0; i < 1280; ++i) u->note(0, 8); });
  for (auto& t : th) t.join();
  // What the simulator gives a program (attach): the unit, or with `late` a stub that finds its regions when its wait is over; one with none is declined.
  static FakeProgram ga(10), gb(11, "xxxxxxxxx");
  jit::attach(ga.prog, 80);
  jit::attach(gb.prog, 80);
  const auto regions = [](const std::shared_ptr<jit::Unit>& v) { return v ? static_cast<int>(v->regions.size()) : -1; };
  const int a0 = regions(ga.prog.jit), b0 = regions(gb.prog.jit);
  std::vector<std::thread> w;
  for (int t = 0; t < 4; ++t)
    w.emplace_back([&] {
      for (const auto& v : {ga.prog.jit, gb.prog.jit})
        while (v && v->waiting()) v->wait_note(1000);
    });
  for (auto& t : w) t.join();
  const auto st = [](const std::shared_ptr<jit::Unit>& v) { return v ? v->state.load() : -1; };
  // Two sections that take turns, ten instructions at a time (far below a batch): both waits end.
  static FakeProgram gc(12), gd(13);
  jit::attach(gc.prog, 80);
  jit::attach(gd.prog, 80);
  int turns = 0;
  for (; turns < 60000 && (gc.prog.jit->waiting() || gd.prog.jit->waiting()); ++turns)
    for (const auto& v : {gc.prog.jit, gd.prog.jit})
      if (v->waiting()) v->wait_note(10);
  const bool turned = turns < 60000;
  // A section of which 370 per thousand is generated code: kept when it is sampled late (bar 360), declined at its start (400). 350: declined both ways.
  const auto kept = [&](FakeProgram& f, uint32_t n) {
    f.prog.jit->note(0, n);
    f.prog.jit->sample(50000);
    return f.prog.jit->state.load() != static_cast<int>(jit::State::Declined) ? 1 : 0;
  };
  const int k370 = kept(gc, 18500), k350 = kept(gd, 17500);
  std::printf("start=%d then=%d sampling=%llu part=%llu all=%llu a=%d,%d,%d b=%d,%d turns=%d kept=%d,%d\n", s0, s1, sampling, part, counted(), a0, regions(ga.prog.jit), st(ga.prog.jit), b0, st(gb.prog.jit), turned ? 1 : 0, k370, k350);
  std::fflush(stdout);
  std::exit(0);
}

void child() {
  static FakeProgram fp(7);
  if (!jit::requested()) std::exit(4);
  const auto u = jit::make_unit(fp.prog, 80);
  if (!u) std::exit(3);
  u->note(0, 128);   // the lookup, on the worker
  for (int i = 0; i < 2000 && u->state.load() == static_cast<int>(jit::State::Looking); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  u->note(0, 1024);  // the threshold (nothing, when the lookup found the object or a selection on record)
  // The program lives JXT_LINGER ms at most: it ends as soon as the object is there, so a case that waits for one can allow a busy machine a long time.
  const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::atoi(std::getenv("JXT_LINGER")));
  while (!u->ready() && std::chrono::steady_clock::now() < until) std::this_thread::sleep_for(std::chrono::milliseconds(10));
  std::printf("ready=%d compiles=%d put_off=%d adopted=%d\n", u->ready() ? 1 : 0, int(jit::stats().compiles.load()), int(jit::stats().put_off.load()), int(jit::stats().adopted.load()));
  std::fflush(stdout);
  std::exit(0);
}
struct ChildInit {
  ChildInit() {
    if (const char* w = std::getenv("JXT_CHILD"); w && *w) std::strcmp(w, "count") == 0 ? count_child() : child();
  }
} g_child;

struct Box {   // a cache directory and a slow compiler of its own
  fs::path dir;
  Box(const char* name, const char* sleep_s) {
    const char* t = std::getenv("TMPDIR");
    dir = fs::path(t && *t ? t : "/tmp") / ("vgpu-test-jitexit." + std::to_string(::getpid()) + "." + name);
    fs::remove_all(dir);
    fs::create_directories(dir);
    slow(sleep_s);
  }
  ~Box() {
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
  void slow(const char* sleep_s) {   // (a --version query is answered at once; the file must keep its inode's times: another compiler is another key)
    if (!fs::exists(dir / "cxx")) {
      std::ofstream f(dir / "cxx");
      f << "#!/bin/sh\ncase \"$1\" in --version|-dumpmachine) exec c++ \"$@\";; esac\necho \"x$LD_PRELOAD\" >> '" << (dir / "starts").string() << "'\nsleep $(cat '" << (dir / "sleep").string() << "')\nexec c++ \"$@\"\n";
      f.close();
      fs::permissions(dir / "cxx", fs::perms::owner_all);
    }
    std::ofstream(dir / "sleep") << sleep_s << "\n";
  }
  std::string run(const char* sw, int linger_ms, double* wall = nullptr) {
    const std::string cmd = "JXT_CHILD=1 JXT_LINGER=" + std::to_string(linger_ms) + " VGPU_TURBO_JITEXIT='" + sw + "' VGPU_JIT=1 VGPU_JIT_SYNC=0 VGPU_JIT_HOT_PERMILLE=0 VGPU_JIT_LOOKUP_AFTER=128 " +
                            "VGPU_JIT_PROFILE=0 VGPU_JIT_THRESHOLD=1024 VGPU_JIT_MIN_REGION=2 VGPU_JIT_PCH=0 VGPU_QUIET=1 VGPU_JIT_CXX='" + (dir / "cxx").string() + "' VGPU_JIT_CACHE='" +
                            (dir / "cache").string() + "' '" + fs::read_symlink("/proc/self/exe").string() + "'";
    const auto t0 = std::chrono::steady_clock::now();
    std::FILE* p = ::popen(cmd.c_str(), "r");
    std::string out;
    char b[256];
    while (p && std::fgets(b, sizeof b, p)) out += b;   // (to the end of the file: a compiler that kept the program's stdout would hold it up)
    if (p) ::pclose(p);
    if (wall) *wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return out;
  }
  size_t files(const std::string& ext) const {
    size_t n = 0;
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(dir / "cache", ec)) n += e.path().extension() == ext;
    return n;
  }
  size_t starts() const {
    std::ifstream f(dir / "starts");
    size_t n = 0;
    for (std::string l; std::getline(f, l);) ++n;
    return n;
  }
  std::string last_start() const {   // (x and the LD_PRELOAD the compiler was given)
    std::ifstream f(dir / "starts");
    std::string last;
    for (std::string l; std::getline(f, l);) last = l;
    return last;
  }
  bool wait_for(const std::string& ext, double s) const {
    for (int i = 0; i < s * 100; ++i, ::usleep(10000))
      if (files(ext)) return true;
    return false;
  }
};
bool can_run() {
  jit::Engine e(jit::Config{});
  ::setenv("VGPU_JIT", "1", 1);
  const bool ok = jit::requested() && !e.compiler_id().empty();
  if (!ok) std::printf("  (the JIT is off in this build, or no C++ compiler: skipped)\n");
  return ok;
}

}  // namespace

VTEST(jitexit_the_switch_is_off_unless_it_names_something) {
  VCHECK(!je::parse(nullptr).on());
  VCHECK(!je::parse("").on());
  VCHECK(!je::parse("0").on());
  VCHECK(!je::parse("nonsense").on());
  const je::Cfg one = je::parse("1");
  VCHECK(one.detach && one.defer && one.skip && one.batch && one.late == je::kLate && !one.idle && one.wait_ms == 0);
  const je::Cfg some = je::parse("skip,wait=300,idle");
  VCHECK(some.skip && some.idle && !some.detach && !some.defer && some.wait_ms == 300);
  VCHECK_EQ(jit::Config{}.exit.on(), false);
  const je::Cfg count = je::parse("late=5000,batch");
  VCHECK(count.late == 5000 && count.batch && !count.on());
  VCHECK_EQ(je::late_for(count, true, 1000000), 5000u);
  VCHECK_EQ(je::late_for(count, true, 9999), 0u);
  VCHECK_EQ(je::late_bar(400), 360u);
  VCHECK_EQ(je::late_for(count, false, 1000000), 0u);
  VCHECK_EQ(je::late_for(je::parse(nullptr), true, 1000000), 0u);
}

VTEST(jitexit_notes_add_up_and_a_damaged_one_is_none) {
  je::Note t = je::note_add({}, 700);
  t = je::note_add(t, 400);
  VCHECK_EQ(t.n, 2u);
  VCHECK_EQ(t.ms, 700u);   // (the longest)
  const je::Note back = je::note_parse(je::note_text(t));
  VCHECK(back.n == 2 && back.ms == 700);
  for (const char* bad : {"", "VJTRY1", "VJTRY1 3", "VJTRY2 3 4", "garbage", "VJTRY1 1 99999999999"}) VCHECK_EQ(je::note_parse(bad).n, 0u);
}

VTEST(jitexit_the_plan) {
  const je::Cfg skip = je::parse("skip"), all = je::parse("1"), detach = je::parse("detach"), defer = je::parse("defer");
  VCHECK_EQ(je::plan(skip, {}, 2000).delay_ms, 0u);                   // never tried: at once
  VCHECK_EQ(je::plan(skip, {1, 1000}, 2000).delay_ms, 1251u);         // cut off after 1 s: not before a program a quarter longer
  VCHECK(!je::plan(skip, {1, 1000}, 2000).at_exit);
  VCHECK_EQ(je::plan(detach, {5, 1000}, 2000).delay_ms, 0u);
  VCHECK(je::plan(all, {}, 2000).delay_ms == 2000 && je::plan(all, {}, 2000).at_exit);
  VCHECK(je::plan(all, {1, 9000}, 2000).delay_ms == 2000 && je::plan(all, {1, 9000}, 2000).at_exit);   // one detached compile lost: once more
  VCHECK(je::plan(all, {2, 9000}, 2000).delay_ms == 11251 && !je::plan(all, {2, 9000}, 2000).at_exit);  // they do not survive here
  VCHECK(je::plan(defer, {}, 2000).delay_ms == 2000 && !je::plan(defer, {}, 2000).at_exit);
}

VTEST(jitexit_a_section_starts_on_the_plain_loop_and_its_counts_come_in_batches) {
  if (!can_run()) return;
  Box b("count", "0");
  const auto run = [&](const char* sw) {
    // (nothing here reaches the lookup, a million instructions)
    const std::string cmd = std::string("JXT_CHILD=count VGPU_TURBO_JITEXIT='") + sw + "' VGPU_JIT=1 VGPU_JIT_SYNC=0 VGPU_JIT_PROFILE=0 VGPU_JIT_MIN_REGION=2 VGPU_QUIET=1 VGPU_JIT_CACHE='" + (b.dir / "cache").string() + "' '" +
                            fs::read_symlink("/proc/self/exe").string() + "'";
    std::FILE* p = ::popen(cmd.c_str(), "r");
    char l[256] = {};
    if (p && !std::fgets(l, sizeof l, p)) l[0] = 0;
    if (p) ::pclose(p);
    return std::string(l);
  };
  const std::string idle = std::to_string(static_cast<int>(jit::State::Idle)), wait = std::to_string(static_cast<int>(jit::State::Waiting));
  // 800 instructions of the first thread, then 10,240 each of eight: shared at once without the switch; with it in batches of 1,024, the 800 not yet.
  VCHECK_EQ(run("0"), "start=" + idle + " then=" + idle + " sampling=8 part=40808 all=122728 a=1,1," + idle + " b=-1,-1 turns=1 kept=0,0\n");
  VCHECK_EQ(run("late,batch"), "start=" + wait + " then=" + idle + " sampling=8 part=40008 all=121928 a=0,1," + idle + " b=0," + std::to_string(static_cast<int>(jit::State::Declined)) + " turns=1 kept=1,0\n");
}

VTEST(jitexit_off_a_compile_running_at_the_exit_is_killed_and_started_again_by_the_next_run) {
  if (!can_run()) return;
  Box b("off", "3");
  for (int i = 1; i <= 2; ++i) {
    VCHECK(b.run("0", 100).find("ready=0") != std::string::npos);
    VCHECK_EQ(b.starts(), size_t(i));
    VCHECK(b.files(".so") == 0 && b.files(".fin") == 0 && b.files(".try") == 0);
    VCHECK_EQ(b.files(".sel"), 1u);
  }
}

VTEST(jitexit_a_detached_compile_ends_after_the_process_and_the_next_run_installs_its_object) {
  if (!can_run()) return;
  Box b("detach", "1.5");
  double wall = 0;
  VCHECK(b.run("detach", 100, &wall).find("ready=0") != std::string::npos);
  VCHECK(wall < 1.4);            // the program did not wait, and nothing of its output was held open
  VCHECK_EQ(b.files(".so"), 0u);
  VCHECK(b.wait_for(".fin", 30));
  ::usleep(100000);
  VCHECK(b.run("detach", 0).find("ready=1 compiles=0 put_off=0 adopted=1") != std::string::npos);
  VCHECK(b.files(".so") == 1 && b.files(".sum") == 1 && b.files(".fin") == 0 && b.files(".cpp") == 0);
  VCHECK_EQ(b.starts(), 1u);
  VCHECK(b.run("0", 0).find("ready=1 compiles=0 put_off=0 adopted=0") != std::string::npos);   // (an object like any other: the switch is not needed to use it)
}

VTEST(jitexit_a_run_while_a_detached_compile_goes_on_does_not_start_another_and_its_exit_does_not_wait) {
  if (!can_run()) return;
  Box b("twice", "2.5");
  b.run("detach", 100);
  double wall = 0;
  VCHECK(b.run("detach", 100, &wall).find("ready=0") != std::string::npos);
  VCHECK(wall < 1.5);
  VCHECK_EQ(b.starts(), 1u);
  VCHECK(b.run("detach", 90000).find("ready=1 compiles=0") != std::string::npos);   // (one that lives long enough gets it when it is done)
  VCHECK_EQ(b.starts(), 1u);
}

VTEST(jitexit_a_compiler_that_may_outlive_the_program_does_not_carry_its_preloaded_libraries) {
  if (!can_run()) return;
  const char* had = std::getenv("LD_PRELOAD");
  const std::string old = had ? had : "", with = old.empty() ? "libm.so.6" : old + ":libm.so.6";
  Box off("preload-off", "0"), on("preload-on", "0");
  ::setenv("LD_PRELOAD", with.c_str(), 1);
  off.run("0", 4000);
  on.run("detach", 4000);
  had ? ::setenv("LD_PRELOAD", old.c_str(), 1) : ::unsetenv("LD_PRELOAD");
  VCHECK_EQ(off.last_start(), "x" + with);
  VCHECK_EQ(on.last_start(), std::string("x"));
}

VTEST(jitexit_a_deferred_compile_starts_at_the_exit) {
  if (!can_run()) return;
  Box b("defer", "0");
  VCHECK(b.run("1", 100).find("ready=0 compiles=0 put_off=1") != std::string::npos);
  VCHECK(b.wait_for(".fin", 30));
  VCHECK_EQ(b.starts(), 1u);
  ::usleep(100000);
  VCHECK(b.run("1", 0).find("ready=1 compiles=0 put_off=0 adopted=1") != std::string::npos);
  VCHECK(b.files(".so") == 1 && b.files(".try") == 0);   // (it finished: the attempt is forgotten)
}

VTEST(jitexit_a_deferred_compile_starts_in_a_program_that_lives_long_enough) {
  if (!can_run()) return;
  Box b("long", "0");
  VCHECK(b.run("1", 90000).find("ready=1 compiles=1 put_off=1") != std::string::npos);
  VCHECK(b.files(".so") == 1 && b.files(".fin") == 0);
}

VTEST(jitexit_skip_does_not_repeat_a_compile_that_was_cut_off) {
  if (!can_run()) return;
  Box b("skip", "3");
  b.run("skip", 800);
  VCHECK_EQ(b.starts(), 1u);
  VCHECK_EQ(b.files(".try"), 1u);
  b.run("skip", 300);            // no longer than the first: no compile
  b.run("skip", 300);
  VCHECK_EQ(b.starts(), 1u);
  b.slow("0");
  VCHECK(b.run("skip", 90000).find("ready=1 compiles=1 put_off=1") != std::string::npos);   // a longer one compiles, and the note goes
  VCHECK(b.files(".so") == 1 && b.files(".try") == 0);
}

VTEST(jitexit_a_damaged_left_object_is_compiled_again) {
  if (!can_run()) return;
  Box b("bad", "1");
  b.run("detach", 100);
  VCHECK(b.wait_for(".fin", 30));
  ::usleep(100000);
  for (const auto& e : fs::directory_iterator(b.dir / "cache"))
    if (e.path().extension() == ".fin") fs::resize_file(e.path(), 100);
  VCHECK(b.run("detach", 90000).find("ready=1 compiles=1") != std::string::npos);
  VCHECK_EQ(b.starts(), 2u);
}

VTEST_MAIN
