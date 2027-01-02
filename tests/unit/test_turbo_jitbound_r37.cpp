// Round 37 part S (patch 0212, src/sass/jit_exit.hpp, docs/jitexit-r37.md): the bounded form of a compile that goes on after its program. The rules are checked by themselves; the
// rest runs this executable as a child process (JXB_CHILD), as test_turbo_jitexit_r36.cpp does: a program that asks for one section's compile from a slow
// compiler and ends. The parent then reads the cache directory and /proc.
#include <dirent.h>
#include <sched.h>
#include <signal.h>
#include <sys/file.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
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
using Clock = std::chrono::steady_clock;

namespace {

double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }
void dummy_handler(void*, const tier::MOp&, uint32_t) {}

// JXB_CHILD=<salt of the section>[,sigterm][,hang]: asks for the compile, waits JXB_LINGER ms, ends (hang: waits to be killed).
void child(const char* what) {
  if (!jit::requested()) std::exit(4);
  if (std::strstr(what, "sigterm")) ::signal(SIGTERM, SIG_IGN), ::signal(SIGPIPE, SIG_IGN);
  static std::vector<Instr> instrs(9);
  static tier::Program prog;
  prog.ops.resize(9);
  prog.pool.resize(1);
  for (size_t i = 0; i < 9; ++i) {
    instrs[i].w.lo = 0x5555000000000000ull + (std::strtoull(what, nullptr, 10) << 16) + i;
    instrs[i].w.hi = 0x6666;
    instrs[i].op = Op::IADD3;
    tier::MOp& op = prog.ops[i];
    op.ins = &instrs[i];
    op.straight = true;
    op.fn = i == 8 ? nullptr : &dummy_handler;
    op.form = i == 8 ? tier::Form::None : tier::Form::Mov;
    op.unguarded = true;
    op.maxreg = static_cast<uint16_t>(4 + i);
  }
  const auto u = jit::make_unit(prog, 80);
  if (!u) std::exit(3);
  u->note(0, 128);
  for (int i = 0; i < 2000 && u->state.load() == static_cast<int>(jit::State::Looking); ++i) ::usleep(1000);
  ::usleep(20000);
  u->note(0, 1024);
  ::usleep(1000u * static_cast<unsigned>(std::atoi(std::getenv("JXB_LINGER"))));
  if (std::strstr(what, "hang")) ::pause();
  std::printf("ready=%d compiles=%d adopted=%d\n", u->ready() ? 1 : 0, int(jit::stats().compiles.load()), int(jit::stats().adopted.load()));
  std::fflush(stdout);
  std::exit(0);
}
struct ChildInit {
  ChildInit() {
    if (const char* w = std::getenv("JXB_CHILD"); w && *w) child(w);
  }
} g_child;

struct Proc {
  std::string pid, comm, cmd, cwd;
  int policy = -1, nice = 0;
  std::vector<std::string> fds;
};

struct Box {
  fs::path dir;
  Box(const char* name, const char* sleep_s) {
    const char* t = std::getenv("TMPDIR");
    dir = fs::path(t && *t ? t : "/tmp") / ("vgpu-test-jitbound." + std::to_string(::getpid()) + "." + name);
    fs::remove_all(dir);
    fs::create_directories(dir);
    std::ofstream f(dir / "cxx");   // (the real compiler after a sleep; a --version query is answered at once)
    f << "#!/bin/sh\ncase \"$1\" in --version|-dumpmachine) exec c++ \"$@\";; esac\necho x >> '" << (dir / "starts").string() << "'\nsleep $(cat '" << (dir / "sleep").string() << "')\nexec c++ \"$@\"\n";
    f.close();
    fs::permissions(dir / "cxx", fs::perms::owner_all);
    std::ofstream(dir / "sleep") << sleep_s << "\n";
  }
  ~Box() {
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
  std::string cmd(const char* sw, const std::string& what, int linger_ms, const char* more = "") const {
    // (what this test runs under must not decide it: CI is set in CI)
    return "env -u CI -u GITHUB_ACTIONS -u JENKINS_URL -u TF_BUILD -u TEAMCITY_VERSION -u SLURM_JOB_ID JXB_CHILD=" + what + " JXB_LINGER=" + std::to_string(linger_ms) + " VGPU_TURBO_JITEXIT='" + sw +
           "' VGPU_JIT=1 VGPU_JIT_SYNC=0 VGPU_JIT_HOT_PERMILLE=0 VGPU_JIT_LOOKUP_AFTER=128 VGPU_JIT_PROFILE=0 VGPU_JIT_THRESHOLD=1024 VGPU_JIT_MIN_REGION=2 VGPU_JIT_PCH=0 VGPU_QUIET=1 VGPU_JIT_CXX='" +
           (dir / "cxx").string() + "' VGPU_JIT_CACHE='" + (dir / "cache").string() + "' " + more + " '" + fs::read_symlink("/proc/self/exe").string() + "'";
  }
  std::string run(const char* sw, const std::string& what, int linger_ms, const char* more = "") const {
    std::FILE* p = ::popen(cmd(sw, what, linger_ms, more).c_str(), "r");
    std::string out;
    char b[256];
    while (p && std::fgets(b, sizeof b, p)) out += b;
    if (p) ::pclose(p);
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
  // The processes that name this box on their command line, or run in it.
  std::vector<Proc> procs() const {
    std::vector<Proc> r;
    const std::string me = std::to_string(::getpid());
    for (const auto& e : fs::directory_iterator("/proc")) {
      Proc p;
      p.pid = e.path().filename().string();
      if (p.pid.find_first_not_of("0123456789") != std::string::npos || p.pid == me) continue;
      std::ifstream c(e.path() / "cmdline");
      std::getline(c, p.cmd, '\1');
      std::error_code ec;
      p.cwd = fs::read_symlink(e.path() / "cwd", ec).string();
      if (p.cmd.find(dir.string()) == std::string::npos && p.cwd.find(dir.string()) == std::string::npos) continue;
      std::ifstream n(e.path() / "comm");
      std::getline(n, p.comm);
      const pid_t id = static_cast<pid_t>(std::strtol(p.pid.c_str(), nullptr, 10));
      p.policy = ::sched_getscheduler(id);
      p.nice = ::getpriority(PRIO_PROCESS, static_cast<id_t>(id));
      for (const auto& f : fs::directory_iterator(e.path() / "fd", ec)) p.fds.push_back(fs::read_symlink(f.path(), ec).string());
      r.push_back(p);
    }
    return r;
  }
  double gone_after(double limit) const {   // how long until none of them is left
    const auto t = Clock::now();
    double at = 0;
    for (int none = 0; none < 10 && since(t) < limit;) {   // (ten looks in a row: a process between its fork and its exec names nothing)
      if (!procs().empty()) none = 0;
      else if (none++ == 0) at = since(t);
      ::usleep(20000);
    }
    return procs().empty() ? at : since(t);
  }
  bool clean() const { return files(".so") == 0 && files(".fin") == 0 && files(".cpp") == 0; }
};
bool can_run() {
  jit::Engine e(jit::Config{});
  ::setenv("VGPU_JIT", "1", 1);
  const bool ok = jit::requested() && !e.compiler_id().empty();
  if (!ok) std::printf("  (the JIT is off in this build, or no C++ compiler: skipped)\n");
  return ok;
}

std::map<std::string, std::string> g_env;
const char* fake_env(const char* n) {
  const auto it = g_env.find(n);
  return it == g_env.end() ? nullptr : it->second.c_str();
}

}  // namespace

VTEST(jitbound_the_words) {
  const je::Cfg b = je::parse("bounded");
  VCHECK(b.detach && b.defer && b.skip && b.batch && b.late == je::kLate && b.ask && b.adopt && !b.idle);
  VCHECK(b.cap_s == je::kCap && b.most == je::kMost);
  const je::Cfg c = je::parse("cap=2,bounded,most=1");
  VCHECK(c.cap_s == 2 && c.most == 1);
  VCHECK(je::parse("bounded,cap=9").cap_s == 9);
  VCHECK(je::parse("most=99").most == je::kMostMax && je::parse("most=0").most == 1);
  const je::Cfg one = je::parse("1");   // (round 36's form is as it was)
  VCHECK(one.detach && one.cap_s == 0 && !one.ask && !b.busy && je::parse("bounded,busy").busy);
  VCHECK(!je::parse("0").on() && !je::parse("cap=5,ask").on());
}

VTEST(jitbound_the_value_when_not_set) {
  VCHECK(je::value(nullptr, false) == je::kDefault);
  VCHECK(je::value(nullptr, true) == nullptr);   // (VGPU_HOST_GPU_DEFAULTS=0)
  VCHECK_EQ(std::string(je::value("0", false)), "0");
  VCHECK_EQ(std::string(je::value("1", true)), "1");   // (what is set counts)
}

VTEST(jitbound_where_nothing_is_left) {
  g_env.clear();
  VCHECK(je::stays_out(fake_env, 100, 50) == nullptr);
  VCHECK(je::stays_out(fake_env, 1, 0) != nullptr);
  VCHECK(je::stays_out(fake_env, 7, 1) != nullptr);
  for (const char* n : {"CI", "GITHUB_ACTIONS", "SLURM_JOB_ID", "PBS_JOBID", "LSB_JOBID"}) {
    g_env = {{n, "17"}};
    VCHECK(je::stays_out(fake_env, 100, 50) != nullptr);
    g_env = {{n, ""}};
    VCHECK(je::stays_out(fake_env, 100, 50) == nullptr);
  }
  g_env = {{"CI", "false"}};
  VCHECK(je::stays_out(fake_env, 100, 50) == nullptr);
  g_env = {{"PMIX_RANK", "0"}};   // (rank 0 is a rank)
  VCHECK(je::stays_out(fake_env, 100, 50) != nullptr);
  const je::Cfg in = je::in_place(je::parse("bounded"), "x");
  VCHECK(!in.detach && in.adopt && in.defer && in.skip && in.batch && in.late == je::kLate && in.stays);
  VCHECK(je::in_place(je::parse("bounded"), nullptr).detach);
  VCHECK(je::in_place(je::parse("1"), "x").detach);   // (only with `ask`)
}

VTEST(jitbound_what_fits) {
  const je::Cfg c = je::parse("detach,cap=4"), none = je::parse("detach");
  VCHECK(je::fits(none, 1000000, 0));
  VCHECK(je::fits(c, 3750, 0) && !je::fits(c, 3751, 0));   // (a quarter over the 3 s that a cap of 4 leaves)
  VCHECK(je::fits(c, 7750, 4000) && !je::fits(c, 7751, 4000));
  VCHECK(je::fits(c, 100, 90000));
}

VTEST(jitbound_the_end_begins_before_the_cap) {
  VCHECK_EQ(je::usable_ms(5), 4000u);
  VCHECK_EQ(je::usable_ms(2), 1000u);
  VCHECK_EQ(je::usable_ms(1), 500u);
  VCHECK_EQ(je::usable_ms(0), 0u);
  const std::string five = je::bounded_script(5), one = je::bounded_script(1);
  VCHECK(five.find("at most 5 s after") != std::string::npos && five.find("sleep 4;") != std::string::npos && five.find("sleep 0.500;") != std::string::npos);
  VCHECK(one.find("at most 1 s after") != std::string::npos && one.find("sleep 0.500;") != std::string::npos && one.find("sleep 0.250;") != std::string::npos);
}

VTEST(jitbound_a_compile_that_did_not_fit_starts_earlier_in_the_next_run) {
  const je::Cfg c = je::parse("bounded,cap=5");
  VCHECK_EQ(je::plan(c, {}, 2000).delay_ms, 2000u);              // never tried: as round 36's
  VCHECK_EQ(je::plan(c, {1, 9000, 7000}, 2000).delay_ms, 3300u);   // 3.8 s of 7 are over 3.2 (four fifths of the 4 that a cap of 5 leaves): 5.7 s beside the program
  VCHECK(je::plan(c, {1, 9000, 7000}, 2000).at_exit);
  VCHECK_EQ(je::plan(c, {1, 5000, 7000}, 2000).delay_ms, 1u);    // not before the lookup
  VCHECK_EQ(je::plan(c, {1, 9000, 3000}, 2000).delay_ms, 2000u);   // it fits, and what was left was killed: once more
  VCHECK(je::plan(c, {1, 3000, 16000}, 2000).delay_ms == 3751 && !je::plan(c, {1, 3000, 16000}, 2000).at_exit);   // cannot fit after a run of that length: not tried again
  VCHECK(je::plan(c, {2, 9000, 7000}, 2000).delay_ms == 11251 && !je::plan(c, {2, 9000, 7000}, 2000).at_exit);
  VCHECK_EQ(je::plan(je::parse("1"), {1, 9000, 7000}, 2000).delay_ms, 2000u);   // (without a cap nothing of this)
  const je::Note n = je::note_parse(je::note_text(je::note_add({1, 500, 7000}, 400)));
  VCHECK(n.n == 2 && n.ms == 500 && n.need == 7000);
  VCHECK_EQ(je::note_parse("VJTRY1 1 700\n").need, 0u);   // (a note of before)
}

VTEST(jitbound_a_compile_that_ends_in_time_is_installed_by_the_next_run) {
  if (!can_run()) return;
  Box b("intime", "1");
  VCHECK(b.run("detach,cap=120,busy", "1", 100).find("ready=0") != std::string::npos);   // (a cap far off: the machine may be busy)
  VCHECK(!b.procs().empty());
  VCHECK(b.gone_after(130) < 118);
  VCHECK(b.files(".fin") == 1 && b.files(".cpp") == 0 && b.files(".so") == 0);
  VCHECK(b.run("detach,cap=120,busy", "1", 0).find("ready=1 compiles=0 adopted=1") != std::string::npos);
  VCHECK(b.files(".so") == 1 && b.files(".fin") == 0);
  VCHECK_EQ(b.starts(), 1u);
}

VTEST(jitbound_a_compile_in_a_program_that_lives_is_as_before) {
  if (!can_run()) return;
  Box b("lives", "0");
  VCHECK(b.run("detach,cap=1", "1", 8000).find("ready=1 compiles=1 adopted=0") != std::string::npos);
  VCHECK(b.files(".so") == 1 && b.files(".fin") == 0 && b.files(".cpp") == 0);
  VCHECK(b.procs().empty());
}

VTEST(jitbound_the_cap_ends_what_is_not_done) {
  if (!can_run()) return;
  Box b("cap", "60");
  b.run("detach,cap=2", "1", 100);
  VCHECK(!b.procs().empty());
  const double s = b.gone_after(30);
  VCHECK(s > 0.5 && s < 2.5);
  VCHECK(b.clean());
  // A program that ignores SIGTERM and SIGPIPE does not pass that on.
  b.run("detach,cap=1", "2,sigterm", 100);
  VCHECK(!b.procs().empty());
  VCHECK(b.gone_after(30) < 10.0);
  VCHECK(b.clean());
}

// Every CPU has two busy loops and the compiler is one more: the cap is kept all the same, and nothing of the compile stays. (At SCHED_IDLE what was killed stayed for seconds.)
VTEST(jitbound_the_cap_holds_where_every_cpu_is_busy) {
  if (!can_run()) return;
  Box b("busy", "0");
  std::ofstream(b.dir / "cxx") << "#!/bin/sh\ncase \"$1\" in --version|-dumpmachine) exec c++ \"$@\";; esac\necho x >> '" << (b.dir / "starts").string() << "'\nwhile :; do :; done\n";
  std::vector<pid_t> loops;
  for (long i = 0; i < 2 * ::sysconf(_SC_NPROCESSORS_ONLN); ++i) {
    const pid_t p = ::fork();
    if (p == 0) {
      ::prctl(PR_SET_PDEATHSIG, SIGKILL);
      for (volatile unsigned x = 0;; x = x + 1) {
      }
    }
    if (p > 0) loops.push_back(p);
  }
  const auto compiler = [&] {   // the state letter of the compiler (/proc/<pid>/stat), 0 without one
    for (const Proc& q : b.procs())
      if (q.cmd.find("vgpu-jit") == std::string::npos && q.cmd.find((b.dir / "cxx").string()) != std::string::npos) {
        std::ifstream f("/proc/" + q.pid + "/stat");
        std::string l;
        std::getline(f, l);
        if (const size_t at = l.rfind(')'); at != std::string::npos && at + 2 < l.size()) return l[at + 2];
      }
    return char{0};
  };
  b.run("detach,cap=12", "9", 300);   // (it is stopped while the loops run ..)
  bool stopped = false, went_on = false;
  double free_for = 0;   // how long CPUs were free in a row, s (another test may keep the machine full)
  for (const auto t = Clock::now(); since(t) < 5 && !stopped;) ::usleep(20000), stopped = compiler() == 'T';
  VCHECK(stopped);
  for (pid_t p : loops) ::kill(p, SIGSTOP);
  for (auto t = Clock::now(), f = t; since(t) < 8 && !went_on && free_for < 3;) {   // (.. and goes on once CPUs are free)
    ::usleep(20000);
    went_on = compiler() == 'R';
    std::ifstream l("/proc/loadavg");
    std::string a, d, r;
    l >> a >> a >> d >> r;
    if (std::strtol(r.c_str(), nullptr, 10) > ::sysconf(_SC_NPROCESSORS_ONLN)) f = Clock::now();
    free_for = since(f);
  }
  std::printf("  stopped %d, went on %d\n", stopped, went_on);
  VCHECK(went_on || free_for < 3);
  for (pid_t p : loops) ::kill(p, SIGCONT);
  VCHECK(b.gone_after(40) < 12.2 && b.clean());
  VCHECK(je::bounded_script(3).find("trap '' HUP PIPE") != std::string::npos);
  // (A program may end just after its compile was stopped: the kernel sends such a group SIGHUP and SIGCONT. Here the same by hand: it has to stay, and to be stopped again.)
  b.run("detach,cap=6", "8", 300);
  for (const auto t = Clock::now(); since(t) < 4 && compiler() != 'T';) ::usleep(20000);
  for (const Proc& q : b.procs()) {
    const pid_t id = static_cast<pid_t>(std::strtol(q.pid.c_str(), nullptr, 10));
    if (::getpgid(id) != ::getpgrp()) ::kill(id, SIGHUP), ::kill(id, SIGCONT);
  }
  ::usleep(900000);
  VCHECK_EQ(compiler(), 'T');
  VCHECK(b.gone_after(20) < 6.2 && b.clean());
  for (int i = 0; i < 3; ++i) {
    b.run("detach,cap=3", std::to_string(i + 1), 300);
    VCHECK(!b.procs().empty());
    const double s = b.gone_after(30);
    std::printf("  ended after %.2f s (cap 3 s)\n", s);
    VCHECK(s > 1.0 && s < 3.2);   // (0.2: this test's own look at /proc is late too)
    VCHECK(b.clean());
  }
  for (pid_t p : loops) ::kill(p, SIGKILL);
  for (pid_t p : loops) ::waitpid(p, nullptr, 0);
}

// A program confined to two CPUs (taskset, a cpuset): two busy loops fill them, and its compile is stopped although the machine has free ones.
VTEST(jitbound_a_program_confined_to_some_cpus_fills_those) {
  if (!can_run()) return;
  cpu_set_t was, two;
  CPU_ZERO(&two);
  if (::sched_getaffinity(0, sizeof was, &was) != 0 || CPU_COUNT(&was) < 4) {
    std::printf("  (fewer than 4 CPUs: not run)\n");
    return;
  }
  for (int c = 0; c < CPU_SETSIZE && CPU_COUNT(&two) < 2; ++c)
    if (CPU_ISSET(c, &was)) CPU_SET(c, &two);
  Box b("cpuset", "60");
  VCHECK_EQ(::sched_setaffinity(0, sizeof two, &two), 0);
  pid_t loops[2];
  for (pid_t& p : loops)
    if ((p = ::fork()) == 0) {
      ::prctl(PR_SET_PDEATHSIG, SIGKILL);
      for (volatile unsigned x = 0;; x = x + 1) {
      }
    }
  b.run("detach,cap=6", "1", 100);
  bool stopped = false;
  for (const auto t = Clock::now(); since(t) < 4 && !stopped;) {
    ::usleep(20000);
    for (const Proc& q : b.procs())
      if (q.cmd.find("vgpu-jit") == std::string::npos && q.cmd.find((b.dir / "cxx").string()) != std::string::npos) {
        std::ifstream f("/proc/" + q.pid + "/stat");
        std::string l;
        std::getline(f, l);
        const size_t at = l.rfind(')');
        stopped = stopped || (at != std::string::npos && at + 2 < l.size() && l[at + 2] == 'T');
      }
  }
  VCHECK(stopped);
  VCHECK(b.gone_after(20) < 6.2 && b.clean());
  for (pid_t p : loops) ::kill(p, SIGKILL), ::waitpid(p, nullptr, 0);
  ::sched_setaffinity(0, sizeof was, &was);
}

VTEST(jitbound_what_is_left_holds_nothing_of_the_program_and_only_the_compiler_is_nice) {
  if (!can_run()) return;
  Box b("holds", "4");
  const std::string mine = (b.dir / "mine").string();
  std::ofstream(mine) << "x";
  // (the program has a file of its own open, and its output is a pipe that must end with it)
  const auto t = Clock::now();
  std::FILE* p = ::popen(("exec 8< '" + mine + "'; cd '" + b.dir.string() + "'; " + b.cmd("detach,cap=120,busy", "1", 200)).c_str(), "r");
  char l[256];
  while (p && std::fgets(l, sizeof l, p)) {
  }
  if (p) ::pclose(p);
  VCHECK(since(t) < 3.5);
  // A process that is just starting has libc open for a moment, or is `nice` that has not lowered itself yet. What was really inherited, or never set, is there at every look: one clean look of 20 will do.
  const int own = ::getpriority(PRIO_PROCESS, 0);
  std::string wrong;
  for (int look = 0; look < 20; ++look) {
    if (look) ::usleep(25000);
    wrong.clear();
    bool told = false;
    int shells = 0, compilers = 0;
    for (const Proc& q : b.procs()) {
      const auto bad = [&](const std::string& what) { wrong += "  " + q.pid + " (" + q.comm + ") " + what + "\n"; };
      const bool shell = q.cmd.find("vgpu-jit") != std::string::npos, compiler = !shell && q.cmd.find((b.dir / "cxx").string()) != std::string::npos;
      if (q.policy != SCHED_OTHER) bad("has scheduling class " + std::to_string(q.policy));
      if (shell && q.nice != own) bad("is a shell at nice " + std::to_string(q.nice));
      if (compiler && q.nice != std::max(own, je::kNice)) bad("is a compiler at nice " + std::to_string(q.nice));
      shells += shell;
      compilers += compiler;
      if (q.cwd != (b.dir / "cache").string()) bad("runs in " + q.cwd);
      told = told || (q.cmd.find("PantheonSim") != std::string::npos && q.cmd.find("VGPU_TURBO_JITEXIT=0") != std::string::npos);
      for (const std::string& f : q.fds)
        if (!(f == "/dev/null" || f.rfind("pipe:", 0) == 0 || f.find(".lock") != std::string::npos || f == (b.dir / "cxx").string())) bad("holds " + f);
    }
    if (!told) wrong += "  no process says what it is and how to turn it off\n";
    if (shells < 1 || compilers < 1) wrong += "  " + std::to_string(shells) + " shells, " + std::to_string(compilers) + " compilers\n";
    if (wrong.empty()) break;
  }
  if (!wrong.empty()) std::printf("%s", wrong.c_str());
  VCHECK(wrong.empty());
  VCHECK(b.gone_after(130) < 118);
}

VTEST(jitbound_a_program_that_is_killed_leaves_nothing) {
  if (!can_run()) return;
  Box b("killed", "60");
  const pid_t pid = ::fork();
  if (pid == 0) {
    const std::string c = "exec " + b.cmd("detach,cap=120,busy", "1,hang", 0) + " > /dev/null";
    ::execl("/bin/sh", "sh", "-c", c.c_str(), nullptr);
    ::_exit(127);
  }
  for (int i = 0; i < 1000 && b.starts() == 0; ++i) ::usleep(10000);
  VCHECK_EQ(b.starts(), 1u);
  ::kill(pid, SIGKILL);
  ::waitpid(pid, nullptr, 0);
  VCHECK(b.gone_after(20) < 5.0);
  VCHECK(b.clean());
}

VTEST(jitbound_no_more_than_most_go_on_at_a_time) {
  if (!can_run()) return;
  Box b("most", "3");
  const auto shells = [&] {
    size_t n = 0;
    for (const Proc& q : b.procs()) n += q.cmd.find("PantheonSim") != std::string::npos && q.cmd.find("vgpu-jit") != std::string::npos;
    return n;
  };
  b.run("detach,cap=120,most=1,busy", "1", 100);
  VCHECK(shells() >= 1);
  b.run("detach,cap=120,most=1,busy", "2", 100);   // (its compile was at work when it ended, and is ended)
  VCHECK_EQ(b.starts(), 2u);
  b.run("defer,detach,cap=120,most=1,busy", "3", 0);   // (one that would start at the exit does not start)
  VCHECK_EQ(b.starts(), 2u);
  VCHECK(b.gone_after(130) < 118);
  VCHECK_EQ(b.files(".fin"), 1u);
  VCHECK_EQ(b.files(".cpp"), 0u);
}

VTEST(jitbound_in_ci_nothing_is_left_and_what_others_left_is_used) {
  if (!can_run()) return;
  Box b("ci", "1");
  VCHECK(b.run("bounded", "1", 0, "CI=true").find("ready=0") != std::string::npos);
  VCHECK(b.procs().empty());
  VCHECK_EQ(b.starts(), 0u);
  b.run("bounded,cap=120,busy", "1", 0);
  VCHECK(b.gone_after(130) < 118);
  VCHECK_EQ(b.files(".fin"), 1u);
  VCHECK(b.run("bounded", "1", 0, "CI=true").find("ready=1 compiles=0 adopted=1") != std::string::npos);
}

VTEST_MAIN
