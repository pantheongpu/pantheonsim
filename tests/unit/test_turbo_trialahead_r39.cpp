// Round 39 part a (patch 0257, docs/load1-r39.md): VGPU_HOST_GPU_TRIALAHEAD (vgpu/host_gpu_r39_trialahead.hpp). The switch, which kernels are asked for, what a
// helper's end means, the batches (each kernel once, marks, the files gone, one per history), the give-up rules, the exit, and a child that does not
// outlive the thread that started it. No driver, no card: the "helper" is /bin/sh.
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

#include "vgpu/host_gpu_r39_trialahead.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

namespace {
const char* g_sw = nullptr;
const char* g_defaults = nullptr;
const char* fake(const char* n) { return !std::strcmp(n, "VGPU_HOST_GPU_TRIALAHEAD") ? g_sw : !std::strcmp(n, "VGPU_HOST_GPU_DEFAULTS") ? g_defaults : nullptr; }

const char* const kText = ".version 8.0\n.target sm_86\n.address_size 64\n\n.visible .entry one(\n.param .u64 p\n)\n{\nret;\n}\n\n.visible .entry two(\n.param .u64 p\n)\n{\nret;\n}\n";

std::string temp() {
  char d[] = "/tmp/trialahead.XXXXXX";
  return ::mkdtemp(d);
}
size_t count(const std::string& dir) {
  size_t n = 0;
  if (DIR* d = ::opendir(dir.c_str())) {
    while (dirent* e = ::readdir(d)) n += e->d_name[0] != '.';
    ::closedir(d);
  }
  return n;
}
r39ta::Ahead::Setup setup(const std::string& dir, const std::string& script, bool room = true) {
  r39ta::Ahead::Setup s;
  s.dir = dir;
  s.tag = "-1-86";
  s.room = [room] { return room; };
  s.text = [](const std::string& own) { return own; };
  s.start = [script](const std::vector<std::string>& files) {
    std::vector<std::string> a = {"/bin/sh", "-c", script, "sh"};
    a.insert(a.end(), files.begin(), files.end());
    return r39ta::spawn(a, {"PATH=/usr/bin:/bin"});
  };
  return s;
}
r39ta::Ahead::Own own() { return std::make_shared<const std::string>(kText); }
bool gone(pid_t p) {
  for (int i = 0; i < 400; ++i) {
    if (::kill(p, 0) != 0) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  return false;
}
}  // namespace

VTEST(trialahead_switch_and_limits) {
  for (const auto& [v, want] : std::vector<std::pair<const char*, bool>>{{nullptr, false}, {"", false}, {"0", false}, {"1", true}, {"10", false}, {"on", false}}) {
    g_sw = v;
    VCHECK(r39ta::on(fake) == want);
  }
  VCHECK(r39ta::cap_s(nullptr) == 60 && r39ta::cap_s("5") == 5 && r39ta::cap_s("0") == 1 && r39ta::cap_s("x") == 60);
  VCHECK(r39ta::min_free_mib(nullptr) == 1024 && r39ta::min_free_mib("0") == 0);
}

VTEST(trialahead_which_runs_ask) {
  r39ta::Ask a;
  a.sw = a.stores = a.router = a.recorded = a.split = true;
  VCHECK(r39ta::wanted(a));   // (a program's first run: no record yet)
  a.record = true;
  a.default_runs = 1;
  VCHECK(r39ta::wanted(a));
  auto b = a;
  b.default_sides = 2;
  VCHECK(!r39ta::wanted(b));   // (its trial would record)
  b = a, b.card_runs = 1;
  VCHECK(!r39ta::wanted(b));   // (the trial has been)
  for (bool r39ta::Ask::*f : {&r39ta::Ask::sw, &r39ta::Ask::stores, &r39ta::Ask::router, &r39ta::Ask::recorded, &r39ta::Ask::split}) {
    b = a, b.*f = false;
    VCHECK(!r39ta::wanted(b));
  }
  for (bool r39ta::Ask::*f : {&r39ta::Ask::verify, &r39ta::Ask::dead}) {
    b = a, b.*f = true;
    VCHECK(!r39ta::wanted(b));
  }
}

VTEST(trialahead_batches_marks_and_files) {
  const std::string d = temp(), dir = d + "/trialahead", seen = d + "/seen";
  {
    r39ta::Ahead q(setup(dir, "for f in \"$@\"; do tail -c 1 \"$f\" | od -An -tx1 >> " + seen + "; done"));
    const auto o = own();
    q.note(o, "one");
    q.note(o, "two");
    q.note(o, "one");
    VCHECK(q.drain(20));
    const r39ta::Stats s = q.stats();
    VCHECK(s.noted == 3 && s.sent == 2 && s.done == 2 && s.failed == 0 && !*s.off_why);
    VCHECK(r34sr::read_text(seen) == " 00\n 00\n");   // (each text ends with the string's end)
    VCHECK(count(dir + "/done") == 2 && count(dir + "/q") == 0);
    q.note(o, "one");
    q.note(o, "none of them");
    VCHECK(q.drain(20));
    VCHECK(q.stats().sent == 2 && q.stats().already == 1 && q.stats().uncut == 1);
    // the lock is this one's: another program of the same history leaves it alone
    r39ta::Ahead other(setup(dir, "exit 0"));
    other.note(own(), "two");
    VCHECK(other.drain(20));
    for (int i = 0; i < 400 && !*other.stats().off_why; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    VCHECK(std::string(other.stats().off_why) == "busy" && other.stats().children == 0);
    q.stop();
  }
  std::filesystem::remove_all(d);
}

VTEST(trialahead_gives_up) {
  VCHECK(r39ta::give_up(0, 0) == nullptr && r39ta::give_up(5, 1) == nullptr && std::string(r39ta::give_up(5, 2)) == "refused");
  VCHECK(std::string(r39ta::give_up(4, 1)) == "no_driver" && std::string(r39ta::give_up(128 + SIGALRM, 1)) == "ended");
  struct Case { const char* script; bool room; const char* why; uint64_t children; };
  for (const Case& c : {Case{"exit 0", false, "low_memory", 0}, Case{"exit 4", true, "no_driver", 1}, Case{"kill -ALRM $$", true, "ended", 1}}) {
    const std::string d = temp();
    r39ta::Ahead q(setup(d + "/t", c.script, c.room));
    q.note(own(), "one");
    for (int i = 0; i < 4000 && !*q.stats().off_why; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    VCHECK(std::string(q.stats().off_why) == c.why && q.stats().children == c.children && q.stats().done == 0);
    q.note(own(), "two");   // (nothing more this run)
    VCHECK(q.stats().noted == 1 && count(d + "/t/done") == 0 && count(d + "/t/q") == 0);
    q.stop();
    std::filesystem::remove_all(d);
  }
}

VTEST(trialahead_exit_leaves_nothing) {
  const std::string d = temp();
  r39ta::Ahead q(setup(d + "/t", "echo $$ > " + d + "/pid; exec sleep 60"));
  q.note(own(), "one");
  for (int i = 0; i < 4000 && r34sr::read_text(d + "/pid").empty(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(5));
  const pid_t p = std::atoi(r34sr::read_text(d + "/pid").c_str());
  VCHECK(p > 0 && ::kill(p, 0) == 0);
  const auto t0 = std::chrono::steady_clock::now();
  q.stop();
  VCHECK(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < 4);
  VCHECK(gone(p) && count(d + "/t/q") == 1 && count(d + "/t/done") == 0);
  // the next run does that text first, without being asked for it; a file it does not know goes
  r34sr::write_file(d + "/t/q/0123456789abcdef-9-9", "x", 1);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  r39ta::Ahead next(setup(d + "/t", "echo $# >> " + d + "/n"));
  next.note(own(), "two");
  for (int i = 0; i < 4000 && next.stats().done < 2; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(5));
  VCHECK(next.drain(20) && next.stats().done == 2 && r34sr::read_text(d + "/n") == "1\n1\n");
  VCHECK(count(d + "/t/q") == 0 && count(d + "/t/done") == 2);
  next.stop();
  std::filesystem::remove_all(d);
}

VTEST(trialahead_child_is_its_parents) {
  // a program killed outright: its child, bound to it, is ended by the kernel
  int pipefd[2];
  VCHECK(::pipe(pipefd) == 0);
  const pid_t program = ::fork();
  if (program == 0) {
    const long me = ::getpid();
    const pid_t child = ::fork();
    if (child == 0) {
      const bool ok = r39ta::bind_to_parent(me);
      const pid_t p = ok ? ::getpid() : -1;
      if (::write(pipefd[1], &p, sizeof p) != static_cast<ssize_t>(sizeof p)) ::_exit(1);
      for (;;) ::pause();
    }
    for (;;) ::pause();
  }
  pid_t child = 0;
  VCHECK(::read(pipefd[0], &child, sizeof child) == static_cast<ssize_t>(sizeof child) && child > 0);
  ::kill(program, SIGKILL);
  ::waitpid(program, nullptr, 0);
  // (a zombie until init reaps it counts as ended)
  bool ended = false;
  for (int i = 0; i < 400 && !ended; ++i) {
    const std::string st = r34sr::read_text("/proc/" + std::to_string(child) + "/stat");
    const size_t at = st.rfind(')');
    ended = st.empty() || (at != std::string::npos && at + 2 < st.size() && st[at + 2] == 'Z');
    if (!ended) std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  VCHECK(ended);
  ::close(pipefd[0]);
  ::close(pipefd[1]);
  // one whose parent is another than it was told does nothing; nor does one without its arguments
  VCHECK(r39ta::child_main({"__turbo-trialahead", "/nonexistent/libcuda.so.1", "0", "1", "5", "/nonexistent"}) == 7);
  VCHECK(r39ta::child_main({"__turbo-trialahead", "/nonexistent/libcuda.so.1"}) == 2);
}

VTEST_MAIN
