// Round 36 part Z7 (patch 0191, docs/cutguard-r36.md): vgpu/host_gpu_r36_cutguard.hpp. The verdict file (what is read back, disagreeing and broken
// lines, several writers), the hash, the switch, and the two processes with a loader that crashes, refuses, hangs or breaks the next load on demand.
#include <sys/wait.h>
#include <unistd.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "vgpu/host_gpu_r36_cutguard.hpp"
#include "vtest.hpp"

namespace cg = vgpu::hostgpu::r36cg;
namespace fs = std::filesystem;

namespace {
struct Dir {
  fs::path p;
  Dir() {
    char t[] = "/tmp/vtest-cutguard-XXXXXX";
    if (!mkdtemp(t)) std::abort();
    p = t;
  }
  ~Dir() { fs::remove_all(p); }
  std::string operator/(const char* n) const { return (p / n).string(); }
};
std::string text(const std::string& f) {
  std::ifstream i(f);
  std::stringstream s;
  s << i.rdbuf();
  return s.str();
}
cg::Key key(const std::string& s) { return cg::key_of(s.data(), s.size()); }

// A driver of the test's own, by an image's first letter: L loads, R refused, C crash, E exit(3) in the driver, H hangs, K killed from outside, M no
// memory left on the card, and B: loads and fails every load after it. Each start is a byte in <log>.
bool g_broken = false;
cg::Loader loader(const std::string& log, bool starts = true) {
  cg::Loader l;
  l.start = [=] {
    std::ofstream(log, std::ios::app) << "s";
    return starts;
  };
  l.load = [](const char* p, size_t) -> char {
    if (g_broken) return cg::kRefused;
    switch (p[0]) {
      case 'C': ::signal(SIGSEGV, SIG_DFL), ::raise(SIGSEGV); return cg::kRefused;
      case 'E': ::_exit(3);
      case 'H': for (;;) ::pause();
      case 'K': ::raise(SIGKILL); return cg::kRefused;
      case 'M': return cg::kFull;
      case 'B': g_broken = true; return cg::kLoaded;
      default: return p[0] == 'L' ? cg::kLoaded : cg::kRefused;
    }
  };
  return l;
}
// A supervisor in a process of its own, as the CLI runs it.
struct Helper {
  pid_t pid = -1;
  const char* start(cg::Client& c, const cg::Loader& l, const cg::Limits& lim) {
    int sv[2];
    if (::socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, sv)) return "spawn_failed";
    pid = ::fork();
    if (pid == 0) {
      ::close(sv[0]);
      ::_exit(cg::Supervisor(sv[1], l, lim).run());
    }
    ::close(sv[1]);
    c.attach(sv[0]);
    return "started";
  }
  int wait() {
    int st = -1;
    if (pid > 0) ::waitpid(pid, &st, 0);
    pid = -1;
    return st;
  }
};
cg::Limits quick() {
  cg::Limits l;
  l.load_s = 0.5, l.start_s = 5, l.idle_s = 30;
  return l;
}
std::map<std::string, std::string> g_env;
const char* fake(const char* n) {
  const auto it = g_env.find(n);
  return it == g_env.end() ? nullptr : it->second.c_str();
}
}  // namespace

VTEST(on_unless_turned_off) {   // (a default since round 38 part E2, docs/proofs-120-r38.md)
  g_env.clear();
  VCHECK(cg::on(fake));
  for (const char* v : {"0", "off"}) {
    g_env = {{"VGPU_HOST_GPU_DEFAULTS", v}};
    VCHECK(!cg::on(fake));
    g_env["VGPU_HOST_GPU_CUTGUARD"] = "1";   // (a value that is set wins)
    VCHECK(cg::on(fake));
  }
  for (const char* v : {"0", "", "off", "yes"}) {
    g_env = {{"VGPU_HOST_GPU_CUTGUARD", v}};
    VCHECK(!cg::on(fake));
  }
  g_env = {{"VGPU_HOST_GPU_CUTGUARD", "1"}};
  VCHECK(cg::on(fake));
}

// Any one bit, the length, and swapped words give another name (the word-wise FNV of the other queues lets two top bits cancel).
VTEST(the_hash_sees_every_bit) {
  std::string s(259, '\0');
  for (size_t i = 0; i < s.size(); ++i) s[i] = static_cast<char>(i * 7);
  std::set<cg::Key> seen{key(s)};
  for (size_t i = 0; i < s.size() * 8; ++i) {
    std::string t = s;
    t[i / 8] = static_cast<char>(t[i / 8] ^ (1 << (i % 8)));
    VCHECK(seen.insert(key(t)).second);
  }
  for (size_t w = 0; w + 1 < s.size() / 8; ++w) {   // two top bits
    std::string t = s;
    t[w * 8 + 7] = static_cast<char>(t[w * 8 + 7] ^ 0x80), t[w * 8 + 15] = static_cast<char>(t[w * 8 + 15] ^ 0x80);
    VCHECK(seen.insert(key(t)).second);
  }
  VCHECK(seen.insert(key(s + std::string(1, '\0'))).second && seen.insert(key(s.substr(0, 258))).second);
  VCHECK(key(s) == key(std::string(s)));
}

VTEST(verdicts_are_remembered) {
  Dir d;
  const std::string f = d / "620.70.10-sm120.txt";
  {
    cg::Verdicts v;
    v.open(f);
    VCHECK(v.find(key("a")) == cg::kNone && !fs::exists(f));
    VCHECK(v.add(key("a"), 'L') && v.add(key("b"), 'C') && v.add(key("c"), 'R') && v.add(key("d"), 'H'));
    VCHECK(!v.add(key("e"), cg::kNone));   // (nobody tried it: not written)
  }
  cg::Verdicts v;
  v.open(f);
  VCHECK(v.find(key("a")) == 'L' && v.find(key("b")) == 'C' && v.find(key("c")) == 'R' && v.find(key("d")) == 'H' && v.find(key("e")) == cg::kNone);
  VCHECK(v.good() == 1 && v.bad() == 3 && v.mostly_bad());
  cg::Verdicts other;   // (another driver's file)
  other.open(d / "620.85.02-sm120.txt");
  VCHECK(other.find(key("a")) == cg::kNone);
}

VTEST(broken_and_disagreeing_lines) {
  Dir d;
  const std::string f = d / "v.txt", a = cg::format(key("a"), 'L');
  std::string bad = a;
  bad[bad.size() - 2] = 'U';
  std::ofstream(f) << "junk\n" << cg::format(key("b"), 'C') << cg::format(key("b"), 'L') << cg::format(key("c"), 'L') << cg::format(key("c"), 'R') << bad << " " << a << a.substr(0, 30);
  cg::Verdicts v;
  v.open(f);
  VCHECK(v.find(key("a")) == cg::kNone);   // (no good line of it)
  VCHECK(v.find(key("b")) == 'C' && v.find(key("c")) == 'R');   // (bad wins, in either order)
  VCHECK(v.good() == 0 && v.bad() == 2);
  VCHECK(v.add(key("a"), 'L'));   // (after the torn line, on a line of its own)
  cg::Verdicts w;
  w.open(f);
  VCHECK(w.find(key("a")) == 'L');
}

VTEST(several_processes_write_one_file) {
  Dir d;
  const std::string f = d / "v.txt";
  std::vector<pid_t> kids;
  for (int k = 0; k < 8; ++k) {
    const pid_t p = ::fork();
    if (p == 0) {
      cg::Verdicts v;
      v.open(f);
      for (int i = 0; i < 200; ++i) v.add(key("k" + std::to_string(k) + "." + std::to_string(i)), i % 2 ? 'L' : 'C');
      ::_exit(0);
    }
    kids.push_back(p);
  }
  for (pid_t p : kids) ::waitpid(p, nullptr, 0);
  cg::Verdicts v;
  v.open(f);
  VCHECK(v.good() == 800 && v.bad() == 800);
}

VTEST(a_place_that_cannot_be_written) {
  cg::Verdicts v;
  v.open("/nonexistent/v.txt");
  VCHECK(!v.add(key("a"), 'L') && v.find(key("a")) == 'L');   // (kept for this process)
}

// The helper outlives each kind of bad image and answers for the next one.
VTEST(the_helper_says_what_became_of_an_image) {
  Dir d;
  const cg::Loader l = loader(d / "starts");
  cg::Client c;
  Helper h;
  h.start(c, l, quick());
  const auto ask = [&](const std::string& s) { return c.ask(s.data(), s.size()).v; };
  VCHECK(ask("L1") == 'L' && ask("L2") == 'L' && text(d / "starts") == "s");
  VCHECK(ask("C") == 'C' && ask("L3") == 'L' && text(d / "starts") == "ss");
  VCHECK(ask("E") == 'C');               // (the driver ended the process)
  VCHECK(ask("H") == 'H');
  VCHECK(ask("K") == cg::kNone);         // (killed from outside: nothing is known)
  VCHECK(ask("R") == 'R' && ask("L4") == 'L');
  VCHECK(ask("L" + std::string(5 << 20, 'x')) == 'L');
  c.close();
  VCHECK(h.wait() == 0);
}

// An image refused because of the one before it is asked again of a new process.
VTEST(a_refusal_is_the_images_own) {
  Dir d;
  const cg::Loader l = loader(d / "starts");
  cg::Client c;
  Helper h;
  h.start(c, l, quick());
  VCHECK(c.ask("B", 1).v == 'L' && c.ask("L", 1).v == 'L' && text(d / "starts") == "ss");
  VCHECK(c.ask("R", 1).v == 'R' && text(d / "starts") == "sss");
  c.close(), h.wait();
}

VTEST(a_worker_gets_no_more_than_its_share) {
  Dir d;
  const cg::Loader l = loader(d / "starts");
  cg::Limits lim = quick();
  lim.worker_bytes = 1000;
  cg::Client c;
  Helper h;
  h.start(c, l, lim);
  const std::string s = "L" + std::string(399, 'x'), big = "L" + std::string(4999, 'x');
  for (int i = 0; i < 4; ++i) VCHECK(c.ask(s.data(), s.size()).v == 'L');
  VCHECK(text(d / "starts") == "ss");
  VCHECK(c.ask(big.data(), big.size()).v == 'L' && text(d / "starts") == "sss");   // (alone)
  c.close(), h.wait();
}

VTEST(an_idle_worker_is_ended) {
  Dir d;
  const cg::Loader l = loader(d / "starts");
  cg::Limits lim = quick();
  lim.idle_s = 0.1;
  cg::Client c;
  Helper h;
  h.start(c, l, lim);
  VCHECK(c.ask("L", 1).v == 'L');
  ::usleep(400000);
  VCHECK(c.ask("L", 1).v == 'L' && text(d / "starts") == "ss");
  c.close(), h.wait();
}

// The program ends while its cut is being tried: the helper and its worker end too.
VTEST(the_helper_ends_with_the_program) {
  Dir d;
  const cg::Loader l = loader(d / "starts");
  cg::Limits lim = quick();
  lim.load_s = 1000;
  cg::Client c;
  Helper h;
  h.start(c, l, lim);
  cg::Reply r = c.ask("H", 1, 0.3);
  VCHECK(r.v == cg::kNone && !c.up());
  VCHECK(h.wait() == 0);
}

// What the program does: known cuts start no helper, a bad one is refused alone, and after three no more are tried.
VTEST(the_guard) {
  Dir d;
  const std::string f = d / "v.txt";
  const cg::Loader l = loader(d / "starts");
  int started = 0;
  {
    Helper h;
    cg::Guard g;
    g.open(f);
    const auto go = [&](cg::Client& c) { return ++started, h.start(c, l, quick()); };
    const auto ok = [&](const std::string& s) { return g.admits(s.data(), s.size(), go); };
    VCHECK(ok("L1") && !ok("C1") && ok("L2") && ok("L1") && !ok("C1") && !g.stopped());
    VCHECK(started == 1 && g.st.asked == 3 && g.st.loaded == 2 && g.st.crashed == 1 && g.st.known_good == 1 && g.st.known_bad == 1);
    VCHECK(!ok("R1") && !g.stopped() && !ok("H1") && g.stopped() && std::string(g.st.stop) == "bad_cuts");
    VCHECK(!ok("L9") && g.st.asked == 5 && ok("L2"));   // (one that is known may still be loaded)
    h.wait();
  }
  {
    cg::Guard g;
    g.open(f);
    const auto go = [&](cg::Client&) { return ++started, "started"; };
    for (const char* s : {"L1", "L2"}) VCHECK(g.admits(s, 2, go));
    for (const char* s : {"C1", "R1", "H1"}) VCHECK(!g.admits(s, 2, go));
    VCHECK(started == 1 && g.st.asked == 0 && std::string(g.st.helper) == "none");
    VCHECK(std::string(g.st.stop) == "bad_driver");   // (3 bad, 2 good)
  }
}

// (round 38 part E2) A card with no memory left: the cut is not admitted, nothing is written, no more are asked for here, and the next process, with room, loads it.
VTEST(a_full_card_says_nothing_about_a_cut) {
  Dir d;
  const std::string f = d / "v.txt";
  const cg::Loader l = loader(d / "starts");
  {
    Helper h;
    cg::Guard g;
    g.open(f);
    const auto ok = [&](const std::string& s) { return g.admits(s.data(), s.size(), [&](cg::Client& c) { return h.start(c, l, quick()); }); };
    VCHECK(ok("L1") && !ok("M1") && g.stopped() && std::string(g.st.stop) == "card_full" && std::string(g.st.helper) == "started");
    VCHECK(!ok("L2") && ok("L1") && g.st.asked == 2 && g.st.refused == 0 && g.st.none == 1);
    h.wait();
  }
  cg::Verdicts v;
  v.open(f);
  VCHECK(v.good() == 1 && v.bad() == 0 && v.find(key("M1")) == cg::kNone);
  VCHECK(!v.add(key("M1"), cg::kFull) && !cg::is_verdict(cg::kFull));
}

// extra_s, what the router leaves out of a run's price: this process's load counts once, and only of a cut the helper has just loaded.
VTEST(the_guards_own_time) {
  Dir d;
  const cg::Loader l = loader(d / "starts");
  Helper h;
  {
    cg::Guard g;
    g.open(d / "v.txt");
    const auto ok = [&](const std::string& s) { return g.admits(s.data(), s.size(), [&](cg::Client& c) { return h.start(c, l, quick()); }); };
    const auto slow = [] { std::this_thread::sleep_for(std::chrono::milliseconds(20)); return 7; };
    VCHECK(ok("L1"));
    const double x0 = g.st.extra_s;
    VCHECK(x0 >= 0 && x0 <= g.st.ask_s && g.again(slow) == 7 && g.st.extra_s >= x0 + 0.02);
    const double x1 = g.st.extra_s;
    VCHECK(g.again(slow) == 7 && ok("L1") && g.again(slow) == 7 && g.st.extra_s == x1);   // (known: nothing added)
    VCHECK(!ok("C1") && g.st.extra_s > x1);   // (a crash: all of the helper's time)
  }
  h.wait();
}

// No helper, or one that cannot start the driver: no cut is admitted and nothing is written.
VTEST(without_a_helper) {
  Dir d;
  const std::string f = d / "v.txt";
  {
    cg::Guard g;
    g.open(f);
    VCHECK(!g.admits("L1", 2, [](cg::Client& c) { return c.start("", "x", 0, {}); }));
    VCHECK(g.stopped() && std::string(g.st.helper) == "no_cli" && std::string(g.st.stop) == "no_helper" && !fs::exists(f));
  }
  {
    const cg::Loader l = loader(d / "starts", false);
    Helper h;
    cg::Guard g;
    g.open(f);
    VCHECK(!g.admits("L1", 2, [&](cg::Client& c) { return h.start(c, l, quick()); }));
    VCHECK(g.stopped() && std::string(g.st.stop) == "no_helper" && !fs::exists(f));
    h.wait();
  }
  {   // (a program that is not the helper)
    cg::Guard g;
    g.open(f);
    VCHECK(!g.admits("L1", 2, [](cg::Client& c) { return c.start("/bin/true", "x", 0, {}); }));
    VCHECK(std::string(g.st.helper) == "died" && !fs::exists(f));
  }
}

VTEST(the_drivers_name) {
  Dir d;
  std::ofstream(d / "libcuda.so.620.70.10") << "x";
  std::ofstream(d / "libcuda.so.1.1") << "xy";
  fs::create_symlink("libcuda.so.620.70.10", d / "libcuda.so.1");
  VCHECK(cg::driver_name(d / "libcuda.so.1") == "620.70.10");
  const std::string w = cg::driver_name(d / "libcuda.so.1.1");
  VCHECK(w.rfind("x2-", 0) == 0);
  VCHECK(cg::driver_name(d / "none.so").empty());
  VCHECK(cg::file_name("620.70.10", 120) == "620.70.10-sm120-f" + std::to_string(cg::kForm) + ".txt");
}

VTEST_MAIN
