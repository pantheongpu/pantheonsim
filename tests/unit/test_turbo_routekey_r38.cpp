// Round 38 part T (patch 0230, docs/routekey-r38.md): VGPU_HOST_GPU_ROUTEKEY. What makes a program's family, which variant lends its record, the check against the lender's sketch,
// the families' file, and what a run leaves in the table when it keeps or gives back a lent record. No driver, no card.
#include <cstdio>
#include <cstring>
#include <string>

#include <unistd.h>

#include "vgpu/host_gpu_r28_route2.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;
using namespace vgpu::hostgpu::r38rk;

namespace {

std::string line(std::initializer_list<const char*> v) {
  std::string s;
  for (const char* t : v) s += t, s += '\0';
  return s;
}
const std::string kPy = "/usr/bin/python3.12";

struct Script {   // a script on disk
  std::string path;
  explicit Script(const std::string& text, const char* name = "a") : path("/tmp/vgpu-rk-" + std::to_string(getpid()) + "-" + name + ".py") { put(text); }
  void put(const std::string& text) {
    FILE* f = std::fopen(path.c_str(), "wb");
    std::fwrite(text.data(), 1, text.size(), f);
    std::fclose(f);
  }
  ~Script() { ::unlink(path.c_str()); }
};
uint64_t family(const std::string& exe, const std::string& cmd, std::vector<std::pair<std::string, uint64_t>> files = {}) { return make_self(exe, cmd).family(files); }

// A program of `units` launches: `init` large ones, then small ones of `each` threads; `live` bytes allocated.
const char* drive(Watch& w, uint64_t units, uint64_t init, uint64_t each, uint64_t live, uint64_t names = 5, uint64_t* at = nullptr) {
  for (uint64_t u = 1; u <= units; ++u) {
    const bool p = w.unit(u <= 8 ? init : each, r27::mix64(1000 + u % names));
    if (p) w.at_point(live);
    if (const char* why = w.differs(p); *why) {
      if (at) *at = u;
      return why;
    }
  }
  return "";
}
Sketch sketch(uint64_t units, uint64_t init, uint64_t each, uint64_t live, uint64_t names = 5) {
  Watch w;
  drive(w, units, init, each, live, names);
  return w.sketch();
}
constexpr uint64_t M = 1u << 20;

const char* unset(const char*) { return nullptr; }
const char* one(const char* n) { return std::strcmp(n, "VGPU_HOST_GPU_ROUTEKEY") ? nullptr : "1"; }
const char* zero(const char* n) { return std::strcmp(n, "VGPU_HOST_GPU_ROUTEKEY") ? nullptr : "0"; }

}  // namespace

VTEST(routekey_off_unless_set) {
  VCHECK(!on_with(unset));
  VCHECK(!on_with(zero));
  VCHECK(on_with(one));
}

VTEST(routekey_family) {
  Script a("print(1)\n"), b("print(2)\n", "b");
  const uint64_t f = family(kPy, line({"python3", a.path.c_str(), "--prompt", "hello"}));
  VCHECK(f != 0);
  VCHECK_EQ(f, family(kPy, line({"python3", a.path.c_str(), "--prompt", "good bye", "--seed", "7"})));   // the arguments are not the program
  VCHECK_EQ(f, family(kPy, line({"python3", "-u", "-X", "dev", a.path.c_str(), "--out", "x.bin"})));     // nor are the interpreter's options
  VCHECK(f != family(kPy, line({"python3", b.path.c_str(), "--prompt", "hello"})));
  VCHECK(f != family(kPy, line({"/env/bin/python3", a.path.c_str()})));                                  // another environment: other libraries
  VCHECK(f != family(kPy, line({"python3", a.path.c_str()}), {{"/m/a.gguf", 1u << 30}}));                // a model
  VCHECK(family(kPy, line({"python3", a.path.c_str()}), {{"/m/a", 1}, {"/m/b", 2}}) == family(kPy, line({"python3", a.path.c_str()}), {{"/m/b", 2}, {"/m/a", 1}, {"/m/a", 1}}));
  VCHECK(family(kPy, line({"python3", a.path.c_str()}), {{"/m/a", 1}}) != family(kPy, line({"python3", a.path.c_str()}), {{"/m/a", 2}}));
  a.put("print(3)\n");
  VCHECK(f != family(kPy, line({"python3", a.path.c_str(), "--prompt", "hello"})));                      // the script was edited
  VCHECK_EQ(family(kPy, line({"python3", "/nonexistent/x.py"})), 0u);
  VCHECK_EQ(family(kPy, line({"python3"})), 0u);                                                         // a session, or a script on its standard input
  VCHECK_EQ(family(kPy, line({"python3", "-"})), 0u);
  VCHECK(family(kPy, line({"python3", "-m", "pkg.run", "a"})) == family(kPy, line({"python3", "-m", "pkg.run", "b"})));
  VCHECK(family(kPy, line({"python3", "-m", "pkg.run"})) != family(kPy, line({"python3", "-m", "pkg.other"})));
  VCHECK(family(kPy, line({"python3", "-c", "f()"})) != family(kPy, line({"python3", "-c", "g()"})));
  VCHECK(family("/opt/sim", line({"sim", "1", "out1"})) == family("/opt/sim", line({"./sim", "2", "out2"})));   // no interpreter: the executable
  VCHECK(family("/opt/sim", line({"sim"})) != family("/opt/sim2", line({"sim"})));
  VCHECK_EQ(family("", line({"sim"})), 0u);
}

VTEST(routekey_alike) {
  const auto m = [](std::initializer_list<const char*> v) { return arg_marks(tokens(line(v)), 0); };
  const auto big = m({"--model", "big", "--prompt", "a", "--seed", "1"}), small = m({"--model", "small", "--prompt", "b", "--seed", "2"}), now = m({"--model", "big", "--prompt", "c", "--seed", "3"});
  VCHECK(alike(now, big) > alike(now, small));
  VCHECK_EQ(alike(now, now), 1.0);
  VCHECK(alike(m({"--batch", "8", "--steps", "1"}), m({"--batch", "1", "--steps", "8"})) < 0.6);   // a value belongs to its option
  VCHECK(m({"--port", "1", "x"}) == m({"--port=2", "x"}));
  VCHECK(m({}).empty());
}

VTEST(routekey_pick) {
  Script a("x\n");
  Families f;
  const auto args = [](const char* p) { return arg_marks(tokens(line({"--model", p, "--out", "o"})), 0); };
  note(&f, 5, 100, args("big"), sketch(100, M, 100, 0), true);
  note(&f, 5, 101, args("small"), sketch(100, M, 100, 0), true);
  note(&f, 9, 102, args("big"), sketch(100, M, 100, 0), true);
  const auto any = [](const Variant&) { return true; };
  VCHECK_EQ(pick(f, 5, args("big"), any)->key, 100u);
  VCHECK_EQ(pick(f, 5, args("small"), any)->key, 101u);
  VCHECK_EQ(pick(f, 5, args("other"), any)->key, 101u);   // the latest among equals
  VCHECK_EQ(pick(f, 5, args("big"), [](const Variant& v) { return v.key != 100; })->key, 101u);
  VCHECK(pick(f, 6, args("big"), any) == nullptr);
  VCHECK(pick(f, 0, args("big"), any) == nullptr);
  note(&f, 5, 100, args("other"), sketch(100, M, 100, 0), false);   // used again, with other arguments
  VCHECK_EQ(pick(f, 5, args("other"), any)->key, 100u);
  VCHECK_EQ(f.size(), 3u);
}

VTEST(routekey_same_workload_keeps) {
  const Sketch v = sketch(5000, 4 * M, 40000, 500 * M);
  const auto against = [&](uint64_t units, uint64_t init, uint64_t each, uint64_t live, uint64_t names = 5, uint64_t* at = nullptr) {
    Watch w;
    w.against(&v);
    return std::string(drive(w, units, init, each, live, names, at));
  };
  VCHECK_EQ(against(5000, 4 * M, 40000, 500 * M), "");
  VCHECK_EQ(against(1000, 4 * M, 40000, 500 * M), "");       // shorter
  VCHECK_EQ(against(90000, 4 * M, 40000, 500 * M), "");      // longer
  VCHECK_EQ(against(5000, 4 * M, 55000, 560 * M), "");       // a prompt somewhat longer
  VCHECK_EQ(against(5000, 4 * M, 40000, 500 * M, 6), "");    // one kernel more
  uint64_t at = 0;
  VCHECK_EQ(against(5000, 16 * M, 40000, 500 * M, 5, &at), "work");   // a model four times the size: before its third large launch runs
  VCHECK(at <= 3);
  VCHECK_EQ(against(5000, 4 * M, 40000, 2000 * M, 5, &at), "memory");
  VCHECK_EQ(at, 4u);
  VCHECK_EQ(against(5000, 4 * M, 400000, 500 * M, 5, &at), "work");   // a batch ten times the size, after the same start
  VCHECK(at < 1100);
  VCHECK_EQ(against(5000, 4 * M, 4000, 500 * M), "work");             // ... and a tenth
  VCHECK_EQ(against(5000, 4 * M, 40000, 500 * M, 40), "kernels");
}

VTEST(routekey_work_is_asked_before_the_launch) {
  // The variant's whole run is small; the one launch that is not is known before it runs, wherever it comes.
  const Sketch v = sketch(300, 1000, 1000, 0);
  Watch w;
  w.against(&v);
  VCHECK_EQ(std::string(drive(w, 70, 1000, 1000, 0)), "");
  const bool p = w.unit(uint64_t{1} << 34, 7);
  VCHECK_EQ(std::string(w.differs(p)), "work");
}

VTEST(routekey_differs_from) {
  Watch w;
  drive(w, 600, 4 * M, 40000, 500 * M);
  VCHECK_EQ(std::string(w.differs_from(sketch(5000, 4 * M, 40000, 500 * M))), "");
  VCHECK_EQ(std::string(w.differs_from(sketch(5000, M, 40000, 500 * M))), "work");
  VCHECK_EQ(std::string(w.differs_from(sketch(5000, 4 * M, 40000, 100 * M))), "memory");
  VCHECK_EQ(std::string(w.differs_from(Sketch{})), "sketch");
}

VTEST(routekey_file) {
  Families f;
  for (uint64_t i = 1; i <= 3; ++i) note(&f, 7, i, {1, 2, static_cast<uint16_t>(2 + i)}, sketch(5000, 4 * M, i * 40000, 500 * M), true);
  const std::string s = format(f);
  Families g;
  VCHECK(parse(s, &g));
  VCHECK_EQ(format(g), s);
  VCHECK_EQ(g.size(), 3u);
  VCHECK_EQ(g[2].s.units, 5000u);
  for (size_t n = 1; n < s.size(); n += 37) VCHECK(!parse(s.substr(0, n), &g) || g.size() < 3);   // cut anywhere: whole lines or nothing
  for (const char* bad : {"", "pantheonsim-routekey 1", "pantheonsim-routekey 2\n", "pantheonsim-routekey 1\nV 1 2 3\n", "pantheonsim-routekey 1\nV x 2 3 4 5 0 0 0 0 0 0 0 0 0 0\n",
                          "pantheonsim-routekey 1\nV 1 2 3 4 5 99 0 0 0 0 0 0 0 0 0\n", "pantheonsim-routekey 1\nV 1 2 3 4 5 0 0 0 0 0 0 0 0 0 0 7\n"}) {
    VCHECK(!parse(bad, &g));
    VCHECK(g.empty());
  }
  VCHECK(parse("pantheonsim-routekey 1\nV 1 2 3 4 5 0 0 0 0 0 0 0 0 0 0\n", &g));
  // Nothing of the arguments is in the file but 16 bits each.
  Families h;
  note(&h, 7, 1, arg_marks(tokens(line({"--prompt", "tell no one"})), 0), sketch(10, 1, 1, 0), true);
  VCHECK(format(h).find("tell") == std::string::npos);
}

VTEST(routekey_bounds) {
  Families f;
  for (uint64_t i = 1; i <= 20; ++i) {
    const std::vector<uint64_t> gone = note(&f, 7, i, {}, sketch(10, 1, 1, 0), true);
    VCHECK_EQ(gone.size(), i > kVariants ? 1u : 0u);   // (their records go too)
    if (!gone.empty()) VCHECK_EQ(gone[0], i - kVariants);
  }
  VCHECK_EQ(f.size(), kVariants);
  for (const Variant& v : f) VCHECK(v.key > 20 - kVariants);   // the latest stay
  for (uint64_t i = 1; i <= kMaxVariants + 5; ++i) note(&f, 1000 + i, 1, {}, sketch(10, 1, 1, 0), true);
  VCHECK_EQ(f.size(), kMaxVariants);
  Families g;
  VCHECK(parse(format(f), &g));
  Sketch holes = sketch(10, 1, 1, 0);
  holes.holes = true;
  Families h;
  note(&h, 7, 1, {}, holes, true);
  note(&h, 0, 1, {}, sketch(10, 1, 1, 0), true);
  VCHECK(h.empty());
}

VTEST(routekey_extend) {
  Sketch v = sketch(100, M, 100, 64);
  const uint64_t w0 = v.w[0];
  extend(&v, sketch(5000, 2 * M, 100, 64, 6));
  VCHECK_EQ(v.w[0], w0);        // the points it had stay
  VCHECK_EQ(v.units, 5000u);
  VCHECK_EQ(v.n, sketch(5000, M, 100, 64).n);
  const Sketch longer = v;
  extend(&v, sketch(50, M, 100, 64));
  VCHECK_EQ(v.units, longer.units);
}

// ---- the session: what a lent record does to the plan and to the table ------------------------------------------------------------------------------------
namespace {
using namespace vgpu::hostgpu::r28route2;
constexpr uint64_t kLender = 11, kOwn = 13;

Config2 config(bool lengths = true) {
  Config2 c;
  c.route3 = c.first_cheapest = c.first_use = true;
  c.again_ratio = 1.10;
  c.lengths = lengths;
  return c;
}
struct Run {
  r27::Router router{r27::Config{}};
  Session s;
  double now = 0;
  explicit Run(const Config2& c) : s(c, &router, false) {}
  void go(int units, double each) {
    for (int u = 0; u < units; ++u) {
      router.begin(1, now);
      s.unit(now, -1, 0, 0, 1 + now, 0);
      now += each;
    }
  }
  void end(Table2& t, uint64_t key) { s.store(t[key], 1 + now); }
};
Table2 settled(const Config2& c, int policy, int units = 1000, double each = 1e-3) {
  Table2 t;
  for (int k = 0; k < 2; ++k)
    for (int p : {static_cast<int>(kDefault), static_cast<int>(kCard), static_cast<int>(kCpu)}) {
      Run r(c);
      r.s.first(p);
      r.go(units, p == policy ? each : 3 * each);
      r.end(t, kLender);
    }
  Record2& q = t[kLender];
  q.choice = policy;
  return t;
}
}  // namespace

VTEST(routekey_lent_record_plans_and_prices) {
  const Config2 c = config();
  Table2 t = settled(c, kCard);
  Run r(c);
  r.s.take(t[kLender]);
  VCHECK_EQ(static_cast<int>(r.s.the_plan().kind), static_cast<int>(Plan::Choice));
  VCHECK_EQ(r.s.policy(), static_cast<int>(kCard));
  const uint32_t n = t[kLender].p[kCard].n;
  r.go(1000, 1e-3);
  r.end(t, kLender);
  VCHECK_EQ(t[kLender].p[kCard].n, n + 1);
  VCHECK_EQ(t.size(), 1u);
}

VTEST(routekey_disown) {
  const Config2 c = config();
  Table2 t = settled(c, kCpu);
  t[kLender].p[kCard].lost = kLostRefused;   // what the record ruled out does not hold for another workload
  const std::string before = format_table2(t, true);
  Run r(c);
  r.s.take(t[kLender]);
  VCHECK_EQ(r.s.policy(), static_cast<int>(kCpu));
  r.go(70, 1e-3);
  r.s.disown();
  VCHECK(!r.s.has_record());
  VCHECK(!r.s.applied());
  VCHECK(!r.router.is_fixed());
  VCHECK_EQ(static_cast<int>(r.router.policy()), static_cast<int>(r27::kDefault));
  VCHECK(r.s.go(kCard));   // (a PyTorch program: on to the card, as from a first run)
  VCHECK(r.router.is_fixed());
  VCHECK_EQ(static_cast<int>(r.router.policy()), static_cast<int>(r27::kCard));
  r.go(500, 1e-3);
  VCHECK_EQ(static_cast<int>(r.router.policy()), static_cast<int>(r27::kCard));   // (the card is not ruled out)
  VCHECK_EQ(format_table2(t, true), before);
  r.end(t, kOwn);
  VCHECK_EQ(t[kOwn].steady, static_cast<int>(kCard));
  VCHECK_EQ(t[kOwn].p[kCpu].n + t[kOwn].p[kCard].n + t[kOwn].p[kDefault].n, 0u);   // no policy's price
  VCHECK(t[kOwn].cold_units == 570);
  VCHECK_EQ(t[kOwn].runs, 1u);
}

VTEST(routekey_disown_a_card_run) {
  const Config2 c = config();
  Table2 t = settled(c, kCard);
  Run r(c);
  r.s.take(t[kLender]);
  r.go(70, 1e-3);
  VCHECK(r.s.whole_run_of(kCard));
  r.s.disown();
  VCHECK(r.s.first_from_start(kCard));   // on the card from its first launch: what a first run of PyTorch is
  r.go(500, 1e-3);
  r.end(t, kOwn);
  VCHECK_EQ(t[kOwn].p[kCard].n, 1u);
  VCHECK_EQ(t[kOwn].p[kCard].units, 570u);
  Run next(c);
  next.s.take(t[kOwn]);
  VCHECK_EQ(next.s.policy(), static_cast<int>(kCard));
}

VTEST(routekey_move_to) {
  const Config2 c = config();
  Table2 a = settled(c, kCpu), b = settled(c, kCard);
  Run r(c);
  r.s.take(a[kLender]);
  r.go(70, 1e-3);
  r.s.move_to(b[kLender]);
  VCHECK_EQ(r.s.policy(), static_cast<int>(kCard));
  VCHECK_EQ(static_cast<int>(r.router.policy()), static_cast<int>(r27::kCard));
  VCHECK(!r.s.pure());
}

VTEST(routekey_slower_than_before) {
  const Config2 c = config();
  Table2 t = settled(c, kCpu);
  t[kLender].p[kDefault] = Price{};   // nothing to hold the run to
  t[kLender].p[kCard] = Price{};
  t[kLender].p[kDefault].aborted = 1;
  t[kLender].p[kCard].aborted = 2;
  t[kLender].choice = kCpu;
  Run same(c), slow(c);
  same.s.take(t[kLender]);
  VCHECK_EQ(same.s.policy(), static_cast<int>(kCpu));
  same.go(900, 1.5e-3);
  VCHECK(!same.s.slower_than_before());
  slow.s.take(t[kLender]);
  slow.go(300, 1e-2);
  VCHECK(slow.s.slower_than_before());
}

VTEST(routekey_lengths) {
  // The card priced by a long run, the cpu by a short one: whole runs say cpu, what both reached says card.
  const auto priced = [](const Config2& c) {
    Table2 t;
    for (int k = 0; k < 2; ++k) {
      Run a(c), b(c);
      a.s.first(kCard);
      a.go(6000, 1e-3);
      a.end(t, kLender);
      b.s.first(kCpu);
      b.go(700, 2e-3);
      b.end(t, kLender);
    }
    return t[kLender];
  };
  Record2 r = priced(config());
  VCHECK_EQ(choose(r, config()), static_cast<int>(kCard));
  VCHECK_EQ(choose(priced(config(false)), config(false)), static_cast<int>(kCpu));   // (without the switch, as before)
  // A trial longer than its reference is not ended for its length.
  Table2 t;
  for (int k = 0; k < 2; ++k) {
    Run a(config());
    a.s.first(kCard);
    a.go(700, 1e-3);
    a.end(t, kLender);
  }
  for (bool lengths : {true, false}) {
    Run b(config(lengths));
    b.s.take(t[kLender]);
    VCHECK_EQ(static_cast<int>(b.s.the_plan().kind), static_cast<int>(Plan::Trial));
    b.go(9000, 1e-3);
    VCHECK_EQ(b.s.ended(), !lengths);
  }
}

VTEST_MAIN
