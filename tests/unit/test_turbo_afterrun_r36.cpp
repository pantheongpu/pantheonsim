// Round 36 part Q (patch 0152, docs/coldstart-r36.md): vgpu/host_gpu_r36_afterrun.hpp (the switch, SECONDRUN's default with ALL, the queue's lock, the
// open shapes, which runs are held out of the price) and route2's Session with a trial put off while a helper works. No driver, no card.
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>

#include "vgpu/host_gpu_r28_route2.hpp"
#include "vgpu/host_gpu_r36_afterrun.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;
using namespace vgpu::hostgpu::r28route2;

namespace {
std::map<std::string, std::string> g_env;
const char* fake(const char* n) {
  const auto it = g_env.find(n);
  return it == g_env.end() ? nullptr : it->second.c_str();
}
struct Dir {
  std::string d;
  Dir() {
    char t[] = "/tmp/vgpu-r36ar-XXXXXX";
    d = ::mkdtemp(t);
    for (const char* s : {"/q", "/lq", "/done"}) r34sr::mkdir1(d + s);
  }
  ~Dir() { if (std::system(("rm -rf '" + d + "'").c_str())) {} }
  void put(const std::string& f) const { VCHECK(r34sr::write_file(d + f, "x", 1)); }
};
Config2 cfg() {
  Config2 c;
  c.route3 = true;
  return c;
}
// A record after a cold run that settled on cpu; the default not predicted out.
Record2 after_cold() {
  Record2 r;
  r.runs = 1;
  r.steady = kCpu;
  r.cold_inc = kCpu;
  r.cold_wall_s = 8;
  r.cold_busy_s = 7;
  r.cold_units = 1000;
  return r;
}
void price(Record2& r, int p, double wall) {
  Price& q = r.p[p];
  q.n = q.wall_n = 1;
  q.wall_s = wall;
  q.busy_s = wall - 1;
  q.units = 1000;
}
}  // namespace

VTEST(a_helper_after_the_run_only_when_asked_for) {
  g_env.clear();
  VCHECK(!r36ar::on(fake));
  g_env["VGPU_HOST_GPU_AFTERRUN"] = "0";
  VCHECK(!r36ar::on(fake));
  g_env["VGPU_HOST_GPU_AFTERRUN"] = "1";
  VCHECK(r36ar::on(fake));
}

VTEST(secondrun_comes_with_all_only_with_afterrun) {
  g_env.clear();
  VCHECK(!r36ar::secondrun_on(fake));
  g_env["VGPU_HOST_GPU_ALL"] = "1";
  VCHECK(!r36ar::secondrun_on(fake));   // (ALL alone leaves no process behind)
  g_env["VGPU_HOST_GPU_AFTERRUN"] = "1";
  VCHECK(r36ar::secondrun_on(fake));
  g_env["VGPU_HOST_GPU_SECONDRUN"] = "0";
  VCHECK(!r36ar::secondrun_on(fake));
  g_env.erase("VGPU_HOST_GPU_SECONDRUN");
  g_env["VGPU_HOST_GPU_DEFAULTS"] = "0";
  VCHECK(!r36ar::secondrun_on(fake));
  g_env["VGPU_HOST_GPU_SECONDRUN"] = "1";
  VCHECK(r36ar::secondrun_on(fake));   // (set: its value, as before)
  g_env = {{"VGPU_HOST_GPU_AFTERRUN", "1"}, {"VGPU_HOST_GPU_ALL", "0"}};
  VCHECK(!r36ar::secondrun_on(fake));
}

VTEST(the_queue_is_waited_for_only_while_its_helper_works_on_our_shapes) {
  const Dir t;
  const std::vector<std::pair<std::string, std::string>> todo = {{"00000000000000aa", "ra"}, {"00000000000000bb", "rb"}};   // (names as hash_text makes them: the queue lists no others)
  VCHECK(!r36ar::helper_busy(t.d));   // (no lock file)
  const int fd = ::open((t.d + "/lock").c_str(), O_RDWR | O_CREAT, 0644);
  VCHECK(fd >= 0 && !r36ar::helper_busy(t.d));   // (left by a helper that ended)
  VCHECK(::flock(fd, LOCK_EX | LOCK_NB) == 0);
  VCHECK(r36ar::helper_busy(t.d));
  VCHECK(!r36ar::wait_for_queue(t.d, todo));   // (it was given none of them)
  t.put("/lq/00000000000000bb.txt");
  VCHECK(r36ar::wait_for_queue(t.d, todo));
  t.put("/q/00000000000000cc.img");
  VCHECK(!r36ar::wait_for_queue(t.d, todo));   // (images first: a helper of our own is sooner)
  ::close(fd);
  VCHECK(!r36ar::helper_busy(t.d));
}

VTEST(the_open_shapes_at_exit) {
  const Dir t;
  r36ar::Pending p;
  p.add("aa", "ra"), p.add("bb", "rb"), p.add("cc", "rc"), p.add("aa", "ra");
  p.done("bb");        // (this run's helper)
  t.put("/done/Lcc");  // (another run's)
  const auto open = p.take(t.d);
  VCHECK(open.size() == 1 && open[0].first == "aa" && open[0].second == "ra");
  VCHECK(p.take(t.d).empty());
}

VTEST(a_run_is_held_only_when_the_wait_explains_its_loss) {
  VCHECK(!r36ar::hold_price(false, true, 7, 4, 6.4));
  VCHECK(r36ar::hold_price(true, false, -1, 4, 6.4));   // (not over yet)
  VCHECK(r36ar::hold_price(true, true, 7.0, 4.2, 6.4));   // (mini-B's default trial, docs/coldroute-r35.md)
  VCHECK(!r36ar::hold_price(true, true, 6.0, 4.2, 6.4));  // (it won all the same)
  VCHECK(!r36ar::hold_price(true, true, 20, 4.2, 6.4));   // (it would have lost anyway)
  VCHECK(r36ar::hold_price(true, true, 7.0, 4.2, 0));
  VCHECK(r36ar::max_held(false) == 1 && r36ar::max_held(true) == 2);
}

VTEST(a_card_trial_is_put_off_while_a_helper_works) {
  const Config2 c = cfg();
  Record2 r = after_cold();
  price(r, kCpu, 6.4);
  const Plan was = plan(&r, c);
  VCHECK(was.kind == Plan::Trial && was.policy != kCpu);
  const Plan q = r3::defer_card(was, r, c, 3);
  VCHECK(q.kind == Plan::Steady && q.policy == kCpu && q.ref == -1);   // (the best priced policy, no choice recorded)
  r.p[was.policy].held = 3;
  VCHECK(r3::defer_card(was, r, c, 3).policy == was.policy);   // (put off often enough)
  // Nothing priced yet (mini-h2048: the card first): the cpu's trial, unless the cold run rules it out.
  Record2 n = after_cold();
  n.steady = -1, n.cold_elig = 1;
  const Plan card = plan(&n, c);
  VCHECK(card.kind == Plan::Trial && card.policy == kCard);
  const Plan u = r3::defer_card(card, n, c, 3);
  VCHECK(u.kind == Plan::Trial && u.policy == kCpu && u.ref == kColdRef);
  n.pred_base_s = 1, n.pred_cpu_s = 1e6;
  VCHECK(r3::defer_card(card, n, c, 3).policy == kCard);
  // A choice, a steady run or the cpu's trial is never changed.
  Plan ch;
  ch.kind = Plan::Choice, ch.policy = kDefault;
  VCHECK(r3::defer_card(ch, r, c, 3).policy == kDefault);
}

VTEST(the_session_counts_a_put_off_trial_once_and_tries_it_later) {
  Table2 t;
  Record2& r = t[7];
  r = after_cold();
  price(r, kCpu, 6.4);
  const int want = plan(&r, cfg()).policy;
  {
    r27::Router router{r27::Config{}};
    Session s(cfg(), &router, false);
    s.set_defer(true);
    s.take(r);
    VCHECK(s.deferred() && s.the_plan().policy == kCpu && s.the_plan().kind == Plan::Steady);
    for (int u = 0; u < 200; ++u) s.unit(u * 1e-3, u * 1e-3, 0, 0, u * 1e-3, 0);
    s.store(r, -1);
    s.store(r, 6.3);
    VCHECK(r.p[want].held == 1 && r.p[want].n == 0 && r.p[want].aborted == 0 && r.choice == -1);
    VCHECK(r.p[kCpu].n == 2);
  }
  r27::Router router{r27::Config{}};
  Session s(cfg(), &router, false);
  s.set_defer(false);
  s.take(r);
  VCHECK(!s.deferred() && s.the_plan().policy == want);
  VCHECK(s.other_wall() > 0 && s.other_wall() <= 6.4);
}

// (6) A run shorter than its helper's first shape says so; the next one warms itself. AFTERRUN lets the helper go on, so nothing is said.
VTEST(a_run_too_short_for_its_helper_is_said_once) {
  VCHECK(r36ar::short_verdict(false, 1, 0) == 1);
  VCHECK(r36ar::short_verdict(true, 1, 0) == 0);
  VCHECK(r36ar::short_verdict(false, 0, 0) == 0);    // nothing to do
  VCHECK(r36ar::short_verdict(false, 65, 1) == -1);  // one shape came back: the slow first one is done
  char t[] = "/tmp/vgpu-r36-short-XXXXXX";
  VCHECK(::mkdtemp(t) != nullptr);
  const std::string d = t;
  VCHECK(!r36ar::short_said(d));
  r36ar::say_short(d, true);   // (no cs directory: nothing to write, nothing breaks)
  VCHECK(!r36ar::short_said(d));
  VCHECK(::mkdir((d + "/cs").c_str(), 0700) == 0);
  r36ar::say_short(d, true);
  VCHECK(r36ar::short_said(d));
  r36ar::say_short(d, true);
  r36ar::say_short(d, false);
  VCHECK(!r36ar::short_said(d));
  ::rmdir((d + "/cs").c_str());
  ::rmdir(d.c_str());
}

VTEST_MAIN
