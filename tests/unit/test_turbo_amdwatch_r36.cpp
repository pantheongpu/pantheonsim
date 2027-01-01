// Round 36 part O (docs/amdwatch-r36.md): the time limit of the AMD card path's calls, without a card: what VGPU_HOST_GPU_AMD_WATCHDOG_S means, the derived
// limits, and the helper thread (vgpu/amdcard_r36_watch.hpp). The path itself, against a card that hangs, is tools/amdcard-r33/run_stub.sh.
#include <sys/wait.h>

#include <chrono>
#include <cmath>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include "vgpu/amdcard_r30.hpp"
#include "vtest.hpp"

using namespace vgpu::amdcard;
using End = CardWorker::End;
using Clock = std::chrono::steady_clock;

static double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

VTEST(watchdog_switch) {
  for (const char* v : {static_cast<const char*>(nullptr), "", "x", "-1", "nan", "5s"}) {   // not a time: on, with the derived limit
    VCHECK(WatchConfig::parse(v).on);
    VCHECK_EQ(WatchConfig::parse(v).fixed_s, 0.0);
  }
  VCHECK(!WatchConfig::parse("0").on);
  VCHECK(!WatchConfig::parse("0.0").on);
  VCHECK(!WatchConfig::parse("off").on);
  VCHECK(WatchConfig::parse("2.5").on);
  VCHECK_EQ(WatchConfig::parse("2.5").fixed_s, 2.5);
  VCHECK_EQ(WatchConfig::parse("inf").fixed_s, WatchConfig::kMax);
}

VTEST(derived_limits) {
  const WatchConfig c;
  VCHECK_EQ(c.launch_limit(0.001, true, -1), 30.0);        // a short kernel: the floor
  VCHECK_EQ(c.launch_limit(100, true, -1), 400.0);         // four times the simulator's time
  VCHECK_EQ(c.launch_limit(0.001, true, 2), 100.0);        // fifty times the card's recorded time
  VCHECK_EQ(c.launch_limit(100, true, 2), 400.0);          // the longer of the two
  VCHECK_EQ(c.launch_limit(0.001, false, -1), 120.0);      // only the static guess: a longer floor (it does not see loops) ...
  VCHECK_EQ(c.launch_limit(50, false, -1), 200.0);
  VCHECK_EQ(c.launch_limit(1e6, false, -1), 600.0);        // ... and a cap (it can be many times too high)
  VCHECK_EQ(c.launch_limit(1e6, false, 0.01), 30.0);       // a guess never outweighs the card's own record
  VCHECK(c.launch_limit(1e300, true, -1) <= WatchConfig::kMax);
  VCHECK_EQ(c.call_limit(0), 30.0);
  VCHECK_EQ(c.call_limit(50'000'000), 31.0);
  const WatchConfig f = WatchConfig::parse("2");            // the given limit, for launches and copies; the start is never given less than the floor
  VCHECK_EQ(f.launch_limit(1000, true, 1000), 2.0);
  VCHECK_EQ(f.call_limit(1ull << 40), 2.0);
  VCHECK_EQ(f.start_limit(), 30.0);
  VCHECK_EQ(WatchConfig::parse("90").start_limit(), 90.0);
}

VTEST(worker_runs_jobs_in_order_on_one_other_thread) {
  CardWorker w;
  std::thread::id id{};
  int rc = -1, sum = 0;
  for (int i = 0; i < 20000; ++i) {
    VCHECK(w.run([&, i] {
      if (!i) id = std::this_thread::get_id();
      sum += id == std::this_thread::get_id();
      return i;
    }, 10, &rc) == End::Done);
    VCHECK_EQ(rc, i);
  }
  VCHECK_EQ(sum, 20000);
  VCHECK(id != std::this_thread::get_id());
  std::this_thread::sleep_for(std::chrono::milliseconds(20));   // (past the spin: the worker sleeps and is woken)
  VCHECK(w.run([] { return 7; }, 10, &rc) == End::Done);
  VCHECK_EQ(rc, 7);
  VCHECK(!w.busy() && !w.dead());
}

VTEST(worker_reports_a_throw) {
  CardWorker w;
  int rc = 0;
  VCHECK(w.run([]() -> int { throw 1; }, 10, &rc) == End::Done);
  VCHECK_EQ(rc, CardWorker::kThrew);
  VCHECK(w.run([] { return 0; }, 10, &rc) == End::Done);
  VCHECK_EQ(rc, 0);
}

VTEST(slow_job_under_the_limit_is_waited_for) {
  CardWorker w;
  int rc = -1;
  VCHECK(w.run([] { return std::this_thread::sleep_for(std::chrono::milliseconds(300)), 5; }, 10, &rc) == End::Done);
  VCHECK_EQ(rc, 5);
}

VTEST(expiry_abandons_the_job_and_keeps_what_it_holds) {
  CardWorker w;
  auto held = std::make_shared<std::vector<int>>(1000, 1);
  std::weak_ptr<std::vector<int>> weak = held;
  auto late = std::make_shared<std::atomic<int>>(0);
  int rc = -1;
  const auto t0 = Clock::now();
  VCHECK(w.run([held, late] {
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    (*held)[0] = 2;   // (still valid memory, long after run() returned)
    *late = 1;
    return 0;
  }, 0.1, &rc) == End::Expired);
  const double dt = since(t0);
  VCHECK(dt >= 0.099 && dt < 0.45);
  VCHECK_EQ(rc, -1);
  held.reset();
  VCHECK(w.dead() && w.busy());
  bool ran = false;
  VCHECK(w.run([&] { return ran = true, 0; }, 10, &rc) == End::Gone);   // at once
  for (int i = 0; i < 200 && !*late; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(20));
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  VCHECK_EQ(late->load(), 1);
  VCHECK(!weak.expired());
  VCHECK(!ran && w.dead() && w.busy());   // coming back late changes nothing
}

VTEST(forked_child_does_not_wait_for_the_parents_thread) {
  CardWorker w;
  int rc = 0;
  VCHECK(w.run([] { return 0; }, 10, &rc) == End::Done);
  const pid_t p = fork();
  if (!p) _exit(w.run([] { return 0; }, 10, &rc) == End::Gone ? 0 : 1);
  int st = -1;
  waitpid(p, &st, 0);
  VCHECK(WIFEXITED(st) && WEXITSTATUS(st) == 0);
  VCHECK(w.run([] { return 0; }, 10, &rc) == End::Done);
}

VTEST(a_lost_shape_stays_in_the_simulator_next_time) {
  std::map<uint64_t, RouteSeen> seen;
  RouteSeen lost;   // nine good launches, then one the card never finished; the simulator took 5 s over it
  lost.launches = 10, lost.card_n = 9, lost.card_sum = 0.09;
  ++lost.card_n, lost.card_sum += kLostCardS * static_cast<double>(lost.card_n);
  lost.sim_n = 1, lost.sim_sum = 5;
  seen[3] = lost;
  RouteSeen good;
  good.launches = 10, good.card_n = 10, good.card_sum = 0.1, good.sim_n = 1, good.sim_sum = 1;
  seen[5] = good;
  RouteRecord r;
  VCHECK(route_parse(route_format(route_merge({}, seen, 0.2)), &r));   // the value is inside the record's checks
  const RoutePlan p = route_plan(r, 0.25);
  VCHECK(p.of(3) == RouteAdvice::Sim);
  VCHECK(p.of(5) == RouteAdvice::Card);
  VCHECK_EQ(std::string(refusal_name(Refusal::Hung)), std::string("hung"));
}

VTEST_MAIN
