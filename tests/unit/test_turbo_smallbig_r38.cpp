// Round 38 part S (patch 0229, docs/smallbig-r38.md): what VGPU_HOST_GPU_CARDSTORES, _CARDEDGES, _GRAPHSAME, _PINREAD and _ROUTE_SERVER decide (vgpu/host_gpu_r38_smallbig.hpp),
// and a card graph's keys with the edges in them. No driver, no card.
#include <map>
#include <memory>
#include <unordered_map>
#include <vector>

#include "vgpu/host_gpu_r26_graph.hpp"
#include "vgpu/host_gpu_r28_defaults.hpp"
#include "vgpu/host_gpu_r28_route2.hpp"
#include "vgpu/host_gpu_r29_router3.hpp"
#include "vgpu/host_gpu_r38_smallbig.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

VTEST(on_only_with_1) {
  VCHECK(!r38sb::switch_on(nullptr));
  VCHECK(!r38sb::switch_on(""));
  VCHECK(!r38sb::switch_on("0"));
  VCHECK(!r38sb::switch_on("10"));
  VCHECK(r38sb::switch_on("1"));
}

namespace {
r38sb::Plan settled() {
  r38sb::Plan p;
  p.sw = p.router = p.fixed_card = true;
  p.card_runs = 3;
  p.default_runs = 1;
  return p;
}
}  // namespace

VTEST(stores_are_left_unrecorded_only_in_a_run_the_record_gives_to_the_card) {
  VCHECK(r38sb::stores_unrecorded(settled()));
  auto p = settled();
  p.sw = false;
  VCHECK(!r38sb::stores_unrecorded(p));
  p = settled(), p.router = false;   // no record, or VGPU_HOST_GPU_ALL=1 (which has no router)
  VCHECK(!r38sb::stores_unrecorded(p));
  p = settled(), p.fixed_card = false;   // a cold run: the size policy reads the map
  VCHECK(!r38sb::stores_unrecorded(p));
  p = settled(), p.verify = true;
  VCHECK(!r38sb::stores_unrecorded(p));
  p = settled(), p.dead = true;
  VCHECK(!r38sb::stores_unrecorded(p));
  p = settled(), p.backed_off = true;
  VCHECK(!r38sb::stores_unrecorded(p));
}

// The default route's first run of a large model (qwen3.5:35b under Ollama with the recording off by hand did not end in 7 minutes, docs/smallbig-r38.md):
// its size policy lives on the write map, so nothing but a plan for the card may leave the stores out.
VTEST(the_default_route_records_whatever_the_record_says) {
  r38sb::Plan cold;   // no record yet
  cold.sw = true;
  VCHECK(!r38sb::stores_unrecorded(cold));
  cold.router = true;   // a record, and the run is on the default policy all the same (the steady run, a trial that ended)
  cold.default_runs = 1;
  VCHECK(!r38sb::stores_unrecorded(cold));
  cold.card_runs = 5;
  VCHECK(!r38sb::stores_unrecorded(cold));
}

VTEST(a_program_that_changed_sides_keeps_the_recording) {
  auto p = settled();
  p.card_sides = 1;
  VCHECK(!r38sb::stores_unrecorded(p));
  p = settled(), p.default_sides = 40;   // the card's own runs are what counts, once there is one
  VCHECK(r38sb::stores_unrecorded(p));
  p.card_runs = 0;                       // the card's first run: the default policy's run is all there is
  VCHECK(!r38sb::stores_unrecorded(p));
  p.default_sides = 0;
  VCHECK(r38sb::stores_unrecorded(p));
  p.default_runs = 0;
  VCHECK(!r38sb::stores_unrecorded(p));
}

VTEST(edges_are_kept_between_two_kernels_of_a_chain) {
  const r38sb::Link first{true, true, 0, 0, 0}, pdl{true, true, 1, 0, 1}, plain{true, true, 0, 0, 0}, copy{false, true, 0, 0, 0};
  VCHECK(r38sb::chain(std::vector<r38sb::Link>{first, pdl, copy, plain}));
  auto fork = pdl;
  fork.one_dep = false;   // two dependencies, or one that is not the node before
  VCHECK(!r38sb::chain(std::vector<r38sb::Link>{first, pdl, fork}));
  VCHECK(r38sb::programmatic(first, pdl));
  VCHECK(!r38sb::programmatic(first, plain));
  VCHECK(!r38sb::programmatic(copy, pdl));
  VCHECK(!r38sb::programmatic(first, copy));
  auto other = pdl;
  other.from_port = 2;   // launch completion: another edge, made a full one
  VCHECK(!r38sb::programmatic(first, other));
  other = pdl, other.type = 0;
  VCHECK(!r38sb::programmatic(first, other));
  other = pdl, other.to_port = 1;
  VCHECK(!r38sb::programmatic(first, other));
}

VTEST(a_card_graph_made_with_other_edges_is_not_the_same_graph) {
  const int stub = 0;
  std::vector<std::vector<uint8_t>> args = {{1, 2, 3, 4}};
  r26g::NodeView v;
  v.func = &stub;
  v.args = &args;
  v.edge = true;
  const r26g::NodeKey k = r26g::NodeKey::of(v);
  VCHECK(k.edge);
  VCHECK(k.matches(v));
  v.edge = false;
  VCHECK(!k.matches(v));
}

VTEST(the_table_counts_every_use_but_peek) {
  r38sb::ExecTable<std::unordered_map<void*, std::unique_ptr<int>>> t;
  int a = 0, b = 0;
  uint64_t g = t.generation();
  const auto grew = [&] { const uint64_t was = g; g = t.generation(); return g > was; };
  t[&a] = std::make_unique<int>(7);
  VCHECK(grew());
  VCHECK(t.peek(static_cast<void*>(&a)) != t.peek_end());
  VCHECK_EQ(*t.peek(static_cast<void*>(&a))->second, 7);
  VCHECK(t.peek(static_cast<void*>(&b)) == t.peek_end());
  VCHECK(!grew());
  VCHECK(t.find(static_cast<void*>(&a)) != t.end());   // (cudaGraphExecUpdate and every other call that takes an exec to change it)
  VCHECK(grew());
  for (auto& kv : t) *kv.second = 8;
  VCHECK(grew());
  VCHECK_EQ(t.erase(static_cast<void*>(&a)), size_t{1});
  VCHECK(grew());
}

VTEST(a_replayed_graph_is_the_same_until_the_table_is_used) {
  r38sb::Replayed r;
  int a = 0, b = 0;
  VCHECK(!r.same(&a, 1));
  r.note(&a, 5);
  VCHECK(r.same(&a, 5));
  VCHECK(!r.same(&a, 6));
  VCHECK(!r.same(&b, 5));
  r.note(&a, 6);
  VCHECK(r.same(&a, 6));
  r.forget(&a);
  VCHECK(!r.same(&a, 6));
  std::vector<int> many(r38sb::Replayed::kMost + 10);
  for (int& x : many) r.note(&x, 9);
  VCHECK(r.size() <= r38sb::Replayed::kMost);
  VCHECK(r.same(&many.back(), 9));
}

VTEST(a_page_locked_block_is_registered_at_its_second_large_read) {
  r38sb::HostBlocks h;
  r38sb::HostBlocks::Block b;
  const uint64_t base = 0x7f0000000000ull, mib = 1ull << 20;
  h.made(base, 8 * mib);
  h.made(base + 16 * mib, 4096);                        // too small to be read in one large copy
  h.made(base + 32 * mib, r38sb::kPinBlockMax + 4096);  // too large to be registered for its reads
  VCHECK(!h.wants(base, 4096, &b));                     // a small copy is not counted
  VCHECK(!h.wants(base + mib, mib, &b));
  VCHECK(h.wants(base + mib, mib, &b));
  VCHECK_EQ(b.base, base);
  VCHECK_EQ(b.size, 8 * mib);
  VCHECK(!h.touches(base, 8));
  h.registered(base, true);
  VCHECK(!h.wants(base + mib, mib, &b));                // once
  VCHECK(h.touches(base, 8));
  VCHECK(h.touches(base - 4, 8));
  VCHECK(h.touches(base + 8 * mib - 1, mib));
  VCHECK(!h.touches(base + 8 * mib, mib));
  VCHECK(!h.touches(base - 8, 8));
  for (int i = 0; i < 3; ++i) VCHECK(!h.wants(base + 16 * mib, r38sb::kPinReadMin, &b) && !h.wants(base + 32 * mib, mib, &b));
  VCHECK(!h.wants(base + 7 * mib, 2 * mib, &b));        // past its end
}

VTEST(a_block_is_let_go_before_it_is_freed) {
  r38sb::HostBlocks h;
  r38sb::HostBlocks::Block b;
  const uint64_t base = 0x7f0000000000ull, mib = 1ull << 20;
  h.made(base, mib);
  VCHECK(!h.freed(base));                               // never registered: nothing to undo
  h.made(base, 2 * mib);                                // the same address, another block
  (void)h.wants(base, mib, &b);
  VCHECK(h.wants(base, mib, &b));
  VCHECK_EQ(b.size, 2 * mib);
  h.registered(base, true);
  VCHECK(h.freed(base));
  VCHECK(!h.freed(base));
  VCHECK(!h.touches(base, mib));
  h.made(base, mib);
  (void)h.wants(base, mib, &b);
  VCHECK(h.wants(base, mib, &b));
  h.registered(base, false);                            // the driver said no: not asked again
  VCHECK(!h.wants(base, mib, &b));
  h.made(base + 4 * mib, mib);
  (void)h.wants(base + 4 * mib, mib, &b);
  VCHECK(h.wants(base + 4 * mib, mib, &b));
  h.registered(base + 4 * mib, true);
  const auto all = h.release_all();                     // the program's mapped memory is registered as a whole from now on
  VCHECK_EQ(all.size(), size_t{1});
  VCHECK(all.count(base + 4 * mib) == 1);
  VCHECK(!h.wants(base + 4 * mib, mib, &b) && !h.touches(base + 4 * mib, 8));
}

VTEST(the_drivers_structures) {
  r38sb::LaunchAttribute a;
  VCHECK_EQ(sizeof a, size_t{72});
  VCHECK_EQ(reinterpret_cast<char*>(&a.value) - reinterpret_cast<char*>(&a), std::ptrdiff_t{8});
  r38sb::LaunchConfig c;
  VCHECK_EQ(sizeof c, size_t{56});
  VCHECK_EQ(reinterpret_cast<char*>(&c.stream) - reinterpret_cast<char*>(&c), std::ptrdiff_t{32});
  VCHECK_EQ(reinterpret_cast<char*>(&c.attrs) - reinterpret_cast<char*>(&c), std::ptrdiff_t{40});
}

VTEST(a_run_without_the_recording_does_not_go_back_to_the_default) {
  VCHECK(r38sb::stays_on_card(true, 23, false));
  VCHECK(!r38sb::stays_on_card(true, 0, false));    // recorded: the default policy as ever
  VCHECK(!r38sb::stays_on_card(false, 23, false));  // the card's own plan, or the CPU's
  VCHECK(!r38sb::stays_on_card(true, 23, true));    // all-card has backed off for good
}

// ---- VGPU_HOST_GPU_ROUTE_SERVER: a server's settled plan (vgpu/host_gpu_r28_route2.hpp) ----
namespace {
namespace r2 = r28route2;
constexpr uint64_t kServer = 0x5e4eull;
r2::Config2 server_config(bool on) {
  r2::Config2 c;
  c.route3 = c.lib_free = c.first_cheapest = true;
  c.again_ratio = 1.10;
  c.server = on;
  return c;
}
struct Ran {
  bool ended = false;
  int policy = -1;
};
// One process under the record's plan: `requests` of 500 units of `each` seconds, `idle` seconds before each but the first.
Ran serve(r2::Table2& t, bool on, int requests, double idle, double each) {
  r27::Router router{r27::Config{}};
  r2::Session s(server_config(on), &router, false);
  if (t.count(kServer)) s.take(t[kServer]);
  double now = 0, cpu = 0;
  for (int q = 0; q < requests; ++q) {
    if (q) now += idle, cpu += 0.0001;
    for (int u = 0; u < 500; ++u) {
      s.unit(now, cpu, 0, 0, 1.0 + now, 0);
      if (s.take_checkpoint()) s.store(t[kServer], -1);
      now += each, cpu += each;
    }
  }
  Ran r{s.ended(), s.the_plan().policy};
  s.store(t[kServer], 1.0 + now);
  return r;
}
// The default at 6 ms a unit priced once, the card at 5 ms priced three times: settled on the card.
r2::Table2 settled_server(bool on) {
  r2::Table2 t;
  r2::Record2 r;
  r.runs = 4;
  r.steady = r2::kDefault;
  r.choice = r2::kCard;
  r.p[r2::kCpu].aborted = 1;
  for (const int p : {static_cast<int>(r2::kDefault), static_cast<int>(r2::kCard)}) {
    r2::Meter m(server_config(on));
    const double each = p == r2::kCard ? 0.005 : 0.006;
    for (int u = 0; u < 1000; ++u) m.unit(u * each, -1, 0, 0);
    for (int n = 0; n < (p == r2::kCard ? 3 : 1); ++n) m.merge(r.p[p], 1.0 + 1000 * each, true);
  }
  t[kServer] = r;
  return t;
}
}  // namespace

VTEST(a_server_that_waited_keeps_its_settled_plan) {
  for (const bool on : {false, true}) {
    r2::Table2 t = settled_server(on);
    Ran r = serve(t, on, 2, 0, 0.005);   // as the runs in the record
    VCHECK(!r.ended && r.policy == r2::kCard);
    for (int run = 0; run < 3; ++run) {
      r = serve(t, on, 3, 60, 0.005);    // a minute between requests
      VCHECK_EQ(r.ended, !on && run < 2);   // (without the switch: two such runs, and the card is ruled out)
      VCHECK_EQ(r.policy, static_cast<int>(on || run < 2 ? r2::kCard : r2::kDefault));
    }
    const r2::Price& card = t[kServer].p[r2::kCard];
    VCHECK_EQ(card.aborted, on ? 0u : 2u);
    VCHECK(!on || (card.wall_s > 5.9 && card.wall_s < 6.1));   // the price is the priced amount of work's, less the waiting
  }
}

VTEST(a_server_asked_more_keeps_its_settled_plan_and_price) {
  r2::Table2 t = settled_server(true);
  for (int run = 0; run < 3; ++run) {
    const Ran r = serve(t, true, 20, 1, 0.005);   // ten times the units of the record's runs
    VCHECK(!r.ended && r.policy == r2::kCard);
  }
  VCHECK(t[kServer].p[r2::kCard].wall_s < 6.1);
  t = settled_server(false);
  VCHECK(serve(t, false, 20, 1, 0.005).ended);
}

VTEST(a_settled_plan_that_is_slower_for_the_same_work_still_ends) {
  for (const bool on : {false, true}) {
    r2::Table2 t = settled_server(on);
    VCHECK(serve(t, on, 2, 0, 0.02).ended);
    VCHECK_EQ(t[kServer].p[r2::kCard].aborted, 1u);
    t = settled_server(on);
    VCHECK(serve(t, on, 4, 0, 0.02).ended);
  }
}

// ---- VGPU_HOST_GPU_CARDSTORES_ONCE (patch 0237): the card's first run compiles kernels no run before it had ----
namespace {
// A whole program of 1000 units under the record's plan. Under the card's plan it waits `load` seconds for each of 60 kernels from unit 300 on.
// `book`: 0 as patch 0229 left it (the waits are the run's own time), 1 one-time cost, 2 one-time cost and out of the first run's price.
Ran trial(r2::Table2& t, int book, double load) {
  r27::Router router{r27::Config{}};
  r2::Session s(server_config(true), &router, false);
  s.take(t[kServer]);
  const bool card = s.the_plan().policy == r2::kCard, first = r38sb::first_loads(s.record().p[r2::kCard].n, nullptr);
  r38sb::FirstLoads loads;
  double now = 0;
  for (int u = 0; u < 1000; ++u) {
    s.meter_mut().set_held(book == 2 ? loads.price_s : 0, 0);
    s.unit(now, now, 0, book ? loads.once_s : 0, 1.0 + now, 0);
    if (s.take_checkpoint()) s.store(t[kServer], -1);
    if (card && !s.ended() && u >= 300 && u < 360) now += loads.load(load, first);
    now += card && !s.ended() ? 0.005 : 0.006;
  }
  s.meter_mut().set_held(book == 2 ? loads.price_s : 0, 0);
  Ran r{s.ended(), s.the_plan().policy};
  s.store(t[kServer], 1.0 + now);
  return r;
}
// The default priced once, the card not tried yet.
r2::Table2 before_the_trial() {
  r2::Table2 t = settled_server(true);
  t[kServer].runs = 2;
  t[kServer].choice = -1;
  t[kServer].p[r2::kCard] = r2::Price{};
  return t;
}
}  // namespace

VTEST(what_a_first_run_pays_once) {
  r38sb::FirstLoads l;
  l.text(0.02, true);
  l.load(0.04, true);    // compiled
  l.load(0.002, true);   // read from the driver's cache: every run pays it
  VCHECK(l.once_s > 0.0619 && l.once_s < 0.0621);
  VCHECK(l.price_s > 0.0599 && l.price_s < 0.0601);
  r38sb::FirstLoads later;
  later.text(0.02, false);
  later.load(0.04, false);
  VCHECK(later.once_s > 0.0599 && later.price_s == 0);
  VCHECK(r38sb::first_loads(0, nullptr) && r38sb::first_loads(0, "") && r38sb::first_loads(0, "0"));
  VCHECK(!r38sb::first_loads(1, nullptr));   // the card has a priced run
  VCHECK(!r38sb::first_loads(0, "1"));       // the driver keeps nothing: every run compiles
}

VTEST(a_card_trial_with_an_empty_driver_cache_settles_on_the_card) {
  r2::Table2 t = before_the_trial();
  Ran r = trial(t, 0, 0.040);   // the waits held against the card: the trial ends and the card is out
  VCHECK(r.ended && r.policy == r2::kCard);
  VCHECK_EQ(trial(t, 0, 0.002).policy, static_cast<int>(r2::kDefault));
  t = before_the_trial();
  r = trial(t, 1, 0.040);       // one-time cost alone: it runs to its end and is priced with them, and loses
  VCHECK(!r.ended && r.policy == r2::kCard);
  VCHECK_EQ(trial(t, 1, 0.002).policy, static_cast<int>(r2::kDefault));
  t = before_the_trial();
  r = trial(t, 2, 0.040);
  VCHECK(!r.ended && r.policy == r2::kCard);
  VCHECK(t[kServer].p[r2::kCard].wall_s > 5.9 && t[kServer].p[r2::kCard].wall_s < 6.1);   // 1 s of start and 1000 units of 5 ms
  for (int run = 0; run < 3; ++run) {
    r = trial(t, 2, 0.002);     // from here on the cache has them
    VCHECK(!r.ended && r.policy == r2::kCard);
  }
}

VTEST(with_a_warm_driver_cache_the_trial_is_as_before) {
  for (const int book : {0, 1, 2}) {
    r2::Table2 t = before_the_trial();
    const Ran r = trial(t, book, 0.002);
    VCHECK(!r.ended && r.policy == r2::kCard);
    VCHECK_EQ(trial(t, book, 0.002).policy, static_cast<int>(r2::kCard));
  }
}

VTEST(a_card_trial_that_is_slower_for_its_own_work_still_ends) {
  r2::Table2 t = before_the_trial();
  r27::Router router{r27::Config{}};
  r2::Session s(server_config(true), &router, false);
  s.take(t[kServer]);
  for (int u = 0; u < 1000; ++u) s.unit(u * 0.02, u * 0.02, 0, 0, 1.0 + u * 0.02, 0);
  VCHECK(s.the_plan().policy == r2::kCard && s.ended());
}

VTEST_MAIN
