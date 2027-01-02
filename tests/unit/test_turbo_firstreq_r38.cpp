// Round 38 part Z (patch 0235, docs/firstreq-r38.md): vgpu/host_gpu_r38_firstreq.hpp and what uses it: the cut a worker makes with a module's card text, the recorded kernels compiled
// behind the one a launch waits for, and the library warm records that grow a line at a time. No card.
#include <sys/wait.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <vector>

#include "vgpu/host_gpu_r28_load.hpp"
#include "vgpu/host_gpu_r34_safewarm.hpp"
#include "vgpu/host_gpu_r35_heapwarm.hpp"
#include "vgpu/host_gpu_r36_newlen.hpp"
#include "vgpu/host_gpu_r38_firstreq.hpp"
#include "vgpu/host_gpu_r38_ltqueue.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

namespace {
const char* const kText =
    ".version 8.5\n.target sm_120\n.address_size 64\n\n.global .align 4 .b8 g[4];\n"
    ".visible .entry a(\n\t.param .u64 a_0\n)\n{\n\tret;\n}\n"
    ".func helper()\n{\n\tret;\n}\n"
    ".visible .entry b(\n\t.param .u64 b_0\n)\n{\n\tnop;\n\tret;\n}\n";
struct Dir {
  std::string path;
  Dir() {
    char t[] = "/tmp/vgpu-r38fr-XXXXXX";
    path = ::mkdtemp(t);
  }
  ~Dir() {
    if (std::system(("rm -rf '" + path + "'").c_str())) {}
  }
};
std::string read(const std::string& p) { return r28load::read_file(p); }
void write(const std::string& p, const std::string& t) {
  FILE* f = std::fopen(p.c_str(), "wb");
  VCHECK(f && std::fwrite(t.data(), 1, t.size(), f) == t.size());
  std::fclose(f);
}
r34sw::Shape shape(int k) {
  LibGemm g;
  g.ta = 0, g.tb = 0, g.m = 64, g.n = k, g.k = 64, g.lda = 64, g.ldb = 64, g.ldc = 64;
  g.atype = 2, g.btype = 2, g.ctype = 2, g.compute = 68, g.algo = -1, g.batch = 1;
  return r34sw::Shape{0, static_cast<uint64_t>(k), g};
}
// The shapes a run would read: r34sw_open's loop.
std::vector<int64_t> shapes(const std::string& p, size_t* bad) {
  std::vector<int64_t> out;
  *bad = 0;
  FILE* f = std::fopen(p.c_str(), "rb");
  char buf[1024];
  while (f && std::fgets(buf, sizeof buf, f)) {
    std::string s(buf);
    r34sw::Shape sh;
    if (r38fr::whole_line(&s) && r34sw::parse(s, &sh)) out.push_back(sh.g.n);
    else ++*bad;
  }
  if (f) std::fclose(f);
  return out;
}
}  // namespace

// The switch the store's and the worker's parts below are run with, asked for by name: the suite is also run with VGPU_HOST_GPU_DEFAULTS=0. Read once a process, so set before main.
[[maybe_unused]] const int kCardkeepSet = ::setenv("VGPU_HOST_GPU_CARDKEEP", "1", 1);

VTEST(three_switches_are_defaults_cardkeep_is_not_and_defaults_off_turns_them_off) {
  VCHECK(!r28_default_on("VGPU_HOST_GPU_CARDKEEP"));   // (off: docs/firstreq-r39.md)
  VCHECK(!r38fr::on_value(r28_env_with("VGPU_HOST_GPU_CARDKEEP", [](const char*) -> const char* { return nullptr; })));
  for (const char* n : {"VGPU_HOST_GPU_WARMAPPEND", "VGPU_HOST_GPU_PARSEKEEP", "VGPU_HOST_GPU_LTQUEUE"}) {
    VCHECK(r28_default_on(n));
    const auto none = [](const char*) -> const char* { return nullptr; };
    const auto off = [](const char* v) -> const char* { return std::strcmp(v, "VGPU_HOST_GPU_DEFAULTS") ? nullptr : "0"; };
    VCHECK(r38fr::on_value(r28_env_with(n, none)));
    VCHECK(!r38fr::on_value(r28_env_with(n, off)));
  }
  VCHECK(!r38fr::on_value(nullptr) && !r38fr::on_value("") && !r38fr::on_value("0") && !r38fr::on_value("off") && r38fr::on_value("1"));
}

VTEST(a_product_is_queued_without_the_wait_in_turbo_mode_with_libq_only) {
  static std::map<std::string, std::string> env;
  const auto get = +[](const char* n) -> const char* {
    const auto it = env.find(n);
    return it == env.end() ? nullptr : it->second.c_str();
  };
  env = {{"VGPU_HOST_GPU", "turbo"}};
  VCHECK(r38lt::on_with(get) == r30libq_switches(get).on && r38lt::on_with(get));
  for (const auto& [k, v] : std::map<std::string, std::string>{{"VGPU_HOST_GPU_LTQUEUE", "0"}, {"VGPU_HOST_GPU_LIBQ", "0"}, {"VGPU_HOST_GPU_DEFAULTS", "0"}, {"VGPU_HOST_GPU", "exact"}}) {
    env = {{"VGPU_HOST_GPU", "turbo"}};
    env[k] = v;
    VCHECK(!r38lt::on_with(get));
  }
  env = {};
  VCHECK(!r38lt::on_with(get));
}

VTEST(the_worker_s_cut_is_the_one_the_launching_thread_would_make) {
  const std::string text = kText;
  const r38fr::Cut c = r38fr::cut_of(text);
  std::vector<r28cold::PtxFn> fns;
  r28cold::ModuleFacts facts;
  VCHECK(c.made && c.ok && r28cold::list_functions(text, &fns, &facts));
  VCHECK(c.fns.size() == 3 && fns.size() == 3 && c.facts.any_global == facts.any_global && c.facts.special == facts.special);
  for (size_t i = 0; i < fns.size(); ++i) VCHECK(c.fns[i].name == fns[i].name && c.fns[i].entry == fns[i].entry && c.fns[i].begin == fns[i].begin && c.fns[i].end == fns[i].end);
  VCHECK(r28cold::one_kernel(text, c.fns, "b") == r28cold::one_kernel(text, fns, "b") && !r28cold::one_kernel(text, c.fns, "b").empty());
  const r38fr::Cut no = r38fr::cut_of("/* a comment the cut does not read */\n" + text);
  VCHECK(no.made && !no.ok);
}

VTEST(the_store_gives_the_cut_with_its_text_once) {
  auto src = std::make_shared<CardSource>();
  CardCandidate cand;
  cand.kind = CardCandidate::Ptx;
  cand.arch = 120;
  cand.bytes = kText;
  src->candidates.push_back(cand);
  r28load::Params p;
  p.sm = 120, p.scan = p.ptxcard = p.rewrite = true;
  r28load::Store store(1);
  VCHECK(store.submit(src, p));
  store.idle();
  PtxCardText ct;
  r38fr::Cut cut;
  VCHECK(store.rewrite(cand.bytes, false, 0, 0, &ct, &cut));
  VCHECK(ct.ok && cut.made && cut.ok);
  std::vector<r28cold::PtxFn> fns;
  VCHECK(r28cold::list_functions(ct.text, &fns));
  VCHECK(fns.size() == cut.fns.size() && fns.back().begin == cut.fns.back().begin && fns.back().end == cut.fns.back().end);   // (of the rewritten text, not of the module's)
  r38fr::Cut again;
  VCHECK(!store.rewrite(cand.bytes, false, 0, 0, &ct, &again) && !again.made);
  store.stop();
}

VTEST(the_record_s_kernels_are_asked_for_once_in_order_and_within_the_budget) {
  const r38fr::Cut c = r38fr::cut_of(kText);
  std::set<std::string> have;
  const auto asked = [&](const std::string& n) { return have.count(n) != 0; };
  size_t left = 1 << 20;
  auto k = r38fr::kept_kernels({"b", "gone", "helper", "a"}, c.fns, asked, &left);   // (a kernel the library no longer has, and a function, ask for nothing)
  VCHECK(k.size() == 2 && k[0].first == "b" && k[1].first == "a" && left == (1u << 20) - k[0].second - k[1].second);
  have.insert("b");
  left = 1 << 20;
  k = r38fr::kept_kernels({"b", "a"}, c.fns, asked, &left);
  VCHECK(k.size() == 1 && k[0].first == "a");
  left = k[0].second - 1;
  VCHECK(r38fr::kept_kernels({"a"}, c.fns, asked, &left).empty());
}

VTEST(kept_kernels_wait_for_no_quiet_moment_but_go_behind_what_a_launch_asked_for) {
  std::mutex m;
  std::vector<std::string> order;
  r28cold::Compiler q(1, [&](const std::string& t, void** mod) {
    if (t == "first") ::usleep(50000);   // (the others are all queued by then)
    std::lock_guard<std::mutex> g(m);
    order.push_back(t);
    *mod = &order;
    return 0;
  }, nullptr);
  const auto t0 = std::chrono::steady_clock::now();
  auto first = q.submit("first");
  ::usleep(5000);
  auto k1 = q.submit_later([] { return std::string("kept1"); }, -1);
  auto k2 = q.submit_later([] { return std::string("kept2"); }, -1);
  auto guess = q.submit_later([] { return std::string("guess"); }, 0);
  auto asked = q.submit("asked");
  q.wait(k2);
  const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  VCHECK(order.size() >= 4 && order[0] == "first" && order[1] == "asked" && order[2] == "kept1" && order[3] == "kept2");
  VCHECK(s < 0.25);                                                  // (a guess sits out 250 ms without a launch)
  q.wait(guess);
  VCHECK(order.back() == "guess" && first->rc == 0 && asked->rc == 0 && k1->rc == 0);
  q.finish(1);
}

// (round 39 part d, patch 0255)
VTEST(with_cardkeep_settled_the_routers_first_card_run_compiles_nothing_ahead) {
  VCHECK(!r28_default_on("VGPU_HOST_GPU_CARDKEEP_SETTLED"));
  VCHECK(r38fr::kept_ahead(false, false) && r38fr::kept_ahead(false, true) && r38fr::kept_ahead(true, false));
  VCHECK(!r38fr::kept_ahead(true, true));
}

// (round 39 part d, patch 0244, VGPU_HOST_GPU_CARDKEEP_QUIET) The driver compiles one module at a time: while it compiles, not only looks up, a kept kernel waits for a quiet moment as a guess does.
VTEST(kept_kernels_the_driver_has_to_compile_wait_for_a_quiet_moment_with_the_switch) {
  for (const bool on : {false, true})
    for (const bool compiles : {false, true}) {
      std::mutex m;
      std::vector<std::string> order;
      r28cold::Compiler q(1, [&](const std::string& t, void** mod) {
        if (compiles || t == "hold") ::usleep(30000);
        std::lock_guard<std::mutex> g(m);
        order.push_back(t);
        *mod = &order;
        return 0;
      }, nullptr, on);
      const auto hold = q.submit("hold");   // (the kept one is queued by the time the next is done)
      const auto a = q.submit("a");
      const auto kept = q.submit_later([] { return std::string("kept"); }, -1);
      q.launched();
      q.wait(a);
      const auto t0 = std::chrono::steady_clock::now();
      q.wait(kept);
      const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      VCHECK((order == std::vector<std::string>{"hold", "a", "kept"}));
      if (on && compiles) VCHECK(s >= 0.2);   // (kQuiet after the last thing asked for)
      else VCHECK(s < 0.2);
      // Asked for by a launch while it waits: compiled at once.
      const auto b = q.submit("b");
      const auto kept2 = q.submit_later([] { return std::string("kept2"); }, -1);
      q.wait(b);
      q.ask(kept2, 0);
      const auto t1 = std::chrono::steady_clock::now();
      q.wait(kept2);
      VCHECK(std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count() < 0.2 && kept2->rc == 0);
      q.finish(1);
    }
  VCHECK(!r28_default_on("VGPU_HOST_GPU_CARDKEEP_QUIET"));   // (off: docs/firstreq-r39.md)
}

VTEST(lines_are_added_at_the_end_and_a_torn_one_costs_only_itself) {
  Dir d;
  const std::string p = d.path + "/x.warm";
  size_t bad = 0;
  VCHECK(!r38fr::append_line(d.path + "/none/x.warm", "w"));   // (no directory: the caller makes it)
  VCHECK(errno == ENOENT);
  for (int k = 1; k <= 3; ++k) VCHECK(r38fr::append_line(p, r34sw::format(shape(k))));
  VCHECK((shapes(p, &bad) == std::vector<int64_t>{1, 2, 3}) && bad == 0);
  const std::string whole = read(p);
  VCHECK(whole == r34sw::format(shape(1)) + "\n" + r34sw::format(shape(2)) + "\n" + r34sw::format(shape(3)) + "\n");   // (what the older writer wrote: older builds read it)
  // Cut at every byte of the last line, then added to.
  const size_t last = whole.rfind('\n', whole.size() - 2) + 1;
  for (size_t cut = last; cut < whole.size(); ++cut) {
    write(p, whole.substr(0, cut));
    VCHECK((shapes(p, &bad) == std::vector<int64_t>{1, 2}));       // (never a third shape read from a part of a line)
    VCHECK(r38fr::append_line(p, r34sw::format(shape(9))));
    VCHECK((shapes(p, &bad) == std::vector<int64_t>{1, 2, 9}) && bad == (cut == last ? 0u : 1u));
  }
  // Bad lines in the middle.
  write(p, r34sw::format(shape(1)) + "\nnoise\n\n" + r34sw::format(shape(2)) + "\n");
  VCHECK(r38fr::append_line(p, r34sw::format(shape(3))));
  VCHECK((shapes(p, &bad) == std::vector<int64_t>{1, 2, 3}) && bad == 2);
}

VTEST(processes_that_add_at_once_do_not_mix_their_lines) {
  Dir d;
  const std::string p = d.path + "/x.warm";
  for (int c = 0; c < 4; ++c)
    if (::fork() == 0) {
      for (int k = 1; k <= 200; ++k) r38fr::append_line(p, r34sw::format(shape(1000 * (c + 1) + k)));
      ::_exit(0);
    }
  while (::wait(nullptr) > 0) {}
  size_t bad = 0;
  const std::vector<int64_t> got = shapes(p, &bad);
  VCHECK(got.size() == 800 && bad == 0 && std::set<int64_t>(got.begin(), got.end()).size() == 800);
}

VTEST(only_kernels_an_earlier_run_recorded_are_kept) {
  Dir dir;
  const std::string p = dir.path + "/parse.r36";
  using Names = std::vector<std::string>;
  {
    r36nl::Keep k(p);
    k.used(7, "a");
    k.used(7, "b");
    VCHECK(k.names(7) == (Names{"a", "b"}) && k.names_before(7).empty());   // (a first-ever run asks for nothing ahead)
  }
  r36nl::Keep k(p);
  k.used(7, "c");
  k.used(9, "d");
  VCHECK(k.names_before(7) == (Names{"a", "b"}) && k.names(7).size() == 3);
  VCHECK(k.names_before(9).empty() && k.names_before(8).empty());
}

VTEST(the_heap_warmer_s_first_look_goes_in_small_pieces) {
  using namespace vgpu::hostgpu::r35hw;
  VCHECK(piece_bytes(true) == kFirstPiece && piece_bytes(false) == kPiece);
  VCHECK(kFirstPiece % 4096 == 0 && kFirstPiece * 8 <= kPiece && kFirstPauseUs > 0);
}

VTEST_MAIN
