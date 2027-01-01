// Round 36 part R6 (patch 0181, docs/newlen-r36.md): vgpu/host_gpu_r36_newlen.hpp. VGPU_HOST_GPU_PARSENEXT, _PARSEKEEP, _CARDNEXT and _GRAPHFIRST are off unless "1"; a
// kernel's siblings are the names that differ from its own in one integer template argument, the widest first; with PARSENEXT the first use of a kernel has its
// siblings parsed by 0122's workers, and what the program takes from them is what its own parse gives; the record of the kernels used survives torn and foreign
// lines; a compile nobody asked for yet gives way to the others; what a graph's first replay may be made of (node_fits). No driver: turbo mode is stood in for by r33pa::test_turbo().
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "vgpu/exec/launch.hpp"
#include "vgpu/host_gpu_r28_cold.hpp"
#include "vgpu/host_gpu_r33_parseahead.hpp"
#include "vgpu/host_gpu_r36_newlen.hpp"
#include "vgpu/ptx/regalloc.hpp"
#include "vgpu/registry.hpp"
#include "vgpu/runtime/runtime.hpp"
#include "vtest.hpp"

using namespace vgpu;
namespace nl = vgpu::hostgpu::r36nl;
namespace pa = vgpu::hostgpu::r33pa;
namespace r26g = vgpu::hostgpu::r26g;
using Names = std::vector<std::string>;

namespace {
std::string kernel(const std::string& name, int add) {
  return ".visible .entry " + name + R"((.param .u64 out)
{
  .reg .b64 %p;
  .reg .b32 %v<3>;
  ld.param.u64 %p, [out];
  mov.u32 %v1, )" + std::to_string(add) + R"(;
  add.s32 %v2, %v1, 1;
  st.global.u32 [%p], %v2;
  ret;
}
)";
}
std::string module_text() {
  std::string t = ".version 7.8\n.target sm_80\n.address_size 64\n";
  for (int n : {8, 16, 32, 128}) t += kernel("_Z3mulILi" + std::to_string(n) + "ELb0EEvPj", n);
  return t + kernel("_Z3mulILi16ELb1EEvPj", 1016) + kernel("other", 5);
}
std::vector<uint8_t> arg(uint64_t v) {
  std::vector<uint8_t> b(8);
  std::memcpy(b.data(), &v, 8);
  return b;
}
}  // namespace

VTEST(switches_are_off_unless_1) {
  for (const char* v : {static_cast<const char*>(nullptr), "", "0", "off", "2", "10"}) VCHECK(!nl::switch_on(v));
  VCHECK(nl::switch_on("1"));
  VCHECK_EQ(pa::env_budget_later(nullptr), uint64_t{8} << 20);
  VCHECK_EQ(pa::env_budget_later("3"), uint64_t{3} << 20);
}

VTEST(siblings_differ_in_one_integer_argument) {
  const Names all = {"_Z1fILi8ELi4EEvv", "_Z1fILi16ELi4EEvv", "_Z1fILi96ELi4EEvv", "_Z1fILi128ELi4EEvv", "_Z1fILi16ELi8EEvv", "_Z1fILi8ELi8EEvv", "_Z1gILi16ELi4EEvv", "_Z1fILi16ELi4EEvi", "_Z1fILb0ELi4EEvv"};
  // the widest of the first argument, then by ratio; the second argument's only sibling is its widest
  const Names got = nl::siblings("_Z1fILi16ELi4EEvv", all);
  VCHECK_EQ(got.size(), size_t{4});
  VCHECK(got[0] == "_Z1fILi128ELi4EEvv" && got[1] == "_Z1fILi16ELi8EEvv" && got[2] == "_Z1fILi8ELi4EEvv" && got[3] == "_Z1fILi96ELi4EEvv");
  VCHECK(nl::siblings("_Z1fILi128ELi4EEvv", all).front() == "_Z1fILi96ELi4EEvv");   // (the widest itself: the nearest first)
  VCHECK(nl::siblings("plain", all).empty());
  VCHECK(nl::siblings("_Z1fILi", all).empty());
  Names many;
  for (int i = 1; i < 100; ++i) many.push_back("_Z1fILi" + std::to_string(i) + "EEvv");
  VCHECK_EQ(nl::siblings("_Z1fILi7EEvv", many).size(), nl::kMaxSiblings);
}

VTEST(siblings_parsed_ahead_are_the_kernels_themselves) {
  setenv("VGPU_HOST_GPU_PARSENEXT", "1", 1);
  unsetenv("VGPU_HOST_GPU_DEFAULTS");
  pa::test_turbo() = true;
  runtime::Runtime rt(load_gpu("nvidia/a10g"));
  auto& dev = rt.device(0);
  setenv("VGPU_LAZY_MODULE_BYTES", "0", 1);
  const uint64_t mod = dev.load_module(module_text());
  const uint64_t own = dev.load_prepared(dev.prepare_module(module_text()));   // (load_module in its two halves)
  unsetenv("VGPU_LAZY_MODULE_BYTES");
  const uint64_t out = dev.memory().alloc(16);
  const auto run = [&](uint64_t m, const char* n) {
    dev.launch(*dev.get_function(m, n), exec::LaunchConfig{}, {arg(out)}, dev.symbols(m));
    return dev.memory().load_scalar(out, 4);
  };
  VCHECK_EQ(run(mod, "_Z3mulILi16ELb0EEvPj"), 17ull);
  pa::Pool::get().idle();
  VCHECK_EQ(nl::ahead_stats().siblings.load(), 3ull);
  const uint64_t taken = pa::stats().taken.load();
  VCHECK_EQ(run(mod, "_Z3mulILi8ELb0EEvPj"), 9ull);
  VCHECK_EQ(run(mod, "_Z3mulILi32ELb0EEvPj"), 33ull);
  VCHECK_EQ(run(mod, "_Z3mulILi128ELb0EEvPj"), 129ull);
  VCHECK_EQ(pa::stats().taken.load(), taken + 3);
  VCHECK_EQ(run(mod, "_Z3mulILi16ELb1EEvPj"), 1017ull);   // (another flag: not guessed)
  VCHECK_EQ(run(mod, "other"), 6ull);
  VCHECK_EQ(pa::stats().taken.load(), taken + 3);
  const ptx::EntryFn* a = dev.get_function(mod, "_Z3mulILi128ELb0EEvPj");
  const ptx::EntryFn* b = dev.get_function(own, "_Z3mulILi128ELb0EEvPj");
  VCHECK(a != b);
  VCHECK_EQ(a->body.size(), b->body.size());
  VCHECK_EQ(ptx::analyze_registers(*a).regs_per_thread, ptx::analyze_registers(*b).regs_per_thread);
}

VTEST(record_of_the_kernels_used) {
  const std::string path = "/tmp/vtest-newlen-" + std::to_string(::getpid()) + ".r36";
  std::remove(path.c_str());
  {
    nl::Keep k(path);
    VCHECK(k.on() && k.names(7).empty());
    k.used(7, "a"), k.used(7, "b"), k.used(7, "a"), k.used(9, "a"), k.used(0, "no_digest"), k.used(7, "two\nlines");
  }
  {
    std::ofstream f(path, std::ios::app);
    f << "nonsense\n0000000000000007c\n00000000000000zz d\n0000000000000009 b\n0000000000000009 torn";   // (no newline: a run killed in the middle of its write)
  }
  nl::Keep k(path);
  VCHECK(k.names(7) == (Names{"a", "b"}));
  VCHECK(k.names(9) == (Names{"a", "b"}));
  VCHECK(k.names(8).empty());
  std::remove(path.c_str());
  nl::Keep none("");
  none.used(7, "a");
  VCHECK(!none.on() && none.names(7).empty());
}

VTEST(a_prepared_module_is_taken_once) {
  nl::Prep<int> never;
  VCHECK(!never.take());
  VCHECK(!never.begin());   // (the launching thread was first: a worker does not start)
  nl::Prep<int> p;
  VCHECK(p.begin());
  std::thread t([&] { p.done(std::make_shared<int>(5)); });
  const auto got = p.take();
  t.join();
  VCHECK(got && *got == 5);
  VCHECK(!p.take());
}

VTEST(a_guessed_compile_gives_way) {
  namespace c = vgpu::hostgpu::r28cold;
  std::mutex mu;
  std::condition_variable cv;
  bool go = false;
  Names order;
  c::Compiler q(1, [&](const std::string& t, void**) {
    std::unique_lock<std::mutex> g(mu);
    order.push_back(t);
    cv.wait(g, [&] { return go; });
    return t == "bad" ? 1 : 0;
  }, nullptr);
  const auto text = [](const char* t) { return [t] { return std::string(t); }; };
  const auto first = q.submit("first");
  std::atomic<int> looked{0};
  const auto look = [&](void*) { ++looked; };
  const auto g2 = q.submit_later(text("g2"), 2, look), g1 = q.submit_later(text("g1"), 1), g3 = q.submit_later(text("bad"), 3, look), g4 = q.submit_later(text("g4"), 4);
  VCHECK_EQ(q.pending(), size_t{1});   // (guesses hold nothing back)
  const auto real = q.submit("real");
  q.ask(g3, 0.5);   // (launched: now a compile like the others)
  VCHECK_EQ(q.pending(), size_t{3});
  {
    std::lock_guard<std::mutex> g(mu);
    go = true;
  }
  cv.notify_all();
  q.wait(g3);
  VCHECK(g3->state.load() == c::Job::kFailed);
  q.wait(g4);
  VCHECK(order == (Names{"first", "real", "bad", "g1", "g2", "g4"}));
  VCHECK_EQ(looked.load(), 1);   // (a module that loaded, and only then)
  VCHECK_EQ(q.pending(), size_t{0});
  q.wait(q.submit("again"));
  const auto g5 = q.submit_later(text("g5"), 1);   // (the worker sits out the quiet time: a launch does not)
  const auto t0 = std::chrono::steady_clock::now();
  q.ask(g5, 0.5);
  q.wait(g5);
  VCHECK(std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(200));
  const auto g6 = q.submit_later(text("g6"), 1);   // (nor does a guess start on the heels of a compile that took longer than the quiet time)
  {
    std::lock_guard<std::mutex> g(mu);
    go = false;
  }
  const auto slow = q.submit("slow");
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  {
    std::lock_guard<std::mutex> g(mu);
    go = true;
  }
  cv.notify_all();
  q.wait(slow);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  VCHECK(g6->state.load() == c::Job::kQueued);
  q.wait(g6);
  q.ask(g1, 0.5);   // (done already: nothing is queued again)
  VCHECK_EQ(q.pending(), size_t{0});
  VCHECK_EQ(q.finish(1.0), 0u);
  VCHECK(q.submit_later(text("late"), 1)->state.load() == c::Job::kDropped);
}

VTEST(what_a_first_replay_may_be_made_of) {
  const std::vector<std::vector<uint8_t>> args = {std::vector<uint8_t>(8), std::vector<uint8_t>(4)};
  r26g::NodeView v;
  v.args = &args;
  for (int d = 0; d < 3; ++d) v.grid[d] = 2, v.block[d] = 4;
  v.shared = 64;
  const std::vector<uint32_t> sizes = {8, 4};
  const std::vector<std::array<uint32_t, 3>> blocks = {{8, 4, 4}, {4, 4, 4}};
  VCHECK(nl::node_fits(sizes, blocks, 64, v) == nl::Refusal::None);
  VCHECK(nl::node_fits({8}, blocks, 64, v) == nl::Refusal::Args);
  VCHECK(nl::node_fits({8, 8}, blocks, 64, v) == nl::Refusal::Args);
  VCHECK(nl::node_fits(sizes, {{8, 4, 4}}, 64, v) == nl::Refusal::Block);
  VCHECK(nl::node_fits(sizes, blocks, 63, v) == nl::Refusal::Shared);
  v.grid[1] = 0;
  VCHECK(nl::node_fits(sizes, blocks, 64, v) == nl::Refusal::Empty);
  v.args = nullptr;
  VCHECK(nl::node_fits(sizes, blocks, 64, v) == nl::Refusal::Args);
  for (size_t i = 0; i < static_cast<size_t>(nl::Refusal::kCount); ++i) VCHECK(nl::refusal_name(static_cast<nl::Refusal>(i))[0]);
}

VTEST_MAIN
