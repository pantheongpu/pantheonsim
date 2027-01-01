// Round 37 part J (patch 0204, docs/qwen4bypass-r37.md): VGPU_HOST_GPU_LAUNCHLANE's tables and tests (vgpu/host_gpu_r37_lane.hpp), and GateLock's hold for a launch. No card.
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "vgpu/host_gpu_r37_lane.hpp"
#include "vgpu/host_gpu_track.hpp"
#include "vtest.hpp"

namespace ln = vgpu::hostgpu::r37lane;
namespace lp = vgpu::hostgpu::r36lp;

static std::map<std::string, std::string> g_env;
static const char* get(const char* n) {
  auto it = g_env.find(n);
  return it == g_env.end() ? nullptr : it->second.c_str();
}

VTEST(the_lane_needs_launchpath) {
  g_env = {{"VGPU_HOST_GPU_DEFAULTS", "0"}, {"VGPU_HOST_GPU_LAUNCHLANE", "1"}};
  VCHECK(!ln::on_with(get));
  g_env["VGPU_HOST_GPU_LAUNCHPATH"] = "1";
  VCHECK(ln::on_with(get));
  for (const char* v : {"0", "", "yes", "11"}) {
    g_env["VGPU_HOST_GPU_LAUNCHLANE"] = v;
    VCHECK(!ln::on_with(get));
  }
}

static lp::Site site(const void* stub, uint32_t blocks, std::vector<uint16_t> sizes) {
  static int f;
  lp::Site s;
  s.stub = stub;
  s.shape = {blocks, 1, 1, 256, 1, 1, 0};
  s.nargs = static_cast<uint32_t>(sizes.size());
  for (size_t i = 0; i < sizes.size(); ++i) s.size[i] = sizes[i];
  s.card.f = &f;
  return s;
}

VTEST(an_entry_is_the_sites) {
  ln::Entry e;
  const lp::Site s = site(&e, 7, {8, 4, 100, 2040});
  VCHECK(ln::fill(&e, s, 3));
  VCHECK(e.stub == s.stub && e.shape == s.shape && e.nargs == 4 && e.answers == 3 && e.f == s.card.f);
  VCHECK(e.words[0] == 1 && e.words[1] == 0 && e.words[2] == 12 && e.words[3] == 255);
  VCHECK(!ln::fill(&e, site(&e, 7, {2048}), 3));   // (longer than an entry can say)
  lp::Site trap = s;
  trap.card.trap = true;
  VCHECK(ln::fill(&e, trap, 3) && e.trap && e.nargs == 4);
}

VTEST(entries_that_share_a_set_and_old_answers) {
  auto* t = ln::new_tables();
  VCHECK(t != nullptr);
  VCHECK(reinterpret_cast<uintptr_t>(t) % (2u << 20) == 0);
  int a, b, c;
  const auto put = [&](const void* stub, uint64_t answers) {
    const lp::Site s = site(stub, 1, {8});
    VCHECK(ln::fill(&t->place(9, stub, s.shape, answers), s, answers));
  };
  const lp::Shape sh = site(&a, 1, {}).shape;
  put(&a, 1), put(&b, 1);
  VCHECK(t->find(9, &a, sh, 1) && t->find(9, &b, sh, 1));
  VCHECK(!t->find(9, &a, sh, 2));                    // (answers have changed since)
  lp::Shape other = sh;
  other[0] = 2;
  VCHECK(!t->find(9, &a, other, 1));
  put(&c, 1);                                        // (a third takes the place of one of them)
  VCHECK(t->find(9, &c, sh, 1) && (t->find(9, &a, sh, 1) != nullptr) != (t->find(9, &b, sh, 1) != nullptr));
  put(&a, 2);                                        // (an entry of old answers goes first)
  VCHECK(t->find(9, &a, sh, 2));
  for (uint32_t i = 0; i < 5000; ++i) VCHECK(ln::set_of(&t[i], {i, 1, 1, i * 3, 1, 1, 0}) < ln::kSets);
  std::free(t);
}

struct Range { uint64_t lo, hi, dev_lo, dev_hi; bool in_device_window; };
VTEST(arguments_that_bar_the_lane) {
  ln::Entry e;
  VCHECK(ln::fill(&e, site(&e, 1, {8, 24}), 1));
  uint64_t p = 0x5000, three[3] = {1, 2, 0x7100};
  void* args[2] = {&p, three};
  const Range none{0, 0, 0, 0, false}, r{0x7000, 0x8000, 0x4000, 0x6000, false};
  VCHECK(ln::args_plain(e, args, none));
  VCHECK(!ln::args_plain(e, args, r));               // (a word in mapped host memory, inside a structure)
  three[2] = 0x9000;
  VCHECK(ln::args_plain(e, args, r));
  args[1] = nullptr;
  VCHECK(!ln::args_plain(e, args, r) && !ln::args_plain(e, args, none));
}

VTEST(products_by_their_settings) {
  ln::ProductKey a, b;
  VCHECK(a == b && ln::product_slot(a) == ln::product_slot(b));
  b.dims[3] = 5;
  VCHECK(!(a == b));
  VCHECK(ln::product_ops(0, 1, -1) != ln::product_ops(1, 0, -1) && ln::product_ops(0, 0, 0) != ln::product_ops(0, 0, 1));
  VCHECK((ln::product_ops(1, 2, 3) & 15) == 1 && (ln::product_ops(1, 2, 3) >> 4 & 15) == 2 && int(ln::product_ops(1, 2, 3) >> 8) - 1 == 3 && int(ln::product_ops(0, 0, -1) >> 8) - 1 == -1);
  VCHECK(ln::apart(100, 10, 110, 5) && ln::apart(100, 10, 50, 50) && !ln::apart(100, 10, 109, 5) && !ln::apart(100, 10, 50, 51));
  ln::Spans s;
  VCHECK(!s.holds(0x10000, 16, 3));
  s.note(0x10000, 0x10000, 4096, 3);
  VCHECK(s.holds(0x10000, 4096, 3) && s.holds(0x10010, 16, 3) && !s.holds(0x10010, 4096, 3) && !s.holds(0x10000, 16, 5));
}

VTEST(the_time_of_a_tick) {
  VCHECK(ln::time_at(150, 100, 1.0, 200, 2.0) == 1.5);
  VCHECK(ln::time_at(50, 100, 1.0, 200, 2.0) == 1.0 && ln::time_at(300, 100, 1.0, 200, 2.0) == 2.0 && ln::time_at(5, 7, 1.0, 7, 2.0) == 1.0);
}

VTEST(a_launchs_hold_of_the_cards_lock) {
  vgpu::hostgpu::GateLock mu;
  const uint64_t g = mu.generation();
  VCHECK(mu.lane_lock());
  VCHECK(mu.generation() == g);
  std::atomic<bool> in{false};
  std::thread t([&] {
    mu.lock();
    in = true;
    mu.unlock();
  });
  mu.lock_shared();   // (a reader is not kept out: what it reads does not change)
  mu.unlock_shared();
  VCHECK(!in.load());
  mu.lane_unlock();
  t.join();
  VCHECK(in.load() && mu.generation() == g + 2);
  mu.lock();
  VCHECK(!mu.lane_lock());   // (the holder's own)
  mu.unlock();
  // What the launches owe is written before anything else under the lock, once.
  struct Books { vgpu::hostgpu::GateLock* mu; int folds = 0; } books{&mu};
  mu.lane_ctx = &books;
  mu.lane_fold = [](void* p) {
    auto* b = static_cast<Books*>(p);
    ++b->folds;
    b->mu->lane_n = 0;
  };
  VCHECK(mu.lane_lock());
  mu.lane_n = 1;
  mu.lane_unlock();
  VCHECK(books.folds == 0);
  mu.lock();
  VCHECK(books.folds == 1);
  mu.lock();
  mu.unlock();
  mu.unlock();
  mu.lock();
  mu.unlock();
  VCHECK(books.folds == 1);
}

VTEST_MAIN
