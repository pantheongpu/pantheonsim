// Round 39 part b (docs/splitgive-r39.md, patch 0242): when the split gives up because launches the card refuses keep moving the memory between the sides, without a card: the count of
// what they cost, the pace before and after, and the marks beside the router's record.
#include <unistd.h>

#include <cstdio>
#include <map>
#include <string>

#include "vgpu/host_gpu_r38_routefile.hpp"
#include "vgpu/host_gpu_r38_split.hpp"
#include "vgpu/host_gpu_rt.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;
using r38sp::Loss;
using r38sp::Mark;
using r38sp::Pace;

namespace {
std::map<std::string, std::string> g_env;
const char* env(const char* n) {
  auto it = g_env.find(n);
  return it == g_env.end() ? nullptr : it->second.c_str();
}
// `n` trips, one each `every` seconds, each losing `lost`.
Loss run(int n, double every, double lost) {
  Loss l;
  for (int i = 1; i <= n; ++i) l.trip(i * every, lost);
  return l;
}
}  // namespace

VTEST(splitgive_switch) {
  g_env.clear();
  VCHECK(r38sp::switch_with(env).loss && r38sp::switch_with(env).loss_floor == 2.0);   // (on wherever the split is on)
  g_env["VGPU_HOST_GPU_SPLIT_LOSS"] = "0";
  g_env["VGPU_HOST_GPU_SPLIT_LOSS_MS"] = "20";
  VCHECK(!r38sp::switch_with(env).loss && r38sp::switch_with(env).loss_floor == 0.02);
}

VTEST(splitgive_loss) {
  // The A10G's row (h8192x6 as an RTX PRO 6000): 21,363 changes of side in 1,129 s, nearly all of it theirs. It gives up at the first trips past the floor.
  VCHECK(run(64, 0.053, 0.050).give_up(2.0));
  VCHECK(!run(63, 0.053, 0.050).give_up(2.0));       // too few refusals: a first run while its kernels are prepared
  VCHECK(!run(1000, 0.003, 0.0015).give_up(2.0));    // under the floor
  VCHECK(!run(1000, 0.050, 0.020).give_up(2.0));     // 40 % of the run: the split still has most of it
  VCHECK(run(1000, 0.050, 0.026).give_up(2.0));
}

VTEST(splitgive_every_reason_counts) {
  // One case a reason: 100 of 1,000 launches refused for it alone make the split give up.
  using S = vgpu::hostgpu::Stats;
  const auto gives_up = [](const S& s, uint64_t named) {
    r38sp::Refused f;
    f.at(0, 0);
    f.at(1000, r38sp::refused(s, named));
    return f.give_up(100);
  };
  VCHECK(!gives_up(S{}, 0) && gives_up(S{}, 100));   // by its name
  for (uint64_t S::*why : {&S::refused_never, &S::refused_atomics, &S::refused_off, &S::refused_exact, &S::refused_image, &S::refused_launch, &S::refused_fit}) {
    S s;
    s.*why = 100;
    VCHECK(gives_up(s, 0));
    s.*why = 99;
    VCHECK(!gives_up(s, 0));
  }
  S s;   // as the runtime counts a kernel's code: both, one launch
  s.refused_kernel = s.refused_never = 60;
  VCHECK(r38sp::refused(s, 0) == 60);
  // an RTX PRO 6000 as a GB10 (sm_121): 15,734 never, of 98,183 launches
  r38sp::Refused g;
  g.at(0, 0), g.at(98183, 15734);
  VCHECK(g.give_up(15734));
}

VTEST(splitgive_share) {
  r38sp::Refused f;
  f.at(5000, 90);                      // host memory is held from here on: what came before does not count
  VCHECK(f.n == 0 && f.r == 0 && !f.give_up(1000));
  f.at(5000 + 511, 90 + 200);
  VCHECK(!f.give_up(200));             // too few launches
  f.at(5000 + 1000, 90 + 99);
  VCHECK(!f.give_up(99));              // under a tenth
  f.at(5000 + 1000, 90 + 100);
  VCHECK(f.give_up(100));              // whatever the trips cost
  VCHECK(!f.give_up(63));              // refused in a row: the memory hardly moved
  // the T4 as an RTX PRO 6000 (h8192x6): 3,200 of 10,936 launches; ggml's few refusals in a long run do not count
  r38sp::Refused t, g;
  t.at(0, 0), t.at(10936, 3200);
  g.at(0, 0), g.at(100000, 2000);
  VCHECK(t.give_up(3442) && !g.give_up(2000));
  // trips for a reason nobody counted: from 4,096 launches on
  r38sp::Refused u;
  u.at(0, 0), u.at(4095, 0);
  VCHECK(!u.give_up(1000));
  u.at(4096, 0);
  VCHECK(u.give_up(410) && !u.give_up(409));
}

VTEST(splitgive_pause) {
  // A server that waited ten minutes between two requests: the pause does not hide the loss.
  Loss l;
  double t = 0;
  for (int i = 0; i < 40; ++i) l.trip(t += 0.1, 0.09);
  t += 600;
  for (int i = 0; i < 100; ++i) l.trip(t += 0.1, 0.09);
  VCHECK(l.run_s < 20 && l.lost_s > 12 && l.give_up(2.0));
}

VTEST(splitgive_pace) {
  Pace before, after;
  VCHECK(r38sp::judge(before, after) == Mark::Lost);   // nothing known after: the loss was measured
  for (int i = 0; i <= 100; ++i) before.at(i * 0.1, 1000 + i * 10);   // 100 a second
  VCHECK(before.rate() > 99 && before.rate() < 101);
  for (int i = 0; i <= 10; ++i) after.at(20 + i, 2000 + i * 200);   // 200 a second
  VCHECK(r38sp::judge(before, after) == Mark::Lost);
  Pace slow;
  for (int i = 0; i <= 60; ++i) slow.at(20 + i, 2000 + i * 10);   // 10 a second: the simulator is slower still
  VCHECK(r38sp::judge(before, slow) == Mark::Keep);
  Pace few;
  few.at(20, 2000);
  few.at(120, 2000 + r38sp::kPaceLaunches - 1);
  VCHECK(r38sp::judge(before, few) == Mark::Lost);
}

VTEST(splitgive_marks) {
  char dir[] = "/tmp/splitgive-r39-XXXXXX";
  VCHECK(::mkdtemp(dir) != nullptr);
  const std::string p = std::string(dir) + "/x.split";
  VCHECK(r38sp::mark_of(p, 1) == Mark::None && r38sp::mark_of("", 1) == Mark::None && !r38sp::write_mark("", 1, Mark::Lost));
  VCHECK(r38sp::write_mark(p, 0xabcdef0123456789ull, Mark::Lost) && r38sp::write_mark(p, 2, Mark::Keep));
  VCHECK(r38sp::mark_of(p, 0xabcdef0123456789ull) == Mark::Lost && r38sp::mark_of(p, 2) == Mark::Keep && r38sp::mark_of(p, 3) == Mark::None);
  VCHECK(r38sp::write_mark(p, 0xabcdef0123456789ull, Mark::Keep) && r38sp::mark_of(p, 0xabcdef0123456789ull) == Mark::Keep && r38sp::read_marks(p).size() == 2);
  for (uint64_t k = 100; k < 100 + r38sp::kMaxMarks; ++k) VCHECK(r38sp::write_mark(p, k, Mark::Lost));
  VCHECK(r38sp::read_marks(p).size() == r38sp::kMaxMarks && r38sp::mark_of(p, 2) == Mark::None && r38sp::mark_of(p, 100) == Mark::Lost);
  if (FILE* f = std::fopen(p.c_str(), "wb")) {   // (a file that is not ours to read is no mark)
    std::fputs("garbage\n12 maybe\n0000000000000007 lost\n", f);
    std::fclose(f);
  }
  VCHECK(r38sp::read_marks(p).size() == 1 && r38sp::mark_of(p, 7) == Mark::Lost && r38sp::mark_of(p, 0x12) == Mark::None);
  ::unlink(p.c_str());
  ::rmdir(dir);
}

VTEST(splitgive_record_as_found) {   // (a checkpoint saves while the program loads; then the split takes over)
  using r28route2::Record2;
  Record2 old, other;
  old.runs = 3;
  other.runs = 9;
  const std::string before = std::string(r38rf::magic(true)) + "\n" + r38rf::lines(5, other, true) + r38rf::lines(7, old, true);
  const auto save = [&](r38rf::File& f, r38sp::Found<Record2>& w, uint64_t key, uint32_t runs) {   // (as r28route2_save)
    w.before(key, f.find(key));
    f.edit(key).runs = runs;
  };
  r38sp::Found<Record2> w;
  r38rf::File f = r38rf::File::of(before, true);
  VCHECK_EQ(w.put_back(f), 0u);   // nothing saved yet: nothing to undo
  VCHECK_EQ(f.text(), before);
  save(f, w, 11, 1);              // a program the router did not know: its record goes
  save(f, w, 11, 2);              // (the second checkpoint finds the first one's record: that is not what the run found)
  VCHECK(f.find(11) && f.find(11)->runs == 2);
  VCHECK_EQ(w.put_back(f), 1u);
  VCHECK(!f.find(11) && f.find(5)->runs == 9 && f.find(7)->runs == 3);
  VCHECK_EQ(w.put_back(f), 0u);   // once
  save(f, w, 7, 4);               // a program with a record: it is what it was, and the others stay
  save(f, w, 7, 5);
  VCHECK_EQ(w.put_back(f), 1u);
  VCHECK_EQ(f.text(), before);
}

VTEST_MAIN
