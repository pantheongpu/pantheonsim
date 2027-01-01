// Round 34 part S (patch 0139, docs/coldstart-r34.md): VGPU_HOST_GPU_COLDSTART (vgpu/host_gpu_r34_coldstart.hpp). The switch, the limits, the shape
// record as part K's helper reads it, which shapes a helper replays (once per process, none the history marks done, at most a chunk), the
// run-and-wait (exit codes, the time cap, no inherited descriptor) and which answers mark the shapes done. No driver, no card.
#include <fcntl.h>
#include <unistd.h>

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <thread>
#include <atomic>
#include <vector>

#include "vgpu/host_gpu_r34_coldstart.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

namespace {
const char* g_sw = nullptr;
const char* g_defaults = nullptr;
const char* fake(const char* n) {
  if (!std::strcmp(n, "VGPU_HOST_GPU_COLDSTART")) return g_sw;
  if (!std::strcmp(n, "VGPU_HOST_GPU_DEFAULTS")) return g_defaults;
  return nullptr;
}
void set(const char* sw, const char* defaults = nullptr) { g_sw = sw, g_defaults = defaults; }

// patch 0061's LibGemm as far as shape_of reads it
struct FakeGemm {
  int ta = 0, tb = 1;
  int64_t m = 128, n = 2048, k = 1024;
  int atype = 14, btype = 14, ctype = 14, compute = 68, algo = -1;
  int64_t lda = 1024, ldb = 1024, ldc = 128, sa = 0, sb = 0, sc = 0;
  int batch = 1;
  std::vector<uint64_t> pa;
  bool pointers() const { return !pa.empty(); }
};
r34sr::LibShape shape(int64_t m) {
  FakeGemm g;
  g.m = m, g.ldc = m;
  return r34cs::shape_of(g, 0);
}
}  // namespace

VTEST(switch_reads_through_r28_env) {
  const bool dflt = r34cs::on([](const char*) -> const char* { return nullptr; });
  set(nullptr);
  VCHECK(r34cs::on(fake) == dflt);   // (unset: whatever 0090's list says)
  set(nullptr, "0");
  VCHECK(!r34cs::on(fake));   // (DEFAULTS=0: the old behaviour)
  set("1", "0");
  VCHECK(r34cs::on(fake));
  set("0");
  VCHECK(!r34cs::on(fake));
  set("off");
  VCHECK(!r34cs::on(fake));
  set("1");
  VCHECK(r34cs::on(fake));
}

VTEST(limits_and_numbers) {
  VCHECK(r34cs::num(nullptr, 7) == 7 && r34cs::num("", 7) == 7 && r34cs::num("x", 7) == 7 && r34cs::num("-1", 7) == 7 && r34cs::num("3.5", 7) == 3.5);
  VCHECK(r34cs::mem_ok(size_t(3) << 30, 2048) && r34cs::mem_ok(size_t(2) << 30, 2048) && !r34cs::mem_ok((size_t(2) << 30) - 1, 2048));
  VCHECK(r34cs::marks_done(0) && r34cs::marks_done(8) && !r34cs::marks_done(3) && !r34cs::marks_done(-2) && !r34cs::marks_done(137));
}

VTEST(shape_is_part_ks_record) {
  FakeGemm g;
  g.pa = {1, 2, 3};
  g.batch = 3;
  const r34sr::LibShape x = r34cs::shape_of(g, 1);
  VCHECK(x.math == 1 && x.tb == 1 && x.m == 128 && x.n == 2048 && x.k == 1024 && x.atype == 14 && x.compute == 68 && x.batch == 1 && x.nptr == 3);
  std::string dir;
  uint64_t ws = 0;
  r34sr::LibShape back;
  VCHECK(r34sr::lib_record_parse(r34sr::lib_record("/lib", 33554432, x), &dir, &ws, &back));
  VCHECK(dir == "/lib" && ws == 33554432 && back.nptr == 3 && back.m == 128 && back.math == 1);
}

VTEST(pick_once_per_process_skips_done_and_caps) {
  std::vector<std::string> seen;
  std::set<std::string> done;
  const auto is_done = [&](const std::string& h) { return done.count(h) != 0; };
  uint64_t already = 0;
  std::vector<r34sr::LibShape> v = {shape(64), shape(128), shape(64), shape(256)};
  auto a = r34cs::pick("/lib", 1, v, seen, is_done, 64, &already);
  VCHECK(a.size() == 3 && already == 0 && seen.size() == 3);   // (the repeated 64 once)
  VCHECK(r34cs::pick("/lib", 1, v, seen, is_done, 64, &already).empty());   // (met before in the process)
  std::vector<std::string> seen2;
  done.insert(a[1].first);
  auto b = r34cs::pick("/lib", 1, v, seen2, is_done, 64, &already);
  VCHECK(b.size() == 2 && already == 1 && b[0].first == a[0].first && b[1].first == a[2].first);
  std::vector<std::string> seen3;
  auto c = r34cs::pick("/lib", 1, v, seen3, is_done, 1, nullptr);
  VCHECK(c.size() == 1 && seen3.size() == 1);   // (the cap: the rest are not marked seen, a later job picks them)
  std::vector<std::string> seen4;
  VCHECK(r34cs::pick("/other", 1, v, seen4, is_done, 64, nullptr)[0].first != a[0].first);   // (the library directory is in the hash)
}

VTEST(run_wait_codes_cap_and_descriptors) {
  VCHECK(r34cs::run_wait({"/bin/true"}, {}, 5) == 0);
  VCHECK(r34cs::run_wait({"/bin/false"}, {}, 5) == 1);
  VCHECK(r34cs::run_wait({"/nonexistent/vgpu"}, {}, 5) == 127);
  const auto t0 = std::chrono::steady_clock::now();
  VCHECK(r34cs::run_wait({"/bin/sleep", "5"}, {}, 0.2) == -2);
  VCHECK(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < 3);
  // (an open descriptor of this process does not reach the helper: fd 3+ are closed; the environment is exactly the one given)
  const int fd0 = ::open("/dev/null", O_RDONLY), fd = ::dup2(fd0, 57);
  VCHECK(fd0 >= 3 && fd == 57);
  VCHECK(r34cs::run_wait({"/bin/sh", "-c", "[ ! -e /proc/self/fd/" + std::to_string(fd) + " ] && [ \"$X\" = y ] && [ -z \"$HOME\" ]"}, {"X=y"}, 5) == 0);
  ::close(fd);
  ::close(fd0);
  // (idle: the child runs at nice 19 under SCHED_IDLE, policy 5 in /proc/self/stat's field 41)
  VCHECK(r34cs::run_wait({"/bin/sh", "-c", "read -r l < /proc/self/stat; set -- $l; [ \"${19}\" = 19 ] && [ \"${41}\" = 5 ]"}, {}, 5, true) == 0);
  VCHECK(r34cs::run_wait({"/bin/sh", "-c", "read -r l < /proc/self/stat; set -- $l; [ \"${41}\" = 0 ]"}, {}, 5, false) == 0);
  // (`running` holds the child's pid while it runs and 0 after; the exit switch)
  std::atomic<int> pid{0}, seen{0};
  std::thread watch([&] {
    for (int i = 0; i < 400 && seen.load() == 0; ++i) {
      seen.store(pid.load());
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
  });
  VCHECK(r34cs::run_wait({"/bin/sleep", "0.3"}, {}, 5, false, &pid) == 0);
  watch.join();
  VCHECK(seen.load() > 0 && pid.load() == 0);
  ::unsetenv("VGPU_HOST_GPU_COLDSTART_EXIT");
  VCHECK(r34cs::kill_at_exit());
  ::setenv("VGPU_HOST_GPU_COLDSTART_EXIT", "leave", 1);
  VCHECK(!r34cs::kill_at_exit());
  // (the exit handler kills the helper in flight and stops the warm thread warming more; with none in flight it only sets the flag)
  VCHECK(!r34cs::exiting().load());
  r34cs::kill_helper_at_exit();
  VCHECK(r34cs::exiting().load());
  r34cs::exiting().store(false);
  ::unsetenv("VGPU_HOST_GPU_COLDSTART_EXIT");
  const auto env = r34cs::helper_env("/h/cuda-cache");
  VCHECK(!env.empty() && env[0] == "CUDA_CACHE_PATH=/h/cuda-cache");
}

VTEST_MAIN
