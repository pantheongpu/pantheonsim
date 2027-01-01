// Round 34 part S (patch 0139, docs/coldstart-r34.md): VGPU_HOST_GPU_COLDSTART, the card library's kernels finalized by a helper process while the
// program's first run goes on. Read through r28_env.
//
// Why: on the RTX PRO 6000 (sm_120) a run from empty caches spent 13-14 s of mini-B's and mini-h2048's 15 s extra in the card cuBLAS's warm
// (patch 0061's lib_warm_one): the driver finalizes each new shape's kernel from its Mercury sections (8.7 s for the first cuBLAS product of a
// process, then about 70 ms a shape), with the runtime's lock held (WARMLOCK, patch 0125), so the program's card work waited for it (prefill 14.7 s
// against 1.3 s with a warm driver cache). With WARMLOCK=0 the prefill came back but the finalizations still ran in the process (13.3 s run).
// A separate process that runs the same product fills the same driver cache (CUDA_CACHE_PATH, turbo's own: patch 0035), and a process that is
// already running reads it: the first product of a waiting process took 0.33 s after another process had finalized it, against 8.7 s
// (scripts/r34-coldstart/xproc.cpp).
//
// What it does: before the warm thread warms a shape (lib_warm_loop), the shapes of that job and of every job queued behind it (at most kChunk) that
// the history does not mark done (part K's marks, <history>/secondrun/done/L<hash>, shared with VGPU_HOST_GPU_SECONDRUN) are replayed by part K's
// `vgpu __turbo-secondrun-lib` in a fresh process (its own context, the same libraries, workspace and math mode), which the warm thread waits for
// without any lock; the shape's calls meanwhile go the old way, as they already did while a shape warms. Then the warm runs as before, now a cache
// hit, and the replayed shapes are marked done, so a later run starts no helper for them. Nothing else changes: the program's calls, the warm and
// its lock are as before; the helper's results are thrown away. Skipped when the card has less than kMinFreeMiB free (the helper's context and
// scratch take about 0.6 GiB), when the driver cache is not turbo's own, and when no CLI is found.
// Pure parts (switch, limits, which shapes to replay, the run-and-wait) are unit-tested (tests/unit/test_turbo_coldstart_r34.cpp).
#pragma once

#include <fcntl.h>
#include <sched.h>
#include <signal.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "vgpu/host_gpu_r28_defaults.hpp"
#include "vgpu/host_gpu_r34_secondrun.hpp"

namespace vgpu::hostgpu::r34cs {

inline bool on_value(const char* v) { return v && *v && std::strcmp(v, "0") != 0 && std::strcmp(v, "off") != 0; }
inline bool on(const char* (*get)(const char*)) { return on_value(r28_env_with("VGPU_HOST_GPU_COLDSTART", get)); }
inline bool on() { return on_value(r28_env("VGPU_HOST_GPU_COLDSTART")); }

inline constexpr size_t kChunk = r34sr::kLibChunk;   // shapes per helper process (part K's limit)
inline constexpr double kMinFreeMiB = 2048;          // VGPU_HOST_GPU_COLDSTART_MIN_FREE_MIB
inline constexpr double kCapS = 120;                 // VGPU_HOST_GPU_COLDSTART_CAP_S: one helper process at most this long, then killed

inline double num(const char* v, double dflt) {
  if (!v || !*v) return dflt;
  char* e = nullptr;
  const double x = std::strtod(v, &e);
  return e && !*e && x >= 0 ? x : dflt;
}
inline double min_free_mib() { return num(std::getenv("VGPU_HOST_GPU_COLDSTART_MIN_FREE_MIB"), kMinFreeMiB); }
inline double cap_s() { return num(std::getenv("VGPU_HOST_GPU_COLDSTART_CAP_S"), kCapS); }
// VGPU_HOST_GPU_COLDSTART_IDLE (default on): the helper at nice 19 and SCHED_IDLE, so it takes only CPU time the program leaves (a helper still
// working when the program exits goes on into the next run).
// VGPU_HOST_GPU_COLDSTART_EXIT=kill (default) or leave: a helper still working when the program exits is killed (so it cannot slow a run started
// right after; its shapes stay unmarked and the next run replays them) or left to finish filling the cache.
inline bool kill_at_exit() { const char* v = std::getenv("VGPU_HOST_GPU_COLDSTART_EXIT"); return !(v && std::strcmp(v, "leave") == 0); }
// The pid of the helper in flight (0: none), for the exit handler.
inline std::atomic<int>& helper_pid() {
  static std::atomic<int>* p = new std::atomic<int>(0);   // (never destroyed: exit's handlers read it)
  return *p;
}
// Set by the exit handler: the warm thread then warms nothing more (a killed helper's shape would otherwise be finalized in the process, which
// the exit waits for).
inline std::atomic<bool>& exiting() {
  static std::atomic<bool>* p = new std::atomic<bool>(false);   // (never destroyed)
  return *p;
}
inline void kill_helper_at_exit() {
  exiting().store(true);
  const int pid = helper_pid().load();
  if (pid > 0) ::kill(pid, SIGKILL);
}
inline bool idle() { const char* v = std::getenv("VGPU_HOST_GPU_COLDSTART_IDLE"); return !v || !*v || on_value(v); }
inline bool mem_ok(size_t free_bytes, double min_mib) { return static_cast<double>(free_bytes) >= min_mib * 1048576.0; }

// The shape of one product as part K records it (r34sr::LibShape), from the fields of patch 0061's LibGemm.
template <class G>
inline r34sr::LibShape shape_of(const G& g, int math) {
  r34sr::LibShape x;
  x.math = math, x.ta = g.ta, x.tb = g.tb, x.m = g.m, x.n = g.n, x.k = g.k, x.atype = g.atype, x.btype = g.btype, x.ctype = g.ctype;
  x.compute = g.compute, x.algo = g.algo, x.lda = g.lda, x.ldb = g.ldb, x.ldc = g.ldc, x.sa = g.sa, x.sb = g.sb, x.sc = g.sc;
  x.batch = g.pointers() ? 1 : g.batch, x.nptr = static_cast<int32_t>(g.pa.size());
  return x;
}

// The shapes to replay: (hash, record) of each one not met before in the process (`seen`, sorted; every hash given is added) and not done
// (`done(hash)`), in order, at most `cap`. `skipped_done` counts the ones the history had.
inline std::vector<std::pair<std::string, std::string>> pick(const std::string& lib_dir, uint64_t ws, const std::vector<r34sr::LibShape>& shapes,
                                                             std::vector<std::string>& seen, const std::function<bool(const std::string&)>& done,
                                                             size_t cap, uint64_t* skipped_done) {
  std::vector<std::pair<std::string, std::string>> out;
  for (const r34sr::LibShape& g : shapes) {
    if (out.size() >= cap) break;
    std::string rec = r34sr::lib_record(lib_dir, ws, g);
    std::string h = r34sr::hash_text(rec.data(), rec.size());
    const auto it = std::lower_bound(seen.begin(), seen.end(), h);
    if (it != seen.end() && *it == h) continue;
    seen.insert(it, h);
    if (done(h)) {
      if (skipped_done) ++*skipped_done;
      continue;
    }
    out.emplace_back(std::move(h), std::move(rec));
  }
  return out;
}

// Runs argv (argv[0] a path) with exactly `env`, stdin/stdout/stderr on /dev/null and no other descriptor of this process, and waits for it at
// most cap_s seconds (then SIGKILL); `idle`: at nice 19 and SCHED_IDLE; `running` holds its pid while it runs (0 after). Returns its exit code, 128 + signal, -1 when it could not start, -2 when it was killed at the cap.
inline int run_wait(std::vector<std::string> args, std::vector<std::string> env, double cap_seconds, bool idle = false,
                    std::atomic<int>* running = nullptr) {
  std::vector<char*> argv, envp;   // (everything the child uses is made before fork: the process has threads)
  for (std::string& s : args) argv.push_back(s.data());
  for (std::string& s : env) envp.push_back(s.data());
  argv.push_back(nullptr);
  envp.push_back(nullptr);
  const int null_fd = ::open("/dev/null", O_RDWR | O_CLOEXEC);
  const pid_t pid = ::fork();
  if (pid == 0) {
    if (idle) {
      ::setpriority(PRIO_PROCESS, 0, 19);
      sched_param sp{};
      ::sched_setscheduler(0, SCHED_IDLE, &sp);
    }
    if (null_fd >= 0) { ::dup2(null_fd, 0); ::dup2(null_fd, 1); ::dup2(null_fd, 2); }
#ifdef SYS_close_range
    if (::syscall(SYS_close_range, 3u, ~0u, 0u) != 0)
#endif
      for (int fd = 3; fd < 65536; ++fd) ::close(fd);
    ::execve(argv[0], argv.data(), envp.data());
    ::_exit(127);
  }
  if (null_fd >= 0) ::close(null_fd);
  if (pid < 0) return -1;
  if (running) running->store(pid);
  struct Clear {
    std::atomic<int>* r;
    ~Clear() { if (r) r->store(0); }
  } clear{running};
  const auto t0 = std::chrono::steady_clock::now();
  int status = 0;
  for (;;) {
    const pid_t r = ::waitpid(pid, &status, WNOHANG);
    if (r == pid) break;
    if (r < 0 && errno != EINTR) return -1;
    if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > cap_seconds) {
      ::kill(pid, SIGKILL);
      ::waitpid(pid, &status, 0);
      return -2;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  if (WIFEXITED(status)) return WEXITSTATUS(status);
  if (WIFSIGNALED(status)) return 128 + WTERMSIG(status);
  return -1;
}

// The helper's environment: turbo's driver cache and what the driver reads from the user's.
inline std::vector<std::string> helper_env(const std::string& cache) {
  std::vector<std::string> env = {"CUDA_CACHE_PATH=" + cache};
  for (const char* k : {"HOME", "PATH", "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "CUDA_CACHE_MAXSIZE"})
    if (const char* v = std::getenv(k)) env.push_back(std::string(k) + "=" + v);
  return env;
}

// Part K's helper answered for every shape (0) or for some (8: some products failed, the rest are in the cache): the shapes are marked done.
inline bool marks_done(int rc) { return rc == 0 || rc == 8; }

struct Stats {
  uint64_t helpers = 0, sent = 0, shapes = 0, already = 0, failed = 0, low_mem = 0, killed = 0;
  int last_rc = 0;
  double helper_s = 0;
  const char* off_why = "";
};

}  // namespace vgpu::hostgpu::r34cs
