// Round 36 part Q (patch 0152, docs/coldstart-r36.md): what COLDSTART's helpers (patch 0139) leave unfinished, and the router while helpers work.
//
// Why: COLDSTART kills its helper when the program exits. The helper's first product alone takes about 8.7 s on sm_120 [measured, RTX PRO 6000,
// docs/coldstart-r34.md], longer than mini-B's or mini-h2048's whole run, so each later run that met those shapes started the same finalization again
// and waited for it. On mini-B that run was route3's trial of the default, which was then priced dearer than cpu for good (docs/coldroute-r35.md).
//
// VGPU_HOST_GPU_AFTERRUN (off unless set; "1" on): a helper process may go on after the program has exited (idle priority, about 0.6 GiB of card memory).
//  1. At exit the shapes met in the run and not marked done (the killed helper's, and those the warm thread never reached) go to part K's queue
//     (<history>/secondrun/lq) and 0132's detached helper is started on it (r34sr::finish), as VGPU_HOST_GPU_SECONDRUN does.
//  2. VGPU_HOST_GPU_SECONDRUN, when not set, is on while VGPU_HOST_GPU_ALL is on (secondrun_on; patch 0150 keeps it to sm_100 and later).
//
// With COLDSTART at work, whatever AFTERRUN says (the router parts also need VGPU_HOST_GPU_COLDROUTE):
//  3. A run that meets a shape that queue holds while its helper works waits for that helper (the shape's calls go the old way meanwhile, as with a
//     helper of its own) instead of finalizing the same kernel twice. Not when images are queued before the shapes (SECONDRUN under ALL).
//  4. While such a helper works, route3 does not start a trial that uses the card (r28route2::r3::defer_card): the run takes the best priced policy,
//     else the cpu's trial, else the plan as it was. At most Session::kMaxDefer times a policy (Price::held, the table's H line).
//  5. A planned run that waited on helpers all the same is not its policy's price when the wait can explain that it lost (hold_price).
//  6. A run that ends before its helper finished one shape says so (<history>/secondrun/cs/short), unless AFTERRUN lets the helper go on: the run is
//     shorter than the driver's first finalization, and the next one's helper would be killed at the same point, for ever (mini-B, RTX PRO 6000: the
//     card's cuBLAS never came, and route3 settled on cpu, 6.2 s a run instead of 5.7). The next run that warms does it in the process, as with
//     COLDSTART off, marks its shapes done and takes the word back.
// A process that is killed (a server's runner) runs no exit step: nothing is queued.
// No driver in this header (tests/unit/test_turbo_afterrun_r36.cpp).
#pragma once

#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "vgpu/host_gpu_r28_defaults.hpp"
#include "vgpu/host_gpu_r34_secondrun.hpp"

namespace vgpu::hostgpu::r36ar {

inline bool on_value(const char* v) { return v && *v && std::strcmp(v, "0") != 0 && std::strcmp(v, "off") != 0; }
inline bool on(const char* (*get)(const char*)) { return on_value(r28_env_with("VGPU_HOST_GPU_AFTERRUN", get)); }
inline bool on() { return on_value(r28_env("VGPU_HOST_GPU_AFTERRUN")); }

// VGPU_HOST_GPU_SECONDRUN as patch 0132 reads it: its value when set; not set, on while ALL and AFTERRUN are (never with DEFAULTS=0).
inline bool secondrun_on(const char* (*get)(const char*)) {
  if (get("VGPU_HOST_GPU_SECONDRUN") || r28_defaults_off(get("VGPU_HOST_GPU_DEFAULTS"))) return r34sr::on(get);
  return r34sr::on(get) || (on(get) && r29_with_on(get("VGPU_HOST_GPU_ALL")));
}
inline bool secondrun_on() {
  return secondrun_on([](const char* n) -> const char* { return std::getenv(n); });
}

// Runs of one policy held out of its price (5): once when nothing finishes the shapes after the run (the next run would wait again), else twice.
inline unsigned max_held(bool after_run) { return after_run ? 2 : 1; }

// Whether a helper works on the queue of `dir` (<history>/secondrun): it holds dir/lock until it exits. No file: no helper was ever started.
inline bool helper_busy(const std::string& dir) {
  const int fd = ::open((dir + "/lock").c_str(), O_RDWR | O_CLOEXEC);
  if (fd < 0) return false;
  const bool busy = ::flock(fd, LOCK_SH | LOCK_NB) != 0 && errno == EWOULDBLOCK;
  ::close(fd);   // (and the shared lock with it)
  return busy;
}

// Whether to wait for that helper rather than start one: it works, no image comes before the shapes, and it was given one of `todo` (hash, record).
inline bool wait_for_queue(const std::string& dir, const std::vector<std::pair<std::string, std::string>>& todo) {
  if (!helper_busy(dir) || !r34sr::queued(dir).empty()) return false;
  return std::any_of(todo.begin(), todo.end(), [&](const auto& x) { return r34sr::exists(dir + "/lq/" + x.first + ".txt"); });
}

inline bool marked(const std::string& dir, const std::string& hash) { return r34sr::exists(dir + "/done/L" + hash); }

// (6) The word of a run that was too short for its helper.
inline std::string short_file(const std::string& dir) { return dir + "/cs/short"; }
inline bool short_said(const std::string& dir) { return r34sr::exists(short_file(dir)); }
inline void say_short(const std::string& dir, bool yes) {
  if (!yes) ::unlink(short_file(dir).c_str());
  else if (FILE* f = std::fopen(short_file(dir).c_str(), "w")) std::fclose(f);
}
// At the exit of a run with COLDSTART at work: `sent` shapes went to helpers, `finished` came back. +1 say it, -1 take it back, 0 leave it.
inline int short_verdict(bool after_run, uint64_t sent, uint64_t finished) {
  if (finished) return -1;
  return sent && !after_run ? 1 : 0;
}

// The shapes (hash, record) whose kernels are not in the driver's cache yet. The warm thread adds and removes, the exit takes.
class Pending {
 public:
  void add(const std::string& hash, const std::string& rec) {
    std::lock_guard<std::mutex> g(mu_);
    m_.emplace(hash, rec);
  }
  void done(const std::string& hash) {
    std::lock_guard<std::mutex> g(mu_);
    m_.erase(hash);
  }
  // Everything still open, less what the history marks done meanwhile (another run's helper).
  std::vector<std::pair<std::string, std::string>> take(const std::string& dir) {
    std::lock_guard<std::mutex> g(mu_);
    std::vector<std::pair<std::string, std::string>> out;
    for (auto& [h, rec] : m_)
      if (!marked(dir, h)) out.emplace_back(h, std::move(rec));
    m_.clear();
    return out;
  }

 private:
  std::mutex mu_;
  std::map<std::string, std::string> m_;
};

// Whether a planned run that waited `waited_s` for helpers is left out of its policy's price. `other_s`: the whole run it is judged against (the best
// other policy's, else the cold run's), <= 0 unknown. Before the exit (`exiting` false) the run's whole time is not known: out until the exit says
// otherwise (Session::store prices it then). At the exit: not when it won all the same, nor when it would have lost without the wait.
inline bool hold_price(bool waited_enough, bool exiting, double wall_s, double waited_s, double other_s) {
  if (!waited_enough) return false;
  if (!exiting || other_s <= 0 || wall_s <= 0) return true;
  return wall_s > other_s && wall_s - waited_s < other_s;
}

struct Stats {
  uint64_t waits = 0;   // waits for an earlier run's helper
  double wait_s = 0;
};

}  // namespace vgpu::hostgpu::r36ar
