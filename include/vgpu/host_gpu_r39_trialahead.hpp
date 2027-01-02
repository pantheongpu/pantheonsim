// Round 39 part a (patch 0257, docs/load1-r39.md): VGPU_HOST_GPU_TRIALAHEAD, the kernels of the router's card trial compiled before the trial, by a helper.
// Off unless set (read through r28_env).
//
// Why: a run whose plan is the card's loads its kernels without the store recording (VGPU_HOST_GPU_CARDSTORES, patch 0229). Those are other texts than the
// recorded ones the runs before it compiled, so the driver's cache has none of them and the trial, a program's third run, compiles every kernel again:
// 31 kernels in 5.4 s for llama3.1:8b and 63 in 8.4 s for qwen3.5:4b (A10G). The process cannot do it beside its own work: the driver compiles one module
// at a time and launches nothing meanwhile (docs/cold-r28.md). Another process can, and fills the same cache (CUDA_CACHE_PATH, turbo's own: patch 0035).
//
// What it does: while the record has no run on the card, every kernel whose recorded module reached the card is noted. A thread of this process (nice 19)
// makes the text the trial will give the driver, with the functions the trial makes it with, and hands the new ones in batches to one child process
// (`vgpu __turbo-trialahead`), which loads each with cuModuleLoadData, the program's own call, and unloads it. Nothing else reads the result.
//
// The child: lowest priorities (nice 19, SCHED_IDLE, idle I/O), none of the program's descriptors; killed by the kernel when the thread that waits for it
// ends (PR_SET_PDEATHSIG, so also when the program is killed), at the program's exit, and by its own alarm at the cap. One per history (a lock). No child
// starts with less than min_free_mib free on the card. What ends it for the run: low memory, a busy lock, no driver or context (a card in exclusive mode
// included), the cap, or two batches with a text the driver refused. A run that ends before its
// helper leaves that batch's texts in <history>/trialahead/q for the next run. A kernel done is marked (<history>/trialahead/done/<hash of text, driver, card>).
#pragma once

#include <dirent.h>
#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <sys/file.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "vgpu/host_gpu_r28_cold.hpp"
#include "vgpu/host_gpu_r28_defaults.hpp"
#include "vgpu/host_gpu_r34_coldstart.hpp"
#include "vgpu/host_gpu_r34_secondrun.hpp"

namespace vgpu::hostgpu::r39ta {

inline bool on(const char* (*get)(const char*)) {
  const char* v = r28_env_with("VGPU_HOST_GPU_TRIALAHEAD", get);
  return v && v[0] == '1' && !v[1];
}
inline double min_free_mib(const char* v) { return r34cs::num(v, 1024); }   // VGPU_HOST_GPU_TRIALAHEAD_MIN_FREE_MIB
inline unsigned cap_s(const char* v) {                                        // VGPU_HOST_GPU_TRIALAHEAD_CAP_S: one child at most this long
  const double s = r34cs::num(v, 60);
  return s < 1 ? 1u : s > 3600 ? 3600u : static_cast<unsigned>(s);
}

// Whether a kernel loaded now is worth it: the trial is still ahead (no priced run on the card), and the record does not rule it out (r38sb::stores_unrecorded
// asks for a default run without a change of side; without a record nothing is known yet).
struct Ask {
  bool sw = false, stores = false, router = false, verify = false, dead = false, recorded = false, split = false;
  bool record = false;   // the record exists, with:
  uint32_t card_runs = 0, default_runs = 0, default_sides = 0;
};
inline bool wanted(const Ask& a) {
  if (!a.sw || !a.stores || !a.router || a.verify || a.dead || !a.recorded || !a.split) return false;
  return !a.record || (a.card_runs == 0 && (a.default_runs == 0 || a.default_sides == 0));
}

// ---- the child (vgpu __turbo-trialahead <driver library> <device> <parent pid> <cap s> <text file>...) ----
// Bound to its parent: false when that is gone already.
inline bool bind_to_parent(long parent) { return ::prctl(PR_SET_PDEATHSIG, SIGKILL) == 0 && static_cast<long>(::getppid()) == parent; }
inline int child_main(const std::vector<std::string>& a) {
  if (a.size() < 6) return 2;
  if (!bind_to_parent(std::atol(a[3].c_str()))) return 7;
  r34sr::lower_priority();
  ::alarm(cap_s(a[4].c_str()));   // (SIGALRM's default ends the process)
  std::vector<std::string> l = {"__turbo-secondrun-load", a[1], a[2]};
  l.insert(l.end(), a.begin() + 5, a.end());
  return r34sr::load_main(l);
}

// Starts argv (argv[0] a path) with exactly `env` and no descriptor of this process but /dev/null. posix_spawn, not fork: a fork copies the page tables of the
// whole program (docs/secondrun-r35.md). 0: not started.
inline pid_t spawn(std::vector<std::string> args, std::vector<std::string> env) {
  pid_t pid = 0;
#if defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 34))
  std::vector<char*> argv, envp;
  for (std::string& s : args) argv.push_back(s.data());
  for (std::string& s : env) envp.push_back(s.data());
  argv.push_back(nullptr);
  envp.push_back(nullptr);
  posix_spawn_file_actions_t fa;
  posix_spawnattr_t at;
  if (::posix_spawn_file_actions_init(&fa)) return 0;
  if (::posix_spawnattr_init(&at) == 0) {
    sigset_t none;
    sigemptyset(&none);
    bool ok = ::posix_spawnattr_setflags(&at, POSIX_SPAWN_SETSIGMASK) == 0 && ::posix_spawnattr_setsigmask(&at, &none) == 0;
    for (int fd : {0, 1, 2}) ok = ok && ::posix_spawn_file_actions_addopen(&fa, fd, "/dev/null", O_RDWR, 0) == 0;
    ok = ok && ::posix_spawn_file_actions_addclosefrom_np(&fa, 3) == 0;
    if (!ok || ::posix_spawn(&pid, argv[0], &fa, &at, argv.data(), envp.data()) != 0) pid = 0;
    ::posix_spawnattr_destroy(&at);
  }
  ::posix_spawn_file_actions_destroy(&fa);
#else
  (void)args, (void)env;
#endif
  return pid;
}

// ---- the program's side ----
struct Stats {
  uint64_t noted = 0, already = 0, sent = 0, done = 0, failed = 0, children = 0, uncut = 0;
  double text_s = 0, child_s = 0, longest_s = 0, done_at_s = 0;   // (done_at_s: the last batch's end, from the first note)
  int last_rc = 0;
  const char* off_why = "";   // why it gave up for the run
};
inline constexpr size_t kBatch = 16;
inline constexpr std::chrono::milliseconds kGather{200};   // kernels come one after the other: a child takes what came in this time
inline constexpr std::chrono::seconds kForget{10};         // the modules' texts are let go when nothing was noted for this long

// What a batch's end means: 0 go on, else the reason to give up.
inline const char* give_up(int rc, uint64_t failed_batches) {
  if (rc == 0) return nullptr;
  if (rc == 128 + SIGALRM || rc == 128 + SIGKILL) return "ended";   // (the cap, or someone killed it)
  if (rc == 5) return failed_batches >= 2 ? "refused" : nullptr;
  return "no_driver";   // (2, 3, 4: no library or no context; 7: no parent; 127: no program)
}

class Ahead {
 public:
  struct Setup {
    std::string dir;   // <history>/trialahead
    std::string tag;   // the driver and the card, part of a mark's name

    std::function<bool()> room;                                                  // whether the card has room for a child (asks the driver)
    std::function<std::string(const std::string& own)> text;                     // the trial's text of a module, empty: none
    std::function<pid_t(const std::vector<std::string>& files)> start;           // a child on these files, 0: not started
  };
  using Own = std::shared_ptr<const std::string>;
  explicit Ahead(Setup s) : sh_(std::make_shared<Shared>()) { sh_->up = std::move(s); }

  // A kernel of the module `own` is on the card. Short: a push; the work is the thread's.
  void note(Own own, std::string kernel) {
    bool start = false;
    {
      std::lock_guard<std::mutex> g(sh_->mu);
      if (sh_->stop || *sh_->st.off_why) return;
      if (!sh_->st.noted++) sh_->t0 = std::chrono::steady_clock::now();
      sh_->q.emplace_back(std::move(own), std::move(kernel));
      if (!sh_->running) start = sh_->running = true;
    }
    if (start) std::thread([sh = sh_] { work(sh); }).detach();
    sh_->cv.notify_one();
  }
  // The end of the process: the child is killed, its files stay for the next run, and the thread is out of the driver when this returns (a text being made is not waited for).
  void stop() {
    std::unique_lock<std::mutex> lk(sh_->mu);
    sh_->stop = true;
    sh_->q.clear();
    if (sh_->pid > 0) ::kill(sh_->pid, SIGKILL);
    sh_->cv.notify_all();
    sh_->out.wait_for(lk, std::chrono::seconds(5), [&] { return !sh_->inside; });
  }
  Stats stats() const {
    std::lock_guard<std::mutex> g(sh_->mu);
    return sh_->st;
  }
  // Waits until nothing is queued or compiled (the tests).
  bool drain(double seconds) const {
    std::unique_lock<std::mutex> lk(sh_->mu);
    return sh_->out.wait_for(lk, std::chrono::duration<double>(seconds), [&] { return sh_->q.empty() && !sh_->batch; });
  }

 private:
  struct Module {
    std::string text;
    std::vector<r28cold::PtxFn> fns;
  };
  struct Shared {
    mutable std::mutex mu;
    std::condition_variable cv, out;
    std::deque<std::pair<Own, std::string>> q;
    Setup up;
    Stats st;
    std::chrono::steady_clock::time_point t0{};
    bool running = false, stop = false, inside = false, batch = false;   // inside: in the driver, or a child and its files exist
    pid_t pid = 0;
  };

  static double since(std::chrono::steady_clock::time_point t) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); }
  static void work(const std::shared_ptr<Shared>& sh) {
    const char* why = nullptr;
    int lock = -1;
    try {
      (void)::setpriority(PRIO_PROCESS, static_cast<id_t>(::syscall(SYS_gettid)), 19);   // (Linux: this thread alone)
      const std::string& d = sh->up.dir;
      if (!r34sr::mkdir1(d) || !r34sr::mkdir1(d + "/done") || !r34sr::mkdir1(d + "/q")) why = "no_dir";
      else if ((lock = ::open((d + "/lock").c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644)) < 0 || ::flock(lock, LOCK_EX | LOCK_NB) != 0) why = "busy";
      else why = loop(*sh);
    } catch (...) { why = "error"; }
    if (lock >= 0) ::close(lock);
    std::lock_guard<std::mutex> g(sh->mu);
    if (why) sh->st.off_why = why;
    sh->q.clear();
    sh->inside = sh->batch = false;
    sh->out.notify_all();
  }
  // Until the process ends (null) or something says to give up. The lock is held: what lies in q/ is an earlier run's, whose end came before the helper's.
  // Whole texts for this driver and card are the first batch; anything else there goes.
  static const char* loop(Shared& sh) {
    const std::string &d = sh.up.dir, q = d + "/q/";
    std::map<std::string, std::string> left;   // (an empty text: its file is there)
    if (DIR* dir = ::opendir(q.c_str())) {
      while (dirent* e = ::readdir(dir))
        if (const std::string n = e->d_name; n[0] != '.') {
          const bool whole = n.size() == 16 + sh.up.tag.size() && n.compare(16, std::string::npos, sh.up.tag) == 0 && !r34sr::exists(d + "/done/" + n);
          if (whole && left.size() < kBatch) left.emplace(n, std::string());
          else ::unlink((q + n).c_str());
        }
      ::closedir(dir);
    }
    std::map<Own, Module> modules;
    uint64_t failed_batches = 0;
    std::unique_lock<std::mutex> lk(sh.mu);
    for (;;) {
      while (!sh.stop && sh.q.empty())
        if (sh.cv.wait_for(lk, kForget) == std::cv_status::timeout && sh.q.empty() && !modules.empty()) {
          lk.unlock();
          modules.clear();
          lk.lock();
        }
      if (!sh.stop && left.empty()) sh.cv.wait_for(lk, kGather, [&] { return sh.stop || sh.q.size() >= kBatch; });
      if (sh.stop) return nullptr;
      std::vector<std::pair<Own, std::string>> take;
      while (left.empty() && !sh.q.empty() && take.size() < kBatch) take.push_back(std::move(sh.q.front())), sh.q.pop_front();
      sh.batch = true;
      lk.unlock();
      const auto t0 = std::chrono::steady_clock::now();
      std::map<std::string, std::string> todo = std::move(left);   // by mark
      left.clear();
      uint64_t already = 0, uncut = 0;
      for (const auto& [own, kernel] : take) {
        auto it = modules.find(own);
        if (it == modules.end()) {
          Module m;
          m.text = sh.up.text(*own);
          r28cold::ModuleFacts facts;
          if (!r28cold::list_functions(m.text, &m.fns, &facts) || !r28cold::split_safe_facts(facts, true, nullptr)) m.text.clear(), m.fns.clear();
          it = modules.emplace(own, std::move(m)).first;
        }
        std::string one = it->second.text.empty() ? std::string() : r28cold::one_kernel(it->second.text, it->second.fns, kernel);
        if (one.empty()) { ++uncut; continue; }   // (the trial loads that module whole)
        const std::string name = r34sr::hash_text(one.data(), one.size()) + sh.up.tag;
        if (r34sr::exists(d + "/done/" + name)) ++already;
        else todo.emplace(name, std::move(one));
      }
      const double text_s = since(t0);
      lk.lock();
      sh.st.text_s += text_s, sh.st.already += already, sh.st.uncut += uncut;
      if (sh.stop) return nullptr;
      if (!todo.empty()) {
        sh.inside = true;
        const char* why = nullptr;
        bool finished = false;
        std::vector<std::string> files;
        lk.unlock();
        const bool room = sh.up.room();
        if (room)
          for (const auto& [name, text] : todo)   // (with the end of the string: the driver reads the text as one)
            if (text.empty() || r34sr::write_file(q + name, text.c_str(), text.size() + 1)) files.push_back(q + name);
        lk.lock();
        if (!room) why = "low_memory";
        else if (files.size() != todo.size()) why = "no_dir";
        else if (!sh.stop) {
          const auto c0 = std::chrono::steady_clock::now();
          const pid_t pid = sh.pid = sh.up.start(files);   // (under the lock: stop() sees it, or it sees stop)
          int rc = 127;
          if (pid > 0) {
            ++sh.st.children, sh.st.sent += files.size();
            lk.unlock();
            int status = 0;
            pid_t r;
            siginfo_t info{};
            while ((r = ::waitid(P_PID, static_cast<id_t>(pid), &info, WEXITED | WNOWAIT)) < 0 && errno == EINTR) {}
            lk.lock();
            sh.pid = 0;   // (before it is reaped: stop() never signals a number that is someone else's)
            r = ::waitpid(pid, &status, 0);
            rc = r == pid && WIFEXITED(status) ? WEXITSTATUS(status) : r == pid && WIFSIGNALED(status) ? 128 + WTERMSIG(status) : 127;
          }
          const double s = since(c0);
          sh.st.child_s += s, sh.st.last_rc = rc;
          if (s > sh.st.longest_s) sh.st.longest_s = s;
          if (rc == 0) {
            finished = true;
            for (const auto& [name, text] : todo)
              if (FILE* f = std::fopen((d + "/done/" + name).c_str(), "w")) std::fclose(f);
            sh.st.done += files.size(), sh.st.done_at_s = since(sh.t0);
          } else if (!sh.stop) {
            sh.st.failed += files.size();
            why = give_up(rc, ++failed_batches);
          }
        }
        if (!sh.stop || finished)   // (the run ends before its helper: the next one goes on from these)
          for (const std::string& f : files) ::unlink(f.c_str());
        sh.inside = false;
        if (sh.stop) why = nullptr;
        if (sh.stop || why) return why;
      }
      sh.batch = false;
      sh.out.notify_all();
    }
  }

  std::shared_ptr<Shared> sh_;
};

inline void print(const Stats& s) {
  const auto u = [](uint64_t v) { return static_cast<unsigned long long>(v); };
  std::fprintf(stderr, "host_gpu_trialahead: on=1 noted=%llu already=%llu sent=%llu done=%llu failed=%llu uncut=%llu children=%llu last_rc=%d text_s=%.3f child_s=%.3f longest_s=%.3f done_at_s=%.3f why=%s\n",
               u(s.noted), u(s.already), u(s.sent), u(s.done), u(s.failed), u(s.uncut), u(s.children), s.last_rc, s.text_s, s.child_s, s.longest_s, s.done_at_s, *s.off_why ? s.off_why : "-");
}

}  // namespace vgpu::hostgpu::r39ta
