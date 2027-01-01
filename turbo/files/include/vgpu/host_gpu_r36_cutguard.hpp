// Round 36 part Z7 (patch 0191, docs/cutguard-r36.md): VGPU_HOST_GPU_CUTGUARD=1, a cut of an sm_100+ cubin (0163) is given to the driver in this process only
// after a process of its own has loaded the very same bytes. On unless 0 since round 38 part E2 (docs/proofs-120-r38.md; read through r28_env, in 0090's list); VGPU_HOST_GPU_DEFAULTS=0 turns it off.
//
// Why: a driver may crash on a cut instead of refusing it (615.78.08 and 620.70.10 do on wrong forms, docs/cutdrv-r36.md section 1), no fallback catches
// a crash, and the version rule (0182) only says that torch's kernels loaded on the drivers tried. Here a crash costs a helper process.
//
//  - Impl::function_for asks before it loads a cut (host_gpu_r36_cutguard_members.inc). A cut the history knows costs its hash (two 64-bit lanes and the
//    length) and a map lookup. No helper is started while every cut is known.
//  - A cut it does not know goes over a socket to `vgpu __turbo-cutguard` (the CLI beside the shim directory; started at the first such cut). That process
//    never touches the driver: it forks a worker that does, and says what became of it: loaded, refused (an error, or a message in the driver's log:
//    0163), crashed, or hung (killed at the limit). A refusal by a worker that had loaded other cuts before is asked again of a new one, since a rejected
//    cut can fail the load after it (docs/cutfix-r32.md).
//  - The worker is replaced before it has loaded 64 MiB: a process finalizes only about 112 MiB and takes every later image as it is
//    (docs/secondrun-r34.md), so a later cut would be called good without having been finalized. It is ended after 3 s without work (it holds card memory).
//  - The helper has the program's own driver variables, CUDA_CACHE_PATH among them: what it finalized, this process loads from the driver's cache.
//  - Verdicts: <history>/cutguard/<driver>-sm<card>-f<kForm>.txt, a line each, appended in one write (several processes may). <driver>: the version in the library's
//    file name, else its size and time. Bad beats good when lines disagree. A line that does not parse is no line.
//  - Not loaded: the card gets the module's whole image (0155). After kBadStop new bad cuts in a process, or when the file holds kBadStop or more and
//    mostly bad ones, or when no helper can be had, this process gives the card no cut at all. A helper that cannot start, or is killed from outside
//    (SIGKILL, SIGTERM: the kernel's memory killer), leaves no verdict.
//  - (round 38 part E2, docs/proofs-120-r38.md) A load that fails because the card has no memory left says nothing about the cut: no verdict either (kFull), and no
//    more cuts in this process (stop=card_full). It used to be written down as a refusal, so one run beside a full card kept the driver's cuts off for good.
//
// What it does not cover: a cut that loads alone and crashes only together with what this process loaded before; and a crash when the kernel runs.
// The rules and the two processes have no driver in them: tests/unit/test_turbo_cutguard_r36.cpp gives the worker a loader of its own.
#pragma once

#include <dlfcn.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "vgpu/host_gpu_r28_defaults.hpp"
#include "vgpu/host_gpu_r34_secondrun.hpp"
#include "vgpu/host_gpu_r36_cutver.hpp"

namespace vgpu::hostgpu::r36cg {

inline bool on(const char* (*get)(const char*)) {
  const char* v = r28_env_with("VGPU_HOST_GPU_CUTGUARD", get);
  return v && v[0] == '1' && v[1] == '\0';
}
inline bool on() {
  static const bool v = on([](const char* n) -> const char* { return std::getenv(n); });
  return v;
}

// What became of a cut. kNone: nobody could try it; kFull: the card had no memory for it (neither is ever written down).
enum Verdict : char { kLoaded = 'L', kRefused = 'R', kCrashed = 'C', kHung = 'H', kNone = 'U', kFull = 'M' };
inline bool is_verdict(char c) { return c == kLoaded || c == kRefused || c == kCrashed || c == kHung; }

using Clock = std::chrono::steady_clock;
inline double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

// ---- the verdicts ----------------------------------------------------------------------------------------------------------------------------------
// An image's name: two 64-bit lanes over its 8-byte words, each word mixed into every bit, and its length.
struct Key {
  uint64_t a = 0, b = 0, n = 0;
  bool operator<(const Key& o) const { return a != o.a ? a < o.a : b != o.b ? b < o.b : n < o.n; }
  bool operator==(const Key& o) const { return a == o.a && b == o.b && n == o.n; }
};
inline Key key_of(const void* p, size_t n) {
  const auto* d = static_cast<const uint8_t*>(p);
  const auto rotl = [](uint64_t x, int r) { return (x << r) | (x >> (64 - r)); };
  uint64_t a = 0x9e3779b97f4a7c15ull ^ n, b = 0xc2b2ae3d27d4eb4full + n;
  const auto word = [&](uint64_t w) {
    a = rotl((a ^ w) * 0xff51afd7ed558ccdull, 31);
    b = rotl((b + w) * 0xc4ceb9fe1a85ec53ull, 29) ^ a;
  };
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    uint64_t w;
    std::memcpy(&w, d + i, 8);
    word(w);
  }
  if (i < n) {
    uint64_t w = 0;
    std::memcpy(&w, d + i, n - i);
    word(w);
  }
  const auto fin = [](uint64_t x) {
    x ^= x >> 33, x *= 0xff51afd7ed558ccdull, x ^= x >> 33, x *= 0xc4ceb9fe1a85ec53ull;
    return x ^ (x >> 33);
  };
  return {fin(a), fin(b ^ rotl(a, 17)), n};
}

inline std::string format(const Key& k, char v) {
  char t[96];
  std::snprintf(t, sizeof t, "G1 %016llx%016llx %llu %c\n", static_cast<unsigned long long>(k.a), static_cast<unsigned long long>(k.b), static_cast<unsigned long long>(k.n), v);
  return t;
}
// One line without its end; only what format() writes.
inline bool parse(const std::string& line, Key* k, char* v) {
  unsigned long long a = 0, b = 0, n = 0;
  char c = 0;
  int used = 0;
  if (std::sscanf(line.c_str(), "G1 %16llx%16llx %llu %c%n", &a, &b, &n, &c, &used) != 4 || static_cast<size_t>(used) != line.size() || !is_verdict(c)) return false;
  const Key got{a, b, n};
  if (format(got, c) != line + "\n") return false;
  return *k = got, *v = c, true;
}

// What r30ff::cut() makes, as a number: raise it when that changes, so that bad verdicts of an old form do not stop the new one (mostly_bad).
inline constexpr int kForm = 1;
// The driver a verdict holds for, and the file its verdicts are in (under <history>/cutguard).
inline std::string driver_name(const std::string& lib) {
  const r36cv::Version v = r36cv::of_library(lib.c_str());
  if (v.known()) return v.text();
  struct stat st{};
  if (::stat(lib.c_str(), &st) != 0) return "";
  return "x" + std::to_string(st.st_size) + "-" + std::to_string(st.st_mtim.tv_sec) + "." + std::to_string(st.st_mtim.tv_nsec);
}

inline std::string file_name(const std::string& driver, int card_sm) { return driver + "-sm" + std::to_string(card_sm) + "-f" + std::to_string(kForm) + ".txt"; }

inline constexpr int kBadStop = 3;
class Verdicts {
 public:
  // Reads `path` ("": kept in this process only).
  void open(const std::string& path) {
    path_ = path;
    const std::string t = path.empty() ? std::string() : r34sr::read_text(path);
    torn_ = !t.empty() && t.back() != '\n';
    for (size_t at = 0; at < t.size();) {
      const size_t e = t.find('\n', at);
      if (e == std::string::npos) break;   // (a line somebody did not finish)
      Key k;
      char v;
      if (parse(t.substr(at, e - at), &k, &v)) put(k, v);
      at = e + 1;
    }
  }
  char find(const Key& k) const {
    const auto it = m_.find(k);
    return it == m_.end() ? static_cast<char>(kNone) : it->second;
  }
  // Keeps a verdict and appends its line; false when the file could not take it.
  bool add(const Key& k, char v) {
    if (!is_verdict(v)) return false;
    put(k, v);
    if (path_.empty()) return false;
    const int fd = ::open(path_.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
    if (fd < 0) return false;
    const std::string line = (torn_ ? "\n" : "") + format(k, v);
    torn_ = false;
    const bool ok = ::write(fd, line.data(), line.size()) == static_cast<ssize_t>(line.size());
    ::close(fd);
    return ok;
  }
  size_t good() const { return good_; }
  size_t bad() const { return m_.size() - good_; }
  bool mostly_bad() const { return bad() >= static_cast<size_t>(kBadStop) && bad() > good(); }

 private:
  void put(const Key& k, char v) {
    const auto [it, fresh] = m_.emplace(k, v);
    if (fresh) good_ += v == kLoaded;
    else if (it->second == kLoaded && v != kLoaded) it->second = v, --good_;
  }
  std::string path_;
  std::map<Key, char> m_;
  size_t good_ = 0;
  bool torn_ = false;
};

// ---- the two processes -----------------------------------------------------------------------------------------------------------------------------
struct Ask {
  uint64_t magic = kMagic, n = 0;   // then n bytes; n 0: have a worker ready, no answer
  static constexpr uint64_t kMagic = 0x3167756763363372ull;
};
struct Reply {
  char v = kNone;
  char pad[7] = {0};
  double start_s = 0, load_s = 0;   // the driver's starts this answer waited for, and the loads
};
inline bool send_all(int fd, const void* p, size_t n) {
  const char* c = static_cast<const char*>(p);
  while (n) {
    const ssize_t w = ::send(fd, c, n, MSG_NOSIGNAL);
    if (w < 0 && errno == EINTR) continue;
    if (w <= 0) return false;
    c += w, n -= static_cast<size_t>(w);
  }
  return true;
}
inline bool recv_all(int fd, void* p, size_t n) {
  char* c = static_cast<char*>(p);
  while (n) {
    const ssize_t r = ::recv(fd, c, n, 0);
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) return false;
    c += r, n -= static_cast<size_t>(r);
  }
  return true;
}
// Waits for `fd` to have something (1), the time to pass (0), or `other` to be closed by its peer (-1; other < 0: not watched).
inline int wait_for(int fd, int other, double seconds) {
  const auto t0 = Clock::now();
  for (;;) {
    pollfd p[2] = {{fd, POLLIN, 0}, {other, POLLRDHUP, 0}};
    const double left = seconds - since(t0);
    const int r = ::poll(p, 2, left <= 0 ? 0 : static_cast<int>(std::min(left * 1000 + 1, 1e9)));
    if (r < 0 && errno != EINTR) return 0;
    if (r > 0 && p[0].revents) return 1;
    if (r > 0 && p[1].revents) return -1;
    if (left <= 0) return 0;
  }
}

struct Loader {   // the driver, as the worker uses it
  std::function<bool()> start;
  std::function<char(const char*, size_t)> load;   // kLoaded: with nothing to say; kRefused; kFull
};
struct Limits {
  double start_s = 60, load_s = 60, idle_s = 3;
  size_t worker_bytes = size_t(64) << 20;
  size_t max_image = size_t(1) << 30;
};

[[noreturn]] inline void work(int fd, const Loader& l) {
  const rlimit none{1, 1};   // (no core dump: 1 and not 0, which a core_pattern that is a program ignores; Ubuntu's took 1.1 s of each crash)
  ::setrlimit(RLIMIT_CORE, &none);
  char v = 'S';
  if (!l.start() || !send_all(fd, &v, 1)) ::_exit(4);
  std::string b;
  for (Ask a; recv_all(fd, &a, sizeof a);) {
    b.resize(a.n);
    if (!recv_all(fd, b.data(), b.size())) break;
    v = l.load(b.data(), b.size());
    if (!send_all(fd, &v, 1)) break;
  }
  ::_exit(0);
}

class Supervisor {
 public:
  Supervisor(int fd, const Loader& l, const Limits& lim) : fd_(fd), l_(l), lim_(lim) {}
  ~Supervisor() { end(true); }
  int run() {
    std::string b;
    for (;;) {
      if (pid_ > 0 && wait_for(fd_, -1, lim_.idle_s) == 0) end(true);
      Ask a;
      if (!recv_all(fd_, &a, sizeof a)) return 0;
      if (a.magic != Ask::kMagic || a.n > lim_.max_image) return 2;
      if (a.n == 0) {
        if (pid_ < 0) begin();
        continue;
      }
      b.resize(a.n);
      if (!recv_all(fd_, b.data(), b.size())) return 0;
      Reply r;
      r.v = attempt(b, &r);
      if (gone_ || !send_all(fd_, &r, sizeof r)) return 0;
    }
  }

 private:
  bool begin() {
    int sv[2];
    if (::socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, sv)) return false;
    const pid_t me = ::getpid(), p = ::fork();
    if (p == 0) {
      ::prctl(PR_SET_PDEATHSIG, SIGKILL);
      if (::getppid() != me) ::_exit(4);
      ::close(sv[0]), ::close(fd_);
      work(sv[1], l_);
    }
    ::close(sv[1]);
    if (p < 0) return ::close(sv[0]), false;
    pid_ = p, wfd_ = sv[0], bytes_ = 0, loads_ = 0, ready_ = false, began_ = Clock::now();
    return true;
  }
  int end(bool kill) {   // the worker's wait status
    if (pid_ < 0) return 0;
    int st = 0;
    if (kill) ::kill(pid_, SIGKILL);
    while (::waitpid(pid_, &st, 0) < 0 && errno == EINTR) {}
    ::close(wfd_);
    pid_ = -1, wfd_ = -1;
    return st;
  }
  // Something killed it from outside, which says nothing about the image.
  static bool outside(int st) { return WIFSIGNALED(st) && (WTERMSIG(st) == SIGKILL || WTERMSIG(st) == SIGTERM || WTERMSIG(st) == SIGINT || WTERMSIG(st) == SIGHUP); }
  char attempt(const std::string& b, Reply* r) {
    if (pid_ > 0 && loads_ && bytes_ + b.size() > lim_.worker_bytes) end(true);
    for (;;) {
      if (pid_ < 0 && !begin()) return kNone;
      char v = 0;
      if (!ready_) {
        const auto t = Clock::now();
        const int w = wait_for(wfd_, fd_, std::max(0.0, lim_.start_s - since(began_)));
        const bool up = w == 1 && recv_all(wfd_, &v, 1) && v == 'S';
        r->start_s += since(t);
        if (w < 0) gone_ = true;
        if (!up) return end(true), static_cast<char>(kNone);
        ready_ = true;
      }
      const bool first = loads_ == 0;
      const auto t = Clock::now();
      Ask a;
      a.n = b.size();
      int w = 1;
      const bool said = send_all(wfd_, &a, sizeof a) && send_all(wfd_, b.data(), b.size()) && (w = wait_for(wfd_, fd_, lim_.load_s)) == 1 && recv_all(wfd_, &v, 1);
      r->load_s += since(t);
      if (said) {
        ++loads_, bytes_ += b.size();
        if (v == kLoaded) return v;
        end(true);   // (nothing more in a process that had a cut refused)
        if (v == kFull) return v;
        if (first) return kRefused;
        continue;
      }
      if (w < 0) return gone_ = true, end(true), static_cast<char>(kNone);
      if (w == 0) return end(true), static_cast<char>(kHung);
      return outside(end(false)) ? kNone : kCrashed;   // (a signal of its own, or an exit the driver made)
    }
  }
  int fd_, wfd_ = -1;
  const Loader& l_;
  Limits lim_;
  pid_t pid_ = -1;
  size_t bytes_ = 0, loads_ = 0;
  bool ready_ = false, gone_ = false;
  Clock::time_point began_;
};

// ---- the program's side ----------------------------------------------------------------------------------------------------------------------------
struct Stats {
  uint64_t known_good = 0, known_bad = 0, asked = 0, loaded = 0, refused = 0, crashed = 0, hung = 0, none = 0;
  double open_s = 0, hash_s = 0, spawn_s = 0, ask_s = 0, start_s = 0, load_s = 0, extra_s = 0;
  const char* helper = "none";   // none (every cut was known) | started | no_cli | no_spawn | spawn_failed | died
  const char* stop = "-";        // why no more cuts: no_helper | card_full | bad_cuts | bad_driver
};

class Client {
 public:
  ~Client() { close(); }
  void attach(int fd) { fd_ = fd; }
  bool up() const { return fd_ >= 0; }
  void close() {
    if (fd_ >= 0) ::close(fd_);
    fd_ = -1;
  }
  bool warm() {
    const Ask a;
    return fd_ >= 0 && send_all(fd_, &a, sizeof a);
  }
  // Starts `cli __turbo-cutguard <driver library> <device>` with exactly `env` and the socket as descriptor 3. The answer is Stats::helper's word.
  const char* start(const std::string& cli, const std::string& lib, int device, std::vector<std::string> env) {
    if (cli.empty()) return "no_cli";
#if defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 34))
    int sv[2];
    if (::socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, sv)) return "spawn_failed";
    std::vector<std::string> args = {cli, "__turbo-cutguard", lib, std::to_string(device)};
    std::vector<char*> argv, envp;
    for (std::string& s : args) argv.push_back(s.data());
    for (std::string& s : env) envp.push_back(s.data());
    argv.push_back(nullptr), envp.push_back(nullptr);
    posix_spawn_file_actions_t fa;
    posix_spawnattr_t at;
    bool ok = false;
    if (::posix_spawn_file_actions_init(&fa) == 0) {
      if (::posix_spawnattr_init(&at) == 0) {
        sigset_t none, all;
        sigemptyset(&none), sigfillset(&all);
        ok = ::posix_spawnattr_setflags(&at, POSIX_SPAWN_SETSID | POSIX_SPAWN_SETSIGMASK | POSIX_SPAWN_SETSIGDEF) == 0 && ::posix_spawnattr_setsigmask(&at, &none) == 0 &&
             ::posix_spawnattr_setsigdefault(&at, &all) == 0;
        ok = ok && ::posix_spawn_file_actions_adddup2(&fa, sv[1], 3) == 0;   // (before 0-2: the socket may be one of them in a program that closed its own)
        for (int fd : {0, 1, 2}) ok = ok && ::posix_spawn_file_actions_addopen(&fa, fd, "/dev/null", O_RDWR, 0) == 0;
        ok = ok && ::posix_spawn_file_actions_addclosefrom_np(&fa, 4) == 0;
        pid_t pid = 0;
        ok = ok && ::posix_spawn(&pid, argv[0], &fa, &at, argv.data(), envp.data()) == 0;
        ::posix_spawnattr_destroy(&at);
      }
      ::posix_spawn_file_actions_destroy(&fa);
    }
    ::close(sv[1]);
    if (!ok) return ::close(sv[0]), "spawn_failed";
    fd_ = sv[0];
    return "started";
#else
    (void)lib, (void)device, (void)env;
    return "no_spawn";   // (glibc before 2.34: no closefrom action)
#endif
  }
  // What became of the image; kNone (and the socket closed) when the helper is no more.
  Reply ask(const void* p, size_t n, double limit_s = 400) {
    Reply r;
    Ask a;
    a.n = n;
    if (fd_ < 0) return r;
    if (!send_all(fd_, &a, sizeof a) || !send_all(fd_, p, n) || wait_for(fd_, -1, limit_s) != 1 || !recv_all(fd_, &r, sizeof r)) close(), r = Reply();
    return r;
  }

 private:
  int fd_ = -1;
};

// One device's guard: the file, the helper, and when to stop cutting.
class Guard {
 public:
  Stats st;
  void open(const std::string& path) {
    const auto t = Clock::now();
    v_.open(path);
    if (v_.mostly_bad()) st.stop = "bad_driver";
    st.open_s = since(t);
  }
  bool stopped() const { return st.stop[0] != '-'; }
  const Verdicts& verdicts() const { return v_; }
  // Whether this process may load these bytes. `start`: starts the helper (Stats::helper's word), called once, at the first cut the file does not know.
  bool admits(const void* p, size_t n, const std::function<const char*(Client&)>& start) {
    fresh_ = false;
    const auto t0 = Clock::now();
    const Key k = key_of(p, n);
    st.hash_s += since(t0);
    if (const char v = v_.find(k); v != kNone) return v == kLoaded ? (++st.known_good, true) : (++st.known_bad, false);
    if (stopped()) return false;
    if (!asked_) {
      asked_ = true;
      const auto t = Clock::now();
      st.helper = start(c_);
      st.spawn_s = since(t);
    }
    const auto t = Clock::now();
    const Reply r = c_.ask(p, n);
    const double s = since(t);
    ++st.asked, st.ask_s += s, st.start_s += r.start_s, st.load_s += r.load_s;
    fresh_ = r.v == kLoaded;
    st.extra_s += std::max(0.0, s - (fresh_ ? r.load_s : 0.0));
    switch (r.v) {
      case kLoaded: ++st.loaded; break;
      case kRefused: ++st.refused; break;
      case kCrashed: ++st.crashed; break;
      case kHung: ++st.hung; break;
      case kFull:
        ++st.none, st.stop = "card_full";
        c_.close();
        return false;
      default:
        ++st.none, st.stop = "no_helper";
        if (!std::strcmp(st.helper, "started") && !c_.up()) st.helper = "died";
        c_.close();
        return false;
    }
    v_.add(k, r.v);
    if (r.v != kLoaded && ++bad_ >= kBadStop) st.stop = "bad_cuts", c_.close();
    return r.v == kLoaded;
  }
  // This process's own load of the cut admitted last. extra_s: what the guard adds to a run's price: the helper's time less its load of a good cut (the
  // driver's work on it, which this process would have done itself), and this process's load of the same bytes after it. A later run pays none of it.
  template <class F>
  auto again(F&& load) {
    const auto t = Clock::now();
    const auto r = load();
    if (fresh_) st.extra_s += since(t);
    fresh_ = false;
    return r;
  }
  void print(const std::string& name) const {
    const auto ull = [](uint64_t x) { return static_cast<unsigned long long>(x); };
    std::fprintf(stderr,
                 "host_gpu_cutguard: on=1 known_good=%llu known_bad=%llu asked=%llu loaded=%llu refused=%llu crashed=%llu hung=%llu none=%llu helper=%s stop=%s "
                 "open_s=%.6f hash_s=%.6f spawn_s=%.6f ask_s=%.6f start_s=%.6f load_s=%.6f extra_s=%.6f file_good=%zu file_bad=%zu driver=%s\n",
                 ull(st.known_good), ull(st.known_bad), ull(st.asked), ull(st.loaded), ull(st.refused), ull(st.crashed), ull(st.hung), ull(st.none), st.helper, st.stop, st.open_s,
                 st.hash_s, st.spawn_s, st.ask_s, st.start_s, st.load_s, st.extra_s, v_.good(), v_.bad(), name.empty() ? "-" : name.c_str());
  }

 private:
  Verdicts v_;
  Client c_;
  bool fresh_ = false;   // the last cut was given to a helper, which loaded it
  bool asked_ = false;
  int bad_ = 0;
};

// ---- the helper (vgpu __turbo-cutguard <driver library> <device>, the socket on descriptor 3) ---------------------------------------------------------
inline Loader driver_loader(const std::string& path, int device) {
  using Load = int (*)(void**, const void*, unsigned, int*, void**);
  using Unload = int (*)(void*);
  static Load load = nullptr;
  static Unload unload = nullptr;
  Loader l;
  l.start = [path, device] {
    void* lib = ::dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!lib) return false;
    const auto init = reinterpret_cast<int (*)(unsigned)>(::dlsym(lib, "cuInit"));
    const auto devget = reinterpret_cast<int (*)(int*, int)>(::dlsym(lib, "cuDeviceGet"));
    const auto retain = reinterpret_cast<int (*)(void**, int)>(::dlsym(lib, "cuDevicePrimaryCtxRetain"));
    const auto setcur = reinterpret_cast<int (*)(void*)>(::dlsym(lib, "cuCtxSetCurrent"));
    load = reinterpret_cast<Load>(::dlsym(lib, "cuModuleLoadDataEx"));
    unload = reinterpret_cast<Unload>(::dlsym(lib, "cuModuleUnload"));
    int dev = 0;
    void* ctx = nullptr;
    return init && devget && retain && setcur && load && unload && !init(0) && !devget(&dev, device) && !retain(&ctx, dev) && !setcur(ctx);
  };
  l.load = [](const char* p, size_t) -> char {   // (as Impl::r36_merc_load: a message in the log is a refusal)
    char err[512] = {0};
    int opt[] = {5, 6};   // CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES
    void* val[] = {err, reinterpret_cast<void*>(sizeof err)};
    void* m = nullptr;
    const int r = load(&m, p, 2, opt, val);
    if (r == 2) return kFull;   // (CUDA_ERROR_OUT_OF_MEMORY)
    if (r || err[0]) return kRefused;
    return unload(m) == 0 ? kLoaded : kRefused;
  };
  return l;
}
inline int helper_main(const std::vector<std::string>& a) {
  if (a.size() < 3) return 2;
  const Loader l = driver_loader(a[1], std::atoi(a[2].c_str()));
  return Supervisor(3, l, Limits()).run();
}

}  // namespace vgpu::hostgpu::r36cg
