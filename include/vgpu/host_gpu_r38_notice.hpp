// Round 38 part J (patch 0227, docs/notice-r38.md): one line on stderr when turbo runs a program, or part of it, on the CPU for a reason the user can act on.
//
// VGPU_HOST_GPU_NOTICE (read through r28_env; "0" or empty: off). VGPU_QUIET hides the lines as it hides the others. Each cause is said once in a process.
//   kCardHeld   another process holds the card: no context could be made, or what is free is less than the program needs
//   kNoFit      the program's device memory is larger than the card
//   kRouteCpu   the router runs the program on the CPU (a choice from earlier runs, a comparing run, or what this run measured), once the run is kAfterS old
// Every line starts with "host_gpu: notice: ", so a filter for turbo's other lines ("host_gpu") drops it too. Nothing goes to stdout.
//
// To add a cause: a name in Cause, a text below, one call of say(). say() may be called on any thread, with any lock held; it calls no driver.
#pragma once

#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <string>

#include "vgpu/host_gpu_r28_defaults.hpp"

namespace vgpu::hostgpu::r38nt {

enum class Cause : unsigned { kCardHeld, kNoFit, kRouteCpu };

inline constexpr double kAfterS = 2.0;                 // a run shorter than this gets no router line (VGPU_HOST_GPU_NOTICE_AFTER_S)
inline constexpr uint64_t kOwnContext = 768ull << 20;  // of the card's used memory at the driver's start, this much may be the program's own context
inline constexpr uint64_t kContextNow = 256ull << 20;  // ... and this much was, on an A10G with driver 620.70.10: what the line takes off the figure it gives

inline bool on_with(const char* (*get)(const char*)) {
  const char* q = get("VGPU_QUIET");
  if (q && *q && *q != '0') return false;   // (as quiet() in host_gpu.cpp reads it)
  const char* v = r28_env_with("VGPU_HOST_GPU_NOTICE", get);
  return v && *v && !(v[0] == '0' && !v[1]);
}
inline bool on() {
  static const bool v = on_with([](const char* n) -> const char* { return std::getenv(n); });
  return v;
}
inline double after_s_with(const char* (*get)(const char*)) {
  const char* v = get("VGPU_HOST_GPU_NOTICE_AFTER_S");
  if (!v || !*v) return kAfterS;
  char* end = nullptr;
  const double d = std::strtod(v, &end);
  return end != v && !*end && d >= 0 ? d : kAfterS;
}
inline double after_s() {
  static const double v = after_s_with([](const char* n) -> const char* { return std::getenv(n); });
  return v;
}

// ---- the texts ----
inline std::string gib(uint64_t b) {
  char s[32];
  std::snprintf(s, sizeof s, "%.1f GiB", static_cast<double>(b) / 1073741824.0);
  return s;
}
inline std::string line(const std::string& text) { return "host_gpu: notice: " + text + " (VGPU_HOST_GPU_NOTICE=0 hides this line)\n"; }

// The driver made no context: 2 is out of memory, 46 a card in exclusive (or prohibited) compute mode. "" for any other error: not this cause.
inline std::string held_at_start(int error) {
  if (error == 2) return "another process holds the host GPU's memory and leaves no room for this program, which runs on the CPU (host GPU mode off); nvidia-smi shows the process";
  if (error == 46)
    return "the host GPU is not available (another process has it in exclusive compute mode, or its compute mode is prohibited), so this program runs on the CPU (host GPU mode off); nvidia-smi shows both";
  return "";
}

// The card could not back the program's memory. need: its live device memory; total: the card's; free: now; used_at_start: in use when this process's
// context had just been made (the context included).
struct Shortage {
  Cause cause = Cause::kNoFit;
  uint64_t others = 0;
};
inline Shortage shortage(uint64_t need, uint64_t reserve, uint64_t total, uint64_t used_at_start) {
  Shortage s;
  s.others = used_at_start > kOwnContext ? used_at_start - kContextNow : 0;
  if (s.others && need + reserve + kOwnContext <= total) s.cause = Cause::kCardHeld;   // (alone on the card it would have fitted)
  return s;
}
// (round 39, patch 0240, docs/fixes-r39.md) Which process a memory line is about: several may write to one log, as the runners of an Ollama server do, one a load.
// " (llama-server, process 1234)"; a control byte in the name is '?', and 64 bytes of it are enough.
inline std::string who(const char* name, long pid) {
  std::string n(name ? name : "");
  if (n.size() > 64) n.resize(64);
  for (char& c : n)
    if (static_cast<unsigned char>(c) < 0x20 || c == 0x7f) c = '?';
  return " (" + (n.empty() ? "" : n + ", ") + "process " + std::to_string(pid) + ")";
}
inline std::string who() { return who(program_invocation_short_name, static_cast<long>(::getpid())); }
inline std::string held_in_part(uint64_t need, uint64_t total, uint64_t others) {
  return "this program" + who() + " uses " + gib(need) + " of GPU memory so far, and other processes held about " + gib(others) + " of the host GPU's " + gib(total) +
         " when it started, so some or all of its work runs on the CPU, slower; nvidia-smi shows the processes";
}
inline std::string no_fit(uint64_t need, uint64_t total, uint64_t free) {
  return "this program's" + who() + " GPU memory (" + gib(need) + " so far) does not fit the host GPU (" + gib(total) + ", " + gib(free) + " of it free), so some or all of its work runs on the CPU, slower";
}

enum class Route { kNone, kChosen, kComparing, kMeasured };
// What the router's state says. user: the policy is the user's (VGPU_HOST_GPU_ROUTE), nothing to say. planned: this run follows a plan that has not ended, trial: a plan
// that tries a policy; cpu: the policy in force is the CPU's; exploring: only for a window of this run.
inline Route route(bool user, bool planned, bool trial, bool cpu, bool exploring) {
  if (user || !cpu) return Route::kNone;
  if (planned) return trial ? Route::kComparing : Route::kChosen;
  return exploring ? Route::kNone : Route::kMeasured;
}
// cpu_s, other_s: the whole runs' times on record, 0 unknown (said only when they say what the line says).
inline std::string route_cpu(Route r, double cpu_s, double other_s) {
  if (r == Route::kComparing) return "this run is on the CPU, to compare it with the host GPU; later runs take the faster of the two; VGPU_HOST_GPU_ROUTE=card always takes the host GPU";
  if (r == Route::kMeasured) return "this program now runs on the CPU: it measured faster there than with the host GPU; VGPU_HOST_GPU_ROUTE=card always takes the host GPU";
  std::string t = "this program runs on the CPU: its earlier runs were faster there";
  if (cpu_s > 0 && other_s - cpu_s >= 0.1) {
    char s[96];
    std::snprintf(s, sizeof s, " (%.1f s, against %.1f s with the host GPU)", cpu_s, other_s);
    t += s;
  }
  return t + "; VGPU_HOST_GPU_ROUTE=card always takes the host GPU";
}

// ---- once a process, one write ----
// A line must not hurt a program that never expected one: a reader that has gone does not kill it (SIGPIPE), a full pipe nobody reads does not stop it, errno stays.
inline bool emit(int fd, const std::string& s) {
  const int err = errno;
  pollfd p{fd, POLLOUT, 0};
  bool ok = false;
  if (::poll(&p, 1, 0) == 1 && (p.revents & POLLOUT)) {
    sigset_t pipe, old, pending;
    sigemptyset(&pipe);
    sigaddset(&pipe, SIGPIPE);
    sigpending(&pending);
    const bool had = sigismember(&pending, SIGPIPE) == 1;
    pthread_sigmask(SIG_BLOCK, &pipe, &old);
    ok = ::write(fd, s.data(), s.size()) == static_cast<ssize_t>(s.size());
    if (!ok && !had) {
      const timespec none{0, 0};
      while (sigtimedwait(&pipe, nullptr, &none) < 0 && errno == EINTR) {}
    }
    pthread_sigmask(SIG_SETMASK, &old, nullptr);
  }
  errno = err;
  return ok;
}

class Once {
 public:
  bool first(Cause c) { return !(said_.fetch_or(bit(c), std::memory_order_relaxed) & bit(c)); }
  bool said(Cause c) const { return said_.load(std::memory_order_relaxed) & bit(c); }

 private:
  static unsigned bit(Cause c) { return 1u << static_cast<unsigned>(c); }
  std::atomic<unsigned> said_{0};
};
inline Once g_once;   // (a forked child inherits it: what its parent said is not said again)

inline bool wanted(Cause c) { return on() && !g_once.said(c); }
// True when the notices are on (the cause is said, now or earlier): the caller has nothing more to print about it.
inline bool say(Cause c, const std::string& text) {
  if (!on()) return false;
  if (g_once.first(c)) emit(STDERR_FILENO, line(text));
  return true;
}

}  // namespace vgpu::hostgpu::r38nt
