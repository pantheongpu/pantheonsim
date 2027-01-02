// Round 28 part S (patch 0075, docs/cold-r28.md): the cold start of the card's PTX modules. Text, threads and arithmetic only: no driver, no device (the
// runtime's part is src/runtime/host_gpu_r28_cold_members.inc; tests/unit/test_turbo_cold_r28.cpp runs this file alone).
//
// A module the card runs from PTX is compiled by the card's driver the first time it is loaded (the driver's compute cache answers in later processes).
// Until this round the launch that first needed a module waited for the driver to compile ALL of it: ggml-cuda's modules hold 1 to 288 kernels each
// (template instances), a model launches 20 to 30 of the ~1,000, and the first token of granite3.1-moe:1b waited 36 s on the L4 for compiles of kernels
// it never runs. Two changes, both only with VGPU_HOST_GPU_COLD=1:
//   1. one card module per KERNEL (one_kernel): the module's text with every other .entry taken out. Everything else stays as it is (the variables, the
//      table of the round 17 rewrite, every .func), so the kernel's code is the code the whole module's compile would have given the card.
//   2. the compile runs on a worker thread (Compiler). A launch whose kernel is not compiled yet stays in the simulator, as a launch the size rules keep
//      does: nothing waits. With the hold on (VGPU_HOST_GPU_COLD_HOLD, default), every launch stays there while a compile is pending, so the memory does
//      not go back and forth between the two sides during the warm-up.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "vgpu/host_gpu_ptxcard.hpp"

namespace vgpu::hostgpu::r28cold {

// A switch: unset or empty is `dflt`, "0" is off, anything else on.
inline bool env_on(const char* v, bool dflt) {
  if (!v || !*v) return dflt;
  return !(v[0] == '0' && !v[1]);
}
// A count in [lo, hi]; anything that is not digits is `dflt`.
inline unsigned env_count(const char* v, unsigned dflt, unsigned lo, unsigned hi) {
  if (!v || !*v) return dflt;
  char* end = nullptr;
  const unsigned long n = std::strtoul(v, &end, 10);
  if (end == v || *end) return dflt;
  return static_cast<unsigned>(n < lo ? lo : n > hi ? hi : n);
}

// A function DEFINITION of a PTX module: [begin, end) is its text, from the start of its header line to the end of the line of its closing brace.
struct PtxFn {
  std::string name;
  bool entry = false;
  size_t begin = 0, end = 0;
};

// The definitions of `t`, in text order. False: the text is not laid out as nvcc writes it (ptxcard::parse's rules: directives at module level a line
// each, a body opened by a line that is `{`), and the module is then compiled whole.
// The line reader's helpers, as ptxcard has them (host_gpu_ptxcard.hpp), copied: with a caller added here the compiler stopped inlining ptxcard's
// own into ptxcard::parse, which every module load runs, and a warm first request was 0.05 s slower with the switch OFF (docs/cold-r28.md).
namespace own {
using ptxcard::blank;
using ptxcard::ident_char;
struct Line {
  size_t begin = 0, end = 0;   // [begin, end) of the raw text, the newline excluded
  size_t b = 0, e = 0;         // the same without the comment and the blanks around
};
inline bool next_line(const std::string& t, size_t& at, Line& l) {
  if (at >= t.size()) return false;
  l.begin = at;
  size_t nl = t.find('\n', at);
  if (nl == std::string::npos) nl = t.size();
  l.end = nl;
  at = nl + 1;
  size_t e = l.end;
  for (size_t i = l.begin; i + 1 < l.end; ++i)
    if (t[i] == '/' && t[i + 1] == '/') { e = i; break; }
  size_t b = l.begin;
  while (b < e && blank(t[b])) ++b;
  while (e > b && (blank(t[e - 1]) || t[e - 1] == '\0')) --e;
  l.b = b;
  l.e = e;
  return true;
}

inline void words(const std::string& t, size_t b, size_t e, std::vector<std::pair<size_t, size_t>>& out) {
  out.clear();
  size_t i = b;
  while (i < e) {
    while (i < e && (blank(t[i]) || t[i] == ',' || t[i] == '\n')) ++i;
    const size_t s = i;
    while (i < e && !blank(t[i]) && t[i] != ',' && t[i] != '\n') ++i;
    if (i > s) out.emplace_back(s, i);
  }
}
inline bool word_is(const std::string& t, const std::pair<size_t, size_t>& w, const char* s) {
  const size_t n = std::strlen(s);
  return w.second - w.first == n && t.compare(w.first, n, s) == 0;
}
inline bool linkage_word(const std::string& t, const std::pair<size_t, size_t>& w) {
  return word_is(t, w, ".visible") || word_is(t, w, ".extern") || word_is(t, w, ".weak") || word_is(t, w, ".common") || word_is(t, w, ".hidden");
}

inline size_t skip_body(const std::string& t, size_t at) {
  int depth = 1;
  for (size_t i = at; i < t.size(); ++i) {
    const char c = t[i];
    if (c == '/' && i + 1 < t.size() && t[i + 1] == '/') {
      i = t.find('\n', i);
      if (i == std::string::npos) return i;
      continue;
    }
    if (c == '{') ++depth;
    else if (c == '}' && --depth == 0) return i + 1;
  }
  return std::string::npos;
}
}  // namespace own

// What list_functions saw of the module's variables on its one pass (for split_safe_facts).
struct ModuleFacts {
  bool any_global = false;   // a `.global` declaration
  bool special = false;      // a `.managed` variable, a texture, surface or sampler reference
};
inline bool list_functions(const std::string& t, std::vector<PtxFn>* out, ModuleFacts* facts = nullptr) {
  using namespace own;
  out->clear();
  if (t.find("/*") != std::string::npos) return false;
  std::vector<std::pair<size_t, size_t>> w;
  size_t at = 0;
  Line l;
  enum class Mode { Module, Decl, Header } mode = Mode::Module;
  int parens = 0;
  PtxFn cur;
  while (next_line(t, at, l)) {
    if (l.b == l.e) continue;
    if (mode == Mode::Decl) {   // a variable's initialiser over several lines
      if (t.find(';', l.b) < l.e) mode = Mode::Module;
      continue;
    }
    if (mode == Mode::Header) {
      if (l.e - l.b == 1 && t[l.b] == '{') {
        const size_t close = skip_body(t, l.e);
        if (close == std::string::npos) return false;
        size_t nl = t.find('\n', close);
        if (nl == std::string::npos) nl = t.size();
        for (size_t i = close; i < nl; ++i)   // (nothing but blanks or a comment after the closing brace)
          if (!blank(t[i]) && t[i] != '\0') {
            if (t[i] == '/' && i + 1 < nl && t[i + 1] == '/') break;
            return false;
          }
        cur.end = nl < t.size() ? nl + 1 : nl;
        out->push_back(cur);
        at = cur.end;
        mode = Mode::Module;
        continue;
      }
      for (size_t i = l.b; i < l.e; ++i) parens += t[i] == '(' ? 1 : t[i] == ')' ? -1 : 0;
      if (parens == 0 && t[l.e - 1] == ';') mode = Mode::Module;   // a prototype over several lines
      continue;
    }
    if (t[l.b] != '.') return false;
    words(t, l.b, l.e, w);
    bool entry = false, fn = false;
    for (const auto& x : w) {
      const bool e = word_is(t, x, ".entry") || t.compare(x.first, 7, ".entry(") == 0;
      entry = entry || e;
      fn = fn || e || word_is(t, x, ".func");
    }
    size_t k = 0;
    while (k < w.size() && linkage_word(t, w[k])) ++k;
    if (!fn) {
      const bool decl = k < w.size() && (word_is(t, w[k], ".global") || word_is(t, w[k], ".const") || word_is(t, w[k], ".shared"));
      if (facts && k < w.size() && word_is(t, w[k], ".global")) {
        facts->any_global = true;
        bool special = t.substr(l.b, l.e - l.b).find(".managed") != std::string::npos;   // (within the line: a find from here to the end of a module of megabytes, once a variable, was 5.5% of a warm first forward in part R's profile)
        for (const auto& x : w) special = special || word_is(t, x, ".texref") || word_is(t, x, ".tex") || word_is(t, x, ".surfref") || word_is(t, x, ".samplerref");
        facts->special = facts->special || special;
      }
      if (decl && !(t.find(';', l.b) < l.e)) mode = Mode::Decl;
      continue;
    }
    // The name: the word after `.entry`, or after `.func` and its optional return parameter (as ptxcard::parse reads it).
    size_t p = t.find(entry ? ".entry" : ".func", l.b) + (entry ? 6 : 5);
    while (p < l.e && blank(t[p])) ++p;
    if (!entry && p < l.e && t[p] == '(') {
      int d = 0;
      for (; p < l.e; ++p) {
        d += t[p] == '(';
        d -= t[p] == ')';
        if (d == 0) { ++p; break; }
      }
      while (p < l.e && blank(t[p])) ++p;
    }
    size_t q = p;
    while (q < l.e && (ident_char(t[q]) || t[q] == '.')) ++q;
    if (q == p) return false;
    cur = PtxFn{t.substr(p, q - p), entry, l.begin, 0};
    parens = 0;
    for (size_t i = q; i < l.e; ++i) parens += t[i] == '(' ? 1 : t[i] == ')' ? -1 : 0;
    if (parens == 0 && t[l.e - 1] == ';') continue;   // a prototype
    mode = Mode::Header;
  }
  return mode == Mode::Module;
}

// May the module be cut? Each card module the driver makes has its own copy of every module-level variable, so two kernels cut into two card modules
// must not talk through one. They cannot when:
//   - the text is the round 17 rewrite (`rewritten`): every `.global` an instruction names is read at the SIMULATOR's address, through the table the
//     runtime fills alike for every card module of the module (ptx_card_rewrite; a variable no instruction names is nobody's), and
//   - the text declares no other module state the rewrite leaves on the card: a `.managed` variable, a texture or surface reference.
// A module-level `.shared` is not such state: it is how nvcc declares a kernel's __shared__ arrays, and shared memory lives for one block of one
// launch, so nothing is carried from one kernel to another through it.
// A text that is not the rewrite may be cut only when it declares no `.global` and no such state at all. `.const` variables are read-only: a copy
// each is the same bytes. Else the module is compiled whole, as before this round. False too for a text list_functions refuses.
inline bool split_safe_facts(const ModuleFacts& f, bool rewritten, std::string* why = nullptr) {
  const char* w = f.special ? "a managed variable or a texture" : f.any_global && !rewritten ? "a .global variable in a text that does not read it at the simulator's address" : nullptr;
  if (w && why) *why = w;
  return !w;
}
// (the same from the text alone: one pass more; the runtime uses the facts of the pass it makes anyway)
inline bool split_safe(const std::string& t, bool rewritten, std::string* why = nullptr) {
  std::vector<PtxFn> fns;
  ModuleFacts f;
  if (!list_functions(t, &fns, &f)) {
    if (why) *why = "a text the cut does not read";
    return false;
  }
  return split_safe_facts(f, rewritten, why);
}

inline size_t entries(const std::vector<PtxFn>& fns) {
  size_t n = 0;
  for (const PtxFn& f : fns) n += f.entry;
  return n;
}

// The module with `kernel` as its only .entry: the text of every other entry is left out, the rest is byte for byte the module's. "" when the module
// has no entry of that name (or has it twice).
inline std::string one_kernel(const std::string& t, const std::vector<PtxFn>& fns, const std::string& kernel) {
  size_t found = 0, cut = 0;
  for (const PtxFn& f : fns)
    if (f.entry) {
      if (f.name == kernel) ++found;
      else cut += f.end - f.begin;
    }
  if (found != 1) return {};
  std::string out;
  out.reserve(t.size() - cut);
  size_t at = 0;
  for (const PtxFn& f : fns) {
    if (!f.entry || f.name == kernel) continue;
    out.append(t, at, f.begin - at);
    at = f.end;
  }
  out.append(t, at, std::string::npos);
  return out;
}

// One compile: the text a worker gives the driver, and what came back. state is the only field read while the job may be running.
struct Job {
  enum : int { kQueued = 0, kRunning = 1, kDone = 2, kFailed = 3, kDropped = 4 };
  std::string text;
  std::atomic<int> state{kQueued};
  void* module = nullptr;   // kDone: the driver's module
  int rc = 0;               // kFailed: the driver's error
  double compile_s = 0;     // on the worker
  double ready_s = 0;       // from the submit to the end of the compile
  double weight_s = 0;      // what the compile was expected to take (CompileRate), for the queue's backlog
  std::atomic<int64_t> started_ns{0};   // kRunning and later: when a worker took it (steady clock, ns since its epoch)
  std::chrono::steady_clock::time_point queued_at{};
  bool later = false;                      // (round 36 part R6, patch 0181: a guess, submit_later; false again once it is asked for)
  std::function<std::string()> make;       // (a guess's text, made on the worker)
  std::function<void(void*)> warm;         // (a guess's module, once loaded: the driver's own first look at it, on the worker)
};
inline int64_t now_ns() { return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// What the driver takes to compile a kernel, from the bytes of its definition: seconds a byte, learned from the compiles that ended (the mean of the
// last ones, each weighted by its bytes), from a prior measured on the L4's driver 620.70.10 with ggml-cuda's kernels (docs/cold-r28.md section 1).
struct CompileRate {
  double fixed_s = 0.015;           // a module's load whatever its size (the smallest kernels: 0.015 to 0.02 s)
  double s_per_byte = 1.7e-6;       // (0.36 to 0.48 s for kernels of 209 to 270 KiB of text)
  double seen_bytes = 0, seen_s = 0;
  void note(size_t bytes, double seconds) {
    seen_bytes = seen_bytes * 0.75 + static_cast<double>(bytes);
    seen_s = seen_s * 0.75 + (seconds > fixed_s ? seconds - fixed_s : 0.0);
    if (seen_bytes > 0) s_per_byte = seen_s / seen_bytes;
  }
  double estimate(size_t bytes) const { return fixed_s + s_per_byte * static_cast<double>(bytes); }
};

// What is left of a kernel's compile: its estimate less the time a worker has had it (never under a quarter of the estimate: a compile that is late
// is not known to be nearly done), plus, while it is queued, its share of the compiles queued before it.
inline double remaining_s(double estimate_s, bool running, double running_for_s, double queued_before_s, unsigned workers) {
  if (running) return std::max(estimate_s - running_for_s, 0.25 * estimate_s);
  return estimate_s + queued_before_s / (workers ? workers : 1);
}

// VGPU_HOST_GPU_COLD_WAIT: what a launch does when its kernel's card module is still being compiled.
enum class WaitMode { Never, Always, Auto };
inline WaitMode wait_mode(const char* v) {
  if (v && v[0] == '0' && !v[1]) return WaitMode::Never;
  if (v && std::string(v) == "auto") return WaitMode::Auto;
  return WaitMode::Always;   // (the default: measured no slower than the other two, and the only one whose answers do not depend on the driver's cache; docs/cold-r28.md)
}
// Auto: the launch waits when the card holds memory the simulator would first have to pull back, or when the simulator's own time for the launch
// (a lower bound from its code and grid) is not under what is left of the compile. Else the simulator runs it and the compile goes on beside it.
inline bool wait_pays(WaitMode m, double sim_s, bool card_holds, double compile_left_s) {
  if (m != WaitMode::Auto) return m == WaitMode::Always;
  return card_holds || sim_s >= compile_left_s;
}

// The workers. `load` gives a text to the driver (0: loaded, *module set); `enter` runs once on each worker before its first load (the context made
// current, the driver's C library set up on the thread). Workers start when work arrives, at most `threads` of them, and are detached: they hold the
// shared state, so the Compiler may be destroyed, and the process may end, while one runs. finish() is for the end of the process.
class Compiler {
 public:
  using Load = std::function<int(const std::string& text, void** module)>;
  Compiler(unsigned threads, Load load, std::function<void()> enter, bool keep_quiet = false) : sh_(std::make_shared<Shared>()), max_(threads ? threads : 1) {
    sh_->keep_quiet = keep_quiet;   // (round 39 part d, patch 0244)
    sh_->load = std::move(load);
    sh_->enter = std::move(enter);
  }
  ~Compiler() { finish(0); }

  std::shared_ptr<Job> submit(std::string text, double weight_s = 0) {
    auto job = std::make_shared<Job>();
    job->text = std::move(text);
    job->weight_s = weight_s;
    job->queued_at = std::chrono::steady_clock::now();
    bool spawn = false;
    {
      std::lock_guard<std::mutex> g(sh_->mu);
      if (sh_->stop) {
        job->state.store(Job::kDropped, std::memory_order_release);
        return job;
      }
      sh_->q.push_back(job);
      sh_->asked_at = job->queued_at;   // (round 36 part R6, patch 0181)
      sh_->pending.fetch_add(1, std::memory_order_relaxed);
      sh_->queued_s += weight_s;
      if (sh_->idle == 0 && sh_->threads < max_) {
        ++sh_->threads;
        spawn = true;
      }
    }
    if (spawn) std::thread([sh = sh_] { work(sh); }).detach();
    sh_->cv.notify_one();
    return job;
  }
  // (round 36 part R6, patch 0181, VGPU_HOST_GPU_CARDNEXT) A compile nobody has asked for yet: run when no other is queued, the lowest rank first, and not
  // counted in pending() or queued_s().
  std::shared_ptr<Job> submit_later(std::function<std::string()> make, int rank, std::function<void(void*)> warm = nullptr) {
    auto job = std::make_shared<Job>();
    job->make = std::move(make);
    job->warm = std::move(warm);
    job->later = true;
    job->queued_at = std::chrono::steady_clock::now();
    bool spawn = false;
    {
      std::lock_guard<std::mutex> g(sh_->mu);
      if (sh_->stop) {
        job->state.store(Job::kDropped, std::memory_order_release);
        return job;
      }
      sh_->guesses.emplace(rank, job);
      sh_->waiting.store(sh_->guesses.size(), std::memory_order_relaxed);
      if (sh_->idle == 0 && sh_->threads < max_) {
        ++sh_->threads;
        spawn = true;
      }
    }
    if (spawn) std::thread([sh = sh_] { work(sh); }).detach();
    sh_->cv.notify_one();
    return job;
  }
  // A launch of any kernel (no lock; a clock read, and only while guesses wait).
  void launched() {
    if (sh_->waiting.load(std::memory_order_relaxed)) sh_->launch_ns.store(now_ns(), std::memory_order_relaxed);
  }
  // The program launches a guess's kernel: from here on it is a compile like the others, in front of the guesses.
  void ask(const std::shared_ptr<Job>& job, double weight_s) {
    std::lock_guard<std::mutex> g(sh_->mu);
    if (!job->later) return;
    job->later = false;
    sh_->asked_at = std::chrono::steady_clock::now();
    job->weight_s = weight_s;
    if (job->state.load(std::memory_order_relaxed) == Job::kRunning) sh_->pending.fetch_add(1, std::memory_order_relaxed);
    for (auto it = sh_->guesses.begin(); it != sh_->guesses.end(); ++it)
      if (it->second == job) {
        sh_->guesses.erase(it);
        sh_->waiting.store(sh_->guesses.size(), std::memory_order_relaxed);
        sh_->q.push_back(job);
        sh_->pending.fetch_add(1, std::memory_order_relaxed);
        sh_->queued_s += weight_s;
        break;
      }
    sh_->cv.notify_all();   // (a worker may be sitting out kQuiet)
  }
  // Compiles queued or running now (no lock: asked at every launch).
  size_t pending() const { return sh_->pending.load(std::memory_order_relaxed); }
  // The expected seconds of the compiles no worker has taken yet (a job's own weight included while it is queued).
  double queued_s() const {
    std::lock_guard<std::mutex> g(sh_->mu);
    return sh_->queued_s;
  }
  // Blocks until `job` has ended (a verify run, which needs the card's answer for this launch).
  void wait(const std::shared_ptr<Job>& job) {
    std::unique_lock<std::mutex> lk(sh_->mu);
    sh_->done_cv.wait(lk, [&] { return job->state.load(std::memory_order_acquire) >= Job::kDone; });
  }
  // The end of the process: what is queued is dropped, and what a worker is compiling is waited for, at most `seconds` (the driver must not be torn
  // down under a compile). Returns the compiles still running when it gave up.
  unsigned finish(double seconds) {
    std::unique_lock<std::mutex> lk(sh_->mu);
    sh_->stop = true;
    for (const auto& j : sh_->q) {
      j->state.store(Job::kDropped, std::memory_order_release);
      sh_->pending.fetch_sub(1, std::memory_order_relaxed);
    }
    sh_->q.clear();
    for (const auto& [rank, j] : sh_->guesses) j->state.store(Job::kDropped, std::memory_order_release);   // (round 36 part R6, patch 0181)
    sh_->guesses.clear();
    sh_->queued_s = 0;
    sh_->cv.notify_all();
    sh_->done_cv.notify_all();
    if (seconds > 0) sh_->done_cv.wait_for(lk, std::chrono::duration<double>(seconds), [&] { return sh_->running == 0; });
    return sh_->running;
  }

 private:
  static constexpr std::chrono::milliseconds kQuiet{250};   // (round 36 part R6, patch 0181)
  // (round 39 part d, patch 0244) A load that took this long was compiled by the driver, not found in its cache (about 1 ms a kernel from the cache, 15 ms and up compiled).
  static constexpr double kCompiledS = 0.01;
  struct Shared {
    std::mutex mu;
    std::condition_variable cv, done_cv;
    std::deque<std::shared_ptr<Job>> q;
    std::multimap<int, std::shared_ptr<Job>> guesses;   // (round 36 part R6, patch 0181)
    std::chrono::steady_clock::time_point asked_at{};   // (the same: the last submit or ask)
    std::atomic<int64_t> launch_ns{0};                   // (the same: the last launch while guesses were waiting)
    std::atomic<size_t> waiting{0};
    std::atomic<size_t> pending{0};
    unsigned threads = 0, idle = 0, running = 0;
    double queued_s = 0;
    bool stop = false;
    bool keep_quiet = false;   // (round 39 part d, patch 0244: VGPU_HOST_GPU_CARDKEEP_QUIET)
    bool slow = false;         // (the same: the last load was a compile)
    Load load;
    std::function<void()> enter;
  };
  static void work(const std::shared_ptr<Shared>& sh) {
    if (sh->enter) sh->enter();
    for (;;) {
      std::shared_ptr<Job> job;
      {
        std::unique_lock<std::mutex> lk(sh->mu);
        ++sh->idle;
        // (round 36 part R6, patch 0181: a guess starts only when nothing was asked for and nothing launched in the last kQuiet: the driver compiles one
        // module at a time, a request's own kernels come one after the other, and a launch that met a load on the worker took 30 to 40 ms)
        while (!sh->stop && sh->q.empty()) {
          if (sh->guesses.empty()) {
            sh->cv.wait(lk);
            continue;
          }
          if (sh->guesses.begin()->first < 0 && !(sh->keep_quiet && sh->slow)) break;   // (round 38 part Z, patch 0235: a kernel the program used the last time waits for no quiet moment;
                                                                                        //  patch 0244: unless the driver has to compile it, which would hold the request's own kernels up)
          const auto from = std::max(sh->asked_at, std::chrono::steady_clock::time_point(std::chrono::nanoseconds(sh->launch_ns.load(std::memory_order_relaxed)))) + kQuiet;
          if (std::chrono::steady_clock::now() >= from) break;
          sh->cv.wait_until(lk, from);
        }
        --sh->idle;
        if (sh->q.empty() && sh->guesses.empty()) {
          --sh->threads;
          return;
        }
        if (!sh->q.empty()) {
          job = sh->q.front();
          sh->q.pop_front();
        } else {
          job = sh->guesses.begin()->second;
          sh->guesses.erase(sh->guesses.begin());
          sh->waiting.store(sh->guesses.size(), std::memory_order_relaxed);
        }
        ++sh->running;
        sh->queued_s = sh->q.empty() ? 0.0 : std::max(sh->queued_s - job->weight_s, 0.0);
        job->started_ns.store(now_ns(), std::memory_order_relaxed);
        job->state.store(Job::kRunning, std::memory_order_release);
      }
      const auto t0 = std::chrono::steady_clock::now();
      void* m = nullptr;
      if (job->make) job->text = job->make(), job->make = nullptr;   // (round 36 part R6, patch 0181)
      const int rc = sh->load(job->text, &m);
      if (job->warm && !rc) job->warm(m);
      const auto t1 = std::chrono::steady_clock::now();
      {
        std::lock_guard<std::mutex> g(sh->mu);
        job->module = m;
        job->rc = rc;
        job->compile_s = std::chrono::duration<double>(t1 - t0).count();
        job->ready_s = std::chrono::duration<double>(t1 - job->queued_at).count();
        sh->slow = job->compile_s >= kCompiledS;   // (round 39 part d, patch 0244)
        std::string().swap(job->text);
        --sh->running;
        job->state.store(rc ? Job::kFailed : Job::kDone, std::memory_order_release);
        if (!job->later) sh->pending.fetch_sub(1, std::memory_order_relaxed), sh->asked_at = std::chrono::steady_clock::now();   // (the next kernel of the request may be asked for now)
      }
      sh->done_cv.notify_all();
    }
  }
  std::shared_ptr<Shared> sh_;
  unsigned max_;
};

// What a launch is told (Runtime::Impl::r28cold_ready).
enum class Answer { NotMine, Ready, Wait, Failed };

// The launch's answer from its kernel's compile and the queue: a kernel that is not compiled waits in the simulator; a compiled one too while
// anything is still compiling and the hold is on (`must_wait` launches, a verify run's and a sampled one's, were made to wait before this is asked).
inline Answer answer(bool mine, int job_state, bool hold, size_t pending, bool must_wait) {
  if (mine && job_state == Job::kFailed) return Answer::Failed;
  if (mine && job_state != Job::kDone) return Answer::Wait;
  if (hold && pending != 0 && !must_wait) return Answer::Wait;
  return mine ? Answer::Ready : Answer::NotMine;
}

}  // namespace vgpu::hostgpu::r28cold
