// Round 36 part R6 (patch 0181, docs/newlen-r36.md): what the first request at a new prompt length pays.
//
// VGPU_HOST_GPU_NEWLEN_STATS=1: a line per span of the launching thread's first-use work, as it ends:
//   r36nl_ev <span> <start s, CLOCK_MONOTONIC> <seconds> <thread> <depth> <kernel or ->
// Spans nest (depth); scripts/r36-w6-newlen/spans.py takes the children out and places each in its request. A span shorter than
// VGPU_HOST_GPU_NEWLEN_STATS_US microseconds (20) says nothing. Nothing else changes with it.
#pragma once

#include <fcntl.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "vgpu/host_gpu_r26_graph.hpp"
#include "vgpu/host_gpu_r28_defaults.hpp"

namespace vgpu::hostgpu::r36nl {

inline uint64_t now_ns() {
  return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
}
inline bool stats_on() {
  static const bool on = [] {
    const char* v = std::getenv("VGPU_HOST_GPU_NEWLEN_STATS");
    return v && v[0] == '1' && !v[1];
  }();
  return on;
}
inline uint64_t stats_min_ns() {
  static const uint64_t ns = [] {
    const char* v = std::getenv("VGPU_HOST_GPU_NEWLEN_STATS_US");
    return v && *v ? std::strtoull(v, nullptr, 10) * 1000 : uint64_t{20000};
  }();
  return ns;
}

class Span {
 public:
  explicit Span(const char* what, const std::string* name = nullptr) : what_(what), name_(name) {
    if (!stats_on()) return;
    ++depth();
    t0_ = now_ns();
  }
  ~Span() { end(); }
  void end() {
    if (!t0_) return;
    const uint64_t dt = now_ns() - t0_;
    const int d = depth()--;
    if (dt >= stats_min_ns())
      std::fprintf(stderr, "r36nl_ev %s %.6f %.6f %ld %d %.120s\n", what_, t0_ * 1e-9, dt * 1e-9, tid(), d, name_ ? name_->c_str() : "-");
    t0_ = 0;
  }
  Span(const Span&) = delete;
  Span& operator=(const Span&) = delete;

 private:
  static int& depth() {
    thread_local int d = 0;
    return d;
  }
  static long tid() {
    thread_local const long t = ::syscall(SYS_gettid);
    return t;
  }
  const char* what_;
  const std::string* name_;
  uint64_t t0_ = 0;
};

// ---- VGPU_HOST_GPU_PARSENEXT / VGPU_HOST_GPU_PARSEKEEP: a kernel's PTX parsed before the program asks for it ----------------------------------------
// ggml has one instance of mul_mat_q for each number of columns a tile may take, and which one runs follows the prompt's length: the first request at a new
// length parses kernels no request used before, 35 to 65 ms each. NEXT: when a kernel of a lazily parsed module is first used, the module's kernels
// whose names differ from its own in one integer template argument are parsed by 0122's workers (host_gpu_r33_parseahead.hpp, after everything else
// they have, at low priority). KEEP: the kernels the program used, by the digest of their module's fatbin, are kept in the route directory
// (<dir>/parse-<program>.r36); the next run loads and parses those modules and kernels on the workers from the moment the module is registered.
// Both are off unless "1" (r28_env), need turbo mode and VGPU_HOST_GPU_PARSEAHEAD (on by default), and change who parses, never what is parsed.
inline bool switch_text_on(const char* v) { return v && v[0] == '1' && !v[1]; }
inline bool next_on() {
  static const bool on = switch_text_on(vgpu::hostgpu::r28_env("VGPU_HOST_GPU_PARSENEXT"));
  return on;
}
inline bool keep_on() {
  static const bool on = switch_text_on(vgpu::hostgpu::r28_env("VGPU_HOST_GPU_PARSEKEEP"));
  return on;
}
inline constexpr size_t kMaxSiblings = 24;

// The names of `all` that differ from `name` in one integer template argument (Itanium: L<type letter><digits>E), the largest value first, then the
// nearest by ratio: a long prompt takes the widest tile, a short one the next.
inline std::vector<std::string> siblings(const std::string& name, const std::vector<std::string>& all) {
  std::vector<std::pair<double, const std::string*>> got;
  const auto digit = [](char c) { return c >= '0' && c <= '9'; };
  for (size_t i = 0; i + 3 < name.size(); ++i) {
    if (name[i] != 'L' || !std::strchr("ijlmxy", name[i + 1]) || !digit(name[i + 2])) continue;
    const size_t b = i + 2;
    size_t e = b;
    while (e < name.size() && digit(name[e])) ++e;
    if (e >= name.size() || name[e] != 'E' || e - b > 9) continue;
    const double own = std::strtod(name.substr(b, e - b).c_str(), nullptr);
    const size_t tail = name.size() - e;
    size_t top = got.size();
    double most = 0;
    const size_t first = got.size();
    for (const std::string& o : all) {
      if (o.size() <= b + tail || o.size() > b + tail + 9 || o.compare(0, b, name, 0, b) != 0 || o.compare(o.size() - tail, tail, name, e, tail) != 0) continue;
      const size_t oe = o.size() - tail;
      bool number = true;
      for (size_t k = b; k < oe; ++k) number = number && digit(o[k]);
      if (!number || o == name) continue;
      const double v = std::strtod(o.substr(b, oe - b).c_str(), nullptr);
      if (v > most) most = v, top = got.size();
      got.emplace_back(std::fabs(std::log((v + 1) / (own + 1))) + 1.0, &o);
    }
    if (top < got.size() && got.size() > first && most > own) got[top].first = 0;
    i = e;
  }
  std::stable_sort(got.begin(), got.end(), [](const auto& x, const auto& y) { return x.first < y.first; });
  std::vector<std::string> out;
  for (const auto& g : got)
    if (out.size() < kMaxSiblings && std::find(out.begin(), out.end(), *g.second) == out.end()) out.push_back(*g.second);
  return out;
}

// The record: "<16 hex digits of the fatbin's digest> <kernel>" a line, in the order of first use, appended as each is first used (a runner may be killed).
// Lines that are not that are skipped, and a name the module does not have asks for nothing, so a stale or torn file costs at most its own parse.
class Keep {
 public:
  static constexpr size_t kMax = 512;
  explicit Keep(std::string path) : path_(std::move(path)) {
    if (path_.empty()) return;
    if (FILE* f = std::fopen(path_.c_str(), "rb")) {
      char line[4096];
      while (n_ < kMax && std::fgets(line, sizeof line, f)) {
        char* end = nullptr;
        const uint64_t d = std::strtoull(line, &end, 16);
        const size_t len = std::strlen(line);
        if (end != line + 16 || *end != ' ' || len < 19 || line[len - 1] != '\n') continue;
        note(d, std::string(end + 1, line + len - 1));
      }
      std::fclose(f);
      for (const auto& [d, v] : by_) before_[d] = v.size();
    }
  }
  bool on() const { return !path_.empty(); }
  // The kernels of module `d`, in the order they were used.
  std::vector<std::string> names(uint64_t d) {
    std::lock_guard<std::mutex> g(mu_);
    const auto it = by_.find(d);
    return it == by_.end() ? std::vector<std::string>() : it->second;
  }
  // Only those an earlier run recorded (round 38 part Z, patch 0235): what this process itself has met so far says nothing about what comes next.
  std::vector<std::string> names_before(uint64_t d) {
    std::lock_guard<std::mutex> g(mu_);
    const auto it = before_.find(d);
    if (it == before_.end()) return {};
    const auto& v = by_[d];
    return {v.begin(), v.begin() + static_cast<std::ptrdiff_t>(it->second)};
  }
  void used(uint64_t d, const std::string& name) {
    if (path_.empty() || !d || name.find('\n') != std::string::npos || name.size() > 4000) return;
    std::lock_guard<std::mutex> g(mu_);
    if (n_ >= kMax || !note(d, name)) return;
    char head[24];
    std::snprintf(head, sizeof head, "%016llx ", static_cast<unsigned long long>(d));
    const std::string line = head + name + "\n";
    const int fd = ::open(path_.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
    if (fd < 0) return;
    if (::write(fd, line.data(), line.size()) != static_cast<ssize_t>(line.size())) n_ = kMax;   // (a full disk: no more)
    ::close(fd);
  }
 private:
  bool note(uint64_t d, const std::string& name) {
    auto& v = by_[d];
    if (std::find(v.begin(), v.end(), name) != v.end()) return false;
    v.push_back(name);
    ++n_;
    return true;
  }
  std::string path_;
  std::mutex mu_;
  std::unordered_map<uint64_t, std::vector<std::string>> by_;
  std::unordered_map<uint64_t, size_t> before_;   // (how many of them were in the file)
  size_t n_ = 0;
};
// The process's (host_gpu_r36_newlen_rt.inc, in the library): <route dir>/parse-<program key>.r36, or nothing (VGPU_HOST_GPU_ROUTE_DIR=off, or a program
// that is not in turbo mode).
Keep& keep();
Keep& card_keep();   // (round 38 part Z, patch 0235: <route dir>/card-<program key>.r36, the kernels that were launched on the card; the same format)
void ahead_summary();
struct AheadStats {
  std::atomic<uint64_t> siblings{0}, kept{0}, prepared{0}, prepared_taken{0}, prepared_waited{0}, prepared_late{0}, prepared_failed{0};
};
inline AheadStats& ahead_stats() {
  static AheadStats s;
  return s;
}

// A registered fatbin's module made ready on a worker (T: Device::PreparedModule). The launching thread takes it once: waits when it is being made, and
// makes its own when no worker has begun.
template <class T>
class Prep {
 public:
  bool begin() {
    std::lock_guard<std::mutex> g(mu_);
    if (state_ != 0) return false;
    state_ = 1;
    return true;
  }
  void done(std::shared_ptr<T> p) {
    {
      std::lock_guard<std::mutex> g(mu_);
      out_ = std::move(p);
      state_ = 2;
    }
    cv_.notify_all();
  }
  std::shared_ptr<T> take() {
    std::unique_lock<std::mutex> g(mu_);
    AheadStats& st = ahead_stats();
    if (state_ == 0) ++st.prepared_late;
    if (state_ == 1) {
      ++st.prepared_waited;
      cv_.wait(g, [&] { return state_ != 1; });
    }
    state_ = 3;
    if (out_) ++st.prepared_taken;
    return std::move(out_);
  }

 private:
  std::mutex mu_;
  std::condition_variable cv_;
  int state_ = 0;   // 0 queued, 1 being made, 2 made (null: it could not be), 3 taken
  std::shared_ptr<T> out_;
};

// ---- VGPU_HOST_GPU_GRAPHFIRST: a graph's first replay as one card graph (src/runtime/host_gpu_r36_newlen_members.inc) --------------------------------
// Off unless the text is exactly "1" (read through r28_env).
inline bool switch_on(const char* v) { return switch_text_on(v); }

// Why a new graph's first replay runs node by node (None: it does not).
enum class Refusal : uint8_t {
  None = 0,
  Unknown,   // a kernel the card has not run yet (or not queued, or with mapped host memory)
  Copy,      // copy nodes the card graph cannot hold
  Args,      // another number of arguments, or an argument of another size, than the kernel was launched with
  Block,     // a block shape the kernel was not launched with (its registers were checked for those)
  Shared,    // more dynamic shared memory than it was launched with
  Empty,     // a grid or block with a zero dimension
  HostArg,   // an argument that points into mapped host memory
  Fused,     // a ggml fused kernel whose output lies on its input: it runs on a copy (patch 0076), which its launch makes
  Fit,       // the launch does not fit the card
  kCount
};
inline const char* refusal_name(Refusal r) {
  static const char* const n[] = {"none", "unknown", "copy", "args", "block", "shared", "empty", "host_arg", "fused", "fit"};
  return n[static_cast<size_t>(r)];
}
// What can be said of a kernel node from the kernel's earlier launches on the card alone.
inline Refusal node_fits(const std::vector<uint32_t>& sizes, const std::vector<std::array<uint32_t, 3>>& blocks, uint32_t shared, const r26g::NodeView& v) {
  const size_t n = v.args ? v.args->size() : 0;
  if (!v.args || n != sizes.size()) return Refusal::Args;
  for (size_t i = 0; i < n; ++i)
    if ((*v.args)[i].size() != sizes[i]) return Refusal::Args;
  for (int d = 0; d < 3; ++d)
    if (!v.grid[d] || !v.block[d]) return Refusal::Empty;
  bool known = false;
  for (const auto& b : blocks) known = known || (b[0] == v.block[0] && b[1] == v.block[1] && b[2] == v.block[2]);
  if (!known) return Refusal::Block;
  return v.shared <= shared ? Refusal::None : Refusal::Shared;
}

}  // namespace vgpu::hostgpu::r36nl
