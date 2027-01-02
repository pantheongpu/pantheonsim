// Round 38 part Z (patch 0235, docs/firstreq-r38.md): a program's first use of its kernels, and the records it leaves for its next run.
//
// VGPU_HOST_GPU_CARDKEEP (=1; off when not set: with it the router can end its card trial early and keep a program on the slower policy, docs/firstreq-r39.md;
// with VGPU_HOST_GPU_COLD): two parts of a kernel's first launch that were left on the
// launching thread when patch 0181 moved the parse away:
//   - patch 0074's worker, which rewrites a module's card text ahead, also makes the cut of that text (Cut: where each kernel begins and ends, 0.5 ms a
//     MiB); 0075 takes the two together, so the cut is always of the very text it is used on;
//   - when a module is first used, the kernels of it that an earlier run launched on the card (r36nl::card_keep, a record in the form of PARSEKEEP's) are given to
//     0075's compile worker behind whatever a launch waits for. PARSEKEEP's own record would not do: it also names kernels only the simulator ran, and the
//     driver's compile of those (0.6 to 0.7 s each on granite3.1-moe:1b) held up launches until the router gave its card trial up.
// What the card is given is the same text either way.
//
// VGPU_HOST_GPU_WARMAPPEND (on when not set): a new product shape is added to the library warm records (.warm, .tf32) as a line at the end. Before, the whole file
// was written again for every new shape, and a growing KV cache makes one each token.
//
// No driver and no engine state here (tests/unit/test_turbo_firstreq_r38.cpp).
#pragma once

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <string>
#include <vector>

#include "vgpu/host_gpu_r28_cold.hpp"
#include "vgpu/host_gpu_r28_defaults.hpp"

namespace vgpu::hostgpu::r38fr {

inline bool on_value(const char* v) { return v && *v && !(v[0] == '0' && !v[1]) && std::string(v) != "off"; }
inline bool cardkeep_on() {
  static const bool on = on_value(r28_env("VGPU_HOST_GPU_CARDKEEP"));
  return on;
}
inline bool append_on() {
  static const bool on = on_value(r28_env("VGPU_HOST_GPU_WARMAPPEND"));
  return on;
}

// (round 39 part d, patch 0255, docs/firstreq-r39.md, VGPU_HOST_GPU_CARDKEEP_SETTLED, off when not set) Whether the recorded kernels are compiled ahead in this run. Not
// in the router's first priced run on the card (`first_card_run`: r38sb::first_loads): the driver's cache has none of that run's texts, so it really compiles
// them, one module at a time, and every other driver call of the program waits behind it. The router books only the waits for a kernel as one-time cost, so that run
// looked slow and its trial could be ended. A later run reads them from the cache.
inline bool kept_ahead(bool settled_only, bool first_card_run) { return !(settled_only && first_card_run); }

// r28cold::list_functions of a text, made by the worker that made the text.
struct Cut {
  bool made = false, ok = false;
  std::vector<r28cold::PtxFn> fns;
  r28cold::ModuleFacts facts;
};
inline Cut cut_of(const std::string& text) {
  Cut c;
  c.made = true;
  c.ok = r28cold::list_functions(text, &c.fns, &c.facts);
  return c;
}

// The record's kernels of a module, in the record's order, that its card text has and nobody has asked for yet, at most `left` bytes of definitions (`left` is lowered).
template <class Asked>
std::vector<std::pair<std::string, size_t>> kept_kernels(const std::vector<std::string>& names, const std::vector<r28cold::PtxFn>& fns, const Asked& asked, size_t* left) {
  std::vector<std::pair<std::string, size_t>> out;
  for (const std::string& n : names)
    for (const r28cold::PtxFn& f : fns)
      if (f.entry && f.name == n) {
        const size_t bytes = f.end - f.begin;
        if (bytes <= *left && !asked(n)) *left -= bytes, out.emplace_back(n, bytes);
        break;
      }
  return out;
}

// Adds `line` (no newline) to the end of the file, made if it is missing, with one write: a process that dies loses nothing already added, and two that add at once do not mix
// their lines. A file that ends inside a line (a write cut short) has that line closed with a word no record's line ends in, so that it is refused whole and
// the new line stands alone. False: nothing, or only a part, was written.
inline bool append_line(const std::string& path, const std::string& line) {
  const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
  if (fd < 0) return false;
  char last = '\n';
  for (int i = 0; i < 4; ++i) {   // (another process's write is seen in parts while it runs: a line is torn when it stays so)
    if (i) ::usleep(300);
    struct stat st {};
    if (::fstat(fd, &st) != 0 || st.st_size == 0 || ::pread(fd, &last, 1, st.st_size - 1) != 1) last = '\n';
    if (last == '\n') break;
  }
  const std::string text = (last == '\n' ? std::string() : std::string(" torn\n")) + line + "\n";
  const ssize_t n = ::write(fd, text.data(), text.size());
  ::close(fd);
  return n == static_cast<ssize_t>(text.size());
}
// A record's line as fgets gives it: false for one without its newline (a line cut short: its last number may read as another), the newline taken off otherwise.
inline bool whole_line(std::string* s) {
  if (s->empty() || s->back() != '\n') return false;
  while (!s->empty() && (s->back() == '\n' || s->back() == '\r')) s->pop_back();
  return true;
}
// Lines a reader refused before the file is written again whole, without them.
inline constexpr size_t kMaxBad = 64;

}  // namespace vgpu::hostgpu::r38fr
