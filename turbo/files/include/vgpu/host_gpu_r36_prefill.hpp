// Round 36 part K5 (patch 0175, docs/prefill-r36.md): what an Ollama prefill pays in this stack and not on the card.
//
// VGPU_HOST_GPU_PRINTQ: a launch or a card graph whose kernel can print is queued, not waited for. ggml's kernels reach vprintf on a path for GPUs they
// were not built for (NO_DEVICE_CODE), so 73% of a prefill's launches were waited for one by one, and after each wait the card's write map was copied
// back and scanned: 607 cuCtxSynchronize and 1,217 cuMemcpyDtoH (47 MiB) for llama3.1:8b's 835 launches a batch, where the native program waits 8 times.
// The driver prints a kernel's lines at the next synchronisation, on the card as here (settle: the program's synchronize, an access of the simulator's to
// memory the card holds, a launch in the simulator, the process's end), and the write map is read once, there, for every launch queued before it.
// This is the first half of VGPU_HOST_GPU_THIN (docs/thin-r29.md) without its second half (the program's copies done on the card), which moved kernels
// between the sides under the default router. THIN=1 still implies it. "1" on; read through r28_env. A verify run does not queue (as before).
//
// VGPU_HOST_GPU_FRONT: the first use of a kernel costs less in the simulator's front end; what it finds is the same. A program meets most of its kernels
// in its first requests, and a new prompt length brings new ones (llama3.1:8b, 183 tokens: 419 ms the first time, 94 ms the next), and all of that was
// the PTX parser and the register estimate, on the thread that launches. Three parts:
//  - the text parsed for one kernel of a big module starts with all the module's declarations, and those are mostly the bytes of printf strings; the
//    module's own load has parsed (and checked) them, a kernel's parse needs the names and sizes only: slim_declaration leaves a list of numbers out;
//  - the parser looks a function's registers up by hash and puts a bank's registers into the function's ordered tables side by side (src/ptx/parser.cpp);
//  - the register estimate solves the same liveness equations over basic blocks instead of over instructions, and counts as it goes (pressure()).
// "1" on; read through r28_env; turbo or not is not asked (the results are the same).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

#include "vgpu/host_gpu_r28_defaults.hpp"

namespace vgpu::hostgpu::r36pf {

inline bool printq_with(const char* (*get)(const char*)) {
  const char* v = r28_env_with("VGPU_HOST_GPU_PRINTQ", get);
  return v && v[0] == '1' && !v[1];
}
inline bool printq_on() {
  static const bool on = printq_with([](const char* n) -> const char* { return std::getenv(n); });
  return on;
}

inline bool front_with(const char* (*get)(const char*)) {
  const char* v = r28_env_with("VGPU_HOST_GPU_FRONT", get);
  return v && v[0] == '1' && !v[1];
}
inline bool front_on() {
  static const bool on = front_with([](const char* n) -> const char* { return std::getenv(n); });
  return on;
}

// Appends the declaration t[b, e) to `out`, without its initialiser when that is a braced list of plain numbers ("... x[3] = {1, 2, 3};" as "... x[3];",
// the line count kept). Anything else is copied as it is: a list that names a symbol (the parser follows those), a scalar, a string, a comment.
inline void slim_declaration(const std::string& t, size_t b, size_t e, std::string* out) {
  const size_t eq = t.find('=', b);
  const auto whole = [&] { out->append(t, b, e - b); };
  if (eq == std::string::npos || eq >= e || t[e - 1] != ';') return whole();
  for (size_t i = b; i < eq; ++i)
    if (t[i] == '/' || t[i] == '"' || t[i] == '{') return whole();
  size_t i = eq + 1, lines = 0;
  const auto space = [&] {
    while (i < e && (t[i] == ' ' || t[i] == '\t' || t[i] == '\r' || t[i] == '\n')) lines += t[i++] == '\n';
  };
  const auto alnum = [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); };
  space();
  if (i >= e || t[i] != '{') return whole();
  for (;;) {   // (one "number ," or "number }" a turn)
    ++i;
    space();
    if (i < e && t[i] == '-') ++i;
    if (i >= e || t[i] < '0' || t[i] > '9') return whole();
    while (i < e && alnum(t[i])) ++i;
    space();
    if (i < e && t[i] == ',') continue;
    if (i < e && t[i] == '}') break;
    return whole();
  }
  ++i;
  space();
  if (i != e - 1) return whole();
  out->append(t, b, eq - b);
  out->append(lines, '\n');
  out->push_back(';');
}

// The registers each instruction writes and reads, one after the other: instruction i's are ids[at[i], at[i + 1]). An id may be there twice.
struct RegLists {
  std::vector<uint32_t> at{0}, ids;
  void end() { at.push_back(static_cast<uint32_t>(ids.size())); }
};
struct Pressure {
  uint32_t live = 0, pred = 0;
};
// The most registers live at one instruction (on the way out of it, or written by it), ptx::analyze_registers' two numbers: `width` slots for each
// register and predicates counted apart. The least solution of
//     live_out[i] = the union of live_in over i's successors,    live_in[i] = uses[i] + (live_out[i] - defs[i])
// is unique, so solving it over blocks of straight-line code gives the live_out that sweeping every instruction gives; then one walk back through each
// block has every instruction's set in turn. succ(i, buf) writes i's successors and returns how many (at most `cap`).
template <class Succ>
Pressure pressure(size_t n, uint32_t regs, const RegLists& defs, const RegLists& uses, const std::vector<uint32_t>& width, const std::vector<uint32_t>& is_pred,
                  size_t cap, const Succ& succ) {
  std::vector<size_t> buf(cap);
  std::vector<uint8_t> first(n + 1, 0);
  first[0] = first[n] = 1;
  for (size_t i = 0; i < n; ++i) {
    const int k = succ(i, buf.data());
    if (k == 1 && buf[0] == i + 1) continue;
    first[i + 1] = 1;
    for (int j = 0; j < k; ++j) first[buf[j]] = 1;
  }
  std::vector<size_t> start;
  std::vector<uint32_t> block(n);
  for (size_t i = 0; i < n; ++i) {
    if (first[i]) start.push_back(i);
    block[i] = static_cast<uint32_t>(start.size() - 1);
  }
  const size_t nb = start.size(), words = (static_cast<size_t>(regs) + 63) / 64;
  start.push_back(n);
  std::vector<uint64_t> gen(nb * words, 0), kill(nb * words, 0), in(nb * words, 0), out(nb * words, 0);
  const auto bit = [](uint32_t id) { return uint64_t{1} << (id & 63); };
  std::vector<uint32_t> to, to_at{0};   // (each block's successor blocks)
  for (size_t b = 0; b < nb; ++b) {
    uint64_t *g = &gen[b * words], *k = &kill[b * words];
    for (size_t i = start[b + 1]; i-- > start[b];) {
      for (uint32_t x = defs.at[i]; x < defs.at[i + 1]; ++x) g[defs.ids[x] >> 6] &= ~bit(defs.ids[x]), k[defs.ids[x] >> 6] |= bit(defs.ids[x]);
      for (uint32_t x = uses.at[i]; x < uses.at[i + 1]; ++x) g[uses.ids[x] >> 6] |= bit(uses.ids[x]);
    }
    const int c = succ(start[b + 1] - 1, buf.data());
    for (int j = 0; j < c; ++j) to.push_back(block[buf[j]]);
    to_at.push_back(static_cast<uint32_t>(to.size()));
  }
  for (bool changed = true; changed;) {
    changed = false;
    for (size_t b = nb; b-- > 0;) {
      uint64_t *o = &out[b * words], *in_b = &in[b * words];
      for (uint32_t x = to_at[b]; x < to_at[b + 1]; ++x)
        for (size_t w = 0; w < words; ++w) o[w] |= in[to[x] * words + w];
      for (size_t w = 0; w < words; ++w) {
        const uint64_t v = gen[b * words + w] | (o[w] & ~kill[b * words + w]);
        if (v != in_b[w]) in_b[w] = v, changed = true;
      }
    }
  }
  Pressure peak;
  std::vector<uint64_t> cur(words);
  for (size_t b = 0; b < nb; ++b) {
    uint32_t live = 0, pred = 0;
    const auto put = [&](uint32_t id) {
      if (cur[id >> 6] & bit(id)) return;
      cur[id >> 6] |= bit(id);
      if (is_pred[id]) ++pred; else live += width[id];
    };
    const auto take = [&](uint32_t id) {
      if (!(cur[id >> 6] & bit(id))) return;
      cur[id >> 6] &= ~bit(id);
      if (is_pred[id]) --pred; else live -= width[id];
    };
    std::fill(cur.begin(), cur.end(), 0);
    for (size_t w = 0; w < words; ++w)
      for (uint64_t v = out[b * words + w]; v; v &= v - 1) put(static_cast<uint32_t>(w * 64 + static_cast<size_t>(__builtin_ctzll(v))));
    for (size_t i = start[b + 1]; i-- > start[b];) {
      for (uint32_t x = defs.at[i]; x < defs.at[i + 1]; ++x) put(defs.ids[x]);
      peak.live = std::max(peak.live, live), peak.pred = std::max(peak.pred, pred);
      for (uint32_t x = defs.at[i]; x < defs.at[i + 1]; ++x) take(defs.ids[x]);
      for (uint32_t x = uses.at[i]; x < uses.at[i + 1]; ++x) put(uses.ids[x]);
    }
  }
  return peak;
}

}  // namespace vgpu::hostgpu::r36pf
