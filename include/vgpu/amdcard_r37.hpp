// Round 37 part V (patch 0214, docs/amdfeat-r37.md): three additions to the AMD card path (amdcard_r30.hpp), each off unless set to "1", each acting only
// with VGPU_HOST_GPU_AMD=1 and never in a verify run (VGPU_HOST_GPU_AMD_VERIFY). They are read through r28_env and are in no defaults list.
//
// VGPU_HOST_GPU_AMD_ADMIT=1      launches the path refused: those of a program with pinned, registered or managed host memory (each buffer is registered with
//                                the card's HIP, and used only if the card sees it at the address the program has), and those of kernels that can print or
//                                assert (hidden_hostcall_buffer: the card's HIP serves its own).
// VGPU_HOST_GPU_AMD_RESIDENT=1   what a launch wrote stays on the card until the simulator or the program reads it, and copies and fills are made there.
//                                Either of the two also lets modules with private constants load on the card (private_constants, below).
// VGPU_HOST_GPU_AMD_QUEUE=1      with RESIDENT: a launch is queued on the card and not waited for.
//
// No card in this header (tests/unit/test_turbo_amdfeat_r37.cpp); the card side is amd/src/amdcard_r37_admit.inc and amdcard_r37_resident.inc.
//
// RESIDENT's chunk states. Every live allocation is cut in 64 KiB chunks (the simulator's own), and each chunk is in one of three:
//   Host   only the simulator's bytes are right (a new allocation; a chunk the host or the simulator may have written since the card last had it)
//   Both   the two sides hold the same bytes
//   Card   only the card's bytes are right
//              read by the host   written by the host        before a card launch   after it   card copy into it        card copy out of it
//   Host       Host               Host                       pushed: Both           Card       Card (part: pushed first)  pushed: Both
//   Both       Both               Host                       Both                   Card       Card                       Both
//   Card       pulled: Both       Host (part: pulled first)  Card                   Card       Card                       Card
// A launch does not say what it writes, so every chunk becomes Card after one. Before a launch of the simulator's every Card chunk is pulled, and every chunk
// is Host from then on. A freed allocation's chunks are forgotten; one made at its address again starts as Host, and reads zero until written.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "vgpu/amdcard_r33.hpp"

namespace vgpu::amdcard {

inline bool admit_on() {
  static const bool on = r33_switch("VGPU_HOST_GPU_AMD_ADMIT") && !switch_on(std::getenv("VGPU_HOST_GPU_AMD_VERIFY"));
  return on;
}
inline bool resident_on() {
  static const bool on = r33_switch("VGPU_HOST_GPU_AMD_RESIDENT") && !switch_on(std::getenv("VGPU_HOST_GPU_AMD_VERIFY"));
  return on;
}
inline bool queue_on() {
  static const bool on = resident_on() && r33_switch("VGPU_HOST_GPU_AMD_QUEUE");
  return on;
}

// The constants of a code object (a 64-bit little-endian ELF) that are its own: objects of local or hidden binding in a section nothing can write, such as the
// string literals `.str`. The simulator's parser lists them with the module's variables, but the card's loader exports no such name, and asking for one refused
// every kernel of the module (seen on MI350X, ROCm 7.2.4: any module with a string literal). Nothing writes them, so the card's copy is the program's. One in a
// section that can be written is not listed: the two sides could differ, and its module stays refused.
inline std::set<std::string> private_constants(const uint8_t* p, size_t n) {
  std::set<std::string> out;
  const auto get = [&](uint64_t at, size_t w) -> uint64_t {   // zero past the end
    uint64_t v = 0;
    if (at <= n && n - at >= w) std::memcpy(&v, p + at, w);
    return v;
  };
  if (n < 64 || std::memcmp(p, "\x7f" "ELF\x02\x01", 6)) return out;
  const uint64_t sh = get(0x28, 8), each = get(0x3A, 2), count = get(0x3C, 2);
  if (each < 64) return out;
  const auto sec = [&](uint64_t i, uint64_t field, size_t w) { return get(sh + i * each + field, w); };
  for (uint64_t i = 0; i < count; ++i) {
    if (sec(i, 4, 4) != 2 /* SHT_SYMTAB */) continue;
    const uint64_t at = sec(i, 0x18, 8), size = sec(i, 0x20, 8), link = sec(i, 0x28, 4);
    if (link >= count || at > n || size > n - at) continue;
    const uint64_t names = sec(link, 0x18, 8);
    for (uint64_t s = at; s + 24 <= at + size; s += 24) {
      const uint64_t info = get(s + 4, 1), vis = get(s + 5, 1) & 3, shndx = get(s + 6, 2), name = names + get(s, 4);
      if ((info & 15) != 1 /* STT_OBJECT */ || shndx == 0 || shndx >= count) continue;
      if ((info >> 4) != 0 /* STB_LOCAL */ && vis != 2 /* STV_HIDDEN */ && vis != 1 /* STV_INTERNAL */) continue;
      if (sec(shndx, 8, 8) & 1 /* SHF_WRITE */) continue;
      if (name >= n) continue;
      const void* end = std::memchr(p + name, 0, n - name);
      if (end && end != p + name) out.insert(std::string(reinterpret_cast<const char*>(p + name), static_cast<const char*>(end)));
    }
  }
  return out;
}

inline constexpr uint64_t kResChunk = 64 * 1024;   // = vgpu::kChunkSize

enum class At : uint8_t { Host, Both, Card };

// The chunks an access of [addr, addr + len) touches in the allocation at `base`; whether it covers the first and the last of them whole (the
// allocation's last chunk may be short: covered to the allocation's end is whole). any == false: it touches none.
struct ChunkSpan37 {
  uint64_t first = 0, last = 0;
  bool first_whole = false, last_whole = false, any = false;
};
inline ChunkSpan37 res_span(uint64_t base, uint64_t size, uint64_t addr, uint64_t len) {
  ChunkSpan37 s;
  if (!len || addr >= base + size) return s;
  const uint64_t lo = addr > base ? addr - base : 0;
  uint64_t left = len;
  if (addr < base) {
    if (len <= base - addr) return s;
    left = len - (base - addr);
  }
  const uint64_t hi = left > size - lo ? size : lo + left;   // (no overflow: a caller may ask for "all of it" with a huge length)
  s.any = true;
  s.first = lo / kResChunk, s.last = (hi - 1) / kResChunk;
  const auto whole = [&](uint64_t c) { return lo <= c * kResChunk && hi >= std::min(size, (c + 1) * kResChunk); };
  s.first_whole = whole(s.first), s.last_whole = whole(s.last);
  return s;
}

using ChunkRuns = std::vector<std::pair<uint64_t, uint64_t>>;   // (first chunk, count)

class ResChunks {
 public:
  ResChunks() = default;
  explicit ResChunks(uint64_t size) : size_(size), at_((size + kResChunk - 1) / kResChunk, At::Host), n_host_(at_.size()) {}
  uint64_t size() const { return size_; }
  uint64_t chunks() const { return at_.size(); }
  At at(uint64_t c) const { return at_[c]; }
  uint64_t host() const { return n_host_; }                      // chunks in Host
  uint64_t card() const { return n_card_; }                      // chunks in Card
  uint64_t card_valid() const { return at_.size() - n_host_; }   // what the memory manager's card_slot holds: above zero, every access asks the gate
  void set(uint64_t first, uint64_t last, At to) {
    for (uint64_t c = first; c <= last && c < at_.size(); ++c) {
      n_host_ -= at_[c] == At::Host, n_card_ -= at_[c] == At::Card;
      at_[c] = to;
      n_host_ += to == At::Host, n_card_ += to == At::Card;
    }
  }
  void set_all(At to) {
    std::fill(at_.begin(), at_.end(), to);
    n_host_ = to == At::Host ? at_.size() : 0, n_card_ = to == At::Card ? at_.size() : 0;
  }
  // The runs of chunks in state `s` within [first, last].
  ChunkRuns runs(At s, uint64_t first, uint64_t last) const {
    ChunkRuns out;
    for (uint64_t c = first; c <= last && c < at_.size(); ++c) {
      if (at_[c] != s) continue;
      if (!out.empty() && out.back().first + out.back().second == c) ++out.back().second;
      else out.push_back({c, 1});
    }
    return out;
  }
  ChunkRuns runs(At s) const { return at_.empty() ? ChunkRuns{} : runs(s, 0, at_.size() - 1); }
  // What must be copied before the access of `sp` (first the copy, then the state change: host_done / card_done).
  ChunkRuns before_host(const ChunkSpan37& sp, bool write) const {   // pulled
    return write ? edges(sp, At::Card) : runs(At::Card, sp.first, sp.last);
  }
  void host_done(const ChunkSpan37& sp, bool write) {
    if (write) set(sp.first, sp.last, At::Host);
    else
      for (const auto& [f, n] : runs(At::Card, sp.first, sp.last)) set(f, f + n - 1, At::Both);
  }
  ChunkRuns before_card(const ChunkSpan37& sp, bool write) const {   // pushed
    return write ? edges(sp, At::Host) : runs(At::Host, sp.first, sp.last);
  }
  void card_done(const ChunkSpan37& sp, bool write) {
    if (write) set(sp.first, sp.last, At::Card);
    else
      for (const auto& [f, n] : runs(At::Host, sp.first, sp.last)) set(f, f + n - 1, At::Both);
  }
  bool any(At s, const ChunkSpan37& sp) const {
    for (uint64_t c = sp.first; c <= sp.last && c < at_.size(); ++c)
      if (at_[c] == s) return true;
    return false;
  }

 private:
  // The chunks a write covers only in part (its two ends), where they are in state `s`.
  ChunkRuns edges(const ChunkSpan37& sp, At s) const {
    ChunkRuns out;
    if (!sp.first_whole && at_[sp.first] == s) out.push_back({sp.first, 1});
    if (sp.last != sp.first && !sp.last_whole && at_[sp.last] == s) out.push_back({sp.last, 1});
    return out;
  }
  uint64_t size_ = 0;
  std::vector<At> at_;
  uint64_t n_host_ = 0, n_card_ = 0;
};

// How a fill of `n` bytes at `at` with a pattern of `plen` bytes is made on the card: the element size of the hipMemset call (1, 2 or 4) and its value.
// width 0: not as one call (the pattern does not repeat a whole number of times at an aligned address).
struct CardFill {
  uint32_t width = 0, value = 0;
};
inline CardFill card_fill_of(uint64_t at, const uint8_t* pattern, uint32_t plen, uint64_t n) {
  CardFill f;
  if (!plen || !n) return f;
  if (std::all_of(pattern, pattern + plen, [&](uint8_t b) { return b == pattern[0]; })) return {1, pattern[0]};
  if ((plen != 2 && plen != 4) || at % plen || n % plen) return f;
  for (uint32_t i = 0; i < plen; ++i) f.value |= uint32_t{pattern[i]} << (8 * i);
  f.width = plen;
  return f;
}

}  // namespace vgpu::amdcard
