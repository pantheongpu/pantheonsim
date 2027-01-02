// Round 38 part C (patch 0219, docs/prefill-r38.md): the two costs of a steady prompt under Ollama. Two switches, on when not set (r28_env).
//
// VGPU_HOST_GPU_GRAPHSEG. A graph with one node the card graphs of patch 0062 do not take (ggml's cublasSgemm, captured as a closure of the library's shim)
// ran node by node, every node of it, and its device-to-device copies went through the simulator's memory. With the switch the replay keeps its order and is
// cut at those nodes: each run of kernel and copy nodes between two of them is offered to the card as a card graph of its own (learned, kept, given new
// values as a whole graph is), and the nodes in between run as before. A segment's card graph is kept under a name made from the exec and the segment's
// place (segment_key), never a pointer that is followed. A new exec takes the card graphs of the segments of an exec the program has destroyed, never of a
// live one: the layers of a model are the same kernels, so segments would otherwise take each other's card graph at every replay.
//
// VGPU_HOST_GPU_HOSTREG. cudaHostRegister pins the pages on a card, so they exist when the copy into them starts. Here it only noted the range, and the first
// copy into a fresh buffer met one page fault every 4 KiB (llama-server's save of a recurrent state: 63 MiB, 39 ms against 8 ms into pages that exist).
// With the switch the pages are made at the registration, in huge pages where the kernel has them (no byte of the buffer changes), and a copy
// from card memory into a registered buffer is the card's own (patch 0083's read_direct, for every buffer with VGPU_HOST_GPU_PREFILL120=1) instead of a pull
// into the simulator's memory and a copy from there.
//
// No driver, no card in this header: what is decided, unit tested (tests/unit/test_turbo_prefill_r38.cpp).
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <set>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#ifndef MADV_POPULATE_WRITE
#define MADV_POPULATE_WRITE 23
#endif
#ifndef MADV_COLLAPSE
#define MADV_COLLAPSE 25
#endif
#endif

namespace vgpu::hostgpu::r38pf {

// On when the text is exactly "1" (what r28_env gives for a switch of the default list that is not set).
inline bool switch_on(const char* v) { return v && v[0] == '1' && !v[1]; }

// ---- segments ----
// The card graphs kept while segments are on (0062 keeps 32 whole graphs; a 40-layer model with 39 library calls a pass has some 50 segments a pass).
constexpr size_t kMaxPlans = 1024;

// One run of nodes in the order the replay runs them: [first, last), given to the card as one card graph, or run node by node.
struct Segment {
  size_t first = 0, last = 0;
  bool card = false;
};
enum class Kind : uint8_t { Kernel, Copy, Other };   // what the card graph can hold (Kernel, Copy), and what runs between
// Cuts a replay. A run of one kernel is one launch either way and stays outside a card graph; a run with a copy goes to the card at any length (the
// node-by-node way of a copy is through the simulator's memory).
inline std::vector<Segment> cut(const std::vector<Kind>& kinds) {
  std::vector<Segment> out;
  for (size_t i = 0; i < kinds.size();) {
    size_t j = i;
    bool copy = false;
    const bool other = kinds[i] == Kind::Other;
    while (j < kinds.size() && (kinds[j] == Kind::Other) == other) copy |= kinds[j++] == Kind::Copy;
    out.push_back(Segment{i, j, !other && (copy || j - i >= 2)});
    i = j;
  }
  return out;
}
inline bool any_card(const std::vector<Segment>& s) {
  for (const Segment& g : s)
    if (g.card) return true;
  return false;
}

// The name a segment's card graph is kept under: the top 16 bits say that it is one (no user pointer on x86-64 or arm64 has them so), the rest is mixed from
// the exec and the place. Two names that meet cost a card graph made again, never a wrong one: a replay runs a card graph only when every node matches.
constexpr uint64_t kSegmentMark = 0xa538ull << 48;
inline const void* segment_key(const void* exec, size_t place) {
  uint64_t x = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(exec)) + 0x9e3779b97f4a7c15ull * (place + 1);
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  x ^= x >> 31;
  return reinterpret_cast<const void*>(static_cast<uintptr_t>(kSegmentMark | (x >> 16)));
}
inline bool is_segment(const void* key) { return (static_cast<uint64_t>(reinterpret_cast<uintptr_t>(key)) & (0xffffull << 48)) == kSegmentMark; }

// A segment that ran node by node gives a card graph when every kernel of it was a noted card launch; unlike a whole graph (r26g::learned_all) also with one
// kernel, or none, next to a copy.
inline bool segment_learned(size_t nodes, size_t copies, size_t notes, bool bad, bool plain) {
  return plain && !bad && copies <= nodes && notes == nodes - copies && (copies > 0 || nodes >= 2);
}

// The segments whose exec is gone: only their card graphs may go to another exec.
struct Orphans {
  std::set<const void*> keys;
  void add(const void* k) { keys.insert(k); }
  void live(const void* k) { if (!keys.empty()) keys.erase(k); }
  bool may_move(const void* k) const { return !is_segment(k) || keys.count(k) != 0; }
};

// ---- the registration ----
// The registered buffers, disjoint (cudaHostRegister refuses an overlap). The API lock held.
struct Ranges {
  std::map<uint64_t, uint64_t> by_start;   // first byte -> size
  void add(uint64_t p, uint64_t n) { by_start[p] = n; }
  void drop(uint64_t p) { by_start.erase(p); }
  bool holds(uint64_t p, uint64_t n) const {
    if (by_start.empty() || !n) return false;
    auto it = by_start.upper_bound(p);
    if (it == by_start.begin()) return false;
    --it;
    return p - it->first < it->second && n <= it->second - (p - it->first);
  }
};
constexpr size_t kMinRegister = 1u << 20;      // below: a few hundred faults, not worth a call
constexpr size_t kMaxRegister = 1024u << 20;   // above: a mapped model file, not a buffer a copy is about to fill
constexpr uint64_t kHuge = 2u << 20;
struct Span {
  uint64_t first = 0, last = 0;   // [first, last), empty when equal
  bool any() const { return last > first; }
};
// The whole pages of [p, p + n), and the whole 2 MiB pages of it.
inline Span inside(uint64_t p, uint64_t n, uint64_t unit) {
  const uint64_t lo = (p + unit - 1) / unit * unit, hi = (p + n) / unit * unit;
  return hi > lo ? Span{lo, hi} : Span{};
}
inline bool register_wanted(bool on, size_t n, bool read_only) { return on && !read_only && n >= kMinRegister && n <= kMaxRegister; }

// What the pages that are there already ask for: nothing (all of them are), huge pages put together (few are: what is there is copied), or plain pages only.
// Few, not none: llama-server writes a small header before each tensor of the state it saves, one page in every 1.1 MiB, and one page that is there keeps a
// fault from making the 2 MiB around it one huge page. MADV_COLLAPSE puts it together all the same (58 MiB: 4.5 ms against 20 ms in pages of 4 KiB).
enum class Make : uint8_t { Nothing, Huge, Plain };
inline Make what_to_make(size_t present, size_t pages, bool has_huge) {
  if (present >= pages) return Make::Nothing;
  return has_huge && present <= pages / 4 ? Make::Huge : Make::Plain;
}

// Makes the pages of [p, p + n) exist; what they hold does not change. The calls are advice: a kernel without them, or memory they do not fit, leaves
// everything as it was. True when the pages are there.
inline bool make_pages(void* p, size_t n) {
#if defined(__linux__)
  const uint64_t at = reinterpret_cast<uintptr_t>(p), page = static_cast<uint64_t>(sysconf(_SC_PAGESIZE));
  const Span pages = inside(at, n, page), huge = inside(at, n, kHuge);
  if (!pages.any()) return false;
  std::vector<unsigned char> in((pages.last - pages.first) / page);
  if (mincore(reinterpret_cast<void*>(pages.first), pages.last - pages.first, in.data())) return false;
  size_t present = 0;
  for (const unsigned char c : in) present += c & 1;
  const Make make = what_to_make(present, in.size(), huge.any());
  if (make == Make::Nothing) return true;
  if (make == Make::Huge) {
    (void)madvise(reinterpret_cast<void*>(huge.first), huge.last - huge.first, MADV_HUGEPAGE);
    (void)madvise(reinterpret_cast<void*>(huge.first), huge.last - huge.first, MADV_COLLAPSE);
  }
  return madvise(reinterpret_cast<void*>(pages.first), pages.last - pages.first, MADV_POPULATE_WRITE) == 0;
#else
  (void)p, (void)n;
  return false;
#endif
}

// ---- the runtime's calls (nvidia/src), answered by the host-GPU runtime (src/runtime/host_gpu_r38_prefill.inc) ----
bool segments_on();   // VGPU_HOST_GPU_GRAPHSEG
void replayed(size_t card, size_t by_node);   // one replay in segments: how many the card ran whole, how many ran node by node
void exec_gone(const void* exec, size_t segments);
void registered(void* p, size_t n, bool read_only);   // a cudaHostRegister that succeeded
void unregistered(void* p);

}  // namespace vgpu::hostgpu::r38pf
