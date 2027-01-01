// Round 36 part S (patch 0154, docs/keepwalk-r36.md): VGPU_HOST_GPU_KEEPHUGE, the write watch's marks without splitting huge pages.
//
// The keep walk (settle_keeps_for_launch) asks the kernel which pages of the memory the card keeps were written. The heap's arenas are asked for as huge
// pages, and the kernel answers for a huge page with one look at one entry; but UFFDIO_WRITEPROTECT on a part of a huge page splits it into 512 small
// ones for good. A run of kept chunks (64 KiB each) seldom ends on a 2 MiB border, so marking a model's weights left them mapped page by page: 14.9
// million entries a walk for Qwen4's 57 GB (31 ms, 21 s of a cold run). Measured (scripts/r36-keepwalk/walkbench.cpp, 8 GiB): 0.2 ms a walk when the
// blocks were marked whole, 14-15 ms when in parts.
//
// With KEEPHUGE on, a run's first and last block (a block: 2 MiB, aligned), when the run covers it in part, is looked at before it is marked:
//   * one huge page, marked already (a neighbour's run marked it whole, and nothing in it was written since: a write would have split it): nothing is
//     done, the run's pages are marked;
//   * one huge page, not marked, and no other chunk of it was ever marked: the whole page is marked;
//   * anything else: the run's own part is marked, as before.
// What is known of a chunk does not change. A mark on a chunk that is not kept costs one resolved fault for each page of it written later, once (that
// write splits the page, and the block is marked in parts from then on). A chunk marked before in a huge page that reads as written would lose that
// record if the page were marked again whole: that is what the second rule's condition is for.
// "1" on; read through r28_env. No driver here: tests/unit/test_turbo_keephuge_r36.cpp (the rules, and the real kernel where it has the watch).
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <unordered_map>

#include "vgpu/host_gpu_r28_defaults.hpp"

namespace vgpu::hostgpu::r36kh {

inline bool on_with(const char* (*get)(const char*)) {
  const char* v = r28_env_with("VGPU_HOST_GPU_KEEPHUGE", get);
  return v && v[0] == '1' && !v[1];
}
inline bool on() {
  static const bool is = on_with([](const char* n) -> const char* { return std::getenv(n); });
  return is;
}

inline constexpr uint64_t kBlock = 2ull << 20, kChunk = 64ull << 10;
inline constexpr uint64_t kPageHuge = 1ull << 6;   // PAGE_IS_HUGE (linux/fs.h, PAGEMAP_SCAN)

enum class Page : uint8_t { Small, HugeMarked, HugeOpen };   // Small: not one huge page (or not known)

struct Marks {
  std::unordered_map<uint64_t, uint32_t> armed;   // block -> its chunks that were ever marked for a keep (since the block was last marked whole)
  uint64_t whole = 0, already = 0, parts = 0;

  static uint32_t bits(uint64_t block, uint64_t lo, uint64_t hi) {   // the chunks [lo, hi) touches
    const uint64_t a = (lo - block) / kChunk, b = (hi - block + kChunk - 1) / kChunk;
    return static_cast<uint32_t>(((b >= 32 ? 0ull : 1ull << b) - (1ull << a)) & 0xffffffffull);
  }

  // Marks [lo, hi). `covered(lo, hi)`: the watch covers the range; `look(block)` -> Page; `protect(lo, len)` marks. False: something was refused.
  template <class Covered, class Look, class Protect>
  bool mark(uint64_t lo, uint64_t hi, Covered&& covered, Look&& look, Protect&& protect) {
    uint64_t from = lo;   // [from, at) is still to be marked as it is
    const auto edge = [&](uint64_t a, uint64_t b) {   // a part of one block: true when it needs no mark of its own any more
      const uint64_t block = a & ~(kBlock - 1);
      uint32_t& m = armed[block];
      const uint32_t mine = bits(block, a, b);
      const Page p = covered(block, block + kBlock) ? look(block) : Page::Small;
      if (p == Page::HugeMarked) {
        m |= mine;
        ++already;
        return 1;
      }
      if (p == Page::HugeOpen && !(m & ~mine)) {
        if (!protect(block, kBlock)) return -1;
        m = mine;
        ++whole;
        return 1;
      }
      m |= mine;
      ++parts;
      return 0;
    };
    uint64_t end = hi;
    if (const uint64_t next = (lo & ~(kBlock - 1)) + kBlock; (lo & (kBlock - 1)) || hi < next) {
      const int r = edge(lo, std::min(hi, next));
      if (r < 0) return false;
      if (r > 0) from = std::min(hi, next);
    }
    if (const uint64_t last = hi & ~(kBlock - 1); last != hi && last > (lo & ~(kBlock - 1))) {
      const int r = edge(last, hi);
      if (r < 0) return false;
      if (r > 0) end = last;
    }
    for (uint64_t b = (lo + kBlock - 1) & ~(kBlock - 1); b + kBlock <= hi; b += kBlock) armed[b] = ~0u;
    return from >= end || protect(from, end - from);
  }
};

}  // namespace vgpu::hostgpu::r36kh
