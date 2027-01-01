// Round 32 part D (patch 0120, docs/prefill2-r32.md): VGPU_HOST_GPU_WMAPSCAN, the write map read from its set cells (on when not set since round 33
// part A, docs/wmapdef-r33.md: one of vgpu/host_gpu_r28_defaults.hpp's list; "0" or VGPU_HOST_GPU_DEFAULTS=0 gives round 17's read back).
//
// After a recorded launch (or at settle, for queued ones) Runtime::Impl::read_wmap copies the card's write map over every tracked allocation (one byte per
// 64 KiB of the window; about 80 K bytes with an 8B model's weights resident) and, for each span with a set byte, walks every allocation of the span
// through wmap_written_chunks, which visits each of its cells. Most cells are the weights', never written: docs/prefill-r31.md measured read_wmap at
// 100 of 277 ms of launch time in a 1767-token llama3.1:8b prefill on the RTX PRO 6000 (3,870 reads in the run, ~80 KiB each).
//
// With the switch (1), the copied bytes are scanned 32 at a time for set cells, and only the allocations a set cell covers are looked up (binary search
// in the sorted ranges read_wmap already builds); the bytes come back into pinned memory (made once, kWmapCells bytes). The marks are the same chunks, in the same order (allocation by allocation, ascending), counted once
// each, as wmap_written_chunks gives over every range: wmap_marks_by_cell == wmap_marks_by_range (tests/unit/test_turbo_wmapscan_r32.cpp). A span
// with a set byte is cleared on the card as before. Read through r28_env (VGPU_HOST_GPU_DEFAULTS=0 turns it off). No driver here.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

#include "vgpu/host_gpu_ptxcard.hpp"
#include "vgpu/host_gpu_r28_defaults.hpp"

namespace vgpu::hostgpu::r32wm {

inline bool on_value(const char* v) { return v && *v && !(v[0] == '0' && !v[1]) && std::strcmp(v, "off") != 0; }
inline bool on(const char* (*get)(const char*)) { return on_value(r28_env_with("VGPU_HOST_GPU_WMAPSCAN", get)); }
inline bool on() { return on_value(r28_env("VGPU_HOST_GPU_WMAPSCAN")); }

// A chunk the map names: `range` the index in `ranges`, `chunk` counted from that range's base.
struct Mark {
  uint32_t range;
  uint64_t chunk;
  bool operator==(const Mark& o) const { return range == o.range && chunk == o.chunk; }
  bool operator<(const Mark& o) const { return range != o.range ? range < o.range : chunk < o.chunk; }
};

// The reference: wmap_written_chunks for every range, in range order (what read_wmap's loop marks for one span).
inline std::vector<Mark> marks_by_range(const std::vector<std::pair<uint64_t, uint64_t>>& ranges, uint64_t va_base, const uint8_t* map, uint64_t first,
                                        uint64_t count, uint64_t chunk) {
  std::vector<Mark> out;
  for (size_t i = 0; i < ranges.size(); ++i)
    for (uint64_t k : wmap_written_chunks(ranges[i].first, ranges[i].second, va_base, map, first, count, chunk)) out.push_back({static_cast<uint32_t>(i), k});
  return out;
}

// The same marks from the set cells of map[0, count) (cells [first, first + count)). `ranges`: (base, size) sorted by base, not overlapping (the
// runtime's allocations). Returns whether any byte was set. `out` is cleared first.
inline bool marks_by_cell(const std::vector<std::pair<uint64_t, uint64_t>>& ranges, uint64_t va_base, const uint8_t* map, uint64_t first, uint64_t count,
                          uint64_t chunk, std::vector<Mark>& out) {
  out.clear();
  bool any = false;
  const uint64_t cell_bytes = uint64_t{1} << kWmapShift;
  for (uint64_t i = 0; i < count;) {
    if (i + 32 <= count) {   // 32 clear cells at once (the weights' cells: almost all of them)
      uint64_t w[4];
      std::memcpy(w, map + i, 32);
      if (!(w[0] | w[1] | w[2] | w[3])) {
        i += 32;
        continue;
      }
    }
    if (!map[i]) {
      ++i;
      continue;
    }
    any = true;
    const uint64_t c = first + i++;
    const uint64_t cell_lo = va_base + c * cell_bytes, cell_hi = cell_lo + cell_bytes;
    // the last range starting at or below cell_lo, then every range starting inside the cell
    auto it = std::upper_bound(ranges.begin(), ranges.end(), cell_lo, [](uint64_t v, const std::pair<uint64_t, uint64_t>& r) { return v < r.first; });
    if (it != ranges.begin()) --it;
    for (; it != ranges.end() && it->first < cell_hi; ++it) {
      const uint64_t base = it->first, size = it->second;
      if (!size || base < va_base) continue;
      const uint64_t lo = (base - va_base) >> kWmapShift, hi = (base + size - 1 - va_base) >> kWmapShift;
      if (c < lo || c > hi) continue;
      const uint64_t a = std::max(cell_lo, base) - base, b = std::min(cell_hi, base + size) - 1 - base;
      for (uint64_t k = a / chunk; k <= b / chunk; ++k) out.push_back({static_cast<uint32_t>(it - ranges.begin()), k});
    }
  }
  // (a chunk over two cells is named by both: once each, as wmap_written_chunks gives it; and range by range, ascending, as read_wmap marks them)
  std::sort(out.begin(), out.end());
  out.erase(std::unique(out.begin(), out.end()), out.end());
  return any;
}

}  // namespace vgpu::hostgpu::r32wm
