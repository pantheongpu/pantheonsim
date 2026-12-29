#pragma once
// The supported clock lists nvmlDeviceGetSupported*Clocks and nvidia-smi give, so that the two agree.
#include <algorithm>
#include <cstdint>
#include <vector>

#include "vgpu/profile.hpp"

namespace vgpu {

// The profile's memory clocks (`nvml.memory_clocks_mhz`, read from the card), else the one maximum.
inline std::vector<unsigned> memory_clock_list(const NvmlClass& n, unsigned mem_max) {
  if (!n.memory_clocks_mhz.empty()) return {n.memory_clocks_mhz.begin(), n.memory_clocks_mhz.end()};
  if (!mem_max) return {};
  return {mem_max};
}

// The graphics clocks listed at one memory clock, highest first; empty for a memory clock the GPU does not list.
// With a card's table: from the maximum in its step down to its list floor; the lowest memory clock has only the
// idle range, and the second lowest stops at its own maximum. Without: 15 MHz steps down to 210 MHz.
inline std::vector<unsigned> graphics_clock_list(const NvmlClass& n, unsigned sm_max, unsigned mem_max, unsigned mem) {
  std::vector<unsigned> out;
  if (!sm_max) return out;
  if (n.memory_clocks_mhz.empty() || !n.graphics_step_tenths_mhz) {
    if (mem != mem_max) return out;
    for (unsigned mhz = sm_max; mhz >= 210; mhz -= 15) out.push_back(mhz);
    if (out.empty()) out.push_back(sm_max);
    return out;
  }
  std::vector<unsigned> clocks(n.memory_clocks_mhz.begin(), n.memory_clocks_mhz.end());
  std::sort(clocks.begin(), clocks.end());
  if (std::find(clocks.begin(), clocks.end(), mem) == clocks.end()) return out;
  const unsigned long top10 = static_cast<unsigned long>(sm_max) * 10;
  for (unsigned long off = 0; off <= top10; off += n.graphics_step_tenths_mhz) {
    const unsigned mhz = static_cast<unsigned>((top10 - off) / 10);
    if (mhz < n.graphics_list_floor_mhz) break;
    if (mem == clocks[0] && n.idle_graphics_max_mhz && mhz > n.idle_graphics_max_mhz) continue;
    if (clocks.size() > 1 && mem == clocks[1] && n.low_memory_graphics_max_mhz && mhz > n.low_memory_graphics_max_mhz)
      continue;
    out.push_back(mhz);
  }
  return out;
}

}  // namespace vgpu
