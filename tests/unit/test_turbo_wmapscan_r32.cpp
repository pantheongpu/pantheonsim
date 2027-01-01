// Round 32 part D (patch 0120, docs/prefill2-r32.md): VGPU_HOST_GPU_WMAPSCAN (vgpu/host_gpu_r32_wmapscan.hpp). The marks found from the set cells are
// the marks wmap_written_chunks gives over every range, in the same order, on hand-made and random layouts (cell-aligned and not, chunks over two cells,
// ranges before the window, set cells between ranges, maps of every length mod 32). The switch: read through r28_env, on when not set since round 33
// part A (docs/wmapdef-r33.md), off with "0" or VGPU_HOST_GPU_DEFAULTS=0. No driver.
#include <algorithm>
#include <cstring>
#include <random>

#include "vgpu/host_gpu_r32_wmapscan.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

namespace {
constexpr uint64_t kCell = uint64_t{1} << kWmapShift;
constexpr uint64_t kBase = uint64_t{0x7000} << 32;
using Ranges = std::vector<std::pair<uint64_t, uint64_t>>;

bool same(const Ranges& r, const std::vector<uint8_t>& map, uint64_t first, uint64_t chunk = 64 * 1024) {
  std::vector<r32wm::Mark> got;
  const bool any = r32wm::marks_by_cell(r, kBase, map.data(), first, map.size(), chunk, got);
  bool want_any = false;
  for (uint8_t b : map) want_any = want_any || b;
  return any == want_any && got == r32wm::marks_by_range(r, kBase, map.data(), first, map.size(), chunk);
}

const char* g_v = nullptr;
const char* g_defaults = nullptr;
const char* fake(const char* n) {
  if (!std::strcmp(n, "VGPU_HOST_GPU_WMAPSCAN")) return g_v;
  if (!std::strcmp(n, "VGPU_HOST_GPU_DEFAULTS")) return g_defaults;
  return nullptr;
}
}  // namespace

// (round 33 part A) On when not set; "0" and "off" turn it off; DEFAULTS=0 (or "off") turns the unset switch off, and a set "1" still wins.
VTEST(switch_is_on_unless_turned_off) {
  g_v = nullptr, g_defaults = nullptr;
  VCHECK(r32wm::on(fake));
  g_v = "1";
  VCHECK(r32wm::on(fake));
  g_v = "0";
  VCHECK(!r32wm::on(fake));
  g_v = "off";
  VCHECK(!r32wm::on(fake));
  g_v = nullptr, g_defaults = "1";
  VCHECK(r32wm::on(fake));
  for (const char* d : {"0", "off"}) {
    g_defaults = d;
    g_v = nullptr;
    VCHECK(!r32wm::on(fake));
    g_v = "1";
    VCHECK(r32wm::on(fake));
    g_v = "0";
    VCHECK(!r32wm::on(fake));
  }
  g_v = nullptr, g_defaults = nullptr;
}

VTEST(hand_made_layout) {
  // a weight-like range of 64 cells, a range starting mid-cell (its chunks straddle two cells), a one-byte range, a gap, a range before the window
  const Ranges r = {{kBase - 4 * kCell, 8 * kCell}, {kBase + 8 * kCell, 64 * kCell}, {kBase + 72 * kCell + 100, 5 * kCell}, {kBase + 78 * kCell, 1},
                    {kBase + 90 * kCell, 3 * kCell}};
  std::vector<uint8_t> map(100, 0);
  VCHECK(same(r, map, 0));
  std::vector<r32wm::Mark> none;
  VCHECK(!r32wm::marks_by_cell(r, kBase, map.data(), 0, map.size(), 64 * 1024, none) && none.empty());
  for (uint64_t c : {2, 9, 40, 71, 72, 73, 77, 78, 85, 92, 99}) map[c] = 1;
  VCHECK(same(r, map, 0));
  std::vector<r32wm::Mark> got;
  VCHECK(r32wm::marks_by_cell(r, kBase, map.data(), 0, map.size(), 64 * 1024, got));
  // range 2 starts 100 bytes into cell 72: cell 72 names its chunk 0, cell 73 chunks 0 and 1 (chunk 0 once), cell 77 its last chunk 4; cells 2 (a range
  // before the window), 85 and 99 (no range) name nothing
  const std::vector<r32wm::Mark> want = {{1, 1}, {1, 32}, {1, 63}, {2, 0}, {2, 1}, {2, 4}, {3, 0}, {4, 2}};
  VCHECK(got == want);
  // a span that starts past cell 0 (the map's bytes are cells [first, first + count))
  const std::vector<uint8_t> part(map.begin() + 70, map.end());
  VCHECK(same(r, part, 70));
}

VTEST(random_layouts_match_wmap_written_chunks) {
  std::mt19937_64 g(32);
  for (int t = 0; t < 3000; ++t) {
    Ranges r;
    uint64_t at = kBase - (g() % 3) * kCell;
    const int n = 1 + static_cast<int>(g() % 12);
    for (int i = 0; i < n; ++i) {
      at += (g() % 4 == 0) ? (g() % (40 * kCell)) : (g() % 3) * 256;
      const uint64_t size = (g() % 5 == 0) ? 1 + g() % 4096 : 1 + g() % (70 * kCell);
      r.emplace_back(at, size);
      at += size;
    }
    const uint64_t end = std::max(r.back().first + r.back().second, kBase);   // (a layout wholly before the window: a short map)
    const uint64_t last = (end - kBase) / kCell + 3;
    const uint64_t first = g() % 3 == 0 ? g() % 8 : 0;
    std::vector<uint8_t> map(last > first ? last - first + g() % 40 : 1 + g() % 40, 0);
    const int density = static_cast<int>(g() % 4);
    for (auto& b : map) b = (density == 0) ? 0 : (g() % (density == 1 ? 200 : density == 2 ? 10 : 2) == 0) ? static_cast<uint8_t>(1 + g() % 255) : 0;
    VCHECK(same(r, map, first));
  }
}

VTEST_MAIN
