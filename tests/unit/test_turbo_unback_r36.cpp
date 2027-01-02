// Round 36 part B7 (docs/unback-r36.md, patch 0194): VGPU_HOST_GPU_UNBACK (vgpu/host_gpu_r36_unback.hpp) without a card: the switch, how a range is cut into mappings, which
// mappings are dead, Backing::remove, and a program that allocates and frees for ever.
#include <map>
#include <string>

#include "vgpu/host_gpu_r36_unback.hpp"
#include "vgpu/host_gpu_track.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

namespace {
std::map<std::string, std::string> g_env;
const char* env(const char* n) {
  auto it = g_env.find(n);
  return it == g_env.end() ? nullptr : it->second.c_str();
}
constexpr uint64_t G = 2ull << 20, B = 1ull << 40;
}  // namespace

VTEST(unback_switch) {
  g_env.clear();
  VCHECK(r36ub::switch_with(env) == r28_default_on("VGPU_HOST_GPU_UNBACK"));
  g_env["VGPU_HOST_GPU_UNBACK"] = "1";
  VCHECK(r36ub::switch_with(env));
  for (const char* v : {"0", "", "10", "yes"}) {
    g_env["VGPU_HOST_GPU_UNBACK"] = v;
    VCHECK(!r36ub::switch_with(env));
  }
}

VTEST(unback_cuts) {
  VCHECK((r36ub::cuts(B, B + G, G) == r36ub::Spans{{B, B + G}}));
  VCHECK((r36ub::cuts(B, B + 5 * G, G) == r36ub::Spans{{B, B + 4 * G}, {B + 4 * G, B + 5 * G}}));
}

VTEST(unback_dead) {
  r36ub::Pieces p;
  p.add(B, B + 4 * G, 1), p.add(B + 4 * G, B + 5 * G, 2), p.add(B + 5 * G, B + 9 * G, 3);
  uint64_t bytes = 0;
  VCHECK(p.dead({{B, 5 * G}, {B + 5 * G, 4 * G}}, &bytes).empty() && bytes == 0);
  // the first allocation went; a small one lies in the granule it shared
  VCHECK((p.dead({{B + 5 * G, 4 * G}, {B + 4 * G + 512, 256}}, &bytes) == r36ub::Spans{{B, B + 4 * G}}) && bytes == 4 * G);
  VCHECK((p.dead({{B + 4 * G - 1, 1}}, &bytes) == r36ub::Spans{{B + 4 * G, B + 5 * G}, {B + 5 * G, B + 9 * G}}));   // (the last byte of the first piece)
  VCHECK(p.dead({}, &bytes).size() == 3 && bytes == 9 * G);
  VCHECK(p.at(B + 4 * G)->handle == 2 && p.at(B + 4 * G)->hi == B + 5 * G && !p.at(B + G));
  p.remove(B);
  VCHECK(p.dead({}, &bytes).size() == 2);
}

VTEST(unback_backing_remove) {
  Backing b;
  b.window_base = b.run_end = B;
  const auto yes = [](uint64_t, uint64_t) { return true; };
  VCHECK(b.ensure_range(B, B + 10 * G, G, yes) && b.sparse.size() == 1 && b.bytes() == 10 * G);
  b.remove(B + 2 * G, B + 4 * G);   // (from the middle: two entries)
  VCHECK(b.sparse.size() == 2 && b.bytes() == 8 * G);
  b.remove(B, B + 2 * G);           // (a whole one)
  VCHECK(b.sparse.size() == 1 && b.sparse.begin()->first == B + 4 * G && b.bytes() == 6 * G);
  b.remove(B + 4 * G, B + 5 * G), b.remove(B + 9 * G, B + 10 * G);   // (its two ends)
  VCHECK(b.sparse.size() == 1 && b.sparse[B + 5 * G] == B + 9 * G && b.bytes() == 4 * G);
  uint64_t asked = 0;
  VCHECK(b.ensure_range(B + 3 * G, B + 10 * G, G, [&](uint64_t l, uint64_t h) { asked += h - l; return true; }) && asked == 3 * G && b.bytes() == 7 * G);   // (what went is backed again, the rest is not)
}

VTEST(unback_loop_stays_flat) {   // the runtime's order: tidy once per layout, then back what is live
  Backing b;
  b.window_base = b.run_end = B;
  r36ub::Pieces p;
  uint64_t next = B, most = 0;
  std::vector<std::pair<uint64_t, uint64_t>> live;
  for (int i = 0; i < 2000; ++i) {
    const uint64_t size = (1 + i % 23) * 3000000ull + 512 * (i % 5);
    live.emplace_back(next, size);
    next += (size + 511) / 512 * 512;
    if (live.size() > 3) live.erase(live.begin());
    uint64_t bytes = 0;
    const r36ub::Spans dead = p.dead(live, &bytes);
    if (bytes >= r36ub::kSlack)
      for (const auto& [lo, hi] : dead) p.remove(lo), b.remove(lo, hi);
    for (const auto& [lo, n] : live)
      VCHECK(b.ensure_range(lo, lo + n, G, [&](uint64_t l, uint64_t h) {
        for (const auto& [x, y] : r36ub::cuts(l, h, G)) p.add(x, y, 1);
        return true;
      }));
    most = std::max(most, b.bytes());
    p.dead({}, &bytes);
    VCHECK(bytes == b.bytes());   // (the two books agree)
  }
  VCHECK(next - B > (60ull << 30) && most < r36ub::kSlack + 8 * 70000000ull);
}

// ---- round 37 part F (patch 0200): the shared block in the address space without memory of its own ----

VTEST(fill_switch) {
  g_env.clear();
  VCHECK(r36ub::fill_with(env));
  g_env["VGPU_HOST_GPU_UNBACK_FILL"] = "0";
  VCHECK(!r36ub::fill_with(env));
}

VTEST(fill_blocks_are_whole) {   // (the driver refuses a part of a block)
  const int want[] = {0, 1, 1, 2, 2, 2, 2, 3, 3};   // for 1 to 9 granules
  for (uint64_t g = 1; g <= 9; ++g) VCHECK(r36ub::fill_block(g * G, G) == want[g - 1]);
  VCHECK(r36ub::fill_block(1000 * G, G) == r36ub::kFills - 1);
}

VTEST(fill_holes) {
  const std::map<uint64_t, uint64_t> none, backed{{B + 2 * G, B + 4 * G}, {B + 8 * G, B + 9 * G}}, filled{{B + 4 * G, B + 5 * G}};
  VCHECK(r36ub::holes(B, B, G, none, none, {}).empty());
  VCHECK((r36ub::holes(B, B + 3 * G, G, none, none, {}) == r36ub::Spans{{B, B + 3 * G}}));
  VCHECK((r36ub::holes(B, B + 10 * G, G, backed, filled, {}) == r36ub::Spans{{B, B + 2 * G}, {B + 5 * G, B + 8 * G}, {B + 9 * G, B + 10 * G}}));
  // a live allocation takes every granule it touches, backed or not yet
  VCHECK((r36ub::holes(B, B + 10 * G, G, backed, filled, {{B + 6 * G + 512, G}, {B + 1, 1}}) == r36ub::Spans{{B + G, B + 2 * G}, {B + 5 * G, B + 6 * G}, {B + 9 * G, B + 10 * G}}));
  VCHECK((r36ub::holes(B + 3 * G, B + 9 * G, G, backed, none, {{B + 3 * G, 3 * G}, {B + 6 * G, 512}, {B + 6 * G + 512, 512}}) == r36ub::Spans{{B + 7 * G, B + 8 * G}}));
}

VTEST(fill_mappings) {
  r36ub::Fills f;
  f.add(B, B + 8 * G), f.add(B + 8 * G, B + 16 * G), f.add(B + 20 * G, B + 21 * G);
  VCHECK(f.size() == 3 && f.bytes() == 17 * G && f.covered().size() == 2);
  VCHECK((f.touching(B + 7 * G, B + 9 * G) == r36ub::Spans{{B, B + 8 * G}, {B + 8 * G, B + 16 * G}}));
  VCHECK(f.touching(B + 16 * G, B + 20 * G).empty() && f.touching(B + 20 * G, B + 40 * G).size() == 1);
  f.remove(B);
  f.remove(B + G);   // (no mapping begins there)
  VCHECK(f.size() == 2 && f.covered().begin()->first == B + 8 * G && f.bytes() == 9 * G);
  f.add(B, B + 8 * G), f.add(B + 16 * G, B + 20 * G);
  VCHECK(f.covered().size() == 1 && f.covered().begin()->second == B + 21 * G);
  f.remove(B + 8 * G);   // (from the middle)
  VCHECK(f.covered().size() == 2 && f.bytes() == 13 * G);
}

VTEST(fill_loop_leaves_no_hole) {   // the runtime's order: give back, back what is live, fill the rest; every granule below the highest address is one or the other, once
  Backing b;
  b.window_base = b.run_end = B;
  r36ub::Pieces p;
  r36ub::Fills f;
  uint64_t next = B, top = B;
  std::vector<std::pair<uint64_t, uint64_t>> live;
  for (int i = 0; i < 1500; ++i) {
    const uint64_t size = (1 + i % 19) * 2500000ull + 512 * (i % 5);
    live.emplace_back(next, size);
    next += (size + 511) / 512 * 512;
    if (i % 3 == 0) next += 7000000;   // (an allocation that came and went)
    if (live.size() > 3) live.erase(live.begin() + i % 2);
    top = std::max(top, live.back().first + live.back().second);
    uint64_t bytes = 0;
    const r36ub::Spans dead = p.dead(live, &bytes);
    if (bytes >= r36ub::kSlack)
      for (const auto& [lo, hi] : dead)
        if (!(hi >= top && hi - lo <= G)) p.remove(lo), b.remove(lo, hi);
    const auto fill = [&] {
      for (const auto& [lo, hi] : r36ub::holes(B, (top + G - 1) / G * G, G, b.sparse, f.covered(), live))
        for (uint64_t at = lo, n; at < hi; at += n) {
          n = G << r36ub::fill_block(hi - at, G);
          VCHECK(at + n <= hi);
          f.add(at, at + n);
        }
    };
    fill();
    for (const auto& [lo, n] : live)
      VCHECK(b.ensure_range(lo, lo + n, G, [&](uint64_t l, uint64_t h) {
        for (const auto& [x, y] : f.touching(l, h)) {   // (its first granule was the end of something given back)
          f.remove(x);
          if (x < l) f.add(x, l);
          if (h < y) f.add(h, y);
        }
        for (const auto& [x, y] : r36ub::cuts(l, h, G)) p.add(x, y, 1);
        return true;
      }));
    VCHECK(r36ub::holes(B, (top + G - 1) / G * G, G, b.sparse, f.covered(), {}).empty());
    VCHECK(b.bytes() + f.bytes() == (top + G - 1) / G * G - B);
  }
}

VTEST_MAIN
