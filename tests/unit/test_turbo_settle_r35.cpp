// Round 35 part B (patch 0146, docs/qwen4b-r35.md): VGPU_HOST_GPU_SETTLESCAN's keep walk and VGPU_HOST_GPU_SIMFLOOR's bound
// (vgpu/host_gpu_r35_settle.hpp). The walk is checked against keep_settle's rule (a kept chunk lapses when its host pointer changed or a page of
// it changed; a chunk with no memory of its own stays) on keeps laid out as the simulator's heap lays them out (2 MiB blocks handed out in another
// order than the chunks), with a fake watch, including a span the kernel does not answer and a run that cannot be scanned at all; then
// scan_changed against the real kernel when this machine has the write watch (WriteWatch::available). No driver, no card.
#include <sys/mman.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "vgpu/host_gpu_r35_settle.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

namespace {
std::map<std::string, std::string> g_env;
const char* env(const char* n) {
  const auto it = g_env.find(n);
  return it == g_env.end() ? nullptr : it->second.c_str();
}

constexpr uint64_t kChunk = 64 * 1024, kPage = 4096, kBlockBytes = 2ull << 20;

// The watch: registered ranges, changed pages, spans it refuses to answer whole (scan_changed false) and runs it cannot scan at all.
struct FakeWatch {
  std::map<uint64_t, uint64_t> reg;   // [lo, hi)
  std::vector<std::pair<uint64_t, uint64_t>> changed;   // [lo, hi), sorted, page aligned
  uint64_t refuse_span_containing = 0, refuse_run_at = 0;
  uint64_t span_calls = 0, run_calls = 0;
  bool covers(uint64_t lo, uint64_t hi) const {
    auto it = reg.upper_bound(lo);
    return it != reg.begin() && std::prev(it)->second >= hi;
  }
  template <class F>
  void report(uint64_t lo, uint64_t hi, F& f) const {
    for (const auto& [a, b] : changed)
      if (a < hi && b > lo) f(std::max(a, lo), std::min(b, hi));
  }
  template <class F>
  bool scan_changed(uint64_t lo, uint64_t hi, F&& f) {
    ++span_calls;
    if (refuse_span_containing && lo <= refuse_span_containing && refuse_span_containing < hi) return false;
    report(lo, hi, f);
    return true;
  }
  template <class F>
  bool scan(const void* p, uint64_t len, F&& f) {
    ++run_calls;
    const uint64_t lo = reinterpret_cast<uintptr_t>(p);
    if (refuse_run_at && lo <= refuse_run_at && refuse_run_at < lo + len) return false;
    report(lo, lo + len, f);
    return true;
  }
};

// One kept range: `chunks` chunks, the host pointer of each (fake addresses: 2 MiB blocks, shuffled), all kept.
struct Range {
  Keep k;
  std::vector<const uint8_t*> now;
};

Range make_range(uint64_t chunks, std::vector<uint64_t>& blocks, size_t& next_block) {
  Range r;
  r.k.shape(chunks * kChunk, nullptr, kChunk);
  const uint64_t per_block = kBlockBytes / kChunk;
  for (uint64_t c = 0; c < chunks; ++c) {
    if (c % per_block == 0) ++next_block;
    const uint64_t addr = blocks[next_block - 1] + (c % per_block) * kChunk;
    r.now.push_back(reinterpret_cast<const uint8_t*>(addr));
    r.k.state[c] = Keep::kKept;
    r.k.ptr[c] = r.now.back();
    ++r.k.kept;
  }
  return r;
}

// keep_settle's rule, for the expected states.
bool expect_kept(const Range& r, uint64_t c, const FakeWatch& w) {
  if (r.k.state[c] != Keep::kKept) return false;
  const uint8_t* p = r.now[c];
  if (p != r.k.ptr[c]) return false;
  if (!chunk_has_memory(p)) return true;
  const uint64_t lo = reinterpret_cast<uintptr_t>(p);
  for (const auto& [a, b] : w.changed)
    if (a < lo + kChunk && b > lo) return false;
  return true;
}

void walk(FakeWatch& w, std::vector<Range>& rs, r35st::Stats* st) {
  std::vector<r35st::Run> runs;
  for (Range& r : rs) r35st::collect_runs(r.k, 0, r.k.state.size() - 1, r.now.data(), kChunk, &runs);
  r35st::settle_runs(w, runs, kChunk, st);
}
}  // namespace

VTEST(the_switches) {
  g_env = {{"VGPU_HOST_GPU_SETTLESCAN", "1"}};
  VCHECK(r35st::settlescan_with(env));
  g_env = {{"VGPU_HOST_GPU_SETTLESCAN", "0"}};
  VCHECK(!r35st::settlescan_with(env));
  g_env = {};
  VCHECK(r35st::settlescan_with(env) == r28_default_on("VGPU_HOST_GPU_SETTLESCAN"));
  g_env = {{"VGPU_HOST_GPU_DEFAULTS", "0"}};
  VCHECK(!r35st::settlescan_with(env));
  VCHECK(r35st::simfloor_parse(nullptr) == 0);
  VCHECK(r35st::simfloor_parse("0") == 0);
  VCHECK(r35st::simfloor_parse("1") == r35st::kSimFloorDefaultSeconds);
  VCHECK(r35st::simfloor_parse("20") == 0.02);
  VCHECK(r35st::simfloor_parse("0.5") == 0.0005);
  VCHECK(r35st::simfloor_parse("x") == 0);
  VCHECK(r35st::simfloor_parse("-3") == 0);
  g_env = {{"VGPU_HOST_GPU_SIMFLOOR", "10"}};
  VCHECK(r35st::simfloor_with(env) == 0.01);
  g_env = {{"VGPU_HOST_GPU_DEFAULTS", "0"}};
  VCHECK(r35st::simfloor_with(env) == 0);
  g_env = {};   // on by default since the round 35 fold: unset means the 5 ms bound
  VCHECK(r35st::simfloor_with(env) == (r28_default_on("VGPU_HOST_GPU_SIMFLOOR") ? r35st::kSimFloorDefaultSeconds : 0));
}

VTEST(the_floor_asks_a_measured_time) {
  // Qwen4's batched FP8 matmul: 84 ms a launch measured; a 1 ms kernel stays under the floor; no history: stays.
  VCHECK(r35st::simfloor_passes(0.005, 0.084));
  VCHECK(!r35st::simfloor_passes(0.005, 0.001));
  VCHECK(!r35st::simfloor_passes(0.005, std::nullopt));
  VCHECK(!r35st::simfloor_passes(0, 10.0));
}

VTEST(the_walk_keeps_what_keep_settle_keeps) {
  std::mt19937_64 rng(35);
  for (int round = 0; round < 40; ++round) {
    // 64 blocks of one mapping (one registration, as the heap's arenas joined), handed out shuffled; a second mapping not registered.
    std::vector<uint64_t> blocks;
    const uint64_t base = 0x7f0000000000ull, other = 0x7e0000000000ull;
    for (uint64_t b = 0; b < 64; ++b) blocks.push_back((b < 56 ? base : other) + b * kBlockBytes);
    std::shuffle(blocks.begin(), blocks.end(), rng);
    FakeWatch w;
    w.reg[base] = base + 56 * kBlockBytes;
    std::vector<Range> rs;
    size_t nb = 0;
    for (int i = 0; i < 4; ++i) rs.push_back(make_range(1 + rng() % 400, blocks, nb));
    for (Range& r : rs) {
      for (uint64_t c = 0; c < r.k.state.size(); ++c) {
        const uint64_t x = rng() % 50;
        if (x == 0) r.k.state[c] = Keep::kLapsed, --r.k.kept;                             // lapsed before
        else if (x == 1) r.now[c] = reinterpret_cast<const uint8_t*>(0x100000ull + c * kChunk);  // another host pointer now
        else if (x == 2) r.now[c] = r.k.ptr[c] = reinterpret_cast<const uint8_t*>(uintptr_t{0x1001} + c * 2);  // no memory of its own (a tag)
      }
    }
    // written pages: some inside kept chunks, some between them, some on chunk edges
    for (int i = 0; i < 30; ++i) {
      const uint64_t b = blocks[rng() % blocks.size()], off = (rng() % (kBlockBytes / kPage)) * kPage, n = (1 + rng() % 40) * kPage;
      w.changed.push_back({b + off, b + off + n});
    }
    std::sort(w.changed.begin(), w.changed.end());
    if (round % 5 == 1) w.refuse_span_containing = blocks[0] + kPage;   // a span the kernel does not answer: judged run by run
    if (round % 5 == 2) w.refuse_span_containing = w.refuse_run_at = blocks[1] + kChunk;   // a span refused and a run of it nothing can scan: lapses whole
    std::vector<std::vector<bool>> want(rs.size());
    for (size_t i = 0; i < rs.size(); ++i)
      for (uint64_t c = 0; c < rs[i].k.state.size(); ++c) want[i].push_back(expect_kept(rs[i], c, w));
    r35st::Stats st;
    walk(w, rs, &st);
    bool same = true;
    for (size_t i = 0; i < rs.size(); ++i) {
      uint64_t kept = 0;
      for (uint64_t c = 0; c < rs[i].k.state.size(); ++c) {
        const bool k = rs[i].k.state[c] == Keep::kKept;
        kept += k;
        if (k != want[i][c] && !(w.refuse_run_at && !k)) same = false;
        if (k && !want[i][c]) same = false;   // never a chunk kept that keep_settle would lapse
      }
      if (kept != rs[i].k.kept) same = false;
    }
    VCHECK(same);
    VCHECK(st.walks == 1);
    // the 56 registered blocks are one mapping: far fewer kernel calls than runs (keep_settle makes one call or more per run)
    if (!w.refuse_span_containing && !w.refuse_run_at) VCHECK(w.span_calls < st.runs || st.runs <= 9);
  }
}

VTEST(scan_changed_against_the_kernel) {
  WriteWatch w;
  if (!w.available()) {
    std::printf("  (no write watch on this machine: %s; the kernel's part not run)\n", w.why());
    return;
  }
  const uint64_t pg = w.page(), n = 64, len = n * pg;
  void* m = ::mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  VCHECK(m != MAP_FAILED);
  auto* b = static_cast<volatile uint8_t*>(m);
  for (uint64_t i = 0; i < n; ++i) b[i * pg] = 1;
  VCHECK(w.arm(m, len, false));
  VCHECK(w.covers(reinterpret_cast<uintptr_t>(m), reinterpret_cast<uintptr_t>(m) + len));
  b[3 * pg] = 2;
  b[4 * pg + 7] = 2;
  b[40 * pg] = 2;
  ::madvise(const_cast<uint8_t*>(b) + 50 * pg, pg, MADV_DONTNEED);   // discarded: reads as zero now, changed
  std::vector<std::pair<uint64_t, uint64_t>> got, old;
  uint64_t scans = 0;
  const uint64_t lo = reinterpret_cast<uintptr_t>(m);
  VCHECK(r35st::scan_changed(w.pagemap_fd(), pg, lo, lo + len, &scans, [&](uint64_t a, uint64_t e) { got.push_back({(a - lo) / pg, (e - lo) / pg}); }));
  VCHECK(w.scan(m, len, [&](uint64_t a, uint64_t e) { old.push_back({(a - lo) / pg, (e - lo) / pg}); }));
  std::vector<bool> g(n, false), o(n, false);
  for (const auto& [a, e] : got)
    for (uint64_t i = a; i < e; ++i) g[i] = true;
  for (const auto& [a, e] : old)
    for (uint64_t i = a; i < e; ++i) o[i] = true;
  VCHECK(g == o);
  VCHECK(g[3] && g[4] && g[40] && g[50] && !g[0] && !g[5] && !g[63]);
  VCHECK(scans >= 1);
  ::munmap(m, len);
}

VTEST_MAIN
