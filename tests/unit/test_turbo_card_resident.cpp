// Round 15 (docs/ergo-card.md): what lets the card keep memory across the simulator's launches (include/vgpu/host_gpu_resident.hpp) and the memory manager's
// two additions for it (card_layout_generation, card_chunk_ptrs). No driver, no card. The write watch needs Linux 6.7 and a process that may call userfaultfd:
// where it is not there (an older kernel, a container's seccomp profile) its tests say so and check only that nothing is kept.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include <sys/mman.h>

#include "vgpu/host_gpu_resident.hpp"
#include "vgpu/memory.hpp"
#include "vtest.hpp"

using namespace vgpu;
using namespace vgpu::hostgpu;

namespace {
constexpr uint64_t kChunk = 64 * 1024;
bool watch_here(WriteWatch& w) {
  if (w.available()) return true;
  std::printf("  (no write watch on this machine: %s)\n", w.why());
  return false;
}
}  // namespace

VTEST(layout_generation_changes_with_the_ranges_and_only_then) {
  MemoryManager mem(1ull << 30);
  const uint64_t g0 = mem.card_layout_generation();
  const uint64_t a = mem.alloc(3 * kChunk);
  const uint64_t g1 = mem.card_layout_generation();
  VCHECK(g1 != g0);
  std::vector<uint8_t> bytes(kChunk, 7);
  mem.write(a, bytes.data(), bytes.size());
  mem.read(a + 100, bytes.data(), 1000);
  VCHECK(mem.card_layout_generation() == g1);   // host copies do not change the layout
  const uint64_t b = mem.alloc(kChunk);
  const uint64_t g2 = mem.card_layout_generation();
  VCHECK(g2 != g1);
  mem.free(b);
  const uint64_t g3 = mem.card_layout_generation();
  VCHECK(g3 != g2);
  const uint64_t b2 = mem.alloc(kChunk);   // the same size again (the freed record is reused): still another layout
  VCHECK(mem.card_layout_generation() != g3);
  mem.free(b2);
  mem.free(a);
}

VTEST(layout_cache_syncs_once_per_generation) {
  LayoutCache lc;
  int lists = 0, syncs = 0;
  std::vector<std::pair<uint64_t, uint64_t>> now = {{0x1000, 0x100}, {0x4000, 0x800}};
  const auto list = [&] { ++lists; return now; };
  const auto sync = [&](const std::vector<std::pair<uint64_t, uint64_t>>&) { ++syncs; };
  int owner = 0, other = 0;
  const LayoutCache& l = lc.get(&owner, 5, false, list, sync);
  VCHECK(lists == 1 && syncs == 1 && l.total == 0x900 && l.hi == 0x4800 && l.ranges.size() == 2);
  for (int i = 0; i < 100; ++i) lc.get(&owner, 5, false, list, sync);
  VCHECK(lists == 1 && syncs == 1 && lc.reuses == 100);
  now.push_back({0x9000, 0x10});
  lc.get(&owner, 6, false, list, sync);   // another generation
  VCHECK(lists == 2 && syncs == 2 && lc.total == 0x910 && lc.hi == 0x9010);
  lc.get(&owner, 6, true, list, sync);    // the list with mappings is another list
  VCHECK(lists == 3);
  lc.get(&other, 6, true, list, sync);    // another memory manager
  VCHECK(lists == 4);
  lc.forget();                            // the table dropped an entry on its own
  lc.get(&other, 6, true, list, sync);
  VCHECK(lists == 5 && syncs == 5);
}

VTEST(chunk_pointers_of_an_allocation) {
  MemoryManager mem(1ull << 30);
  const uint64_t a = mem.alloc(4 * kChunk + 100);
  const uint8_t* p[5];
  VCHECK(mem.card_chunk_ptrs(a + 8, 0, 1, p) == 0);   // not the base of a range
  VCHECK(mem.card_chunk_ptrs(a, 0, 5, p) == 1);
  for (const uint8_t* q : p) VCHECK(!chunk_has_memory(q));   // untouched: no memory
  std::vector<uint8_t> bytes(kChunk + 10, 3);
  bytes[5] = 9;
  mem.write(a + kChunk, bytes.data(), bytes.size());   // chunk 1 whole, chunk 2 in part
  VCHECK(mem.card_chunk_ptrs(a, 0, 5, p) == 1);
  VCHECK(!chunk_has_memory(p[0]) && chunk_has_memory(p[1]) && chunk_has_memory(p[2]) && !chunk_has_memory(p[3]) && !chunk_has_memory(p[4]));
  VCHECK(p[1][5] == 9 && p[2][9] == 3);
  const uint8_t* const before = p[1];
  mem.read(a + kChunk, bytes.data(), 100);
  VCHECK(mem.card_chunk_ptrs(a, 1, 1, p) == 1 && p[0] == before);   // a read moves nothing
  mem.free(a);
}

VTEST(watch_reports_writes_discards_and_nothing_else) {
  WriteWatch w;
  if (!watch_here(w)) {
    uint8_t page[4096];
    VCHECK(!w.arm(page, 4096, false));
    return;
  }
  const uint64_t ps = w.page(), n = 64, len = n * ps;
  auto* m = static_cast<uint8_t*>(::mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  VCHECK(m != MAP_FAILED);
  for (uint64_t i = 0; i < n; ++i) m[i * ps] = static_cast<uint8_t>(i);
  VCHECK(w.arm(m, len, false));
  std::vector<int> changed(n, 0);
  const auto note = [&](uint64_t lo, uint64_t hi) {
    for (uint64_t a = lo; a < hi; a += ps) ++changed[(a - reinterpret_cast<uintptr_t>(m)) / ps];
  };
  VCHECK(w.scan(m, len, note));
  for (int c : changed) VCHECK(c == 0);
  uint64_t sum = 0;
  for (uint64_t i = 0; i < len; ++i) sum += m[i];   // reads change nothing
  VCHECK(sum != 0);
  VCHECK(w.scan(m, len, note));
  for (int c : changed) VCHECK(c == 0);
  m[3 * ps + 17] = 1;
  std::memset(m + 10 * ps, 2, 3 * ps);            // pages 10, 11, 12
  ::madvise(m + 40 * ps, 2 * ps, MADV_DONTNEED);   // pages 40, 41 read as zero now
  VCHECK(w.scan(m, len, note));
  for (uint64_t i = 0; i < n; ++i) VCHECK(changed[i] == (i == 3 || (i >= 10 && i <= 12) || i == 40 || i == 41 ? 1 : 0));
  // A scan does not forget: the same answer again. Marking again does.
  std::fill(changed.begin(), changed.end(), 0);
  VCHECK(w.scan(m, len, note));
  VCHECK(changed[3] == 1 && changed[11] == 1 && changed[0] == 0);
  VCHECK(w.arm(m, 16 * ps, false));
  std::fill(changed.begin(), changed.end(), 0);
  VCHECK(w.scan(m, 16 * ps, note));
  for (uint64_t i = 0; i < 16; ++i) VCHECK(changed[i] == 0);
  // Memory that was never marked is not vouched for.
  auto* other = static_cast<uint8_t*>(::mmap(nullptr, 4 * ps, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  other[0] = 1;
  int all = 0;
  const bool answered = w.scan(other, 4 * ps, [&](uint64_t lo, uint64_t hi) { all += static_cast<int>((hi - lo) / ps); });
  VCHECK(!answered || all == 4);
  ::munmap(other, 4 * ps);
  // A mapping replaced under the same address is a new mapping: the old registration says nothing about it, and marking it again works.
  ::munmap(m, len);
  auto* again = static_cast<uint8_t*>(::mmap(m, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0));
  VCHECK(again == m);
  again[0] = 5;
  all = 0;
  const bool answered2 = w.scan(again, len, [&](uint64_t lo, uint64_t hi) { all += static_cast<int>((hi - lo) / ps); });
  VCHECK(!answered2 || all == static_cast<int>(n));
  VCHECK(w.arm(again, len, false));
  std::fill(changed.begin(), changed.end(), 0);
  VCHECK(w.scan(again, len, note));
  VCHECK(changed[0] == 0);
  ::munmap(again, len);
}

VTEST(watch_follows_shared_file_memory) {   // a virtual-memory handle is a memfd mapped shared
  WriteWatch w;
  if (!watch_here(w)) return;
  const uint64_t ps = w.page(), len = 32 * ps;
  const int fd = ::memfd_create("vgpu-test", 0);
  VCHECK(fd >= 0 && ::ftruncate(fd, static_cast<off_t>(len)) == 0);
  auto* m = static_cast<uint8_t*>(::mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0));
  VCHECK(m != MAP_FAILED);
  for (uint64_t i = 0; i < 32; ++i) m[i * ps] = 1;
  if (!w.arm(m, len, false)) {
    std::printf("  (shared memory cannot be marked on this kernel: handles are not kept)\n");
  } else {
    int n = 0;
    uint64_t first = 0;
    m[7 * ps] = 2;
    VCHECK(w.scan(m, len, [&](uint64_t lo, uint64_t hi) { n += static_cast<int>((hi - lo) / ps); first = lo; }));
    VCHECK(n == 1 && first == reinterpret_cast<uintptr_t>(m) + 7 * ps);
  }
  ::munmap(m, len);
  ::close(fd);
}

VTEST(kept_chunks_lapse_when_written_freed_or_moved) {
  WriteWatch w;
  if (!watch_here(w)) return;
  MemoryManager mem(1ull << 30);
  const uint64_t n = 8, a = mem.alloc(n * kChunk);
  std::vector<uint8_t> bytes(6 * kChunk);
  for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = static_cast<uint8_t>(i * 7 + 1);
  mem.write(a, bytes.data(), bytes.size());   // chunks 0..5 have memory, 6 and 7 are untouched
  Keep k;
  k.shape(n * kChunk, &mem, kChunk);
  const uint8_t* p[8];
  VCHECK(mem.card_chunk_ptrs(a, 0, n, p) == 1);
  VCHECK(keep_mark(w, k, 0, n - 1, p, kChunk, true) == n && k.kept == n);
  VCHECK(keep_settle(w, k, 0, n - 1, p, kChunk) == n);
  // Reads through the memory manager change nothing.
  mem.read(a, bytes.data(), bytes.size());
  VCHECK(mem.card_chunk_ptrs(a, 0, n, p) == 1 && keep_settle(w, k, 0, n - 1, p, kChunk) == n);
  // One byte written in chunk 2; chunk 6 written for the first time (it gets memory: another pointer).
  const uint8_t one = 0xEE;
  mem.write(a + 2 * kChunk + 12345, &one, 1);
  mem.write(a + 6 * kChunk + 5, &one, 1);
  VCHECK(mem.card_chunk_ptrs(a, 0, n, p) == 1);
  VCHECK(keep_settle(w, k, 0, n - 1, p, kChunk) == n - 2);
  VCHECK(k.state[2] == Keep::kLapsed && k.state[6] == Keep::kLapsed && k.state[0] == Keep::kKept && k.state[7] == Keep::kKept && k.kept == n - 2);
  // A span judges only its chunks.
  mem.write(a + 4 * kChunk, &one, 1);
  VCHECK(mem.card_chunk_ptrs(a, 0, 2, p) == 1 && keep_settle(w, k, 0, 1, p, kChunk) == 2 && k.state[4] == Keep::kKept);
  VCHECK(mem.card_chunk_ptrs(a, 0, n, p) == 1 && keep_settle(w, k, 0, n - 1, p, kChunk) == n - 3 && k.state[4] == Keep::kLapsed);
  // Marked again after the card was given the bytes: kept again.
  VCHECK(keep_mark(w, k, 2, 2, p + 2, kChunk, true) == 1 && k.state[2] == Keep::kKept);
  VCHECK(keep_settle(w, k, 0, n - 1, p, kChunk) == n - 2);
  // The allocation freed and made again at the same address with the same bytes written: every chunk that had memory lapses (the bytes are other bytes,
  // whatever they hold), the untouched one that is untouched again is the same zeros.
  mem.free(a);
  const uint64_t a2 = mem.alloc(n * kChunk);
  VCHECK(a2 == a || true);
  if (a2 == a) {
    mem.write(a2, bytes.data(), bytes.size());
    VCHECK(mem.card_chunk_ptrs(a2, 0, n, p) == 1);
    const uint64_t still = keep_settle(w, k, 0, n - 1, p, kChunk);
    VCHECK(still == 1 && k.state[7] == Keep::kKept);
    for (uint64_t c = 0; c < 6; ++c) VCHECK(k.state[c] == Keep::kLapsed);
  }
  mem.free(a2);
}

VTEST(product_extents_and_the_cost_rule) {
  GemmCall g;
  g.ta = true;
  g.m = 4096; g.n = 1; g.k = 4096;
  g.lda = 4096; g.ldb = 4096; g.ldc = 4096;
  g.a = 0x1000; g.b = 0x9000000; g.c = 0xA000000;
  GemmExtents e = gemm_extents(g);
  VCHECK(e.ok && e.a_bytes == 4096ull * 4096 * 2 && e.b_bytes == 4096 * 2 && e.c_bytes == 4096 * 2);
  g.lda = 5000;   // a leading dimension with a gap: the last column ends at its last element
  e = gemm_extents(g);
  VCHECK(e.ok && e.a_bytes == (5000ull * 4095 + 4096) * 2);
  g.lda = 100;    // smaller than the rows
  VCHECK(!gemm_extents(g).ok);
  g.lda = 4096;
  g.a = 0x1001;   // an odd address is not a 16-bit array
  VCHECK(!gemm_extents(g).ok);
  g.a = 0x1000;
  g.n = 0;
  VCHECK(!gemm_extents(g).ok);
  g.n = 1;
  VCHECK(ranges_overlap(10, 10, 19, 5) && !ranges_overlap(10, 10, 20, 5) && ranges_overlap(0, 100, 50, 1));

  const GemmCosts c;
  // The decode product of a 4096 x 4096 layer: pays once the weights are on the card, and also the first time (the weights are an investment) ...
  VCHECK(gemm_pays(g, 0, 0, e.c_bytes, c));
  VCHECK(gemm_pays(g, 8192, 32ull << 20, 8192, c));
  // ... but not when the same 32 MiB has to go again at every call (memory the simulator keeps writing).
  VCHECK(!gemm_pays(g, 32ull << 20, 0, 8192, c));
  // A small product stays on the host whatever is on the card.
  g.m = 512; g.k = 512;
  VCHECK(!gemm_pays(g, 0, 0, 1024, c));
  // A prefill product (32 tokens) pays with more to move than the decode one.
  g.m = 4096; g.k = 4096; g.n = 32;
  VCHECK(gemm_pays(g, 1ull << 20, 0, 1ull << 20, c));
}

VTEST_MAIN
