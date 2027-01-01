// Round 25 (patch 0058, docs/card-rows-r25.md): kept chunks the card shares are taken back as kept without marking their pages again (Keep::kShared,
// keep_mark's trust_shared, keep_unshare), and a chunk written in between still lapses. No driver, no card. The write watch needs Linux 6.7 and a process that
// may call userfaultfd: where it is not there the watch tests say so and check nothing else.
#include <cstdint>
#include <cstdio>
#include <vector>

#include <sys/mman.h>
#include <sys/resource.h>

#include "vgpu/host_gpu_r25.hpp"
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
// What settle_keeps_for_launch leaves of a chunk it found unwritten and shared with the Residency.
void share_all(Keep& k) {
  for (auto& s : k.state)
    if (s == Keep::kKept) s = Keep::kShared;
  k.kept = 0;
}
}  // namespace

VTEST(shared_chunks_come_back_without_a_write_protect_call) {
  WriteWatch w;
  if (!watch_here(w)) return;
  MemoryManager mem(1ull << 30);
  const uint64_t n = 8, a = mem.alloc(n * kChunk);
  std::vector<uint8_t> bytes(n * kChunk);
  for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = static_cast<uint8_t>(i * 13 + 5);
  mem.write(a, bytes.data(), bytes.size());
  Keep k;
  k.shape(n * kChunk, &mem, kChunk);
  const uint8_t* p[8];
  VCHECK(mem.card_chunk_ptrs(a, 0, n, p) == 1);
  VCHECK(keep_mark(w, k, 0, n - 1, p, kChunk, true) == n);
  const uint64_t arms = w.arms();
  VCHECK(arms > 0);
  VCHECK(keep_settle(w, k, 0, n - 1, p, kChunk) == n);
  share_all(k);
  // Trusted: every chunk kept again, no call.
  VCHECK(mem.card_chunk_ptrs(a, 0, n, p) == 1);
  VCHECK(keep_mark(w, k, 0, n - 1, p, kChunk, true, true) == n);
  VCHECK(w.arms() == arms);
  VCHECK(k.kept == n);
  for (uint64_t c = 0; c < n; ++c) VCHECK(k.state[c] == Keep::kKept);
  // And the pages are still marked: the scan finds every chunk unwritten.
  VCHECK(keep_settle(w, k, 0, n - 1, p, kChunk) == n);
}

VTEST(a_shared_chunk_written_since_still_lapses) {
  WriteWatch w;
  if (!watch_here(w)) return;
  MemoryManager mem(1ull << 30);
  const uint64_t n = 6, a = mem.alloc(n * kChunk);
  std::vector<uint8_t> bytes(n * kChunk, 0x3C);
  mem.write(a, bytes.data(), bytes.size());
  Keep k;
  k.shape(n * kChunk, &mem, kChunk);
  const uint8_t* p[6];
  VCHECK(mem.card_chunk_ptrs(a, 0, n, p) == 1);
  VCHECK(keep_mark(w, k, 0, n - 1, p, kChunk, true) == n);
  VCHECK(keep_settle(w, k, 0, n - 1, p, kChunk) == n);
  share_all(k);
  // Written while shared, by a path that left it kShared (the worst case for the trust): one byte in chunk 3, the last byte of chunk 5.
  const uint8_t one = 0xA5;
  mem.write(a + 3 * kChunk + 4097, &one, 1);
  mem.write(a + 6 * kChunk - 1, &one, 1);
  const uint64_t arms = w.arms();
  VCHECK(mem.card_chunk_ptrs(a, 0, n, p) == 1);
  VCHECK(keep_mark(w, k, 0, n - 1, p, kChunk, true, true) == n);
  VCHECK(w.arms() == arms);
  // The trust never keeps a changed chunk: the scan reports both written.
  VCHECK(keep_settle(w, k, 0, n - 1, p, kChunk) == n - 2);
  VCHECK(k.state[3] == Keep::kLapsed && k.state[5] == Keep::kLapsed);
  VCHECK(k.state[0] == Keep::kKept && k.state[4] == Keep::kKept);
  // Marked again the ordinary way (they are not kShared now), they are kept.
  VCHECK(keep_mark(w, k, 3, 3, p + 3, kChunk, true, true) == 1 && w.arms() > arms);
  VCHECK(keep_settle(w, k, 0, n - 1, p, kChunk) == n - 1);
}

VTEST(without_the_trust_or_with_another_pointer_the_chunk_is_marked) {
  WriteWatch w;
  if (!watch_here(w)) return;
  MemoryManager mem(1ull << 30);
  const uint64_t n = 4, a = mem.alloc(n * kChunk);
  std::vector<uint8_t> bytes(3 * kChunk, 0x11);
  mem.write(a, bytes.data(), bytes.size());   // chunk 3 untouched: no memory of its own
  Keep k;
  k.shape(n * kChunk, &mem, kChunk);
  const uint8_t* p[4];
  VCHECK(mem.card_chunk_ptrs(a, 0, n, p) == 1);
  VCHECK(keep_mark(w, k, 0, n - 1, p, kChunk, true) == n);
  VCHECK(keep_settle(w, k, 0, n - 1, p, kChunk) == n);
  share_all(k);
  // trust_shared off (every caller but reset_for_simulator): marked again, as before round 25.
  uint64_t arms = w.arms();
  VCHECK(keep_mark(w, k, 0, 2, p, kChunk, true) == 3);
  VCHECK(w.arms() > arms);
  // Chunk 3 written for the first time: it has memory now (another pointer), so the trust does not apply and it is marked.
  share_all(k);
  const uint8_t one = 1;
  mem.write(a + 3 * kChunk, &one, 1);
  VCHECK(mem.card_chunk_ptrs(a, 0, n, p) == 1);
  arms = w.arms();
  VCHECK(keep_mark(w, k, 0, n - 1, p, kChunk, true, true) == n);
  VCHECK(w.arms() == arms + 1);   // chunk 3 alone; 0..2 trusted
  VCHECK(keep_settle(w, k, 0, n - 1, p, kChunk) == n);
}

VTEST(trusted_chunks_split_the_runs_the_others_are_marked_in) {
  WriteWatch w;
  if (!watch_here(w)) return;
  MemoryManager mem(1ull << 30);
  const uint64_t n = 8, a = mem.alloc(n * kChunk);
  std::vector<uint8_t> bytes(n * kChunk, 0x77);
  mem.write(a, bytes.data(), bytes.size());
  Keep k;
  k.shape(n * kChunk, &mem, kChunk);
  const uint8_t* p[8];
  VCHECK(mem.card_chunk_ptrs(a, 0, n, p) == 1);
  VCHECK(keep_mark(w, k, 0, n - 1, p, kChunk, true) == n);
  VCHECK(keep_settle(w, k, 0, n - 1, p, kChunk) == n);
  // Chunks 2 and 5 shared; the others lapsed (pulled from the card: their pages are written by the pull).
  for (uint64_t c = 0; c < n; ++c) k.state[c] = c == 2 || c == 5 ? Keep::kShared : Keep::kLapsed;
  k.kept = 0;
  mem.write(a, bytes.data(), 2 * kChunk);
  mem.write(a + 3 * kChunk, bytes.data(), 2 * kChunk);
  mem.write(a + 6 * kChunk, bytes.data(), 2 * kChunk);
  VCHECK(mem.card_chunk_ptrs(a, 0, n, p) == 1);
  // How many runs of contiguous memory the six others make (the memory manager's heap decides).
  uint64_t runs = 0;
  for (uint64_t c = 0; c < n; ++c) {
    if (c == 2 || c == 5) continue;
    const bool joins = c > 0 && c - 1 != 2 && c - 1 != 5 && p[c] == p[c - 1] + kChunk;
    if (!joins) ++runs;
  }
  const uint64_t arms = w.arms();
  VCHECK(keep_mark(w, k, 0, n - 1, p, kChunk, true, true) == n);
  VCHECK(w.arms() - arms == runs);
  VCHECK(keep_settle(w, k, 0, n - 1, p, kChunk) == n);
}

// keep_settle_many judges every chunk as keep_settle does range by range, with fewer scans when the ranges' chunks interleave in host memory.
namespace {
long minor_faults() {
  rusage u{};
  ::getrusage(RUSAGE_SELF, &u);
  return u.ru_minflt;
}
}  // namespace

// WriteWatch::release: the marks of a range are taken off before it is overwritten. The pages then read as written (as the writes leave them), the rest of the
// range stays marked, and the writes take no fault per page.
VTEST(release_takes_the_marks_off_without_faults) {
  WriteWatch w;
  if (!watch_here(w)) return;
  const uint64_t ps = w.page(), n = 64, len = n * ps;
  void* m = ::mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  VCHECK(m != MAP_FAILED);
  uint8_t* b = static_cast<uint8_t*>(m);
  for (uint64_t i = 0; i < len; i += ps) b[i] = 1;   // present
  VCHECK(w.arm(b, len, false));
  // Not watched: refused, nothing changed.
  uint8_t other[4096 * 2];
  VCHECK(!w.release(other, 0));
  // Released: pages [16, 48) read as written, the others as kept.
  VCHECK(w.release(b + 16 * ps, 32 * ps));
  VCHECK(w.releases() == 1);
  uint64_t changed = 0, first = 0;
  VCHECK(w.scan(b, len, [&](uint64_t lo, uint64_t hi) {
    if (!changed) first = lo;
    changed += (hi - lo) / ps;
  }));
  VCHECK(changed == 32 && first == reinterpret_cast<uintptr_t>(b) + 16 * ps);
  // Writes to the released pages take no fault; writes to marked pages do (the kernel clears each mark).
  const long f0 = minor_faults();
  for (uint64_t i = 16; i < 48; ++i) b[i * ps + 5] = 2;
  const long f_released = minor_faults() - f0;
  const long f1 = minor_faults();
  for (uint64_t i = 48; i < 64; ++i) b[i * ps + 5] = 2;
  const long f_marked = minor_faults() - f1;
  std::printf("  (faults: %ld writing 32 released pages, %ld writing 16 marked ones)\n", f_released, f_marked);
  VCHECK(f_released < f_marked);
  ::munmap(m, len);
}

VTEST(unshare_lapses_what_is_not_shared_now) {
  Keep k;
  k.shape(6 * kChunk, nullptr, kChunk);
  k.state = {Keep::kShared, Keep::kShared, Keep::kKept, Keep::kNever, Keep::kShared, Keep::kLapsed};
  const std::vector<bool> shared = {true, false, true, true, true, false};
  uint64_t lapsed = 0;
  const uint64_t stayed = keep_unshare(k, [&](uint64_t c) { return static_cast<bool>(shared[c]); }, &lapsed);
  VCHECK(stayed == 2);
  VCHECK(lapsed == 1);
  VCHECK(k.state[0] == Keep::kShared && k.state[1] == Keep::kLapsed && k.state[4] == Keep::kShared);
  VCHECK(k.state[2] == Keep::kKept && k.state[3] == Keep::kNever && k.state[5] == Keep::kLapsed);   // (only kShared chunks are judged)
}

VTEST(lapse_of_a_shared_chunk) {
  Keep k;
  k.shape(2 * kChunk, nullptr, kChunk);
  k.state[0] = Keep::kShared;
  k.lapse(0);
  VCHECK(k.state[0] == Keep::kLapsed && k.kept == 0);
}

VTEST(round25_switch_text) {
  VCHECK(r25_switch_on(nullptr));
  VCHECK(r25_switch_on(""));
  VCHECK(r25_switch_on("1"));
  VCHECK(r25_switch_on("00"));
  VCHECK(!r25_switch_on("0"));
}

VTEST_MAIN
