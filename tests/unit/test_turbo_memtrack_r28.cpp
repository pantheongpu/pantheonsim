// Round 28 part P (patch 0072, docs/memtrack-r28.md): the lazy pulls and the exact reads of VGPU_HOST_GPU_MEMTRACK, the part with no driver in it
// (include/vgpu/host_gpu_r28_memtrack.hpp). No card: the "card" is a buffer the fetch function copies from. The stand-in driver's step is
// nvidia/tests/e2e/run_host_gpu_stub.sh step 72. Lazy pulls need the write watch (Linux 6.7, a process that may call userfaultfd): where it is not there
// the tests say so and check only that nothing is made lazy.
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

#include <cerrno>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#include "vgpu/host_gpu_r28_memtrack.hpp"
#include "vgpu/host_gpu_resident.hpp"
#include "vgpu/memory.hpp"
#include "vgpu/memory_backing.hpp"
#include "vtest.hpp"

using namespace vgpu;
using namespace vgpu::hostgpu;
using r28mt::kChunk;
using r28mt::LazyPull;

namespace {
// A "card": bytes by address, and how often and how much was read from it.
struct Card {
  std::vector<uint8_t> bytes;
  uint64_t base = 0x10000000;
  std::atomic<uint64_t> reads{0}, read_bytes{0};
  std::atomic<bool> fail{false};
  explicit Card(uint64_t n) : bytes(n) {
    for (uint64_t i = 0; i < n; ++i) bytes[i] = static_cast<uint8_t>(0x40 + (i / kChunk) * 7 + i % 251);
  }
  static bool fetch(void* owner, uint64_t card, void* dst, uint64_t n) {
    Card* c = static_cast<Card*>(owner);
    if (c->fail.load()) return false;
    if (card < c->base || card - c->base + n > c->bytes.size()) return false;
    std::memcpy(dst, c->bytes.data() + (card - c->base), n);
    c->reads.fetch_add(1);
    c->read_bytes.fetch_add(n);
    return true;
  }
  uint8_t at(uint64_t off) const { return bytes[off]; }
};
// Host memory as the heap arenas are: private, anonymous, 64 KiB aligned, written (stale bytes).
struct Host {
  uint8_t* raw;
  uint8_t* p;
  uint64_t len;
  explicit Host(uint64_t chunks) : len(chunks * kChunk) {
    raw = static_cast<uint8_t*>(::mmap(nullptr, len + kChunk, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    p = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(raw) + kChunk - 1) & ~(kChunk - 1));
    std::memset(p, 0xEE, len);
  }
  ~Host() { ::munmap(raw, len + kChunk); }
};
bool lazy_here(WriteWatch& w, LazyPull& lz, Card& card) {
  if (!w.available()) {
    std::printf("  (no write watch on this machine: %s)\n", w.why());
    VCHECK(!lz.start(w.descriptor(), &card, &Card::fetch));
    return false;
  }
  if (!lz.start(w.descriptor(), &card, &Card::fetch)) {
    std::printf("  (no lazy pulls on this machine: %s)\n", lz.why());
    return false;
  }
  return true;
}
}  // namespace

VTEST(the_switch_reads_off_both_and_each_part) {
  VCHECK(!r28mt::parse_switch(nullptr).lazy && !r28mt::parse_switch(nullptr).exact);
  VCHECK(!r28mt::parse_switch("0").lazy && !r28mt::parse_switch("0").exact);
  VCHECK(!r28mt::parse_switch("").lazy && !r28mt::parse_switch("nonsense").exact);
  VCHECK(r28mt::parse_switch("1").lazy && r28mt::parse_switch("1").exact);
  VCHECK(r28mt::parse_switch("on").lazy && r28mt::parse_switch("on").exact);
  VCHECK(r28mt::parse_switch("lazy").lazy && !r28mt::parse_switch("lazy").exact);
  VCHECK(!r28mt::parse_switch("exact").lazy && r28mt::parse_switch("exact").exact);
}

VTEST(a_read_is_exact_until_one_chunk_is_read_too_often_between_card_launches) {
  r28mt::SmallReads r;
  for (unsigned i = 0; i < r28mt::SmallReads::kRepeats; ++i) VCHECK(r.take(0x1000000, 5));
  VCHECK(!r.take(0x1000000, 5));   // the gate pulls the chunk and shares it
  VCHECK(!r.take(0x1000000, 5));
  VCHECK(r.take(0x1000000, 6));    // the card ran a launch: the count starts again
  VCHECK(r.take(0x2000000, 6));    // another chunk has its own count
  for (uint64_t c = 0; c < 64; ++c) VCHECK(r.take(0x3000000 + c * kChunk, 6));   // more chunks than slots: each is new again
}

VTEST(a_lazy_chunk_is_read_from_the_card_at_its_first_touch_and_only_then) {
  WriteWatch w;
  Card card(8 * kChunk);
  LazyPull lz;
  if (!lazy_here(w, lz, card)) return;
  Host h(8);
  // chunks 1..3 and 6 are the card's alone; the last of the first run is short (the allocation ends inside it)
  VCHECK(lz.arm(h.p + 1 * kChunk, 3, card.base, 1, 1000));
  VCHECK(lz.arm(h.p + 6 * kChunk, 1, card.base, 6, kChunk));
  VCHECK(lz.live() == 4);
  VCHECK(card.reads == 0);
  VCHECK(h.p[0] == 0xEE && h.p[4 * kChunk] == 0xEE && h.p[5 * kChunk + 9] == 0xEE);   // the neighbours are as they were, and cost nothing
  VCHECK(card.reads == 0);
  VCHECK(h.p[2 * kChunk + 12345] == card.at(2 * kChunk + 12345));   // a read in the middle of a chunk
  VCHECK(card.reads == 1 && card.read_bytes == kChunk);
  VCHECK(h.p[2 * kChunk] == card.at(2 * kChunk) && h.p[3 * kChunk - 1] == card.at(3 * kChunk - 1));   // the whole chunk came with it
  VCHECK(card.reads == 1 && lz.live() == 3);
  h.p[1 * kChunk + 5] = 0x01;   // a write as the first touch: the chunk is filled, then written
  VCHECK(h.p[1 * kChunk + 5] == 0x01 && h.p[1 * kChunk + 6] == card.at(1 * kChunk + 6) && card.reads == 2);
  VCHECK(h.p[3 * kChunk + 999] == card.at(3 * kChunk + 999) && h.p[3 * kChunk + 1000] == 0 && h.p[4 * kChunk - 1] == 0);   // the short chunk: zeros past its end
  VCHECK(card.reads == 3 && card.read_bytes == 2 * kChunk + 1000);
  VCHECK(lz.live() == 1);   // chunk 6 was never touched: never read
  const LazyPull::Stats s = lz.stats();
  VCHECK(s.fills == 3 && s.armed_chunks == 4 && s.strays == 0 && s.lost == 0);
  lz.cancel(h.p + 6 * kChunk, 1);
  lz.stop();
}

VTEST(a_chunk_that_is_lazy_again_costs_nothing_until_it_is_touched_again) {
  WriteWatch w;
  Card card(4 * kChunk);
  LazyPull lz;
  if (!lazy_here(w, lz, card)) return;
  Host h(4);
  VCHECK(lz.arm(h.p, 4, card.base, 0, kChunk));
  const uint64_t runs = lz.stats().registered_runs;
  for (int flip = 0; flip < 50; ++flip) VCHECK(lz.arm(h.p, 4, card.base, 0, kChunk));   // the simulator's launches that touch none of it
  VCHECK(lz.stats().registered_runs == runs && card.reads == 0 && lz.live() == 4);
  VCHECK(h.p[kChunk + 1] == card.at(kChunk + 1) && card.reads == 1);
  card.bytes[kChunk + 1] ^= 0xFF;   // the card writes the chunk again
  VCHECK(lz.arm(h.p, 4, card.base, 0, kChunk));   // ... and it is lazy again: the page filled before is dropped
  VCHECK(lz.live() == 4 && card.reads == 1);
  VCHECK(h.p[kChunk + 1] == card.at(kChunk + 1) && card.reads == 2);   // the new bytes
  // the same memory is another allocation's chunk now (another card address)
  VCHECK(lz.arm(h.p + 2 * kChunk, 1, card.base, 0, kChunk));
  VCHECK(h.p[2 * kChunk + 3] == card.at(3));
  lz.cancel(h.p, 4);
  lz.stop();
}

VTEST(a_cancelled_or_released_chunk_is_never_read_from_the_card) {
  WriteWatch w;
  Card card(6 * kChunk);
  LazyPull lz;
  if (!lazy_here(w, lz, card)) return;
  Host h(6);
  VCHECK(lz.arm(h.p, 6, card.base, 0, kChunk));
  // a pull is about to overwrite chunks 0 and 1 whole: no read for them
  VCHECK(lz.cancel(h.p, 2) == 2);
  std::memset(h.p, 0x33, 2 * kChunk);
  VCHECK(h.p[7] == 0x33 && h.p[2 * kChunk - 1] == 0x33 && card.reads == 0);
  // cancelled and then only read: zeros (the caller holds the bytes elsewhere, or does not want them)
  VCHECK(lz.cancel(h.p + 2 * kChunk, 1) == 1);
  VCHECK(h.p[2 * kChunk + 100] == 0 && card.reads == 0);
  // the memory manager gives chunk 3 back (the allocation was freed before anybody read it): through the hook every running object hears of
  LazyPull::release_hook(h.p + 3 * kChunk);
  VCHECK(lz.live() == 2 && lz.stats().released_live == 1);
  std::memset(h.p + 3 * kChunk, 0, 100);   // (release() clears what was dirty; the rest reads as zero)
  VCHECK(h.p[3 * kChunk + 50000] == 0 && card.reads == 0);
  // ... and what is dropped later (the chunk goes back to the kernel and is handed out again) is plain zero memory, not the card's
  VCHECK(::madvise(h.p + 3 * kChunk, kChunk, MADV_DONTNEED) == 0);
  VCHECK(h.p[3 * kChunk + 9] == 0 && card.reads == 0 && lz.stats().strays == 0);
  // a chunk that was filled, then given back and dropped: the same
  VCHECK(h.p[4 * kChunk] == card.at(4 * kChunk) && card.reads == 1);
  LazyPull::release_hook(h.p + 4 * kChunk);
  VCHECK(::madvise(h.p + 4 * kChunk, kChunk, MADV_DONTNEED) == 0);
  VCHECK(h.p[4 * kChunk] == 0 && card.reads == 1 && lz.stats().strays == 0);
  // a filled chunk dropped WITHOUT the hook (nothing in the runtime does this): zeros all the same, counted as a stray
  VCHECK(h.p[5 * kChunk] == card.at(5 * kChunk) && card.reads == 2);
  VCHECK(::madvise(h.p + 5 * kChunk, kChunk, MADV_DONTNEED) == 0);
  VCHECK(h.p[5 * kChunk + 1] == 0 && card.reads == 2 && lz.stats().strays >= 1);
  lz.stop();
}

VTEST(the_write_watch_still_tells_written_pages_beside_and_after_lazy_chunks) {
  WriteWatch w;
  Card card(4 * kChunk);
  LazyPull lz;
  if (!lazy_here(w, lz, card)) return;
  Host h(4);
  const auto changed_pages = [&](const uint8_t* p, uint64_t len) {
    uint64_t n = 0;
    VCHECK(w.scan(p, len, [&](uint64_t lo, uint64_t hi) { n += (hi - lo) / w.page(); }));
    return n;
  };
  // chunk 0 is kept (marked), chunk 1 lazy, chunk 2 kept
  VCHECK(w.arm(h.p, kChunk, false));
  VCHECK(w.arm(h.p + 2 * kChunk, kChunk, false));
  VCHECK(lz.arm(h.p + kChunk, 1, card.base, 1, kChunk));
  VCHECK(changed_pages(h.p, kChunk) == 0 && changed_pages(h.p + 2 * kChunk, kChunk) == 0);
  VCHECK(h.p[kChunk + 4096] == card.at(kChunk + 4096));   // the lazy chunk is filled ...
  VCHECK(changed_pages(h.p, kChunk) == 0 && changed_pages(h.p + 2 * kChunk, kChunk) == 0);   // ... and its neighbours' marks stand
  h.p[2 * kChunk + 5000] = 1;
  VCHECK(changed_pages(h.p + 2 * kChunk, kChunk) == 1);
  // the filled chunk is kept later (marked), stays registered for missing pages, and a write to it is seen
  VCHECK(w.arm(h.p + kChunk, kChunk, false));
  VCHECK(changed_pages(h.p + kChunk, kChunk) == 0);
  h.p[kChunk + 3 * 4096 + 1] = 9;
  VCHECK(changed_pages(h.p + kChunk, kChunk) == 1);
  // a marked chunk made lazy: the marks go, the fill is not held up, the bytes are the card's
  VCHECK(lz.arm(h.p, 1, card.base, 0, kChunk));
  VCHECK(h.p[77] == card.at(77) && card.reads == 2);
  h.p[78] = 3;
  VCHECK(h.p[78] == 3);
  // given back: registered for write protection as before, so the watch can mark it again
  LazyPull::release_hook(h.p + kChunk);
  VCHECK(w.arm(h.p + kChunk, kChunk, false));
  VCHECK(changed_pages(h.p + kChunk, kChunk) == 0);
  h.p[kChunk] = 1;
  VCHECK(changed_pages(h.p + kChunk, kChunk) == 1);
  lz.stop();
}

VTEST(threads_that_touch_one_lazy_chunk_at_once_all_see_the_cards_bytes) {
  WriteWatch w;
  Card card(16 * kChunk);
  LazyPull lz;
  if (!lazy_here(w, lz, card)) return;
  Host h(16);
  std::atomic<uint64_t> wrong{0};
  for (int round = 0; round < 40; ++round) {
    VCHECK(lz.arm(h.p, 16, card.base, 0, kChunk));
    std::atomic<bool> go{false};
    std::vector<std::thread> ts;
    for (int t = 0; t < 8; ++t)
      ts.emplace_back([&, t] {
        while (!go.load()) {}
        for (uint64_t c = 0; c < 16; ++c) {
          const uint64_t off = c * kChunk + (static_cast<uint64_t>(t) * 8191 + c * 4096) % kChunk;
          if (static_cast<volatile uint8_t*>(h.p)[off] != card.at(off)) wrong.fetch_add(1);
        }
      });
    go.store(true);
    for (auto& t : ts) t.join();
  }
  VCHECK(wrong == 0);
  VCHECK(card.reads == 40 * 16);   // one read of the card per chunk and round, however many threads waited for it
  VCHECK(lz.stats().lost == 0);
  lz.stop();
}

VTEST(a_touch_made_by_the_kernel_is_answered_or_refused_and_the_object_says_which) {
  WriteWatch w;
  Card card(2 * kChunk);
  LazyPull lz;
  if (!lazy_here(w, lz, card)) return;
  Host h(2);
  VCHECK(lz.arm(h.p, 2, card.base, 0, kChunk));
  int fds[2];
  VCHECK(::pipe(fds) == 0);
  errno = 0;
  const ssize_t n = ::write(fds[1], h.p + 9, 1);   // the kernel reads the lazy chunk for this process
  if (lz.kernel_touches()) {
    std::printf("  (this process's userfaultfd answers the kernel's touches)\n");
    uint8_t b = 0;
    VCHECK(n == 1 && ::read(fds[0], &b, 1) == 1 && b == card.at(9) && card.reads == 1);
  } else {
    std::printf("  (this process's userfaultfd answers user-mode touches only: the system call failed with errno %d)\n", errno);
    VCHECK(n == -1 && errno == EFAULT);
    VCHECK(lz.live() == 2 && card.reads == 0);   // refused, nothing changed: the chunk is still lazy, and a user-mode touch is answered
    VCHECK(h.p[9] == card.at(9) && card.reads == 1);
  }
  ::close(fds[0]);
  ::close(fds[1]);
  lz.cancel(h.p, 2);
  lz.stop();
}

VTEST(a_failed_read_of_the_card_gives_zeros_and_is_reported_and_nobody_hangs) {
  WriteWatch w;
  Card card(2 * kChunk);
  LazyPull lz;
  if (!lazy_here(w, lz, card)) return;
  Host h(2);
  VCHECK(lz.arm(h.p, 2, card.base, 0, kChunk));
  VCHECK(!lz.lost());
  card.fail = true;
  VCHECK(h.p[100] == 0);   // answered (with zeros), not left waiting
  VCHECK(lz.lost() && lz.stats().lost == 1 && lz.live() == 1);
  card.fail = false;
  VCHECK(h.p[kChunk + 100] == card.at(kChunk + 100));
  lz.stop();
}

VTEST(nothing_stays_lazy_across_a_fork) {
  WriteWatch w;
  Card card(3 * kChunk);
  LazyPull lz;
  if (!lazy_here(w, lz, card)) return;
  Host h(3);
  VCHECK(lz.arm(h.p, 3, card.base, 0, kChunk));
  std::fflush(nullptr);
  const pid_t pid = ::fork();   // (the prepare handler reads every lazy chunk from the card first)
  if (pid == 0) {
    int bad = 0;
    for (uint64_t off = 0; off < 3 * kChunk; off += 4099) bad += h.p[off] != card.at(off);
    ::_exit(bad ? 1 : 0);
  }
  int status = -1;
  VCHECK(pid > 0 && ::waitpid(pid, &status, 0) == pid);
  VCHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
  VCHECK(lz.live() == 0 && card.reads == 3 && lz.stats().fork_fills == 3);
  lz.stop();
}

VTEST(lazy_chunks_of_the_memory_manager_are_forgotten_when_it_gives_them_back) {
  WriteWatch w;
  Card card(4 * kChunk);
  LazyPull lz;
  if (!lazy_here(w, lz, card)) return;
  backing::set_release_hook(&LazyPull::release_hook);
  MemoryManager mem(1ull << 30);
  const uint64_t a = mem.alloc(4 * kChunk);
  std::vector<uint8_t> ones(4 * kChunk, 1);
  mem.write(a, ones.data(), ones.size());
  const uint8_t* ptrs[4];
  VCHECK(mem.card_chunk_ptrs(a, 0, 4, ptrs) == 1);
  uint64_t armed = 0;
  for (uint64_t c = 0; c < 4; ++c)
    if (chunk_has_memory(ptrs[c]) && !(reinterpret_cast<uintptr_t>(ptrs[c]) & (kChunk - 1))) armed += lz.arm(ptrs[c], 1, card.base, c, kChunk);
  if (armed != 4) {
    std::printf("  (this build's chunks are not 64 KiB aligned heap memory: %llu of 4 made lazy)\n", static_cast<unsigned long long>(armed));
    for (uint64_t c = 0; c < 4; ++c) lz.cancel(ptrs[c], 1);
    mem.free(a);
    backing::set_release_hook(nullptr);
    lz.stop();
    return;
  }
  // a read through the memory manager sees the card's bytes, and only that chunk is read
  uint8_t got[16];
  mem.read(a + 2 * kChunk + 40, got, 16);
  VCHECK(std::memcmp(got, card.bytes.data() + 2 * kChunk + 40, 16) == 0 && card.reads == 1);
  // a fill that replaces a whole chunk gives its memory back unread
  const uint8_t seven = 7;
  mem.fill(a + kChunk, &seven, 1, kChunk);
  mem.read(a + kChunk + 5, got, 16);
  VCHECK(got[0] == 7 && got[15] == 7 && card.reads == 1);
  VCHECK(lz.live() == 2);
  // the allocation is freed with two chunks nobody read: never read, and the memory is zero for whoever gets it next
  mem.free(a);
  VCHECK(lz.live() == 0 && card.reads == 1);
  const uint64_t b = mem.alloc(4 * kChunk);
  const uint8_t one = 1;
  mem.write(b, &one, 1);
  mem.write(b + 3 * kChunk, &one, 1);
  std::vector<uint8_t> back(4 * kChunk, 0xFF);
  mem.read(b, back.data(), back.size());
  uint64_t nonzero = 0;
  for (uint8_t v : back) nonzero += v != 0;
  VCHECK(nonzero == 2 && card.reads == 1);
  mem.free(b);
  backing::set_release_hook(nullptr);
  lz.stop();
}

VTEST_MAIN
