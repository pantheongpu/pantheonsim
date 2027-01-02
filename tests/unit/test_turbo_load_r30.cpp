// Round 30 part E (patch 0104, docs/load-r30.md): what VGPU_HOST_GPU_WLOAD decides without a driver or a card (the switch, which chunks a copy covers
// whole, how a copy is cut between threads, when the direct path is wanted), and the memory manager's side of the parallel path: when a write may be
// split, and that a write split over threads leaves the bytes one write leaves. The direct path itself is tested with the stand-in driver
// (nvidia/tests/e2e/run_host_gpu_stub.sh, step 104).
#include <cstdint>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "vgpu/host_gpu_r30_load.hpp"
#include "vgpu/memory.hpp"
#include "vtest.hpp"

using namespace vgpu;
using namespace vgpu::hostgpu::r30load;

VTEST(the_switch_takes_one_direct_or_par_and_nothing_else) {
  VCHECK(!parse(nullptr, nullptr, nullptr).direct && !parse(nullptr, nullptr, nullptr).par);
  VCHECK(!parse("0", nullptr, nullptr).direct && !parse("0", nullptr, nullptr).par);
  VCHECK(!parse("on", nullptr, nullptr).direct && !parse("", nullptr, nullptr).par);
  VCHECK(parse("1", nullptr, nullptr).direct && parse("1", nullptr, nullptr).par);
  VCHECK(parse("direct", nullptr, nullptr).direct && !parse("direct", nullptr, nullptr).par);
  VCHECK(!parse("par", nullptr, nullptr).direct && parse("par", nullptr, nullptr).par);
  VCHECK_EQ(parse("1", nullptr, nullptr).threads, 8u);
  VCHECK_EQ(parse("1", "16", nullptr).threads, 16u);
  VCHECK_EQ(parse("1", "0", nullptr).threads, 8u);     // (out of range: the default)
  VCHECK_EQ(parse("1", "999", nullptr).threads, 8u);
  VCHECK_EQ(parse("1", nullptr, nullptr).min_bytes, 4ull << 20);
  VCHECK_EQ(parse("1", nullptr, "1048576").min_bytes, 1ull << 20);
  VCHECK_EQ(parse("1", nullptr, "12x").min_bytes, 4ull << 20);
  VCHECK_EQ(parse("1", nullptr, "100").min_bytes, 4ull << 20);   // (below a chunk: the default)
}

// (round 30 fold, docs/fold-r30.md) Threads when VGPU_HOST_GPU_WLOAD_THREADS is not set: min(16, the CPUs the process may use); a set value wins.
VTEST(the_default_thread_count_follows_the_cpus) {
  VCHECK_EQ(default_threads(32), 16u);
  VCHECK_EQ(default_threads(16), 16u);
  VCHECK_EQ(default_threads(8), 8u);
  VCHECK_EQ(default_threads(4), 4u);
  VCHECK_EQ(default_threads(0), 1u);
  VCHECK_EQ(parse("1", nullptr, nullptr, 32).threads, 16u);
  VCHECK_EQ(parse("1", nullptr, nullptr, 6).threads, 6u);
  VCHECK_EQ(parse("1", "8", nullptr, 32).threads, 8u);     // (the user's value wins)
  VCHECK_EQ(parse("1", "24", nullptr, 4).threads, 24u);
  VCHECK_EQ(parse("1", "0", nullptr, 32).threads, 16u);    // (out of range: the default)
  VCHECK(usable_cpus() >= 1);
}

// (round 30 fold) WLOAD under the 0090 defaults: "1" when not set while VGPU_HOST_GPU_ALL is on; nothing without ALL or under DEFAULTS=0; a set value wins.
VTEST(on_with_all_under_the_defaults) {
  static std::map<std::string, std::string> e;
  const auto get = [](const char* n) -> const char* { const auto it = e.find(n); return it == e.end() ? nullptr : it->second.c_str(); };
  e = {};
  VCHECK(vgpu::hostgpu::r28_env_with("VGPU_HOST_GPU_WLOAD", get) == nullptr);
  e = {{"VGPU_HOST_GPU_ALL", "1"}};
  VCHECK(parse(vgpu::hostgpu::r28_env_with("VGPU_HOST_GPU_WLOAD", get), nullptr, nullptr).direct);
  VCHECK(parse(vgpu::hostgpu::r28_env_with("VGPU_HOST_GPU_WLOAD", get), nullptr, nullptr).par);
  e = {{"VGPU_HOST_GPU_ALL", "1"}, {"VGPU_HOST_GPU_DEFAULTS", "0"}};
  VCHECK(vgpu::hostgpu::r28_env_with("VGPU_HOST_GPU_WLOAD", get) == nullptr);
  e = {{"VGPU_HOST_GPU_ALL", "1"}, {"VGPU_HOST_GPU_WLOAD", "0"}};
  VCHECK(!parse(vgpu::hostgpu::r28_env_with("VGPU_HOST_GPU_WLOAD", get), nullptr, nullptr).direct);
  e = {{"VGPU_HOST_GPU_DEFAULTS", "0"}, {"VGPU_HOST_GPU_WLOAD", "par"}};
  VCHECK(parse(vgpu::hostgpu::r28_env_with("VGPU_HOST_GPU_WLOAD", get), nullptr, nullptr).par);
}

VTEST(whole_chunks_are_the_ones_the_copy_covers_to_their_end) {
  uint64_t f = 9, l = 9;
  const uint64_t B = 1 << 20, K = kChunk;
  VCHECK(whole_chunks(B, 10 * K, B, 10 * K, &f, &l) && f == 0 && l == 9);   // the whole allocation
  VCHECK(whole_chunks(B, 10 * K + 100, B, 10 * K + 100, &f, &l) && f == 0 && l == 10);   // a short last chunk, to the allocation's end
  VCHECK(whole_chunks(B, 10 * K, B + 1, 10 * K - 1, &f, &l) && f == 1 && l == 9);   // the first chunk is cut
  VCHECK(whole_chunks(B, 10 * K, B, 10 * K - 1, &f, &l) && f == 0 && l == 8);       // the last chunk is cut
  VCHECK(whole_chunks(B, 10 * K, B + K / 2, 2 * K, &f, &l) && f == 1 && l == 1);
  VCHECK(!whole_chunks(B, 10 * K, B + 1, K, &f, &l));     // inside two chunks, none whole
  VCHECK(!whole_chunks(B, 10 * K, B + 1, 10, &f, &l));
  VCHECK(!whole_chunks(B, 10 * K, B, 11 * K, &f, &l));    // past the allocation
  VCHECK(!whole_chunks(B, 10 * K, B - 1, K, &f, &l));     // before it
  VCHECK(!whole_chunks(B, 10 * K, B, 0, &f, &l));
}

VTEST(pieces_cover_the_copy_once_at_the_alignment) {
  for (uint64_t len : {1ull, 4095ull, 4096ull, 1000000ull, 64ull << 20, (64ull << 20) + 12345}) {
    for (unsigned n : {1u, 3u, 8u, 16u}) {
      uint64_t at = 0;
      for (unsigned i = 0; i < n; ++i) {
        uint64_t lo = 0, hi = 0;
        piece(len, n, i, 4096, &lo, &hi);
        VCHECK(lo <= hi);
        if (hi > lo) {
          VCHECK_EQ(lo, at);
          VCHECK(lo % 4096 == 0);
          at = hi;
        }
      }
      VCHECK_EQ(at, len);
    }
  }
  VCHECK_EQ(threads_for(1 << 20, 8, 4 << 20), 1u);
  VCHECK_EQ(threads_for(16 << 20, 8, 4 << 20), 4u);
  VCHECK_EQ(threads_for(1ull << 30, 8, 4 << 20), 8u);
}

VTEST(the_direct_path_only_in_turbo_with_every_kernel_on_the_card) {
  Ask a;
  a.direct = a.turbo = a.resident = a.all = a.one_device = true;
  a.len = 8 << 20, a.min_bytes = 4 << 20;
  VCHECK(direct_wanted(a));
  Ask b = a; b.direct = false; VCHECK(!direct_wanted(b));
  b = a; b.turbo = false; VCHECK(!direct_wanted(b));
  b = a; b.resident = false; VCHECK(!direct_wanted(b));
  b = a; b.all = false; VCHECK(!direct_wanted(b));
  b = a; b.verify = true; VCHECK(!direct_wanted(b));
  b = a; b.dead = true; VCHECK(!direct_wanted(b));
  b = a; b.sample_copy = true; VCHECK(!direct_wanted(b));
  b = a; b.one_device = false; VCHECK(!direct_wanted(b));
  b = a; b.len = (4 << 20) - 1; VCHECK(!direct_wanted(b));
}

VTEST(a_write_split_over_threads_leaves_the_bytes_of_one_write) {
  MemoryManager one{1ull << 28}, split{1ull << 28};
  std::mt19937_64 rng(30);
  for (uint64_t size : {uint64_t(5) << 20, (uint64_t(9) << 20) + 777, uint64_t(64) << 10}) {
    const uint64_t a = one.alloc(size), b = split.alloc(size);
    VCHECK(split.write_parallel_ok(b, size));
    std::vector<uint8_t> src(size);
    for (auto& x : src) x = static_cast<uint8_t>(rng());
    std::memset(src.data() + size / 3, 0, size / 5);   // (a stretch of zeros: chunks that stay untouched in one write)
    const uint64_t off = 333, len = size - 333 - 17;
    one.write(a + off, src.data() + off, len);
    const unsigned t = 7;
    std::vector<std::thread> th;
    const uint64_t head = (kChunk - (b + off) % kChunk) % kChunk;
    for (unsigned i = 0; i < t; ++i)
      th.emplace_back([&, i] {
        uint64_t lo = 0, hi = 0;
        piece(len - head, t, i, kChunk, &lo, &hi);
        lo += head, hi += head;
        if (i == 0) lo = 0;
        if (hi > lo) split.write(b + off + lo, src.data() + off + lo, hi - lo);
      });
    for (auto& x : th) x.join();
    std::vector<uint8_t> ra(size), rb(size);
    one.read(a, ra.data(), size);
    split.read(b, rb.data(), size);
    VCHECK(ra == rb);
  }
}

VTEST(a_write_is_not_split_outside_one_allocation) {
  MemoryManager mm{1ull << 28};
  const uint64_t a = mm.alloc(1 << 20);
  VCHECK(mm.write_parallel_ok(a, 1 << 20));
  VCHECK(!mm.write_parallel_ok(a, (1 << 20) + 1));
  VCHECK(!mm.write_parallel_ok(a + 4096, 1 << 20));
  VCHECK(!mm.write_parallel_ok(a, 0));
  VCHECK(!mm.write_parallel_ok(a - 4096, 4096));
  mm.card_resident_count().fetch_add(1);   // (a card copy of some allocation: the gate is asked, on the calling thread)
  VCHECK(!mm.write_parallel_ok(a, 1 << 20));
  mm.card_resident_count().fetch_sub(1);
  VCHECK(mm.write_parallel_ok(a, 1 << 20));
}

VTEST_MAIN
