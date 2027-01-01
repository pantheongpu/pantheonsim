// Round 27, patch 0066 (docs/turbo-jit-r27.md, vgpu/exec/turbo_counters.hpp): turbo skips the SASS executor's memory counters when nothing
// reads them, and keeps them otherwise; simple mode always keeps them. The results never change.
//
// One kernel for sm_86, two warps: every thread stores a word to shared memory, waits at a barrier, loads its neighbour's word from shared
// memory and a word from global memory, and stores nine words to global memory. Checked:
//   * the results, word by word, against what the kernel computes (the same in every mode);
//   * the instruction counters are kept in every mode;
//   * the memory counters (global and shared loads and stores, bytes, sectors, requests) are the kernel's exact numbers, or all zero, as
//     TEST_COUNTERS (set by CMake for each registration) says the mode wants: "kept" or "skipped";
//   * skip_rule() case by case (turbo or not, each reader).
// CMake runs it as is (simple: kept), in simple and turbo, turbo with the tier off and with the JIT on at once, and turbo with each reader
// (VGPU_COUNTERS, VGPU_COUNTERS_FILE, VGPU_TURBO_COUNTERS=1).
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "turbo_exec_test.hpp"
#include "vgpu/exec/turbo_counters.hpp"
#include "vtest.hpp"

using namespace vgpu;
using namespace exec_test;

namespace {

// Encodings from nvidia/tests/data/sass/sm_86.txt (the field layout of turbo_exec_test.hpp's word()).
Word sts(unsigned a, unsigned k, uint32_t off) { return word(0x000fe80000000800ull, 0x7388, 0, a, uint64_t{k} | uint64_t{off} << 8); }   // STS [Ra+off], Rk
Word lds(unsigned d, unsigned a, uint32_t off) { return word(0x000fe80000000800ull, 0x7984, d, a, uint64_t{off} << 8); }                // LDS Rd, [Ra+off]
Word ldg(unsigned d, unsigned a) { return word(0x000ea2000c1e1900ull, 0x7981, d, a, 0x04); }                                            // LDG.E Rd, [Ra.64]
Word bar() { return word(0x000fec0000000000ull, 0x7b1d, 0, 0, 0); }                                                                     // BAR.SYNC 0x0

constexpr uint32_t kThreads = 64;

std::vector<Word> kernel() {
  std::vector<Word> c;
  begin(c);                       // R0 tid, R14:R15 this thread's results, R1 noise
  c.push_back(shf_li(5, 0, 2));   // R5 = tid * 4
  c.push_back(sts(5, 1, 0));      // shared[tid] = R1
  c.push_back(bar());
  c.push_back(lds(2, 5, 4));      // R2 = shared[tid + 1] (0 past the last thread: shared memory starts zeroed)
  c.push_back(ldg(3, 14));        // R3 = the first word of this thread's results (the poison run() wrote)
  c.push_back(movi(4, 0));
  c.push_back(movi(5, 0));
  c.push_back(movi(6, 0));
  end(c);                         // R1..R9 stored: nine STG
  return c;
}

}  // namespace

VTEST(the_rule_skips_only_in_turbo_and_only_without_a_reader) {
  using exec::turbo_counters::skip_rule;
  VCHECK(!skip_rule(false, nullptr, nullptr, nullptr));
  VCHECK(!skip_rule(false, "0", "0", ""));
  VCHECK(skip_rule(true, nullptr, nullptr, nullptr));
  VCHECK(skip_rule(true, "0", "0", ""));
  VCHECK(skip_rule(true, "", "", ""));
  VCHECK(!skip_rule(true, "1", nullptr, nullptr));
  VCHECK(!skip_rule(true, nullptr, "1", nullptr));
  VCHECK(!skip_rule(true, nullptr, nullptr, "/tmp/counters.jsonl"));
  VCHECK(!skip_rule(true, "1", "1", "/tmp/x"));
}

VTEST(memory_counters_are_kept_or_skipped_as_the_mode_says_and_the_results_do_not_change) {
  const char* want = std::getenv("TEST_COUNTERS");
  const bool want_skip = want && std::strcmp(want, "skipped") == 0;
  VCHECK(exec::turbo_counters::skip_memory_counts() == want_skip);

  MemoryManager mem{1 << 24};
  const DeviceProfile prof = load_gpu("nvidia/a10");   // sm_86
  const std::string image = make_cubin(kernel());
  std::shared_ptr<sass::Module> mp = sass::load(reinterpret_cast<const uint8_t*>(image.data()), image.size(), mem, prof);
  sass::Module& m = *mp;
  const uint32_t words = kThreads * kStride / 4;
  const uint64_t out = mem.alloc(words * 4);
  const std::vector<uint32_t> poison(words, 0x5a5a5a5au);
  for (int round = 0; round < 3; ++round) {   // (the JIT registration compiles on the first launch and runs the generated code after)
    mem.write(out, poison.data(), words * 4);
    exec::LaunchConfig cfg;
    cfg.grid = {1, 1, 1};
    cfg.block = {kThreads, 1, 1};
    cfg.shared_bytes = (kThreads + 1) * 4;
    std::vector<uint8_t> arg(8);
    std::memcpy(arg.data(), &out, 8);
    const exec::LaunchStats st = sass::launch(m, "k", cfg, {arg}, mem, prof);
    std::vector<uint32_t> r(words);
    mem.read(out, r.data(), words * 4);
    const auto at = [&](uint32_t t, unsigned reg) { return r[t * kStride / 4 + reg]; };
    for (uint32_t t = 0; t < kThreads; ++t) {
      VCHECK_EQ(at(t, 2), t + 1 < kThreads ? at(t + 1, 1) : 0u);
      VCHECK_EQ(at(t, 3), 0x5a5a5a5au);
      for (unsigned reg = 4; reg <= 9; ++reg) VCHECK_EQ(at(t, reg), 0u);
    }
    VCHECK(st.instructions > 0);
    VCHECK(st.thread_instructions >= st.instructions * 32);
    VCHECK_EQ(st.warps, 2u);
    if (want_skip) {
      VCHECK_EQ(st.global_loads, 0u);
      VCHECK_EQ(st.global_stores, 0u);
      VCHECK_EQ(st.global_bytes_read, 0u);
      VCHECK_EQ(st.global_bytes_written, 0u);
      VCHECK_EQ(st.global_sectors, 0u);
      VCHECK_EQ(st.global_requests, 0u);
      VCHECK_EQ(st.shared_loads, 0u);
      VCHECK_EQ(st.shared_stores, 0u);
      VCHECK_EQ(st.shared_requests, 0u);
      VCHECK_EQ(st.shared_bank_conflicts, 0u);
    } else {
      VCHECK_EQ(st.global_loads, uint64_t{kThreads});
      VCHECK_EQ(st.global_stores, uint64_t{kThreads} * 9);
      VCHECK_EQ(st.global_bytes_read, uint64_t{kThreads} * 4);
      VCHECK_EQ(st.global_bytes_written, uint64_t{kThreads} * 9 * 4);
      VCHECK_EQ(st.global_requests, uint64_t{2} * 10);   // per warp: one LDG and nine STG
      VCHECK(st.global_sectors > 0);
      VCHECK_EQ(st.shared_loads, uint64_t{kThreads});
      VCHECK_EQ(st.shared_stores, uint64_t{kThreads});
      VCHECK_EQ(st.shared_requests, uint64_t{2} * 2);
      VCHECK_EQ(st.shared_bank_conflicts, 0u);   // consecutive words: no conflict
    }
  }
  mem.free(out);
  sass::unload(m, mem);
  std::printf("test_turbo_counters: memory counters %s (%s)\n", want_skip ? "skipped" : "kept", want ? want : "TEST_COUNTERS unset: kept");
}

VTEST_MAIN
