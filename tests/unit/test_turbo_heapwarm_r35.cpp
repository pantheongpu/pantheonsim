// Round 35 part E (patch 0149, docs/gptoss-r35.md): VGPU_HOST_GPU_HEAPWARM without a driver or a card: the switch (on when not set, "0"/"off" and
// VGPU_HOST_GPU_DEFAULTS=0 turn it off), the numbers' bounds, a user's top pad left alone, the range faulted in, and the helper itself on this
// process's heap: it faults in the pad after the break moves, and the heap's bytes are the same before and after.
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#include "vgpu/host_gpu_r35_heapwarm.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu::r35hw;

VTEST(the_switch_reads_through_r28_env) {
  unsetenv("VGPU_HOST_GPU_HEAPWARM");
  unsetenv("VGPU_HOST_GPU_DEFAULTS");
  VCHECK(switch_on());
  setenv("VGPU_HOST_GPU_HEAPWARM", "0", 1);
  VCHECK(!switch_on());
  setenv("VGPU_HOST_GPU_HEAPWARM", "off", 1);
  VCHECK(!switch_on());
  setenv("VGPU_HOST_GPU_HEAPWARM", "1", 1);
  VCHECK(switch_on());
  unsetenv("VGPU_HOST_GPU_HEAPWARM");
  setenv("VGPU_HOST_GPU_DEFAULTS", "0", 1);
  VCHECK(!switch_on());
  setenv("VGPU_HOST_GPU_HEAPWARM", "1", 1);
  VCHECK(switch_on());
  unsetenv("VGPU_HOST_GPU_HEAPWARM");
  unsetenv("VGPU_HOST_GPU_DEFAULTS");
}

VTEST(numbers_and_the_users_pad) {
  VCHECK(pad_bytes(nullptr) == (128ull << 20));
  VCHECK(pad_bytes("") == (128ull << 20));
  VCHECK(pad_bytes("x") == (128ull << 20));
  VCHECK(pad_bytes("12x") == (128ull << 20));
  VCHECK(pad_bytes("0") == (1ull << 20));
  VCHECK(pad_bytes("64") == (64ull << 20));
  VCHECK(pad_bytes("99999") == (1024ull << 20));
  VCHECK(period_us(nullptr) == 2000);
  VCHECK(period_us("5") == 200);
  VCHECK(period_us("5000") == 5000);
  VCHECK(delay_ms(nullptr) == 1000);
  VCHECK(delay_ms("0") == 0);
  VCHECK(delay_ms("9999999") == 600000);
  VCHECK(!user_pad(nullptr, nullptr));
  VCHECK(!user_pad("", "glibc.malloc.trim_threshold=1"));
  VCHECK(user_pad("1048576", nullptr));
  VCHECK(user_pad(nullptr, "glibc.malloc.mmap_threshold=1:glibc.malloc.top_pad=4096"));
}

VTEST(the_range) {
  const uint64_t pg = 4096;
  Range r = warm_range(0x100000 + 100, 0x10000, 0x8000, pg);   // (break not page aligned: up to its page)
  VCHECK(r.end == 0x100000 && r.begin == 0x100000 - 0x8000 && r.bytes() == 0x8000);
  r = warm_range(0x12000, 0x10000, 0x8000, pg);   // (not below the heap's start)
  VCHECK(r.begin == 0x10000 && r.end == 0x12000);
  r = warm_range(0x10000, 0x10000, 0x8000, pg);
  VCHECK(r.bytes() == 0);
  r = warm_range(0x8000, 0x10000, 0x8000, pg);
  VCHECK(r.bytes() == 0);
  r = warm_range(0x10800, 0x10100, 0x8000, pg);   // (start rounded up past the break's page: empty)
  VCHECK(r.bytes() == 0);
  r = warm_range(0x5000, 0, 0x8000, pg);   // (pad past zero)
  VCHECK(r.begin == 0 && r.end == 0x5000);
  VCHECK(warm_range(0x100000, 0, 0x8000, 0).bytes() == 0);
}

VTEST(the_next_range_skips_what_was_done) {
  const uint64_t pg = 4096;
  Range r = next_range(0x100000, 0x10000, 0, 0x8000, pg);   // (nothing done yet: the whole range)
  VCHECK(r.begin == 0x100000 - 0x8000 && r.end == 0x100000);
  r = next_range(0x102000, 0x10000, 0x100000, 0x8000, pg);   // (the break moved 2 pages: only those)
  VCHECK(r.begin == 0x100000 && r.end == 0x102000);
  r = next_range(0x100000, 0x10000, 0x100000, 0x8000, pg);   // (no move past what was done: nothing)
  VCHECK(r.bytes() == 0);
  r = next_range(0x0f0000, 0x10000, 0x100000, 0x8000, pg);   // (the break went down: nothing above it, nothing again below)
  VCHECK(r.bytes() == 0);
  r = next_range(0x200000, 0x10000, 0x100000, 0x8000, pg);   // (a jump past the pad: the pad only)
  VCHECK(r.begin == 0x200000 - 0x8000 && r.end == 0x200000);
}

#if defined(__linux__) && defined(__GLIBC__)
// The helper on this process's own heap: a run of allocations under the mmap threshold moves the break; the helper sees the move and faults in
// up to the pad (asked_mib grows) unless the kernel has no MADV_POPULATE_WRITE (state 2). Every byte written before is read back the same.
VTEST(the_helper_faults_in_and_writes_nothing) {
  setenv("VGPU_HOST_GPU_HEAPWARM_MIB", "8", 1);
  setenv("VGPU_HOST_GPU_HEAPWARM_US", "200", 1);
  setenv("VGPU_HOST_GPU_HEAPWARM_DELAY_MS", "0", 1);
  mallopt(M_MMAP_THRESHOLD, 32 << 20);   // (as the simulator's own heap tuning: these come from the brk heap)
  start();
  VCHECK(stats().state.load() == 1 || stats().state.load() == 2);
  VCHECK(stats().pad == (8ull << 20));
  std::vector<unsigned char*> blocks;
  for (int i = 0; i < 24; ++i) {
    auto* b = static_cast<unsigned char*>(std::malloc(1 << 20));
    VCHECK(b != nullptr);
    for (size_t j = 0; j < (1u << 20); j += 997) b[j] = static_cast<unsigned char>(i * 31 + j);
    blocks.push_back(b);
  }
  for (int w = 0; w < 400 && stats().asked_bytes.load() == 0 && stats().state.load() == 1; ++w) std::this_thread::sleep_for(std::chrono::milliseconds(5));
  VCHECK(stats().polls.load() > 0);
  if (stats().state.load() == 1) VCHECK(stats().asked_bytes.load() > 0);
  for (int i = 0; i < 24; ++i)
    for (size_t j = 0; j < (1u << 20); j += 997) VCHECK(blocks[i][j] == static_cast<unsigned char>(i * 31 + j));
  for (auto* b : blocks) std::free(b);
  summary();
}
#endif

VTEST_MAIN
