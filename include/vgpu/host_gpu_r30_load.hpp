// Round 30 part E (patch 0104, docs/load-r30.md): a program's weight load under turbo with a card, faster.
//
// A model's load is, for the simulator, a long run of large host-to-device copies (cudaMemcpy of each tensor from the program's buffer, often a
// mapped file). Before this patch each copy was one thread writing the program's bytes into the simulator's memory (a 64 KiB chunk made real and
// zeroed, then filled, for every 64 KiB), and the first launch on the card then pushed all of it again (read back from the simulator's memory,
// through pinned staging, to the card). With VGPU_HOST_GPU_WLOAD=1 (off unless set):
//
//   direct  a large copy into a fresh allocation, while every kernel goes to the card (VGPU_HOST_GPU_ALL), goes straight from the program's buffer to
//           the card: the program's bytes are read by several threads into pinned blocks, each block copied to the card while the next is read. The
//           chunks it covers whole become the card's alone (Where::Card), exactly the state a launch on the card leaves; the simulator never holds them
//           (no host memory, no second copy), and a later access from the simulator's side pulls them through the gate, as after any launch.
//   par     a large copy that goes into the simulator's memory is written by several threads, each a run of whole chunks.
//
// VGPU_HOST_GPU_WLOAD=direct or =par turns on one of the two (for A/B runs); VGPU_HOST_GPU_WLOAD_THREADS (default: min(16, the CPUs the process may
// use), round 30 fold: 27.3 s against 33.8 s cold on 16 vCPUs with 8; it was 8) and VGPU_HOST_GPU_WLOAD_MIN (bytes, default 4 MiB: smaller copies go
// as before) shape them. Round 30 fold (docs/fold-r30.md): WLOAD reads "1" when not set while VGPU_HOST_GPU_ALL is on (0090's kR29DefaultWith), not
// under VGPU_HOST_GPU_DEFAULTS=0; a set value wins.
// No driver, no device in this header: what is decided, unit tested (tests/unit/test_turbo_load_r30.cpp).
#pragma once

#include <sched.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "vgpu/host_gpu_r28_defaults.hpp"

namespace vgpu::hostgpu::r30load {

struct Switch {
  bool direct = false, par = false;
  unsigned threads = 8;   // (parse: min(16, cpus) unless VGPU_HOST_GPU_WLOAD_THREADS)
  uint64_t min_bytes = 4ull << 20;
};
// The thread count when VGPU_HOST_GPU_WLOAD_THREADS is not set (or out of range): min(16, cpus), at least 1. (round 30 fold)
inline unsigned default_threads(unsigned cpus) { return std::max(1u, std::min(16u, cpus)); }
// The CPUs this process may run on (its affinity mask); 8 when it cannot be read.
inline unsigned usable_cpus() {
  cpu_set_t set;
  CPU_ZERO(&set);
  if (sched_getaffinity(0, sizeof set, &set) != 0) return 8;
  const int n = CPU_COUNT(&set);
  return n > 0 ? static_cast<unsigned>(n) : 8;
}
// The switch from its texts (null: not set). Anything but "1", "direct" and "par" is off. `cpus`: what usable_cpus() says.
inline Switch parse(const char* v, const char* threads, const char* min_bytes, unsigned cpus = 8) {
  Switch s;
  s.threads = default_threads(cpus);
  if (v && std::strcmp(v, "1") == 0) s.direct = s.par = true;
  else if (v && std::strcmp(v, "direct") == 0) s.direct = true;
  else if (v && std::strcmp(v, "par") == 0) s.par = true;
  if (threads && *threads) {
    const long t = std::strtol(threads, nullptr, 10);
    if (t >= 1 && t <= 64) s.threads = static_cast<unsigned>(t);
  }
  if (min_bytes && *min_bytes) {
    char* end = nullptr;
    const unsigned long long m = std::strtoull(min_bytes, &end, 10);
    if (end && !*end && m >= (64ull << 10)) s.min_bytes = m;
  }
  return s;
}
inline const Switch& sw() {
  static const Switch s = parse(r28_env("VGPU_HOST_GPU_WLOAD"), std::getenv("VGPU_HOST_GPU_WLOAD_THREADS"), std::getenv("VGPU_HOST_GPU_WLOAD_MIN"), usable_cpus());
  return s;
}

inline constexpr uint64_t kChunk = 64ull << 10;   // (the memory manager's chunk, vgpu/memory.hpp kChunkSize)

// The chunks of the allocation [base, base + size) that [dst, dst + len) covers whole (a chunk's end is cut at the allocation's end). False: none.
inline bool whole_chunks(uint64_t base, uint64_t size, uint64_t dst, uint64_t len, uint64_t* first, uint64_t* last) {
  if (!len || dst < base || dst - base >= size || len > size - (dst - base)) return false;
  const uint64_t lo = dst - base, hi = lo + len;   // [lo, hi) inside [0, size)
  const uint64_t f = (lo + kChunk - 1) / kChunk;   // first chunk starting at or after lo
  const uint64_t l_end = hi == size ? (size + kChunk - 1) / kChunk : hi / kChunk;   // one past the last chunk ending at or before hi
  if (l_end <= f) return false;
  *first = f;
  *last = l_end - 1;
  return true;
}

// Piece i of n of a copy of `len` bytes, cut at multiples of `align` (the last piece takes the rest). [*lo, *hi).
inline void piece(uint64_t len, unsigned n, unsigned i, uint64_t align, uint64_t* lo, uint64_t* hi) {
  const uint64_t units = (len + align - 1) / align;
  const uint64_t per = (units + n - 1) / n;
  *lo = std::min(len, per * i * align);
  *hi = std::min(len, per * (i + 1) * align);
}

// How many threads a copy of `len` bytes uses: one per `slice` bytes at least, at most `threads`.
inline unsigned threads_for(uint64_t len, unsigned threads, uint64_t slice) {
  const uint64_t by_size = slice ? len / slice : 1;
  return static_cast<unsigned>(std::max<uint64_t>(1, std::min<uint64_t>(threads, by_size)));
}

// What the runtime is when a direct copy is asked for.
struct Ask {
  bool direct = false, turbo = false, resident = false, all = false;
  bool verify = false, dead = false, sample_copy = false, one_device = false;
  uint64_t len = 0, min_bytes = 0;
};
inline bool direct_wanted(const Ask& a) {
  return a.direct && a.turbo && a.resident && a.all && !a.verify && !a.dead && !a.sample_copy && a.one_device && a.len >= a.min_bytes;
}

// ---- the shim's calls (nvidia/src/runtime_api.cpp cudaMemcpy_body), answered by the host-GPU runtime (src/runtime/host_gpu_r30_load.inc) ----
// A host-to-device copy into `mem`: true when it was made (straight to the card, or into the simulator's memory by several threads); false: nothing
// was done, and the caller copies the old way.
bool write(void* mem, uint64_t dst, const void* src, uint64_t len);
// The parallel path's counts (copies, bytes), for the summary line.
uint64_t par_calls();
uint64_t par_bytes();

}  // namespace vgpu::hostgpu::r30load
