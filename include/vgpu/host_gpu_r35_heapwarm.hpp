// Round 35 part E (patch 0149, docs/gptoss-r35.md): VGPU_HOST_GPU_HEAPWARM, the main heap's free top kept faulted in by a helper thread.
//
// Why: with VGPU_HOST_GPU_PARSEAHEAD's pick (patch 0122, on by default since round 34) the request thread no longer decompresses every PTX image
// of a fatbin; that work used to raise the main heap's (brk) high-water mark with touched pages, which later allocations reused. Without it the
// heap grows into fresh pages in the requests themselves: gpt-oss:20b's 483a request took ~3,000 more page faults on its thread (a D2H copy's
// destination, cuBLAS staging, the parser's vectors), +2.6 ms. This takes those faults off the request thread instead of putting the work back.
//
// What it does (turbo mode, read through r28_env, on when not set from round 35): once, M_TOP_PAD is set to `pad` (so the break grows `pad` past
// what an allocation needs, and a trim keeps `pad`), and a detached helper thread looks at the break every `period`: when it has moved, it asks the
// kernel to fault in [break - pad, break) writable (madvise MADV_POPULATE_WRITE), less what an earlier pass already did (`warm_hi`, lowered when
// the break goes down), in pieces of `kPiece` so that the heap's own growth (brk takes the mm lock for writing) never waits long behind a pass.
// That writes nothing: the pages' contents (zero for pages never
// touched, the allocator's for the rest) are unchanged, so no byte any program or kernel computes can differ. A kernel without MADV_POPULATE_WRITE
// (before Linux 5.14) answers EINVAL: the helper stops and nothing else changes. A pad set by the user (MALLOC_TOP_PAD_ or glibc.malloc.top_pad
// in GLIBC_TUNABLES) is left as it is, and VGPU_HOST_HEAP=0 (the simulator's own heap tuning off) turns this off too.
//   VGPU_HOST_GPU_HEAPWARM        on unless "0" (r28_env; VGPU_HOST_GPU_DEFAULTS=0 turns it off)
//   VGPU_HOST_GPU_HEAPWARM_MIB    the pad and the range faulted in (default 128; 1..1024). 32 left the helper faulting in during gpt-oss:20b's
//                                 483a request (break moves 15 vs 5) and kept ~3 ms of the loss; 128 absorbs the requests' growth ahead of them
//   VGPU_HOST_GPU_HEAPWARM_US     the helper's period (default 2000; 200..1000000)
//   VGPU_HOST_GPU_HEAPWARM_DELAY_MS  how long the helper waits before its first look (default 1000; 0..600000). Ollama's server start runs six
//                                 short device-discovery processes (llama-server --list-devices, gpu-discover; each under 0.4 s); with no wait
//                                 each faulted in a whole pad and the server took 130 ms longer to answer (128 MiB pad).
// The line `host_gpu_heapwarm:` at exit gives the polls, the moves of the break seen, the MiB asked to fault in and the helper's time in madvise.
#pragma once

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>

#if defined(__linux__) && defined(__GLIBC__)
#include <malloc.h>
#include <sys/mman.h>
#include <unistd.h>
#define VGPU_R35HW_LINUX 1
#endif

#include "vgpu/host_gpu_r28_defaults.hpp"   // r28_env

#ifndef MADV_POPULATE_WRITE
#define MADV_POPULATE_WRITE 23
#endif

namespace vgpu::hostgpu::r35hw {

inline bool on_value(const char* v) { return v && *v && !(v[0] == '0' && !v[1]) && std::strcmp(v, "off") != 0; }
// A number in [lo, hi], or `def` when not set or not a number.
inline uint64_t number(const char* v, uint64_t def, uint64_t lo, uint64_t hi) {
  if (!v || !*v) return def;
  char* end = nullptr;
  const unsigned long long n = std::strtoull(v, &end, 10);
  if (end == v || *end) return def;
  return std::clamp<uint64_t>(n, lo, hi);
}
inline uint64_t pad_bytes(const char* mib) { return number(mib, 128, 1, 1024) << 20; }
inline uint64_t period_us(const char* us) { return number(us, 2000, 200, 1000000); }
inline uint64_t delay_ms(const char* ms) { return number(ms, 1000, 0, 600000); }
// Whether the user set the top pad themselves (the environment glibc reads at start).
inline bool user_pad(const char* top_pad_env, const char* tunables) {
  return (top_pad_env && *top_pad_env) || (tunables && std::strstr(tunables, "glibc.malloc.top_pad"));
}

// The page-aligned range to fault in for a break at `brk`: [brk - pad, brk), not below `lo` (the heap's start as first seen). Empty: lo >= brk.
struct Range {
  uint64_t begin = 0, end = 0;
  uint64_t bytes() const { return end > begin ? end - begin : 0; }
};
inline Range warm_range(uint64_t brk, uint64_t lo, uint64_t pad, uint64_t page) {
  Range r;
  if (!page || brk <= lo) return r;
  r.end = brk & ~(page - 1);
  const uint64_t want = r.end > pad ? r.end - pad : 0;
  r.begin = std::max(want, lo);
  r.begin = (r.begin + page - 1) & ~(page - 1);
  if (r.begin >= r.end) r.begin = r.end = 0;
  return r;
}

// The part of warm_range(brk, lo, pad, page) not faulted in yet: everything below `warm_hi` (the end of the last pass, kept no higher than the
// break) was. Pages a trim gave back and a regrowth past `warm_hi` took again between two looks are missed: slower, never different.
inline Range next_range(uint64_t brk, uint64_t lo, uint64_t warm_hi, uint64_t pad, uint64_t page) {
  return warm_range(brk, std::max(lo, std::min(warm_hi, brk)), pad, page);
}
inline constexpr uint64_t kPiece = 4ull << 20;   // (one madvise call: 4 MiB, ~1,000 pages)
// (round 38 part Z, patch 0235: the first look finds a whole pad to fault in, a fixed time after the start, often in the middle of a request: at full pace
// it held one driver call of that request up for 4 to 11 ms. It goes in small pieces with a pause after each; a growth found later keeps the full pace)
inline constexpr uint64_t kFirstPiece = 256ull << 10;
inline constexpr uint64_t kFirstPauseUs = 200;
inline uint64_t piece_bytes(bool first) { return first ? kFirstPiece : kPiece; }

struct Stats {
  std::atomic<uint64_t> polls{0}, moves{0}, asked_bytes{0}, populate_ns{0}, failed{0};
  std::atomic<int> state{0};   // 0 not started, 1 running, 2 stopped (the kernel refused), 3 off
  uint64_t pad = 0, period = 0, delay = 0;
  bool pad_set = false;
};
inline Stats& stats() {
  static Stats* const s = new Stats;   // (never destroyed: the helper may still read it while the process exits)
  return *s;
}

inline bool switch_on() { return on_value(r28_env("VGPU_HOST_GPU_HEAPWARM")); }

// Started once a process, from the host-GPU runtime's first device in turbo mode. A forked child has no helper (threads do not survive fork).
inline void start() {
  static std::once_flag once;
  std::call_once(once, [] {
    Stats& s = stats();
#ifdef VGPU_R35HW_LINUX
    if (!switch_on()) { s.state = 3; return; }
    if (const char* e = std::getenv("VGPU_HOST_HEAP"); e && e[0] == '0' && !e[1]) { s.state = 3; return; }
    s.pad = pad_bytes(std::getenv("VGPU_HOST_GPU_HEAPWARM_MIB"));
    s.period = period_us(std::getenv("VGPU_HOST_GPU_HEAPWARM_US"));
    s.delay = delay_ms(std::getenv("VGPU_HOST_GPU_HEAPWARM_DELAY_MS"));
    if (!user_pad(std::getenv("MALLOC_TOP_PAD_"), std::getenv("GLIBC_TUNABLES")))
      s.pad_set = ::mallopt(M_TOP_PAD, static_cast<int>(s.pad)) == 1;
    const uint64_t page = static_cast<uint64_t>(::sysconf(_SC_PAGESIZE));
    const uint64_t lo = reinterpret_cast<uint64_t>(::sbrk(0));
    s.state = 1;
    std::thread([page, lo] {
      Stats& st = stats();
      uint64_t last = 0, warm_hi = 0;
      std::this_thread::sleep_for(std::chrono::milliseconds(st.delay));
      for (;;) {
        std::this_thread::sleep_for(std::chrono::microseconds(st.period));
        ++st.polls;
        const uint64_t brk = reinterpret_cast<uint64_t>(::sbrk(0));
        if (brk == last) continue;
        const bool first = last == 0;
        last = brk;
        ++st.moves;
        const Range r = next_range(brk, lo, warm_hi, st.pad, page);
        warm_hi = std::min(warm_hi, brk);
        if (!r.bytes()) continue;
        const auto t0 = std::chrono::steady_clock::now();
        const uint64_t piece = piece_bytes(first);
        for (uint64_t a = r.begin; a < r.end; a += piece) {
          const uint64_t n = std::min(piece, r.end - a);
          if (::madvise(reinterpret_cast<void*>(a), n, MADV_POPULATE_WRITE) == 0) {
            st.asked_bytes += n;
            warm_hi = a + n;
            if (first) std::this_thread::sleep_for(std::chrono::microseconds(kFirstPauseUs));
          } else if (errno == EINVAL) {   // (no MADV_POPULATE_WRITE in this kernel: stop)
            st.state = 2;
            return;
          } else {
            ++st.failed;   // (ENOMEM: the heap shrank under the call; the next move starts again from here)
            break;
          }
        }
        st.populate_ns += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
      }
    }).detach();
#else
    s.state = 3;
#endif
  });
}

inline void summary() {
  const Stats& s = stats();
  if (s.state.load() == 0) return;
  std::fprintf(stderr, "host_gpu_heapwarm: on=%d state=%d pad_mib=%llu pad_set=%d period_us=%llu delay_ms=%llu polls=%llu moves=%llu asked_mib=%.1f populate_s=%.6f failed=%llu\n",
               s.state.load() == 1 || s.state.load() == 2 ? 1 : 0, s.state.load(), static_cast<unsigned long long>(s.pad >> 20), s.pad_set ? 1 : 0,
               static_cast<unsigned long long>(s.period), static_cast<unsigned long long>(s.delay), static_cast<unsigned long long>(s.polls.load()),
               static_cast<unsigned long long>(s.moves.load()),
               static_cast<double>(s.asked_bytes.load()) / (1 << 20), static_cast<double>(s.populate_ns.load()) * 1e-9,
               static_cast<unsigned long long>(s.failed.load()));
}

}  // namespace vgpu::hostgpu::r35hw
