// Round 28 part T (patch 0076, docs/fusion-r28.md): the CPU side of vgpu/host_gpu_r28_fusion.hpp. A launch of one of ggml-cuda's fused kernels whose
// output overlaps its input, about to run on the CPU side in turbo mode (the interpreter, a host path, or the simulator's half of a verify run), is
// run on a private copy of that input: the bytes are read from simulated memory as a device-to-device copy reads them (through the card gate, so
// what the card alone holds comes back first), written to a scratch allocation of the device, and the launch runs with the input's pointer replaced.
//
// The scratch allocation is one per device (MemoryManager), made at the first such launch and kept: the allocator never reuses an address, so one
// per launch would grow the address range the card mirrors. It starts with 16 bytes of a mark that are checked before every use, so that after a
// device reset (free_all) an allocation of the program's at the same address is never written: the scratch is then made again.
// It counts against the device's memory (kScratchBytes, 64 KiB at first, doubled when a copy needs more) and is a live allocation at exit.
#pragma once

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "vgpu/host_gpu_r28_fusion.hpp"
#include "vgpu/memory.hpp"

namespace vgpu::r28fusion {

// VGPU_HOST_GPU_FUSION_COUNTS=<file>: the counters below, kept live in a shared file of 64-bit words (made if missing, 4096 bytes), for a process that
// ends without its summary lines (Ollama's runner is ended by its server) and for a script that reads them between requests. Unset: nothing is counted
// there. kLaunches counts every launch Device::launch is given, whatever the mode and the switch (the program's launches; a card graph's replay is
// one cudaGraphLaunch and is not seen there).
enum Count : int { kLaunches, kCpuSeen, kCpuOverlaps, kCpuCopies, kCpuCopiedBytes, kCpuRefused, kCardSeen, kCardOverlaps, kCardCopies, kCardCopiedBytes, kCardKept, kGraphCopyNodes,
                   kCardFailed, kCountN };
inline std::atomic<uint64_t>* counts_file() {
  static std::atomic<uint64_t>* const p = []() -> std::atomic<uint64_t>* {
    const char* f = std::getenv("VGPU_HOST_GPU_FUSION_COUNTS");
    if (!f || !*f) return nullptr;
    const int fd = open(f, O_RDWR | O_CREAT, 0644);
    if (fd < 0) return nullptr;
    if (ftruncate(fd, 4096) != 0) {
      close(fd);
      return nullptr;
    }
    void* m = mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    return m == MAP_FAILED ? nullptr : static_cast<std::atomic<uint64_t>*>(m);
  }();
  return p;
}
inline void count(Count c, uint64_t n = 1) {
  if (std::atomic<uint64_t>* const p = counts_file()) p[c].fetch_add(n, std::memory_order_relaxed);
}

struct CpuStats {
  std::atomic<uint64_t> seen{0}, overlaps{0}, copies{0}, bytes{0}, refused{0}, scratch_made{0};
};
inline CpuStats& cpu_stats() {
  static CpuStats s;
  return s;
}

// While the CPU side's copy is in use, Device::launch is inside itself with the copy's arguments. 0: not. 1: the copy was made before the card was
// offered the launch (a verify run: both sides then run on the same copy, and the card sees a launch with no overlap). 2: made after the card left the
// launch to the CPU side, which is not offered it again.
inline int& cpu_phase() {
  static thread_local int v = 0;
  return v;
}
inline bool skip_card() { return cpu_phase() == 2; }
// A verify run (VGPU_HOST_GPU_VERIFY, each card launch also run by the simulator and compared): the copy comes first, see above.
inline bool verify_first() {
  static const bool v = [] {
    const char* e = std::getenv("VGPU_HOST_GPU_VERIFY");
    return e && *e && !(e[0] == '0' && !e[1]);
  }();
  return v;
}

inline constexpr uint64_t kScratchBytes = 64 << 10, kScratchHead = 64;
inline constexpr uint8_t kScratchMark[16] = {'v', 'g', 'p', 'u', '-', 'r', '2', '8', 'f', 'u', 's', 'i', 'o', 'n', 0x5a, 0xa5};

struct CpuScratch {
  uint64_t base = 0, size = 0;
};
struct CpuState {
  std::mutex mu;   // held while a launch runs on the scratch: one such launch of a device at a time
  std::map<const MemoryManager*, CpuScratch> scratch;
};
inline CpuState& cpu_state() {
  static CpuState* s = new CpuState;   // (never destroyed: launches may still run while the process ends)
  return *s;
}

inline void cpu_summary_line() {
  const CpuStats& s = cpu_stats();
  if (!s.seen.load()) return;
  std::fprintf(stderr, "host_gpu_fusion_cpu: mode=%s seen=%llu overlaps=%llu copies=%llu copied_bytes=%llu refused=%llu scratch_made=%llu\n",
               mode() == Mode::Guard ? "guard" : mode() == Mode::Report ? "report" : "off", static_cast<unsigned long long>(s.seen.load()),
               static_cast<unsigned long long>(s.overlaps.load()), static_cast<unsigned long long>(s.copies.load()), static_cast<unsigned long long>(s.bytes.load()),
               static_cast<unsigned long long>(s.refused.load()), static_cast<unsigned long long>(s.scratch_made.load()));
}

inline void report_line(const char* side, const std::string& name, const Plan& p, const uint32_t* grid) {
  std::fprintf(stderr, "host_gpu_fusion: overlap (%s) %s %s: input 0x%llx +%llu bytes, output 0x%llx +%llu bytes, grid %u,%u,%u\n", side, kind_name(p.kind), name.c_str(),
               static_cast<unsigned long long>(p.in), static_cast<unsigned long long>(p.in_bytes), static_cast<unsigned long long>(p.out),
               static_cast<unsigned long long>(p.out_bytes), grid[0], grid[1], grid[2]);
}

// The device's scratch with room for `bytes` after its head, made or made again as needed. 0: none (the device is out of memory).
inline uint64_t cpu_scratch(MemoryManager& mem, CpuScratch& sc, uint64_t bytes) {
  const uint64_t need = kScratchHead + bytes;
  if (sc.base && sc.size >= need) {
    uint64_t b = 0, n = 0;
    uint8_t mark[16] = {};
    if (mem.find_allocation(sc.base, &b, &n) && b == sc.base && n == sc.size) {
      try {
        mem.read(sc.base, mark, 16);
      } catch (...) {
        std::memset(mark, 0, 16);
      }
      if (std::memcmp(mark, kScratchMark, 16) == 0) return sc.base + kScratchHead;
    }
    sc = {};   // (a device reset took it, or it is someone else's now: never freed, never written)
  } else if (sc.base) {
    uint64_t b = 0, n = 0;
    uint8_t mark[16] = {};
    try {
      if (mem.find_allocation(sc.base, &b, &n) && b == sc.base && n == sc.size) {
        mem.read(sc.base, mark, 16);
        if (std::memcmp(mark, kScratchMark, 16) == 0) mem.free(sc.base);   // too small: ours, given back
      }
    } catch (...) {
    }
    sc = {};
  }
  uint64_t size = kScratchBytes;
  while (size < need) size *= 2;
  try {
    const uint64_t base = mem.alloc(size);
    mem.write(base, kScratchMark, 16);
    sc.base = base, sc.size = size;
    cpu_stats().scratch_made.fetch_add(1, std::memory_order_relaxed);
    return base + kScratchHead;
  } catch (...) {
    return 0;
  }
}

// Device::launch, before the card is offered the launch (`before_card`, acts in a verify run only) and once the CPU side has it (acts otherwise). True: the launch ran, inside `again(args with the copy)`.
// False: nothing was done and the caller goes on (not one of the kernels, no overlap, the switch is off, or no scratch could be had).
template <class Again>
bool cpu_take(const std::string& name, const uint32_t* grid, const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem, bool turbo, bool before_card, Again&& again) {
  if (before_card && cpu_phase() == 0) count(kLaunches);
  const Mode m = mode();
  if (m == Mode::Off || !turbo || cpu_phase() != 0 || before_card != verify_first()) return false;
  const Plan p = consider(name, grid, args);
  if (p.kind == Kind::None) return false;
  CpuStats& st = cpu_stats();
  static const bool registered = [] { return std::atexit(cpu_summary_line) == 0; }();
  (void)registered;
  st.seen.fetch_add(1, std::memory_order_relaxed);
  count(kCpuSeen);
  if (!p.overlap) return false;
  st.overlaps.fetch_add(1, std::memory_order_relaxed);
  count(kCpuOverlaps);
  if (m == Mode::Report) {
    report_line("cpu", name, p, grid);
    return false;
  }
  if (!wants_copy(p)) {
    st.refused.fetch_add(1, std::memory_order_relaxed);
    count(kCpuRefused);
    return false;
  }
  CpuState& cs = cpu_state();
  std::lock_guard<std::mutex> g(cs.mu);
  const uint64_t at = cpu_scratch(mem, cs.scratch[&mem], p.in_bytes);
  if (!at) {
    st.refused.fetch_add(1, std::memory_order_relaxed);
    return false;
  }
  std::vector<uint8_t> tmp(p.in_bytes);
  try {
    mem.read(p.in, tmp.data(), p.in_bytes);   // (a range the program may not read is the kernel's own error to give: the launch runs as it came)
  } catch (...) {
    st.refused.fetch_add(1, std::memory_order_relaxed);
    return false;
  }
  mem.write(at, tmp.data(), p.in_bytes);
  st.copies.fetch_add(1, std::memory_order_relaxed);
  st.bytes.fetch_add(p.in_bytes, std::memory_order_relaxed);
  count(kCpuCopies);
  count(kCpuCopiedBytes, p.in_bytes);
  struct Phase {
    explicit Phase(int p) { cpu_phase() = p; }
    ~Phase() { cpu_phase() = 0; }
  } phase(before_card ? 1 : 2);
  again(with_copy(args, p, at));
  return true;
}

}  // namespace vgpu::r28fusion
