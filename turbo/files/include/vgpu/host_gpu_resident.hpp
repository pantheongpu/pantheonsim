// Host-GPU turbo mode, round 15 (docs/ergo-card.md): what lets the card keep a copy of memory the simulator does not change, across the simulator's own
// launches, and the cuBLAS products that then run on the card. Kept apart from the driver so that it is unit tested on any machine
// (tests/unit/test_turbo_card_resident.cpp); src/runtime/host_gpu.cpp is the only user.
//
// The rule before (docs/perf-design/12-host-gpu-turbo.md section 29.1): a launch the simulator runs may write anything, with no gate, so every chunk the card
// held became the simulator's alone, and the next use of the card pushed all live memory again. Nothing in the simulator records what a launch wrote, and a
// record on its store path was refused (section 29.2). Here the operating system keeps that record: the host pages behind a chunk the card holds a copy of are
// write-protected through userfaultfd in its asynchronous mode (Linux 6.7: UFFD_FEATURE_WP_ASYNC; the kernel resolves the write fault itself and clears the
// page's mark, no handler runs, the writer is not signalled), and the PAGEMAP_SCAN ioctl says afterwards which pages were written. A chunk whose pages are all
// still marked, and whose host pointer is the one that was marked, holds the bytes it held when it was marked, whoever ran in between (the simulator's launches,
// host copies, the cuBLAS shim). A machine without it (an older kernel, a seccomp profile that refuses userfaultfd, a self-test that disagrees) has no watch and
// the rule before stays.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string_view>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace vgpu::hostgpu {

// ---- the layout of the tracked ranges, remembered while the memory manager's generation is the same (part c) -------------------------------------------
// sync_tracking walked every live range and looked every entry's slot up before each launch that passed the size test (0.4 ms a launch with PyTorch's
// allocations, docs/ergo-proxy-offload.md section 8). `get` asks `list()` for the ranges and calls `sync(ranges)` only when `generation` is not the one the
// remembered list was made under (the generation is read by the caller BEFORE the list would be, so a change between the two is seen by the next call), or
// when `forget()` said the table lost an entry on its own (the gate's drop on a free).
struct LayoutCache {
  std::vector<std::pair<uint64_t, uint64_t>> ranges;
  uint64_t total = 0, hi = 0;
  bool known = false, vmm = false;
  const void* owner = nullptr;
  uint64_t gen = 0, syncs = 0, reuses = 0;
  void forget() { known = false; }
  template <class List, class Sync>
  const LayoutCache& get(const void* mem, uint64_t generation, bool with_vmm, List&& list, Sync&& sync) {
    if (known && owner == mem && gen == generation && vmm == with_vmm) {
      ++reuses;
      return *this;
    }
    ranges = list();
    total = hi = 0;
    for (const auto& r : ranges) {
      total += r.second;
      hi = std::max(hi, r.first + r.second);
    }
    sync(ranges);
    known = true;
    owner = mem;
    gen = generation;
    vmm = with_vmm;
    ++syncs;
    return *this;
  }
};

// ---- the write watch -------------------------------------------------------------------------------------------------------------------------------------
// The kernel interface, declared here: the build machines' headers are older than the feature (Debian 11, Ubuntu 22.04). [documented: Linux
// Documentation/admin-guide/mm/userfaultfd.rst and pagemap.rst; the numbers are the uapi's]. Nothing here is trusted before `self_test` has seen a written page
// reported written, a discarded page reported not kept, and an untouched page reported kept, on this kernel.
namespace watchabi {
struct UffdApi { uint64_t api, features, ioctls; };
struct UffdRange { uint64_t start, len; };
struct UffdRegister { UffdRange range; uint64_t mode, ioctls; };
struct UffdWriteProtect { UffdRange range; uint64_t mode; };
struct PageRegion { uint64_t start, end, categories; };
struct PmScanArg {
  uint64_t size, flags, start, end, walk_end, vec, vec_len, max_pages, category_inverted, category_mask, category_anyof_mask, return_mask;
};
inline constexpr uint64_t kUffdApi = 0xAA;
inline constexpr uint64_t kFeaturePagefaultFlagWp = 1ull << 0, kFeatureWpShmem = 1ull << 12, kFeatureWpUnpopulated = 1ull << 13, kFeatureWpAsync = 1ull << 15;
inline constexpr uint64_t kRegisterModeWp = 1ull << 1, kWriteProtectModeWp = 1ull << 0;
inline constexpr int kUserModeOnly = 1;   // UFFD_USER_MODE_ONLY: what an unprivileged process may ask for (vm.unprivileged_userfaultfd = 0)
inline constexpr uint64_t kPageWpAllowed = 1ull << 0, kPageWritten = 1ull << 1, kPagePresent = 1ull << 3, kPageSwapped = 1ull << 4;
inline constexpr uint64_t kScanCheckWpAsync = 1ull << 1;
#if defined(__linux__)
inline constexpr unsigned long kIoctlApi = _IOWR(0xAA, 0x3F, UffdApi);
inline constexpr unsigned long kIoctlRegister = _IOWR(0xAA, 0x00, UffdRegister);
inline constexpr unsigned long kIoctlWriteProtect = _IOWR(0xAA, 0x06, UffdWriteProtect);
inline constexpr unsigned long kIoctlPagemapScan = _IOWR('f', 16, PmScanArg);
#endif
}  // namespace watchabi

class WriteWatch {
 public:
  WriteWatch() = default;
  WriteWatch(const WriteWatch&) = delete;
  WriteWatch& operator=(const WriteWatch&) = delete;
  ~WriteWatch() {
#if defined(__linux__)
    if (uffd_ >= 0) ::close(uffd_);
    if (pagemap_ >= 0) ::close(pagemap_);
#endif
  }

  // Whether this process can watch (decided once: the two descriptors and the self-test). `why()` says what stopped it.
  bool available() {
    if (!tried_) {
      tried_ = true;
      ok_ = open_and_test();
    }
    return ok_;
  }
  const char* why() const { return why_; }
  uint64_t page() const { return page_; }

  // Marks [p, p + len) (whole pages): a write to any page of it from now on is remembered by the kernel. `round`: the range is part of a larger anonymous
  // mapping aligned to `kBlock` (the heap arenas of memory_backing.cpp), so the registration is widened to whole blocks, which lets neighbouring registrations
  // join into one mapping instead of splitting it at each chunk. False: this range cannot be watched (a file mapping, an address space limit); nothing is kept.
  bool arm(const void* p, uint64_t len, bool round) {
#if defined(__linux__)
    if (!available() || !len) return false;
    const uint64_t lo = reinterpret_cast<uintptr_t>(p), hi = lo + len;
    if ((lo | len) & (page_ - 1)) return false;
    if (!covered(lo, hi) && !enroll(lo, hi, round)) return false;
    if (protect(lo, len)) return true;
    // The registration this object remembers may be of a mapping that has gone (a handle unmapped and another mapped at the address): made again, once.
    forget(lo, hi);
    return enroll(lo, hi, false) && protect(lo, len);
#else
    (void)p; (void)len; (void)round;
    return false;
#endif
  }

  // Calls `changed(lo, hi)` (addresses) for every part of [p, p + len) that is NOT known to hold the bytes it held when it was marked: a page written since, a
  // page that is not there any more (discarded: it reads as zero now), a page of a mapping that is not watched, a hole. False: the kernel did not answer; the
  // caller takes the whole range for changed.
  template <class Changed>
  bool scan(const void* p, uint64_t len, Changed&& changed) {
#if defined(__linux__)
    if (!available() || !len) return false;
    using namespace watchabi;
    const uint64_t lo = reinterpret_cast<uintptr_t>(p), hi = lo + len;
    if ((lo | len) & (page_ - 1)) return false;
    uint64_t at = lo;   // everything below `at` has been judged
    PageRegion vec[64];
    while (at < hi) {
      PmScanArg a{};
      a.size = sizeof a;
      a.flags = kScanCheckWpAsync;
      a.start = at;
      a.end = hi;
      a.vec = reinterpret_cast<uintptr_t>(vec);
      a.vec_len = 64;
      a.return_mask = kPageWpAllowed | kPageWritten | kPagePresent | kPageSwapped;
      const long n = ::ioctl(pagemap_, kIoctlPagemapScan, &a);
      if (n < 0) return false;
      ++scans_;
      uint64_t seen = at;
      for (long i = 0; i < n; ++i) {
        const uint64_t s = std::max<uint64_t>(vec[i].start, at), e = std::min<uint64_t>(vec[i].end, hi);
        if (s >= e) continue;
        if (s > seen) changed(seen, s);   // a hole: no page is listed there
        if (!kept(vec[i].categories)) changed(s, e);
        seen = e;
      }
      const uint64_t walked = a.walk_end > at ? std::min<uint64_t>(a.walk_end, hi) : hi;   // (no progress reported: nothing more is coming)
      if (walked > seen) changed(seen, walked);
      at = walked;
    }
    return true;
#else
    (void)p; (void)len; (void)changed;
    return false;
#endif
  }

  static bool kept(uint64_t categories) {
    using namespace watchabi;
    return (categories & kPageWpAllowed) && !(categories & kPageWritten) && (categories & (kPagePresent | kPageSwapped));
  }
  uint64_t scans() const { return scans_; }
  uint64_t arms() const { return arms_; }
  size_t registrations() const { return reg_.size(); }

  static constexpr uint64_t kBlock = 2ull << 20;

 private:
  bool tried_ = false, ok_ = false;
  const char* why_ = "";
  int uffd_ = -1, pagemap_ = -1;
  uint64_t page_ = 4096, scans_ = 0, arms_ = 0;
  std::map<uint64_t, uint64_t> reg_;   // [lo, hi) registered, coalesced

  bool covered(uint64_t lo, uint64_t hi) const {
    auto it = reg_.upper_bound(lo);
    return it != reg_.begin() && std::prev(it)->second >= hi;
  }
  void remember(uint64_t lo, uint64_t hi) {
    auto it = reg_.lower_bound(lo);
    if (it != reg_.begin() && std::prev(it)->second >= lo) {
      --it;
      lo = it->first;
    }
    while (it != reg_.end() && it->first <= hi) {
      hi = std::max(hi, it->second);
      it = reg_.erase(it);
    }
    reg_[lo] = hi;
  }
  void forget(uint64_t lo, uint64_t hi) {
    std::vector<std::pair<uint64_t, uint64_t>> cut;
    for (auto it = reg_.begin(); it != reg_.end();) {
      if (it->second <= lo || it->first >= hi) {
        ++it;
        continue;
      }
      cut.push_back(*it);
      it = reg_.erase(it);
    }
    for (const auto& [a, b] : cut) {
      if (a < lo) reg_[a] = lo;
      if (b > hi) reg_[hi] = b;
    }
  }
#if defined(__linux__)
  bool reg(uint64_t lo, uint64_t hi) {
    watchabi::UffdRegister r{};
    r.range.start = lo;
    r.range.len = hi - lo;
    r.mode = watchabi::kRegisterModeWp;
    return ::ioctl(uffd_, watchabi::kIoctlRegister, &r) == 0;
  }
  bool enroll(uint64_t lo, uint64_t hi, bool round) {
    if (round) {
      const uint64_t blo = lo & ~(kBlock - 1), bhi = (hi + kBlock - 1) & ~(kBlock - 1);
      if (reg(blo, bhi)) {
        remember(blo, bhi);
        return true;
      }
    }
    if (!reg(lo, hi)) return false;
    remember(lo, hi);
    return true;
  }
  bool protect(uint64_t lo, uint64_t len) {
    watchabi::UffdWriteProtect w{};
    w.range.start = lo;
    w.range.len = len;
    w.mode = watchabi::kWriteProtectModeWp;
    if (::ioctl(uffd_, watchabi::kIoctlWriteProtect, &w) != 0) return false;
    ++arms_;
    return true;
  }
  bool open_and_test() {
    using namespace watchabi;
    if (const char* v = std::getenv("VGPU_HOST_GPU_WATCH"); v && std::string_view(v) == "0") return why_ = "VGPU_HOST_GPU_WATCH=0", false;
    const long ps = ::sysconf(_SC_PAGESIZE);
    if (ps <= 0) return why_ = "no page size", false;
    page_ = static_cast<uint64_t>(ps);
    uffd_ = static_cast<int>(::syscall(SYS_userfaultfd, O_CLOEXEC | kUserModeOnly));
    if (uffd_ < 0) return why_ = "userfaultfd is not allowed here", false;
    UffdApi api{};
    api.api = kUffdApi;
    api.features = kFeaturePagefaultFlagWp | kFeatureWpAsync | kFeatureWpUnpopulated | kFeatureWpShmem;
    if (::ioctl(uffd_, kIoctlApi, &api) != 0) {
      // (a descriptor takes one handshake: a second one, without shared memory, on a fresh descriptor)
      ::close(uffd_);
      uffd_ = static_cast<int>(::syscall(SYS_userfaultfd, O_CLOEXEC | kUserModeOnly));
      if (uffd_ < 0) return why_ = "userfaultfd is not allowed here", false;
      api = {};
      api.api = kUffdApi;
      api.features = kFeaturePagefaultFlagWp | kFeatureWpAsync | kFeatureWpUnpopulated;
      if (::ioctl(uffd_, kIoctlApi, &api) != 0) return why_ = "the kernel has no asynchronous write protection (Linux 6.7)", false;
    }
    pagemap_ = ::open("/proc/self/pagemap", O_RDONLY | O_CLOEXEC);
    if (pagemap_ < 0) return why_ = "/proc/self/pagemap cannot be opened", false;
    ok_ = tried_ = true;   // (the self-test uses arm and scan)
    const bool good = self_test();
    ok_ = false;
    if (!good) return why_ = "the self-test of the write watch failed on this kernel", false;
    return true;
  }
  // Eight pages of a private mapping, six of them written first: all eight marked; then one written, one discarded, one of the two untouched ones written.
  // Those three, and only those, must come back changed.
  bool self_test() {
    const uint64_t n = 8, len = n * page_;
    void* m = ::mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) return false;
    auto* b = static_cast<volatile uint8_t*>(m);
    for (uint64_t i = 0; i < 6; ++i) b[i * page_] = static_cast<uint8_t>(i + 1);
    bool good = arm(m, len, false);
    uint64_t changed = 0;
    const auto note = [&](uint64_t lo, uint64_t hi) {
      for (uint64_t a = lo; a < hi; a += page_) changed |= 1ull << ((a - reinterpret_cast<uintptr_t>(m)) / page_);
    };
    good = good && scan(m, len, note) && (changed & 0x3f) == 0;   // (the two untouched pages may be reported either way by an older kernel: not kept is safe)
    const uint64_t untouched = changed;
    if (good) {
      volatile uint8_t sink = b[0];   // a read changes nothing
      (void)sink;
      b[1 * page_] = 0x55;
      ::madvise(static_cast<uint8_t*>(m) + 2 * page_, page_, MADV_DONTNEED);
      b[6 * page_ + 7] = 0x66;
      changed = 0;
      good = scan(m, len, note) && changed == ((1ull << 1) | (1ull << 2) | (1ull << 6) | (untouched & (1ull << 7)));
    }
    forget(reinterpret_cast<uintptr_t>(m), reinterpret_cast<uintptr_t>(m) + len);
    ::munmap(m, len);
    scans_ = arms_ = 0;
    return good;
  }
#endif
};

// ---- the chunks the card keeps while the simulator runs ---------------------------------------------------------------------------------------------------
// One tracked range's chunks that the card holds a copy of which is NOT under the gate: the simulator owns them (Where::Host in the range's Residency, the
// range's slot is 0, no access asks the gate), and the watch says whether they were written. `ptr[c]` is the host pointer the chunk had when it was marked
// (a chunk with no memory of its own, untouched or of one byte value, has a tag there and is not marked: a write gives it memory, which changes the pointer).
struct Keep {
  enum : uint8_t { kNever = 0, kKept = 1, kLapsed = 2 };   // kLapsed: the card had it once and the simulator wrote it since
  uint64_t size = 0;
  const void* slot = nullptr;   // the memory manager's record the range had (Tracked::slot): another record is another range
  std::vector<uint8_t> state;
  std::vector<const uint8_t*> ptr;
  uint64_t kept = 0;
  void shape(uint64_t bytes, const void* s, uint64_t chunk) {
    size = bytes;
    slot = s;
    state.assign((bytes + chunk - 1) / chunk, kNever);
    ptr.assign(state.size(), nullptr);
    kept = 0;
  }
  void lapse(uint64_t c) {
    if (state[c] == kKept) --kept;
    if (state[c] != kNever) state[c] = kLapsed;
  }
};
using KeepMap = std::map<uint64_t, Keep>;

inline bool chunk_has_memory(const uint8_t* p) { return p && !(reinterpret_cast<uintptr_t>(p) & 1); }

// Marks chunks [first, last] of a range whose host pointers are `now[0 .. last - first]` as kept, after the card has been given their bytes (or holds them from
// before): runs of chunks whose memory is contiguous are marked with one call. A chunk that cannot be marked is left as it was. `round`: MemoryManager's heap
// chunks (true) or one mapping of the whole range (false). Returns the chunks kept by this call.
// ORDER (the caller's): mark first, read the bytes for the card after, so that a write that lands between the two is remembered and the chunk is pushed again.
inline uint64_t keep_mark(WriteWatch& w, Keep& k, uint64_t first, uint64_t last, const uint8_t* const* now, uint64_t chunk, bool round) {
  uint64_t done = 0;
  for (uint64_t c = first; c <= last;) {
    const uint8_t* const p = now[c - first];
    if (!chunk_has_memory(p)) {
      if (k.state[c] != Keep::kKept) ++k.kept, ++done;
      k.state[c] = Keep::kKept;
      k.ptr[c] = p;
      ++c;
      continue;
    }
    uint64_t e = c;
    while (e < last && now[e + 1 - first] == now[e - first] + chunk) ++e;
    if (w.arm(p, (e - c + 1) * chunk, round)) {
      for (uint64_t i = c; i <= e; ++i) {
        if (k.state[i] != Keep::kKept) ++k.kept, ++done;
        k.state[i] = Keep::kKept;
        k.ptr[i] = now[i - first];
      }
    } else {
      for (uint64_t i = c; i <= e; ++i) k.lapse(i);
    }
    c = e + 1;
  }
  return done;
}

// Judges the kept chunks of [first, last]: one that has another host pointer now, or a page of which was written or discarded, lapses. Returns how many are
// still kept in the span. `now` as in keep_mark.
inline uint64_t keep_settle(WriteWatch& w, Keep& k, uint64_t first, uint64_t last, const uint8_t* const* now, uint64_t chunk) {
  uint64_t still = 0;
  for (uint64_t c = first; c <= last;) {
    if (k.state[c] != Keep::kKept) {
      ++c;
      continue;
    }
    const uint8_t* const p = now[c - first];
    if (p != k.ptr[c]) {
      k.lapse(c);
      ++c;
      continue;
    }
    if (!chunk_has_memory(p)) {   // still no memory of its own, and the same tag: the same bytes
      ++still;
      ++c;
      continue;
    }
    uint64_t e = c;
    while (e < last && k.state[e + 1] == Keep::kKept && now[e + 1 - first] == k.ptr[e + 1] && now[e + 1 - first] == now[e - first] + chunk) ++e;
    const uint64_t lo = reinterpret_cast<uintptr_t>(p);
    const bool answered = w.scan(p, (e - c + 1) * chunk, [&](uint64_t a, uint64_t b) {
      for (uint64_t i = c + (a - lo) / chunk; i <= e && lo + (i - c) * chunk < b; ++i) k.lapse(i);
    });
    for (uint64_t i = c; i <= e; ++i) {
      if (!answered) k.lapse(i);
      else if (k.state[i] == Keep::kKept) ++still;
    }
    c = e + 1;
  }
  return still;
}

// ---- cuBLAS products on the card -------------------------------------------------------------------------------------------------------------------------
// C = alpha * op(A) * op(B) + beta * C, column-major, half or bfloat16 operands and result (what cublasGemmEx is given by PyTorch's linear layers and by
// ggml's cuBLAS path): the addresses are the simulator's device addresses.
struct GemmCall {
  bool ta = false, tb = false, bf16 = false;
  int m = 0, n = 0, k = 0;
  int64_t lda = 0, ldb = 0, ldc = 0;
  float alpha = 1, beta = 0;
  uint64_t a = 0, b = 0, c = 0;
};
struct GemmExtents {
  uint64_t a_bytes = 0, b_bytes = 0, c_bytes = 0;
  bool ok = false;
};
// The bytes of each operand the product reads or writes, from its first element to its last (leading dimensions may leave gaps, which are inside).
inline GemmExtents gemm_extents(const GemmCall& g) {
  GemmExtents e;
  if (g.m <= 0 || g.n <= 0 || g.k <= 0) return e;
  const int64_t a_rows = g.ta ? g.k : g.m, a_cols = g.ta ? g.m : g.k;
  const int64_t b_rows = g.tb ? g.n : g.k, b_cols = g.tb ? g.k : g.n;
  if (g.lda < a_rows || g.ldb < b_rows || g.ldc < g.m) return e;
  const auto bytes = [](int64_t ld, int64_t rows, int64_t cols) { return (static_cast<uint64_t>(ld) * static_cast<uint64_t>(cols - 1) + static_cast<uint64_t>(rows)) * 2; };
  e.a_bytes = bytes(g.lda, a_rows, a_cols);
  e.b_bytes = bytes(g.ldb, b_rows, b_cols);
  e.c_bytes = bytes(g.ldc, g.m, g.n);
  e.ok = !((g.a | g.b | g.c) & 1);
  return e;
}
inline bool ranges_overlap(uint64_t a, uint64_t an, uint64_t b, uint64_t bn) { return a < b + bn && b < a + an; }

// Whether the card is asked. The host's time is the multiply-adds over what the cuBLAS shim's host paths were measured to do on the round-15 rig (an EPYC 7R32,
// AVX2: docs/ergo-card.md section 4), the card's is a fixed cost per call, the bytes that have to move, and the multiply-adds over the kernel's measured rate.
// Bytes the card has never held are an investment (weights are pushed once and used at every token): they are charged at 1 / kGemmReuse. `margin`: the host
// must take that many times longer.
struct GemmCosts {
  double host_fma_per_s_vec = 1.5e9;    // n == 1: the streamed matrix-vector product of patch 0021
  double host_fma_per_s_mat = 4.0e8;    // n > 1: the shim's product
  double card_fma_per_s = 2.0e10;
  double card_fixed_s = 150e-6;         // the launch, the wait, three small copies
  double move_bytes_per_s = 4.0e9;
  double margin = 1.5;
  double reuse = 8;
  uint64_t min_work = 1ull << 21;
};
inline bool gemm_pays(const GemmCall& g, uint64_t push_again_bytes, uint64_t push_first_bytes, uint64_t pull_bytes, const GemmCosts& c) {
  const double work = static_cast<double>(g.m) * g.n * g.k;
  if (work < static_cast<double>(c.min_work)) return false;
  const double host = work / (g.n == 1 ? c.host_fma_per_s_vec : c.host_fma_per_s_mat);
  const double card = c.card_fixed_s + work / c.card_fma_per_s +
                      (static_cast<double>(push_again_bytes) + static_cast<double>(push_first_bytes) / c.reuse + static_cast<double>(pull_bytes)) / c.move_bytes_per_s;
  return host > c.margin * card;
}

}  // namespace vgpu::hostgpu
