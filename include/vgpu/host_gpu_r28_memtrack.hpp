// Round 28 part P (patch 0072, docs/memtrack-r28.md): cheaper moving of memory between the simulator and the host card. VGPU_HOST_GPU_MEMTRACK.
//
// Two things, each with its own value of the switch (1 or on: both; lazy; exact; unset or 0: neither, the rule before):
//
// lazy   A launch the simulator runs used to pull back every chunk only the card held (Impl::reset_for_simulator), whatever the launch then read. With
//        the switch such a chunk is NOT pulled: its host pages are dropped (MADV_DONTNEED) and registered with the write watch's userfaultfd for missing
//        pages, and the first touch of any byte of it, by any thread, from any code, stops that thread in the kernel until a service thread has read the
//        chunk from the card and put it in place (UFFDIO_COPY, which other threads see either not at all or whole). A chunk nobody touches is never
//        pulled; one whose memory is given back first (the allocation freed, a fill that replaces it) is forgotten. The simulator runs at full speed: no
//        access asks the gate, and an atomic is the host's own.
//        The rule that keeps this right: a chunk with a live entry has no host page, and the card's bytes of it are the truth. Whatever the
//        Residency calls it (Host while the simulator runs, Card again before the card is used: Impl::r28memtrack_card_side), a reader of the host's bytes
//        gets the card's.
// exact  A read of at most 64 KiB of chunks only the card holds (the gate's slow path: a token, a flag, a row of logits) used to pull whole 64 KiB chunks
//        and make them shared, which is a change of state: the next launch on the card walked every allocation again (VGPU_HOST_GPU_ALL's steady state
//        ended at every such read). With the switch the bytes asked for are read from the card and nothing else changes: the chunk stays the card's.
//
// This header is the part with no driver in it (tests/unit/test_turbo_memtrack_r28.cpp runs it without a card); the runtime's side is
// src/runtime/host_gpu_r28_memtrack_members.inc.
#pragma once

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <sys/eventfd.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "vgpu/host_gpu_resident.hpp"   // (watchabi: the userfaultfd numbers the write watch uses)
#include "vgpu/memory_backing.hpp"      // (the runtime's side asks it for the spill file and sets its release hook)

namespace vgpu::hostgpu::r28mt {

inline constexpr uint64_t kChunk = 64 * 1024;

struct Switches {
  bool lazy = false, exact = false;
};
inline Switches parse_switch(const char* v) {
  Switches s;
  if (!v) return s;
  const std::string_view x(v);
  if (x == "1" || x == "on") s.lazy = s.exact = true;
  else if (x == "lazy") s.lazy = true;
  else if (x == "exact") s.exact = true;
  return s;
}

// Which reads are answered with their own bytes (exact). A read of a chunk that was answered so kRepeats times since the card last ran a launch is left to
// the gate, which pulls the chunk and shares it: a loop over the scalars of one chunk then pays one pull, as before, and not a card read per scalar.
struct SmallReads {
  static constexpr uint64_t kMaxBytes = kChunk;
  static constexpr unsigned kRepeats = 4;
  struct Slot {
    uint64_t chunk = ~uint64_t{0}, epoch = 0;
    unsigned hits = 0;
  } slot[8];
  unsigned next = 0;
  // `chunk`: the address of the read's first chunk; `epoch`: any count that moves when the card runs a launch.
  bool take(uint64_t chunk, uint64_t epoch) {
    for (Slot& s : slot)
      if (s.chunk == chunk) {
        if (s.epoch != epoch) {
          s.epoch = epoch;
          s.hits = 0;
        }
        return ++s.hits <= kRepeats;
      }
    slot[next++ & 7] = {chunk, epoch, 1};
    return true;
  }
};

#if defined(__linux__)
namespace abi {
struct UffdCopy {
  uint64_t dst, src, len, mode;
  int64_t copy;
};
struct UffdZero {
  watchabi::UffdRange range;
  uint64_t mode;
  int64_t zeropage;
};
struct UffdMsg {   // (struct uffd_msg, a page fault's: 32 bytes)
  uint8_t event, reserved1;
  uint16_t reserved2;
  uint32_t reserved3;
  uint64_t flags, address, feat;
};
inline constexpr uint8_t kEventPagefault = 0x12;
inline constexpr uint64_t kRegisterModeMissing = 1ull << 0;
inline const unsigned long kIoctlUnregister = _IOR(0xAA, 0x01, watchabi::UffdRange);
inline const unsigned long kIoctlWake = _IOR(0xAA, 0x02, watchabi::UffdRange);
inline const unsigned long kIoctlCopy = _IOWR(0xAA, 0x03, UffdCopy);
inline const unsigned long kIoctlZeropage = _IOWR(0xAA, 0x04, UffdZero);
}  // namespace abi
#endif

// The lazy chunks of one userfaultfd (one write watch: one simulated device's runtime). Every method may be called from any thread; none of them touches
// a lazy chunk's memory, and the service thread takes no lock but this object's, so a thread that stops on a lazy chunk while it holds any other lock is
// still answered.
class LazyPull {
 public:
  // Reads `n` bytes of the card's memory at `card` into `dst` (the service thread calls it). False: the card did not answer.
  using Fetch = bool (*)(void* owner, uint64_t card, void* dst, uint64_t n);
  struct Stats {
    uint64_t armed_chunks = 0, armed_bytes = 0, arm_calls = 0, registered_runs = 0, fills = 0, fill_bytes = 0, cancels = 0, released = 0, released_live = 0, strays = 0, refused = 0, lost = 0, fork_fills = 0;
    double arm_s = 0, fill_s = 0;
  };
  // The most runs registered for missing pages over the object's life (each may split one mapping in three, and a process has 65,530 by default).
  static constexpr uint64_t kMaxRuns = 12000;

  LazyPull() = default;
  LazyPull(const LazyPull&) = delete;
  LazyPull& operator=(const LazyPull&) = delete;
  ~LazyPull() { stop(); }

  // Starts the service thread on `uffd` (a userfaultfd with asynchronous write protection and no SIGBUS feature: the write watch's) and proves on a
  // mapping of its own that a dropped chunk's first touch is answered here. False (and nothing is left running): lazy pulls are not to be used; why() says.
  bool start(int uffd, void* owner, Fetch fetch) {
#if defined(__linux__)
    if (running_) return true;
    if (uffd < 0) return why_ = "no userfaultfd", false;
    uffd_ = uffd;
    // (poll() on a userfaultfd answers only for a non-blocking one; the write watch makes ioctls on it and never reads it)
    if (const int fl = ::fcntl(uffd, F_GETFL); fl < 0 || ::fcntl(uffd, F_SETFL, fl | O_NONBLOCK) != 0) return why_ = "the userfaultfd cannot be made non-blocking", false;
    owner_ = owner;
    fetch_ = fetch;
    stop_fd_ = ::eventfd(0, EFD_CLOEXEC);
    stage_ = static_cast<uint8_t*>(::mmap(nullptr, kChunk, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    if (stop_fd_ < 0 || stage_ == MAP_FAILED) return why_ = "no memory for the service thread", close_all(), false;
    stopping_.store(false);
    thread_ = std::thread([this] { serve(); });
    running_ = true;
    if (!self_test()) {
      stop();
      return false;
    }
    registry_add(this);
    static std::once_flag fork_once;   // (a fork of the process: nothing stays lazy across it)
    std::call_once(fork_once, [] { ::pthread_atfork([] { LazyPull::fill_all_everywhere(); }, nullptr, nullptr); });
    return true;
#else
    (void)uffd; (void)owner; (void)fetch;
    return why_ = "not Linux", false;
#endif
  }
  bool running() const { return running_; }
  // Whether a touch made by the KERNEL for this process (a read() into a lazy chunk, a write() from one) is answered too. It is with a userfaultfd that
  // was opened without UFFD_USER_MODE_ONLY (root, CAP_SYS_PTRACE, or vm.unprivileged_userfaultfd=1); with the other kind such a system call fails with
  // EFAULT, and the caller of start() decides whether lazy pulls are used at all (the runtime: not unless asked, docs/memtrack-r28.md).
  bool kernel_touches() const { return kernel_ok_; }
  // A read of the card failed for a chunk somebody waited for (it got zeros): the caller ends the program's use of the card with its error.
  bool lost() const { return lost_.load(std::memory_order_relaxed) != 0; }
  // Every live chunk is read from the card now (the calling thread touches each; nothing of this object is held while it waits). Before a fork: the
  // child's copy of a missing page would be zeros with nobody to answer.
  uint64_t fill_all() {
    if (!live()) return 0;
    std::vector<uint64_t> at;
    {
      std::lock_guard<std::mutex> g(mu_);
      for (const auto& [a, e] : table_)
        if (e.live) at.push_back(a);
    }
    for (uint64_t a : at) (void)*reinterpret_cast<volatile const uint8_t*>(a);
    std::lock_guard<std::mutex> g(mu_);
    st_.fork_fills += at.size();
    return at.size();
  }
  static void fill_all_everywhere() {
    if (backing::t_fork_execs) return;   // (a child that only execs reads none of it)
    Registry& r = registry();
    if (!r.count.load(std::memory_order_acquire)) return;
    std::vector<LazyPull*> all;
    {
      std::lock_guard<std::mutex> g(r.mu);
      all = r.all;
    }
    for (LazyPull* p : all) p->fill_all();
  }
  const char* why() const { return why_; }
  void stop() {
#if defined(__linux__)
    if (!running_) return;
    registry_remove(this);
    stopping_.store(true);
    const uint64_t one = 1;
    (void)!::write(stop_fd_, &one, 8);
    if (thread_.joinable()) thread_.join();
    running_ = false;
    close_all();
#endif
  }

  // The chunks at host[0 .. chunks * 64 KiB) (heap chunks: private anonymous memory, 64 KiB aligned, contiguous) hold nothing the card does not: chunk i is
  // the card's memory at card + i * 64 KiB, `last_bytes` of it for the last one (the rest of that chunk is zero). They are dropped and answered on
  // their first touch. `base`, `first` name them for for_live (the allocation and the chunk's index in it). False: nothing was changed, the caller
  // pulls them itself. A chunk that is lazy already, for the same card address, costs a table lookup.
  bool arm(const uint8_t* host, uint64_t chunks, uint64_t base, uint64_t first, uint64_t last_bytes) {
#if defined(__linux__)
    if (!running_ || !chunks || (reinterpret_cast<uintptr_t>(host) & (kChunk - 1)) || last_bytes == 0 || last_bytes > kChunk) return false;
    const auto t0 = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> g(mu_);
    ++st_.arm_calls;
    const uint64_t lo = reinterpret_cast<uintptr_t>(host);
    bool all_live = true, all_known = true;
    for (uint64_t i = 0; i < chunks; ++i) {
      const auto it = table_.find(lo + i * kChunk);
      if (it == table_.end()) all_known = all_live = false;
      else if (!it->second.live || it->second.base != base || it->second.idx != first + i) all_live = false;
    }
    if (all_live) return true;
    if (!all_known) {
      if (st_.registered_runs >= kMaxRuns) return ++st_.refused, false;
      watchabi::UffdRegister r{};
      r.range.start = lo;
      r.range.len = chunks * kChunk;
      r.mode = abi::kRegisterModeMissing | watchabi::kRegisterModeWp;
      if (::ioctl(uffd_, watchabi::kIoctlRegister, &r) != 0) return ++st_.refused, false;   // (a file's chunk, another descriptor's range, no room for the mappings)
      ++st_.registered_runs;
      for (uint64_t i = 0; i < chunks; ++i) table_.try_emplace(lo + i * kChunk);   // (registered from here on, whatever follows)
      registered_.store(table_.size(), std::memory_order_relaxed);
    }
    // (a mark an earlier keep left on these pages is taken off: the chunk is not kept, and the copy that fills it is not a write to be noted)
    watchabi::UffdWriteProtect w{};
    w.range.start = lo;
    w.range.len = chunks * kChunk;
    w.mode = 0;
    (void)::ioctl(uffd_, watchabi::kIoctlWriteProtect, &w);
    // The entries are live before the pages go: a touch between the two is of pages still there (stale bytes of a chunk only the card holds: nobody
    // reads those), and one after them waits for this lock.
    if (::madvise(const_cast<uint8_t*>(host), chunks * kChunk, MADV_DONTNEED) != 0) return ++st_.refused, false;
    for (uint64_t i = 0; i < chunks; ++i) {
      Entry& e = table_[lo + i * kChunk];
      if (e.live && (e.base != base || e.idx != first + i)) gone(e);
      if (!e.live) live_.fetch_add(1, std::memory_order_relaxed);
      e.live = true;
      e.base = base;
      e.idx = first + i;
      e.bytes = static_cast<uint32_t>(i + 1 == chunks ? last_bytes : kChunk);
      ++st_.armed_chunks;
      st_.armed_bytes += e.bytes;
    }
    st_.arm_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
#else
    (void)host; (void)chunks; (void)base; (void)first; (void)last_bytes;
    return false;
#endif
  }

  uint64_t live() const { return live_.load(std::memory_order_relaxed); }

  // The caller is about to overwrite these chunks whole with the card's bytes itself (a pull), or no longer wants them answered: live ones become plain
  // zero memory with no read of the card. Returns how many were live.
  uint64_t cancel(const uint8_t* host, uint64_t chunks) {
#if defined(__linux__)
    if (!live()) return 0;
    std::lock_guard<std::mutex> g(mu_);
    uint64_t n = 0;
    for (uint64_t i = 0; i < chunks; ++i) {
      const uint64_t at = reinterpret_cast<uintptr_t>(host) + i * kChunk;
      const auto it = table_.find(at);
      if (it == table_.end() || !it->second.live) continue;
      it->second.live = false;
      gone(it->second);
      live_.fetch_sub(1, std::memory_order_relaxed);
      zero(at);
      ++n;
    }
    st_.cancels += n;
    return n;
#else
    (void)host; (void)chunks;
    return 0;
#endif
  }

  // The memory manager is giving this chunk's memory back (memory_backing.cpp's release, through the hook): it is forgotten and is plain memory again,
  // registered for write protection only, as the write watch left it. (A live one is never read from the card: freed before anybody looked.)
  void released(const uint8_t* chunk) {
#if defined(__linux__)
    if (!registered_.load(std::memory_order_relaxed)) return;
    std::lock_guard<std::mutex> g(mu_);
    const uint64_t at = reinterpret_cast<uintptr_t>(chunk);
    const auto it = table_.find(at);
    if (it == table_.end()) return;
    if (it->second.live) {
      live_.fetch_sub(1, std::memory_order_relaxed);
      gone(it->second);
      ++st_.released_live;
    }
    table_.erase(it);
    registered_.store(table_.size(), std::memory_order_relaxed);
    ++st_.released;
    watchabi::UffdRange u{at, kChunk};
    (void)::ioctl(uffd_, abi::kIoctlUnregister, &u);
    watchabi::UffdRegister r{};
    r.range = u;
    r.mode = watchabi::kRegisterModeWp;
    (void)::ioctl(uffd_, watchabi::kIoctlRegister, &r);
#else
    (void)chunk;
#endif
  }

  // Calls f(host address, base, idx) for every live chunk (this object's lock held: f touches no lazy memory and calls nothing of this object).
  template <class F>
  void for_live(F&& f) {
    std::lock_guard<std::mutex> g(mu_);
    for (const auto& [at, e] : table_)
      if (e.live) f(at, e.base, e.idx);
  }
  // (round 39 part b, patch 0242, VGPU_HOST_GPU_FLIPLIST) The chunks that stopped being live since the last call, (base, idx); kept only once note_gone() was asked for.
  void note_gone() { noting_ = true; }   // (before the first arm)
  void take_gone(std::vector<std::pair<uint64_t, uint64_t>>* out) {
    std::lock_guard<std::mutex> g(mu_);
    out->swap(gone_);
    gone_.clear();
  }
  // The chunks of an allocation that are not live (its chunk i is at host[i]).
  void not_live(const uint8_t* const* host, uint64_t chunks, uint64_t base, std::vector<uint64_t>* out) {
    std::lock_guard<std::mutex> g(mu_);
    for (uint64_t i = 0; i < chunks; ++i) {
      const auto it = host[i] ? table_.find(reinterpret_cast<uintptr_t>(host[i])) : table_.end();
      if (it == table_.end() || !it->second.live || it->second.base != base || it->second.idx != i) out->push_back(i);
    }
  }
  // 0: not in the table (given back), 1: live, 2: answered or cancelled.
  int state(const uint8_t* chunk) {
    std::lock_guard<std::mutex> g(mu_);
    const auto it = table_.find(reinterpret_cast<uintptr_t>(chunk));
    return it == table_.end() ? 0 : it->second.live ? 1 : 2;
  }
  bool is_live(const uint8_t* chunk) {
    if (!live()) return false;
    std::lock_guard<std::mutex> g(mu_);
    const auto it = table_.find(reinterpret_cast<uintptr_t>(chunk));
    return it != table_.end() && it->second.live;
  }
  Stats stats() {
    std::lock_guard<std::mutex> g(mu_);
    return st_;
  }

  // The process is ending (set by an atexit handler): a chunk touched from now on whose card read fails is given as zeros, with no error.
  static std::atomic<bool>& exiting() {
    static std::atomic<bool> e{false};
    return e;
  }
  // memory_backing.cpp's release hook: every running object is told (a chunk is in the table of the one that made it lazy, if any).
  static void release_hook(uint8_t* chunk) {
    Registry& r = registry();
    if (!r.count.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> g(r.mu);
    for (LazyPull* p : r.all) p->released(chunk);
  }

 private:
  struct Entry {
    uint64_t base = 0, idx = 0;
    uint32_t bytes = 0;
    bool live = false;
  };
  std::vector<std::pair<uint64_t, uint64_t>> gone_;
  bool noting_ = false;
  void gone(const Entry& e) {   // (mu_ held)
    if (noting_) gone_.emplace_back(e.base, e.idx);
  }
  struct Registry {
    std::mutex mu;
    std::vector<LazyPull*> all;
    std::atomic<size_t> count{0};
  };
  static Registry& registry() {
    static Registry* r = new Registry;   // (never destroyed: the hook may be called while the process ends)
    return *r;
  }
  static void registry_add(LazyPull* p) {
    Registry& r = registry();
    std::lock_guard<std::mutex> g(r.mu);
    r.all.push_back(p);
    r.count.store(r.all.size(), std::memory_order_release);
  }
  static void registry_remove(LazyPull* p) {
    Registry& r = registry();
    std::lock_guard<std::mutex> g(r.mu);
    for (size_t i = 0; i < r.all.size(); ++i)
      if (r.all[i] == p) {
        r.all.erase(r.all.begin() + static_cast<long>(i));
        break;
      }
    r.count.store(r.all.size(), std::memory_order_release);
  }

  std::mutex mu_;
  std::unordered_map<uint64_t, Entry> table_;   // by the chunk's host address: every chunk registered for missing pages, live or not
  std::atomic<uint64_t> live_{0}, registered_{0}, lost_{0};
  bool kernel_ok_ = false;
  Stats st_;
  int uffd_ = -1, stop_fd_ = -1;
  void* owner_ = nullptr;
  Fetch fetch_ = nullptr;
  uint8_t* stage_ = nullptr;
  std::thread thread_;
  std::atomic<bool> stopping_{false};
  bool running_ = false;
  const char* why_ = "";
  static constexpr uint64_t kSelfTest = ~uint64_t{0};   // (an entry's `base`: the self-test's chunk, filled with kSelfByte and no card)
  static constexpr uint8_t kSelfByte = 0x5A;

#if defined(__linux__)
  void close_all() {
    if (stop_fd_ >= 0) ::close(stop_fd_);
    if (stage_ && stage_ != MAP_FAILED) ::munmap(stage_, kChunk);
    stop_fd_ = -1;
    stage_ = nullptr;
  }
  // (mu_ held) the chunk at `at` gets zero pages wherever it has none, and whoever waits on it goes on.
  void zero(uint64_t at) {
    abi::UffdZero z{};
    z.range.start = at;
    z.range.len = kChunk;
    if (::ioctl(uffd_, abi::kIoctlZeropage, &z) != 0) {
      // (some pages are there: page by page, and a waiter is woken whatever was done)
      for (uint64_t p = at; p < at + kChunk; p += 4096) {
        abi::UffdZero z1{};
        z1.range.start = p;
        z1.range.len = 4096;
        (void)::ioctl(uffd_, abi::kIoctlZeropage, &z1);
      }
      watchabi::UffdRange u{at, kChunk};
      (void)::ioctl(uffd_, abi::kIoctlWake, &u);
    }
  }
  void answer(uint64_t addr) {
    const uint64_t at = addr & ~(kChunk - 1);
    std::lock_guard<std::mutex> g(mu_);
    const auto it = table_.find(at);
    if (it == table_.end() || !it->second.live) {
      // Not a lazy chunk (any more): answered already by the fault of another page of it, or memory that was dropped after it was filled. Zeros where no
      // page is, which is what dropped memory reads as.
      ++st_.strays;
      zero(at);
      return;
    }
    Entry& e = it->second;
    const auto t0 = std::chrono::steady_clock::now();
    bool ok = true;
    if (e.base == kSelfTest) std::memset(stage_, kSelfByte, kChunk);
    else ok = fetch_(owner_, e.base + e.idx * kChunk, stage_, e.bytes);
    if (ok && e.bytes < kChunk) std::memset(stage_ + e.bytes, 0, kChunk - e.bytes);
    if (!ok) {
      // The thread that waits cannot be given an error where it stands (any instruction of any code): it gets zeros and goes on, and the runtime, which
      // looks at lost() at its next step (a launch, a copy, a read through the gate), ends the program's use of the card with the error a failed pull has.
      ++st_.lost;
      if (!exiting().load(std::memory_order_relaxed)) lost_.fetch_add(1, std::memory_order_relaxed);
      std::memset(stage_, 0, kChunk);
    }
    e.live = false;
    gone(e);
    live_.fetch_sub(1, std::memory_order_relaxed);
    abi::UffdCopy c{at, reinterpret_cast<uintptr_t>(stage_), kChunk, 0, 0};
    if (::ioctl(uffd_, abi::kIoctlCopy, &c) != 0) {
      // (a page of it is there already, which nothing here leaves behind: the missing ones one by one, and the waiters go on)
      for (uint64_t p = 0; p < kChunk; p += 4096) {
        abi::UffdCopy c1{at + p, reinterpret_cast<uintptr_t>(stage_) + p, 4096, 0, 0};
        (void)::ioctl(uffd_, abi::kIoctlCopy, &c1);
      }
      watchabi::UffdRange u{at, kChunk};
      (void)::ioctl(uffd_, abi::kIoctlWake, &u);
    }
    ++st_.fills;
    st_.fill_bytes += e.bytes;
    st_.fill_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  }
  void serve() {
    for (;;) {
      struct pollfd fds[2] = {{uffd_, POLLIN, 0}, {stop_fd_, POLLIN, 0}};
      if (::poll(fds, 2, -1) < 0) {
        if (errno == EINTR) continue;
        return;
      }
      if (stopping_.load()) return;
      if (!(fds[0].revents & POLLIN)) continue;
      abi::UffdMsg m{};
      const ssize_t n = ::read(uffd_, &m, sizeof m);
      if (n != static_cast<ssize_t>(sizeof m)) continue;   // (answered by now, or nothing was waiting)
      if (m.event == abi::kEventPagefault) answer(m.address);
    }
  }
  // A chunk of a mapping of this object's own, made lazy, touched by a thread of its own: answered inside two seconds, with the right bytes, or lazy
  // pulls are not used in this process (a kernel that takes the registration and sends no event would otherwise stop the program for ever).
  bool self_test() {
    const uint64_t len = 4 * kChunk;
    uint8_t* raw = static_cast<uint8_t*>(::mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    if (raw == MAP_FAILED) return why_ = "no memory for the self-test", false;
    uint8_t* c = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(raw) + kChunk - 1) & ~(kChunk - 1));
    std::memset(c, 0x11, 2 * kChunk);
    bool ok = false;
    if (!arm(c, 1, kSelfTest, 0, kChunk)) {
      why_ = "the kernel did not register a chunk for missing pages";
    } else {
      std::atomic<int> seen{-1};
      std::thread t([&] {
        // first by the kernel (a pipe written from the chunk): answered, or refused with EFAULT and the chunk still lazy
        int fds[2];
        if (::pipe(fds) == 0) {
          uint8_t b = 0;
          kernel_ok_ = ::write(fds[1], c + 5, 1) == 1 && ::read(fds[0], &b, 1) == 1 && b == kSelfByte;
          ::close(fds[0]);
          ::close(fds[1]);
        }
        seen.store(static_cast<volatile uint8_t*>(c)[kChunk / 2 + 7]);
      });
      const auto t0 = std::chrono::steady_clock::now();
      while (seen.load() < 0 && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(2)) std::this_thread::sleep_for(std::chrono::microseconds(50));
      if (seen.load() < 0) {
        why_ = "a dropped chunk's first touch was not reported";
        cancel(c, 1);   // (the thread goes on, with zeros)
      }
      t.join();
      ok = seen.load() == kSelfByte && c[0] == kSelfByte && c[kChunk - 1] == kSelfByte && c[kChunk] == 0x11;
      if (!ok && !*why_) why_ = "a dropped chunk's first touch did not see the bytes put in place";
    }
    released(c);
    {
      std::lock_guard<std::mutex> g(mu_);
      watchabi::UffdRange u{reinterpret_cast<uintptr_t>(c), kChunk};
      (void)::ioctl(uffd_, abi::kIoctlUnregister, &u);   // (released() left it registered for write protection: this mapping goes)
      st_ = Stats{};
    }
    ::munmap(raw, len);
    return ok;
  }
#endif
};

}  // namespace vgpu::hostgpu::r28mt
