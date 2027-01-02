// Round 36 part B7 (docs/plancache-r36.md, patch 0190): a bound on what turbo keeps of a program's library shapes.
//
// VGPU_HOST_GPU_CONVPLAN (patch 0178) kept every plan and every engine configuration it ever gave the program, and LIBS2's own table (patch 0073) kept 4096 shapes and then threw
// all of them away. A program that meets a new image size every step makes thousands of both. Now:
//   - a plan goes when the program destroys the last descriptor that names it, as natively (Drops: the shim says so, the runtime frees it at its next call);
//   - of the shapes a program holds, the last kept() used ones have their objects in the card's library; the others keep a record, and the next call of one makes the same
//     objects again (the same engine configuration, checked), so no result changes;
//   - cuFFT plans own card memory: kFftBytes of work areas are kept, the last used ones.
// VGPU_HOST_GPU_PLAN_KEEP=<shapes> (16 to 1048576) sets the number; it changes time and memory, no bytes.
//
// Here: the order of use, the bound's arithmetic and the box of dropped names, without a card (unit test tests/unit/test_turbo_plancache_r36.cpp).
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <list>
#include <mutex>
#include <vector>

namespace vgpu::hostgpu::r36pc {

inline constexpr size_t kKeep = 4096, kKeepLeast = 16, kKeepMost = 1u << 20;
inline constexpr uint64_t kFftBytes = 512ull << 20;
inline constexpr size_t kIdle = 64;        // shapes of which the program holds nothing, kept in case it asks again
inline constexpr size_t kDropBatch = 64;   // (the card is waited for before a plan is freed: once a batch)

inline size_t keep_of(const char* v) {
  if (!v || !*v) return kKeep;
  char* end = nullptr;
  const long long n = std::strtoll(v, &end, 10);
  if (*end || n <= 0) return kKeep;
  return static_cast<size_t>(n) < kKeepLeast ? kKeepLeast : static_cast<size_t>(n) > kKeepMost ? kKeepMost : static_cast<size_t>(n);
}
inline size_t kept() {
  static const size_t n = keep_of(std::getenv("VGPU_HOST_GPU_PLAN_KEEP"));
  return n;
}
// How many of `n` to free so that at most `cap` stay: none, or an eighth of the cap more than needed (freeing waits for the card).
inline size_t excess(size_t n, size_t cap) { return n <= cap ? 0 : n - cap + cap / 8; }

// Objects in the order of their last use. T is any type with a member `r36pc::Use<T> use`; its address must not change while it is in.
template <class T>
struct Use {
  typename std::list<T*>::iterator at;
  bool in = false;
};
template <class T>
class Order {
 public:
  void touch(T* t) {   // the most recently used from now on
    if (t->use.in) {
      l_.splice(l_.end(), l_, t->use.at);
    } else {
      t->use.at = l_.insert(l_.end(), t);
      t->use.in = true;
    }
  }
  void remove(T* t) {
    if (!t->use.in) return;
    l_.erase(t->use.at);
    t->use.in = false;
  }
  T* oldest() const { return l_.empty() ? nullptr : l_.front(); }
  size_t size() const { return l_.size(); }
  const std::list<T*>& all() const { return l_; }   // the least recently used first

 private:
  std::list<T*> l_;
};

// Names of configurations the program let go of, by device. Filled from descriptors' destructors, under whatever lock the shim holds: nothing else is taken here.
class Drops {
 public:
  static constexpr int kDevices = 64;
  void put(int device, int64_t id) {
    if (device < 0 || device >= kDevices) return;
    std::lock_guard<std::mutex> l(mu_);
    v_[device].push_back(id);
    n_[device].store(v_[device].size(), std::memory_order_release);
  }
  bool ready(int device, size_t least) const { return device >= 0 && device < kDevices && n_[device].load(std::memory_order_acquire) >= least; }
  std::vector<int64_t> take(int device) {
    std::vector<int64_t> out;
    if (device < 0 || device >= kDevices) return out;
    std::lock_guard<std::mutex> l(mu_);
    out.swap(v_[device]);
    n_[device].store(0, std::memory_order_release);
    return out;
  }

 private:
  std::mutex mu_;
  std::vector<int64_t> v_[kDevices];
  std::atomic<size_t> n_[kDevices] = {};
};

}  // namespace vgpu::hostgpu::r36pc
