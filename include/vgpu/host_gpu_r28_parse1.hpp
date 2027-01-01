// Round 28 part AE (patch 0084, docs/prefill2-r28.md): a module's images decompressed once (VGPU_HOST_GPU_PARSE1=1, off unless exactly 1).
//
// In turbo mode a registered fatbin's images were decompressed twice at the first use of its module: once for the simulator (registered_ptx: the cubin
// pick_cubin runs, or the PTX extract_registered_ptx gives) and again for the card (CardSource::list's fill, with the same calls). With the switch the
// first walk's decompressed images are kept (DecodedKeep) and the second walk takes them instead of decompressing them again: the same bytes (both
// walks are extract_elf_for / extract_ptx of the same fatbin with the same architecture), one zstd pass instead of two. A kept list is handed over once
// and forgotten; a list nobody takes is pushed out, oldest first, when the kept bytes pass a bound.
// No driver, no card in this header (tests/unit/test_turbo_prefill2_r28.cpp).
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <utility>
#include <vector>
#include "vgpu/host_gpu_r28_defaults.hpp"   // (round 28 fold, patch 0090: the switches on when not set)

namespace vgpu::hostgpu::r28p1 {

inline bool switch_on(const char* v) { return v && v[0] == '1' && !v[1]; }
inline bool parse1_on() {
  static const bool on = switch_on(vgpu::hostgpu::r28_env("VGPU_HOST_GPU_PARSE1"));
  return on;
}

// What a kept list is: the fatbin, the architecture it was read for (0 for PTX), and which walk.
// Elf, Ptx: kept by the simulator's walk for the card's fill. PtxSim: kept by the card's fill for the simulator's walk, when the fill came first (part R's
// VGPU_HOST_GPU_LOAD prepares a module's card text on a worker when the program registers it, before the simulator first reads it): only the PTX images
// that run on the card's architecture, which is all the simulator's pick can take when its device is of that architecture (pick_ptx, ptx_runs_on).
enum class Walk : uint8_t { Elf, Ptx, PtxSim };
struct Key {
  const void* fatbin = nullptr;
  uint32_t arch = 0;
  Walk walk = Walk::Elf;
  bool operator==(const Key& o) const { return fatbin == o.fatbin && arch == o.arch && walk == o.walk; }
};

// T has a `text` (std::string) member: FatbinPtx. `max_bytes`: a list that was kept but never taken (a module the card never ran) is memory held for
// nothing, so the oldest go first beyond it.
template <class T>
class DecodedKeep {
 public:
  explicit DecodedKeep(size_t max_bytes = size_t(1) << 30) : max_bytes_(max_bytes) {}
  // Keeps `v` for one take of `k` (a list kept before for `k` is replaced).
  void put(const Key& k, std::vector<T>&& v) {
    size_t b = 0;
    for (const T& x : v) b += x.text.size();
    if (b > max_bytes_) return;
    std::lock_guard<std::mutex> g(mu_);
    drop_locked(k);
    kept_.push_back({k, std::move(v), b});
    bytes_ += b;
    ++puts_;
    while (bytes_ > max_bytes_ && !kept_.empty()) {
      bytes_ -= kept_.front().bytes;
      kept_.pop_front();
      ++pushed_out_;
    }
  }
  // The list kept for `k`, moved out (true), or false (the caller decompresses).
  bool take(const Key& k, std::vector<T>* out) {
    std::lock_guard<std::mutex> g(mu_);
    for (auto it = kept_.begin(); it != kept_.end(); ++it)
      if (it->k == k) {
        *out = std::move(it->v);
        bytes_ -= it->bytes;
        kept_.erase(it);
        ++hits_;
        return true;
      }
    ++misses_;
    return false;
  }
  struct Stats { uint64_t puts, hits, misses, pushed_out; size_t bytes, lists; };
  Stats stats() const {
    std::lock_guard<std::mutex> g(mu_);
    return {puts_, hits_, misses_, pushed_out_, bytes_, kept_.size()};
  }

 private:
  struct Entry { Key k; std::vector<T> v; size_t bytes; };
  void drop_locked(const Key& k) {
    for (auto it = kept_.begin(); it != kept_.end(); ++it)
      if (it->k == k) {
        bytes_ -= it->bytes;
        kept_.erase(it);
        return;
      }
  }
  mutable std::mutex mu_;
  std::deque<Entry> kept_;
  size_t bytes_ = 0, max_bytes_;
  uint64_t puts_ = 0, hits_ = 0, misses_ = 0, pushed_out_ = 0;
};

// The process's counts, for the runtime's summary line (host_gpu_parse1): lists kept, lists the card's fill took, bytes it took, fills that found none.
struct Counts {
  std::atomic<uint64_t> kept{0}, taken{0}, taken_bytes{0}, missed{0};
};
inline Counts& counts() {
  static Counts c;
  return c;
}

}  // namespace vgpu::hostgpu::r28p1
