// Round 29 part B (patch 0092, docs/qwen4prefill-r29.md): a verify run (VGPU_HOST_GPU_VERIFY) whose cost per launch follows what the launch names, not
// what is live. VGPU_HOST_GPU_VERIFY_NARROW (off unless set).
//
// The rule before: every launch of a verify run copied EVERY live range back from the card and compared all of it with the simulator's memory, and gave
// every card copy up before the simulator ran the launch (so the next launch pushed whatever the compare had not found equal). That is O(live bytes) per
// launch: Qwen4-35B-A3B-FP8 holds 55 GiB on the device, and its weight load ran at 7.3 s per tensor (projected > 2 h, decode never reached).
//
// With the switch (1 or on):
//  - the launch's own allocations (those an 8-byte word of its argument bytes points into, the scan the trace file already makes) up to
//    VGPU_HOST_GPU_VERIFY_NARROW_MAX MiB (default 64) are copied back, compared and given up, as before;
//  - every other allocation (a larger one of the launch's too: PyTorch's expandable segments put all of Qwen4's weights in one) keeps its card copy (Where::Both: it was pushed before the launch, and a launch writes through its arguments). Nothing of it
//    is copied or compared. The simulator then runs the launch with those chunks card-valid, so the gate sees each of its writes there and makes the
//    chunk the simulator's (Residency::sim_write; a Both chunk is never pulled);
//  - after the simulator's run, the chunks of those allocations that it wrote (Host now) are read from the card and compared too, then shared again where
//    they agree.
// What it does not see: a store the card made through a pointer held in memory (not in the arguments) to a place the simulator did not store to. That
// card copy is then wrong and stays Both until the simulator writes the chunk; the program's results are the simulator's either way (verify never gives
// the program the card's bytes). `check` measures it: it does the narrow run and, after it, the old full compare of everything that stayed Both, and
// counts the chunks that differ there (host_gpu_verify_narrow: missed=), which it gives back to the simulator.
//
// This header is the part with no driver in it (tests/unit/test_turbo_verify_r29.cpp); the runtime's side is src/runtime/host_gpu_r29_verify_members.inc.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <utility>
#include <vector>

namespace vgpu::hostgpu::r29v {

struct Switch {
  bool on = false, check = false;
};
inline Switch parse_switch(const char* v) {
  Switch s;
  if (!v || !*v) return s;
  const std::string_view x(v);
  if (x == "1" || x == "on") s.on = true;
  else if (x == "check") s.on = s.check = true;
  return s;
}

// The allocations (base, size) that the launch's argument bytes point into, sorted by base, each once. `find(value, &base, &size)` answers whether a value is
// an address inside a live allocation (MemoryManager::find_allocation). Words at every 8-byte offset of every argument (a struct argument holds its pointers
// at 8-byte offsets; a 4-byte scalar pair read as one word is a pointer only by accident, and then one more allocation is compared: harmless).
template <class Find>
std::vector<std::pair<uint64_t, uint64_t>> arg_allocations(const std::vector<std::vector<uint8_t>>& args, Find&& find) {
  std::vector<std::pair<uint64_t, uint64_t>> out;
  for (const auto& a : args)
    for (size_t i = 0; i + 8 <= a.size(); i += 8) {
      uint64_t v, b = 0, sz = 0;
      std::memcpy(&v, a.data() + i, 8);
      if (v && find(v, &b, &sz)) out.emplace_back(b, sz);
    }
  std::sort(out.begin(), out.end());
  out.erase(std::unique(out.begin(), out.end(), [](const auto& x, const auto& y) { return x.first == y.first; }), out.end());
  return out;
}

// VGPU_HOST_GPU_VERIFY_NARROW_MAX in MiB (default 64; 0: no allocation is copied back whole, every one is compared where the simulator wrote).
inline uint64_t parse_max(const char* v) {
  if (!v || !*v) return uint64_t{64} << 20;
  char* end = nullptr;
  const unsigned long long n = std::strtoull(v, &end, 10);
  return end && *end == 0 ? static_cast<uint64_t>(n) << 20 : uint64_t{64} << 20;
}
// The launch's allocations larger than `max` bytes leave the list.
inline void drop_large(std::vector<std::pair<uint64_t, uint64_t>>& set, uint64_t max) {
  set.erase(std::remove_if(set.begin(), set.end(), [&](const auto& x) { return x.second > max; }), set.end());
}

inline bool named(const std::vector<std::pair<uint64_t, uint64_t>>& set, uint64_t base) {
  const auto it = std::lower_bound(set.begin(), set.end(), std::make_pair(base, uint64_t{0}));
  return it != set.end() && it->first == base;
}

// Runs of consecutive chunk indices [first, first + count) of a sorted list, as byte ranges of an allocation of `size` bytes at `base` (the last chunk is short
// when the size is not a multiple of the chunk).
inline std::vector<std::pair<uint64_t, uint64_t>> chunk_byte_runs(uint64_t base, uint64_t size, const std::vector<uint64_t>& idx, uint64_t chunk) {
  std::vector<std::pair<uint64_t, uint64_t>> out;
  for (size_t i = 0; i < idx.size();) {
    size_t j = i + 1;
    while (j < idx.size() && idx[j] == idx[j - 1] + 1) ++j;
    const uint64_t lo = idx[i] * chunk, hi = std::min<uint64_t>(size, (idx[j - 1] + 1) * chunk);
    if (lo < hi) out.emplace_back(base + lo, hi - lo);
    i = j;
  }
  return out;
}

struct Stats {
  uint64_t launches = 0;          // verified launches that took the narrow way
  uint64_t named_bytes = 0;       // bytes of the launches' own allocations, copied back and compared
  uint64_t kept_bytes = 0;        // bytes of the other allocations left card-valid (summed over launches)
  uint64_t written_chunks = 0;    // chunks of the other allocations the simulator wrote, compared after its run
  uint64_t written_differ = 0;    // ... of which the card's bytes differ
  uint64_t check_chunks = 0;      // (check) chunks that stayed Both, compared after the run
  uint64_t missed = 0;            // (check) ... that differ: a card store the narrow rule did not see
  double copy_s = 0, compare_s = 0;
};

}  // namespace vgpu::hostgpu::r29v
