// Round 36 part C7 (patch 0193, docs/modkey-r36.md): what turbo mode's tables know a module or a kernel by. They used its address, and nothing told them that
// the program had unloaded it: the next module loaded could be given the same address, and then the card ran the old module's kernel of that name (39 of 40 runs
// of a loop of cuModuleLoadData, launch, cuModuleUnload on an A10G gave another module's answer, with no message). A ModKey is a number no other object of the
// process has or had, a copy's included. The tables keep `const void*` keys: key() is the number in that type and is never read through.
#pragma once

#include <atomic>
#include <cstdint>

namespace vgpu {

class ModKey {
 public:
  ModKey() noexcept : v_(next()) {}
  ModKey(const ModKey&) noexcept : v_(next()) {}
  ModKey& operator=(const ModKey&) noexcept {   // (the object now stands for something else)
    v_ = next();
    return *this;
  }
  const void* key() const noexcept { return reinterpret_cast<const void*>(v_); }
  uint64_t number() const noexcept { return v_; }

 private:
  uint64_t v_;
  // The runtime is linked into more than one of the shim libraries, each with a counter of its own, and a module made by one is looked up by another. Two
  // libraries never share a page, so the page of the counter (35 bits of a 47-bit address) tells them apart; 29 bits count. A counter that ran out would
  // carry into the page's bits, after 536 million modules and kernels.
  static uint64_t next() noexcept {
    static std::atomic<uint64_t> n{0};
    return (reinterpret_cast<uint64_t>(&n) >> 12 << 29) + n.fetch_add(1, std::memory_order_relaxed) + 1;
  }
};

}  // namespace vgpu
