// Round 36 part R (docs/resnet-r36.md, patch 0153): VGPU_HOST_GPU_CONVHOT, the host work around a convolution the card's cuDNN runs, done once per plan.
//
// torch.compile's resnet18 is limited by the host under turbo and by the card natively. Its 20 convolutions a call each cost the shims ~13 us beside the
// driver's own execute (RTX 3080 Ti, Ryzen 5900X): the cuDNN shim rebuilt the operation list from the plan's descriptors at every cudnnBackendExecute,
// built the runtime's call from it, and the runtime hashed the shape again and made, finalized and destroyed a variant pack. With the switch on:
//   - the shim keeps, with a finalized plan of one convolution, its operation and the runtime's call (all but the addresses);
//   - the runtime takes the shape's key from that call;
//   - LIBS2_PLAN's plan keeps the variant packs of its last address sets (PackBook).
// The same library call runs with the same plan on the same addresses: no bit changes. "1" on, "0" off; not set: 0090's list (read through r28_env).
//
// Here: the switch and the book of kept packs, without cuDNN (unit test tests/unit/test_turbo_convhot_r36.cpp).
#pragma once

#include <cstdint>
#include <cstdlib>

#include "vgpu/host_gpu_r28_defaults.hpp"

namespace vgpu::hostgpu::r36ch {

inline bool parse(const char* v) { return v && v[0] == '1' && !v[1]; }
inline bool switch_with(const char* (*get)(const char*)) { return parse(r28_env_with("VGPU_HOST_GPU_CONVHOT", get)); }
inline bool process_on() {
  static const bool on = switch_with([](const char* n) -> const char* { return std::getenv(n); });
  return on;
}

// The addresses a finalized variant pack holds.
struct PackKey {
  uint64_t x = 0, w = 0, y = 0, ws = 0;
  bool operator==(const PackKey& o) const { return x == o.x && w == o.w && y == o.y && ws == o.ws; }
};
// The packs of one plan's last kSize address sets; the oldest goes first. The owner destroys what put() and clear() hand back.
struct PackBook {
  static constexpr int kSize = 16;   // (a shape's layers in one network: resnet18's busiest shape has 4)
  PackKey key[kSize];
  void* pack[kSize] = {};
  int next = 0;
  void* find(const PackKey& k) const {
    for (int i = 0; i < kSize; ++i)
      if (pack[i] && key[i] == k) return pack[i];
    return nullptr;
  }
  void* put(const PackKey& k, void* p) {   // -> the pack that lost its place (nullptr: none)
    void* const old = pack[next];
    key[next] = k;
    pack[next] = p;
    next = (next + 1) % kSize;
    return old;
  }
  template <class Destroy>
  void clear(Destroy&& destroy) {
    for (int i = 0; i < kSize; ++i) {
      if (pack[i]) destroy(pack[i]);
      pack[i] = nullptr;
    }
    next = 0;
  }
};

}  // namespace vgpu::hostgpu::r36ch
