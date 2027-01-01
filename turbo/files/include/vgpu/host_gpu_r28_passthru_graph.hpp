// Round 28 part U (patch 0077, docs/passthru-r28.md): copy nodes in card graphs. 0062 gives a replay of an executable graph to the card as one graph launch
// when every node is a plain kernel launch; a graph with a copy node ran node by node, every launch through the launch path. ggml-cuda of llama.cpp's
// llama-server (what Ollama 0.40 runs) captures device-to-device copies in its graphs (qwen3.5:4b: twelve of 98,304 bytes in each graph of ~286 nodes).
// With this, a copy of one row from device memory to device memory is a node of the card graph too, captured in its place (cuMemcpyDtoDAsync on the
// capturing stream); its two ranges have to be inside live allocations at every replay, and what it writes is the card's afterwards.
// No driver, no card in this header: what is decided, unit tested (tests/unit/test_turbo_passthru_r28.cpp).
// On with VGPU_HOST_GPU_PASSTHRU=1; VGPU_HOST_GPU_GRAPH_COPY=0 keeps such graphs node by node.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

#include "vgpu/host_gpu_r26_graph.hpp"
#include "vgpu/host_gpu_r28_passthru.hpp"

namespace vgpu::hostgpu::r28pt {

inline bool graph_copy_switch(bool passthru, const char* env) { return passthru && r26g::switch_on(env); }
inline bool graph_copy_on() {
  static const bool on = graph_copy_switch(passthru_env_on(), std::getenv("VGPU_HOST_GPU_GRAPH_COPY"));
  return on;
}

// A copy a card graph can hold: device to device, one row, something to copy, both ends given.
inline bool copy_plain(bool device_to_device, size_t height, size_t depth, size_t bytes, uint64_t dst, uint64_t src) {
  return device_to_device && height == 1 && depth == 1 && bytes > 0 && dst && src;
}

// The copy nodes among a replay's nodes (the others are kernel launches, which the card notes one by one).
inline size_t copy_count(const r26g::NodeView* nodes, size_t n) {
  size_t c = 0;
  for (size_t i = 0; i < n; ++i) c += nodes[i].copy;
  return c;
}

// Capturing a card graph from the noted launches: before each kernel (and once after the last) the copy nodes that stand before it in the replay's order
// are captured. `*at` is the place in `keys`; `copy(key)` captures one and returns the driver's result. Steps over one kernel key at the end.
template <class Copy>
inline int capture_copies(const std::vector<r26g::NodeKey>& keys, size_t* at, Copy&& copy) {
  while (*at < keys.size() && keys[*at].copy) {
    if (const int r = copy(keys[*at])) return r;
    ++*at;
  }
  if (*at < keys.size()) ++*at;
  return 0;
}

// The chunks [first, last] of an allocation at `base` that a copy to [dst, dst + bytes) writes.
inline void copy_chunks(uint64_t base, uint64_t dst, uint64_t bytes, uint64_t chunk, uint64_t* first, uint64_t* last) {
  *first = (dst - base) / chunk;
  *last = (dst - base + bytes - 1) / chunk;
}

}  // namespace vgpu::hostgpu::r28pt
