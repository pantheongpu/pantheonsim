// Round 26 part E (patch 0062, docs/card-graph-r26.md): turbo mode with a host GPU, CUDA graphs and launches the card is not waited for.
//
// (1) Batching. A launch the card runs is queued on the card's default stream and the call returns (queue_launch); the card is waited for only when
//     something needs what it computed: the gate (an access of the simulator's to memory the card may have written), a launch of the simulator's, a pull,
//     a card operation, a sample's fork, the process's end. A recorded PTX kernel's write map (round 17) is read then, once for every launch since: the
//     map's bytes are only ever set by the kernels, so the map read after several launches names the union of what they wrote.
// (2) Graphs. A program that replays a CUDA graph (llama.cpp's decode, PyTorch's CUDA graphs) gets the same graph built on the card: the first replay runs
//     node by node and notes every kernel the card ran; when every node of the replay was one such launch, the notes are captured into a card graph.
//     A later replay whose nodes are the same (kernel, shape, argument bytes) is one cuGraphLaunch, with one push before it and nothing waited for.
//     Any other replay runs node by node, as before, and is noted again.
// No driver, no card in this header: what is decided, unit tested (tests/unit/test_turbo_card_graph_r26.cpp).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <algorithm>
#include <cstring>
#include <map>
#include <utility>
#include <vector>

#include "vgpu/host_gpu_r28_lean.hpp"   // (round 28 part Y, patch 0081)

namespace vgpu::hostgpu::r26g {

// One kernel node of a graph the runtime is about to replay, in the order the replay runs them. Pointers into the runtime's record, valid during the call.
struct NodeView {
  const void* func = nullptr;   // the host stub the program launched
  unsigned grid[3] = {1, 1, 1}, block[3] = {1, 1, 1};
  size_t shared = 0;
  const std::vector<std::vector<uint8_t>>* args = nullptr;   // the parameter values, one vector a parameter
  // Round 28 part U (patch 0077): a copy node instead, one row of device memory to device memory (vgpu/host_gpu_r28_passthru_graph.hpp).
  bool copy = false;
  uint64_t copy_dst = 0, copy_src = 0, copy_bytes = 0;
  bool edge = false;   // (round 38 part S, patch 0229: the program's programmatic edge from the node before, kept in the card graph, VGPU_HOST_GPU_CARDEDGES)
  const void* entry = nullptr;   // (round 36 part R6, patch 0181: the kernel's ptx::EntryFn when it has been launched on this device, VGPU_HOST_GPU_GRAPHFIRST)
};

// What a card graph keeps of a node to know it again.
struct NodeKey {
  const void* func = nullptr;
  unsigned grid[3] = {0, 0, 0}, block[3] = {0, 0, 0};
  size_t shared = 0;
  std::vector<std::vector<uint8_t>> args;
  bool copy = false;   // (round 28 part U)
  bool edge = false;   // (round 38 part S, patch 0229)
  uint64_t copy_dst = 0, copy_src = 0, copy_bytes = 0;
  static NodeKey of(const NodeView& v) {
    NodeKey k;
    k.copy = v.copy;
    k.edge = v.edge;
    k.copy_dst = v.copy_dst;
    k.copy_src = v.copy_src;
    k.copy_bytes = v.copy_bytes;
    k.func = v.func;
    for (int i = 0; i < 3; ++i) {
      k.grid[i] = v.grid[i];
      k.block[i] = v.block[i];
    }
    k.shared = v.shared;
    if (v.args) k.args = *v.args;
    return k;
  }
  bool matches(const NodeView& v) const {
    if (v.copy != copy || (copy && (v.copy_dst != copy_dst || v.copy_src != copy_src || v.copy_bytes != copy_bytes))) return false;   // (round 28 part U)
    if (v.func != func || v.shared != shared || v.edge != edge) return false;
    for (int i = 0; i < 3; ++i)
      if (v.grid[i] != grid[i] || v.block[i] != block[i]) return false;
    const size_t n = v.args ? v.args->size() : 0;
    if (n != args.size()) return false;
    const bool r28lean = r28lean::lean_env_on();   // (round 28 part Y, patch 0081: the same comparison, 4- and 8-byte arguments without a library call)
    for (size_t i = 0; i < n; ++i) {
      const std::vector<uint8_t>& a = (*v.args)[i];
      if (a.size() != args[i].size()) return false;
      if (r28lean ? !r28lean::bytes_equal(a.data(), args[i].data(), a.size()) : (!a.empty() && std::memcmp(a.data(), args[i].data(), a.size()) != 0)) return false;
    }
    return true;
  }
};

// Every node of the replay is the one the card graph was made from, in the same order.
inline bool keys_match(const std::vector<NodeKey>& keys, const NodeView* v, size_t n) {
  if (keys.size() != n) return false;
  for (size_t i = 0; i < n; ++i)
    if (!keys[i].matches(v[i])) return false;
  return true;
}

// The fewest kernel nodes a graph needs to be made on the card (one node is one launch either way).
constexpr size_t kMinNodes = 2;
// The most card graphs kept; the least recently replayed goes first.
constexpr size_t kMaxPlans = 32;

// A replay that ran node by node gives a card graph when every one of its kernel nodes was one plain card launch the replay's thread noted (`notes`), no
// launch was refused a place in a graph (`bad`: not queued, cooperative, through another path), and the graph has nothing but kernel nodes (`plain`).
inline bool learned_all(size_t nodes, size_t notes, bool bad, bool plain) { return plain && !bad && nodes >= kMinNodes && notes == nodes; }

// Whether a launch on the card is queued and not waited for. Before round 26 only with several simulated devices (each card's work at the same time); now
// also with one (VGPU_HOST_GPU_BATCH, on by default), but not with a kernel that is given mapped host memory: the program reads that memory itself, with no
// gate in between that could wait for the card. Never in a verify run (it reads the card's memory straight after), for a kernel that prints (the driver prints
// at the synchronisation), with the write-through path, or with the performance rules (VGPU_HOST_GPU_FIT=0, which time each launch).
struct QueueAsk {
  bool batch_on = true;
  bool turbo = false, fit_send = false, resident = false, verify = false, prints = false, host_args = false, several_devices = false;
};
inline bool queue_launch(const QueueAsk& q) {
  if (!q.turbo || !q.fit_send || !q.resident || q.verify || q.prints) return false;
  return q.several_devices || (q.batch_on && !q.host_args);
}

// A switch of turbo's kind: on unless its text is exactly "0".
inline bool switch_on(const char* v) { return !(v && v[0] == '0' && !v[1]); }

// VGPU_HOST_GPU_GRAPH_VERIFY: 0 (unset) no check; N: every Nth replay of a card graph also runs in the simulator and the memory is compared.
inline unsigned verify_every(const char* v) {
  if (!v || !*v) return 0;
  char* end = nullptr;
  const unsigned long n = std::strtoul(v, &end, 10);
  return end == v ? 0 : static_cast<unsigned>(n);
}

// The bytes that differ between the card's copy and the simulator's.
inline uint64_t differing_bytes(const uint8_t* a, const uint8_t* b, size_t n) {
  uint64_t d = 0;
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    uint64_t x, y;
    std::memcpy(&x, a + i, 8);
    std::memcpy(&y, b + i, 8);
    if (x == y) continue;
    for (int k = 0; k < 8; ++k) d += a[i + k] != b[i + k];
  }
  for (; i < n; ++i) d += a[i] != b[i];
  return d;
}

// The same differences read as binary16 (the KV cache and most of ggml's activations are half: a binary32 reading of two halves says nothing). Over every
// half that differs, both sides finite: the largest absolute difference, and the largest relative one where the larger side is at least `floor` (a relative
// error of values next to zero is noise).
inline float half_to_float(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ffu;
  uint32_t bits;
  if (e == 0) {
    if (!m) bits = sign;
    else {   // subnormal: normalise
      int k = -1;
      uint32_t mm = m;
      do { ++k; mm <<= 1; } while (!(mm & 0x400u));
      bits = sign | ((127 - 15 - k) << 23) | ((mm & 0x3ffu) << 13);
    }
  } else if (e == 31) bits = sign | 0x7f800000u | (m << 13);
  else bits = sign | ((e + 112) << 23) | (m << 13);
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}
struct HalfDiff {
  uint64_t halves = 0;   // halves that differ, both finite
  uint64_t nonfinite = 0;   // halves that differ where a side is Inf or NaN
  double max_abs = 0, max_rel = 0;
  void add(const uint8_t* a, const uint8_t* b, size_t n, double floor = 1e-3) {
    for (size_t i = 0; i + 2 <= n; i += 2) {
      uint16_t x, y;
      std::memcpy(&x, a + i, 2);
      std::memcpy(&y, b + i, 2);
      if (x == y) continue;
      const float fx = half_to_float(x), fy = half_to_float(y);
      if (!(fx - fx == 0.0f) || !(fy - fy == 0.0f)) { ++nonfinite; continue; }
      ++halves;
      const double d = fx > fy ? double(fx) - fy : double(fy) - fx, m = std::max(fx < 0 ? -double(fx) : double(fx), fy < 0 ? -double(fy) : double(fy));
      max_abs = std::max(max_abs, d);
      if (m >= floor) max_rel = std::max(max_rel, d / m);
    }
  }
};

// The card graphs, by the runtime's executable graph, the least recently used dropped beyond kMaxPlans (put returns what it dropped, for the caller to free).
template <class Plan>
struct PlanTable {
  struct Entry {
    Plan plan;
    uint64_t used = 0;
  };
  std::map<const void*, Entry> by_exec;
  uint64_t clock = 0;
  size_t limit = kMaxPlans;   // (round 38 part C, patch 0219: more with VGPU_HOST_GPU_GRAPHSEG)
  Plan* find(const void* exec) {
    const auto it = by_exec.find(exec);
    if (it == by_exec.end()) return nullptr;
    it->second.used = ++clock;
    return &it->second.plan;
  }
  // Replaces the plan of `exec` (the old one is returned in `dropped`) and drops the least recently used beyond the limit.
  void put(const void* exec, Plan&& p, std::vector<Plan>* dropped) {
    if (const auto it = by_exec.find(exec); it != by_exec.end()) {
      dropped->push_back(std::move(it->second.plan));
      by_exec.erase(it);
    }
    while (by_exec.size() >= limit) {
      auto oldest = by_exec.begin();
      for (auto it = by_exec.begin(); it != by_exec.end(); ++it)
        if (it->second.used < oldest->second.used) oldest = it;
      dropped->push_back(std::move(oldest->second.plan));
      by_exec.erase(oldest);
    }
    by_exec[exec] = Entry{std::move(p), ++clock};
  }
  bool drop(const void* exec, std::vector<Plan>* dropped) {
    const auto it = by_exec.find(exec);
    if (it == by_exec.end()) return false;
    dropped->push_back(std::move(it->second.plan));
    by_exec.erase(it);
    return true;
  }
  size_t size() const { return by_exec.size(); }
};

// ---- the runtime's calls (nvidia/src/runtime_r26_graph.inc), answered by the host-GPU runtime (src/runtime/host_gpu_r26_graph.inc) ----
// Turbo mode with a card that started, one simulated device, VGPU_HOST_GPU_GRAPH not 0, no verify of the per-launch kind.
bool graphs_wanted();
// A replay of `exec` whose kernel nodes are `nodes` (the graph has nothing else): true when the whole replay was given to the card as one graph launch.
bool replay_on_card(const void* exec, const NodeView* nodes, size_t n);
// (round 38 part S, patch 0229) A replay of a graph nobody has touched since replay_on_card last ran it whole: Ran or NodeByNode as that answers, or Ask (nothing done:
// the card has no card graph of it any more, or something wants the nodes; the caller reads them and calls replay_on_card).
enum class SameGraph { Ran, NodeByNode, Ask };
SameGraph replay_same(const void* exec);
// Around a replay that runs node by node: what the card ran is noted, and a card graph is made at the end when every node was a card launch.
void learn_begin(const void* exec);
void learn_end(const void* exec, const NodeView* nodes, size_t n, bool plain);

}  // namespace vgpu::hostgpu::r26g
