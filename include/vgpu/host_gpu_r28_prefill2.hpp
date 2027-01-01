// Round 28 part AE (patch 0084, docs/prefill2-r28.md): a card graph that follows its graph's new shapes.
//
// VGPU_HOST_GPU_GRAPHSHAPE=1 (off unless exactly 1). llama-server (Ollama 0.40) keeps one executable graph per graph of ggml's and, when a prompt of
// another length comes, updates that one exec in place (cudaGraphExecUpdate: the same kernels in the same order, other grids and other arguments).
// The card graph made of the exec (patch 0062, vgpu/host_gpu_r26_graph.hpp) is known again only by every node's exact bytes, so such a replay was
// "mismatched": the card graph was dropped, the replay ran node by node and a new card graph was made, for a shape the next prompt does not have.
// With the switch, a replay whose nodes are the card graph's nodes in kind, kernel and argument sizes (only grids, block shapes, shared bytes,
// argument values and copy ranges differ) gives the card graph the new values (the kernels captured again with them and cuGraphExecUpdate on the
// card's exec; a fresh exec when the driver refuses the update) and the replay is the card's one graph launch. The kernels and their order are the
// ones the card ran node by node when the graph was learned: the card's bits are the ones the node-by-node replay gives.
// No driver, no card in this header: what is decided, unit tested (tests/unit/test_turbo_prefill2_r28.cpp).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "vgpu/host_gpu_r26_graph.hpp"
#include "vgpu/host_gpu_r28_parse1.hpp"   // (VGPU_HOST_GPU_PARSE1, the same patch)

namespace vgpu::hostgpu::r28pf2 {

// Off unless the text is exactly "1" (round 28's rule for a new switch).
inline bool switch_on(const char* v) { return v && v[0] == '1' && !v[1]; }

// Why a mismatched replay cannot take the card graph with new values (None: it can).
enum class Refusal : uint8_t {
  None = 0,
  NotLearned,   // the card graph's kernels were not launched with the program's own arguments and shapes when it was made (a fused copy, another path)
  Count,        // another number of nodes
  Kind,         // a kernel node where the graph had a copy node, or the other way round
  Func,         // another kernel at a place
  Args,         // another number of arguments, or an argument of another size
  HostArg,      // an argument that points into mapped host memory (the runtime's check)
  Shared,       // more dynamic shared memory than the kernel was allowed when the graph was made, above the 48 KiB every kernel has
  Same,         // nothing differs (the caller has the exact match already)
  kCount
};
inline const char* refusal_name(Refusal r) {
  static const char* const n[] = {"none", "not_learned", "count", "kind", "func", "args", "host_arg", "shared", "same"};
  return n[static_cast<size_t>(r)];
}

// What the card graph knows of each of its kernel nodes (in the order of its keys, copy nodes skipped): the card's function and the most dynamic
// shared memory it was launched with. `exact` is false when the kernel the card ran was not launched with the node's own values (then no update).
struct KernelCard {
  void* f = nullptr;   // (CUfunction)
  unsigned shared = 0;
  bool exact = true;
};

// Whether the notes a card graph was made from are the keys' own launches: every kernel key's grid, block, shared bytes and argument bytes are the
// note's (the card ran exactly what the program's node said), and no note has a copy of its own ahead of it (patch 0076's fused copy).
template <class Note>
inline bool notes_exact(const std::vector<r26g::NodeKey>& keys, const std::vector<Note>& notes) {
  size_t k = 0;
  for (const r26g::NodeKey& key : keys) {
    if (key.copy) continue;
    if (k >= notes.size()) return false;
    const Note& n = notes[k++];
    if (n.r28fusion_bytes) return false;
    for (int i = 0; i < 3; ++i)
      if (n.grid[i] != key.grid[i] || n.block[i] != key.block[i]) return false;
    if (n.shared != key.shared || n.params != key.args) return false;
  }
  return k == notes.size();
}

// The comparison of a replay with the card graph's keys: Refusal::None and `changed` (how many nodes differ) when only values differ.
inline Refusal compare(const std::vector<r26g::NodeKey>& keys, const r26g::NodeView* v, size_t n, size_t* changed) {
  *changed = 0;
  if (keys.size() != n) return Refusal::Count;
  for (size_t i = 0; i < n; ++i) {
    const r26g::NodeKey& k = keys[i];
    if (k.copy != v[i].copy) return Refusal::Kind;
    if (k.copy) {
      *changed += !k.matches(v[i]);
      continue;
    }
    if (k.func != v[i].func) return Refusal::Func;
    const size_t na = v[i].args ? v[i].args->size() : 0;
    if (na != k.args.size()) return Refusal::Args;
    for (size_t a = 0; a < na; ++a)
      if ((*v[i].args)[a].size() != k.args[a].size()) return Refusal::Args;
    *changed += !k.matches(v[i]);
  }
  return *changed ? Refusal::None : Refusal::Same;
}

// The shared-memory rule: a kernel may be given up to 48 KiB, or as much as it had when the graph was made (the attribute the card path set then).
constexpr unsigned kSharedFree = 48 * 1024;
inline bool shared_fits(unsigned asked, unsigned had) { return asked <= kSharedFree || asked <= had; }

// The words of an argument that could be pointers (8-byte aligned, the runtime's own rule for its mapped-host check).
template <class IsHost>
inline bool args_host(const std::vector<std::vector<uint8_t>>& args, IsHost&& is_host) {
  for (const auto& a : args)
    for (size_t i = 0; i + 8 <= a.size(); i += 8) {
      uint64_t w;
      std::memcpy(&w, &a[i], 8);
      if (w && is_host(w)) return true;
    }
  return false;
}

}  // namespace vgpu::hostgpu::r28pf2
