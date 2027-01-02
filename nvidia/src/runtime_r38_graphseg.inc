// Round 38 part C (patch 0219, docs/prefill-r38.md; vgpu/host_gpu_r38_prefill.hpp): a graph the card cannot hold whole, replayed in segments
// (VGPU_HOST_GPU_GRAPHSEG=1). Included in runtime_api.cpp after runtime_r26_graph.inc; what a node must be to go into a card graph is r26g_rt's not_plain.
#include "vgpu/host_gpu_r38_prefill.hpp"

namespace r38seg {
namespace r26 = vgpu::hostgpu::r26g;
namespace pf = vgpu::hostgpu::r38pf;

std::mutex g_mu;                            // (alone: no other lock is taken under it)
std::map<const void*, size_t> g_segments;   // an exec replayed in segments, and how many it had at most

// One node as the card is asked about it (r26g_rt::not_plain has let it through; views() reads a whole graph).
r26::NodeView view(const GraphNodeRec& n) {
  r26::NodeView v;
  if (n.type == cudaGraphNodeTypeMemcpy) {
    v.copy = true;
    v.copy_dst = reinterpret_cast<uint64_t>(n.work.dst);
    v.copy_src = reinterpret_cast<uint64_t>(n.work.src);
    v.copy_bytes = n.work.bytes;
    return v;
  }
  v.func = n.work.func;
  v.grid[0] = n.work.grid.x;
  v.grid[1] = n.work.grid.y;
  v.grid[2] = n.work.grid.z;
  v.block[0] = n.work.block.x;
  v.block[1] = n.work.block.y;
  v.block[2] = n.work.block.z;
  v.shared = n.work.shared;
  v.args = &n.work.arg_bytes;
  return v;
}
// The kernels already launched on this device, as offer() names them for VGPU_HOST_GPU_GRAPHFIRST (patch 0181). The API lock held.
void find_entries(State& s, std::vector<r26::NodeView>& views) {
  static const bool r36nl = vgpu::hostgpu::r36nl::switch_on(vgpu::hostgpu::r28_env("VGPU_HOST_GPU_GRAPHFIRST"));
  if (!r36nl || t_current_device < 0 || !s.rt) return;
  const uint64_t epoch = current(s).unload_epoch();
  const unsigned slot = static_cast<unsigned>(t_current_device);
  for (r26::NodeView& v : views) {
    if (v.copy) continue;
    const auto it = s.kernels.find(v.func);
    if (it == s.kernels.end() || slot >= std::size(it->second.resolved)) continue;
    const KernelInfo::Resolved& r = it->second.resolved[slot];
    if (r.fn && r.unload_epoch == epoch) v.entry = r.fn;
  }
}

// Whether this launch is replayed in segments (g_graph_mu held). Where offer() does not ask the card, neither does this; a graph with a node whose own run
// starts other graphs or changes what memory exists goes node by node as before.
bool wanted(cudaGraphExec_t exec, const GraphRec& g, bool auto_free) {
  if (auto_free || g.invalidated || g.nodes.size() < 2 || !pf::segments_on() || vgpu::profiling::enabled() || vgpu::profiling::hooked() ||
      g_device_graphs.count(static_cast<void*>(exec)))
    return false;
  for (const auto& n : g.nodes)
    if (n->child || !n->cond.bodies.empty() || n->type == cudaGraphNodeTypeMemAlloc || n->type == cudaGraphNodeTypeMemFree || n->type == cudaGraphNodeTypeGraph) return false;
  return true;
}

// What the card ran of a segment is noted from here on; ended once, also by an exception (then nothing is learned).
struct Noted {
  const void* key;
  bool on = true;
  explicit Noted(const void* k) : key(k) { r26::learn_begin(k); }
  void end(const std::vector<r26::NodeView>& v) {
    on = false;
    r26::learn_end(key, v.data(), v.size(), true);
  }
  ~Noted() {
    if (on) r26::learn_end(key, nullptr, 0, false);
  }
};

// The replay (run_graph's order and its rules between nodes; no lock held).
cudaError_t run(cudaGraphExec_t exec, GraphRec& g, cudaStream_t stream) {
  const std::vector<GraphNodeRec*> order = r26g_rt::r28_order(g);
  if (order.size() != g.nodes.size()) return cudaErrorInvalidValue;
  std::vector<pf::Kind> kinds;
  kinds.reserve(order.size());
  for (const GraphNodeRec* n : order)
    kinds.push_back(r26g_rt::not_plain(*n) ? pf::Kind::Other : n->type == cudaGraphNodeTypeMemcpy ? pf::Kind::Copy : pf::Kind::Kernel);
  const std::vector<pf::Segment> segments = pf::cut(kinds);
  if (pf::any_card(segments)) {
    std::lock_guard<std::mutex> lock(g_mu);
    size_t& had = g_segments[static_cast<const void*>(exec)];
    had = std::max(had, segments.size());
  }
  size_t card = 0, by_node = 0, place = 0;
  std::vector<r26::NodeView> v;
  for (const pf::Segment& s : segments) {
    const void* const key = pf::segment_key(static_cast<const void*>(exec), place++);
    std::optional<Noted> noted;
    if (s.card) {
      v.clear();
      for (size_t i = s.first; i < s.last; ++i) v.push_back(view(*order[i]));
      bool done = false;
      const cudaError_t e = guard("cudaGraphLaunch", [&](State& st) -> cudaError_t {
        find_entries(st, v);
        done = r26::replay_on_card(key, v.data(), v.size());
        return cudaSuccess;
      });
      if (e != cudaSuccess) return e;
      if (done) {
        ++card;
        continue;
      }
      noted.emplace(key);
    }
    ++by_node;
    for (size_t i = s.first; i < s.last; ++i) {
      const cudaError_t rc = run_graph_node(order[i], stream);
      if (rc != cudaSuccess) return rc;
      if (sticky_error() != cudaSuccess) return cudaSuccess;
    }
    if (noted) noted->end(v);
  }
  pf::replayed(card, by_node);
  return cudaSuccess;
}

// The program destroyed an exec: its segments' card graphs may go to the next one of the same kernels. No lock held.
void gone(const void* exec) {
  size_t n = 0;
  {
    std::lock_guard<std::mutex> lock(g_mu);
    const auto it = g_segments.find(exec);
    if (it == g_segments.end()) return;
    n = it->second;
    g_segments.erase(it);
  }
  pf::exec_gone(exec, n);
}
}  // namespace r38seg
