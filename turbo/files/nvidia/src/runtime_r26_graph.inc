// Round 26 part E (patch 0062, docs/card-graph-r26.md; vgpu/host_gpu_r26_graph.hpp): the runtime's side of CUDA graphs built on the card in turbo mode.
// Included in runtime_api.cpp before cudaGraphLaunch_body. A launch of an executable graph whose nodes are all plain kernel nodes (the runtime's own kernel
// launches, enabled, no launch attributes, no cooperative or cluster launch, no programmatic edges before round 28; docs/models-r28.md: now taken, vgpu/host_gpu_r28_models.hpp) is offered to the host-GPU runtime whole: when the card
// has a graph made from an earlier replay of the same nodes, that one graph launch is the replay. Otherwise the replay runs node by node, as before, and what
// the card ran of it is noted to make that graph. Not while a profiler listens (it is told of every node's work), nor for a device graph.
#include "vgpu/host_gpu_r26_graph.hpp"
#include "vgpu/host_gpu_r28_models.hpp"   // (round 28 part N: which graph edges a card graph may hold)

namespace r26g_rt {

// Why a node is not plain (nullptr: it is).
const char* not_plain(const GraphNodeRec& n) {
  if (n.type != cudaGraphNodeTypeKernel) return n.type == cudaGraphNodeTypeMemcpy ? "a copy node" : n.type == cudaGraphNodeTypeMemset ? "a fill node" : n.type == cudaGraphNodeTypeEmpty ? "an empty node" : "a node of another type";
  if (!n.enabled) return "a disabled node";
  if (n.work.host_op) return "a host-computed library call";
  if (n.child || !n.cond.bodies.empty()) return "a child or conditional graph";
  if (!n.attrs.empty()) return "launch attributes";
  static const bool pdl = vgpu::hostgpu::r28n::pdl_on(std::getenv("VGPU_HOST_GPU_GRAPH_PDL"));   // (round 28: programmatic edges, ggml on sm_90+)
  for (const auto& kv : n.edge_from)
    if (const char* why = vgpu::hostgpu::r28n::edge_refusal(kv.second.from_port, kv.second.to_port, kv.second.type, pdl)) return why;
  if (n.work.cooperative || n.work.cluster[0] || n.work.cluster[1] || n.work.cluster[2]) return "a cooperative or cluster launch";
  if (!n.work.func) return "no kernel";
  return nullptr;
}

bool plain(const GraphRec& g) {
  if (g.invalidated || g.nodes.empty()) return false;
  for (const auto& up : g.nodes)
    if (const char* why = not_plain(*up)) {
      static std::atomic<int> told{0};
      if (const char* w = std::getenv("VGPU_HOST_GPU_GRAPH_WHY"); w && vgpu::hostgpu::r26g::switch_on(w) && told.fetch_add(1) < 8)
        std::fprintf(stderr, "host_gpu_graph: a graph of %zu nodes runs node by node: %s (node type %d)\n", g.nodes.size(), why, static_cast<int>(up->type));
      return false;
    }
  return true;
}

// The kernel nodes in the order run_graph runs them.
void views(const GraphRec& g, std::vector<vgpu::hostgpu::r26g::NodeView>* out) {
  out->clear();
  for (const GraphNodeRec* n : topological_order(g)) {
    vgpu::hostgpu::r26g::NodeView v;
    v.func = n->work.func;
    v.grid[0] = n->work.grid.x;
    v.grid[1] = n->work.grid.y;
    v.grid[2] = n->work.grid.z;
    v.block[0] = n->work.block.x;
    v.block[1] = n->work.block.y;
    v.block[2] = n->work.block.z;
    v.shared = n->work.shared;
    v.args = &n->work.arg_bytes;
    out->push_back(v);
  }
}

// The replay of a plain graph that runs node by node: what the card ran is noted between begin and end (also when the replay ends by an exception).
struct Learning {
  const void* exec = nullptr;
  bool on = false;
  cudaError_t failed = cudaSuccess;   // the card graph's launch failed and the program is told (offer)
  std::vector<vgpu::hostgpu::r26g::NodeView> v;
  void begin(const void* e) {
    exec = e;
    on = true;
    vgpu::hostgpu::r26g::learn_begin(e);
  }
  void end(const GraphRec* replay) {
    if (!on) return;
    on = false;
    if (replay) views(*replay, &v);
    else v.clear();
    vgpu::hostgpu::r26g::learn_end(exec, v.data(), v.size(), replay != nullptr);
  }
  ~Learning() {
    if (on) end(nullptr);
  }
};

// Before the replay: true when the card ran the whole graph (one graph launch). The candidates are looked at under the graph lock; the card is given the
// replay under the API lock (a launch's own), never under both (an instantiation takes them in the other order). Otherwise `l` notes the replay to come,
// or holds the error of a card graph that failed to launch (l->failed).
bool offer(cudaGraphExec_t exec, cudaStream_t stream, Learning* l) {
  if (vgpu::profiling::enabled() || vgpu::profiling::hooked() || !vgpu::hostgpu::r26g::graphs_wanted()) return false;
  {
    std::lock_guard<std::mutex> lock(g_graph_mu);
    const auto it = g_graph_execs.find(static_cast<void*>(exec));
    if (it == g_graph_execs.end() || stream_capture(stream) || g_device_graphs.count(static_cast<void*>(exec)) ||
        g_exec_auto_free.count(static_cast<void*>(exec)) || !plain(*it->second))
      return false;
    views(*it->second, &l->v);
  }
  bool done = false;
  const cudaError_t e = guard("cudaGraphLaunch", [&](State&) -> cudaError_t {
    done = vgpu::hostgpu::r26g::replay_on_card(exec, l->v.data(), l->v.size());
    return cudaSuccess;
  });
  if (e != cudaSuccess) {
    l->failed = e;
    return false;
  }
  if (!done) l->begin(exec);
  return done;
}

}  // namespace r26g_rt
