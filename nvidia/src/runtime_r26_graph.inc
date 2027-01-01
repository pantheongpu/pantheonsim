// Round 26 part E (patch 0062, docs/card-graph-r26.md; vgpu/host_gpu_r26_graph.hpp): the runtime's side of CUDA graphs built on the card in turbo mode.
// Included in runtime_api.cpp before cudaGraphLaunch_body. A launch of an executable graph whose nodes are all plain kernel nodes (the runtime's own kernel
// launches, enabled, no launch attributes, no cooperative or cluster launch, no programmatic edges before round 28; docs/models-r28.md: now taken, vgpu/host_gpu_r28_models.hpp) is offered to the host-GPU runtime whole: when the card
// has a graph made from an earlier replay of the same nodes, that one graph launch is the replay. Otherwise the replay runs node by node, as before, and what
// the card ran of it is noted to make that graph. Not while a profiler listens (it is told of every node's work), nor for a device graph.
#include "vgpu/host_gpu_r26_graph.hpp"
#include "vgpu/host_gpu_r28_models.hpp"   // (round 28 part N: which graph edges a card graph may hold)
#include "vgpu/host_gpu_r28_passthru.hpp"   // (round 28 part U, patch 0077)
#include "vgpu/host_gpu_r28_passthru_graph.hpp"
#include "vgpu/host_gpu_r28_fold.hpp"   // (the fold: part N's edge rule for the edges into part U's copy node)
#include "vgpu/host_gpu_r36_exitlines.hpp"   // (patch 0173)
#include "vgpu/host_gpu_r28_lean.hpp"   // (round 28 part Y, patch 0081)
#include <mutex>

namespace r26g_rt {
void r38_edges(const std::vector<GraphNodeRec*>& order, std::vector<vgpu::hostgpu::r26g::NodeView>* out);

// Why a node is not plain (nullptr: it is).
// Round 28 part U (patch 0077, docs/passthru-r28.md): a copy node a card graph can hold: one row, device memory to device memory, as cudaMemcpyAsync on a
// capturing stream records it (ggml-cuda of llama.cpp's llama-server, which Ollama 0.40 runs, captures twelve of them in every graph of qwen3.5:4b).
// The fold (docs/fold-r28.md): the edges into a copy node are asked what the edges into a kernel node are (part N's rule, not_plain below).
bool r28fold_copy_edges_fit(const GraphNodeRec& n) {
  static const bool pdl = vgpu::hostgpu::r28n::pdl_on(std::getenv("VGPU_HOST_GPU_GRAPH_PDL"));
  for (const auto& kv : n.edge_from) {
    const vgpu::hostgpu::r28fold::Edge e{static_cast<unsigned>(kv.second.from_port), static_cast<unsigned>(kv.second.to_port), static_cast<unsigned>(kv.second.type)};
    if (vgpu::hostgpu::r28fold::copy_edges_refusal(&e, 1, pdl)) return false;
  }
  return true;
}
bool r28_card_copy(const GraphNodeRec& n) {
  return n.type == cudaGraphNodeTypeMemcpy && vgpu::hostgpu::r28pt::graph_copy_on() && n.enabled && !n.work.host_op && !n.work.array_copy && !n.child && n.cond.bodies.empty() &&
         n.attrs.empty() && r28fold_copy_edges_fit(n) &&
         vgpu::hostgpu::r28pt::copy_plain(n.work.copy_kind == cudaMemcpyDeviceToDevice, n.work.height, n.work.depth, n.work.bytes, reinterpret_cast<uint64_t>(n.work.dst),
                                          reinterpret_cast<uint64_t>(n.work.src));
}

const char* not_plain(const GraphNodeRec& n) {
  if (r28_card_copy(n)) return nullptr;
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
      // (round 28 part U: what the copy or fill is, for the next thing to make replayable)
      if (const char* w = std::getenv("VGPU_HOST_GPU_GRAPH_WHY"); w && vgpu::hostgpu::r26g::switch_on(w) && told.load() <= 8 &&
          (up->type == cudaGraphNodeTypeMemcpy || up->type == cudaGraphNodeTypeMemset)) {
        size_t copies = 0, fills = 0, kernels = 0, at = 0, first = 0;
        for (const auto& n : g.nodes) {
          copies += n->type == cudaGraphNodeTypeMemcpy;
          fills += n->type == cudaGraphNodeTypeMemset;
          kernels += n->type == cudaGraphNodeTypeKernel;
          if (n.get() == up.get()) first = at;
          ++at;
        }
        std::fprintf(stderr, "host_gpu_graph:   %zu kernel, %zu copy, %zu fill nodes; the first at place %zu: kind %d, %zu bytes x %zu x %zu, dst %p src %p, closure %d, %zu dependencies\n",
                     kernels, copies, fills, first, static_cast<int>(up->work.copy_kind), up->work.bytes, up->work.height, up->work.depth, up->work.dst, up->work.src,
                     up->work.host_op ? 1 : 0, up->deps.size());
      }
      return false;
    }
  return true;
}

// The kernel nodes in the order run_graph runs them.
// Round 28 part U (patch 0077, docs/passthru-r28.md): topological_order's order in linear time (vgpu::hostgpu::r28pt::topo_order; the runtime's own is
// quadratic with two ordered maps, and ran before every replay of a card graph). VGPU_HOST_GPU_PASSTHRU=1; a node the index does not know: the runtime's.
// Round 28 part Y (patch 0081, docs/lean-r28.md; VGPU_HOST_GPU_LEAN=1): `keep`, for a graph offered to the card: the order is kept with the graph's
// signature (every node's address, the count of its dependencies and their addresses, in the graph's order) and given again while a replay's
// signature is the same; the order is a function of exactly that (vgpu::hostgpu::r28lean::OrderMemo).
struct R28LeanExit {   // the items' counts, said once at the process's end
  ~R28LeanExit() {
    if (!vgpu::hostgpu::r28lean::lean_env_on() || !vgpu::hostgpu::r36el::say_exit_line(quiet())) return;   // (patch 0173: not in a process that never started a card's driver)
    char line[320];
    vgpu::hostgpu::r28lean::summary_line(vgpu::hostgpu::r28lean::counts(), line, sizeof line);
    std::fprintf(stderr, "%s\n", line);
  }
};
R28LeanExit r28lean_exit;
std::vector<GraphNodeRec*> r28_order(const GraphRec& g, bool keep = false) {
  if (!vgpu::hostgpu::r28pt::passthru_env_on()) return topological_order(g);
  static std::mutex r28lean_mu;
  static vgpu::hostgpu::r28lean::OrderMemo r28lean_memo;
  static std::vector<uintptr_t> r28lean_sig;
  const bool r28lean = keep && vgpu::hostgpu::r28lean::lean_env_on();
  std::unique_lock<std::mutex> r28lean_lock(r28lean_mu, std::defer_lock);
  if (r28lean) {
    r28lean_lock.lock();
    r28lean_sig.clear();
    for (const auto& up : g.nodes) {
      r28lean_sig.push_back(reinterpret_cast<uintptr_t>(up.get()));
      r28lean_sig.push_back(up->deps.size());
      for (const GraphNodeRec* d : up->deps) r28lean_sig.push_back(reinterpret_cast<uintptr_t>(d));
    }
    if (const std::vector<uint32_t>* kept = r28lean_memo.find(&g, r28lean_sig)) {
      ++vgpu::hostgpu::r28lean::counts().order_hits;
      std::vector<GraphNodeRec*> out;
      out.reserve(kept->size());
      for (uint32_t i : *kept) out.push_back(g.nodes[i].get());
      return out;
    }
    ++vgpu::hostgpu::r28lean::counts().order_misses;
  }
  std::unordered_map<const GraphNodeRec*, uint32_t> index;
  index.reserve(g.nodes.size());
  for (size_t i = 0; i < g.nodes.size(); ++i) index.emplace(g.nodes[i].get(), static_cast<uint32_t>(i));
  std::vector<std::vector<uint32_t>> deps(g.nodes.size());
  for (size_t i = 0; i < g.nodes.size(); ++i)
    for (const GraphNodeRec* d : g.nodes[i]->deps) {
      const auto it = index.find(d);
      if (it == index.end()) return topological_order(g);
      deps[i].push_back(it->second);
    }
  std::vector<GraphNodeRec*> out;
  out.reserve(g.nodes.size());
  const std::vector<uint32_t> r28lean_order = vgpu::hostgpu::r28pt::topo_order(deps);
  for (uint32_t i : r28lean_order) out.push_back(g.nodes[i].get());
  if (r28lean) r28lean_memo.store(&g, r28lean_sig, r28lean_order);   // (round 28 part Y)
  return out;
}

void views(const GraphRec& g, std::vector<vgpu::hostgpu::r26g::NodeView>* out, bool r28lean_keep = false) {
  out->clear();
  const std::vector<GraphNodeRec*> order = r28_order(g, r28lean_keep);
  for (const GraphNodeRec* n : order) {
    vgpu::hostgpu::r26g::NodeView v;
    if (n->type == cudaGraphNodeTypeMemcpy) {   // (round 28 part U: plain() has let it through)
      v.copy = true;
      v.copy_dst = reinterpret_cast<uint64_t>(n->work.dst);
      v.copy_src = reinterpret_cast<uint64_t>(n->work.src);
      v.copy_bytes = n->work.bytes;
      out->push_back(v);
      continue;
    }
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
  r38_edges(order, out);   // (round 38 part S, patch 0229)
}

// (round 38 part S, patch 0229) The graphs the card replayed whole, and the table's generation each was read at. Under g_graph_mu.
vgpu::hostgpu::r38sb::Replayed r38_replayed;
// The program's programmatic edges, marked in the views when the graph is one chain (vgpu/host_gpu_r38_smallbig.hpp).
void r38_edges(const std::vector<GraphNodeRec*>& order, std::vector<vgpu::hostgpu::r26g::NodeView>* out) {
  static const bool on = vgpu::hostgpu::r38sb::switch_on(vgpu::hostgpu::r28_env("VGPU_HOST_GPU_CARDEDGES"));
  if (!on || order.size() != out->size() || order.empty()) return;
  bool any = false;
  for (const GraphNodeRec* n : order) any = any || !n->edge_from.empty();
  if (!any) return;
  std::vector<vgpu::hostgpu::r38sb::Link> links(order.size());
  for (size_t i = 0; i < order.size(); ++i) {
    const GraphNodeRec& n = *order[i];
    links[i].kernel = n.type == cudaGraphNodeTypeKernel;
    links[i].one_dep = i ? n.deps.size() == 1 && n.deps[0] == order[i - 1] : n.deps.empty();
    if (!i) continue;
    if (const auto e = n.edge_from.find(order[i - 1]); e != n.edge_from.end())
      links[i].from_port = e->second.from_port, links[i].to_port = e->second.to_port, links[i].type = e->second.type;
  }
  if (!vgpu::hostgpu::r38sb::chain(links)) return;
  for (size_t i = 1; i < links.size(); ++i) (*out)[i].edge = vgpu::hostgpu::r38sb::programmatic(links[i - 1], links[i]);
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
    {   // (round 38 part S, patch 0229: a card graph made now is of the graph as this replay's thread read it)
      std::lock_guard<std::mutex> lock(g_graph_mu);
      r38_replayed.forget(exec);
    }
    vgpu::hostgpu::r26g::learn_end(exec, v.data(), v.size(), replay != nullptr);
  }
  ~Learning() {
    if (on) end(nullptr);
  }
};

// Before the replay: true when the card ran the whole graph (one graph launch). The candidates are looked at under the graph lock; the card is given the
// replay under the API lock (a launch's own), never under both (an instantiation takes them in the other order). Otherwise `l` notes the replay to come,
// or holds the error of a card graph that failed to launch (l->failed).
// (round 38 part S, patch 0229) `r38_ask`: read the graph whatever is known of it (replay_same asked for that).
bool offer(cudaGraphExec_t exec, cudaStream_t stream, Learning* l, bool r38_ask = false) {
  static const bool r38_same = vgpu::hostgpu::r38sb::switch_on(vgpu::hostgpu::r28_env("VGPU_HOST_GPU_GRAPHSAME"));
  uint64_t r38_gen = 0;
  bool r38_known = false, r38_again = false;
  if (vgpu::profiling::enabled() || vgpu::profiling::hooked() || !vgpu::hostgpu::r26g::graphs_wanted()) return false;
  {
    std::lock_guard<std::mutex> lock(g_graph_mu);
    const auto it = g_graph_execs.peek(static_cast<void*>(exec));
    if (it == g_graph_execs.peek_end() || stream_capture(stream) || g_device_graphs.count(static_cast<void*>(exec)) ||
        g_exec_auto_free.count(static_cast<void*>(exec)))
      return false;
    r38_gen = g_graph_execs.generation();
    r38_known = r38_same && !r38_ask && r38_replayed.same(exec, r38_gen);
    if (!r38_known && !plain(*it->second)) return false;
    if (!r38_known) views(*it->second, &l->v, true);   // (round 28 part Y: the order kept, VGPU_HOST_GPU_LEAN)
  }
  bool done = false;
  const cudaError_t e = guard("cudaGraphLaunch", [&](State& s) -> cudaError_t {
    if (r38_known) {
      const vgpu::hostgpu::r26g::SameGraph a = vgpu::hostgpu::r26g::replay_same(exec);
      done = a == vgpu::hostgpu::r26g::SameGraph::Ran;
      r38_again = a == vgpu::hostgpu::r26g::SameGraph::Ask;
      return cudaSuccess;
    }
    // (round 36 part R6, patch 0181: the kernels already launched on this device, for a graph the card has no card graph of)
    static const bool r36nl = vgpu::hostgpu::r36nl::switch_on(vgpu::hostgpu::r28_env("VGPU_HOST_GPU_GRAPHFIRST"));
    if (r36nl && t_current_device >= 0 && s.rt) {
      const uint64_t epoch = current(s).unload_epoch();
      const unsigned slot = static_cast<unsigned>(t_current_device);
      for (vgpu::hostgpu::r26g::NodeView& v : l->v) {
        if (v.copy) continue;
        const auto it = s.kernels.find(v.func);
        if (it == s.kernels.end() || slot >= std::size(it->second.resolved)) continue;
        const KernelInfo::Resolved& r = it->second.resolved[slot];
        if (r.fn && r.unload_epoch == epoch) v.entry = r.fn;
      }
    }
    done = vgpu::hostgpu::r26g::replay_on_card(exec, l->v.data(), l->v.size());
    return cudaSuccess;
  });
  if (e != cudaSuccess) {
    l->failed = e;
    return false;
  }
  if (r38_again) return offer(exec, stream, l, true);
  if (done && r38_same && !r38_known) {
    std::lock_guard<std::mutex> lock(g_graph_mu);
    r38_replayed.note(exec, r38_gen);
  }
  if (!done) l->begin(exec);
  return done;
}

}  // namespace r26g_rt
