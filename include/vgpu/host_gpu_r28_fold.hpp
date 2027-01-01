// Round 28 fold (docs/fold-r28.md): where two parts of the round meet in the graph runtime and neither part's own header can say it.
//
// Patch 0077 (part U) lets a card graph hold a copy node (one row, device memory to device memory). Part N (vgpu/host_gpu_r28_models.hpp) lets a card
// graph hold programmatic edges, which ggml's graphs carry on an sm_90 or newer device. Part U's rule was written before part N's and asked for a
// copy node with no edge data at all, so on those profiles a copy node with a programmatic edge into it still sent the whole graph node by node.
// The card graph holds the copy as it holds a kernel: captured on the one stream, in the replay's order, started after the whole node before it,
// which is the strictest order a programmatic edge allows. So the edges into a copy node are asked the question the edges into a kernel node are
// (r28n::edge_refusal), and VGPU_HOST_GPU_GRAPH_PDL=0 gives part U's first rule back.
#pragma once

#include <cstddef>

#include "vgpu/host_gpu_r28_models.hpp"

namespace vgpu::hostgpu::r28fold {

struct Edge {
  unsigned from_port = 0, to_port = 0, type = 0;   // (cudaGraphEdgeData's fields)
};

// nullptr: a copy node with these edges into it may be in a card graph; otherwise why not.
inline const char* copy_edges_refusal(const Edge* edges, size_t n, bool pdl_on) {
  for (size_t i = 0; i < n; ++i)
    if (const char* why = r28n::edge_refusal(edges[i].from_port, edges[i].to_port, edges[i].type, pdl_on)) return why;
  return nullptr;
}

// A graph's copy node is one a card graph can hold: part U's rule for the copy itself (`plain_copy`: r28pt::copy_plain and the node's other
// conditions) and part N's for every edge into it.
inline bool copy_node_fits(bool plain_copy, const Edge* edges, size_t n, bool pdl_on) { return plain_copy && !copy_edges_refusal(edges, n, pdl_on); }

}  // namespace vgpu::hostgpu::r28fold
