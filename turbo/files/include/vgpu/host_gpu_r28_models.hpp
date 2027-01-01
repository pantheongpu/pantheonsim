// Round 28 part N (docs/models-r28.md): the edges a CUDA graph may hold and still be made a graph on the card (patch 0062's card graphs).
//
// ggml's CUDA backend (Ollama 0.40, llama.cpp) launches with programmatic stream serialization on an sm_90 or newer device, so the graphs it captures
// there carry programmatic edges (cudaGraphEdgeData from_port 1 "programmatic" or 2 "launch completion", type 1 "programmatic"). Patch 0062 took any
// edge that was not the default as a reason to run the graph node by node, so on a Hopper or Blackwell profile no ggml graph was ever learned or
// replayed (host_gpu_graph learned=0, "runs node by node: a programmatic edge"), while the same model on an sm_86 profile replays its graphs.
// A programmatic edge lets the next kernel start before the one before it has finished (at its launch, or once it triggers). The card graph is made
// by capturing, on one stream and in the replay's order, the card's own launches of a node-by-node replay: every node in it starts only after the
// whole node before it, which is one of the orders a programmatic edge allows (the strictest). So the edge is kept, only made stronger. An edge into
// a port no node type defines, or of a kind this runtime does not know, still runs node by node.
// VGPU_HOST_GPU_GRAPH_PDL=0 restores patch 0062's rule (every non-default edge runs node by node).
#pragma once

namespace vgpu::hostgpu::r28n {

// nullptr: a graph may hold this edge and still be made a card graph; otherwise why not. from_port: 0 full completion, 1 programmatic, 2 launch
// completion; to_port: 0 (no node type defines another); type: 0 default, 1 programmatic.
inline const char* edge_refusal(unsigned from_port, unsigned to_port, unsigned type, bool pdl_on) {
  if (from_port == 0 && to_port == 0 && type == 0) return nullptr;   // (the default edge: never stored as edge data)
  if (!pdl_on) return "a programmatic edge";
  if (to_port != 0) return "an edge into a port no node type defines";
  if (from_port > 2 || type > 1) return "an edge of a kind this runtime does not know";
  return nullptr;
}

// VGPU_HOST_GPU_GRAPH_PDL: on unless "0".
inline bool pdl_on(const char* v) { return !(v && v[0] == '0' && v[1] == 0); }

}  // namespace vgpu::hostgpu::r28n
