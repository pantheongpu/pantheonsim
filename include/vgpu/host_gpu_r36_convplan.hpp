// Round 36 part N6 (docs/convplan-r36.md, patch 0178): VGPU_HOST_GPU_CONVPLAN, a convolution on the engine configuration the program itself chose.
//
// A program that uses cuDNN's graph interface (PyTorch) asks the heuristics for engine configurations, drops those its settings forbid (TF32 off: the note
// TENSOR_CORE; deterministic: NONDETERMINISTIC), may time the rest (benchmark), and finalizes a plan from one. The simulator answered with two engines of its own,
// and LIBS2 ran the convolution through cuDNN's older call, whose algorithms are other ones: slower on channels-last depthwise backward passes, and not native's
// bytes there. With the switch on, a graph of one convolution is rebuilt in the card's own cuDNN exactly as the program declared it (every attribute, the filter's
// strides and the alignment included: they change what the heuristics rank first), the card's heuristics answer the program's query in the mode it asked for, and the
// program gets that list: indices, notes and knobs. The configuration it finalizes is the one the card runs. Nothing here guesses the program's settings.
// The simulator's list is given instead (and the older call runs, as before) when the card would not take the convolution: the router on the CPU side, the measured
// rule, cuDNN not loaded, the persistent helper holding it, a descriptor the card refuses. A configuration that fails on the card falls back to the older call.
// "1" on; anything else off (read through r28_env; in 0090's list: on unless "0").
//
// Here: the switch, the graph as it travels from the shim to the runtime, and its key, without cuDNN (unit test tests/unit/test_turbo_convplan_r36.cpp).
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "vgpu/host_gpu_r28_defaults.hpp"
#include "vgpu/host_gpu_r36_plancache.hpp"   // (round 36 part B7, patch 0190)
#include "vgpu/host_gpu_r36_train.hpp"

namespace vgpu::hostgpu::r36cp {

inline bool switch_with(const char* (*get)(const char*)) {
  const char* v = r28_env_with("VGPU_HOST_GPU_CONVPLAN", get);
  return v && v[0] == '1' && !v[1];
}
inline bool process_on() {
  static const bool on = switch_with([](const char* n) -> const char* { return std::getenv(n); });
  return on;
}

// cuDNN 9's cudnn_graph.h (built without its headers, as the rest of LIBS2).
enum : int {
  kEngineDesc = 2, kKnobChoice = 7, kTypeKnob = 9, kTypeNumNote = 11, kTypeBehNote = 19, kAttrCfgEngine = 300, kAttrCfgKnobs = 302, kAttrKnobType = 600,
  kAttrKnobValue = 601, kAttrEngineIndex = 1301, kAttrEngineNumNote = 1303, kAttrEngineBehNote = 1305, kNoteTensorCore = 0, kAttrPlanJson = 405, kTypeChar = 24,
};

// A descriptor as the program declared it: its attributes' raw bytes, and the descriptors inside it.
struct Node;
struct NodeAttr {
  int name = 0, type = 0;
  int64_t count = 0;
  std::vector<uint8_t> bytes;   // (empty for descriptors, and for the handle: the card's own goes there)
  std::vector<Node> kids;
};
struct Node {
  int type = 0;
  std::vector<NodeAttr> attrs;
  const NodeAttr* get(int name) const {
    for (const NodeAttr& a : attrs)
      if (a.name == name) return &a;
    return nullptr;
  }
};

inline void append(std::string& s, const Node& n) {   // the graph as bytes: equal strings, equal graphs
  const auto put = [&](int64_t v) { s.append(reinterpret_cast<const char*>(&v), sizeof v); };
  put(n.type);
  put(static_cast<int64_t>(n.attrs.size()));
  for (const NodeAttr& a : n.attrs) {
    put(a.name);
    put(a.type);
    put(a.count);
    put(static_cast<int64_t>(a.bytes.size()));
    s.append(reinterpret_cast<const char*>(a.bytes.data()), a.bytes.size());
    put(static_cast<int64_t>(a.kids.size()));
    for (const Node& k : a.kids) append(s, k);
  }
}

// The graph of append()'s bytes (patch 0190: a shape whose objects were freed is built again from its key). False: not such bytes.
inline bool parse(const std::string& s, size_t& at, Node* n, int depth = 0) {
  const auto get = [&](int64_t* v) {
    if (s.size() - at < sizeof *v) return false;
    std::memcpy(v, s.data() + at, sizeof *v);
    at += sizeof *v;
    return true;
  };
  int64_t type = 0, attrs = 0;
  if (depth > 5 || !get(&type) || !get(&attrs) || attrs < 0 || static_cast<uint64_t>(attrs) > s.size()) return false;
  n->type = static_cast<int>(type);
  n->attrs.clear();
  for (int64_t k = 0; k < attrs; ++k) {
    NodeAttr& a = n->attrs.emplace_back();
    int64_t name = 0, ty = 0, bytes = 0, kids = 0;
    if (!get(&name) || !get(&ty) || !get(&a.count) || !get(&bytes) || bytes < 0 || static_cast<uint64_t>(bytes) > s.size() - at) return false;
    a.name = static_cast<int>(name), a.type = static_cast<int>(ty);
    a.bytes.assign(s.begin() + static_cast<std::ptrdiff_t>(at), s.begin() + static_cast<std::ptrdiff_t>(at + static_cast<size_t>(bytes)));
    at += static_cast<size_t>(bytes);
    if (!get(&kids) || kids < 0 || static_cast<uint64_t>(kids) > s.size()) return false;
    for (int64_t j = 0; j < kids; ++j)
      if (!parse(s, at, &a.kids.emplace_back(), depth + 1)) return false;
  }
  return true;
}

// The three tensors of a graph of one convolution get the ids 1, 2, 3 of LIBS2's order ({x, w, y}, {dy, w, dx}, {x, dy, dw}): the program numbers each tensor it makes
// anew, and the same shape must be the same graph. False: the graph is not one convolution operation with its three tensors.
inline int lib2_op_of(int op_type) { return op_type == 10 ? 1 : op_type == 12 ? 2 : op_type == 11 ? 3 : 0; }
inline bool number_tensors(Node& graph) {
  NodeAttr* ops = nullptr;
  for (NodeAttr& a : graph.attrs)
    if (a.name == 801) ops = &a;   // (CUDNN_ATTR_OPERATIONGRAPH_OPS)
  if (!ops || ops->kids.size() != 1) return false;
  Node& op = ops->kids[0];
  const int lib2 = lib2_op_of(op.type);
  if (!lib2) return false;
  const r36tr::ConvOp o = r36tr::conv_op(lib2);
  int found = 0;
  for (NodeAttr& a : op.attrs)
    for (int64_t k = 0; k < 3; ++k)
      if (a.name == o.t[k]) {
        if (a.kids.size() != 1) return false;
        for (NodeAttr& t : a.kids[0].attrs)
          if (t.name == 906 && t.bytes.size() == 8) {
            const int64_t id = k + 1;
            std::memcpy(t.bytes.data(), &id, 8);
            ++found;
          }
      }
  return found == 3;
}

struct Engine {
  int64_t id = 0;       // the runtime's name for the configuration (never given twice in a process)
  int64_t index = 0;    // the engine's global index
  std::vector<int32_t> num_notes, beh_notes;
  std::vector<std::pair<int32_t, int64_t>> knobs;
  bool same(const Engine& o) const { return index == o.index && num_notes == o.num_notes && beh_notes == o.beh_notes && knobs == o.knobs; }   // (the id apart)
  bool tensor_core() const {
    for (int32_t n : num_notes)
      if (n == kNoteTensorCore) return true;
    return false;
  }
};
// One query of the heuristics' results, as the program made it: `asked` configurations into an array, or (asked 0) how many there are.
struct Query {
  Node graph;
  int mode = 0;
  int64_t asked = 0;
  double work = 0;            // multiply-adds, the measured rule's unit
  uint64_t in_bytes = 0;      // the two operands, for the rule before the library is loaded
  int64_t given = 0;          // out
  std::vector<Engine> engines;   // out: min(asked, given)
  // Or, with a configuration's id here, the serialized form of its plan (cudnn-frontend reads fields of it for some engines).
  int64_t json_of = 0;
  std::string json;           // out: with cuDNN's own terminator
  // Or the names the program let go of (patch 0190).
  std::vector<int64_t> dropped;
};
// The library is loaded for a query only for a convolution it would be loaded for a moment later, when the program runs it.
enum : int { kGiven = 1, kSimulators = 0 };

}  // namespace vgpu::hostgpu::r36cp
