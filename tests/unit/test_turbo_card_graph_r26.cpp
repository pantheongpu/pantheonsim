// Round 26 part E (patch 0062, docs/card-graph-r26.md): what decides that a launch on the card is queued, that a replay of a CUDA graph gives a card graph,
// and that a later replay is the same graph (vgpu/host_gpu_r26_graph.hpp). No driver, no card: the card side is tested by
// nvidia/tests/e2e/run_host_gpu_graph.sh (a card) and run_host_gpu_graph_stub.sh (the stand-in driver).
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "vgpu/host_gpu_r26_graph.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu::r26g;

namespace {
int k1, k2;   // two "kernels": their addresses are the host stubs
NodeView view(const void* f, unsigned gx, const std::vector<std::vector<uint8_t>>* args, size_t shared = 0) {
  NodeView v;
  v.func = f;
  v.grid[0] = gx;
  v.block[0] = 128;
  v.shared = shared;
  v.args = args;
  return v;
}
}  // namespace

VTEST(a_replay_with_the_same_nodes_matches) {
  const std::vector<std::vector<uint8_t>> a{{1, 2, 3, 4}, {5, 6, 7, 8, 9, 10, 11, 12}}, b{{9, 9}};
  const NodeView now[2] = {view(&k1, 4, &a), view(&k2, 8, &b)};
  std::vector<NodeKey> keys{NodeKey::of(now[0]), NodeKey::of(now[1])};
  VCHECK(keys_match(keys, now, 2));
  // The keys own their bytes: the runtime's record may go.
  std::vector<std::vector<uint8_t>> again = a;
  const NodeView later[2] = {view(&k1, 4, &again), view(&k2, 8, &b)};
  VCHECK(keys_match(keys, later, 2));
}

VTEST(any_change_of_a_node_is_another_replay) {
  const std::vector<std::vector<uint8_t>> a{{1, 2, 3, 4}}, b{{9, 9}};
  const NodeView first[2] = {view(&k1, 4, &a), view(&k2, 8, &b)};
  std::vector<NodeKey> keys{NodeKey::of(first[0]), NodeKey::of(first[1])};
  std::vector<std::vector<uint8_t>> a2 = a;
  a2[0][3] = 5;   // an argument's last byte (a pointer moved, a position advanced)
  NodeView v[2] = {view(&k1, 4, &a2), view(&k2, 8, &b)};
  VCHECK(!keys_match(keys, v, 2));
  v[0] = view(&k2, 4, &a);   // another kernel
  VCHECK(!keys_match(keys, v, 2));
  v[0] = view(&k1, 5, &a);   // another grid
  VCHECK(!keys_match(keys, v, 2));
  v[0] = view(&k1, 4, &a, 16);   // more dynamic shared memory
  VCHECK(!keys_match(keys, v, 2));
  std::vector<std::vector<uint8_t>> longer = a;
  longer.push_back({0});   // one more parameter
  v[0] = view(&k1, 4, &longer);
  VCHECK(!keys_match(keys, v, 2));
  v[0] = view(&k1, 4, &a);
  v[0].block[1] = 2;   // another block shape
  VCHECK(!keys_match(keys, v, 2));
  v[0] = first[0];
  VCHECK(keys_match(keys, v, 2));
  VCHECK(!keys_match(keys, v, 1));   // fewer nodes
  const NodeView swapped[2] = {first[1], first[0]};   // the same nodes in another order
  VCHECK(!keys_match(keys, swapped, 2));
}

VTEST(a_card_graph_needs_every_node_on_the_card) {
  VCHECK(learned_all(600, 600, false, true));
  VCHECK(!learned_all(600, 599, false, true));   // one node ran elsewhere (the simulator, a host path, a card operation)
  VCHECK(!learned_all(600, 600, true, true));    // a launch that could not be queued or was cooperative
  VCHECK(!learned_all(600, 600, false, false));  // the graph has a node that is not a plain kernel
  VCHECK(!learned_all(1, 1, false, true));       // one node: one launch either way
  VCHECK(!learned_all(0, 0, false, true));
}

VTEST(which_launches_are_queued) {
  QueueAsk q;
  q.turbo = q.fit_send = q.resident = true;
  VCHECK(queue_launch(q));   // one device, the batch on (the default)
  q.batch_on = false;
  VCHECK(!queue_launch(q));  // VGPU_HOST_GPU_BATCH=0: as before round 26 ...
  q.several_devices = true;
  VCHECK(queue_launch(q));   // ... where several devices queued already
  q.batch_on = true;
  q.several_devices = false;
  q.host_args = true;
  VCHECK(!queue_launch(q));  // mapped host memory: the program reads it with no gate in between
  q.host_args = false;
  for (int i = 0; i < 5; ++i) {
    QueueAsk r = q;
    if (i == 0) r.turbo = false;
    if (i == 1) r.fit_send = false;
    if (i == 2) r.resident = false;
    if (i == 3) r.verify = true;
    if (i == 4) r.prints = true;
    VCHECK(!queue_launch(r));
    r.several_devices = true;
    VCHECK(!queue_launch(r));   // (never, whatever the devices)
  }
}

VTEST(switches) {
  VCHECK(switch_on(nullptr));
  VCHECK(switch_on("1"));
  VCHECK(switch_on(""));
  VCHECK(!switch_on("0"));
  VCHECK(switch_on("00"));
  VCHECK(verify_every(nullptr) == 0);
  VCHECK(verify_every("") == 0);
  VCHECK(verify_every("0") == 0);
  VCHECK(verify_every("1") == 1);
  VCHECK(verify_every("16") == 16);
  VCHECK(verify_every("x") == 0);
}

VTEST(differing_bytes_counts_bytes) {
  std::vector<uint8_t> a(37), b(37);
  for (size_t i = 0; i < a.size(); ++i) a[i] = b[i] = static_cast<uint8_t>(i * 7);
  VCHECK(differing_bytes(a.data(), b.data(), a.size()) == 0);
  b[0] ^= 1;
  b[9] ^= 0x80;
  b[36] = static_cast<uint8_t>(b[36] + 1);
  VCHECK(differing_bytes(a.data(), b.data(), a.size()) == 3);
  VCHECK(differing_bytes(a.data(), b.data(), 9) == 1);
}

VTEST(plan_table_keeps_the_recent_ones) {
  PlanTable<std::string> t;
  std::vector<std::string> dropped;
  std::vector<int> execs(kMaxPlans + 3);
  for (size_t i = 0; i < kMaxPlans; ++i) t.put(&execs[i], "p" + std::to_string(i), &dropped);
  VCHECK(dropped.empty());
  VCHECK(t.size() == kMaxPlans);
  VCHECK(t.find(&execs[0]) != nullptr);   // used again: not the oldest any more
  t.put(&execs[kMaxPlans], "new", &dropped);
  VCHECK(dropped.size() == 1 && dropped[0] == "p1");
  VCHECK(t.find(&execs[1]) == nullptr);
  VCHECK(t.find(&execs[0]) && *t.find(&execs[0]) == "p0");
  dropped.clear();
  t.put(&execs[0], "p0 again", &dropped);   // a new plan for the same graph replaces the old one, which is handed back to be freed
  VCHECK(dropped.size() == 1 && dropped[0] == "p0");
  VCHECK(*t.find(&execs[0]) == "p0 again");
  dropped.clear();
  VCHECK(t.drop(&execs[0], &dropped) && dropped.size() == 1);
  VCHECK(!t.drop(&execs[0], &dropped));
  VCHECK(t.size() == kMaxPlans - 1);
}

VTEST(half_reading) {
  VCHECK(half_to_float(0x3c00) == 1.0f);
  VCHECK(half_to_float(0xc000) == -2.0f);
  VCHECK(half_to_float(0x0001) == 5.9604644775390625e-8f);   // the smallest subnormal
  VCHECK(half_to_float(0x7bff) == 65504.0f);
  VCHECK(half_to_float(0x7c00) > 1e30f);
  const uint16_t a[4] = {0x3c00, 0x3c01, 0x0001, 0x7e00}, b[4] = {0x3c00, 0x3c00, 0x0002, 0x3c00};   // same; one ulp at 1; two tiny ones; a NaN
  HalfDiff d;
  d.add(reinterpret_cast<const uint8_t*>(a), reinterpret_cast<const uint8_t*>(b), sizeof a);
  VCHECK(d.halves == 2);
  VCHECK(d.nonfinite == 1);
  VCHECK(d.max_abs == 0.0009765625);   // 2^-10
  VCHECK(d.max_rel > 0.000975 && d.max_rel < 0.000977);   // the tiny pair is under the floor
}


// Round 28 part N (docs/models-r28.md, vgpu/host_gpu_r28_models.hpp): ggml's graphs on an sm_90+ device carry programmatic edges; a card graph may hold
// them (it runs every node after the whole node before it), unless VGPU_HOST_GPU_GRAPH_PDL=0.
#include "vgpu/host_gpu_r28_models.hpp"
VTEST(programmatic_edges_reach_a_card_graph) {
  using vgpu::hostgpu::r28n::edge_refusal;
  using vgpu::hostgpu::r28n::pdl_on;
  VCHECK(edge_refusal(0, 0, 0, true) == nullptr);
  VCHECK(edge_refusal(0, 0, 0, false) == nullptr);
  VCHECK(edge_refusal(1, 0, 1, true) == nullptr);   // programmatic port, programmatic type (cudaStreamBeginCapture of a PDL launch)
  VCHECK(edge_refusal(2, 0, 1, true) == nullptr);   // launch completion
  VCHECK(edge_refusal(1, 0, 0, true) == nullptr);
  VCHECK(edge_refusal(0, 0, 1, true) == nullptr);
  VCHECK(std::string(edge_refusal(1, 0, 1, false)) == "a programmatic edge");   // patch 0062's rule
  VCHECK(std::string(edge_refusal(2, 0, 1, false)) == "a programmatic edge");
  VCHECK(std::string(edge_refusal(1, 1, 1, true)) == "an edge into a port no node type defines");
  VCHECK(std::string(edge_refusal(3, 0, 1, true)) == "an edge of a kind this runtime does not know");
  VCHECK(std::string(edge_refusal(1, 0, 2, true)) == "an edge of a kind this runtime does not know");
  VCHECK(pdl_on(nullptr));
  VCHECK(pdl_on("1"));
  VCHECK(pdl_on(""));
  VCHECK(!pdl_on("0"));
  VCHECK(pdl_on("00"));
}

VTEST_MAIN
