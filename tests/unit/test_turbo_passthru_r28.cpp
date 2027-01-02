// Round 28 part U (patch 0077, docs/passthru-r28.md): what pass-through decides without a driver or a card: the switch, when the state is entered and
// left, which launches it may send itself, and the linear graph order against the runtime's own algorithm (nvidia/src/runtime_api.cpp
// topological_order, copied here over indices). The launch path itself is tested with the stand-in driver (nvidia/tests/e2e/run_host_gpu_stub.sh, step 77).
#include <algorithm>
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "vgpu/host_gpu_r28_fold.hpp"   // (the fold: a copy node with a programmatic edge into it)
#include "vgpu/host_gpu_r28_passthru.hpp"
#include "vgpu/host_gpu_r28_passthru_graph.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu::r28pt;

VTEST(the_switch_is_off_unless_set) {
  VCHECK(!passthru_switch(nullptr));
  VCHECK(!passthru_switch(""));
  VCHECK(!passthru_switch("0"));
  VCHECK(passthru_switch("1"));
  VCHECK(passthru_switch("on"));
  VCHECK(passthru_need(nullptr) == 64);
  VCHECK(passthru_need("") == 64);
  VCHECK(passthru_need("8") == 8);
  VCHECK(passthru_need("0") == 64);
  VCHECK(passthru_need("x") == 64);
  VCHECK(passthru_need("12x") == 64);
  VCHECK(passthru_need("99999999") == 64);
}

VTEST(the_state_needs_card_first_admission_and_a_queued_unchecked_card_path) {
  Wanted w;
  w.sw = w.all_on = w.turbo = w.fit = w.resident = w.batch = true;
  VCHECK(passthru_wanted(w));
  for (int i = 0; i < 10; ++i) {
    Wanted x = w;
    switch (i) {
      case 0: x.sw = false; break;
      case 1: x.all_on = false; break;   // the size rules decide (the default) or the router's unit is not a card unit
      case 2: x.turbo = false; break;
      case 3: x.fit = false; break;
      case 4: x.resident = false; break;
      case 5: x.batch = false; break;    // VGPU_HOST_GPU_BATCH=0: every launch is waited for
      case 6: x.verify = true; break;    // VGPU_HOST_GPU_VERIFY: every launch is compared, by the ordinary path
      case 7: x.dead = true; break;
      case 8: x.logging = true; break;   // VGPU_HOST_GPU_LOG: a line per launch, by the ordinary path
      case 9: x.one_device = false; break;
    }
    VCHECK(!passthru_wanted(x));
  }
}

VTEST(entered_after_a_run_of_card_launches_and_left_by_the_first_that_is_not) {
  State s;
  s.need = 4;
  for (int i = 0; i < 3; ++i) VCHECK(s.note(true, true) == State::Step::None);
  VCHECK(!s.on);
  VCHECK(s.note(true, true) == State::Step::Enter);
  VCHECK(s.on && s.enters == 1);
  VCHECK(s.note(true, true) == State::Step::None);   // in the state, the ordinary path took one
  VCHECK(s.fallback == 1);
  s.sent_fast();
  s.sent_fast();
  VCHECK(s.fast == 2);
  VCHECK(s.note(true, false) == State::Step::Leave);   // a launch the card did not take
  VCHECK(!s.on && s.leaves == 1 && s.streak == 0);
  VCHECK(s.note(true, false) == State::Step::None);    // left once
  for (int i = 0; i < 3; ++i) VCHECK(s.note(true, true) == State::Step::None);
  VCHECK(s.note(true, true) == State::Step::Enter);    // and entered again after another full run
  VCHECK(s.enters == 2);
  VCHECK(s.note(false, true) == State::Step::Leave);   // the admission is not card-first any more (the router changed policy)
  VCHECK(s.leaves == 2);
}

VTEST(a_run_broken_before_it_is_long_enough_never_enters) {
  State s;
  s.need = 3;
  for (int round = 0; round < 50; ++round) {
    VCHECK(s.note(true, true) == State::Step::None);
    VCHECK(s.note(true, true) == State::Step::None);
    VCHECK(s.note(true, false) == State::Step::None);
  }
  VCHECK(!s.on && s.enters == 0 && s.leaves == 0);
}

VTEST(only_checked_shapes_are_sent_and_the_oldest_goes_when_full) {
  Shapes sh;
  const uint32_t g1[3] = {4, 1, 1}, b1[3] = {256, 1, 1}, g2[3] = {8, 1, 1};
  VCHECK(!sh.has(g1, b1, 0));
  sh.add(g1, b1, 0);
  VCHECK(sh.has(g1, b1, 0));
  VCHECK(!sh.has(g2, b1, 0));
  VCHECK(!sh.has(g1, b1, 1024));   // other dynamic shared memory: another fit question
  sh.add(g1, b1, 0);
  VCHECK(sh.n == 1);
  for (uint32_t i = 0; i < Shapes::kMax; ++i) {
    const uint32_t g[3] = {100 + i, 1, 1};
    sh.add(g, b1, 0);
  }
  VCHECK(sh.n == Shapes::kMax);
  VCHECK(!sh.has(g1, b1, 0));   // the first one went
  const uint32_t last[3] = {100 + Shapes::kMax - 1, 1, 1};
  VCHECK(sh.has(last, b1, 0));
}

VTEST(only_plain_queued_launches_are_sent_by_the_state) {
  Plain p;
  VCHECK(passthru_plain(p));
  Plain a = p; a.queued = false;
  Plain b = p; b.prints = true;
  Plain c = p; c.host_args = true;
  Plain d = p; d.cooperative = true;
  Plain e = p; e.cluster = true;
  Plain f = p; f.shared = 48 * 1024 + 1;   // needs the function's attribute set first
  Plain g = p; g.shared = 48 * 1024;
  VCHECK(!passthru_plain(a) && !passthru_plain(b) && !passthru_plain(c) && !passthru_plain(d) && !passthru_plain(e) && !passthru_plain(f));
  VCHECK(passthru_plain(g));
  std::vector<std::vector<uint8_t>> args = {std::vector<uint8_t>(8), std::vector<uint8_t>(4)};
  VCHECK(same_sizes({8, 4}, args));
  VCHECK(!same_sizes({8}, args));
  VCHECK(!same_sizes({8, 8}, args));
}

// nvidia/src/runtime_api.cpp topological_order, over indices.
static std::vector<uint32_t> reference_order(const std::vector<std::vector<uint32_t>>& deps) {
  std::map<uint32_t, size_t> remaining;
  for (uint32_t i = 0; i < deps.size(); ++i) remaining[i] = deps[i].size();
  std::vector<uint32_t> out;
  std::set<size_t> ready;
  for (uint32_t i = 0; i < deps.size(); ++i)
    if (deps[i].empty()) ready.insert(i);
  while (!ready.empty()) {
    const uint32_t n = static_cast<uint32_t>(*ready.begin());
    ready.erase(ready.begin());
    out.push_back(n);
    for (uint32_t up = 0; up < deps.size(); ++up) {
      if (std::find(deps[up].begin(), deps[up].end(), n) == deps[up].end()) continue;
      if (--remaining[up] == 0) ready.insert(up);
    }
  }
  if (out.size() != deps.size()) return {};
  return out;
}

VTEST(the_linear_order_is_the_runtimes_order) {
  VCHECK(topo_order({}).empty());
  VCHECK(topo_order({{}, {0}, {1}}) == (std::vector<uint32_t>{0, 1, 2}));
  VCHECK(topo_order({{2}, {}, {1}}) == (std::vector<uint32_t>{1, 2, 0}));
  VCHECK(topo_order({{1}, {0}}).empty());      // a cycle
  VCHECK(topo_order({{}, {7}}).empty());       // a dependency that is no node
  VCHECK(topo_order({{}, {0, 0}}) == reference_order({{}, {0, 0}}));   // listed twice: never ready, there and here
  uint64_t x = 0x9e3779b97f4a7c15ull;
  const auto rnd = [&](uint32_t m) {
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    return static_cast<uint32_t>(x % m);
  };
  int cycles = 0;
  for (int t = 0; t < 400; ++t) {
    const uint32_t n = 1 + rnd(70);
    std::vector<std::vector<uint32_t>> deps(n);
    const bool chain = t % 4 == 0;        // a captured stream: each node after the one before
    const bool backward = t % 7 == 3;     // edges both ways: cycles
    for (uint32_t i = 0; i < n; ++i) {
      if (chain) {
        if (i) deps[i].push_back(i - 1);
        continue;
      }
      const uint32_t k = rnd(4);
      for (uint32_t j = 0; j < k; ++j) {
        const uint32_t d = backward ? rnd(n) : (i ? rnd(i) : n);
        if (d < n && d != i && std::find(deps[i].begin(), deps[i].end(), d) == deps[i].end()) deps[i].push_back(d);
      }
      if (t % 11 == 5 && !deps[i].empty() && rnd(9) == 0) deps[i].push_back(deps[i][0]);   // a dependency listed twice
    }
    const std::vector<uint32_t> want = reference_order(deps);
    cycles += want.empty();
    VCHECK(topo_order(deps) == want);
  }
  VCHECK(cycles > 0 && cycles < 400);
}

// ---- copy nodes in card graphs (vgpu/host_gpu_r28_passthru_graph.hpp) ----
VTEST(a_copy_node_is_the_cards_only_device_to_device_and_one_row) {
  VCHECK(copy_plain(true, 1, 1, 98304, 0x2000dc38e200ull, 0x2000df33e200ull));
  VCHECK(!copy_plain(false, 1, 1, 98304, 0x1000, 0x2000));   // host to device, device to host: the node-by-node path
  VCHECK(!copy_plain(true, 2, 1, 64, 0x1000, 0x2000));       // rows
  VCHECK(!copy_plain(true, 1, 2, 64, 0x1000, 0x2000));       // slices
  VCHECK(!copy_plain(true, 1, 1, 0, 0x1000, 0x2000));
  VCHECK(!copy_plain(true, 1, 1, 64, 0, 0x2000));
  VCHECK(graph_copy_switch(true, nullptr));
  VCHECK(graph_copy_switch(true, "1"));
  VCHECK(!graph_copy_switch(true, "0"));
  VCHECK(!graph_copy_switch(false, nullptr));   // without VGPU_HOST_GPU_PASSTHRU: as before
}

// The fold (docs/fold-r28.md): part N's edge rule for the edges into a copy node. A graph with a programmatic edge into a one-row device-to-device
// copy node becomes a card graph; with VGPU_HOST_GPU_GRAPH_PDL=0 it does not (part U's first rule: no edge data at all).
VTEST(the_fold_a_copy_node_with_a_programmatic_edge_into_it_is_the_cards) {
  using vgpu::hostgpu::r28fold::Edge;
  using vgpu::hostgpu::r28fold::copy_edges_refusal;
  using vgpu::hostgpu::r28fold::copy_node_fits;
  using vgpu::hostgpu::r28n::pdl_on;
  const bool one_row = copy_plain(true, 1, 1, 98304, 0x2000dc38e200ull, 0x2000df33e200ull);
  const Edge programmatic[] = {{1, 0, 1}};        // from a kernel launched with programmatic stream serialization
  const Edge completion[] = {{2, 0, 1}};          // launch completion
  const Edge two[] = {{0, 0, 0}, {1, 0, 1}};
  const Edge odd_port[] = {{1, 1, 1}};
  const Edge unknown[] = {{1, 0, 1}, {3, 0, 1}};
  VCHECK(copy_node_fits(one_row, nullptr, 0, pdl_on(nullptr)));   // no edge data: as part U cut it
  VCHECK(copy_node_fits(one_row, nullptr, 0, pdl_on("0")));
  VCHECK(copy_node_fits(one_row, programmatic, 1, pdl_on(nullptr)));
  VCHECK(copy_node_fits(one_row, completion, 1, pdl_on("1")));
  VCHECK(copy_node_fits(one_row, two, 2, pdl_on(nullptr)));
  VCHECK(!copy_node_fits(one_row, programmatic, 1, pdl_on("0")));   // VGPU_HOST_GPU_GRAPH_PDL=0: node by node
  VCHECK(!copy_node_fits(one_row, two, 2, pdl_on("0")));
  VCHECK(std::string(copy_edges_refusal(programmatic, 1, false)) == "a programmatic edge");
  VCHECK(!copy_node_fits(one_row, odd_port, 1, true));
  VCHECK(!copy_node_fits(one_row, unknown, 2, true));
  VCHECK(!copy_node_fits(copy_plain(true, 2, 1, 64, 0x1000, 0x2000), programmatic, 1, true));   // not a copy a card graph holds, whatever its edges
}

VTEST(a_card_graph_is_the_replays_only_with_the_same_copies_in_the_same_places) {
  using vgpu::hostgpu::r26g::NodeKey;
  using vgpu::hostgpu::r26g::NodeView;
  using vgpu::hostgpu::r26g::keys_match;
  const std::vector<std::vector<uint8_t>> args = {{1, 2, 3, 4, 5, 6, 7, 8}};
  int f = 0;
  NodeView k;
  k.func = &f;
  k.args = &args;
  NodeView c;
  c.copy = true;
  c.copy_dst = 0x1000;
  c.copy_src = 0x2000;
  c.copy_bytes = 64;
  const std::vector<NodeView> v = {k, c, k};
  VCHECK(copy_count(v.data(), v.size()) == 1);
  std::vector<NodeKey> keys;
  for (const NodeView& x : v) keys.push_back(NodeKey::of(x));
  VCHECK(keys_match(keys, v.data(), v.size()));
  std::vector<NodeView> other = v;
  other[1].copy_src = 0x3000;   // the program pointed the copy at another buffer
  VCHECK(!keys_match(keys, other.data(), other.size()));
  other = v;
  other[1].copy_bytes = 128;
  VCHECK(!keys_match(keys, other.data(), other.size()));
  other = {k, k, c};            // the copy in another place
  VCHECK(!keys_match(keys, other.data(), other.size()));
  other = {k, k, k};            // a kernel where the copy was
  VCHECK(!keys_match(keys, other.data(), other.size()));
}

VTEST(copies_are_captured_in_their_places_between_the_kernels) {
  using vgpu::hostgpu::r26g::NodeKey;
  // C K C C K K C: what the capture sees, kernels written as 0 and copies by their dst
  std::vector<NodeKey> keys(7);
  const uint64_t dst[7] = {11, 0, 12, 13, 0, 0, 14};
  for (int i = 0; i < 7; ++i) {
    keys[i].copy = dst[i] != 0;
    keys[i].copy_dst = dst[i];
  }
  std::vector<uint64_t> seen;
  size_t at = 0;
  const auto copy = [&](const NodeKey& k) {
    seen.push_back(k.copy_dst);
    return 0;
  };
  for (int kernel = 0; kernel < 3; ++kernel) {   // (r26_build: before each noted launch)
    VCHECK(capture_copies(keys, &at, copy) == 0);
    seen.push_back(0);
  }
  VCHECK(capture_copies(keys, &at, copy) == 0);  // (and after the last)
  VCHECK(at == keys.size());
  VCHECK(seen == (std::vector<uint64_t>{11, 0, 12, 13, 0, 0, 14}));
  // a copy the driver refuses ends the capture with its error, at that node
  at = 0;
  int calls = 0;
  VCHECK(capture_copies(keys, &at, [&](const NodeKey&) { return ++calls == 1 ? 7 : 0; }) == 7);
  VCHECK(at == 0 && calls == 1);
  // no copies: only the kernel keys are stepped over
  std::vector<NodeKey> plain(2);
  at = 0;
  VCHECK(capture_copies(plain, &at, copy) == 0 && at == 1);
  VCHECK(capture_copies(plain, &at, copy) == 0 && at == 2);
  VCHECK(capture_copies(plain, &at, copy) == 0 && at == 2);
}

VTEST(a_copy_marks_the_chunks_it_writes) {
  uint64_t first = 9, last = 9;
  copy_chunks(0x10000, 0x10000, 1, 65536, &first, &last);
  VCHECK(first == 0 && last == 0);
  copy_chunks(0x10000, 0x10000 + 65535, 2, 65536, &first, &last);
  VCHECK(first == 0 && last == 1);
  copy_chunks(0x10000, 0x10000 + 3 * 65536, 98304, 65536, &first, &last);
  VCHECK(first == 3 && last == 4);
}

VTEST_MAIN
