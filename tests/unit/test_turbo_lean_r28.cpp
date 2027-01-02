// Round 28 part Y (patch 0081, docs/lean-r28.md): what VGPU_HOST_GPU_LEAN decides without a driver or a card: the switch, the kept graph order
// (given again only for the same signature, and then equal to r28pt::topo_order's), the comparison of the key match against memcmp, the launch's
// argument buffer (one holder a thread, nested launches get their own), and the kept dlsym answer (kept only while the loader's counts stand).
// The paths themselves are tested with the stand-in driver (nvidia/tests/e2e/run_host_gpu_graph_stub.sh, step 7).
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#include "vgpu/host_gpu_r26_graph.hpp"
#include "vgpu/host_gpu_r28_lean.hpp"
#include "vgpu/host_gpu_r28_passthru.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu::r28lean;

namespace {
// The key match below is asked with the switch on (it is read once a process): set before anything reads it.
const int g_env_set = (setenv("VGPU_HOST_GPU_LEAN", "1", 1), setenv("VGPU_HOST_GPU_PASSTHRU", "1", 1), 0);
}  // namespace

VTEST(the_switch_is_off_unless_set_and_needs_pass_through) {
  VCHECK(!lean_switch(nullptr));
  VCHECK(!lean_switch(""));
  VCHECK(!lean_switch("0"));
  VCHECK(lean_switch("1"));
  VCHECK(lean_switch("on"));
  VCHECK(!lean_wanted("1", nullptr));
  VCHECK(!lean_wanted("1", "0"));
  VCHECK(!lean_wanted(nullptr, "1"));
  VCHECK(!lean_wanted("0", "1"));
  VCHECK(lean_wanted("1", "1"));
}

namespace {
// A graph as the shim sees it: node addresses and, per node, the addresses of its dependencies.
struct G {
  std::vector<uintptr_t> nodes;
  std::vector<std::vector<uintptr_t>> deps;
};
std::vector<uintptr_t> sig_of(const G& g) {
  std::vector<uintptr_t> s;
  for (size_t i = 0; i < g.nodes.size(); ++i) {
    s.push_back(g.nodes[i]);
    s.push_back(g.deps[i].size());
    for (uintptr_t d : g.deps[i]) s.push_back(d);
  }
  return s;
}
std::vector<uint32_t> order_of(const G& g) {
  std::vector<std::vector<uint32_t>> d(g.nodes.size());
  for (size_t i = 0; i < g.nodes.size(); ++i)
    for (uintptr_t a : g.deps[i])
      for (size_t k = 0; k < g.nodes.size(); ++k)
        if (g.nodes[k] == a) d[i].push_back(static_cast<uint32_t>(k));
  return vgpu::hostgpu::r28pt::topo_order(d);
}
uint64_t next(uint64_t& s) {
  s = s * 6364136223846793005ull + 1442695040888963407ull;
  return s >> 33;
}
G random_graph(uint64_t& seed, size_t n) {
  G g;
  for (size_t i = 0; i < n; ++i) g.nodes.push_back(0x1000 + 64 * i);
  g.deps.resize(n);
  for (size_t i = 1; i < n; ++i)
    for (size_t k = 0, m = next(seed) % 3; k < m; ++k) g.deps[i].push_back(g.nodes[next(seed) % i]);
  return g;
}
}  // namespace

VTEST(a_kept_order_is_given_only_for_the_same_signature_and_is_the_computed_one) {
  uint64_t seed = 7;
  OrderMemo memo;
  for (int round = 0; round < 200; ++round) {
    G g = random_graph(seed, 2 + next(seed) % 40);
    const void* key = &g;
    const auto sig = sig_of(g);
    VCHECK(memo.find(key, sig) == nullptr);   // (a graph not seen, or seen with another signature at this address)
    memo.store(key, sig, order_of(g));
    const std::vector<uint32_t>* kept = memo.find(key, sig);
    VCHECK(kept != nullptr);
    VCHECK(*kept == order_of(g));
    // One dependency changed: another signature, so nothing is given, and the order may be another.
    G h = g;
    const size_t at = 1 + next(seed) % (h.nodes.size() - 1);
    if (h.deps[at].empty()) h.deps[at].push_back(h.nodes[0]);
    else h.deps[at].pop_back();
    VCHECK(memo.find(key, sig_of(h)) == nullptr);
    // A node at another address in the same place: another signature.
    G m = g;
    m.nodes[0] += 8;
    VCHECK(memo.find(key, sig_of(m)) == nullptr);
    // The same signature under another key (another graph object): not this entry.
    int other = 0;
    VCHECK(memo.find(&other, sig) == nullptr);
  }
}

VTEST(the_same_signature_means_the_same_order_whatever_the_addresses_were_before) {
  // A graph freed and another made at the same addresses with the same dependencies is the same index structure: the kept order is its order.
  uint64_t seed = 99;
  OrderMemo memo;
  G g = random_graph(seed, 30);
  memo.store(&g, sig_of(g), order_of(g));
  G again = g;   // (same addresses, same dependencies)
  const std::vector<uint32_t>* kept = memo.find(&g, sig_of(again));
  VCHECK(kept && *kept == order_of(again));
}

VTEST(the_memo_is_bounded) {
  OrderMemo memo;
  std::vector<int> keys(OrderMemo::kMax + 5);
  const std::vector<uintptr_t> sig{1, 0};
  for (size_t i = 0; i < keys.size(); ++i) {
    memo.store(&keys[i], sig, {0});
    VCHECK(memo.size() <= OrderMemo::kMax);
  }
  VCHECK(memo.find(&keys.back(), sig) != nullptr);
  // Storing again for a kept graph replaces its entry and drops nothing.
  const size_t before = memo.size();
  memo.store(&keys.back(), {2, 0}, {0});
  VCHECK(memo.size() == before);
  VCHECK(memo.find(&keys.back(), sig) == nullptr);
  VCHECK(memo.find(&keys.back(), {2, 0}) != nullptr);
}

VTEST(bytes_equal_is_memcmp_equal_to_zero) {
  uint64_t seed = 3;
  for (int round = 0; round < 20000; ++round) {
    const size_t n = next(seed) % 20;
    uint8_t a[24], b[24];
    for (size_t i = 0; i < 24; ++i) a[i] = b[i] = static_cast<uint8_t>(next(seed));
    const size_t off = next(seed) % 5;   // (not aligned)
    if (n && next(seed) % 2) b[off + next(seed) % n] ^= static_cast<uint8_t>(1 + next(seed) % 255);
    if (off + n > 24) continue;
    VCHECK(bytes_equal(a + off, b + off, n) == (std::memcmp(a + off, b + off, n) == 0));
  }
  VCHECK(bytes_equal(nullptr, nullptr, 0));
}

VTEST(one_launch_a_thread_holds_the_buffer_and_a_nested_one_gets_its_own) {
  {
    ArgsLease off;
    ArgsLease::Args& v = off.get(3, false);
    VCHECK(!off.leased() && v.size() == 3);
  }
  ArgsLease::Args* first = nullptr;
  {
    ArgsLease outer;
    ArgsLease::Args& a = outer.get(2, true);
    VCHECK(outer.leased() && a.size() == 2);
    first = &a;
    a[0].assign(8, 0xAA);
    a[1].assign(4, 0xBB);
    {
      ArgsLease inner;   // (a launch made inside the first one's)
      ArgsLease::Args& b = inner.get(5, true);
      VCHECK(!inner.leased() && &b != &a && b.size() == 5);
      b[0].assign(16, 0xCC);
    }
    VCHECK(a.size() == 2 && a[0] == std::vector<uint8_t>(8, 0xAA) && a[1] == std::vector<uint8_t>(4, 0xBB));   // (the outer launch's arguments stand)
  }
  {
    ArgsLease next_launch;   // (the buffer is free again, and it is the same one)
    ArgsLease::Args& c = next_launch.get(1, true);
    VCHECK(next_launch.leased() && &c == first && c.size() == 1);
    c[0].resize(4);   // (the caller sets each element's size and copies over it whole)
    VCHECK(c[0].size() == 4);
  }
  {
    // Moved out (a launch left pending takes the arguments with it): the next launch starts from an empty buffer.
    ArgsLease l;
    ArgsLease::Args& d = l.get(2, true);
    d[0].assign(8, 1);
    ArgsLease::Args taken = std::move(d);
    VCHECK(taken.size() == 2 && taken[0].size() == 8);
  }
  {
    ArgsLease l;
    VCHECK(l.get(4, true).size() == 4);
  }
  // Another thread has its own buffer.
  ArgsLease here;
  ArgsLease::Args& mine = here.get(1, true);
  ArgsLease::Args* theirs = nullptr;
  bool their_lease = false;
  std::thread t([&] {
    ArgsLease l;
    theirs = &l.get(1, true);
    their_lease = l.leased();
  });
  t.join();
  VCHECK(here.leased() && their_lease && theirs != &mine);
}

VTEST(a_symbol_is_kept_only_while_the_loaders_counts_stand) {
  SymbolMemo memo;
  DlStamp st;
  st.known = true;
  st.adds = 10;
  st.subs = 2;
  int lookups = 0;
  int a = 0, b = 0;
  void* answer = nullptr;   // (not found)
  const auto stamp = [&] { return st; };
  const auto lookup = [&]() -> void* {
    ++lookups;
    return answer;
  };
  bool kept = true;
  VCHECK(memo.get(stamp, lookup, &kept) == nullptr && !kept && lookups == 1);
  VCHECK(memo.get(stamp, lookup, &kept) == nullptr && kept && lookups == 1);   // (not found is kept too)
  answer = &a;   // (the library was loaded: the count of loads moved)
  st.adds = 11;
  VCHECK(memo.get(stamp, lookup, &kept) == &a && !kept && lookups == 2);
  VCHECK(memo.get(stamp, lookup, &kept) == &a && kept && lookups == 2);
  answer = &b;   // (an unload and a load)
  st.subs = 3;
  VCHECK(memo.get(stamp, lookup, &kept) == &b && !kept && lookups == 3);
  // A loader that gives no counts: nothing is kept.
  st.known = false;
  VCHECK(memo.get(stamp, lookup, &kept) == &b && !kept && lookups == 4);
  VCHECK(memo.get(stamp, lookup, &kept) == &b && !kept && lookups == 5);
}

VTEST(the_loaders_counts_are_read) {
#if defined(__linux__)
  const DlStamp s1 = dl_stamp(), s2 = dl_stamp();
  VCHECK(s1.known);
  VCHECK(s1 == s2);   // (nothing was loaded in between)
#endif
}

VTEST(the_exit_line_names_every_count) {
  Counts c;
  c.order_hits = 5;
  c.order_misses = 2;
  c.arg_leases = 7;
  c.sym_kept = 3;
  c.sym_lookups = 1;
  char line[320];
  summary_line(c, line, sizeof line);
  VCHECK(std::strcmp(line, "host_gpu_lean: on=1 order_hits=5 order_misses=2 arg_leases=7 arg_own=0 sym_kept=3 sym_lookups=1") == 0);
}

VTEST(a_graph_with_a_guarded_node_whose_operand_moved_keeps_its_order_and_fails_the_key_match) {
  // Patch 0076 (fusion guard) gives a fused kernel whose output lies on its input a private copy of that input: in a card graph the copy is a node,
  // and its source address is the launch's. The kept order is about the nodes and their edges only; whether a replay may be the card graph is
  // still decided by the key match over every argument byte and the copy's addresses, with the switch on as without it.
  using vgpu::hostgpu::r26g::NodeKey;
  using vgpu::hostgpu::r26g::NodeView;
  VCHECK(lean_env_on());
  G g;
  g.nodes = {0x1000, 0x1040, 0x1080};
  g.deps = {{}, {0x1000}, {0x1040}};
  OrderMemo memo;
  memo.store(&g, sig_of(g), order_of(g));
  auto ptr_arg = [](uint64_t a) { std::vector<uint8_t> v(8); std::memcpy(v.data(), &a, 8); return v; };
  auto int_arg = [](uint32_t a) { std::vector<uint8_t> v(4); std::memcpy(v.data(), &a, 4); return v; };
  int stub_a = 0, stub_b = 0;
  // Node 0: an ordinary kernel. Node 1: the guard's copy of the operand to the scratch. Node 2: the fused kernel reading the scratch.
  std::vector<std::vector<uint8_t>> a0 = {ptr_arg(0x7f0000100000), int_arg(576), std::vector<uint8_t>(12, 7)};
  std::vector<std::vector<uint8_t>> a2 = {ptr_arg(0x7f0000900000), ptr_arg(0x7f0000200000), int_arg(576), int_arg(1)};
  NodeView v[3];
  v[0].func = &stub_a; v[0].args = &a0; v[0].grid[0] = 9;
  v[1].copy = true; v[1].copy_dst = 0x7f0000900000; v[1].copy_src = 0x7f0000200000; v[1].copy_bytes = 2304;
  v[2].func = &stub_b; v[2].args = &a2; v[2].block[0] = 256;
  const NodeKey k[3] = {NodeKey::of(v[0]), NodeKey::of(v[1]), NodeKey::of(v[2])};
  for (int i = 0; i < 3; ++i) VCHECK(k[i].matches(v[i]));
  // The operand moved: the copy's source and the kernel's operand argument are other addresses. Same nodes, same edges: the order is kept...
  const std::vector<uint32_t>* kept = memo.find(&g, sig_of(g));
  VCHECK(kept && *kept == order_of(g));
  // ...and the graph is not the same one: the copy node's key fails, and so does the kernel's.
  NodeView moved_copy = v[1];
  moved_copy.copy_src = 0x7f0000300000;
  VCHECK(!k[1].matches(moved_copy));
  std::vector<std::vector<uint8_t>> a2m = a2;
  a2m[1] = ptr_arg(0x7f0000300000);
  NodeView moved_kernel = v[2];
  moved_kernel.args = &a2m;
  VCHECK(!k[2].matches(moved_kernel));
  // The scratch at another address (a stale plan's address in a note is the fold's second case): fails too.
  NodeView other_scratch = v[1];
  other_scratch.copy_dst = 0x7f0000a00000;
  VCHECK(!k[1].matches(other_scratch));
  a2m = a2;
  a2m[0] = ptr_arg(0x7f0000a00000);
  VCHECK(!k[2].matches(moved_kernel));
  // One byte of any argument, of any size (8, 4 and 12 bytes here), at any place: fails; put back: matches.
  for (size_t a = 0; a < a0.size(); ++a)
    for (size_t b = 0; b < a0[a].size(); ++b) {
      a0[a][b] ^= 0x40;
      VCHECK(!k[0].matches(v[0]));
      a0[a][b] ^= 0x40;
      VCHECK(k[0].matches(v[0]));
    }
  // A copy node where a kernel node was, and the other way round.
  NodeView as_copy = v[2];
  as_copy.copy = true;
  VCHECK(!k[2].matches(as_copy));
  NodeView as_kernel = v[1];
  as_kernel.copy = false;
  VCHECK(!k[1].matches(as_kernel));
}

VTEST_MAIN
