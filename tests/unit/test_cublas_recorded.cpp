// The calls recorded on cards (nvidia/src/cublas_recorded.hpp), without a card or the shim:
//   * the tables are sorted, have no duplicate call, and every row names an order it can run (a slice length, a tile that the warps divide, a tree);
//   * the two GEMV trees are binary trees over all 1024 products: each product and each node a child once, children before parents;
//   * each order's arithmetic, against a reference written here from the definition: Slices with f32 and with 16-bit partials, Sliced, Tree,
//     Chain (the plain chain), on inputs chosen so that each differs from the plain chain;
//   * every table is exactly the calls its cards' files list (nvidia/tests/data/cublas_recorded/<card>.txt, the `call` lines);
//   * the profiles name their table with a class: measured for the cards recorded, inferred for the A100 SXM4 profile (recorded on a PCIe card),
//     and no other profile carries one.
// The same files hold the SHA-256 of each card's outputs of those calls; their inputs (a model's activations and weights) are not in the repository,
// so the bits against the cards are checked outside CI (nvidia/docs/cublas.md, Products recorded on the card).
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "cublas_recorded.hpp"
#include "gemm_tensor_sum.hpp"
#include "vgpu/profile.hpp"
#include "vgpu/registry.hpp"
#include "vtest.hpp"

// What the shim's runtime answers from the profile: an Ampere card, chunks of 8, and (for the shim, not read here) the A10G's tables.
extern "C" int vgpu_tensor_sum_v2(int, unsigned* chunk, unsigned* chunk_tf32, int* cc, int* splitk) {
  *chunk = 8; *chunk_tf32 = 4; *cc = 86; *splitk = 2;
  return 1;
}
extern "C" int vgpu_tensor_sum_v1(int d, unsigned* a, unsigned* b, int* c) { int s; return vgpu_tensor_sum_v2(d, a, b, c, &s); }
extern "C" int vgpu_cublas_recorded_v1(int) { return 3; }

using namespace vgpu::gemmtc;

namespace {
uint32_t bits(float x) { return std::bit_cast<uint32_t>(x); }

// Values exact in f16 (at most 10 significant bits, exponents spread over 2^-16 .. 2^6 times `scale`), so that the order of the sums and the rounding
// of the partial sums show in the result.
std::vector<float> random_matrix(size_t n, uint64_t seed, float scale) {
  std::vector<float> v(n);
  uint64_t s = seed;
  for (auto& x : v) {
    s ^= s << 13; s ^= s >> 7; s ^= s << 17;
    x = scale * std::ldexp(static_cast<float>(static_cast<int>(s % 2001) - 1000), static_cast<int>((s >> 24) % 13) - 16);
  }
  return v;
}

// op(A) with ta = 1 (A is k x m, leading dimension k) and B with tb = 0 (k x n, leading dimension k), the transposes PyTorch's linear layers use.
struct Case {
  int m, n, k;
  std::vector<float> A, B;
};
Case make_case(int m, int n, int k, uint64_t seed) {
  return {m, n, k, random_matrix(static_cast<size_t>(k) * m, seed, 4.0f), random_matrix(static_cast<size_t>(k) * n, seed + 1, 0.25f)};
}

// The plain chain of the products ks (in that order) for output (i, j), from the same rule (gemm_tensor_sum.hpp's product() on one column).
float chain_of(const Model& md, const Case& c, int i, int j, const std::vector<int>& ks) {
  std::vector<float> a(ks.size()), b(ks.size()), out;
  for (size_t q = 0; q < ks.size(); ++q) {
    a[q] = c.A[static_cast<size_t>(ks[q]) + static_cast<size_t>(i) * c.k];
    b[q] = c.B[static_cast<size_t>(ks[q]) + static_cast<size_t>(j) * c.k];
  }
  product(md, Format::F16, true, false, 1, 1, static_cast<int>(ks.size()), a.data(), static_cast<int>(ks.size()), b.data(), static_cast<int>(ks.size()), out, 0);
  return out[0];
}
std::vector<int> range(int lo, int hi) {
  std::vector<int> r;
  for (int p = lo; p < hi; ++p) r.push_back(p);
  return r;
}
RecordedRow row_of(Order o, uint16_t a, uint16_t b, uint8_t partial16) { return {1, 1, 0, 0, 0, 0, o, a, b, partial16}; }
std::vector<float> run(const Model& md, const RecordedRow& r, const Case& c) {
  std::vector<float> P;
  recorded_product(md, r, Format::F16, true, false, c.m, c.n, c.k, c.A.data(), c.k, c.B.data(), c.k, P);
  return P;
}
std::vector<float> plain(const Model& md, const Case& c) {
  std::vector<float> P;
  product(md, Format::F16, true, false, c.m, c.n, c.k, c.A.data(), c.k, c.B.data(), c.k, P, 0);
  return P;
}
}  // namespace

VTEST(tables_are_sorted_and_runnable) {
  for (RecordedTable t : {RecordedTable::Rtx3060, RecordedTable::T4, RecordedTable::A10g, RecordedTable::A100, RecordedTable::H100}) {
    const auto& rows = recorded_detail::rows(t);
    if (rows.empty()) throw vtest::Failure("table " + std::to_string(static_cast<int>(t)) + " is empty");
    for (size_t i = 0; i < rows.size(); ++i) {
      const RecordedRow& r = rows[i];
      if (i && !recorded_detail::less(rows[i - 1], r)) throw vtest::Failure("table " + std::to_string(static_cast<int>(t)) + ": rows out of order or repeated at " + std::to_string(i));
      if (r.type != 1 && r.type != 3) throw vtest::Failure("a row of a type that is not f16 -> f16 or bf16 -> bf16");
      const bool ok = r.order == Order::Chain    ? r.a == 0 && r.b == 0
                      : r.order == Order::Slices ? r.a > 0 && r.a < r.k && r.a % 16 == 0
                      : r.order == Order::Sliced ? r.a > 1 && r.b % r.a == 0 && (r.b / r.a) % 8 == 0 && r.k % r.b == 0
                                                 : recorded_tree(r.a) && recorded_tree(r.a)->k == r.k;
      if (!ok) throw vtest::Failure("table " + std::to_string(static_cast<int>(t)) + ": row " + std::to_string(i) + " cannot run its order");
      // Every row is found by its own call, and only with an output of the inputs' type.
      const Format f = r.type == 1 ? Format::F16 : Format::Bf16;
      if (recorded_of(t, f, true, r.ta, r.tb, r.m, r.n, r.k) != &r) throw vtest::Failure("a row is not found by its own call");
      if (recorded_of(t, f, false, r.ta, r.tb, r.m, r.n, r.k)) throw vtest::Failure("a row is found for an FP32 output");
    }
  }
  // Off the table: nothing (a neighbouring n, the other transposes, the None table, TF32).
  if (recorded_of(RecordedTable::A10g, Format::F16, true, true, false, 1024, 6, 1024)) throw vtest::Failure("n = 6 is in the A10G table");
  if (recorded_of(RecordedTable::A10g, Format::F16, true, false, false, 1024, 5, 1024)) throw vtest::Failure("NN is in the A10G table");
  if (recorded_of(RecordedTable::None, Format::F16, true, true, false, 1024, 5, 1024)) throw vtest::Failure("the None table has a row");
  if (recorded_of(RecordedTable::A10g, Format::Tf32, true, true, false, 1024, 5, 1024)) throw vtest::Failure("a TF32 call has a row");
  // A few rows by value: the A10G's k projection, the A100's sliced q projection, the H100's down projection, the T4's head.
  const RecordedRow* r = recorded_of(RecordedTable::A10g, Format::F16, true, true, false, 1024, 5, 1024);
  if (!r || r->order != Order::Slices || r->a != 256 || !r->partial16) throw vtest::Failure("the A10G's 1024 x 5 x 1024 f16 row is not slices of 256 with half partials");
  r = recorded_of(RecordedTable::A100, Format::Bf16, true, true, false, 2048, 9, 1024);
  if (!r || r->order != Order::Sliced || r->a != 2 || r->b != 64) throw vtest::Failure("the A100's 2048 x 9 x 1024 bf16 row is not two warps to a 64-product tile");
  r = recorded_of(RecordedTable::H100, Format::F16, true, true, false, 1024, 9, 3072);
  if (!r || r->order != Order::Slices || r->a != 1536 || r->partial16) throw vtest::Failure("the H100's 1024 x 9 x 3072 f16 row is not two slices with f32 partials");
  r = recorded_of(RecordedTable::T4, Format::Bf16, true, true, false, 151936, 1, 1024);
  if (!r || r->order != Order::Tree || r->a != 1) throw vtest::Failure("the T4's bf16 head is not the sm_75 tree");
}

VTEST(tables_are_the_calls_the_card_files_list) {
  const std::pair<const char*, RecordedTable> files[] = {{"rtx3060", RecordedTable::Rtx3060}, {"t4", RecordedTable::T4}, {"a10g", RecordedTable::A10g},
                                                         {"a100-pcie-40gb", RecordedTable::A100}, {"h100-pcie", RecordedTable::H100}, {"h100-sxm5", RecordedTable::H100}};
  std::set<RecordedTable> seen;
  for (const auto& [card, t] : files) {
    const std::string path = std::string(VGPU_SOURCE_DIR) + "/nvidia/tests/data/cublas_recorded/" + card + ".txt";
    std::ifstream f(path);
    if (!f) throw vtest::Failure("cannot read " + path);
    std::set<std::string> listed, table;
    size_t outs = 0;
    for (std::string line; std::getline(f, line);) {
      std::istringstream in(line);
      std::string what, type, order, found, prods;
      int ta, tb, m, n, k, a, b, p16;
      in >> what;
      if (what == "out") ++outs;
      if (what != "call") continue;
      if (!(in >> type >> ta >> tb >> m >> n >> k >> order >> a >> b >> p16 >> found >> prods)) throw vtest::Failure(path + ": a call line that does not parse: " + line);
      listed.insert(type + " " + std::to_string(ta) + std::to_string(tb) + " " + std::to_string(m) + "x" + std::to_string(n) + "x" + std::to_string(k) + " " + order +
                    " " + std::to_string(a) + " " + std::to_string(b) + " " + std::to_string(p16));
    }
    if (listed.empty() || outs == 0) throw vtest::Failure(path + ": no call or no recorded output");
    const char* names[] = {"chain", "slices", "sliced", "tree"};
    for (const RecordedRow& r : recorded_detail::rows(t))
      table.insert(std::string(r.type == 1 ? "f16" : "bf16") + " " + std::to_string(r.ta) + std::to_string(r.tb) + " " + std::to_string(r.m) + "x" + std::to_string(r.n) + "x" +
                   std::to_string(r.k) + " " + names[static_cast<int>(r.order)] + " " + std::to_string(r.a) + " " + std::to_string(r.b) + " " + std::to_string(r.partial16));
    for (const auto& s : listed)
      if (!table.count(s)) throw vtest::Failure(std::string(card) + " lists a call its table does not have: " + s);
    // A table shared by two cards (the H100s) is the union of their files; every other table is its one card's.
    if (t != RecordedTable::H100)
      for (const auto& s : table)
        if (!listed.count(s)) throw vtest::Failure(std::string(card) + "'s table has a call the card's file does not list: " + s);
    if (t == RecordedTable::H100 && listed.size() != table.size()) throw vtest::Failure(std::string(card) + " does not list every row of the H100 table");
    seen.insert(t);
  }
  if (seen.size() != 5) throw vtest::Failure("a table has no card file");
}

VTEST(trees_are_binary_trees_over_every_product) {
  for (int t = 0; recorded_tree(t); ++t) {
    const RecordedTree& tr = *recorded_tree(t);
    std::vector<int> used(static_cast<size_t>(2 * tr.k - 1), 0);
    for (int x = 0; x + 1 < tr.k; ++x)
      for (int c : {static_cast<int>(tr.nodes[x].l), static_cast<int>(tr.nodes[x].r)}) {
        if (c >= tr.k + x) throw vtest::Failure("tree " + std::to_string(t) + ": node " + std::to_string(x) + " has a child that comes after it");
        ++used[static_cast<size_t>(c)];
      }
    for (size_t c = 0; c + 1 < used.size(); ++c)
      if (used[c] != 1) throw vtest::Failure("tree " + std::to_string(t) + ": value " + std::to_string(c) + " is a child " + std::to_string(used[c]) + " times");
    if (used.back() != 0) throw vtest::Failure("tree " + std::to_string(t) + ": the root is a child");
  }
  // The two trees are of different kernels and differ.
  if (!std::memcmp(recorded_tree(0)->nodes, recorded_tree(1)->nodes, sizeof(TreeNode) * 1023)) throw vtest::Failure("the sm_86 and sm_75 trees are the same");
}

VTEST(slices_are_chains_added_in_order) {
  const Model md = model_of(0);
  const Case c = make_case(24, 3, 640, 11);
  const auto f32 = run(md, row_of(Order::Slices, 256, 0, 0), c), h16 = run(md, row_of(Order::Slices, 256, 0, 1), c), pl = plain(md, c);
  size_t cut_shows = 0, partial_shows = 0;
  for (int i = 0; i < c.m; ++i)
    for (int j = 0; j < c.n; ++j) {
      const float p0 = chain_of(md, c, i, j, range(0, 256)), p1 = chain_of(md, c, i, j, range(256, 512)), p2 = chain_of(md, c, i, j, range(512, 640));
      const size_t at = static_cast<size_t>(i) + static_cast<size_t>(j) * c.m;
      if (bits(f32[at]) != bits((p0 + p1) + p2)) throw vtest::Failure("Slices, f32 partials: element " + std::to_string(at) + " is not ((P0 + P1) + P2)");
      const float h = (vgpu::gemmround::to_fp16(p0) + vgpu::gemmround::to_fp16(p1)) + vgpu::gemmround::to_fp16(p2);
      if (bits(h16[at]) != bits(h)) throw vtest::Failure("Slices, 16-bit partials: element " + std::to_string(at) + " is not the rounded slices' sum");
      cut_shows += bits(f32[at]) != bits(pl[at]);
      partial_shows += bits(f32[at]) != bits(h16[at]);
    }
  if (!cut_shows || !partial_shows) throw vtest::Failure("the inputs do not show the cut or the partials' rounding");
}

VTEST(sliced_is_one_chain_per_warp_added_in_order) {
  const Model md = model_of(0);
  const Case c = make_case(20, 2, 256, 21);
  const auto got = run(md, row_of(Order::Sliced, 2, 64, 0), c), pl = plain(md, c);
  std::vector<int> w0, w1;
  for (int p = 0; p < c.k; ++p) ((p % 64) < 32 ? w0 : w1).push_back(p);
  size_t shows = 0;
  for (int i = 0; i < c.m; ++i)
    for (int j = 0; j < c.n; ++j) {
      const size_t at = static_cast<size_t>(i) + static_cast<size_t>(j) * c.m;
      if (bits(got[at]) != bits(chain_of(md, c, i, j, w0) + chain_of(md, c, i, j, w1))) throw vtest::Failure("Sliced: element " + std::to_string(at) + " is not warp 0's chain plus warp 1's");
      shows += bits(got[at]) != bits(pl[at]);
    }
  if (!shows) throw vtest::Failure("the inputs do not tell the sliced order from the plain chain");
  // The chain order is the plain chain.
  const auto ch = run(md, row_of(Order::Chain, 0, 0, 0), c);
  if (std::memcmp(ch.data(), pl.data(), pl.size() * 4)) throw vtest::Failure("Chain is not the plain chain");
}

VTEST(tree_is_the_f32_sums_of_the_recorded_nodes) {
  const Model md = model_of(0);
  for (int t = 0; recorded_tree(t); ++t) {
    const RecordedTree& tr = *recorded_tree(t);
    // A short tree needs more rows for one of them to differ from the sequential sum.
    const Case c = make_case(tr.k >= 1024 ? 6 : 512, 1, tr.k, 31);
    const auto got = run(md, row_of(Order::Tree, static_cast<uint16_t>(t), 0, 0), c);
    size_t shows = 0;
    for (int i = 0; i < c.m; ++i) {
      std::vector<double> v(static_cast<size_t>(2 * tr.k - 1));
      double seq = 0;
      float seqf = 0;
      for (int p = 0; p < tr.k; ++p) {
        v[static_cast<size_t>(p)] = static_cast<double>(c.A[static_cast<size_t>(p) + static_cast<size_t>(i) * c.k]) * c.B[static_cast<size_t>(p)];
        seq += v[static_cast<size_t>(p)];
        seqf = static_cast<float>(seqf + v[static_cast<size_t>(p)]);
      }
      // Each node is one f32 addition of its children, rounded to nearest even (the products are exact, so double holds them and the sum before rounding).
      for (int x = 0; x + 1 < tr.k; ++x) v[static_cast<size_t>(tr.k + x)] = static_cast<float>(v[tr.nodes[x].l] + v[tr.nodes[x].r]);
      if (bits(got[static_cast<size_t>(i)]) != bits(static_cast<float>(v.back()))) throw vtest::Failure("tree " + std::to_string(t) + ": row " + std::to_string(i) + " is not the tree's sum");
      shows += bits(got[static_cast<size_t>(i)]) != bits(seqf);
      (void)seq;
    }
    if (!shows) throw vtest::Failure("tree " + std::to_string(t) + ": the inputs do not tell the tree from the sequential sum");
  }
}

// The T4's FP16 attention trees are layouts: scores, 16 interleaved lanes added in order; context, 3 ranges of ceil(K/3) added in order.
VTEST(t4_attention_trees_are_their_layouts) {
  const Model md = model_of(0);
  struct Want { int m, n, k; bool lanes; };
  for (const Want w : {Want{5, 5, 128, true}, Want{9, 9, 128, true}, Want{128, 5, 5, false}, Want{128, 9, 9, false}}) {
    const RecordedRow* r = recorded_of(RecordedTable::T4, Format::F16, true, w.lanes, false, w.m, w.n, w.k);
    if (!r || r->order != Order::Tree) throw vtest::Failure("the T4 table has no tree for an attention product");
    if (recorded_of(RecordedTable::T4, Format::Bf16, true, w.lanes, false, w.m, w.n, w.k)) throw vtest::Failure("a BF16 attention product has a row");
    Case c = make_case(w.m, w.n, w.k, 41);
    const int groups = w.lanes ? 16 : 3, per = (w.k + groups - 1) / groups;
    std::vector<float> got;
    recorded_product(md, *r, Format::F16, w.lanes, false, w.m, w.n, w.k, c.A.data(), w.lanes ? w.k : w.m, c.B.data(), w.k, got);
    for (int i = 0; i < w.m; ++i)
      for (int j = 0; j < w.n; ++j) {
        float total = 0;
        for (int g = 0; g < groups; ++g) {
          float part = 0;
          for (int q = 0; q < per; ++q) {
            const int p = w.lanes ? g + q * groups : g * per + q;
            if (p >= w.k) continue;
            const float a = w.lanes ? c.A[static_cast<size_t>(p) + static_cast<size_t>(i) * w.k] : c.A[static_cast<size_t>(i) + static_cast<size_t>(p) * w.m];
            part += a * c.B[static_cast<size_t>(p) + static_cast<size_t>(j) * w.k];
          }
          total += part;
        }
        if (bits(got[static_cast<size_t>(i) + static_cast<size_t>(j) * w.m]) != bits(total)) throw vtest::Failure("an attention tree is not its layout");
      }
  }
}

VTEST(profiles_name_their_recorded_table) {
  using vgpu::CublasRecorded;
  struct Want { const char* id; CublasRecorded table; vgpu::Provenance cls; };
  const Want wants[] = {{"nvidia/rtx3060", CublasRecorded::Rtx3060, vgpu::Provenance::Measured},
                        {"nvidia/t4", CublasRecorded::T4, vgpu::Provenance::Measured},
                        {"nvidia/a10g", CublasRecorded::A10g, vgpu::Provenance::Measured},
                        {"nvidia/a100-sxm4-40gb", CublasRecorded::A100, vgpu::Provenance::Inferred},
                        {"nvidia/h100-pcie", CublasRecorded::H100, vgpu::Provenance::Measured},
                        {"nvidia/h100", CublasRecorded::H100, vgpu::Provenance::Measured}};
  std::set<std::string> named;
  for (const Want& w : wants) {
    const vgpu::DeviceProfile p = vgpu::load_gpu(w.id);
    if (p.numerics.cublas_recorded != w.table) throw vtest::Failure(std::string(w.id) + ": numerics.cublas_recorded is not the table recorded for it");
    const auto cls = p.provenance_of("numerics.cublas_recorded");
    if (!cls || *cls != w.cls) throw vtest::Failure(std::string(w.id) + ": numerics.cublas_recorded has the wrong class");
    named.insert(w.id);
  }
  // The orders are cuBLAS's choices for one card model: no other profile carries a table.
  for (const std::string& id : vgpu::available_gpus())
    if (!named.count(id) && vgpu::load_gpu(id).numerics.cublas_recorded != CublasRecorded::None)
      throw vtest::Failure(id + ": carries a table of calls recorded on another card");
}

VTEST_MAIN
