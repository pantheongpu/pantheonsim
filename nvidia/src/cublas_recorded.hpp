// Products whose summation order was recorded on a card for one exact call, beside the split-K tables of cublas_splitk.hpp.
//
// The split-K tables hold a grid of shapes (m and n in 32..1024) and leave out every product whose tree is not "slices of chains added in
// f32". A transformer's linear layers fall outside both: a prompt of a few tokens is a product with n = 5 or 9, and on some cards cuBLAS
// runs those with partial sums rounded to half precision, with a K tile shared by two warps, or as a GEMV kernel. For the calls below the
// order was found on the card, and it is used for exactly that call (types, transposes, m, n, k, and alpha = 1, beta = 0, the only scalars
// recorded); any other call is unchanged. The orders (`Order`):
//   * Chain   one chain of tensor-core chunks over all of K from a zero accumulator (gemm_tensor_sum.hpp, the profile's rule). A row is needed
//             only where the shim would not take that sum by itself: a one-column product (n = 1), which these cards run as a GEMM.
//   * Slices  contiguous slices of `a` products (the last one shorter), each a chain from zero, added one after the other in f32,
//             ((P0 + P1) + P2) + ..., as in cublas_splitk.hpp. `partial16`: each slice's sum is rounded to the output's 16-bit type first
//             (the card's profiler names cublasLt::splitKreduce_kernel with a __half or __nv_bfloat16 partial type), else kept in f32.
//   * Sliced  each tile of `b` products along K shared by `a` warps (CUTLASS's sliced kernels, `sliced1x2` in the kernel name): warp w sums
//             products w * b / a .. (w + 1) * b / a - 1 of every tile, in k order, as one chain, and the warps' sums are added in order in f32.
//   * Tree    a kernel without tensor cores: the products, exact in f32, added two at a time in f32 (round to nearest even) in the binary tree `a`
//             of cublas_recorded_tree_*.inc. The GEMV kernels' trees (gemv2T_kernel_val and the sm_75 one) were recorded with a summation-tree probe;
//             the Tesla T4's three small trees (its FP16 attention products at 5 and 9 tokens) are layouts fitted to the card's saved outputs, not probed.
// How each row was found and checked is in nvidia/docs/cublas.md ("Products recorded on the card"); test_cublas_recorded holds the
// arithmetic of each order, and the profiles that carry each table.
#pragma once

#include <algorithm>
#include <cstdint>
#include <thread>
#include <tuple>
#include <vector>

#include "gemm_input_rounding.hpp"
#include "gemm_tensor_sum.hpp"

// The profile's table (numerics.cublas_recorded: 0 none, 1 rtx3060, 2 t4, 3 a10g, 4 a100, 5 h100; nvidia/src/runtime_api.cpp), 0 when the profile has
// no tensor-core sum model in force (VGPU_TC_EXACT=0 turns the recorded orders off with the tensor-core sums).
extern "C" int vgpu_cublas_recorded_v1(int device);

namespace vgpu::gemmtc {

enum class RecordedTable : int { None = 0, Rtx3060 = 1, T4 = 2, A10g = 3, A100 = 4, H100 = 5 };
enum class Order : uint8_t { Chain, Slices, Sliced, Tree };

struct RecordedRow {
  uint8_t type;       // 1 f16 -> f16, 3 bf16 -> bf16 (cublas_splitk.hpp's numbering; output and inputs of one type)
  uint8_t ta, tb;
  uint32_t m;
  uint16_t n, k;
  Order order;
  uint16_t a;         // Slices: the slice length; Sliced: the warps sharing a tile; Tree: the tree (recorded_tree)
  uint16_t b;         // Sliced: the tile's length; 0 otherwise
  uint8_t partial16;  // Slices: the slices' sums are rounded to the output type before they are added
};

struct TreeNode {
  uint16_t l, r;      // a leaf (product k) below the tree's K, node i - K above it
};
struct RecordedTree {
  int k;
  const TreeNode* nodes;   // k - 1 of them, children before parents, the root last
};

namespace recorded_detail {
constexpr Order C = Order::Chain, S = Order::Slices, W = Order::Sliced, T = Order::Tree;
// The GEMV kernels' trees, for K = 1024 (tools/cublas_recorded/tree_inc.py).
inline constexpr TreeNode kTreeSm86[] = {
#include "cublas_recorded_tree_sm86.inc"
};
inline constexpr TreeNode kTreeSm75[] = {
#include "cublas_recorded_tree_sm75.inc"
};
// The Tesla T4's FP16 attention products (scores: K = 128; context: K = the number of tokens, 5 and 9).
inline constexpr TreeNode kTreeSm75K128[] = {
#include "cublas_recorded_tree_sm75_k128.inc"
};
inline constexpr TreeNode kTreeSm75K5[] = {
#include "cublas_recorded_tree_sm75_k5.inc"
};
inline constexpr TreeNode kTreeSm75K9[] = {
#include "cublas_recorded_tree_sm75_k9.inc"
};
inline constexpr RecordedTree kTrees[] = {{1024, kTreeSm86}, {1024, kTreeSm75}, {128, kTreeSm75K128}, {5, kTreeSm75K5}, {9, kTreeSm75K9}};
static_assert(sizeof(kTreeSm75K128) / sizeof(TreeNode) == 127 && sizeof(kTreeSm75K5) / sizeof(TreeNode) == 4 && sizeof(kTreeSm75K9) / sizeof(TreeNode) == 8,
              "a tree over K products has K - 1 nodes");
static_assert(sizeof(kTreeSm86) / sizeof(TreeNode) == 1023 && sizeof(kTreeSm75) / sizeof(TreeNode) == 1023, "a tree over 1024 products has 1023 nodes");

// The products of one transformer's layers (hidden size 1024, 2048 query features, 3072 MLP features, 151,936 outputs of the tied head), each
// as PyTorch calls it: op(A) = W transposed (ta = 1, the weights k x m), B the activations (tb = 0), n tokens. Sorted by (type, ta, tb, m, n, k).
inline const std::vector<RecordedRow>& rows(RecordedTable t) {
  // RTX 3060 (sm_86, 28 multiprocessors): the head is the GEMV tree; the 48-row MLP down projection is two slices with partials in the output type.
  static const std::vector<RecordedRow> rtx3060 = {
      {1, 1, 0, 1024, 48, 3072, S, 1536, 0, 1}, {1, 1, 0, 151936, 1, 1024, T, 0, 0, 0},
      {3, 1, 0, 1024, 48, 3072, S, 1536, 0, 1}, {3, 1, 0, 151936, 1, 1024, T, 0, 0, 0},
  };
  // Tesla T4 (sm_75, 40): the head is its GEMV kernel's tree. FP16 only, at 5 and 9 tokens, the batched attention products (one GemmEx per head):
  // the context (128 x n x n, op(A) and op(B) not transposed) and the scores (n x n x 128, op(A) transposed), whose kernels use no tensor core.
  static const std::vector<RecordedRow> t4 = {
      {1, 0, 0, 128, 5, 5, T, 3, 0, 0},
      {1, 0, 0, 128, 9, 9, T, 4, 0, 0},
      {1, 1, 0, 5, 5, 128, T, 2, 0, 0},
      {1, 1, 0, 9, 9, 128, T, 2, 0, 0},
      {1, 1, 0, 151936, 1, 1024, T, 1, 0, 0},
      {3, 1, 0, 151936, 1, 1024, T, 1, 0, 0},
  };
  // A10G (sm_86, 80): k, v (1024 x 1024), o (K 2048) and the MLP down projection (K 3072) are cut into slices with half or bfloat16 partials; the
  // head is the GEMV tree of the RTX 3060.
  static const std::vector<RecordedRow> a10g = {
      {1, 1, 0, 1024, 5, 1024, S, 256, 0, 1},  {1, 1, 0, 1024, 5, 2048, S, 448, 0, 1},  {1, 1, 0, 1024, 5, 3072, S, 640, 0, 1},
      {1, 1, 0, 1024, 9, 1024, S, 256, 0, 1},  {1, 1, 0, 1024, 9, 2048, S, 448, 0, 1},  {1, 1, 0, 1024, 9, 3072, S, 640, 0, 1},
      {1, 1, 0, 151936, 1, 1024, T, 0, 0, 0},
      {3, 1, 0, 1024, 5, 1024, S, 256, 0, 1},  {3, 1, 0, 1024, 5, 2048, S, 448, 0, 1},  {3, 1, 0, 1024, 5, 3072, S, 640, 0, 1},
      {3, 1, 0, 1024, 9, 1024, S, 256, 0, 1},  {3, 1, 0, 1024, 9, 2048, S, 448, 0, 1},  {3, 1, 0, 1024, 9, 3072, S, 640, 0, 1},
      {3, 1, 0, 151936, 1, 1024, T, 0, 0, 0},
  };
  // A100 (sm_80, 108; recorded on an A100 PCIe 40GB): the K = 1024 products run CUTLASS's sliced1x2 kernels (two warps to a 64-product tile), the
  // down projection is 24 slices of 128 with f32 partials, the BF16 o projection 7 slices of 320 with f32 partials (its FP16 one is the plain chain);
  // the head is the plain chain.
  static const std::vector<RecordedRow> a100 = {
      {1, 1, 0, 1024, 5, 1024, W, 2, 64, 0},   {1, 1, 0, 1024, 5, 3072, S, 128, 0, 0},
      {1, 1, 0, 1024, 9, 1024, W, 2, 64, 0},   {1, 1, 0, 1024, 9, 3072, S, 128, 0, 0},
      {1, 1, 0, 2048, 5, 1024, W, 2, 64, 0},   {1, 1, 0, 2048, 9, 1024, W, 2, 64, 0},
      {1, 1, 0, 3072, 5, 1024, W, 2, 64, 0},   {1, 1, 0, 3072, 9, 1024, W, 2, 64, 0},
      {1, 1, 0, 151936, 1, 1024, C, 0, 0, 0},
      {3, 1, 0, 1024, 5, 1024, W, 2, 64, 0},   {3, 1, 0, 1024, 5, 2048, S, 320, 0, 0},  {3, 1, 0, 1024, 5, 3072, S, 128, 0, 0},
      {3, 1, 0, 1024, 9, 1024, W, 2, 64, 0},   {3, 1, 0, 1024, 9, 2048, S, 320, 0, 0},  {3, 1, 0, 1024, 9, 3072, S, 128, 0, 0},
      {3, 1, 0, 2048, 5, 1024, W, 2, 64, 0},   {3, 1, 0, 2048, 9, 1024, W, 2, 64, 0},
      {3, 1, 0, 3072, 5, 1024, W, 2, 64, 0},   {3, 1, 0, 3072, 9, 1024, W, 2, 64, 0},
      {3, 1, 0, 151936, 1, 1024, C, 0, 0, 0},
  };
  // H100 (sm_90; recorded on an H100 PCIe, 114 multiprocessors, and an H100 SXM5, 132: the same orders): every product but the down projection is the
  // Hopper rule's plain chain, which the shim takes by itself (gemm_tensor_sum.hpp); the down projection is two slices of 1536 with f32 partials, and
  // the head (n = 1) the plain chain.
  static const std::vector<RecordedRow> h100 = {
      {1, 1, 0, 1024, 5, 3072, S, 1536, 0, 0}, {1, 1, 0, 1024, 9, 3072, S, 1536, 0, 0}, {1, 1, 0, 151936, 1, 1024, C, 0, 0, 0},
      {3, 1, 0, 1024, 5, 3072, S, 1536, 0, 0}, {3, 1, 0, 1024, 9, 3072, S, 1536, 0, 0}, {3, 1, 0, 151936, 1, 1024, C, 0, 0, 0},
  };
  static const std::vector<RecordedRow> none;
  switch (t) {
    case RecordedTable::Rtx3060: return rtx3060;
    case RecordedTable::T4: return t4;
    case RecordedTable::A10g: return a10g;
    case RecordedTable::A100: return a100;
    case RecordedTable::H100: return h100;
    default: return none;
  }
}
inline bool less(const RecordedRow& x, const RecordedRow& y) {
  return std::tie(x.type, x.ta, x.tb, x.m, x.n, x.k) < std::tie(y.type, y.ta, y.tb, y.m, y.n, y.k);
}
}  // namespace recorded_detail

inline RecordedTable recorded_table_of(int device) { return static_cast<RecordedTable>(vgpu_cublas_recorded_v1(device)); }

inline const RecordedTree* recorded_tree(int i) {
  return i >= 0 && i < static_cast<int>(sizeof(recorded_detail::kTrees) / sizeof(RecordedTree)) ? &recorded_detail::kTrees[i] : nullptr;
}

// The row of this call, or null. `same16`: the output is of the inputs' 16-bit type (the only outputs recorded).
inline const RecordedRow* recorded_of(RecordedTable t, Format f, bool same16, bool ta, bool tb, int64_t m, int64_t n, int64_t k) {
  if (t == RecordedTable::None || !same16 || f == Format::Tf32 || m <= 0 || n <= 0 || k <= 0 || m > 0xffffffffll || n > 65535 || k > 65535) return nullptr;
  const auto& r = recorded_detail::rows(t);
  const RecordedRow key{static_cast<uint8_t>(f == Format::F16 ? 1 : 3), static_cast<uint8_t>(ta), static_cast<uint8_t>(tb), static_cast<uint32_t>(m),
                        static_cast<uint16_t>(n), static_cast<uint16_t>(k), Order::Chain, 0, 0, 0};
  const auto it = std::lower_bound(r.begin(), r.end(), key, recorded_detail::less);
  if (it == r.end() || recorded_detail::less(key, *it)) return nullptr;
  return &*it;
}

namespace recorded_detail {
inline float round16(Format f, float x) { return f == Format::Bf16 ? vgpu::gemmround::to_bf16(x) : vgpu::gemmround::to_fp16(x); }

// The columns `ks` of K of op(A) and op(B), in that order, as a product of K' = ks.size() with the same transposes (dense leading dimensions).
inline void gather(bool ta, bool tb, int m, int n, const std::vector<int>& ks, const float* A, int lda, const float* B, int ldb, std::vector<float>& Ag,
                   int& ldag, std::vector<float>& Bg, int& ldbg) {
  const size_t M = static_cast<size_t>(m), N = static_cast<size_t>(n), K = ks.size();
  Ag.resize(M * K);
  Bg.resize(K * N);
  ldag = ta ? static_cast<int>(K) : m;
  ldbg = tb ? n : static_cast<int>(K);
  for (size_t q = 0; q < K; ++q) {
    const size_t p = static_cast<size_t>(ks[q]);
    for (size_t i = 0; i < M; ++i)
      (ta ? Ag[q + i * K] : Ag[i + q * M]) = ta ? A[p + i * static_cast<size_t>(lda)] : A[i + p * static_cast<size_t>(lda)];
    for (size_t j = 0; j < N; ++j)
      (tb ? Bg[j + q * N] : Bg[q + j * K]) = tb ? B[j + p * static_cast<size_t>(ldb)] : B[p + j * static_cast<size_t>(ldb)];
  }
}

// out[i + j m] = the tree's sum of A(i, p) * B(p, j) over p.
inline void tree_product(const RecordedTree& tr, bool ta, bool tb, int m, int n, const float* A, int lda, const float* B, int ldb, std::vector<float>& out) {
  const size_t M = static_cast<size_t>(m), N = static_cast<size_t>(n), K = static_cast<size_t>(tr.k);
  out.assign(M * N, 0.0f);
  auto rows_of = [&](size_t i0, size_t i1) {
    std::vector<float> v(2 * K - 1);
    for (size_t i = i0; i < i1; ++i)
      for (size_t j = 0; j < N; ++j) {
        for (size_t p = 0; p < K; ++p) {
          const float a = ta ? A[p + i * static_cast<size_t>(lda)] : A[i + p * static_cast<size_t>(lda)];
          const float b = tb ? B[j + p * static_cast<size_t>(ldb)] : B[p + j * static_cast<size_t>(ldb)];
          v[p] = rmul(a, b);   // exact for f16 and bf16 operands (11 and 8 significant bits)
        }
        for (size_t x = 0; x + 1 < K; ++x) v[K + x] = v[tr.nodes[x].l] + v[tr.nodes[x].r];
        out[i + j * M] = v[2 * K - 2];
      }
  };
  const size_t threads = std::min<size_t>(M * N * K < (size_t{1} << 22) ? 1 : std::max(1u, std::thread::hardware_concurrency()), 8);
  if (threads <= 1) {
    rows_of(0, M);
    return;
  }
  std::vector<std::thread> pool;
  const size_t per = (M + threads - 1) / threads;
  for (size_t t = 0; t < threads; ++t)
    pool.emplace_back([&, t] { rows_of(std::min(M, t * per), std::min(M, (t + 1) * per)); });
  for (auto& th : pool) th.join();
}
}  // namespace recorded_detail

// P = op(A) x op(B) (column-major m x n) in the row's order, in f32 before the output's rounding; A and B hold values of the format (rounded already).
inline void recorded_product(const Model& md, const RecordedRow& row, Format f, bool ta, bool tb, int m, int n, int k, const float* A, int lda,
                             const float* B, int ldb, std::vector<float>& P) {
  using namespace recorded_detail;
  const size_t cnt = static_cast<size_t>(m) * static_cast<size_t>(n);
  switch (row.order) {
    case Order::Chain:
      product(md, f, ta, tb, m, n, k, A, lda, B, ldb, P, 0);
      return;
    case Order::Slices: {
      std::vector<float> part;
      for (int k0 = 0; k0 < k; k0 += row.a) {
        const int len = std::min<int>(row.a, k - k0);
        const float* As = ta ? A + k0 : A + static_cast<size_t>(k0) * static_cast<size_t>(lda);
        const float* Bs = tb ? B + static_cast<size_t>(k0) * static_cast<size_t>(ldb) : B + k0;
        product(md, f, ta, tb, m, n, len, As, lda, Bs, ldb, part, 0);
        if (row.partial16)
          for (auto& x : part) x = round16(f, x);
        if (k0 == 0) {
          P = part;
          continue;
        }
        for (size_t i = 0; i < cnt; ++i) P[i] = P[i] + part[i];
      }
      return;
    }
    case Order::Sliced: {
      const int warps = row.a, tile = row.b, per = tile / warps;
      std::vector<float> Ag, Bg, part;
      int ldag = 0, ldbg = 0;
      for (int w = 0; w < warps; ++w) {
        std::vector<int> ks;
        for (int p = 0; p < k; ++p)
          if ((p % tile) / per == w) ks.push_back(p);
        gather(ta, tb, m, n, ks, A, lda, B, ldb, Ag, ldag, Bg, ldbg);
        product(md, f, ta, tb, m, n, static_cast<int>(ks.size()), Ag.data(), ldag, Bg.data(), ldbg, part, 0);
        if (w == 0) {
          P = part;
          continue;
        }
        for (size_t i = 0; i < cnt; ++i) P[i] = P[i] + part[i];
      }
      return;
    }
    case Order::Tree:
      tree_product(*recorded_tree(row.a), ta, tb, m, n, A, lda, B, ldb, P);
      return;
  }
}

}  // namespace vgpu::gemmtc
