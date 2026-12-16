// The tensor-core sum of a half-precision, bfloat16 or TF32 product, for the library shims that compute on the host.
//
// A card's tensor-core GEMM adds a chunk of products and the accumulator in one step, chunk after chunk down K (the architecture's
// rule: vgpu/exec/tc_ampere.hpp, docs/matrix-numerics.md). cuBLAS's kernels for these types walk K in order through that
// instruction, so the answer is a chain of chunks, and not the sequential f32 sum the host loops make. Which architectures:
//   * the profile must have a measured or inferred model (Ampere rule: compute capability 7.5, 8.x; the Hopper rule only for compute capability
//     9.0 and 12.0 and FP16/BF16, see Model::takes: an H100 PCIe prints the same bytes as the sm_120 card on every FP16 and BF16 line that cuBLAS does not
//     cut over K; its TF32 products are cut by cuBLAS and stay on the host sum);
//   * FP16 needs a tensor core (7.0 and up), bfloat16 and TF32 an Ampere one (8.0 and up): a Turing card does bf16 products in its
//     ordinary FP32 units (a Tesla T4's bf16 GEMM is the sequential sum, measured), and has no TF32 at all.
// The check against the cards that were run is nvidia/tests/e2e/cublas_tc_gemm.cu.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "host_parallel.hpp"
#include "vgpu/exec/tc_ampere.hpp"

extern "C" int vgpu_tensor_sum_v1(int device, unsigned* chunk, unsigned* chunk_tf32, int* cc);
// The same, and which cuBLAS split-K table the profile carries (numerics.cublas_splitk): 0 none, 1 t4, 2 a10g.
extern "C" int vgpu_tensor_sum_v2(int device, unsigned* chunk, unsigned* chunk_tf32, int* cc, int* splitk);

namespace vgpu::gemmtc {

enum class Format { F16, Bf16, Tf32 };

struct Model {
  int kind = 0;               // 0 sequential, 1 Ampere rule, 2 Hopper rule
  unsigned chunk = 0, chunk_tf32 = 0;
  int grid = 25;              // the rule's cut: 25 (Ampere), 26 (Hopper rule), see vgpu::TensorSumRule
  int cc = 0;                 // compute capability times ten
  int splitk = 0;             // 0 none, 1 t4, 2 a10g: the cuBLAS split-K table of the profile (cublas_splitk.hpp)
  // Is the product of these operands a tensor-core chain on this device (and so computed here, not by the host's loops)?
  bool takes(Format f) const {
    // sm_120 (RTX PRO 6000 Blackwell Server Edition, measured 2026-11-29): cuBLAS runs its Ampere-style cutlass_80_* mma.sync kernels there, whose FP16 and BF16
    // sums are the Hopper rule's chain of chunks of 16 (nvidia/tests/data/cublas_tc_gemm.rtx-pro-6000-server.txt). Its TF32 products are not that chain (K = 16 is
    // slices of 4, K = 32 and 64 slices of 32: cuBLAS cuts them, and no table of the cuts exists), so they stay on the host sum.
    // sm_90 (H100 PCIe, Lambda gpu_1x_h100_pcie, driver 570.148.08 with the CUDA 13.0.88 toolkit and cuBLAS through cuda-compat-13-0, 2026-12-04, each file run twice,
    // the same both times; nvidia/tests/data/cublas_tc_gemm.h100-pcie{,.sweep}.txt): its FP16 and BF16 lines are byte for byte the sm_120 card's, outside the six products
    // cuBLAS cuts over K, and so is the K sweep. TF32 differs from sm_120 on the cut products only and is left on the host sum, as there. The H100 SXM5 (Lambda gpu_1x_h100_sxm5, 2026-12-15; nvidia/tests/data/cublas_tc_gemm.h100{,.sweep}.txt) prints the same FP16 and BF16 bytes as the PCIe card. sm_100 (tcgen05) is not
    // measured and stays on the host sum.
    if (kind == 2) return (cc == 90 || cc == 120) && f != Format::Tf32;
    if (kind != 1) return false;
    return f == Format::F16 ? cc >= 70 : cc >= 80;
  }
};

// An operand read in place: a float array, or (Half16Src below) the raw 16-bit bytes of a half or bfloat16 matrix widened per element, so that
// the product need not first be given a float copy of a matrix. `src + i` and `src[i]` are the pointer forms; the floats are the same ones.
struct Half16Src {
  const uint8_t* raw;
  const float* table;   // half -> float, 65536 entries; null for bfloat16
  float operator[](size_t i) const {
    uint16_t u;
    std::memcpy(&u, raw + i * 2, 2);
    if (table) return table[u];
    const uint32_t w = static_cast<uint32_t>(u) << 16;   // bfloat16 -> float is the high half of the float (what __bfloat162float does, NaNs included)
    float f;
    std::memcpy(&f, &w, 4);
    return f;
  }
  Half16Src operator+(size_t i) const { return {raw + i * 2, table}; }
  Half16Src operator+(int i) const { return {raw + static_cast<int64_t>(i) * 2, table}; }
};

inline Model model_of(int device) {
  Model m;
  m.kind = vgpu_tensor_sum_v2(device, &m.chunk, &m.chunk_tf32, &m.cc, &m.splitk);
  m.grid = m.kind == 2 ? vgpu::exec::tc86::kHopperRule.grid : vgpu::exec::tc86::kAmpereRule.grid;
  return m;
}

// product() without slices: the tiles, for an output whose columns are the vector lanes (product() turns the product round first when its rows
// make better lanes).
template <class SA, class SB>
inline void product_tiles(const Model& md, Format f, bool ta, bool tb, int m, int n, int k, SA A, int lda, SB B, int ldb,
                          std::vector<float>& P) {
  using namespace vgpu::exec::tc86;
  const vgpu::TensorSumRule rule{"", md.chunk, md.chunk_tf32, md.grid};
  const int emin = f == Format::F16 ? kEminF16 : kEminWide;
  const size_t M = static_cast<size_t>(m), N = static_cast<size_t>(n), K = static_cast<size_t>(k);
  P.assign(M * N, 0.0f);
  if (!M || !N || !K) return;
  // Dense row-major operands: A is M x K, B is K x N, the layout mma() takes, padded with zeros to Kp, a multiple of 16, and B to Np columns, a
  // multiple of 8. The padding changes no output: a column of zeros in B makes only its own outputs, which are dropped; the zeros added to K meet
  // zeros (no infinity or NaN meets them) and so add zero products, which take no part in a chunk's largest frame position and add nothing,
  // and a chunk of nothing but zero products gives back its accumulator, which here is never -0 (a chain from +0 has no -0: a zero sum is +0),
  // a canonical NaN (as chunk_special makes them) or an infinity, unchanged. tests/unit/test_tc_hopper_fast.cpp holds every output to its own
  // chain of the true K.
  const size_t Kp = (K + 15) / 16 * 16, Np = (N + 7) / 8 * 8;
  std::vector<float> Ad(M * Kp, 0.0f), Bd(Kp * Np, 0.0f);
  // (in blocks of 32 x 32, so that a transposing copy reads and writes within a few pages at a time)
  const auto pack = [](float* dst, size_t ldd, size_t rows, size_t cols, auto&& get) {
    constexpr size_t BS = 32;
    for (size_t r0 = 0; r0 < rows; r0 += BS)
      for (size_t c0 = 0; c0 < cols; c0 += BS)
        for (size_t r = r0; r < std::min(rows, r0 + BS); ++r)
          for (size_t c = c0; c < std::min(cols, c0 + BS); ++c) dst[r * ldd + c] = get(r, c);
  };
  const size_t la = static_cast<size_t>(lda), lb = static_cast<size_t>(ldb);
  if (ta) pack(Ad.data(), Kp, M, K, [&](size_t i, size_t p) { return A[p + i * la]; });
  else pack(Ad.data(), Kp, M, K, [&](size_t i, size_t p) { return A[i + p * la]; });
  if (tb) pack(Bd.data(), Np, K, N, [&](size_t p, size_t j) { return B[j + p * lb]; });
  else pack(Bd.data(), Np, K, N, [&](size_t p, size_t j) { return B[p + j * lb]; });
  // Tiles of up to 32 rows and 32 columns (the largest the vector kernels take; their columns a multiple of 8, their lanes), K in blocks of 16, which
  // hold whole chunks (16 is a multiple of 8, 4 and 16), the accumulator carried from block to block. An output's chain is its own: it is the same
  // bits whatever tile it sits in, so the tile shape and the padding are only a matter of speed (the 16 x 8 tiles of the first form decoded every
  // operand four times as often, and an edge tile narrower than 8 columns, or a K block shorter than 16, went to the scalar form of the rule: with
  // the Hopper rule, MoE experts' token counts made those a large part of a prefill). Row bands go to threads (host_parallel.hpp: VGPU_THREADS and
  // the CPUs the process may use).
  constexpr size_t TM = 32, TN = 32, TK = 16;
  const size_t bands = (M + TM - 1) / TM;
  auto band = [&](size_t b) {
    const size_t i0 = b * TM, mi = std::min(TM, M - i0);
    float buf0[TM * TN], buf1[TM * TN];
    for (size_t j0 = 0; j0 < Np; j0 += TN) {
      const size_t nj = std::min(TN, Np - j0);
      float* acc = buf0;   // (the accumulator and the answer change places after each block: no copy)
      float* out = buf1;
      std::fill(acc, acc + TM * TN, 0.0f);
      for (size_t k0 = 0; k0 < Kp; k0 += TK) {
        mma(rule, f == Format::Tf32, static_cast<unsigned>(mi), static_cast<unsigned>(nj), static_cast<unsigned>(TK), emin, false, &Ad[i0 * Kp + k0], Kp,
            &Bd[k0 * Np + j0], Np, acc, TN, out, TN);
        std::swap(acc, out);
      }
      for (size_t i = 0; i < mi; ++i)
        for (size_t j = 0; j < nj && j0 + j < N; ++j) P[(i0 + i) + (j0 + j) * M] = acc[i * TN + j];
    }
  };
  const unsigned threads = vgpu::hostpar::plan(static_cast<uint64_t>(M) * N * K, static_cast<int64_t>(bands), uint64_t{1} << 22);
  vgpu::hostpar::parallel_for(threads, static_cast<int64_t>(bands), [&](int64_t b) { band(static_cast<size_t>(b)); });
}

// P = op(A) x op(B), column-major m x n (leading dimension m), the sum a tensor core makes with a zero accumulator. A and B hold
// values exactly representable in the format (inputs already rounded to it), column-major with leading dimensions lda and ldb.
// `slice` > 0 (and < k): cuBLAS cut the product over K into slices of that many products (cublas_splitk.hpp): each is a chain from a
// zero accumulator and the slice results are added one after the other in f32.
template <class SA, class SB>
inline void product(const Model& md, Format f, bool ta, bool tb, int m, int n, int k, SA A, int lda, SB B, int ldb,
                    std::vector<float>& P, int slice = 0) {
  using namespace vgpu::exec::tc86;
  if (slice > 0 && slice < k) {
    std::vector<float> part;
    for (int k0 = 0; k0 < k; k0 += slice) {
      const int len = std::min(slice, k - k0);
      const SA As = ta ? A + k0 : A + static_cast<size_t>(k0) * static_cast<size_t>(lda);
      const SB Bs = tb ? B + static_cast<size_t>(k0) * static_cast<size_t>(ldb) : B + k0;
      product(md, f, ta, tb, m, n, len, As, lda, Bs, ldb, part, 0);
      if (k0 == 0) { P = part; continue; }
      for (size_t i = 0; i < P.size(); ++i) P[i] = P[i] + part[i];
    }
    return;
  }
  // The columns of the output are the kernels' lanes (a multiple of 8, the rest padded with zeros, see product_tiles). A product with a few
  // columns and many rows (an MoE expert's tokens: m 512, n 5, k 4096) would be mostly padding, so it is made the other way round, P^T =
  // op(B)^T x op(A)^T, which is the same bits: the rule is symmetric in the two factors of a product (its frame position is ea + eb + 1, its
  // significand the product of theirs, an infinity or a NaN is the double product's), and each output's chain walks K in the same order.
  const auto waste = [](long x) { return (x + 7) / 8 * 8 - x; };
  if (waste(n) * static_cast<long>(m) > waste(m) * static_cast<long>(n)) {
    std::vector<float> Q;
    product_tiles(md, f, !tb, !ta, n, m, k, B, ldb, A, lda, Q);
    const size_t M = static_cast<size_t>(m), N = static_cast<size_t>(n);
    P.assign(M * N, 0.0f);
    for (size_t i = 0; i < M; ++i)
      for (size_t j = 0; j < N; ++j) P[i + j * M] = Q[j + i * N];
    return;
  }
  product_tiles(md, f, ta, tb, m, n, k, A, lda, B, ldb, P);
}

// A product kept apart from the compiler's contraction: the card's epilogue fuses some multiplies and adds and not others (below), so
// the unfused ones must not be fused by the host compiler either.
inline float rmul(float a, float b) {
  volatile float t = a * b;
  return t;
}

// R = alpha * (op(A) x op(B)) + beta * C as the card's kernel makes it, for a product of this model (`slice`: product()'s argument), in f32 before
// the output format's rounding. `Cold` is C as floats, column-major with leading dimension m, read only when beta != 0. What the card does
// (found by running the cases of nvidia/tests/e2e/cublas_tc_gemm.cu with other alpha and beta, which separate the fused from the unfused forms;
// powers of two for alpha and beta do not):
//   * one chain (no split):   fma(alpha, acc, beta * c)
//   * two slices, `serial2` (a row of the table that was measured to do so; the other two-slice rows are the sum form of the next line):    FP16 and BF16:  r = fma(beta, c, alpha * P0) (alpha * P0 for beta = 0), then r + alpha * P1
//                             TF32:           r = fma(alpha, P0, beta * c) (alpha * P0 for beta = 0), then fma(alpha, P1, r)
//   * the sum form (three slices or more, and two where serial2 is false):   fma(beta, c, alpha * (P0 + P1 + ...)), the slices summed in order first (alpha * sum for beta = 0)
template <class SA, class SB>
inline void product_epilogue(const Model& md, Format f, bool ta, bool tb, int m, int n, int k, SA A, int lda, SB B, int ldb,
                             int slice, bool serial2, float alpha, float beta, const float* Cold, std::vector<float>& R) {
  const size_t cnt = static_cast<size_t>(m) * static_cast<size_t>(n);
  const bool split = slice > 0 && slice < k;
  if (split && serial2 && (k + slice - 1) / slice == 2) {
    std::vector<float> p0, p1;
    product(md, f, ta, tb, m, n, slice, A, lda, B, ldb, p0, 0);
    const SA As = ta ? A + slice : A + static_cast<size_t>(slice) * static_cast<size_t>(lda);
    const SB Bs = tb ? B + static_cast<size_t>(slice) * static_cast<size_t>(ldb) : B + slice;
    product(md, f, ta, tb, m, n, k - slice, As, lda, Bs, ldb, p1, 0);
    R.resize(cnt);
    for (size_t i = 0; i < cnt; ++i) {
      float r;
      if (f == Format::Tf32) {
        r = beta == 0.0f ? rmul(alpha, p0[i]) : std::fma(alpha, p0[i], rmul(beta, Cold[i]));
        r = std::fma(alpha, p1[i], r);
      } else {
        r = beta == 0.0f ? rmul(alpha, p0[i]) : std::fma(beta, Cold[i], rmul(alpha, p0[i]));
        r = r + rmul(alpha, p1[i]);
      }
      R[i] = r;
    }
    return;
  }
  product(md, f, ta, tb, m, n, k, A, lda, B, ldb, R, slice);
  for (size_t i = 0; i < cnt; ++i) {
    const float acc = R[i];
    if (beta == 0.0f) R[i] = rmul(alpha, acc);
    else if (split) R[i] = std::fma(beta, Cold[i], rmul(alpha, acc));
    else R[i] = std::fma(alpha, acc, rmul(beta, Cold[i]));
  }
}

}  // namespace vgpu::gemmtc
