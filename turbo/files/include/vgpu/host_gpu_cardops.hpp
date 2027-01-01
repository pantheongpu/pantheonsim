// Host-GPU turbo mode, round 17 (docs/ergo-cardops.md): three more kinds of work for the card, on the memory patch 0029 lets it keep
// (vgpu/host_gpu_resident.hpp): the cuDNN shim's scaled-dot-product attention over a 16-bit key/value cache, the sums of a cuBLASLt product with 16-bit
// operands, and the MXFP4 decode kernel of docs/ergo-fp4.md, which a card without the E2M1 conversion cannot run as the program wrote it.
// What is here is the part with no driver in it, so that it is unit tested on any machine (tests/unit/test_turbo_cardops.cpp): what a shim asks for
// (CardOp), the bytes of device memory each kind reads, the scratch layout, the cost rules, and the rule by which a kernel of the program is taken for the
// MXFP4 kernel. src/runtime/host_gpu_cardops.inc (a part of host_gpu.cpp) is the only user besides the shims, which fill a CardOp.
#pragma once

#include <cstdint>
#include <cstring>
#include <vector>

namespace vgpu::hostgpu {

// ---- what a library shim asks the card for ---------------------------------------------------------------------------------------------------------------
// Addresses are the simulator's device addresses; `out` and `q` are host memory of the shim. Nothing in the simulator's memory is written by either kind.
struct CardOp {
  enum Kind : int { kSdpa = 1, kSums = 2 };
  int kind = 0;
  bool bf16 = false;   // the 16-bit type of the device operands: bfloat16, or half
  // kSdpa: out[B, Hq, Sq, Dv] (f32) = softmax(scale * Q K^T, over the keys each row keeps) V. Q is [B, Hq, Sq, D] floats on the host (the shim has read it); K is
  // [B, Hk, Skv, D] and V is [B, Hv, Skv, Dv] in device memory, a key's elements contiguous, with element strides ks/vs for the batch, the head and the key.
  // Keys [c0, c1) are the ones any row keeps; lo/hi (null: every row keeps all of [c0, c1)) give row i's first and last key.
  int64_t B = 0, Hq = 0, Sq = 0, D = 0, Hk = 0, Hv = 0, Skv = 0, Dv = 0, c0 = 0, c1 = 0;
  const int64_t* lo = nullptr;
  const int64_t* hi = nullptr;
  double scale = 1.0;
  bool host_exact = false;   // the host would compute it on its exact path (under patch 0026's size threshold), which is slower per score
  const float* q = nullptr;
  uint64_t k = 0, v = 0;
  int64_t ks[3] = {0, 0, 0}, vs[3] = {0, 0, 0};
  // kSums: out[i + j m] (f32) = sum over p of op(A)(i, p) op(B)(p, j); A and B column-major in device memory (ta/tb: the operand is stored transposed).
  bool ta = false, tb = false;
  int m = 0, n = 0, kk = 0;
  uint64_t a = 0, b = 0;
  int64_t lda = 0, ldb = 0;
  float* out = nullptr;
};

struct CardSpan {
  uint64_t addr = 0, bytes = 0;
};

// The bytes of K (or V) an attention operation reads: from key c0 of the first head of the first batch to the last element of key c1 - 1 of the last.
inline CardSpan sdpa_span(uint64_t base, int64_t B, int64_t H, int64_t dim, const int64_t s[3], int64_t c0, int64_t c1) {
  CardSpan r;
  if (B < 1 || H < 1 || dim < 1 || c1 <= c0 || c0 < 0 || s[0] < 0 || s[1] < 0 || s[2] < dim) return r;
  const uint64_t first = static_cast<uint64_t>(c0) * static_cast<uint64_t>(s[2]);
  const uint64_t last = static_cast<uint64_t>(B - 1) * static_cast<uint64_t>(s[0]) + static_cast<uint64_t>(H - 1) * static_cast<uint64_t>(s[1]) +
                        static_cast<uint64_t>(c1 - 1) * static_cast<uint64_t>(s[2]) + static_cast<uint64_t>(dim);
  r.addr = base + first * 2;
  r.bytes = (last - first) * 2;
  return r;
}

// Whether the card can be asked for an attention operation at all (shapes it was written for; every row keeps a key).
inline bool sdpa_shape_ok(const CardOp& o) {
  if (o.B < 1 || o.Hq < 1 || o.Sq < 1 || o.D < 1 || o.Dv < 1 || o.Hk < 1 || o.Hv < 1 || o.Skv < 1 || o.Hq % o.Hk || o.Hq % o.Hv) return false;
  if (o.c0 < 0 || o.c1 > o.Skv || o.c1 <= o.c0 || !o.q || !o.out || ((o.k | o.v) & 1)) return false;
  if (o.Skv > INT32_MAX || o.D > 65536 || o.Dv > 65536 || o.Hq > 65536 || o.Sq > (1 << 24) || o.B * o.Hq * o.Sq > (int64_t{1} << 31)) return false;
  if ((o.lo == nullptr) != (o.hi == nullptr)) return false;
  if (o.lo)
    for (int64_t i = 0; i < o.Sq; ++i)
      if (o.lo[i] > o.hi[i] || o.lo[i] < o.c0 || o.hi[i] >= o.c1) return false;
  return true;
}

// The card's scratch buffer for an attention operation: a 16-byte header (word 0: the kernel's "a result is not finite" flag), the result (rows x Dv floats),
// Q (rows x D floats), the rows' key ranges (2 ints a query position, when there are any), and the scores (rows x keys floats).
struct SdpaScratch {
  uint64_t rows = 0, out_off = 16, q_off = 0, rows_off = 0, p_off = 0, bytes = 0;
};
inline SdpaScratch sdpa_scratch(const CardOp& o) {
  SdpaScratch s;
  s.rows = static_cast<uint64_t>(o.B * o.Hq * o.Sq);
  s.q_off = s.out_off + s.rows * static_cast<uint64_t>(o.Dv) * 4;
  s.rows_off = s.q_off + s.rows * static_cast<uint64_t>(o.D) * 4;
  s.p_off = s.rows_off + (o.lo ? static_cast<uint64_t>(o.Sq) * 8 : 0);
  s.p_off = (s.p_off + 15) & ~uint64_t{15};
  s.bytes = s.p_off + s.rows * static_cast<uint64_t>(o.c1 - o.c0) * 4;
  return s;
}

// The bytes of A and of B a product reads, as vgpu/host_gpu_resident.hpp gemm_extents has them.
inline bool sums_spans(const CardOp& o, CardSpan* a, CardSpan* b) {
  if (o.m <= 0 || o.n <= 0 || o.kk <= 0 || !o.out || ((o.a | o.b) & 1)) return false;
  const int64_t a_rows = o.ta ? o.kk : o.m, a_cols = o.ta ? o.m : o.kk;
  const int64_t b_rows = o.tb ? o.n : o.kk, b_cols = o.tb ? o.kk : o.n;
  if (o.lda < a_rows || o.ldb < b_rows) return false;
  const auto bytes = [](int64_t ld, int64_t rows, int64_t cols) { return (static_cast<uint64_t>(ld) * static_cast<uint64_t>(cols - 1) + static_cast<uint64_t>(rows)) * 2; };
  *a = {o.a, bytes(o.lda, a_rows, a_cols)};
  *b = {o.b, bytes(o.ldb, b_rows, b_cols)};
  return true;
}

// ---- the cost rule ----------------------------------------------------------------------------------------------------------------------------------------
// One rule for the three kinds: the host's time is the work over the rate the host path was measured to do on the round-17 rig (EPYC 7R32, AVX2, 16 threads:
// docs/ergo-cardops.md section 5), the card's is a fixed cost per call, the bytes that move, and the work over the kernel's measured rate. Bytes the card has
// never held are charged at 1 / reuse (a key/value cache and weights are pushed once and read at every token). The card is asked when the host would take
// `margin` times longer.
struct OpCosts {
  double host_per_s = 0, card_per_s = 0;
  double card_fixed_s = 200e-6;
  double move_bytes_per_s = 4.0e9;
  double margin = 1.5;
  double reuse = 8;
  double min_work = 0;
};
// The work of a kind is counted in multiply-adds. Attention has two host rates: patch 0026's single-precision path, and the exact path a small operation takes.
inline OpCosts sdpa_costs() { return {1.2e10, 7.0e10, 250e-6, 4.0e9, 1.5, 8, 4.0e6}; }
inline constexpr double kSdpaHostExactPerS = 6.0e8;
inline OpCosts sums_costs() { return {4.0e8, 2.0e10, 200e-6, 4.0e9, 1.5, 8, 2097152.0}; }
inline OpCosts fp4_costs() { return {1.0e9, 2.0e10, 200e-6, 4.0e9, 1.5, 8, 2097152.0}; }
inline double sdpa_work(const CardOp& o) { return static_cast<double>(o.B * o.Hq * o.Sq) * static_cast<double>(o.c1 - o.c0) * static_cast<double>(o.D + o.Dv); }
inline bool op_pays(double work, uint64_t push_again, uint64_t push_first, uint64_t other_bytes, const OpCosts& c) {
  if (work < c.min_work || c.host_per_s <= 0 || c.card_per_s <= 0) return false;
  const double host = work / c.host_per_s;
  const double card = c.card_fixed_s + work / c.card_per_s +
                      (static_cast<double>(push_again) + static_cast<double>(push_first) / c.reuse + static_cast<double>(other_bytes)) / c.move_bytes_per_s;
  return host > c.margin * card;
}

// ---- the MXFP4 decode kernel ------------------------------------------------------------------------------------------------------------------------------
// The program's kernel (tools/bench/kernels/bench_fp4.cu mxfp4_gemv; scripts/r16/ergo_real.cu has the same one) is
//     void (const uint8_t* W, const uint8_t* S, const bf16* x, float* y, int N, int K)
// one warp per output row: W is [N, K / 2] packed E2M1 pairs, S is [N, K / 32] E8M0 scales, y[n] = sum over k of W[n][k] x[k] in f32 in the kernel's own order.
// Its SASS is for a card with the E2M1 conversion (sm_100 and later), so the host's card cannot be given it. What the card runs instead is the same source with
// the conversion as a table (tools/card-ops/host_gpu_ops.cu), and a kernel of the program is taken for that function only by what it is seen to compute:
//   1. it is a candidate when its code has the E2M1 unpack (the caller looks), its launch has these six arguments, a one-dimensional grid and block of whole
//      warps that cover N rows, K a multiple of 32, and W, x 16-byte aligned (fp4_launch);
//   2. while it is being learned the simulator runs every launch as it would, the card computes the same launch into its scratch buffer, and the two results
//      are compared byte for byte (Fp4Learn::judge);
//   3. after kFp4Proofs launches that agreed in every byte the kernel is trusted and its launches go to the card alone; one that differed anywhere is never
//      asked again.
// So the proof is by observation of this program's own launches, not of the code: it says the two functions agree on the inputs seen. docs/ergo-cardops.md
// section 3 says what that leaves open.
struct Fp4Launch {
  bool ok = false;
  uint64_t w = 0, s = 0, x = 0, y = 0;
  int32_t N = 0, K = 0;
  CardSpan in[3];   // W, S, x
  uint64_t y_bytes = 0;
  double work = 0;
};
inline Fp4Launch fp4_launch(const uint32_t grid[3], const uint32_t block[3], const std::vector<std::vector<uint8_t>>& args) {
  Fp4Launch f;
  if (args.size() != 6) return f;
  static const size_t want[6] = {8, 8, 8, 8, 4, 4};
  for (int i = 0; i < 6; ++i)
    if (args[static_cast<size_t>(i)].size() != want[i]) return f;
  std::memcpy(&f.w, args[0].data(), 8);
  std::memcpy(&f.s, args[1].data(), 8);
  std::memcpy(&f.x, args[2].data(), 8);
  std::memcpy(&f.y, args[3].data(), 8);
  std::memcpy(&f.N, args[4].data(), 4);
  std::memcpy(&f.K, args[5].data(), 4);
  if (grid[1] != 1 || grid[2] != 1 || block[1] != 1 || block[2] != 1 || block[0] < 32 || block[0] % 32 || block[0] > 1024 || grid[0] < 1) return f;
  if (f.N < 1 || f.K < 32 || f.K % 32) return f;
  if (static_cast<uint64_t>(grid[0]) * (block[0] / 32) < static_cast<uint64_t>(f.N)) return f;   // (rows the grid does not reach would keep y's old bytes)
  if (!f.w || !f.s || !f.x || !f.y || (f.w & 15) || (f.x & 15) || (f.y & 3) || ((static_cast<uint64_t>(f.K) >> 1) & 15)) return f;
  const uint64_t n = static_cast<uint64_t>(f.N), k = static_cast<uint64_t>(f.K);
  f.in[0] = {f.w, n * (k >> 1)};
  f.in[1] = {f.s, n * (k >> 5)};
  f.in[2] = {f.x, k * 2};
  f.y_bytes = n * 4;
  f.work = static_cast<double>(n) * static_cast<double>(k);
  // y must not lie over an input (the simulator's result would then depend on the order of the rows)
  for (const CardSpan& in : f.in)
    if (f.y < in.addr + in.bytes && in.addr < f.y + f.y_bytes) return f;
  f.ok = true;
  return f;
}

inline constexpr int kFp4Proofs = 2;
struct Fp4Learn {
  enum State : uint8_t { kLearning = 0, kTrusted = 1, kRejected = 2 };
  State state = kLearning;
  int agreed = 0;
  // The simulator's bytes of y after a launch against the card's for the same launch.
  State judge(const uint8_t* sim, const uint8_t* card, uint64_t bytes) {
    if (state != kLearning) return state;
    if (std::memcmp(sim, card, bytes) != 0) return state = kRejected;
    if (++agreed >= kFp4Proofs) state = kTrusted;
    return state;
  }
};

// An E2M1 value (sign, two exponent bits, one mantissa bit) as the card kernel's table has it; the unit test holds it to the format.
inline float fp4_e2m1(unsigned nib) {
  static const float t[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  const float v = t[nib & 7];
  return (nib & 8) ? -v : v;
}

}  // namespace vgpu::hostgpu
