// Host-GPU turbo mode, round 29 part D (patch 0094, docs/ergo2-r29.md): VGPU_HOST_GPU_ERGO2, the rest of real Ergo's gap on the card.
//
// With ERGOCARD (0086) and the card-first admission (VGPU_HOST_GPU_ALL=1 or the router's card policy) every launch of real Ergo runs on the card, and the
// decode step was still 2.7x native at ctx 512 and 3.7x at ctx 32768 (docs/ergocard-r28.md). Per stage of ergo_real's layer, the gap was the router's
// product and the attention (docs/ergo2-r29.md section 1). The attention is the cuDNN shim's: patch 0034 ran it in its own card kernel (one block per query
// row, the softmax and the sums in double, Q sent up and the result brought down through the host and written back into the simulator's memory), 7 ms for
// a global layer at ctx 32768 against 0.6 ms for the card's cuDNN.
//
// With the switch on, while the card-first admission is on and the card holds memory, the shim hands the attention over with its device operands
// (R29SdpaDev): Q, K and V are read where the program keeps them and the result O is written there by four kernels of this patch (split-K, float,
// tools/card-ergo2/host_gpu_r29_ergo2.cu), queued on the card as a launch of the program's is, with the memory the card holds left there. Nothing comes back
// to the host. The card's bits: a fixed order of every sum (the same inputs give the same bits on every run), the probabilities rounded to the 16-bit type
// as patch 0034's kernel and the host paths round them. Off, or without the admission, the shim does what it did.
//
// No driver in this file (tests/unit/test_turbo_r29_ergo2.cpp runs it): the switch, the hand-over, the split plan and the scratch layout.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "vgpu/host_gpu_r28_defaults.hpp"   // (round 29 fold)

namespace vgpu::hostgpu {

// VGPU_HOST_GPU_ERGO2: unset or "0" off (round 29 rule: a new switch is off until the fold), anything else on.
inline bool r29ergo2_switch(const char* v) { return v && *v && !(v[0] == '0' && !v[1]) && std::strcmp(v, "off") != 0; }

// (round 29 fold, docs/fold-r29.md) Whether the shims hand over and the runtime takes: the switch as r28_env reads it (unset: on while
// VGPU_HOST_GPU_ALL is on, host_gpu_r28_defaults.hpp), or, unset, implied by route3's card policy as ERGOCARD is (VGPU_HOST_GPU_ROUTE3=1 and
// VGPU_HOST_GPU_ROUTE3_ERGOCARD not "0"); the runtime still takes it only while the card-first admission is on and the card holds memory (all_held).
// A set ERGO2 is the value. `raw` is VGPU_HOST_GPU_ERGO2 as set, `dflt` as r28_env reads it.
inline bool r29ergo2_wanted(const char* raw, const char* dflt, const char* route3, const char* route3_ergocard) {
  if (raw) return r29ergo2_switch(raw);
  if (r29ergo2_switch(dflt)) return true;
  return route3 && route3[0] == '1' && !route3[1] && !(route3_ergocard && route3_ergocard[0] == '0' && !route3_ergocard[1]);
}
inline bool r29ergo2_asked() {
  static const bool on = r29ergo2_wanted(std::getenv("VGPU_HOST_GPU_ERGO2"), r28_env("VGPU_HOST_GPU_ERGO2"), r28_env("VGPU_HOST_GPU_ROUTE3"),
                                         std::getenv("VGPU_HOST_GPU_ROUTE3_ERGOCARD"));   // (round 30 fold: route3 as r28_env reads it, on by default)
  return on;
}

// The kind the shim gives CardOp::kind for this hand-over (CardOp's own kinds are 1 and 2); CardOp::out then points at an R29SdpaDev, not at floats.
inline constexpr int kR29SdpaDevKind = 29;

// Attention with device operands. out[B, Hq, Sq, Dv] = softmax(scale * Q K^T over the keys row i keeps) V. Every operand is 16-bit (bf16 or half), a device
// address with element strides for (batch, head, position, element); K and V a key's elements contiguous (ks[3] = vs[3] = 1 is required by the shim's own
// test). Keys [c0, c1) are those any row keeps; lo/hi (null: every row keeps all of [c0, c1)) give row i's first and last key.
struct R29SdpaDev {
  bool bf16 = true;
  int64_t B = 0, Hq = 0, Sq = 0, D = 0, Hk = 0, Hv = 0, Skv = 0, Dv = 0, c0 = 0, c1 = 0;
  const int64_t* lo = nullptr;
  const int64_t* hi = nullptr;
  double scale = 1.0;
  uint64_t q = 0, k = 0, v = 0, o = 0;
  int64_t qs[4] = {0, 0, 0, 0}, ks[4] = {0, 0, 0, 0}, vs[4] = {0, 0, 0, 0}, os[4] = {0, 0, 0, 0};
};

// The kind for the router's product: CardOp::out then points at an R29GemmC32. A cublasGemmEx with 16-bit operands (both of one type) and a float result,
// C = alpha op(A) op(B) + beta C, column-major: patch 0060's held product takes only a 16-bit result, so the shim's CPU path ran it and brought its operator
// back from the card (Ergo's router GEMV: 4 MiB a layer).
inline constexpr int kR29GemmC32Kind = 30;
struct R29GemmC32 {
  bool ta = false, tb = false, bf16 = true;
  int m = 0, n = 0, k = 0;
  int64_t lda = 0, ldb = 0, ldc = 0;
  float alpha = 1, beta = 0;
  uint64_t a = 0, b = 0, c = 0;
};
struct R29GemmBytes {
  uint64_t a = 0, b = 0, c = 0;
  bool ok = false;
};
// The bytes of each operand from its first element to its last (16-bit A and B, float C); ok false for a shape or alignment the kernels do not take.
inline R29GemmBytes r29_gemm_bytes(const R29GemmC32& g) {
  R29GemmBytes e;
  if (g.m <= 0 || g.n <= 0 || g.k <= 0) return e;
  const int64_t a_rows = g.ta ? g.k : g.m, a_cols = g.ta ? g.m : g.k;
  const int64_t b_rows = g.tb ? g.n : g.k, b_cols = g.tb ? g.k : g.n;
  if (g.lda < a_rows || g.ldb < b_rows || g.ldc < g.m) return e;
  const auto bytes = [](int64_t ld, int64_t rows, int64_t cols, uint64_t es) { return (static_cast<uint64_t>(ld) * static_cast<uint64_t>(cols - 1) + static_cast<uint64_t>(rows)) * es; };
  e.a = bytes(g.lda, a_rows, a_cols, 2);
  e.b = bytes(g.ldb, b_rows, b_cols, 2);
  e.c = bytes(g.ldc, g.m, g.n, 4);
  e.ok = !((g.a | g.b) & 1) && !(g.c & 3) && !(g.c < g.a + e.a && g.a < g.c + e.c) && !(g.c < g.b + e.b && g.b < g.c + e.c);
  return e;
}
// The kernels' grid and block (patch 0060's shapes): op(A) = A^T one block of 128 per row of C and 8 columns; else 16 rows and 8 columns a block of 256.
struct R29GemmGrid {
  unsigned gx = 0, gy = 0, block = 0;
  int fn = 0;   // t_f16, t_bf16, n_f16, n_bf16
};
inline R29GemmGrid r29_gemm_grid(const R29GemmC32& g) {
  R29GemmGrid r;
  r.gy = static_cast<unsigned>((g.n + 7) / 8);
  r.gx = g.ta ? static_cast<unsigned>(g.m) : static_cast<unsigned>((g.m + 15) / 16);
  r.block = g.ta ? 128 : 256;
  r.fn = (g.ta ? 0 : 2) + (g.bf16 ? 1 : 0);
  return r;
}

// The kernels' geometry (the same members in the same order as `Geo` in tools/card-ergo2/host_gpu_r29_ergo2.cu: passed by value as one parameter).
struct R29Geo {
  long long nrows;
  int Hq, Sq, D, Dv, gk, gv;
  long long qs0, qs1, qs2, qs3, ks0, ks1, ks2, vs0, vs1, vs2, os0, os1, os2, os3;
  int c0, c1, has_rows, nsplit, len;
  double scale;
};
static_assert(sizeof(R29Geo) == 176, "R29Geo must match the kernels' Geo");

inline constexpr int64_t kR29MaxDim = 256;   // the kernels' DMAX
inline constexpr int kR29Threads = 128;      // their block

// Whether the kernels take the operation (shapes and strides; the runtime checks the allocations).
inline bool r29_sdpa_ok(const R29SdpaDev& a) {
  if (a.B < 1 || a.Hq < 1 || a.Sq < 1 || a.D < 1 || a.Dv < 1 || a.Hk < 1 || a.Hv < 1 || a.Skv < 1) return false;
  if (a.D > kR29MaxDim || a.Dv > kR29MaxDim || a.Hq % a.Hk || a.Hq % a.Hv) return false;
  if (a.c0 < 0 || a.c1 > a.Skv || a.c1 <= a.c0 || a.c1 > INT32_MAX) return false;
  if (!a.q || !a.k || !a.v || !a.o || ((a.q | a.k | a.v | a.o) & 1)) return false;
  for (int d = 0; d < 4; ++d)
    if (a.qs[d] < 0 || a.ks[d] < 0 || a.vs[d] < 0 || a.os[d] < 0) return false;
  if (a.ks[3] != 1 || a.vs[3] != 1 || a.ks[2] < a.D || a.vs[2] < a.Dv) return false;
  const double rows = static_cast<double>(a.B) * a.Hq * a.Sq;
  if (rows > 1e8) return false;
  return true;
}

// The bytes from an operand's first element to its last (strides in elements, 16-bit elements).
inline uint64_t r29_span_bytes(const int64_t dims[4], const int64_t s[4]) {
  uint64_t last = 0;
  for (int d = 0; d < 4; ++d) last += static_cast<uint64_t>(dims[d] - 1) * static_cast<uint64_t>(s[d]);
  return (last + 1) * 2;
}

// How the keys of a row are split: enough blocks to fill the card (4 per SM) and no split shorter than 64 keys.
struct R29Split {
  int nsplit = 1, len = 1;
};
inline R29Split r29_split(int64_t rows, int64_t keys, unsigned sms) {
  R29Split s;
  if (rows < 1 || keys < 1) return s;
  const int64_t want = std::max<int64_t>(1, (4 * static_cast<int64_t>(sms ? sms : 80) + rows - 1) / rows);
  const int64_t most = std::max<int64_t>(1, keys / 64);
  const int64_t n = std::min<int64_t>({want, most, 1024});
  s.len = static_cast<int>((keys + n - 1) / n);
  s.nsplit = static_cast<int>((keys + s.len - 1) / s.len);   // (no empty split at the end)
  return s;
}

// The scratch buffer: [0, 16) unused, then P (rows x keys floats), MX and Z (rows x nsplit floats each), PO (rows x nsplit x Dv floats), the row table
// (Sq x 2 int32, only with lo/hi). Offsets 256-byte aligned.
struct R29Scratch {
  uint64_t p = 0, mx = 0, z = 0, po = 0, rows = 0, bytes = 0;
};
inline R29Scratch r29_scratch(int64_t rows, int64_t keys, int nsplit, int64_t Dv, int64_t Sq, bool has_rows) {
  const auto up = [](uint64_t x) { return (x + 255) & ~uint64_t{255}; };
  R29Scratch s;
  s.p = 256;
  s.mx = up(s.p + static_cast<uint64_t>(rows) * static_cast<uint64_t>(keys) * 4);
  s.z = up(s.mx + static_cast<uint64_t>(rows) * static_cast<uint64_t>(nsplit) * 4);
  s.po = up(s.z + static_cast<uint64_t>(rows) * static_cast<uint64_t>(nsplit) * 4);
  s.rows = up(s.po + static_cast<uint64_t>(rows) * static_cast<uint64_t>(nsplit) * static_cast<uint64_t>(Dv) * 4);
  s.bytes = up(s.rows + (has_rows ? static_cast<uint64_t>(Sq) * 8 : 0));
  return s;
}

// The kernels' geometry for an operation (r29_sdpa_ok true).
inline R29Geo r29_geo(const R29SdpaDev& a, const R29Split& sp, bool has_rows) {
  R29Geo g{};
  g.nrows = static_cast<long long>(a.B * a.Hq * a.Sq);
  g.Hq = static_cast<int>(a.Hq), g.Sq = static_cast<int>(a.Sq), g.D = static_cast<int>(a.D), g.Dv = static_cast<int>(a.Dv);
  g.gk = static_cast<int>(a.Hq / a.Hk), g.gv = static_cast<int>(a.Hq / a.Hv);
  g.qs0 = a.qs[0], g.qs1 = a.qs[1], g.qs2 = a.qs[2], g.qs3 = a.qs[3];
  g.ks0 = a.ks[0], g.ks1 = a.ks[1], g.ks2 = a.ks[2];
  g.vs0 = a.vs[0], g.vs1 = a.vs[1], g.vs2 = a.vs[2];
  g.os0 = a.os[0], g.os1 = a.os[1], g.os2 = a.os[2], g.os3 = a.os[3];
  g.c0 = static_cast<int>(a.c0), g.c1 = static_cast<int>(a.c1), g.has_rows = has_rows ? 1 : 0, g.nsplit = sp.nsplit, g.len = sp.len;
  g.scale = a.scale;
  return g;
}

// Whether lo/hi say anything: some row keeps less than [c0, c1).
inline bool r29_rows_needed(const R29SdpaDev& a) {
  if (!a.lo || !a.hi) return false;
  for (int64_t i = 0; i < a.Sq; ++i)
    if (a.lo[i] != a.c0 || a.hi[i] != a.c1 - 1) return true;
  return false;
}

// A host model of the four kernels (float, the same order of every sum), for the unit test: out[row * Dv + e] as floats before the 16-bit rounding.
// load(addr_index) reads a 16-bit element as float; round_io rounds a float to the 16-bit type.
template <class LQ, class LK, class LV, class Round>
inline void r29_sdpa_model(const R29SdpaDev& a, const R29Split& sp, LQ load_q, LK load_k, LV load_v, Round round_io, float (*expf_)(float), float* out) {
  const int64_t rows = a.B * a.Hq * a.Sq, keys = a.c1 - a.c0;
  const int64_t gk = a.Hq / a.Hk, gv = a.Hq / a.Hv;
  for (int64_t r = 0; r < rows; ++r) {
    const int64_t i = r % a.Sq, h = (r / a.Sq) % a.Hq, b = r / (a.Sq * a.Hq);
    const int64_t rlo = a.lo ? a.lo[i] : a.c0, rhi = a.hi ? a.hi[i] : a.c1 - 1;
    float* P = new float[keys];
    float* MX = new float[sp.nsplit];
    float* Z = new float[sp.nsplit];
    for (int s = 0; s < sp.nsplit; ++s) {
      const int64_t lo = std::max<int64_t>(rlo, a.c0 + int64_t{s} * sp.len), hi = std::min<int64_t>(rhi, std::min<int64_t>(a.c1, a.c0 + int64_t{s + 1} * sp.len) - 1);
      float wmax[kR29Threads / 32];
      for (float& w : wmax) w = -__builtin_inff();
      for (int w = 0; w < kR29Threads / 32; ++w)
        for (int64_t j = lo + w; j <= hi; j += kR29Threads / 32) {
          float lane[32] = {};
          for (int l = 0; l < 32; ++l)
            for (int64_t e = l; e < a.D; e += 32) lane[l] = std::fma(load_q(b * a.qs[0] + h * a.qs[1] + i * a.qs[2] + e * a.qs[3]), load_k(b * a.ks[0] + (h / gk) * a.ks[1] + j * a.ks[2] + e), lane[l]);
          for (int o = 16; o > 0; o >>= 1) {
            float nx[32];
            for (int l = 0; l < 32; ++l) nx[l] = lane[l] + lane[l ^ o];
            std::memcpy(lane, nx, sizeof lane);
          }
          const float sc = static_cast<float>(static_cast<double>(lane[0]) * a.scale);
          P[j - a.c0] = sc;
          wmax[w] = std::max(wmax[w], sc);
        }
      float m = -__builtin_inff();
      for (float w : wmax) m = std::max(m, w);
      MX[s] = m;
    }
    float m = -__builtin_inff();
    for (int s = 0; s < sp.nsplit; ++s) m = std::max(m, MX[s]);
    for (int s = 0; s < sp.nsplit; ++s) {
      const int64_t lo = std::max<int64_t>(rlo, a.c0 + int64_t{s} * sp.len), hi = std::min<int64_t>(rhi, std::min<int64_t>(a.c1, a.c0 + int64_t{s + 1} * sp.len) - 1);
      float part[kR29Threads] = {};
      if (m != -__builtin_inff())
        for (int t = 0; t < kR29Threads; ++t)
          for (int64_t j = lo + t; j <= hi; j += kR29Threads) part[t] += expf_(P[j - a.c0] - m);
      for (int o = kR29Threads / 2; o > 0; o >>= 1)
        for (int t = 0; t < o; ++t) part[t] += part[t + o];
      Z[s] = part[0];
    }
    double zr = 0;
    for (int s = 0; s < sp.nsplit; ++s) zr += Z[s];
    const float zf = static_cast<float>(zr);
    for (int64_t e = 0; e < a.Dv; ++e) {
      double acc_all = 0;
      for (int s = 0; s < sp.nsplit; ++s) {
        const int64_t lo = std::max<int64_t>(rlo, a.c0 + int64_t{s} * sp.len), hi = std::min<int64_t>(rhi, std::min<int64_t>(a.c1, a.c0 + int64_t{s + 1} * sp.len) - 1);
        float acc = 0;
        for (int64_t j = lo; j <= hi; ++j) {
          const float pj = m == -__builtin_inff() ? 0.0f : round_io(expf_(P[j - a.c0] - m) / zf);
          acc = std::fma(pj, load_v(b * a.vs[0] + (h / gv) * a.vs[1] + j * a.vs[2] + e), acc);
        }
        acc_all += acc;
      }
      out[r * a.Dv + e] = static_cast<float>(acc_all);
    }
    delete[] P;
    delete[] MX;
    delete[] Z;
  }
}

}  // namespace vgpu::hostgpu
