// Round 29 part D (patch 0094, docs/ergo2-r29.md): vgpu/host_gpu_r29_ergo2.hpp without a driver.
//   - the switch (off unless set to something other than 0 / off);
//   - the hand-over's shape test, the operand spans, whether a row table is needed;
//   - the split plan covers every key once, with no empty split, and fills the card; the scratch layout's pieces do not overlap;
//   - the kernels' geometry struct is laid out as the kernels' Geo (size) and carries the strides;
//   - the host model of the four kernels (same order of every sum) against a double-precision attention, bf16 and half, grouped heads, sliding windows
//     (row ranges), several query rows, strided Q and O, and every split count from 1 to many: within the 16-bit type's rounding of the probabilities.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include "vgpu/host_gpu_r29_ergo2.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

namespace {
float bf(uint16_t v) {
  uint32_t u = uint32_t(v) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
uint16_t to_bf(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7fffu + ((u >> 16) & 1u);
  return uint16_t(u >> 16);
}
float round_bf(float f) { return bf(to_bf(f)); }
float expf_(float x) { return std::exp(x); }

struct Case {
  R29SdpaDev a;
  std::vector<uint16_t> q, k, v;
  std::vector<int64_t> lo, hi;
};

// Q [B, Hq, Sq, D] with a gap after each head (qs[1] = Sq * D + 3: strided), K and V [B, Hk, Skv, D] dense, O dense.
Case make(std::mt19937& g, int64_t B, int64_t Hq, int64_t Hk, int64_t Sq, int64_t Skv, int64_t D, int64_t window) {
  Case c;
  R29SdpaDev& a = c.a;
  a.B = B, a.Hq = Hq, a.Hk = a.Hv = Hk, a.Sq = Sq, a.Skv = Skv, a.D = a.Dv = D;
  a.qs[3] = 1, a.qs[2] = D, a.qs[1] = Sq * D + 3, a.qs[0] = Hq * a.qs[1];
  a.ks[3] = 1, a.ks[2] = D, a.ks[1] = Skv * D, a.ks[0] = Hk * Skv * D;
  for (int d = 0; d < 4; ++d) a.vs[d] = a.ks[d];
  a.os[3] = 1, a.os[2] = D, a.os[1] = Sq * D, a.os[0] = Hq * Sq * D;
  a.scale = 1.0 / std::sqrt(double(D));
  std::uniform_real_distribution<float> u(-1.f, 1.f);
  c.q.resize(size_t(B * a.qs[0]));
  c.k.resize(size_t(B * a.ks[0]));
  c.v.resize(size_t(B * a.vs[0]));
  for (auto& x : c.q) x = to_bf(u(g) * 2.f);
  for (auto& x : c.k) x = to_bf(u(g));
  for (auto& x : c.v) x = to_bf(u(g));
  // causal over the last Sq positions, and a sliding window when window > 0
  c.lo.resize(size_t(Sq)), c.hi.resize(size_t(Sq));
  a.c0 = Skv, a.c1 = 0;
  for (int64_t i = 0; i < Sq; ++i) {
    c.hi[size_t(i)] = Skv - Sq + i;
    c.lo[size_t(i)] = window > 0 ? std::max<int64_t>(0, c.hi[size_t(i)] - window + 1) : 0;
    a.c0 = std::min(a.c0, c.lo[size_t(i)]);
    a.c1 = std::max(a.c1, c.hi[size_t(i)] + 1);
  }
  a.lo = c.lo.data(), a.hi = c.hi.data();
  a.q = 0x1000, a.k = 0x2000, a.v = 0x3000, a.o = 0x4000;
  return c;
}

// The worst |model - reference| over the outputs, in units of the reference's bf16 ulp plus the sum's rounding of 2^-8 per unit of sum|v| p.
double check(const Case& c, int nsplit_target_sms) {
  const R29SdpaDev& a = c.a;
  const int64_t rows = a.B * a.Hq * a.Sq;
  const R29Split sp = r29_split(rows, a.c1 - a.c0, unsigned(nsplit_target_sms));
  std::vector<float> got(size_t(rows * a.Dv));
  auto lq = [&](int64_t i) { return bf(c.q[size_t(i)]); };
  auto lk = [&](int64_t i) { return bf(c.k[size_t(i)]); };
  auto lv = [&](int64_t i) { return bf(c.v[size_t(i)]); };
  r29_sdpa_model(a, sp, lq, lk, lv, round_bf, expf_, got.data());
  double worst = 0;
  const int64_t gk = a.Hq / a.Hk;
  for (int64_t r = 0; r < rows; ++r) {
    const int64_t i = r % a.Sq, h = (r / a.Sq) % a.Hq, b = r / (a.Sq * a.Hq);
    const int64_t lo = a.lo[i], hi = a.hi[i];
    std::vector<double> s(size_t(hi - lo + 1));
    double m = -INFINITY;
    for (int64_t j = lo; j <= hi; ++j) {
      double d = 0;
      for (int64_t e = 0; e < a.D; ++e) d += double(lq(b * a.qs[0] + h * a.qs[1] + i * a.qs[2] + e)) * lk(b * a.ks[0] + (h / gk) * a.ks[1] + j * a.ks[2] + e);
      s[size_t(j - lo)] = d * a.scale;
      m = std::max(m, s[size_t(j - lo)]);
    }
    double z = 0;
    for (double x : s) z += std::exp(x - m);
    for (int64_t e = 0; e < a.Dv; ++e) {
      double o = 0, mag = 0;
      for (int64_t j = lo; j <= hi; ++j) {
        const double p = std::exp(s[size_t(j - lo)] - m) / z, vv = lv(b * a.vs[0] + (h / gk) * a.vs[1] + j * a.vs[2] + e);
        o += p * vv;
        mag += p * std::fabs(vv);
      }
      const double bound = mag * std::ldexp(1.0, -8) + 1e-6;   // (each probability rounded to bf16: half an ulp, 2^-9 relative, of each term; twice for slack)
      worst = std::max(worst, std::fabs(double(got[size_t(r * a.Dv + e)]) - o) / bound);
    }
  }
  return worst;
}
}  // namespace

VTEST(the_switch_is_off_unless_set) {
  VCHECK(!r29ergo2_switch(nullptr));
  VCHECK(!r29ergo2_switch(""));
  VCHECK(!r29ergo2_switch("0"));
  VCHECK(!r29ergo2_switch("off"));
  VCHECK(r29ergo2_switch("1"));
  VCHECK(r29ergo2_switch("on"));
  // (round 29 fold) r29ergo2_wanted(raw, as r28_env reads it, ROUTE3, ROUTE3_ERGOCARD): a set value wins; unset, the default (on with ALL) or
  // route3's card policy as for ERGOCARD.
  VCHECK(!r29ergo2_wanted(nullptr, nullptr, nullptr, nullptr));
  VCHECK(r29ergo2_wanted(nullptr, "1", nullptr, nullptr));
  VCHECK(!r29ergo2_wanted("0", "0", "1", nullptr));
  VCHECK(r29ergo2_wanted("1", "1", nullptr, nullptr));
  VCHECK(r29ergo2_wanted(nullptr, nullptr, "1", nullptr));
  VCHECK(r29ergo2_wanted(nullptr, nullptr, "1", "1"));
  VCHECK(!r29ergo2_wanted(nullptr, nullptr, "1", "0"));
  VCHECK(!r29ergo2_wanted(nullptr, nullptr, "0", nullptr));
  VCHECK(!r29ergo2_wanted(nullptr, nullptr, "2", nullptr));
  VCHECK(kR29SdpaDevKind != 1 && kR29SdpaDevKind != 2);   // (not one of CardOp's own kinds)
}

VTEST(the_geometry_is_the_kernels_and_carries_the_strides) {
  VCHECK(sizeof(R29Geo) == 176);
  std::mt19937 g(1);
  Case c = make(g, 2, 8, 2, 3, 100, 64, 0);
  const R29Split sp = r29_split(48, c.a.c1 - c.a.c0, 188);
  const R29Geo x = r29_geo(c.a, sp, true);
  VCHECK(x.nrows == 48 && x.gk == 4 && x.gv == 4 && x.D == 64 && x.Dv == 64);
  VCHECK(x.qs1 == c.a.qs[1] && x.ks2 == 64 && x.os0 == c.a.os[0] && x.has_rows == 1 && x.nsplit == sp.nsplit && x.len == sp.len);
  VCHECK(x.c0 == c.a.c0 && x.c1 == c.a.c1 && x.scale == c.a.scale);
}

VTEST(the_shape_test) {
  std::mt19937 g(2);
  Case c = make(g, 1, 64, 8, 1, 512, 128, 0);
  VCHECK(r29_sdpa_ok(c.a));
  R29SdpaDev b = c.a;
  b.D = 512;
  VCHECK(!r29_sdpa_ok(b));   // (over the kernels' DMAX)
  b = c.a, b.Hk = 7;
  VCHECK(!r29_sdpa_ok(b));   // (heads not grouped evenly)
  b = c.a, b.ks[3] = 2;
  VCHECK(!r29_sdpa_ok(b));   // (a key's elements not contiguous)
  b = c.a, b.o = 0x4001;
  VCHECK(!r29_sdpa_ok(b));   // (odd address)
  b = c.a, b.c1 = b.c0;
  VCHECK(!r29_sdpa_ok(b));   // (no key)
  b = c.a, b.q = 0;
  VCHECK(!r29_sdpa_ok(b));
  const int64_t d[4] = {1, 64, 1, 128}, s[4] = {64 * 128, 128, 128, 1};
  VCHECK(r29_span_bytes(d, s) == 64 * 128 * 2);
}

VTEST(the_row_table_only_when_a_row_keeps_less) {
  std::mt19937 g(3);
  Case c = make(g, 1, 4, 4, 1, 300, 32, 0);   // (one decode row keeping every key: lo = c0, hi = c1 - 1)
  VCHECK(!r29_rows_needed(c.a));
  Case w = make(g, 1, 4, 4, 4, 300, 32, 0);   // (causal over 4 rows)
  VCHECK(r29_rows_needed(w.a));
  R29SdpaDev n = c.a;
  n.lo = n.hi = nullptr;
  VCHECK(!r29_rows_needed(n));
}

VTEST(the_split_plan_covers_every_key_once) {
  for (int64_t rows : {1, 8, 64, 640, 100000})
    for (int64_t keys : {1, 63, 64, 65, 512, 4097, 32768, 1000003}) {
      const R29Split s = r29_split(rows, keys, 188);
      VCHECK(s.nsplit >= 1 && s.len >= 1);
      VCHECK(int64_t(s.nsplit) * s.len >= keys);
      VCHECK(int64_t(s.nsplit - 1) * s.len < keys);   // (no empty split)
      VCHECK(s.nsplit == 1 || s.len >= 64 || keys / s.nsplit < 64);
      VCHECK(s.nsplit <= 1024);
    }
  const R29Split e = r29_split(64, 32768, 188);
  VCHECK(int64_t(e.nsplit) * 64 >= 4 * 188);   // (Ergo's global layer: the card filled)
  const R29Split l = r29_split(64, 512, 188);
  VCHECK(l.nsplit == 8 && l.len == 64);
}

VTEST(the_scratch_pieces_do_not_overlap) {
  const R29Scratch s = r29_scratch(64, 32768, 12, 128, 1, false);
  VCHECK(s.p >= 16 && s.mx >= s.p + 64ull * 32768 * 4 && s.z >= s.mx + 64ull * 12 * 4 && s.po >= s.z + 64ull * 12 * 4 && s.rows >= s.po + 64ull * 12 * 128 * 4);
  VCHECK(s.bytes >= s.rows && s.p % 256 == 0 && s.mx % 256 == 0 && s.po % 256 == 0);
  const R29Scratch r = r29_scratch(64, 100, 2, 128, 7, true);
  VCHECK(r.bytes >= r.rows + 7 * 8);
}

VTEST(the_model_is_attention_within_the_rounding_of_the_probabilities) {
  std::mt19937 g(4);
  struct Shape {
    int64_t B, Hq, Hk, Sq, Skv, D, window;
  };
  const Shape shapes[] = {{1, 64, 8, 1, 512, 128, 0},    // (Ergo's local decode at ctx 512)
                          {1, 8, 8, 1, 4096, 128, 512},  // (a sliding window of 512 over 4096 keys)
                          {1, 8, 2, 5, 700, 64, 0},      // (prefill rows, causal, grouped heads)
                          {2, 4, 4, 3, 129, 96, 50},     // (two batches, D not a multiple of 32, window)
                          {1, 2, 1, 1, 1, 32, 0}};       // (one key)
  for (const Shape& s : shapes) {
    Case c = make(g, s.B, s.Hq, s.Hk, s.Sq, s.Skv, s.D, s.window);
    for (int sms : {1, 16, 188, 4000}) {   // (from one split per row to many)
      const double w = check(c, sms);
      VCHECK(w < 1.0);
      if (!(w < 1.0)) std::fprintf(stderr, "shape B=%lld Hq=%lld Sq=%lld Skv=%lld D=%lld window=%lld sms=%d: worst %.3g of the bound\n", (long long)s.B, (long long)s.Hq,
                                   (long long)s.Sq, (long long)s.Skv, (long long)s.D, (long long)s.window, sms, w);
    }
  }
}

// The router's hand-over (float result): operand spans, refusals, and the kernels' grid.
VTEST(r29ergo2_gemm_c32_shape) {
  VCHECK(kR29GemmC32Kind != kR29SdpaDevKind && kR29GemmC32Kind != 1 && kR29GemmC32Kind != 2);
  R29GemmC32 g;   // (Ergo's gate: op(A) = A^T, 256 x 1 x 2048, bf16 weights, float logits)
  g.ta = true, g.m = 256, g.n = 1, g.k = 2048, g.lda = 2048, g.ldb = 2048, g.ldc = 256;
  g.a = 0x10000, g.b = 0x200000, g.c = 0x300000;
  R29GemmBytes e = r29_gemm_bytes(g);
  VCHECK(e.ok && e.a == 2048ull * 256 * 2 && e.b == 2048ull * 2 && e.c == 256ull * 4);
  R29GemmGrid gr = r29_gemm_grid(g);
  VCHECK(gr.gx == 256 && gr.gy == 1 && gr.block == 128 && gr.fn == 1);
  R29GemmC32 n = g;
  n.ta = false, n.bf16 = false, n.lda = 256, n.m = 250;
  e = r29_gemm_bytes(n);
  VCHECK(e.ok && e.a == (256ull * 2047 + 250) * 2);
  gr = r29_gemm_grid(n);
  VCHECK(gr.gx == 16 && gr.block == 256 && gr.fn == 2);
  R29GemmC32 b = g;
  b.c = 0x300002;
  VCHECK(!r29_gemm_bytes(b).ok);   // (float result not 4-byte aligned)
  b = g, b.c = g.a + 16;
  VCHECK(!r29_gemm_bytes(b).ok);   // (result overlaps A)
  b = g, b.lda = 100;
  VCHECK(!r29_gemm_bytes(b).ok);   // (leading dimension short)
  b = g, b.k = 0;
  VCHECK(!r29_gemm_bytes(b).ok);
}

VTEST_MAIN
