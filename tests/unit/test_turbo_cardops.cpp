// Round 17 (docs/ergo-cardops.md): the rules of include/vgpu/host_gpu_cardops.hpp, which decide what the host GPU is asked for in turbo mode (attention, the
// sums of a 16-bit product, the MXFP4 decode kernel) and what it reads. No driver, no card: the kernels themselves are checked on a machine with a card by
// scripts/r17/cardops_check.sh.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "vgpu/host_gpu_cardops.hpp"
#include "vtest.hpp"

namespace {
#include "../../src/runtime/host_gpu_ops_ptx.inc"
}

using namespace vgpu::hostgpu;

namespace {
CardOp ergo_global(int64_t ctx) {   // a decode step of an Ergo global layer: 64 query heads on 8 key/value heads of 128
  static float q[64 * 128], out[64 * 128];
  CardOp o;
  o.kind = CardOp::kSdpa;
  o.B = 1, o.Hq = 64, o.Sq = 1, o.D = 128, o.Hk = 8, o.Hv = 8, o.Skv = ctx, o.Dv = 128, o.c0 = 0, o.c1 = ctx;
  o.q = q, o.out = out;
  o.k = 0x10000000, o.v = 0x20000000;
  o.ks[0] = o.vs[0] = 8 * ctx * 128, o.ks[1] = o.vs[1] = ctx * 128, o.ks[2] = o.vs[2] = 128;
  return o;
}
std::vector<std::vector<uint8_t>> fp4_args(uint64_t w, uint64_t s, uint64_t x, uint64_t y, int32_t n, int32_t k) {
  std::vector<std::vector<uint8_t>> a(6);
  const uint64_t p[4] = {w, s, x, y};
  for (int i = 0; i < 4; ++i) a[static_cast<size_t>(i)].assign(reinterpret_cast<const uint8_t*>(&p[i]), reinterpret_cast<const uint8_t*>(&p[i]) + 8);
  a[4].assign(reinterpret_cast<const uint8_t*>(&n), reinterpret_cast<const uint8_t*>(&n) + 4);
  a[5].assign(reinterpret_cast<const uint8_t*>(&k), reinterpret_cast<const uint8_t*>(&k) + 4);
  return a;
}
}  // namespace

VTEST(attention_spans_and_scratch) {
  CardOp o = ergo_global(4096);
  VCHECK(sdpa_shape_ok(o));
  CardSpan k = sdpa_span(o.k, o.B, o.Hk, o.D, o.ks, o.c0, o.c1);
  VCHECK(k.addr == o.k && k.bytes == 8ull * 4096 * 128 * 2);   // the whole cache of the 8 heads
  // A window: only keys [3584, 4096) of each head; the span runs from the first head's first kept key to the last head's last.
  o.c0 = 3584;
  k = sdpa_span(o.k, o.B, o.Hk, o.D, o.ks, o.c0, o.c1);
  VCHECK(k.addr == o.k + 3584ull * 128 * 2 && k.bytes == (7ull * 4096 * 128 + 512 * 128) * 2);
  VCHECK(sdpa_shape_ok(o));
  const SdpaScratch s = sdpa_scratch(o);
  VCHECK(s.rows == 64 && s.out_off == 16 && s.q_off == 16 + 64 * 128 * 4 && s.rows_off == s.q_off + 64 * 128 * 4 && s.p_off % 16 == 0 && s.p_off >= s.rows_off);
  VCHECK(s.bytes == s.p_off + 64ull * 512 * 4);
  // Row ranges: inside [c0, c1) and not empty, or the card is not asked.
  int64_t lo[1] = {3584}, hi[1] = {4095};
  o.lo = lo, o.hi = hi;
  VCHECK(sdpa_shape_ok(o) && sdpa_scratch(o).p_off >= sdpa_scratch(o).rows_off + 8);
  hi[0] = 4096;
  VCHECK(!sdpa_shape_ok(o));
  hi[0] = 3583;   // an empty row
  VCHECK(!sdpa_shape_ok(o));
  hi[0] = 4095;
  o.hi = nullptr;
  VCHECK(!sdpa_shape_ok(o));
  o.lo = nullptr;
  o.Hk = 7;   // the query heads are not a multiple
  VCHECK(!sdpa_shape_ok(o));
  o.Hk = 8;
  o.k |= 1;
  VCHECK(!sdpa_shape_ok(o));
  o.k &= ~1ull;
  o.ks[2] = 64;   // keys that overlap
  VCHECK(sdpa_span(o.k, o.B, o.Hk, o.D, o.ks, o.c0, o.c1).bytes == 0);
}

VTEST(attention_cost_rule) {
  const OpCosts c = sdpa_costs();
  CardOp g = ergo_global(32768);
  const uint64_t cache = 2 * 8ull * 32768 * 128 * 2, own = 64 * 128 * 8;
  VCHECK(op_pays(sdpa_work(g), 0, 0, own, c));          // the cache is on the card
  VCHECK(op_pays(sdpa_work(g), 0, cache, own, c));      // the first time: the push is an investment
  VCHECK(!op_pays(sdpa_work(g), cache, 0, own, c));     // a cache the simulator rewrites whole before every step
  VCHECK(op_pays(sdpa_work(g), 2 * 65536, 0, own, c));  // a step that appended one key (a chunk of K and one of V)
  // A local layer's step (512 keys) is under the host's fast path: it pays against the exact path's rate and not against the fast path's.
  CardOp l = ergo_global(4096);
  l.c0 = 3584;
  OpCosts exact = c;
  exact.host_per_s = kSdpaHostExactPerS;
  VCHECK(op_pays(sdpa_work(l), 0, 0, own, exact));
  // Tiny operations stay on the host whatever is on the card.
  CardOp t = ergo_global(64);
  VCHECK(!op_pays(sdpa_work(t), 0, 0, own, exact));
}

VTEST(product_sums_spans_and_rule) {
  CardOp o;
  o.kind = CardOp::kSums;
  static float out[4096 * 32];
  o.out = out;
  o.ta = true, o.m = 4096, o.n = 32, o.kk = 4096, o.a = 0x1000, o.lda = 4096, o.b = 0x9000000, o.ldb = 4096;
  CardSpan a, b;
  VCHECK(sums_spans(o, &a, &b) && a.bytes == 4096ull * 4096 * 2 && b.bytes == 4096ull * 32 * 2 && a.addr == o.a && b.addr == o.b);
  o.tb = true, o.ldb = 40;   // B stored [n, k]
  VCHECK(sums_spans(o, &a, &b) && b.bytes == (40ull * 4095 + 32) * 2);
  o.ldb = 16;
  VCHECK(!sums_spans(o, &a, &b));
  o.ldb = 40, o.a = 0x1001;
  VCHECK(!sums_spans(o, &a, &b));
  const OpCosts c = sums_costs();
  VCHECK(op_pays(4096.0 * 32 * 4096, 0, 32ull << 20, 2ull << 20, c));
  VCHECK(!op_pays(512.0 * 512, 0, 0, 2048, c));
}

VTEST(mxfp4_launch_shape) {
  const uint32_t grid[3] = {1024, 1, 1}, block[3] = {128, 1, 1};
  const uint64_t W = 0x40000000, S = 0x50000000, X = 0x60000000, Y = 0x70000000;
  Fp4Launch f = fp4_launch(grid, block, fp4_args(W, S, X, Y, 4096, 8192));
  VCHECK(f.ok && f.N == 4096 && f.K == 8192);
  VCHECK(f.in[0].addr == W && f.in[0].bytes == 4096ull * 4096 && f.in[1].addr == S && f.in[1].bytes == 4096ull * 256 && f.in[2].addr == X && f.in[2].bytes == 8192 * 2 && f.y_bytes == 4096 * 4);
  VCHECK(f.work == 4096.0 * 8192.0);
  VCHECK(!fp4_launch(grid, block, fp4_args(W, S, X, Y, 4097, 8192)).ok);     // the grid does not reach every row
  VCHECK(!fp4_launch(grid, block, fp4_args(W, S, X, Y, 4096, 8200)).ok);     // K is not whole blocks of 32
  VCHECK(!fp4_launch(grid, block, fp4_args(W + 8, S, X, Y, 4096, 8192)).ok); // 16-byte loads of W
  VCHECK(!fp4_launch(grid, block, fp4_args(W, S, X + 2, Y, 4096, 8192)).ok);
  VCHECK(!fp4_launch(grid, block, fp4_args(W, S, X, X + 64, 4096, 8192)).ok); // y over x
  VCHECK(!fp4_launch(grid, block, fp4_args(W, S, X, 0, 4096, 8192)).ok);
  VCHECK(!fp4_launch(grid, block, fp4_args(W, S, X, Y, 0, 8192)).ok);
  const uint32_t grid2[3] = {1024, 2, 1}, block2[3] = {100, 1, 1};
  VCHECK(!fp4_launch(grid2, block, fp4_args(W, S, X, Y, 4096, 8192)).ok);
  VCHECK(!fp4_launch(grid, block2, fp4_args(W, S, X, Y, 4096, 8192)).ok);
  auto five = fp4_args(W, S, X, Y, 4096, 8192);
  five.pop_back();
  VCHECK(!fp4_launch(grid, block, five).ok);
  auto wide = fp4_args(W, S, X, Y, 4096, 8192);
  wide[4].resize(8);   // a 64-bit N is another kernel
  VCHECK(!fp4_launch(grid, block, wide).ok);
}

VTEST(mxfp4_trust_is_earned_and_lost_for_good) {
  const uint8_t a[8] = {1, 2, 3, 4, 5, 6, 7, 8}, b[8] = {1, 2, 3, 4, 5, 6, 7, 9};
  Fp4Learn l;
  VCHECK(l.state == Fp4Learn::kLearning);
  for (int i = 1; i < kFp4Proofs; ++i) VCHECK(l.judge(a, a, 8) == Fp4Learn::kLearning);
  VCHECK(l.judge(a, a, 8) == Fp4Learn::kTrusted);
  VCHECK(l.judge(a, b, 8) == Fp4Learn::kTrusted);   // (a trusted kernel is not judged again: nothing is compared after that)
  Fp4Learn r;
  VCHECK(r.judge(a, a, 8) == Fp4Learn::kLearning);
  VCHECK(r.judge(a, b, 8) == Fp4Learn::kRejected);   // one byte
  for (int i = 0; i < 4; ++i) VCHECK(r.judge(a, a, 8) == Fp4Learn::kRejected);
}

VTEST(e2m1_table_is_the_format) {
  for (unsigned nib = 0; nib < 16; ++nib) {
    const unsigned e = (nib >> 1) & 3, m = nib & 1;
    const double mag = e == 0 ? 0.5 * m : (1.0 + 0.5 * m) * std::ldexp(1.0, static_cast<int>(e) - 1);   // E2M1: bias 1, one subnormal
    const float want = static_cast<float>((nib & 8) ? -mag : mag);
    const float got = fp4_e2m1(nib);
    VCHECK(std::memcmp(&want, &got, 4) == 0);   // (the sign of a zero included)
  }
}

VTEST(shipped_kernels_have_every_entry_the_runtime_looks_up) {
  const std::string ptx(kCardOpsPtx);
  for (const char* name : {"vgpu_card_sdpa_f16", "vgpu_card_sdpa_bf16", "vgpu_card_sums_t_f16", "vgpu_card_sums_t_bf16", "vgpu_card_sums_n_f16", "vgpu_card_sums_n_bf16", "vgpu_card_fp4_gemv"})
    VCHECK(ptx.find(std::string(".visible .entry ") + name + "(") != std::string::npos);
  VCHECK(ptx.find(".target sm_75") != std::string::npos);
  VCHECK(ptx.find("e2m1") == std::string::npos);   // nothing a card before Blackwell cannot compile
}

VTEST_MAIN
