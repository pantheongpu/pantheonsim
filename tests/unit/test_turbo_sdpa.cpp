// CPU turbo, attention over 16-bit operands (include/vgpu/simd/turbo_sdpa.hpp, patch 0026, docs/ergo-gattn.md).
//
// 1. Every dispatch target the host can run (avx2, avx512; one the host lacks is reported as skipped, not passed) gives the bits of the scalar
//    definition in the header, kernel by kernel (widen, dots, mix: every tail of the head dimension, both formats, zeros of both signs) and for
//    whole operations.
// 2. A whole operation does not depend on how the work is cut: the thread count, the chunk of K and V copied at a time, the threads' order.
// 3. Against the exact path's arithmetic (a double chain for each score, rounded to float; the same softmax; the probability rounded to the I/O
//    type through float; a double chain for the product with V), every output element is within a quarter of what the exact path's own
//    rounding of the probabilities can move it: sum_j p(i, j) |v(j, e)| times 2^-13 for half (2^-10 for bfloat16; the float scores move a
//    probability across a rounding boundary of the I/O type now and then, which is the whole difference that is not far smaller), and the
//    statistics within 1e-5. Decode (one query row, grouped heads), a
//    prefill chunk with a causal mask, a sliding window that starts off a block boundary, a row that keeps nothing, bfloat16, head dimensions
//    that are not a multiple of 16.
// 4. An operand that is not finite (Q, K, V; a V value under a masked key too), a failing copy, or a host without AVX2/FMA/F16C: attention()
//    returns false, so the shim runs the exact path.
// 5. Round 25 (docs/ergo-prefill-r25.md): the packed kernels (kt_pack + dots_rows, mix_rows) give the definition's dots and mix bit for bit
//    (every tail of the head dimension, of the block and of the groups of rows); whole operations through them, through the softmax's four-row
//    pieces (keys past one chunk, rows whose maximum is 0 or not finite) and through the cut of the product with V by tiles of rows (forced
//    with block_cut_bytes 0) give the definition's bits however cut (item 2); the eight-lane exp (turbo_vexp.hpp) gives std::exp's bits on
//    its self-check's arguments, on random ones and on every special value.
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "vgpu/simd/fp16.hpp"
#include "vgpu/simd/turbo.hpp"
#include "vgpu/simd/turbo_sdpa.hpp"
#include "vgpu/simd/turbo_vexp.hpp"
#include "vtest.hpp"

using namespace vgpu;
namespace ts = vgpu::turbo_sdpa;
using ts::Fmt;

namespace {

struct Target {
  const char* name;
  simd::turbo::Caps caps;
  bool runnable;
};

std::vector<Target> targets() {
  const simd::turbo::Caps& hw = simd::turbo::detect_hardware();
  const bool base = hw.avx2 && hw.fma && hw.f16c;
  const simd::turbo::CpuLevel level = simd::turbo::cpu_level_of(hw);
  return {{"avx2", simd::turbo::limit(hw, simd::turbo::CpuLevel::Avx2), base},
          {"avx512", simd::turbo::limit(hw, simd::turbo::CpuLevel::Avx512), base && level >= simd::turbo::CpuLevel::Avx512}};
}

uint16_t enc(Fmt f, float v) { return f == Fmt::Bf16 ? simd::f32_to_bf16_bits(v) : simd::f32_to_f16_bits(v); }
float dec(Fmt f, uint16_t h) { return f == Fmt::Bf16 ? simd::bf16_to_f32(h) : simd::f16_to_f32(h); }
bool same_bits(const float* a, const float* b, size_t n) { return std::memcmp(a, b, n * sizeof(float)) == 0; }
bool same_bits(const std::vector<double>& a, const std::vector<double>& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0;
}

// One operation's data and masks.
struct Problem {
  ts::Shape s;
  std::vector<uint16_t> q, k, v;   // [B, Hq, Sq, D], [B, Hk, Skv, D], [B, Hv, Skv, Dv]
  std::vector<int64_t> lo, hi;
  std::vector<float> qf;
  bool fail_copy = false;

  void fill(std::mt19937& rng) {
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    q.resize(size_t(s.B * s.Hq * s.Sq * s.D)), k.resize(size_t(s.B * s.Hk * s.Skv * s.D)), v.resize(size_t(s.B * s.Hv * s.Skv * s.Dv));
    for (auto& x : q) x = enc(s.fmt, u(rng) * 1.5f);
    for (auto& x : k) x = enc(s.fmt, u(rng) * 1.5f);
    for (auto& x : v) x = enc(s.fmt, u(rng) * 3.0f);
    widen_q();
  }
  void widen_q() {
    qf.resize(q.size());
    for (size_t i = 0; i < q.size(); ++i) qf[i] = dec(s.fmt, q[i]);
  }
  void masks(bool causal, int64_t window) {   // bottom-right alignment: row i is position Skv - Sq + i
    lo.assign(size_t(s.Sq), 0), hi.assign(size_t(s.Sq), s.Skv - 1);
    int64_t c0 = s.Skv, c1 = 0;
    for (int64_t i = 0; i < s.Sq; ++i) {
      const int64_t pos = s.Skv - s.Sq + i;
      if (causal) hi[size_t(i)] = pos;
      if (window > 0) lo[size_t(i)] = std::max<int64_t>(0, pos - window + 1);
      c0 = std::min(c0, lo[size_t(i)]), c1 = std::max(c1, hi[size_t(i)] + 1);
    }
    s.c0 = c0, s.c1 = c1, s.lo = lo.data(), s.hi = hi.data();
  }
};

using Par = std::function<void(int64_t, uint64_t, const std::function<void(int64_t)>&)>;
const Par serial = [](int64_t items, uint64_t, const std::function<void(int64_t)>& f) {
  for (int64_t i = 0; i < items; ++i) f(i);
};
// `n` threads taking the pieces from the last to the first (an order the serial run never uses).
Par threaded(unsigned n) {
  return [n](int64_t items, uint64_t, const std::function<void(int64_t)>& f) {
    std::atomic<int64_t> next{items - 1};
    auto work = [&] {
      for (;;) {
        const int64_t i = next.fetch_sub(1);
        if (i < 0) break;
        f(i);
      }
    };
    std::vector<std::thread> pool;
    for (unsigned t = 1; t < n; ++t) pool.emplace_back(work);
    work();
    for (auto& t : pool) t.join();
  };
}

bool run(const Problem& p, const ts::Shape& s, const Par& par, ts::Result* r, const simd::turbo::Caps& caps, const ts::Fns* force = nullptr) {
  auto copy = [&](const std::vector<uint16_t>& src, int64_t heads, int64_t d) {
    return [&p, &src, heads, d, &s](uint16_t* dst, int64_t b, int64_t h, int64_t key0, int64_t n) {
      if (p.fail_copy && key0 > s.c0) return false;
      std::memcpy(dst, src.data() + ((b * heads + h) * s.Skv + key0) * d, size_t(n * d) * 2);
      return true;
    };
  };
  return ts::attention(s, p.qf.data(), copy(p.k, s.Hk, s.D), copy(p.v, s.Hv, s.Dv), par, r, caps, force);
}

// The exact path's arithmetic (nvidia/src/cudnn_backend.cpp, run_sdpa), and per output element the sum of |p v|.
struct Exact {
  std::vector<double> out, mag, stats;
};
Exact exact(const Problem& p) {
  const ts::Shape& s = p.s;
  const int64_t rows = s.B * s.Hq * s.Sq;
  Exact x;
  x.out.assign(size_t(rows * s.Dv), 0.0), x.mag.assign(size_t(rows * s.Dv), 0.0), x.stats.assign(size_t(rows), 0.0);
  std::vector<double> sc(static_cast<size_t>(s.Skv));
  for (int64_t b = 0; b < s.B; ++b)
    for (int64_t h = 0; h < s.Hq; ++h)
      for (int64_t i = 0; i < s.Sq; ++i) {
        const int64_t row = (b * s.Hq + h) * s.Sq + i, hk = h / (s.Hq / s.Hk), hv = h / (s.Hq / s.Hv);
        const int64_t a = s.lo ? s.lo[i] : s.c0, e = s.lo ? s.hi[i] + 1 : s.c1;
        double m = -INFINITY, z = 0.0;
        for (int64_t j = a; j < e; ++j) {
          double acc = 0.0;
          for (int64_t d = 0; d < s.D; ++d)
            acc = acc + double(dec(s.fmt, p.q[size_t(row * s.D + d)])) * double(dec(s.fmt, p.k[size_t(((b * s.Hk + hk) * s.Skv + j) * s.D + d)]));
          sc[size_t(j)] = static_cast<float>(acc * s.scale);
          m = std::max(m, sc[size_t(j)]);
        }
        if (m != -INFINITY) {
          for (int64_t j = a; j < e; ++j) z += sc[size_t(j)] = std::exp(sc[size_t(j)] - m);
          for (int64_t j = a; j < e; ++j) {
            const double pr = ts::detail::p_io(s.fmt, sc[size_t(j)] / z);
            for (int64_t d = 0; d < s.Dv; ++d) {
              const double vv = dec(s.fmt, p.v[size_t(((b * s.Hv + hv) * s.Skv + j) * s.Dv + d)]);
              x.out[size_t(row * s.Dv + d)] += pr * vv;
              x.mag[size_t(row * s.Dv + d)] += pr * std::fabs(vv);
            }
          }
        }
        x.stats[size_t(row)] = m + std::log(z);
      }
  return x;
}

Problem make(Fmt f, int64_t B, int64_t Hq, int64_t Hk, int64_t Sq, int64_t Skv, int64_t D, int64_t Dv, std::mt19937& rng) {
  Problem p;
  p.s.fmt = f, p.s.B = B, p.s.Hq = Hq, p.s.Hk = Hk, p.s.Hv = Hk, p.s.Sq = Sq, p.s.Skv = Skv, p.s.D = D, p.s.Dv = Dv;
  p.s.scale = 1.0 / std::sqrt(double(D)), p.s.c0 = 0, p.s.c1 = Skv;
  p.fill(rng);
  return p;
}

struct Named {
  std::string name;
  Problem p;
  bool cut_only = false;   // (scores that overflow: item 2 only, the exact path's bound means nothing there)
};
std::vector<Named> problems(std::mt19937& rng) {
  std::vector<Named> v;
  v.push_back({"decode 16q/4kv 1500 keys d64", make(Fmt::F16, 1, 16, 4, 1, 1500, 64, 64, rng)});
  v.push_back({"decode 8q/1kv 700 keys d128 bf16", make(Fmt::Bf16, 1, 8, 1, 1, 700, 128, 128, rng)});
  v.push_back({"decode d40 dv24 (tails), 2 batches", make(Fmt::F16, 2, 4, 2, 1, 600, 40, 24, rng)});
  v.push_back({"prefill 20 rows causal", make(Fmt::F16, 1, 4, 2, 20, 800, 32, 32, rng)});
  v.back().p.masks(true, 0);
  v.push_back({"prefill 9 rows window 300 (band starts off a block)", make(Fmt::F16, 1, 6, 3, 9, 1100, 48, 80, rng)});
  v.back().p.masks(true, 300);
  v.push_back({"decode window 77 bf16 d17", make(Fmt::Bf16, 1, 4, 4, 1, 530, 17, 17, rng)});
  v.back().p.masks(true, 77);
  // round 25: enough rows to a key head for the packed scores (Gk * Sq >= 64), more than a tile of rows (kRowTile) to a value head, rows of
  // zeros (every score +0: the maximum taken one element at a time)
  {
    Problem p = make(Fmt::F16, 1, 8, 2, 40, 700, 64, 64, rng);
    p.masks(true, 0);
    for (int64_t row : {3, 4, 41, 150})
      for (int64_t d = 0; d < 64; ++d) p.q[size_t(row * 64 + d)] = enc(Fmt::F16, (row & 1) ? -0.0f : 0.0f);
    p.widen_q();
    v.push_back({"prefill 40 rows 8q/2kv causal d64 (packed, two row tiles, zero rows)", std::move(p)});
  }
  v.push_back({"prefill 70 rows bf16 2300 keys window 2100 d128 (softmax past a chunk of keys)", make(Fmt::Bf16, 1, 2, 1, 70, 2300, 128, 128, rng)});
  v.back().p.masks(true, 2100);
  {   // scores that overflow to infinities and NaN (finite operands): the vector maximum refuses them, the exp hands them to std::exp
    Problem p = make(Fmt::Bf16, 1, 2, 1, 64, 300, 32, 32, rng);
    p.masks(true, 0);
    for (int64_t d = 0; d < 32; ++d) {
      p.q[size_t(5 * 32 + d)] = enc(Fmt::Bf16, 1e30f);
      p.q[size_t(70 * 32 + d)] = enc(Fmt::Bf16, (d & 1) ? 1e30f : -1e30f);
    }
    for (int64_t j = 0; j < 11; ++j)
      for (int64_t d = 0; d < 32; ++d) p.k[size_t(j * 32 + d)] = enc(Fmt::Bf16, j % 3 ? 1e30f : -1e30f);
    p.widen_q();
    v.push_back({"prefill 64 rows bf16 with overflowing scores", std::move(p), true});
  }
  {   // a row that keeps nothing (lo > hi) among rows that do
    Problem p = make(Fmt::F16, 1, 2, 1, 3, 400, 32, 32, rng);
    p.masks(true, 0);
    p.lo[1] = 1, p.hi[1] = 0;
    v.push_back({"prefill with an empty row", std::move(p)});
  }
  return v;
}

}  // namespace

VTEST(turbo_sdpa_kernels_match_the_definition) {
  std::mt19937 rng(11);
  std::uniform_real_distribution<float> u(-2.f, 2.f);
  for (const Target& t : targets()) {
    if (!t.runnable) {
      std::printf("  skipped: target %s (not on this host)\n", t.name);
      continue;
    }
    size_t n = 0;
    for (Fmt f : {Fmt::F16, Fmt::Bf16}) {
      const ts::Fns* fn = ts::pick(f, t.caps);
      const ts::Fns* ref = ts::reference(f);
      VCHECK(fn != nullptr);
      VCHECK(std::string(fn->name) == t.name);
      for (int64_t d : {1, 7, 15, 16, 17, 31, 32, 33, 48, 64, 100, 127, 128, 129, 200, 256}) {
        const int64_t dp = ts::padded(d);
        for (int64_t nk : {1, 3, 64, 256}) {
          for (int zeros = 0; zeros < 2; ++zeros) {
            std::vector<uint16_t> raw(size_t(nk * d));
            for (auto& x : raw) x = enc(f, zeros && (rng() & 1) ? -0.0f : u(rng));
            std::vector<float> a(size_t(nk * dp), 7.f), b(size_t(nk * dp), 7.f), q(size_t(dp), 0.f);
            VCHECK(ts::detail::widen_block(*fn, raw.data(), nk, d, dp, a.data()));
            VCHECK(ts::detail::widen_block(*ref, raw.data(), nk, d, dp, b.data()));
            VCHECK(same_bits(a.data(), b.data(), a.size()));
            for (int64_t e = 0; e < d; ++e) q[size_t(e)] = dec(f, enc(f, zeros ? 0.0f : u(rng)));
            std::vector<float> o1(size_t(nk), 3.f), o2(size_t(nk), 4.f);
            fn->dots(q.data(), a.data(), dp, nk, o1.data());
            ref->dots(q.data(), a.data(), dp, nk, o2.data());
            VCHECK(same_bits(o1.data(), o2.data(), o1.size()));
            std::vector<float> p(static_cast<size_t>(nk)), m1(size_t(dp), 0.f), m2(size_t(dp), 0.f);
            for (auto& x : p) x = ts::detail::p_io(f, std::fabs(u(rng)) / double(nk));
            fn->mix(p.data(), a.data(), dp, nk, m1.data());
            ref->mix(p.data(), a.data(), dp, nk, m2.data());
            VCHECK(same_bits(m1.data(), m2.data(), m1.size()));
            // the probabilities: quotients on and around the rounding boundaries of the I/O type (ties, the subnormal halves, 0 and 1)
            std::vector<double> ex(size_t(nk) + 9);
            for (size_t j = 0; j < ex.size(); ++j) {
              const double base = std::ldexp(1.0 + double(rng() % 4096) / 2048.0, -int(rng() % 30));
              ex[j] = j % 3 == 0 ? base : j % 3 == 1 ? std::nextafter(base, 0.0) : std::fabs(double(u(rng))) * std::ldexp(1.0, -int(rng() % 40));
            }
            ex[0] = 0.0, ex[1] = 1.0;
            for (double z : {1.0, 1.5, 3.0, double(nk)}) {
              std::vector<float> p1(ex.size(), 5.f), p2(ex.size(), 6.f);
              fn->probs(ex.data(), z, int64_t(ex.size()), p1.data());
              ref->probs(ex.data(), z, int64_t(ex.size()), p2.data());
              VCHECK(same_bits(p1.data(), p2.data(), p1.size()));
            }
            // a non-finite element anywhere is reported (the first, the last, one in a tail)
            for (size_t at : {size_t(0), raw.size() - 1, raw.size() / 2}) {
              std::vector<uint16_t> r2 = raw;
              r2[at] = f == Fmt::F16 ? 0x7C00 : 0xFF80;
              VCHECK(!ts::detail::widen_block(*fn, r2.data(), nk, d, dp, b.data()));
              r2[at] = f == Fmt::F16 ? 0xFE01 : 0x7FC1;
              VCHECK(!ts::detail::widen_block(*fn, r2.data(), nk, d, dp, b.data()));
            }
            ++n;
          }
        }
      }
    }
    std::printf("  %s: %zu kernel cases, the definition's bits\n", t.name, n);
    // round 25: the packed kernels, where the table has them (AVX-512)
    size_t np = 0;
    for (Fmt f : {Fmt::F16, Fmt::Bf16}) {
      const ts::Fns* fn = ts::pick(f, t.caps);
      const ts::Fns* ref = ts::reference(f);
      if (!fn->kt_pack) continue;
      VCHECK(fn->dots_rows && fn->mix_rows);
      for (int64_t d : {1, 16, 17, 33, 64, 100, 128, 129, 256}) {
        const int64_t dp = ts::padded(d);
        for (int64_t nk : {1, 3, 16, 17, 64, 129, 200, 256}) {
          std::vector<float> kb(size_t(nk * dp), 0.f), kt(size_t((nk + 15) / 16 * 16 * dp), 9.f);
          for (int64_t j = 0; j < nk; ++j)
            for (int64_t e = 0; e < d; ++e) kb[size_t(j * dp + e)] = dec(f, enc(f, (rng() % 7 == 0) ? -0.0f : u(rng)));
          fn->kt_pack(kb.data(), dp, nk, kt.data());
          for (int64_t rows : {1, 2, 3, 4, 5, 7, 33, 37}) {
            std::vector<float> q(size_t(rows * dp), 0.f), o(size_t(rows * nk), 5.f), want(o.size()), tmp(static_cast<size_t>(nk));
            for (int64_t r = 0; r < rows; ++r)
              for (int64_t e = 0; e < d; ++e) q[size_t(r * dp + e)] = dec(f, enc(f, r == 2 ? 0.0f : u(rng)));
            std::vector<const float*> qp(static_cast<size_t>(rows));
            std::vector<float*> op(static_cast<size_t>(rows));
            for (int64_t r = 0; r < rows; ++r) qp[size_t(r)] = q.data() + r * dp, op[size_t(r)] = o.data() + r * nk;
            const double scale = 1.0 / std::sqrt(double(d)) * (rows & 1 ? 1.0 : 3.7);
            fn->dots_rows(qp.data(), op.data(), rows, kt.data(), dp, nk, scale);
            for (int64_t r = 0; r < rows; ++r) {
              ref->dots(q.data() + r * dp, kb.data(), dp, nk, tmp.data());
              for (int64_t j = 0; j < nk; ++j) want[size_t(r * nk + j)] = static_cast<float>(static_cast<double>(tmp[size_t(j)]) * scale);
            }
            VCHECK(same_bits(o.data(), want.data(), o.size()));
            ++np;
          }
          for (int rows : {1, 2, 5, 11, 12, 13, 25}) {
            std::vector<float> p(size_t(rows * nk)), acc(size_t(rows * dp), 8.f), want(acc.size(), 0.f);
            for (auto& x : p) x = ts::detail::p_io(f, std::fabs(u(rng)) / double(nk));
            if (nk > 3) p[2] = 0.0f;
            std::vector<const float*> pp(static_cast<size_t>(rows));
            std::vector<float*> ap(static_cast<size_t>(rows));
            for (int r = 0; r < rows; ++r) pp[size_t(r)] = p.data() + r * nk, ap[size_t(r)] = acc.data() + r * dp;
            fn->mix_rows(pp.data(), rows, kb.data(), dp, nk, ap.data());
            for (int r = 0; r < rows; ++r) ref->mix(p.data() + r * nk, kb.data(), dp, nk, want.data() + r * dp);
            VCHECK(same_bits(acc.data(), want.data(), acc.size()));
            ++np;
          }
        }
      }
    }
    if (np) std::printf("  %s: %zu packed-kernel cases (round 25), the definition's bits\n", t.name, np);
  }
}

VTEST(turbo_sdpa_vexp_is_std_exp) {
  const simd::turbo::Caps hw = simd::turbo::detect_hardware();
  const turbo_vexp::ExpMinusFn fn = turbo_vexp::pick(hw);
  if (fn == &turbo_vexp::exp_minus_scalar) {
    std::printf("  skipped: the eight-lane exp is off on this host (no AVX-512F/DQ + FMA, or its self-check against std::exp failed)\n");
    return;
  }
  // the self-check's arguments as x - m with m = 0 (x as a float: those that are floats), random scores against random maxima, and the
  // special values; n not a multiple of 8 (the tail)
  std::vector<double> args;
  turbo_vexp::detail::check_args(&args);
  std::vector<float> xs;
  for (double a : args)
    if (static_cast<double>(static_cast<float>(a)) == a) xs.push_back(static_cast<float>(a));
  std::mt19937 rng(41);
  std::uniform_real_distribution<float> u(-80.f, 0.f);
  for (int i = 0; i < 200000; ++i) xs.push_back(u(rng));
  const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
  for (float x : {0.0f, -0.0f, inf, -inf, nan, -nan, std::numeric_limits<float>::denorm_min(), 1e-30f, -1e-30f, 700.f, -700.f, -745.2f, -746.f,
                  709.78f, 710.f, std::numeric_limits<float>::max(), -std::numeric_limits<float>::max(), 3.0f})
    xs.push_back(x);
  size_t n = 0;
  for (double m : {0.0, 3.5, -2.25, 1e-20, 50.0, double(inf), -double(inf)}) {
    for (size_t len : {xs.size(), size_t(13), size_t(1)}) {
      std::vector<double> got(len, 7.0), want(len);
      fn(xs.data() + (xs.size() - len), m, int64_t(len), got.data());
      for (size_t j = 0; j < len; ++j) want[j] = std::exp(static_cast<double>(xs[xs.size() - len + j]) - m);
      VCHECK(std::memcmp(got.data(), want.data(), len * sizeof(double)) == 0);
      n += len;
    }
  }
  std::printf("  %zu arguments, std::exp's bits\n", n);
}

VTEST(turbo_sdpa_operation_same_bits_however_cut) {
  std::mt19937 rng(23);
  const simd::turbo::Caps hw = simd::turbo::detect_hardware();
  size_t n = 0;
  for (Named& c : problems(rng)) {
    ts::Result base;
    VCHECK(run(c.p, c.p.s, serial, &base, hw, ts::reference(c.p.s.fmt)));   // the scalar definition, one thread, one chunk
    for (const Target& t : targets()) {
      if (!t.runnable) continue;
      for (unsigned width : {1u, 3u, 8u})
        for (int64_t chunk : {int64_t{1} << 10, int64_t{200} << 10, int64_t{16} << 20})
          for (int anywhere : {0, 1, 2}) {   // round 23 (patch 0052): copies on any thread, the product with V cut by block of keys;
                                              // 2 (round 25): the same with no room for the block cut, so by tiles of rows
            ts::Shape s = c.p.s;
            s.width = width, s.chunk_bytes = chunk, s.copy_anywhere = anywhere > 0;
            if (anywhere == 2) s.block_cut_bytes = 0;
            ts::Result r;
            VCHECK(run(c.p, s, width == 1 ? serial : threaded(width), &r, t.caps));
            if (!(same_bits(r.out, base.out) && same_bits(r.stats, base.stats) && same_bits(r.max, base.max) && same_bits(r.sum, base.sum)))
              throw vtest::Failure(c.name + ": " + t.name + " width " + std::to_string(width) + " chunk " + std::to_string(chunk) +
                                   (anywhere ? anywhere == 2 ? " copy_anywhere by row tiles" : " copy_anywhere" : "") + " differs from the definition");
            ++n;
          }
    }
  }
  std::printf("  %zu runs (targets x threads x chunk sizes x where copies run x how V is cut), the definition's bits in each\n", n);
}

VTEST(turbo_sdpa_operation_within_the_bound_of_the_exact_path) {
  std::mt19937 rng(23);
  const simd::turbo::Caps hw = simd::turbo::detect_hardware();
  if (!ts::pick(Fmt::F16, hw)) {
    std::printf("  skipped: no AVX2/FMA/F16C on this host\n");
    return;
  }
  for (Named& c : problems(rng)) {
    if (c.cut_only) continue;
    ts::Result r;
    VCHECK(run(c.p, c.p.s, threaded(4), &r, hw));
    const Exact x = exact(c.p);
    double worst = 0.0;
    size_t differ = 0;
    for (size_t i = 0; i < x.out.size(); ++i) {
      const double bound = x.mag[i] * (c.p.s.fmt == Fmt::F16 ? 1.0 / 8192.0 : 1.0 / 1024.0) + 1e-30;
      const double err = std::fabs(r.out[i] - x.out[i]);
      if (!(err <= bound))
        throw vtest::Failure(c.name + ": element " + std::to_string(i) + " got " + std::to_string(r.out[i]) + " want " + std::to_string(x.out[i]));
      worst = std::max(worst, err / bound);
      differ += r.out[i] != x.out[i];
    }
    for (size_t i = 0; i < x.stats.size(); ++i) {
      if (std::isinf(x.stats[i])) {
        if (!(r.stats[i] == x.stats[i])) throw vtest::Failure(c.name + ": statistics of an empty row");
        for (int64_t d = 0; d < c.p.s.Dv; ++d) VCHECK(r.out[i * size_t(c.p.s.Dv) + size_t(d)] == 0.0);
        continue;
      }
      if (!(std::fabs(r.stats[i] - x.stats[i]) <= 1e-5)) throw vtest::Failure(c.name + ": statistics row " + std::to_string(i));
    }
    std::printf("  %-52s worst error %.3f of the bound, %zu of %zu doubles differ before the output rounding\n", c.name.c_str(), worst, differ, x.out.size());
  }
}

VTEST(turbo_sdpa_refuses_what_it_must_not_compute) {
  std::mt19937 rng(5);
  const simd::turbo::Caps hw = simd::turbo::detect_hardware();
  ts::Result r;
  {   // no AVX2/FMA/F16C: no functions
    simd::turbo::Caps none{};
    VCHECK(ts::pick(Fmt::F16, none) == nullptr && ts::pick(Fmt::Bf16, none) == nullptr);
    Problem p = make(Fmt::F16, 1, 2, 1, 1, 300, 16, 16, rng);
    VCHECK(!run(p, p.s, serial, &r, none));
  }
  if (!ts::pick(Fmt::F16, hw)) return;
  for (Fmt f : {Fmt::F16, Fmt::Bf16}) {
    const uint16_t inf = f == Fmt::F16 ? 0x7C00 : 0x7F80, nan = f == Fmt::F16 ? 0x7E00 : 0x7FC0;
    for (uint16_t special : {inf, nan, uint16_t(inf | 0x8000)}) {
      Problem base = make(f, 1, 4, 2, 2, 900, 24, 40, rng);
      base.masks(true, 100);   // keys 0 .. 797 are kept by no row
      VCHECK(run(base, base.s, serial, &r, hw));
      Problem p = base;
      p.q[5] = special, p.widen_q();
      VCHECK(!run(p, p.s, serial, &r, hw));
      p = base, p.k[size_t((1 * 900 + 850) * 24 + 3)] = special;
      VCHECK(!run(p, p.s, threaded(3), &r, hw));
      p = base, p.v[size_t((0 * 900 + 899) * 40 + 39)] = special;
      VCHECK(!run(p, p.s, threaded(3), &r, hw));
      // under a key that is read but that this row masks (the exact path skips its zero probability; here the operation is handed back)
      p = base, p.v[size_t((0 * 900 + 899) * 40 + 0)] = special;
      VCHECK(!run(p, p.s, serial, &r, hw));
      // under a key no row keeps: never read, the operation runs and gives the same bits
      p = base, p.v[size_t((1 * 900 + 10) * 40 + 7)] = special, p.k[size_t((0 * 900 + 20) * 24 + 1)] = special;
      ts::Result r2;
      VCHECK(run(base, base.s, serial, &r, hw) && run(p, p.s, serial, &r2, hw) && same_bits(r.out, r2.out));
    }
  }
  {   // a failing copy
    Problem p = make(Fmt::F16, 1, 2, 1, 1, 5000, 16, 16, rng);
    p.fail_copy = true;
    ts::Shape s = p.s;
    s.chunk_bytes = 4096;
    VCHECK(!run(p, s, serial, &r, hw));
    s.copy_anywhere = true;   // round 23: a copy made by a piece of work fails the operation too
    VCHECK(!run(p, s, threaded(3), &r, hw));
  }
  {   // shapes that are not an attention operation
    Problem p = make(Fmt::F16, 1, 4, 2, 1, 300, 16, 16, rng);
    ts::Shape s = p.s;
    s.Hk = 3;
    VCHECK(!run(p, s, serial, &r, hw));
    s = p.s, s.c1 = s.Skv + 1;
    VCHECK(!run(p, s, serial, &r, hw));
    s = p.s, s.scale = INFINITY;
    VCHECK(!run(p, s, serial, &r, hw));
  }
}

VTEST_MAIN
