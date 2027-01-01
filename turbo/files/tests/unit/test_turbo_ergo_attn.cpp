// Round 19, patch 0037 (docs/ergo-attn.md): the host functions of the two turbo paths, bit for bit against transcriptions of what they replace.
//
//  * vgpu::turbo_sdpa_exact::attention (the cuDNN shim's attention with the exact path's bits) against run_sdpa's loops written out here as
//    the exact path runs them: the whole [rows, keys] score rectangle as one double chain per score (vgpu::hostgemm's chain), the band masks
//    as minus infinity over the whole rectangle, softmax_rows over every key, the probabilities rounded, and one double chain per output over
//    every key (masked keys included, as their zero products). Both targets (AVX-512 where the host has it, scalar), one and several threads
//    (the items handed out by a pool of threads in any order), bf16 and half, Ergo's decode shape (64 query heads on 8, head dimension 128,
//    a window of 512 and the whole context), prefill rows under a causal band, rows that keep no key, head dimensions that are not multiples
//    of 8, a band that does not start on a block, scores that overflow a float, and the refusals (a NaN or infinity in Q, K or V).
//  * vgpu::turbo_small (the small kernels of an Ergo layer) against the CUDA source run thread by thread: every thread of a block steps
//    through the kernel's statements between barriers over a shared array, as the source says, for the RMS norm (every intype, outtype, the
//    gated form, blocks of 32 to 256 threads, lengths that do not divide), relu^2, both combines and the q/k norm with and without rotary.
//    Inputs include zeros of both signs, denormals, values near the bf16 rounding ties, NaN and infinity.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

#include "vgpu/simd/fp16.hpp"
#include "vgpu/simd/turbo_sdpa_exact.hpp"
#include "vgpu/simd/turbo_small_kernels.hpp"
#include "vtest.hpp"

#pragma GCC optimize("fp-contract=off")

using namespace vgpu;
namespace tx = vgpu::turbo_sdpa_exact;
namespace ts = vgpu::turbo_small;

namespace {

uint64_t bits(double d) {
  uint64_t u;
  std::memcpy(&u, &d, 8);
  return u;
}
uint32_t fbits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}

// The I/O type's rounding of a probability, as vc::round_to does it (through float).
double round_io(bool f16, double x) {
  const float f = static_cast<float>(x);
  return f16 ? double(simd::f16_to_f32(simd::f32_to_f16_bits(f))) : double(simd::bf16_to_f32(simd::f32_to_bf16_bits(f)));
}
uint16_t to_io(bool f16, float f) { return f16 ? simd::f32_to_f16_bits(f) : simd::f32_to_bf16_bits(f); }
double from_io(bool f16, uint16_t v) { return f16 ? double(simd::f16_to_f32(v)) : double(simd::bf16_to_f32(v)); }

struct Case {
  bool f16;
  int64_t B, Hq, Hk, Sq, Skv, D, Dv;
  int64_t win;      // < 0: no mask; 0: causal (bottom right); > 0: causal and a window of win keys
  double scale;
  float amp;        // operands uniform in +-amp
};

// run_sdpa, forward, over the whole key range [0, Skv), with the masks applied to the whole rectangle.
std::vector<double> reference(const Case& c, const std::vector<double>& q, const std::vector<uint16_t>& k, const std::vector<uint16_t>& v,
                              const std::vector<int64_t>& lo, const std::vector<int64_t>& hi) {
  std::vector<double> out(static_cast<size_t>(c.B * c.Hq * c.Sq * c.Dv));
  for (int64_t b = 0; b < c.B; ++b)
    for (int64_t h = 0; h < c.Hq; ++h) {
      const int64_t hk = h / (c.Hq / c.Hk);
      std::vector<double> S(static_cast<size_t>(c.Sq * c.Skv));
      for (int64_t i = 0; i < c.Sq; ++i)
        for (int64_t j = 0; j < c.Skv; ++j) {
          double acc = 0.0;
          for (int64_t d = 0; d < c.D; ++d) acc += q[static_cast<size_t>(((b * c.Hq + h) * c.Sq + i) * c.D + d)] * from_io(c.f16, k[static_cast<size_t>(((b * c.Hk + hk) * c.Skv + j) * c.D + d)]);
          S[static_cast<size_t>(i * c.Skv + j)] = static_cast<float>(acc * c.scale);
          if (c.win >= 0 && (j < lo[static_cast<size_t>(i)] || j > hi[static_cast<size_t>(i)])) S[static_cast<size_t>(i * c.Skv + j)] = -INFINITY;
        }
      for (int64_t i = 0; i < c.Sq; ++i) {
        double* x = S.data() + i * c.Skv;
        double m = -INFINITY;
        for (int64_t j = 0; j < c.Skv; ++j) m = std::max(m, x[j]);
        std::vector<double> y(static_cast<size_t>(c.Skv), 0.0);
        if (m != -INFINITY) {
          double z = 0.0;
          for (int64_t j = 0; j < c.Skv; ++j) {
            const double e = std::exp(x[j] - m);
            y[static_cast<size_t>(j)] = e;
            z += e;
          }
          for (int64_t j = 0; j < c.Skv; ++j) y[static_cast<size_t>(j)] = y[static_cast<size_t>(j)] / z;
        }
        for (int64_t e = 0; e < c.Dv; ++e) {
          double acc = 0.0;
          for (int64_t j = 0; j < c.Skv; ++j) acc += round_io(c.f16, y[static_cast<size_t>(j)]) * from_io(c.f16, v[static_cast<size_t>(((b * c.Hk + hk) * c.Skv + j) * c.Dv + e)]);
          out[static_cast<size_t>(((b * c.Hq + h) * c.Sq + i) * c.Dv + e)] = acc;
        }
      }
    }
  return out;
}

// Items in any order on n threads.
struct Par {
  unsigned n;
  template <class F>
  void operator()(int64_t items, F&& f) const {
    std::atomic<int64_t> next{0};
    auto w = [&] {
      for (int64_t i; (i = next.fetch_add(1)) < items;) f(items - 1 - i);   // backwards, to differ from the serial order
    };
    std::vector<std::thread> t;
    for (unsigned x = 1; x < n; ++x) t.emplace_back(w);
    w();
    for (auto& x : t) x.join();
  }
};

void run_case(const Case& c, uint32_t seed, int poison = 0) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> u(-c.amp, c.amp);
  std::vector<double> q(static_cast<size_t>(c.B * c.Hq * c.Sq * c.D));
  for (auto& x : q) x = from_io(c.f16, to_io(c.f16, u(rng)));
  std::vector<uint16_t> k(static_cast<size_t>(c.B * c.Hk * c.Skv * c.D)), v(static_cast<size_t>(c.B * c.Hk * c.Skv * c.Dv));
  for (auto& x : k) x = to_io(c.f16, u(rng));
  for (auto& x : v) x = to_io(c.f16, u(rng));
  // bottom-right causal band, and the window
  std::vector<int64_t> lo(static_cast<size_t>(c.Sq)), hi(static_cast<size_t>(c.Sq));
  int64_t c0 = c.Skv, c1 = 0;
  for (int64_t i = 0; i < c.Sq; ++i) {
    hi[static_cast<size_t>(i)] = i + c.Skv - c.Sq;
    lo[static_cast<size_t>(i)] = c.win > 0 ? std::max<int64_t>(0, hi[static_cast<size_t>(i)] - c.win + 1) : 0;
    if (c.win < 0) lo[static_cast<size_t>(i)] = 0, hi[static_cast<size_t>(i)] = c.Skv - 1;
    if (lo[static_cast<size_t>(i)] <= hi[static_cast<size_t>(i)]) c0 = std::min(c0, lo[static_cast<size_t>(i)]), c1 = std::max(c1, hi[static_cast<size_t>(i)] + 1);
  }
  if (poison == 1) q[q.size() / 2] = NAN;
  if (poison == 2) k[static_cast<size_t>((c.Skv - 1) * c.D)] = c.f16 ? 0x7c00 : 0x7f80;   // an infinity in a kept key of K
  if (poison == 3) v[static_cast<size_t>((c.Skv - 1) * c.Dv)] = c.f16 ? 0x7e00 : 0x7fc0;  // a NaN in a kept key of V
  const std::vector<double> want = poison ? std::vector<double>() : reference(c, q, k, v, lo, hi);
  // A score that overflows float to +inf makes run_sdpa's row NaN (inf - inf); the path must then refuse, leaving the operation to run_sdpa.
  bool finite = true;
  for (double x : want) finite = finite && std::isfinite(x);
  if (!finite) poison = -1;
  // the band of K and V the path is given
  tx::Shape s;
  s.f16 = c.f16, s.B = c.B, s.Hq = c.Hq, s.Hk = c.Hk, s.Hv = c.Hk, s.Sq = c.Sq, s.D = c.D, s.Dv = c.Dv, s.c0 = c0, s.c1 = c1, s.scale = c.scale;
  if (c.win >= 0) s.lo = lo.data(), s.hi = hi.data();
  const int64_t band = c1 - c0;
  std::vector<uint16_t> kb(static_cast<size_t>(c.B * c.Hk * band * c.D)), vb(static_cast<size_t>(c.B * c.Hk * band * c.Dv));
  for (int64_t bh = 0; bh < c.B * c.Hk; ++bh) {
    std::memcpy(&kb[static_cast<size_t>(bh * band * c.D)], &k[static_cast<size_t>((bh * c.Skv + c0) * c.D)], static_cast<size_t>(band * c.D) * 2);
    std::memcpy(&vb[static_cast<size_t>(bh * band * c.Dv)], &v[static_cast<size_t>((bh * c.Skv + c0) * c.Dv)], static_cast<size_t>(band * c.Dv) * 2);
  }
  const auto rio = [&](double x) { return round_io(c.f16, x); };
  std::vector<tx::Target> targets{tx::Target::Scalar};
#ifdef VGPU_SDPA_EXACT_X86
  if (__builtin_cpu_supports("avx512f")) targets.push_back(tx::Target::Avx512);
#endif
  for (tx::Target t : targets)
    for (unsigned threads : {1u, 3u, 8u}) {
      std::vector<double> got(static_cast<size_t>(c.B * c.Hq * c.Sq * c.Dv), -1.0);
      const bool ok = tx::attention(s, q.data(), kb.data(), vb.data(), rio, Par{threads}, got.data(), t);
      if (poison) {
        VCHECK(!ok);
        continue;
      }
      VCHECK(ok);
      for (size_t i = 0; i < got.size(); ++i) VCHECK_EQ(bits(got[i]), bits(want[i]));
    }
}

}  // namespace

VTEST(sdpa_decode_shapes_of_ergo) {
  run_case({false, 1, 64, 8, 1, 512, 128, 128, -1, 1.0 / std::sqrt(128.0), 1.0f}, 1);    // the global layer at a 512 context: no mask
  run_case({false, 1, 64, 8, 1, 512, 128, 128, 0, 1.0 / std::sqrt(128.0), 1.0f}, 2);     // the global layer's causal mask
  run_case({false, 1, 64, 8, 1, 2048, 128, 128, 512, 1.0 / std::sqrt(128.0), 1.0f}, 3);  // a local layer: the window of 512
  run_case({true, 1, 64, 8, 1, 700, 128, 128, 512, 1.0 / std::sqrt(128.0), 1.0f}, 4);    // half, a band that starts off a block
}
VTEST(sdpa_prefill_rows_odd_dimensions_and_batches) {
  run_case({false, 2, 4, 2, 9, 37, 72, 40, 0, 0.125, 2.0f}, 5);
  run_case({true, 1, 6, 3, 17, 300, 33, 7, 5, 0.3, 1.0f}, 6);
  run_case({false, 1, 2, 1, 3, 1, 8, 8, -1, 1.0, 1.0f}, 7);       // one key
  run_case({false, 1, 3, 1, 5, 2, 16, 24, 0, 1.0, 1.0f}, 8);      // more rows than keys: the first rows keep no key
}
VTEST(sdpa_scores_that_overflow_float) {
  run_case({false, 1, 2, 1, 1, 64, 128, 16, -1, 1.0, 3.0e19f}, 9);   // NaN rows in run_sdpa: refused
  run_case({false, 1, 2, 1, 1, 64, 128, 16, -1, 1.0e-30, 3.0e19f}, 9);  // the same products scaled back into range: same bits
}
VTEST(sdpa_refuses_non_finite_operands) {
  for (int p = 1; p <= 3; ++p) run_case({false, 1, 8, 2, 1, 64, 32, 32, -1, 0.25, 1.0f}, 10 + uint32_t(p), p);
}

// ---- the small kernels against their CUDA source, thread by thread -------------------------------------------------------------------------
namespace {

float ldv(const void* in, int intype, size_t i) {
  if (intype == 1) return ts::bf2f(static_cast<const uint16_t*>(in)[i]);
  const float v = static_cast<const float*>(in)[i];
  return intype == 2 ? ts::bf2f(ts::f2bf(v)) : v;
}
// k_rms as the source says, threads t = 0 .. T-1 of block 0, phase by phase.
void rms_source(const void* in, int intype, const float* w, float eps, int n, int T, void* out, int outtype, const float* bg, const float* rg,
                const float* res) {
  std::vector<float> red(static_cast<size_t>(T));
  for (int t = 0; t < T; ++t) {   // up to the first __syncthreads
    float s = 0.f;
    for (int i = t; i < n; i += T) {
      const float v = ldv(in, intype, static_cast<size_t>(i));
      s = std::fma(v, v, s);      // s += v * v, contracted by nvcc (the simulator's run of the launch is what proves it)
    }
    red[static_cast<size_t>(t)] = s;
  }
  for (int o = T / 2; o > 0; o >>= 1) {
    std::vector<float> nxt = red;   // every thread reads before any writes in a phase (red[t + o] is not written in the same phase)
    for (int t = 0; t < T; ++t)
      if (t < o) nxt[static_cast<size_t>(t)] = red[static_cast<size_t>(t)] + red[static_cast<size_t>(t + o)];
    red = nxt;
  }
  for (int t = 0; t < T; ++t) {
    const float r = 1.0f / sqrtf(red[0] / float(n) + eps);
    for (int i = t; i < n; i += T) {
      float v = ldv(in, intype, static_cast<size_t>(i)) * r * w[i];
      if (bg) v = bg[i] * v + rg[i] * res[i];
      if (outtype == 1) static_cast<uint16_t*>(out)[i] = ts::f2bf(v);
      else static_cast<float*>(out)[i] = v;
    }
  }
}

// Values with the cases that matter: both zeros, denormals, near-ties of bf16 rounding, large, and (when asked) NaN and infinity.
float pick(std::mt19937& r, bool specials) {
  const int k = int(r() % 16);
  std::uniform_real_distribution<float> u(-3.f, 3.f);
  switch (k) {
    case 0: return 0.0f;
    case 1: return -0.0f;
    case 2: return 1e-39f * float(int(r() % 7) - 3);
    case 3: { float f = u(r); uint32_t b = fbits(f); b = (b & 0xffff0000u) | 0x8000u; std::memcpy(&f, &b, 4); return f; }   // a tie
    case 4: return specials ? NAN : 1e30f;
    case 5: return specials ? -INFINITY : -7e29f;
    default: return u(r);
  }
}

}  // namespace

VTEST(rms_is_the_kernel_source) {
  std::mt19937 r(42);
  for (int T : {32, 64, 128, 256})
    for (int n : {1, 31, 256, 1000, 8192})
      for (int intype = 0; intype <= 2; ++intype)
        for (int outtype = 0; outtype <= 1; ++outtype)
          for (int gated = 0; gated <= 1; ++gated)
            for (int specials = 0; specials <= 1; ++specials) {
              std::vector<float> fin(static_cast<size_t>(n)), w(static_cast<size_t>(n)), bg(static_cast<size_t>(n)), rg(static_cast<size_t>(n)), res(static_cast<size_t>(n));
              std::vector<uint16_t> bin(static_cast<size_t>(n));
              for (int i = 0; i < n; ++i) {
                fin[static_cast<size_t>(i)] = pick(r, specials && i == n / 2);
                bin[static_cast<size_t>(i)] = ts::f2bf(fin[static_cast<size_t>(i)]);
                w[static_cast<size_t>(i)] = 0.8f + float(r() % 1000) / 2500.f, bg[static_cast<size_t>(i)] = float(r() % 1000) / 1000.f, rg[static_cast<size_t>(i)] = 1.f - float(r() % 100) / 1000.f;
                res[static_cast<size_t>(i)] = pick(r, false);
              }
              const void* in = intype == 1 ? static_cast<const void*>(bin.data()) : static_cast<const void*>(fin.data());
              std::vector<uint8_t> a(static_cast<size_t>(n) * 4), b(static_cast<size_t>(n) * 4);
              ts::rms_block(in, intype, w.data(), 1e-12f, n, T, a.data(), outtype, gated ? bg.data() : nullptr, gated ? rg.data() : nullptr,
                            gated ? res.data() : nullptr);
              rms_source(in, intype, w.data(), 1e-12f, n, T, b.data(), outtype, gated ? bg.data() : nullptr, gated ? rg.data() : nullptr,
                         gated ? res.data() : nullptr);
              const size_t bytes = static_cast<size_t>(n) * (outtype == 1 ? 2 : 4);
              VCHECK(std::memcmp(a.data(), b.data(), bytes) == 0);
            }
}

VTEST(relu2_and_combine_are_the_kernel_source) {
  std::mt19937 r(7);
  for (int n : {1, 255, 4096}) {
    std::vector<float> f(static_cast<size_t>(n));
    std::vector<uint16_t> bf(static_cast<size_t>(n)), o1(static_cast<size_t>(n)), o2(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) f[static_cast<size_t>(i)] = pick(r, true), bf[static_cast<size_t>(i)] = ts::f2bf(f[static_cast<size_t>(i)]);
    for (int intype = 1; intype <= 2; ++intype) {
      const void* in = intype == 1 ? static_cast<const void*>(bf.data()) : static_cast<const void*>(f.data());
      ts::relu2(in, intype, o1.data(), n);
      for (int i = 0; i < n; ++i) {   // the source: v = max(v, 0) by the comparison, out = f2bf(__fmul_rn(v, v))
        float v = intype == 1 ? ts::bf2f(bf[static_cast<size_t>(i)]) : ts::bf2f(ts::f2bf(f[static_cast<size_t>(i)]));
        v = v > 0.f ? v : 0.f;
        o2[static_cast<size_t>(i)] = ts::f2bf(v * v);
      }
      VCHECK(o1 == o2);
    }
    for (int topk : {1, 8}) {
      std::vector<uint16_t> nrm(static_cast<size_t>(topk) * static_cast<size_t>(n)), sh(static_cast<size_t>(n));
      std::vector<float> w(static_cast<size_t>(topk));
      for (auto& x : nrm) x = ts::f2bf(pick(r, false));
      for (auto& x : sh) x = ts::f2bf(pick(r, false));
      for (auto& x : w) x = ts::bf2f(ts::f2bf(float(1 + r() % 16) / 24.f));
      for (int with = 0; with <= 1; ++with) {
        ts::combine(nrm.data(), w.data(), with ? sh.data() : nullptr, o1.data(), n, topk);
        for (int i = 0; i < n; ++i) {
          float acc = 0.f;
          for (int j = 0; j < topk; ++j) acc = acc + ts::bf2f(nrm[static_cast<size_t>(j) * static_cast<size_t>(n) + static_cast<size_t>(i)]) * w[static_cast<size_t>(j)];
          o2[static_cast<size_t>(i)] = with ? ts::f2bf(ts::bf2f(ts::f2bf(acc)) + ts::bf2f(sh[static_cast<size_t>(i)])) : ts::f2bf(acc);
        }
        VCHECK(o1 == o2);
      }
    }
  }
}

// Round 23 (patch 0052): the AVX-512 forms and the ranges small_direct.hpp shares out between host threads give the scalar functions' bits
// (a float NaN only as "NaN in both": the launch path gives every float NaN back to the simulator).
namespace {
bool same_out(const uint8_t* a, const uint8_t* b, size_t n, int outtype) {
  if (outtype == 1) return std::memcmp(a, b, n * 2) == 0;
  for (size_t i = 0; i < n; ++i) {
    float x, y;
    std::memcpy(&x, a + 4 * i, 4);
    std::memcpy(&y, b + 4 * i, 4);
    if (!(x != x && y != y) && fbits(x) != fbits(y)) return false;
  }
  return true;
}
}  // namespace

VTEST(wide_and_ranges_are_the_scalar_functions) {
#if defined(__x86_64__)
  const bool hw = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl");
#else
  const bool hw = false;
#endif
  if (!hw) std::printf("  [ SKIP ] the AVX-512 forms: this CPU cannot run them (the ranges are still checked)\n");
  std::mt19937 r(2323);
  long cases = 0;
  for (int T : {32, 64, 96, 256})
    for (int n : {1, 15, 17, 100, 1000, 8192})
      for (int intype = 0; intype <= 2; ++intype)
        for (int outtype = 0; outtype <= 1; ++outtype)
          for (int gated = 0; gated <= 1; ++gated)
            for (int specials = 0; specials <= 1; ++specials) {
              const size_t N = size_t(n);
              std::vector<float> fin(N), w(N), bg(N), rg(N), res(N);
              std::vector<uint16_t> bin(N);
              for (size_t i = 0; i < N; ++i) {
                fin[i] = pick(r, specials && (i == N / 2 || i % 97 == 3));
                bin[i] = ts::f2bf(fin[i]);
                w[i] = 0.8f + float(r() % 1000) / 2500.f, bg[i] = float(r() % 1000) / 1000.f, rg[i] = 1.f - float(r() % 100) / 1000.f;
                res[i] = pick(r, specials != 0);
              }
              const void* in = intype == 1 ? static_cast<const void*>(bin.data()) : static_cast<const void*>(fin.data());
              std::vector<uint8_t> a(N * 4), b(N * 4, 0xcd);
              ts::rms_block(in, intype, w.data(), 1e-12f, n, T, a.data(), outtype, gated ? bg.data() : nullptr, gated ? rg.data() : nullptr,
                            gated ? res.data() : nullptr);
              ts::rms_block_any(in, intype, w.data(), 1e-12f, n, T, b.data(), outtype, gated ? bg.data() : nullptr, gated ? rg.data() : nullptr,
                                gated ? res.data() : nullptr, hw);
              VCHECK(same_out(a.data(), b.data(), N, outtype));
              ++cases;
            }
  for (int n : {1, 15, 16, 17, 255, 4096, 40000}) {
    const size_t N = size_t(n);
    std::vector<float> f(N);
    std::vector<uint16_t> bf(N), o1(N), o2(N);
    for (size_t i = 0; i < N; ++i) f[i] = pick(r, true), bf[i] = ts::f2bf(f[i]);
    for (int intype = 1; intype <= 2; ++intype)
      for (int cut : {1, 7, 16384}) {   // the launch's pieces: [0, cut), [cut, 2 cut), ...
        const void* in = intype == 1 ? static_cast<const void*>(bf.data()) : static_cast<const void*>(f.data());
        ts::relu2(in, intype, o1.data(), n);
        std::fill(o2.begin(), o2.end(), uint16_t(0xcdcd));
        for (int b0 = 0; b0 < n; b0 += cut) ts::relu2_range(in, intype, o2.data(), b0, std::min(n, b0 + cut), hw);
        VCHECK(o1 == o2);
        ++cases;
      }
    for (int topk : {1, 3, 8}) {
      const size_t stride = N + 5;   // the launch reads row j at j * n: here rows with a gap, as the kernel's n may exceed the launch's threads
      std::vector<uint16_t> nrm(size_t(topk) * N), nrs(size_t(topk) * stride, 0x7fc0), sh(N);
      std::vector<float> w(static_cast<size_t>(topk));
      for (auto& x : nrm) x = ts::f2bf(pick(r, true));
      for (int j = 0; j < topk; ++j) std::memcpy(&nrs[size_t(j) * stride], &nrm[size_t(j) * N], N * 2);
      for (auto& x : sh) x = ts::f2bf(pick(r, true));
      for (auto& x : w) x = ts::bf2f(ts::f2bf(float(1 + r() % 16) / 24.f));
      for (int with = 0; with <= 1; ++with)
        for (int cut : {1, 9, 16384}) {
          ts::combine(nrm.data(), w.data(), with ? sh.data() : nullptr, o1.data(), n, topk);
          std::fill(o2.begin(), o2.end(), uint16_t(0xcdcd));
          for (int b0 = 0; b0 < n; b0 += cut)
            ts::combine_range(nrs.data(), stride, w.data(), with ? sh.data() : nullptr, o2.data(), b0, std::min(n, b0 + cut), topk, hw);
          VCHECK(o1 == o2);
          ++cases;
        }
    }
  }
  std::printf("  %ld cases: %s forms and ranges equal to the scalar functions\n", cases, hw ? "AVX-512" : "scalar");
}

VTEST(qk_is_the_kernel_source) {
  std::mt19937 r(9);
  constexpr int D = ts::kQkDim;
  std::vector<float> qn(D), kn(D), cs(D / 2), sn(D / 2);
  for (int rope = 0; rope <= 1; ++rope)
    for (int rep = 0; rep < 4; ++rep) {
      for (auto& x : qn) x = 0.8f + float(r() % 1000) / 2500.f;
      for (auto& x : kn) x = 0.8f + float(r() % 1000) / 2500.f;
      for (int i = 0; i < D / 2; ++i) cs[static_cast<size_t>(i)] = std::cos(float(i * 37 + rep)), sn[static_cast<size_t>(i)] = std::sin(float(i * 37 + rep));
      for (int g = 0; g < 80; ++g) {
        uint16_t src[D], a[D], b[D];
        for (auto& x : src) x = ts::f2bf(pick(r, rep == 3 && g == 5));
        ts::qk_head(g, src, qn.data(), kn.data(), 1e-12f, cs.data(), sn.data(), rope, a);
        // the source, 128 threads phase by phase
        if (g >= 72) {
          std::memcpy(b, src, sizeof b);
        } else {
          float red[D], sh[D], t[D];
          for (int d = 0; d < D; ++d) red[d] = ts::bf2f(src[d]) * ts::bf2f(src[d]);
          for (int o = D / 2; o > 0; o >>= 1) {
            float nxt[D];
            std::memcpy(nxt, red, sizeof red);
            for (int d = 0; d < o; ++d) nxt[d] = red[d] + red[d + o];
            std::memcpy(red, nxt, sizeof red);
          }
          for (int d = 0; d < D; ++d) {
            const float rr = 1.0f / sqrtf(red[0] / float(D) + 1e-12f);
            t[d] = ts::bf2f(ts::f2bf(ts::bf2f(src[d]) * rr * (g < 64 ? qn : kn)[static_cast<size_t>(d)]));
            sh[d] = t[d];
          }
          for (int d = 0; d < D; ++d) {
            float x = t[d];
            if (rope) {
              const float other = sh[d ^ 1], rot = (d & 1) ? other : -other;
              x = ts::bf2f(ts::f2bf(x * cs[static_cast<size_t>(d >> 1)] + rot * sn[static_cast<size_t>(d >> 1)]));
            }
            b[d] = ts::f2bf(x);
          }
        }
        VCHECK(std::memcmp(a, b, sizeof a) == 0);
      }
    }
}

VTEST_MAIN
