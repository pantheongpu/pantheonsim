// CPU turbo, the MXFP4 prefill product on the host (include/vgpu/simd/turbo_fp4_gemm.hpp; patch 0038, docs/ergo-fp4pre.md).
//
// The reference is the engine's own turbo tensor-core kernel (simd::Kernels::hmma with the turbo bit, as lanes_turbo_tensor.cpp installs it
// for each CPU level this host can run): every 16 x 8 tile of Y is computed the way the simulator computes mxfp4_gemm's wmma, one
// HMMA.16816.F32.BF16 per 16 k, the accumulator chained from one call to the next, from zeros. The host function must give the same bits on
// every target (vdpbf16ps on AVX512-BF16, the FMA sum on AVX-512 and AVX2), for any number of threads and any cut of the operands into
// pieces. The dequantisation (weight_word) is held to the format separately. A NaN is compared as "NaN in both".
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "vgpu/exec/tc_ampere.hpp"
#include "vgpu/simd/simd.hpp"
#include "vgpu/simd/turbo.hpp"
#include "vgpu/simd/turbo_fp4_gemm.hpp"
#include "vtest.hpp"

using namespace vgpu;
using turbo_gemv::Piece;
namespace tb = vgpu::simd::turbo;

namespace {

struct Target {
  const char* name;
  tb::Caps caps;
};
std::vector<Target> targets() {
  std::vector<Target> v;
  const tb::Caps& hw = tb::detect_hardware();
  const auto add = [&](const char* name, tb::CpuLevel l, bool ok) {
    if (ok) v.push_back({name, tb::limit(hw, l)});
    else std::printf("  [ SKIP ] target %s: this CPU cannot run it\n", name);
  };
  add("avx2", tb::CpuLevel::Avx2, hw.avx2 && hw.fma && hw.f16c);
  add("avx512", tb::CpuLevel::Avx512, hw.avx512f && hw.avx512bw && hw.avx512vl && hw.avx512dq);
  add("bf16", tb::CpuLevel::Bf16, hw.avx512f && hw.avx512bw && hw.avx512vl && hw.avx512dq && hw.avx512bf16);
  return v;
}

uint32_t bits(float f) { return std::bit_cast<uint32_t>(f); }

struct Data {
  int m, n, k;
  std::vector<uint8_t> w, s;
  std::vector<uint16_t> x;
};
// flavour 0: plain; 1: small and zero scale bytes, zeros of both signs and denormals in x; 2: large scales and activations (sums that
// overflow to infinity, infinite weights); 3: an infinite activation (NaN results where it meets a zero weight).
Data make(int m, int n, int k, int flavour, uint32_t seed) {
  std::mt19937 rng(seed);
  Data d{m, n, k, std::vector<uint8_t>(size_t(n) * (k / 2)), std::vector<uint8_t>(size_t(n) * (k / 32)), std::vector<uint16_t>(size_t(m) * k)};
  for (auto& b : d.w) b = uint8_t(rng());
  for (auto& b : d.s) b = uint8_t(117 + rng() % 12);
  for (auto& v : d.x) v = turbo_fp4::f32_to_bf16_rne(float(int(rng() % 4001) - 2000) / 1155.f);
  if (flavour == 1) {
    for (size_t i = 0; i < d.s.size(); i += 7) d.s[i] = uint8_t(rng() % 3);   // 0 (a zero scale), 1, 2: denormal products
    for (size_t i = 3; i < d.x.size(); i += 11) d.x[i] = uint16_t(rng() % 3 == 0 ? 0x8000 : rng() % 3 == 1 ? 0x0000 : (rng() & 0x807f) | 1);
  } else if (flavour == 2) {
    for (size_t i = 0; i < d.s.size(); i += 5) d.s[i] = uint8_t(250 + rng() % 6);   // up to 255: an infinite scale
    for (size_t i = 0; i < d.x.size(); i += 9) d.x[i] = uint16_t(0x7e00 | (rng() & 0x807f));
  } else if (flavour == 3) {
    d.x[size_t(rng() % d.x.size())] = 0x7f80;
  } else if (flavour >= 4 && flavour <= 7) {
    // Round 24, the edges of the FMA form's conditions (turbo_fp4_gemm.hpp, fma_twin_ok): 4: E_min + s_min = 136 exactly (every product a
    // multiple of 2^-126, sums cancelling down to the smallest normal numbers); 5: E_max + s_max = 378 (products up to 2^127, sums that overflow);
    // 6: zeros of both signs in x and in the weights; 7: as 4 but E_min + s_min = 135 (the vdpbf16ps path must be taken).
    const auto bfe = [&](int e) { return uint16_t(uint32_t(rng() & 1) << 15 | uint32_t(e) << 7 | uint32_t(rng() & 0x7f)); };
    for (auto& v : d.x) v = flavour == 5 ? bfe(200 + int(rng() % 55)) : bfe(18 + int(rng() % 5));
    for (auto& b : d.s) b = flavour == 5 ? uint8_t(118 + rng() % 7) : uint8_t(118 + rng() % 3);
    if (flavour == 4 || flavour == 7) {
      d.x[0] = bfe(18);
      for (int j = 0; j < n; j += 64) d.s[size_t(j) * size_t(k / 32)] = flavour == 7 ? 117 : 118;   // (in every panel)
      for (size_t i = 1; i + 1 < d.x.size(); i += 5) d.x[i + 1] = uint16_t(d.x[i] ^ 0x8000);   // pairs that cancel
    }
    if (flavour == 5) d.x[0] = bfe(254), d.s[0] = 124;
    if (flavour == 6) {
      for (size_t i = 0; i < d.x.size(); i += 3) d.x[i] = uint16_t(rng() & 1 ? 0x8000 : 0);
      for (size_t i = 0; i < d.w.size(); i += 2) d.w[i] = uint8_t((rng() & 1 ? 0x80 : 0) | (rng() & 1 ? 0x08 : 0) | (d.w[i] & 0x77 & (rng() & 1 ? 0x70 : 0x07)));
    }
  }
  return d;
}

// Y by the engine's turbo HMMA kernel `hmma` (kind bf16 | turbo bit), tile by tile, k in chunks of 16, accumulator chained.
std::vector<float> reference(const Data& d, const simd::Kernels& kt) {
  const int M = d.m, N = d.n, K = d.k;
  std::vector<uint32_t> wt(size_t(N) * (K / 2));   // words [n][k pair]
  for (int n = 0; n < N; ++n)
    for (int i = 0; i < K / 2; ++i) wt[size_t(n) * (K / 2) + i] = turbo_fp4::weight_word(d.w[size_t(n) * (K / 2) + i], d.s[size_t(n) * (K / 32) + i / 16]);
  const auto xword = [&](int m, int kk) -> uint32_t {   // the pair (kk, kk + 1) of row m; rows past M are zeros
    if (m >= M) return 0;
    return uint32_t(d.x[size_t(m) * K + kk]) | uint32_t(d.x[size_t(m) * K + kk + 1]) << 16;
  };
  std::vector<float> y(size_t(M) * N);
  for (int m0 = 0; m0 < M; m0 += 16)
    for (int n0 = 0; n0 < N; n0 += 8) {
      uint32_t acc[128] = {}, out[128];
      for (int k0 = 0; k0 < K; k0 += 16) {
        uint32_t a[128], b[64];
        for (int c = 0; c < 2; ++c)
          for (int h = 0; h < 2; ++h)
            for (int g = 0; g < 8; ++g)
              for (int t = 0; t < 4; ++t) a[(2 * c + h) * 32 + 4 * g + t] = xword(m0 + g + 8 * h, k0 + 8 * c + 2 * t);
        for (int c = 0; c < 2; ++c)
          for (int g = 0; g < 8; ++g)
            for (int t = 0; t < 4; ++t) b[c * 32 + 4 * g + t] = wt[size_t(n0 + g) * (K / 2) + (k0 + 8 * c + 2 * t) / 2];
        kt.hmma(1u | vgpu::exec::tc86::kKindTurbo, 16, false, a, b, acc, out);
        std::memcpy(acc, out, sizeof acc);
      }
      for (int h = 0; h < 2; ++h)
        for (int e = 0; e < 2; ++e)
          for (int g = 0; g < 8; ++g)
            for (int t = 0; t < 4; ++t) {
              const int m = m0 + g + 8 * h;
              if (m < M) y[size_t(m) * N + n0 + 2 * t + e] = std::bit_cast<float>(acc[(2 * h + e) * 32 + 4 * g + t]);
            }
    }
  return y;
}

long compare(const std::vector<float>& want, const std::vector<float>& got) {
  long nans = 0;
  size_t bad = 0;
  for (size_t i = 0; i < want.size(); ++i) {
    if (want[i] != want[i] && got[i] != got[i]) {
      ++nans;
      continue;
    }
    if (bits(want[i]) != bits(got[i]) && bad++ < 3) std::printf("    element %zu: want %a got %a\n", i, double(want[i]), double(got[i]));
  }
  VCHECK_EQ(bad, size_t(0));
  return nans;
}

}  // namespace

VTEST(weight_words_are_the_format) {
  static const double fp4[16] = {0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6};
  for (int s = 0; s < 256; ++s)
    for (int b = 0; b < 256; ++b) {
      const uint32_t w = turbo_fp4::word_table()[size_t(s) * 256 + b];
      VCHECK_EQ(w, turbo_fp4::weight_word(uint8_t(b), uint8_t(s)));
      for (int half = 0; half < 2; ++half) {
        const double v = fp4[(b >> (4 * half)) & 15] * (s == 0 ? 0.0 : s == 255 ? INFINITY : std::ldexp(1.0, s - 127));
        const float got = turbo_fp4::bf16_to_f32(uint16_t(w >> (16 * half)));
        if (v != v) VCHECK_EQ(unsigned(w >> (16 * half)) & 0xffffu, 0x7fffu);   // 0 x infinity: the engine's NaN
        else {
          const float want = std::fabs(v) > 3.4028234663852886e38 ? float(std::copysign(INFINITY, v)) : float(v);
          VCHECK_EQ(bits(got), bits(want));
        }
      }
    }
}

VTEST(same_bits_as_the_turbo_hmma_kernel) {
  for (const Target& t : targets()) {
    simd::Kernels kt = simd::kernels();
    tb::install_tensor(kt, t.caps);
    const int kind = turbo_fp4::tc_kind(t.caps);
    VCHECK(kind != turbo_fp4::kTcNone);
    long elems = 0, nans = 0;
    for (const auto& [m, n, k] : std::vector<std::array<int, 3>>{{32, 64, 64}, {5, 128, 1024}, {48, 64, 2048 + 64}, {32, 192, 4096}})
      for (int flavour = 0; flavour < 4; ++flavour) {
        const Data d = make(m, n, k, flavour, uint32_t(m * 7 + n + k + flavour));
        const std::vector<float> want = reference(d, kt);
        std::vector<float> got(want.size(), -7.f);
        const Piece pw{d.w.data(), d.w.size(), 0}, ps{d.s.data(), d.s.size(), 0};
        VCHECK(turbo_fp4::gemm(turbo_fp4::Rows(&pw, 1), turbo_fp4::Rows(&ps, 1), d.x.data(), m, n, k, got.data(), kind, 1));
        nans += compare(want, got);
        elems += long(want.size());
      }
    std::printf("  %s (kind %d): %ld elements equal to the engine's turbo HMMA chain (%ld of them NaN in both)\n", t.name, kind, elems, nans);
  }
}

VTEST(threads_and_pieces_change_nothing) {
  std::mt19937 rng(5);
  for (const Target& t : targets()) {
    const int kind = turbo_fp4::tc_kind(t.caps);
    const Data d = make(96, 256, 1024, 1, 77);
    std::vector<float> want(size_t(d.m) * d.n);
    const Piece pw{d.w.data(), d.w.size(), 0}, ps{d.s.data(), d.s.size(), 0};
    VCHECK(turbo_fp4::gemm(turbo_fp4::Rows(&pw, 1), turbo_fp4::Rows(&ps, 1), d.x.data(), d.m, d.n, d.k, want.data(), kind, 1));
    for (size_t max_piece : {size_t(70000), size_t(4096), size_t(333)}) {
      std::vector<Piece> cw, cs;
      for (size_t at = 0; at < d.w.size();) {
        const size_t len = std::min(d.w.size() - at, 1 + size_t(rng()) % max_piece);
        cw.push_back(Piece{d.w.data() + at, len, 0});
        at += len;
      }
      for (size_t at = 0; at < d.s.size();) {
        const size_t len = std::min(d.s.size() - at, 1 + size_t(rng()) % max_piece);
        cs.push_back(Piece{d.s.data() + at, len, 0});
        at += len;
      }
      for (unsigned threads : {1u, 2u, 3u, 16u}) {
        std::vector<float> got(want.size(), -7.f);
        VCHECK(turbo_fp4::gemm(turbo_fp4::Rows(cw.data(), cw.size()), turbo_fp4::Rows(cs.data(), cs.size()), d.x.data(), d.m, d.n, d.k, got.data(), kind,
                               threads));
        compare(want, got);
      }
    }
    // too short an operand, N not whole panels, K not whole blocks, no kernel
    std::vector<float> got(want.size());
    const Piece pw_short{d.w.data(), d.w.size() - 1, 0};
    VCHECK(!turbo_fp4::gemm(turbo_fp4::Rows(&pw_short, 1), turbo_fp4::Rows(&ps, 1), d.x.data(), d.m, d.n, d.k, got.data(), kind, 1));
    VCHECK(!turbo_fp4::gemm(turbo_fp4::Rows(&pw, 1), turbo_fp4::Rows(&ps, 1), d.x.data(), d.m, d.n - 32, d.k, got.data(), kind, 1));
    VCHECK(!turbo_fp4::gemm(turbo_fp4::Rows(&pw, 1), turbo_fp4::Rows(&ps, 1), d.x.data(), d.m, d.n, d.k - 16, got.data(), kind, 1));
    VCHECK(!turbo_fp4::gemm(turbo_fp4::Rows(&pw, 1), turbo_fp4::Rows(&ps, 1), d.x.data(), d.m, d.n, d.k, got.data(), turbo_fp4::kTcNone, 1));
  }
}

// Round 23: gemm() multiplies an all-zero row of X once and copies its result to the other all-zero rows (the padding of a prefill expert
// batch). Each Y row depends only on its own X row, so the bits must not move: +0, or NaN where a weight word is infinite (flavour 2).
VTEST(zero_rows_keep_the_bits) {
  for (const Target& t : targets()) {
    simd::Kernels kt = simd::kernels();
    tb::install_tensor(kt, t.caps);
    const int kind = turbo_fp4::tc_kind(t.caps);
    long rows = 0;
    for (int layout = 0; layout < 4; ++layout)
      for (int flavour = 0; flavour < 4; ++flavour) {
        Data d = make(64, 128, 1024, flavour, uint32_t(layout * 13 + flavour));
        for (int m = 0; m < d.m; ++m) {   // 0: trailing padding; 1: interleaved; 2: all zero; 3: one zero row (no skip)
          const bool zero = layout == 0 ? m >= 37 : layout == 1 ? m % 3 != 1 : layout == 2 ? true : m == 5;
          if (zero) std::fill_n(d.x.begin() + size_t(m) * d.k, d.k, uint16_t(0));
          rows += zero;
        }
        const std::vector<float> want = reference(d, kt);
        const Piece pw{d.w.data(), d.w.size(), 0}, ps{d.s.data(), d.s.size(), 0};
        for (unsigned threads : {1u, 3u, 16u})
          for (bool skip : {true, false}) {
            std::vector<float> got(want.size(), -7.f);
            VCHECK(turbo_fp4::gemm(turbo_fp4::Rows(&pw, 1), turbo_fp4::Rows(&ps, 1), d.x.data(), d.m, d.n, d.k, got.data(), kind, threads, skip));
            compare(want, got);
          }
      }
    std::printf("  %s: %ld all-zero rows, same bits with and without the skip\n", t.name, rows);
  }
}

// Round 24 (patch 0054): on AVX512-BF16 hosts gemm() does the vdpbf16ps products with FMAs (high half, then low half) where fma_twin_ok says
// nothing is denormal and no product overflows. Every row count a run of five can leave (1 to 23, 37), K across chunks and with a partial last
// one, the edges of the conditions (flavours 4 to 7) and the earlier flavours, against the engine's turbo HMMA kernel; and the panels must
// have gone the way the conditions say.
VTEST(fma_form_same_bits_as_the_turbo_hmma_kernel) {
  for (const Target& t : targets()) {
    if (turbo_fp4::tc_kind(t.caps) != turbo_fp4::kTcDp) continue;
    simd::Kernels kt = simd::kernels();
    tb::install_tensor(kt, t.caps);
    long elems = 0, nans = 0;
    uint64_t fma0 = turbo_fp4::twin_panels().load(), dp0 = turbo_fp4::dp_panels().load();
    for (int flavour : {0, 1, 2, 3, 4, 5, 6, 7})
      for (const auto& [m, n, k] : std::vector<std::array<int, 3>>{{1, 64, 1024}, {2, 128, 64}, {3, 64, 2112}, {4, 64, 512}, {5, 64, 1024},
                                                                     {6, 64, 1024}, {7, 128, 96}, {8, 64, 1024}, {9, 64, 1024}, {11, 64, 2048},
                                                                     {13, 64, 1024}, {17, 64, 1024}, {19, 192, 1024}, {23, 64, 1088}, {37, 64, 1024}}) {
        const Data d = make(m, n, k, flavour, uint32_t(1000 + m * 31 + n + k + flavour));
        const std::vector<float> want = reference(d, kt);
        const Piece pw{d.w.data(), d.w.size(), 0}, ps{d.s.data(), d.s.size(), 0};
        for (unsigned threads : {1u, 5u}) {
          const uint64_t f0 = turbo_fp4::twin_panels().load(), p0 = turbo_fp4::dp_panels().load();
          std::vector<float> got(want.size(), -7.f);
          VCHECK(turbo_fp4::gemm(turbo_fp4::Rows(&pw, 1), turbo_fp4::Rows(&ps, 1), d.x.data(), m, n, k, got.data(), turbo_fp4::kTcDp, threads, false));
          nans += compare(want, got);
          elems += long(want.size());
          const uint64_t f = turbo_fp4::twin_panels().load() - f0, p = turbo_fp4::dp_panels().load() - p0;
          const bool fma = flavour == 0 || (flavour >= 4 && flavour <= 6);   // (1: denormals and small scales, 2: scale bytes up to 255, 3: an infinity)
          VCHECK_EQ(f > 0, fma);   // (counted per task: a panel and a run of rows)
          VCHECK_EQ(p > 0, !fma);
          VCHECK(f + p >= uint64_t(n / 64));
        }
      }
    std::printf("  %s: %ld elements equal to the engine's turbo HMMA chain (%ld NaN in both); %llu tasks in the FMA form, %llu with vdpbf16ps\n", t.name,
                elems, nans, (unsigned long long)(turbo_fp4::twin_panels().load() - fma0), (unsigned long long)(turbo_fp4::dp_panels().load() - dp0));
  }
}

VTEST(fma_form_conditions) {
  VCHECK(turbo_fp4::fma_twin_ok(18, 140, 118, 127));
  VCHECK(!turbo_fp4::fma_twin_ok(18, 140, 117, 127));   // E_min + s_min = 135: a product could be finer than 2^-126
  VCHECK(turbo_fp4::fma_twin_ok(130, 254, 118, 124));
  VCHECK(!turbo_fp4::fma_twin_ok(130, 254, 118, 125));  // E_max + s_max = 379: a product could reach 2^128
  VCHECK(!turbo_fp4::fma_twin_ok(130, 140, 1, 127));    // a scale byte that makes denormal weights
  VCHECK(!turbo_fp4::fma_twin_ok(130, 140, 118, 253));  // one that may overflow
  VCHECK(turbo_fp4::fma_twin_ok(255, 0, 2, 252));       // x all zeros
  // expand_x: the same range and verdict as the scalar x_exponents, and the exact widening, over random rows with a tail (K % 32)
  // (expand_x is AVX-512 code; the product reaches it only on the kTcDp level. An AVX2-only CPU cannot run it.)
  const tb::Caps& hw512 = tb::detect_hardware();
  if (!(hw512.avx512f && hw512.avx512bw && hw512.avx512vl && hw512.avx512dq)) {
    std::printf("  [ SKIP ] expand_x: this CPU cannot run it\n");
    return;
  }
  std::mt19937 rng(9);
  for (int trial = 0; trial < 200; ++trial) {
    const int64_t M = 1 + rng() % 4, K = 32 * (1 + rng() % 6) + (trial % 3 ? 0 : int64_t(rng() % 31));
    std::vector<uint16_t> x(size_t(M * K));
    for (auto& v : x) v = uint16_t(rng() % 7 == 0 ? (rng() & 0x8000) : (rng() & 0x80ff) | uint32_t(1 + rng() % 253) << 7);
    if (trial % 5 == 1) x[rng() % x.size()] = uint16_t((rng() & 0x807f) | 1);                 // a denormal
    if (trial % 5 == 2) x[rng() % x.size()] = uint16_t(0x7f80 | (rng() & 0x807f));         // an infinity or NaN
    int a0 = 0, b0 = 0, a1 = 0, b1 = 0;
    bool ok0 = true;
    for (int64_t m = 0; m < M; ++m) {
      int a = 0, b = 0;
      ok0 &= turbo_fp4::x_exponents(x.data() + m * K, K, &a, &b);
      a0 = m ? std::min(a0, a) : a, b0 = m ? std::max(b0, b) : b;
    }
    std::vector<float> xf(size_t(M * (K + 16)));
    const bool ok1 = turbo_fp4::expand_x(x.data(), M, K, xf.data(), K + 16, &a1, &b1);
    VCHECK_EQ(ok0, ok1);
    if (ok0) {
      VCHECK_EQ(a0, a1);
      VCHECK_EQ(b0, b1);
    }
    for (int64_t m = 0; m < M; ++m)
      for (int64_t i = 0; i < K; ++i) VCHECK_EQ(bits(xf[size_t(m * (K + 16) + i)]), uint32_t(x[size_t(m * K + i)]) << 16);
  }
}

int main(int argc, char** argv) { return ::vtest::run_all(argc, argv); }
