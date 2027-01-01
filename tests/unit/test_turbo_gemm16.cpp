// CPU turbo, matrix products for the library shims (include/vgpu/simd/turbo_gemm16.hpp, patch 0027), at every dispatch target the host can run
// (avx2, avx512, bf16; a target the host lacks is reported as skipped, not passed), for bf16 and f16, against double-precision sums.
//
// gemm_tn and gemm_nn: |got - sum| <= 4 * k * 2^-24 * sum(|terms|) (the bound of test_turbo_gemv: an f32 accumulation of k terms), a NaN
// operand gives NaN and an infinity an infinity; the same shapes with three threads must give the bits of one thread (the result may not depend
// on the thread count); sizes cover every tail of every vector width in both dimensions, several pieces of the operator, and n from 1 to 17
// (so the four-column kernel of gemm_tn with zero to three columns left over).
// gemm_tn_f32d (dequantised operands, double sums): equal to the double sum bit for bit when the terms are small integers times powers of two
// (every partial sum exact), and within one rounding of a double sum otherwise.
// dequant_fp4 / dequant_fp8: every byte value at both nibble parities and every block size against value * scale written out directly.
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "vgpu/simd/fp16.hpp"
#include "vgpu/simd/turbo.hpp"
#include "vgpu/simd/turbo_gemm16.hpp"
#include "vtest.hpp"

using namespace vgpu;
using turbo_gemm16::Fmt;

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
          {"avx512", simd::turbo::limit(hw, simd::turbo::CpuLevel::Avx512), base && level >= simd::turbo::CpuLevel::Avx512},
          {"bf16", simd::turbo::limit(hw, simd::turbo::CpuLevel::Bf16), base && level >= simd::turbo::CpuLevel::Bf16 && hw.avx512bf16}};
}

uint16_t enc(Fmt f, float v) { return f == Fmt::Bf16 ? simd::f32_to_bf16_bits(v) : simd::f32_to_f16_bits(v); }
double dec(Fmt f, uint16_t h) { return f == Fmt::Bf16 ? double(simd::bf16_to_f32(h)) : double(simd::f16_to_f32(h)); }

// The thread pool of the test: plain std::thread, items handed out one at a time (what the shim's hostpar::parallel_for does).
const auto pfor = [](unsigned nt, int64_t items, const auto& fn) {
  std::atomic<int64_t> next{0};
  auto worker = [&] {
    for (;;) {
      const int64_t i = next.fetch_add(1);
      if (i >= items) break;
      fn(i);
    }
  };
  std::vector<std::thread> pool;
  for (unsigned t = 1; t < nt; ++t) pool.emplace_back(worker);
  worker();
  for (auto& t : pool) t.join();
};

struct Case {
  int64_t m, n, k, lda;   // lda: the stride between rows (tn) or columns (nn) of the stored operator
};

// One (target, format, shape, form); `special` plants a NaN (1), an infinity (2) or a zero row or column of the operator (3).
void run_case(const Target& t, Fmt f, bool tn, const Case& c, int special, std::mt19937& rng) {
  std::uniform_real_distribution<float> u(-1.f, 1.f);
  const int64_t lines = tn ? c.m : c.k, len = tn ? c.k : c.m;   // the operator is `lines` runs of `len` elements, lda apart
  std::vector<uint16_t> A(size_t(lines) * c.lda, 0), B(size_t(c.n) * c.k);
  auto a_at = [&](int64_t i, int64_t p) -> uint16_t& { return tn ? A[size_t(i) * c.lda + p] : A[size_t(p) * c.lda + i]; };
  for (int64_t i = 0; i < c.m; ++i)
    for (int64_t p = 0; p < c.k; ++p) a_at(i, p) = enc(f, u(rng) * (1.f + float(p % 5)));
  for (auto& b : B) b = enc(f, u(rng) * 2.f);
  const uint16_t inf_p = f == Fmt::Bf16 ? 0x7f80 : 0x7c00, nan_p = f == Fmt::Bf16 ? 0x7fc0 : 0x7e00;
  if (special == 1 && c.m > 1) a_at(1, c.k / 2) = nan_p;
  if (special == 2 && c.m > 2) { a_at(2, 0) = inf_p; for (int64_t j = 0; j < c.n; ++j) B[size_t(j) * c.k] = enc(f, 1.f); }
  if (special == 3) for (int64_t p = 0; p < c.k; ++p) a_at(0, p) = enc(f, 0.f);
  auto copy = [&](uint16_t* dst, int64_t first, int64_t count) {
    for (int64_t r = 0; r < count; ++r)
      for (int64_t e = 0; e < len; ++e) dst[size_t(r) * len + e] = A[size_t(first + r) * c.lda + e];
    return true;
  };
  const int64_t ldo = c.m + 3;   // a leading dimension above m: the cells between columns must stay as they were
  std::vector<float> out1(size_t(ldo) * c.n, -12345.f), out3(size_t(ldo) * c.n, -12345.f);
  const std::string where = std::string(t.name) + (f == Fmt::Bf16 ? " bf16" : " f16") + (tn ? " tn" : " nn") + " m=" + std::to_string(c.m) + " n=" + std::to_string(c.n) +
                            " k=" + std::to_string(c.k);
  for (unsigned threads : {1u, 3u}) {
    float* const out = threads == 1 ? out1.data() : out3.data();
    const bool ok = tn ? turbo_gemm16::gemm_tn(f, c.m, c.n, c.k, B.data(), copy, out, ldo, t.caps, threads, pfor)
                       : turbo_gemm16::gemm_nn(f, c.m, c.n, c.k, B.data(), copy, out, ldo, t.caps, threads, pfor);
    if (!ok) throw vtest::Failure(where + ": refused a runnable target");
  }
  if (std::memcmp(out1.data(), out3.data(), out1.size() * sizeof(float)) != 0) throw vtest::Failure(where + ": three threads gave other bits than one");
  for (int64_t j = 0; j < c.n; ++j) {
    for (int64_t i = c.m; i < ldo; ++i)
      if (out1[size_t(j) * ldo + i] != -12345.f) throw vtest::Failure(where + ": a cell outside the m rows was written");
    for (int64_t i = 0; i < c.m; ++i) {
      double s = 0, mag = 0;
      bool nan = false, pinf = false;
      for (int64_t p = 0; p < c.k; ++p) {
        const double a = dec(f, a_at(i, p)), b = dec(f, B[size_t(j) * c.k + p]);
        if (std::isnan(a) || std::isnan(b)) nan = true;
        else if (std::isinf(a * b)) pinf = true;
        s += a * b;
        mag += std::fabs(a * b);
      }
      const float g = out1[size_t(j) * ldo + i];
      const std::string at = where + " (" + std::to_string(i) + "," + std::to_string(j) + ")";
      if (nan) { if (!std::isnan(g)) throw vtest::Failure(at + ": a NaN operand did not give NaN"); continue; }
      if (pinf) { if (!(std::isinf(g) && g > 0)) throw vtest::Failure(at + ": +inf expected, got " + std::to_string(g)); continue; }
      const double bound = 4.0 * double(c.k) * 5.9604645e-8 * mag + 1e-30;
      if (!(std::fabs(double(g) - s) <= bound)) throw vtest::Failure(at + ": got " + std::to_string(g) + " want " + std::to_string(s) + " bound " + std::to_string(bound));
    }
  }
}

}  // namespace

VTEST(turbo_gemm16_every_target_form_shape_and_format) {
  std::mt19937 rng(11);
  std::vector<Case> cases;
  for (int64_t k : {1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 257, 1000})
    for (int64_t m : {1, 3, 5, 17, 33})
      for (int64_t n : {1, 2, 5}) cases.push_back({m, n, k, 0});
  cases.push_back({700, 3, 1024, 0});    // several row pieces (tn), several column pieces of a tall operator (nn)
  cases.push_back({1024, 17, 700, 0});
  cases.push_back({40000, 2, 9, 0});     // nn: a column longer than half a piece
  cases.push_back({9, 16, 300, 512});    // a stride above the run length (the callback gathers, as the shim's does)
  for (const Target& t : targets()) {
    if (!t.runnable) {
      std::printf("  skipped: target %s (not on this host)\n", t.name);
      continue;
    }
    size_t count = 0;
    for (Fmt f : {Fmt::Bf16, Fmt::F16})
      for (bool tn : {true, false})
        for (Case c : cases) {
          if (!c.lda) c.lda = tn ? c.k : c.m;
          else if (!tn) c.lda = std::max<int64_t>(c.lda, c.m);
          for (int special = 0; special <= 3; ++special) {
            run_case(t, f, tn, c, special, rng);
            ++count;
          }
        }
    std::printf("  %s: %zu cases within the bound, the same bits on one and three threads\n", t.name, count);
  }
}

// Without AVX2, FMA and F16C there is no kernel: the shims keep the exact path. A failing copy is reported.
VTEST(turbo_gemm16_needs_the_features_and_reports_a_failed_copy) {
  simd::turbo::Caps none{};
  VCHECK(!turbo_gemm16::available(none));
  VCHECK(turbo_gemm16::pick_axpy(Fmt::Bf16, none) == nullptr);
  VCHECK(turbo_gemm16::pick_dotd(none) == nullptr);
  VCHECK(turbo_gemm16::pick_rows4(Fmt::Bf16, none) == nullptr);
  VCHECK(turbo_gemm16::pick_rows4(Fmt::F16, simd::turbo::limit(simd::turbo::detect_hardware(), simd::turbo::CpuLevel::Avx2)) == nullptr);
  std::vector<uint16_t> B(64, 0x3f80);
  std::vector<float> out(6000);
  std::vector<double> outd(8);
  const auto ok_copy = [](uint16_t*, int64_t, int64_t) { return true; };
  VCHECK(!turbo_gemm16::gemm_tn(Fmt::Bf16, 1, 1, 8, B.data(), ok_copy, out.data(), 1, none, 1, pfor));
  VCHECK(!turbo_gemm16::gemm_nn(Fmt::F16, 1, 1, 8, B.data(), ok_copy, out.data(), 1, none, 1, pfor));
  VCHECK(!turbo_gemm16::gemm_tn_f32d(1, 1, 8, reinterpret_cast<const float*>(B.data()), [](float*, int64_t, int64_t) {}, outd.data(), 1, none, 1, pfor));
  const simd::turbo::Caps hw = simd::turbo::detect_hardware();
  if (!turbo_gemm16::available(hw)) return;
  const auto first_only = [](uint16_t*, int64_t first, int64_t) { return first == 0; };
  VCHECK(!turbo_gemm16::gemm_tn(Fmt::Bf16, 6000, 1, 64, B.data(), first_only, out.data(), 6000, hw, 1, pfor));
  VCHECK(!turbo_gemm16::gemm_nn(Fmt::Bf16, 6000, 1, 64, B.data(), first_only, out.data(), 6000, hw, 1, pfor));
}

// The sixteen E2M1 values and an FP8 table of this test's own; the scales are powers of two and E4M3-like values.
VTEST(turbo_gemm16_dequantises_every_byte_at_both_parities) {
  const float e2m1[16] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
  float t8[256];
  for (int i = 0; i < 256; ++i) t8[i] = float(i - 128) * 0.25f;
  std::vector<uint8_t> raw(256 + 80);
  for (size_t i = 0; i < raw.size(); ++i) raw[i] = uint8_t(i * 37 + 11);   // 37 is odd: every byte value appears in 256 consecutive bytes
  const float scales[7] = {1.f, 0.5f, 448.f, 0.001953125f, 1.75f, 3.f, 0.f};
  for (const Target& t : targets()) {
    if (!t.runnable) continue;
    size_t checked = 0;
    for (int block : {16, 32})
      for (size_t first : {size_t(0), size_t(1), size_t(32), size_t(33)})
        for (int64_t k : {1, 15, 16, 17, 31, 32, 33, 100, 512, 600}) {
          std::vector<float> dst(size_t(k) + 16, -77.f);
          const auto scale = [&](int64_t b) { return scales[(b + block) % 7]; };
          turbo_gemm16::dequant_fp4(raw.data(), first, k, block, e2m1, scale, dst.data(), t.caps);
          for (int64_t p = 0; p < k; ++p) {
            const size_t i = first + size_t(p);
            const float want = e2m1[(raw[i / 2] >> (4 * (i & 1))) & 15] * scale(p / block);
            VCHECK(std::memcmp(&dst[size_t(p)], &want, 4) == 0);
            ++checked;
          }
          VCHECK(dst[size_t(k)] == -77.f);
          if (first & 1) continue;
          std::fill(dst.begin(), dst.end(), -77.f);
          const int64_t k8 = std::min<int64_t>(k, 300);
          turbo_gemm16::dequant_fp8(raw.data() + first, k8, block, t8, scale, dst.data());
          for (int64_t p = 0; p < k8; ++p) {
            const float want = t8[raw[first + size_t(p)]] * scale(p / block);
            VCHECK(std::memcmp(&dst[size_t(p)], &want, 4) == 0);
          }
          VCHECK(dst[size_t(k8)] == -77.f);
        }
    std::printf("  %s: %zu dequantised values equal value * scale\n", t.name, checked);
  }
}

// Dequantised operands, double sums: bit for bit the double sum when every partial sum is exact, a rounding of it otherwise; classes kept.
VTEST(turbo_gemm16_double_sums_of_dequantised_operands) {
  std::mt19937 rng(5);
  const float vals[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  for (const Target& t : targets()) {
    if (!t.runnable || std::string(t.name) == "bf16") continue;   // two kernels: avx2 and avx512
    size_t count = 0;
    for (int64_t k : {1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 100, 4096})
      for (int64_t m : {1, 5, 70})
        for (int64_t n : {1, 3})
          for (int kind = 0; kind < 3; ++kind) {   // 0: exact small terms; 1: a wide range of magnitudes; 2: a NaN and an infinity
            std::vector<float> A(size_t(m) * k), B(size_t(n) * k);
            auto gen = [&] {
              const float v = vals[rng() % 8] * ((rng() & 1) ? -1.f : 1.f);
              if (kind == 0) return v * std::ldexp(1.f, int(rng() % 9) - 4);
              return v * std::ldexp(1.f, int(rng() % 61) - 30) * (1.f + float(rng() % 16) / 16.f);
            };
            for (auto& a : A) a = gen();
            for (auto& b : B) b = gen();
            if (kind == 2 && m > 1) { A[size_t(k) + size_t(k) / 2] = NAN; A[0] = INFINITY; B[0] = 2.f; for (int64_t j = 1; j < n; ++j) B[size_t(j) * k] = 1.f; }
            std::vector<double> out1(size_t(m) * n, -1.0), out3(size_t(m) * n, -2.0);
            const auto fill = [&](float* dst, int64_t r0, int64_t nr) { std::memcpy(dst, A.data() + size_t(r0) * k, size_t(nr) * k * sizeof(float)); };
            VCHECK(turbo_gemm16::gemm_tn_f32d(m, n, k, B.data(), fill, out1.data(), m, t.caps, 1, pfor));
            VCHECK(turbo_gemm16::gemm_tn_f32d(m, n, k, B.data(), fill, out3.data(), m, t.caps, 3, pfor));
            VCHECK(std::memcmp(out1.data(), out3.data(), out1.size() * sizeof(double)) == 0);
            for (int64_t j = 0; j < n; ++j)
              for (int64_t i = 0; i < m; ++i) {
                double s = 0, mag = 0;
                for (int64_t p = 0; p < k; ++p) {
                  const double term = double(A[size_t(i) * k + p]) * double(B[size_t(j) * k + p]);
                  s += term;
                  mag += std::fabs(term);
                }
                const double g = out1[size_t(j) * m + i];
                if (std::isnan(s)) VCHECK(std::isnan(g));
                else if (std::isinf(s)) VCHECK(g == s);
                else if (kind == 0) VCHECK(g == s);
                else VCHECK(std::fabs(g - s) <= 4.0 * double(k) * 1.1102230246251565e-16 * mag);
                ++count;
              }
          }
    std::printf("  %s: %zu double sums checked\n", t.name, count);
  }
}

// Patch 0054: rows4_bf16_dp_blocked (three rows at a time) gives rows4_bf16_dp's bits for every row count, length and kind of value: NaNs,
// infinities, denormals (which vdpbf16ps flushes), zeros of both signs, sums that overflow and sums that cancel. A NaN result is a NaN in
// both, but its sign and payload may differ: the compiler is free to swap the operands of the additions that end each output, and does so
// differently in the two functions (two NaNs added keep the first operand's). That is the class-only NaN rule of the header for every
// gemm_tn kernel; every other value is the same bits.
VTEST(turbo_gemm16_blocked_rows_same_bits_as_one_row_at_a_time) {
#if defined(__x86_64__) && defined(__GNUC__)
  const simd::turbo::Caps& hw = simd::turbo::detect_hardware();
  if (!(hw.avx2 && hw.fma && hw.f16c && hw.avx512bf16 && simd::turbo::cpu_level_of(hw) >= simd::turbo::CpuLevel::Bf16)) {
    std::printf("  skipped: no AVX512-BF16 on this host\n");
    return;
  }
  std::mt19937 rng(54);
  std::uniform_int_distribution<int> kind(0, 99);
  std::uniform_real_distribution<float> u(-1.f, 1.f);
  const auto value = [&](int flavour) -> uint16_t {
    const int c = kind(rng);
    if (flavour == 1) {   // the rare values, often
      if (c < 3) return 0x7fc0;
      if (c < 6) return c & 1 ? 0x7f80 : 0xff80;
      if (c < 20) return uint16_t((c & 1 ? 0x8000 : 0) | (rng() & 0x7f));   // denormals and zeros
      if (c < 30) return uint16_t((c & 1 ? 0x8000 : 0) | 0x7e00 | (rng() & 0x7f));   // near the top: products and sums overflow
      if (c < 40) return c & 1 ? 0x8000 : 0;
    }
    if (flavour == 2 && c < 50) return simd::f32_to_bf16_bits(c & 1 ? 1e30f : -1e30f);   // cancelling giants
    return simd::f32_to_bf16_bits(u(rng) * float(1 + c % 7));
  };
  size_t count = 0, nans = 0;
  for (int64_t k : {1, 2, 31, 32, 33, 63, 64, 65, 95, 96, 97, 128, 129, 200, 1000, 1024, 1025, 1056, 1088, 2048, 2880, 3105})
    for (int64_t nrows : {1, 2, 3, 4, 5, 6, 7, 8, 13, 18, 19, 20, 37})
      for (int flavour = 0; flavour < 3; ++flavour) {
        std::vector<uint16_t> A(size_t(nrows * k) + 64), x(size_t(4 * k) + 64);
        for (auto& a : A) a = value(flavour);
        for (auto& v : x) v = value(flavour);
        const int64_t ldo = nrows + 5;
        std::vector<float> o1(size_t(4 * ldo), -7.f), o2(size_t(4 * ldo), -7.f);
        turbo_gemm16::detail::rows4_bf16_dp(A.data(), k, nrows, x.data(), nullptr, o1.data(), ldo);
        turbo_gemm16::detail::rows4_bf16_dp_blocked(A.data(), k, nrows, x.data(), nullptr, o2.data(), ldo);
        for (size_t i = 0; i < o1.size(); ++i) {
          uint32_t b1, b2;
          std::memcpy(&b1, &o1[i], 4);
          std::memcpy(&b2, &o2[i], 4);
          if (b1 != b2 && !(std::isnan(o1[i]) && std::isnan(o2[i])))
            throw vtest::Failure("k=" + std::to_string(k) + " rows=" + std::to_string(nrows) + " flavour=" + std::to_string(flavour) + ": other bits");
          nans += b1 != b2;
        }
        ++count;
      }
  VCHECK(turbo_gemm16::pick_rows4(Fmt::Bf16, hw) == (std::getenv("VGPU_TURBO_GEMM16_BLOCKED") && std::getenv("VGPU_TURBO_GEMM16_BLOCKED")[0] == '0'
                                                         ? turbo_gemm16::Rows4Fn(turbo_gemm16::detail::rows4_bf16_dp)
                                                         : turbo_gemm16::Rows4Fn(turbo_gemm16::detail::rows4_bf16_dp_blocked)));
  std::printf("  %zu cases, the same bits (%zu NaN results with another sign or payload)\n", count, nans);
#endif
}

// Patch 0054: the FMA form of the four-column kernel (quads_bf16) against rows4_bf16_dp, bit for bit, on data at and across the edges of its
// gate, and the quads must have gone the way the gate says: 0 random values, 1 zeros of both signs, 2 the smallest exponents adding up to
// 142 exactly (products of 2^-126) with cancelling pairs, 3 adding up to 141 (vdpbf16ps), 4 a denormal in A (the whole block by vdpbf16ps),
// 5 an infinity or NaN in one column (that quad by vdpbf16ps), 6 the largest exponents adding up to 380 with sums that overflow, 7 to 381.
VTEST(turbo_gemm16_fma_form_same_bits_as_vdpbf16ps) {
#if defined(__x86_64__) && defined(__GNUC__)
  const simd::turbo::Caps& hw = simd::turbo::detect_hardware();
  if (!(hw.avx2 && hw.fma && hw.f16c && hw.avx512bf16 && simd::turbo::cpu_level_of(hw) >= simd::turbo::CpuLevel::Bf16)) {
    std::printf("  skipped: no AVX512-BF16 on this host\n");
    return;
  }
  std::mt19937 rng(540);
  const auto bf = [](int sign, int e, int mant) { return uint16_t((sign ? 0x8000 : 0) | (e << 7) | (mant & 0x7f)); };
  size_t count = 0, quads_fma = 0, quads_dp = 0;
  for (int64_t k : {1, 2, 31, 32, 33, 63, 64, 65, 96, 100, 1024, 1056, 1088, 2047, 2112, 3105})
    for (int64_t nrows : {1, 2, 3, 4, 5, 7, 11, 16, 17, 25})
      for (int flavour = 0; flavour < 8; ++flavour) {
        const int64_t n4 = (k + nrows) % 2 ? 8 : 4;
        std::vector<uint16_t> A(size_t(nrows * k) + 64), B(size_t(n4 * k) + 64);
        const auto value = [&](bool is_a) -> uint16_t {
          const int c = int(rng() % 100);
          const int sign = int(rng() & 1), mant = int(rng());
          switch (flavour) {
            case 1: if (c < 30) return bf(sign, 0, 0); break;
            case 2: case 3: return bf(sign, (is_a ? 70 : (flavour == 2 ? 72 : 71)) + c % 3, c < 50 ? mant : 0);
            case 6: case 7: return bf(c < 90 ? 0 : sign, is_a ? 188 - c % 2 : (flavour == 6 ? 192 : 193) - c % 3, mant);
            default: break;
          }
          return simd::f32_to_bf16_bits(std::uniform_real_distribution<float>(-1.f, 1.f)(rng) * float(1 + c % 7));
        };
        for (auto& a : A) a = value(true);
        for (auto& b : B) b = value(false);
        if (flavour == 2 || flavour == 3) {   // the edge itself in every block and quad, and pairs that cancel to the smallest sums
          A[0] = bf(0, 70, 0);
          for (int64_t q = 0; q < n4; ++q) B[size_t(q * k)] = bf(0, flavour == 2 ? 72 : 71, 0);
          if (k > 1) A[1] = bf(1, 70, 0);
        }
        if (flavour == 6 || flavour == 7) {   // the largest exponents in every block and quad
          A[0] = bf(0, 188, 0x7f);
          for (int64_t q = 0; q < n4; ++q) B[size_t(q * k)] = bf(0, flavour == 6 ? 192 : 193, 0x7f);
        }
        if (flavour == 4) A[size_t(rng() % (nrows * k))] = bf(int(rng() & 1), 0, 1 + int(rng() % 127));
        if (flavour == 5) B[size_t(k + int64_t(rng() % k))] = rng() & 1 ? uint16_t(0x7f80) : uint16_t(0x7fc1);
        const int64_t ldo = nrows + 3;
        std::vector<float> o1(size_t(n4 * ldo), -7.f), o2(size_t(n4 * ldo), -7.f);
        for (int64_t j = 0; j < n4; j += 4) turbo_gemm16::detail::rows4_bf16_dp(A.data(), k, nrows, B.data() + j * k, nullptr, o1.data() + j * ldo, ldo);
        const uint64_t f0 = turbo_gemm16::detail::twin16_quads().load(), d0 = turbo_gemm16::detail::dp16_quads().load();
        std::vector<turbo_gemm16::detail::ERange16> xr;
        turbo_gemm16::detail::quad_ranges(B.data(), k, n4, &xr);
        turbo_gemm16::detail::quads_bf16(turbo_gemm16::detail::rows4_bf16_dp, A.data(), k, nrows, B.data(), xr.data(), n4, o2.data(), ldo);
        const uint64_t f = turbo_gemm16::detail::twin16_quads().load() - f0, d = turbo_gemm16::detail::dp16_quads().load() - d0;
        const std::string where = "k=" + std::to_string(k) + " rows=" + std::to_string(nrows) + " flavour=" + std::to_string(flavour);
        if (std::memcmp(o1.data(), o2.data(), o1.size() * sizeof(float)) != 0) throw vtest::Failure(where + ": other bits");
        const uint64_t quads = uint64_t(n4 / 4);
        const uint64_t want_fma = flavour == 3 || flavour == 4 || flavour == 7 ? 0 : flavour == 5 ? quads - 1 : quads;
        if (f != want_fma || f + d != quads)
          throw vtest::Failure(where + ": " + std::to_string(f) + " quads in the FMA form, " + std::to_string(d) + " with vdpbf16ps");
        quads_fma += f, quads_dp += d, ++count;
      }
  std::printf("  %zu cases, the same bits; %zu column quads in the FMA form, %zu with vdpbf16ps\n", count, quads_fma, quads_dp);
#endif
}

VTEST_MAIN
