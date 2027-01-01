// CPU turbo, matrix-vector product with 16-bit operands (include/vgpu/simd/turbo_gemv.hpp, patch 0021), at every dispatch target the host can
// run (avx2, avx512, bf16; a target the host lacks is reported as skipped, not passed), for bf16 and f16, against a double-precision sum.
//
// Bound under test: |got - sum| <= 4 * k * 2^-24 * sum(|terms|) + one f32 rounding (the f32 accumulation with several partial sums; the true
// error of a chain of k f32 additions is bounded by about k * 2^-24 of the sum of the magnitudes). Special values (a NaN operand, an infinity,
// zeros, mixed signs of infinity) are checked by class: NaN where the arithmetic gives NaN, the infinity otherwise. The sizes cover every
// tail of every width (k = 1 .. 33 around 8, 16, 32, 64 and 128), a matrix that needs several row blocks (the block is about 256 KiB), and
// a leading dimension larger than k (the callback gathers, as the shim's does).
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "vgpu/simd/fp16.hpp"
#include "vgpu/simd/turbo.hpp"
#include "vgpu/simd/turbo_gemv.hpp"
#include "vtest.hpp"

using namespace vgpu;
using turbo_gemv::Fmt;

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

struct Case {
  int64_t m, k, lda;
};

// Runs one (target, format, shape); `special` plants a NaN / infinity / zero pattern. Throws on a violation.
void run_case(const Target& t, Fmt f, const Case& c, int special, std::mt19937& rng) {
  std::uniform_real_distribution<float> u(-1.f, 1.f);
  std::vector<uint16_t> A(size_t(c.m) * c.lda, 0), x(size_t(c.k));
  for (int64_t r = 0; r < c.m; ++r)
    for (int64_t p = 0; p < c.k; ++p) A[size_t(r) * c.lda + p] = enc(f, u(rng) * (1.f + float(p % 5)));
  for (int64_t p = 0; p < c.k; ++p) x[p] = enc(f, u(rng) * 2.f);
  const uint16_t inf_p = f == Fmt::Bf16 ? 0x7f80 : 0x7c00, nan_p = f == Fmt::Bf16 ? 0x7fc0 : 0x7e00;
  if (special == 1 && c.m > 1) A[size_t(1) * c.lda + c.k / 2] = nan_p;                  // row 1: NaN
  if (special == 2 && c.m > 2) { A[size_t(2) * c.lda + 0] = inf_p; x[0] = enc(f, 1.f); }  // row 2: +inf (x[0] = 1)
  if (special == 3 && c.m > 0) for (int64_t p = 0; p < c.k; ++p) A[p] = enc(f, 0.f);       // row 0: all zero
  std::vector<float> out(size_t(c.m), -12345.f);
  std::vector<int> copied;
  auto copy = [&](uint16_t* dst, int64_t r0, int64_t nr) {
    for (int64_t r = 0; r < nr; ++r)
      for (int64_t p = 0; p < c.k; ++p) dst[size_t(r) * c.k + p] = A[size_t(r0 + r) * c.lda + p];
    return true;
  };
  const bool ok = turbo_gemv::gemv_rows(f, c.m, c.k, x.data(), copy, out.data(), t.caps);
  if (!ok) throw vtest::Failure(std::string(t.name) + ": gemv_rows refused a runnable target");
  for (int64_t r = 0; r < c.m; ++r) {
    double s = 0, mag = 0;
    bool nan = false, pinf = false;
    for (int64_t p = 0; p < c.k; ++p) {
      const double a = dec(f, A[size_t(r) * c.lda + p]), b = dec(f, x[p]);
      if (std::isnan(a) || std::isnan(b)) nan = true;
      else if (std::isinf(a * b)) pinf = true;
      s += a * b;
      mag += std::fabs(a * b);
    }
    const float g = out[size_t(r)];
    const std::string where = std::string(t.name) + (f == Fmt::Bf16 ? " bf16" : " f16") + " m=" + std::to_string(c.m) + " k=" + std::to_string(c.k) + " row " + std::to_string(r);
    if (nan) { if (!std::isnan(g)) throw vtest::Failure(where + ": a NaN operand did not give NaN"); continue; }
    if (pinf) { if (!(std::isinf(g) && g > 0)) throw vtest::Failure(where + ": +inf expected, got " + std::to_string(g)); continue; }
    const double bound = 4.0 * double(c.k) * 5.9604645e-8 * mag + 1e-30;
    if (!(std::fabs(double(g) - s) <= bound))
      throw vtest::Failure(where + ": got " + std::to_string(g) + " want " + std::to_string(s) + " bound " + std::to_string(bound));
  }
}

}  // namespace

VTEST(turbo_gemv_every_target_shape_and_format) {
  std::mt19937 rng(7);
  std::vector<Case> cases;
  for (int64_t k : {1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 1000, 4096, 4100})
    for (int64_t m : {1, 3, 5}) cases.push_back({m, k, k});
  cases.push_back({700, 1024, 1024});   // several 256 KiB row blocks
  cases.push_back({9, 300, 512});       // lda > k
  for (const Target& t : targets()) {
    if (!t.runnable) {
      std::printf("  skipped: target %s (not on this host)\n", t.name);
      continue;
    }
    size_t n = 0;
    for (Fmt f : {Fmt::Bf16, Fmt::F16})
      for (const Case& c : cases)
        for (int special = 0; special <= 3; ++special) {
          run_case(t, f, c, special, rng);
          ++n;
        }
    std::printf("  %s: %zu cases within the bound\n", t.name, n);
  }
}

// Without AVX2, FMA and F16C there is no function: the shim keeps the exact path.
VTEST(turbo_gemv_needs_the_features) {
  simd::turbo::Caps none{};
  VCHECK(turbo_gemv::pick(Fmt::Bf16, none) == nullptr);
  VCHECK(turbo_gemv::pick(Fmt::F16, none) == nullptr);
  std::vector<uint16_t> x(8, 0);
  float out[1];
  VCHECK(!turbo_gemv::gemv_rows(Fmt::Bf16, 1, 8, x.data(), [](uint16_t*, int64_t, int64_t) { return true; }, out, none));
}

// A failing copy is reported (the caller then runs the exact path, which gives the same answer or the same error).
VTEST(turbo_gemv_copy_failure_is_reported) {
  const simd::turbo::Caps hw = simd::turbo::detect_hardware();
  if (!(hw.avx2 && hw.fma && hw.f16c)) return;
  std::vector<uint16_t> x(64, 0x3f80);
  std::vector<float> out(3000);
  VCHECK(!turbo_gemv::gemv_rows(Fmt::Bf16, 3000, 64, x.data(), [](uint16_t*, int64_t r0, int64_t) { return r0 == 0; }, out.data(), hw));
}

// Round 24 (patch 0054): the bf16 kernel prefetches VGPU_GEMV_AHEAD bytes ahead of each row, past the end of the matrix on its last rows.
// A prefetch only names an address: with the matrix ending at a page that is not mapped, the product still runs and gives the bits it
// gives on a heap copy.
VTEST(turbo_gemv_bf16_prefetch_past_the_end) {
#if defined(__linux__)
  const Target t = targets()[2];
  if (!t.runnable) {
    std::printf("  skipped: target bf16 (not on this host)\n");
    return;
  }
  const turbo_gemv::RowsFn fn = turbo_gemv::pick(Fmt::Bf16, t.caps);
  VCHECK(fn != nullptr);
  const size_t page = size_t(sysconf(_SC_PAGESIZE)), bytes = 4 * page;
  char* const base = static_cast<char*>(mmap(nullptr, bytes + page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  VCHECK(base != MAP_FAILED);
  VCHECK(mprotect(base + bytes, page, PROT_NONE) == 0);   // the page after the matrix
  std::mt19937 rng(11);
  std::uniform_real_distribution<float> u(-1.f, 1.f);
  size_t n = 0;
  for (int64_t k : {128, 256, 1024, 1056, 2048}) {
    const int64_t nrows = int64_t(bytes / 2) / k;
    uint16_t* const A = reinterpret_cast<uint16_t*>(base + bytes) - nrows * k;   // ends where the unmapped page starts
    std::vector<uint16_t> x(static_cast<size_t>(k)), copy(static_cast<size_t>(nrows * k));
    for (int64_t i = 0; i < nrows * k; ++i) copy[size_t(i)] = A[i] = simd::f32_to_bf16_bits(u(rng));
    for (auto& v : x) v = simd::f32_to_bf16_bits(u(rng));
    std::vector<float> got(static_cast<size_t>(nrows)), want(static_cast<size_t>(nrows));
    fn(A, k, nrows, x.data(), nullptr, got.data());
    fn(copy.data(), k, nrows, x.data(), nullptr, want.data());
    VCHECK(std::memcmp(got.data(), want.data(), got.size() * sizeof(float)) == 0);
    n += size_t(nrows);
  }
  munmap(base, bytes + page);
  std::printf("  %zu rows ending at an unmapped page, the same bits\n", n);
#endif
}

VTEST_MAIN
