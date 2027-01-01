// Round 30 part J (patch 0109, docs/cpuamx-r30.md): the two switches of the card-less matrix products.
//
// VGPU_TURBO_NN_ROWS=1: gemm_nn and gemm_nn_view share the rows of a product with fewer columns than threads out between Pool threads. The
// result must be the bits of one thread (the old split) at every target, for every shape (tails of every vector width, row counts that are
// not a multiple of 16, operators that cross gemm_nn's pieces), and every row must be covered once.
// VGPU_TURBO_AMX=1: turbo_amx::gemm16 against double sums, within turbo_gemm16's bound 4 k 2^-24 sum |terms|, both formats, both operand
// layouts; the bits of one thread on 16 threads; cells outside the m rows untouched; an infinity or a NaN refused (false); shapes under 16
// refused. On a host without AMX (or without the tile permission) the AMX test says it is skipped.
// The switches are set before any product is made (they are read once): this binary runs the switched paths.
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
#include "vgpu/simd/turbo_amx.hpp"
#include "vgpu/simd/turbo_gemm16.hpp"
#include "vgpu/simd/turbo_gemm16_view.hpp"
#include "vtest.hpp"

using namespace vgpu;
using turbo_gemm16::Fmt;

namespace {
const int kSwitches = (::setenv("VGPU_TURBO_NN_ROWS", "1", 1), ::setenv("VGPU_TURBO_AMX", "1", 1), 0);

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
}  // namespace

// (gemm_nn_view's header refers to the runtime's view; no device pointer is ever handed over here)
bool vgpu_turbo_with_device_view_v1(const void*, size_t, void (*)(void*, const vgpu::MemoryManager::ViewPiece*, size_t), void*) { return false; }

VTEST(nn_rows_switch_and_parts) {
  VCHECK(kSwitches == 0);
  VCHECK(turbo_gemm16::nn_rows_switch("1"));
  VCHECK(!turbo_gemm16::nn_rows_switch("0") && !turbo_gemm16::nn_rows_switch("") && !turbo_gemm16::nn_rows_switch(nullptr) && !turbo_gemm16::nn_rows_switch("11"));
  VCHECK(turbo_gemm16::nn_rows_on());
  VCHECK(turbo_gemm16::nn_row_parts(false, 1024, 1, 1024, 16) == 0);   // off
  VCHECK(turbo_gemm16::nn_row_parts(true, 1024, 1, 1024, 1) == 0);     // one thread
  VCHECK(turbo_gemm16::nn_row_parts(true, 1024, 16, 1024, 16) == 0);   // as many columns as threads: the old split
  VCHECK(turbo_gemm16::nn_row_parts(true, 1024, 1, 1024, 16) == 4);   // at most VGPU_TURBO_NN_ROWS_PARTS (default 4)
  VCHECK(turbo_gemm16::nn_row_parts(true, 1024, 3, 1024, 16) == 4);
  VCHECK(turbo_gemm16::nn_row_parts(true, 100, 1, 1024, 16) == 0);    // under 128 rows: one part of 64 at the least
  VCHECK(turbo_gemm16::nn_row_parts(true, 1024, 1, 40, 16) == 0);     // under 64 Ki elements
  for (int64_t m : {1, 15, 16, 17, 100, 1000, 1037, 4096, 50001})
    for (int64_t parts : {2, 3, 5, 16, 64}) {
      int64_t next = 0;
      for (int64_t r = 0; r < parts; ++r) {
        int64_t i0, i1;
        turbo_gemm16::nn_row_range(m, parts, r, &i0, &i1);
        VCHECK(i0 == next || (i0 == m && i1 == m));
        VCHECK(i0 % 16 == 0 || i0 == m);
        next = i1;
      }
      VCHECK(next == m);
    }
}

// Rows shared out: the bits of one thread, at every target, nn and nn_view.
VTEST(nn_rows_same_bits_as_one_thread) {
  std::mt19937 rng(30);
  std::uniform_real_distribution<float> u(-1.f, 1.f);
  size_t count = 0;
  for (const Target& t : targets()) {
    if (!t.runnable) {
      std::printf("  [ SKIP ] target %s (not on this host)\n", t.name);
      continue;
    }
    for (Fmt f : {Fmt::Bf16, Fmt::F16})
      for (int64_t m : {64, 129, 1000, 1037, 4096})
        for (int64_t k : {7, 64, 300, 1024})
          for (int64_t n : {1, 2, 3}) {
            if (m * k < 65536 && !(m == 64 && k == 7)) continue;   // (rows are shared only from 64 Ki elements; one small shape stays as a control)
            std::vector<uint16_t> A(size_t(m) * k), B(size_t(n) * k);
            for (auto& a : A) a = enc(f, u(rng));
            for (auto& b : B) b = enc(f, u(rng) * 2.f);
            if (count % 7 == 3) A[size_t(k / 2) * m + m / 2] = f == Fmt::Bf16 ? 0x7fc0 : 0x7e00;   // a NaN now and then
            auto copy = [&](uint16_t* dst, int64_t first, int64_t lines) {
              std::memcpy(dst, A.data() + size_t(first) * m, size_t(lines) * m * 2);
              return true;
            };
            const int64_t ldo = m + 5;
            std::vector<float> o1(size_t(ldo) * n, -7.f), o16(o1), v1(o1), v16(o1);
            VCHECK(turbo_gemm16::gemm_nn(f, m, n, k, B.data(), copy, o1.data(), ldo, t.caps, 1, pfor));
            VCHECK(turbo_gemm16::gemm_nn(f, m, n, k, B.data(), copy, o16.data(), ldo, t.caps, 16, pfor));
            const turbo_gemv::Piece pc{reinterpret_cast<const uint8_t*>(A.data()), uint64_t(A.size()) * 2, 0};
            VCHECK(turbo_gemm16::gemm_nn_view(f, m, n, k, m, B.data(), &pc, 1, v1.data(), ldo, t.caps, 1, pfor));
            VCHECK(turbo_gemm16::gemm_nn_view(f, m, n, k, m, B.data(), &pc, 1, v16.data(), ldo, t.caps, 16, pfor));
            const std::string where = std::string(t.name) + (f == Fmt::Bf16 ? " bf16" : " f16") + " m=" + std::to_string(m) + " n=" + std::to_string(n) + " k=" + std::to_string(k);
            if (std::memcmp(o1.data(), o16.data(), o1.size() * 4) != 0) throw vtest::Failure(where + ": gemm_nn on 16 threads gave other bits than one");
            if (std::memcmp(v1.data(), v16.data(), v1.size() * 4) != 0) throw vtest::Failure(where + ": gemm_nn_view on 16 threads gave other bits than one");
            if (std::memcmp(o1.data(), v1.data(), o1.size() * 4) != 0) throw vtest::Failure(where + ": gemm_nn_view gave other bits than gemm_nn");
            for (int64_t j = 0; j < n; ++j)
              for (int64_t i = m; i < ldo; ++i)
                if (o16[size_t(j) * ldo + i] != -7.f) throw vtest::Failure(where + ": a cell outside the m rows was written");
            ++count;
          }
  }
  std::printf("  %zu shapes: 16 threads gave the bits of one\n", count);
}

namespace {
// One AMX product against double sums. kind: 0 plain, 1 a NaN in A, 2 an infinity in B, 3 halves with subnormal and large values.
void amx_case(const simd::turbo::Caps& caps, Fmt f, bool rows_a, int64_t m, int64_t n, int64_t k, int kind, std::mt19937& rng, double* worst) {
  std::uniform_real_distribution<float> u(-1.f, 1.f);
  std::uniform_int_distribution<int> e(-20, 10);
  const int64_t lda = rows_a ? k + 3 : m + 3;
  std::vector<uint16_t> A(size_t(rows_a ? m : k) * lda, 0), B(size_t(n) * k);
  auto a_at = [&](int64_t i, int64_t p) -> uint16_t& { return rows_a ? A[size_t(i) * lda + p] : A[size_t(p) * lda + i]; };
  for (int64_t i = 0; i < m; ++i)
    for (int64_t p = 0; p < k; ++p) a_at(i, p) = enc(f, kind == 3 && f == Fmt::F16 ? std::ldexp(u(rng), e(rng)) : u(rng) * (1.f + float(p % 5)));
  for (auto& b : B) b = enc(f, kind == 3 && f == Fmt::F16 ? std::ldexp(u(rng), e(rng)) : u(rng) * 2.f);
  if (kind == 1) a_at(m / 2, k / 2) = f == Fmt::Bf16 ? 0x7fc0 : 0x7e00;
  if (kind == 2) B[size_t(n - 1) * k] = f == Fmt::Bf16 ? 0x7f80 : 0x7c00;
  const int64_t ldo = m + 3;
  std::vector<float> o1(size_t(ldo) * n, -7.f), o16(o1);
  const std::string where = std::string(f == Fmt::Bf16 ? "bf16" : "f16") + (rows_a ? " rows" : " cols") + " m=" + std::to_string(m) + " n=" + std::to_string(n) +
                            " k=" + std::to_string(k) + " kind=" + std::to_string(kind);
  const bool ok1 = turbo_amx::gemm16(f, rows_a, m, n, k, A.data(), lda, B.data(), o1.data(), ldo, caps, 1);
  const bool ok16 = turbo_amx::gemm16(f, rows_a, m, n, k, A.data(), lda, B.data(), o16.data(), ldo, caps, 16);
  if (kind == 1 || kind == 2) {
    if (ok1 || ok16) throw vtest::Failure(where + ": an infinity or a NaN was taken");
    return;
  }
  if (!ok1 || !ok16) throw vtest::Failure(where + ": refused");
  if (std::memcmp(o1.data(), o16.data(), o1.size() * 4) != 0) throw vtest::Failure(where + ": 16 threads gave other bits than one");
  for (int64_t j = 0; j < n; ++j) {
    for (int64_t i = m; i < ldo; ++i)
      if (o1[size_t(j) * ldo + i] != -7.f) throw vtest::Failure(where + ": a cell outside the m rows was written");
    for (int64_t i = 0; i < m; ++i) {
      double s = 0, mag = 0;
      for (int64_t p = 0; p < k; ++p) {
        const double ab = dec(f, a_at(i, p)) * dec(f, B[size_t(j) * k + p]);
        s += ab;
        mag += std::fabs(ab);
      }
      const double unit = double(k) * 5.9604645e-8 * mag + 1e-30;   // k 2^-24 sum |terms|: the bound is 4 of these
      const double err = std::fabs(double(o1[size_t(j) * ldo + i]) - s) / unit;
      if (err > *worst) *worst = err;
      if (!(err <= 4.0)) throw vtest::Failure(where + " (" + std::to_string(i) + "," + std::to_string(j) + "): error " + std::to_string(err) + " x k 2^-24 sum|terms|");
    }
  }
}
}  // namespace

VTEST(amx_products_within_the_bound_and_thread_independent) {
  const simd::turbo::Caps& hw = simd::turbo::detect_hardware();
  VCHECK(turbo_amx::switch_on("1") && !turbo_amx::switch_on("0") && !turbo_amx::switch_on(nullptr));
  VCHECK(turbo_amx::amx_on());
  // the levels below bf16 never take AMX (their rows are the AVX-512 / AVX2 fallback)
  VCHECK(!turbo_amx::usable(simd::turbo::limit(hw, simd::turbo::CpuLevel::Avx512)));
  VCHECK(!turbo_amx::gemm16(Fmt::F16, true, 64, 64, 64, nullptr, 64, nullptr, nullptr, 64, simd::turbo::limit(hw, simd::turbo::CpuLevel::Avx512), 1));
  if (!turbo_amx::usable(hw)) {
    std::printf("  [ SKIP ] no AMX here (hardware %d, permission %d): the AMX products are not tested on this host\n", int(turbo_amx::hardware()),
                turbo_amx::hardware() ? turbo_amx::permission() : 0);
    return;
  }
  VCHECK(!turbo_amx::gemm16(Fmt::F16, true, 15, 64, 64, nullptr, 64, nullptr, nullptr, 64, hw, 1));   // under 16 rows
  VCHECK(!turbo_amx::gemm16(Fmt::F16, true, 64, 15, 64, nullptr, 64, nullptr, nullptr, 64, hw, 1));   // under 16 columns
  std::mt19937 rng(0x109);
  size_t count = 0;
  double worst = 0;
  for (Fmt f : {Fmt::Bf16, Fmt::F16})
    for (bool rows_a : {true, false})
      for (int64_t m : {16, 17, 31, 33, 100})
        for (int64_t n : {16, 18, 47})
          for (int64_t k : {1, 15, 16, 17, 33, 100, 1024})
            for (int kind = 0; kind <= 3; ++kind) {
              amx_case(hw, f, rows_a, m, n, k, kind, rng, &worst);
              ++count;
            }
  amx_case(hw, Fmt::F16, false, 1024, 128, 1024, 0, rng, &worst);   // a mini-B prefill product
  amx_case(hw, Fmt::Bf16, true, 576, 256, 576, 0, rng, &worst);
  std::printf("  %zu AMX products: within the bound (worst %.4f of k 2^-24 sum|terms|, the bound is 4), 16 threads = 1 thread, specials refused\n", count + 2, worst);
}

VTEST_MAIN
