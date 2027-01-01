// tools/turbo-error cases for round 30 part J (patch 0109, docs/cpuamx-r30.md): the 16-bit matrix products of the cuBLAS / cuBLASLt shims.
//
// gemm16.amx_f16, gemm16.amx_bf16: at a level whose caps reach AMX (the bf16 level on an AMX host with the tile permission) the tile product
// turbo_amx::gemm16 (what VGPU_TURBO_AMX=1 runs); at every other level the product that runs there instead, turbo_gemm16::gemm_tn (the
// AVX-512 / AVX2 kernels: the fallback row). The reference is the f64 sum; the error is measured in units of k 2^-23 sum |a b| (the sample
// handed over is (1.0, 1.0 + error / (k sum |a b|)), whose "ulp" is that unit), so turbo_gemm16's bound 4 k 2^-24 sum |a b| is max_ulp 2.
// An operand with an infinity or a NaN must be refused by the tile product (it returns false): a product taken counts as a failure.
// gemm16.nn_rows: VGPU_TURBO_NN_ROWS's gemm_nn on 16 threads (rows shared out) against the same product on one thread: bit for bit (max_ulp 0).
// The switch is set here, before this process's first gemm_nn (it is read once); no other case calls gemm_nn.
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "turbo_error.hpp"
#include "vgpu/simd/fp16.hpp"
#include "vgpu/simd/turbo_amx.hpp"
#include "vgpu/simd/turbo_gemm16.hpp"

namespace {

using turbo_error::Acc;
using turbo_error::Target;
using vgpu::turbo_gemm16::Fmt;

uint16_t enc(Fmt f, float v) { return f == Fmt::Bf16 ? vgpu::simd::f32_to_bf16_bits(v) : vgpu::simd::f32_to_f16_bits(v); }
double dec(Fmt f, uint16_t h) { return f == Fmt::Bf16 ? double(vgpu::simd::bf16_to_f32(h)) : double(vgpu::simd::f16_to_f32(h)); }

const auto serial = [](unsigned, int64_t items, const auto& fn) {
  for (int64_t i = 0; i < items; ++i) fn(i);
};

template <int FMT>
void amx(Acc& a, const Target& t) {
  constexpr Fmt f = FMT ? Fmt::Bf16 : Fmt::F16;
  if (!vgpu::turbo_gemm16::available(t.caps)) return a.skip("needs AVX2, FMA and F16C");
  const bool tiles = vgpu::turbo_amx::usable_without_switch(t.caps);
  std::mt19937 rng(0x30a + FMT);
  std::uniform_real_distribution<float> u(-1.f, 1.f);
  std::uniform_int_distribution<int> ex(f == Fmt::F16 ? -14 : -40, f == Fmt::F16 ? 6 : 40);
  std::uniform_int_distribution<int> dim(16, 80), kk(1, 300);
  for (int iter = 0; iter < 60; ++iter) {
    const int64_t m = dim(rng), n = dim(rng), k = iter % 10 == 9 ? 1024 : kk(rng);
    const bool rows_a = tiles ? (iter & 1) : true;   // (gemm_tn takes op(A) by rows)
    const int special = iter % 15 == 7 ? 1 + (iter / 15) % 2 : 0;   // 1: a NaN in A, 2: an infinity in B
    std::vector<uint16_t> A(size_t(m) * k), B(size_t(n) * k);
    auto at = [&](int64_t i, int64_t p) -> uint16_t& { return rows_a ? A[size_t(i) * k + p] : A[size_t(p) * m + i]; };
    for (int64_t i = 0; i < m; ++i)
      for (int64_t p = 0; p < k; ++p) at(i, p) = enc(f, std::ldexp(u(rng), ex(rng)));
    for (auto& b : B) b = enc(f, std::ldexp(u(rng), ex(rng)));
    if (special == 1) at(m / 2, k / 2) = f == Fmt::Bf16 ? 0x7fc0 : 0x7e00;
    if (special == 2) B[0] = f == Fmt::Bf16 ? 0x7f80 : 0x7c00;
    std::vector<float> out(size_t(m) * n);
    bool ok;
    if (tiles) {
      const uint64_t before = vgpu::turbo_amx::stats().products.load();
      ok = vgpu::turbo_amx::gemm16(f, rows_a, m, n, k, A.data(), rows_a ? k : m, B.data(), out.data(), m, t.caps, 4);
      if (special) {
        if (ok) a.add(1.0, 1.0, 2.0);   // an infinity or a NaN taken: a failure
        continue;
      }
      if (ok && vgpu::turbo_amx::stats().products.load() == before) a.add(1.0, 1.0, 2.0);   // (the tile product must have run)
    } else {
      if (special) continue;   // (the fallback's class rules are turbo_gemm16's own test)
      ok = vgpu::turbo_gemm16::gemm_tn(
          f, m, n, k, B.data(), [&](uint16_t* d, int64_t r0, int64_t nr) { std::memcpy(d, A.data() + size_t(r0) * k, size_t(nr) * k * 2); return true; },
          out.data(), m, t.caps, 1, serial);
    }
    if (!ok) return a.skip("the product was refused");
    for (int64_t j = 0; j < n; ++j)
      for (int64_t i = 0; i < m; ++i) {
        double s = 0, mag = 0;
        for (int64_t p = 0; p < k; ++p) {
          const double ab = dec(f, at(i, p)) * dec(f, B[size_t(j) * k + p]);
          s += ab;
          mag += std::fabs(ab);
        }
        const double got = out[size_t(j) * m + i], size = double(k) * mag;
        if (std::isfinite(got) && size > 0 && std::isfinite(size)) a.add(s, 1.0, 1.0 + (got - s) / size);
        else a.add(s, s, got);
      }
  }
}

void nn_rows(Acc& a, const Target& t) {
  if (!vgpu::turbo_gemm16::available(t.caps)) return a.skip("needs AVX2, FMA and F16C");
  ::setenv("VGPU_TURBO_NN_ROWS", "1", 1);
  if (!vgpu::turbo_gemm16::nn_rows_on()) return a.skip("VGPU_TURBO_NN_ROWS was read before this case");
  std::mt19937 rng(0x30b);
  std::uniform_real_distribution<float> u(-1.f, 1.f);
  for (Fmt f : {Fmt::F16, Fmt::Bf16})
    for (int64_t m : {256, 1000, 4099})
      for (int64_t n : {1, 3}) {
        const int64_t k = 512;
        std::vector<uint16_t> A(size_t(m) * k), B(size_t(n) * k);
        for (auto& x : A) x = enc(f, u(rng));
        for (auto& x : B) x = enc(f, u(rng));
        auto copy = [&](uint16_t* d, int64_t p0, int64_t np) { std::memcpy(d, A.data() + size_t(p0) * m, size_t(np) * m * 2); return true; };
        std::vector<float> o1(size_t(m) * n), o16(o1);
        const auto pool = [](unsigned, int64_t items, const auto& fn) { for (int64_t i = 0; i < items; ++i) fn(i); };
        if (!vgpu::turbo_gemm16::gemm_nn(f, m, n, k, B.data(), copy, o1.data(), m, t.caps, 1, pool) ||
            !vgpu::turbo_gemm16::gemm_nn(f, m, n, k, B.data(), copy, o16.data(), m, t.caps, 16, pool))
          return a.skip("the product was refused");
        for (size_t i = 0; i < o1.size(); ++i) a.add_f32(float(i), o1[i], o16[i]);
      }
}

turbo_error::Register r_amx_f16("gemm16.amx_f16", turbo_error::Fmt::F32, {.max_ulp = 2}, amx<0>);
turbo_error::Register r_amx_bf16("gemm16.amx_bf16", turbo_error::Fmt::F32, {.max_ulp = 2}, amx<1>);
turbo_error::Register r_nn_rows("gemm16.nn_rows", turbo_error::Fmt::F32, {.max_ulp = 0}, nn_rows);

}  // namespace
