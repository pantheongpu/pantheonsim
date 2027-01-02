// tools/turbo-error cases for the turbo tensor sums (src/simd/lanes_turbo_tensor.cpp): hmma with the turbo kind bit, and tile_f32 / tile_f32c.
//
// A sum of K products has no ulp of its own: with cancellation the result can be far smaller than the terms and its relative error unbounded
// whatever the kernel does. So the reference is the f64 sum, and an error is measured in units of 2^-23 of sum |a b| + |c| (the size of the terms), the
// way the bound is stated: a sequential f32 sum is within K * 2^-24 of that, and any order of K + 1 roundings within (K + 2) * 2^-23. The sample handed
// to the harness is therefore (1.0, 1.0 + error / size): its "ulp" is that unit. Infinities, NaN and zeros are handed over as they are, so the class check
// applies to them as it does everywhere.
// The f16 accumulator cases use operands of one sign (no cancellation) and the f16 result against the f16 of the f64 sum.
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "turbo_error.hpp"

namespace {

using turbo_error::Acc;
using turbo_error::Target;

constexpr unsigned kTurbo = 64;   // tc86::kKindTurbo

struct Rng {
  uint64_t s;
  uint64_t next() {
    uint64_t z = (s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
  }
};

float dec16(uint16_t h) { return static_cast<float>(std::bit_cast<_Float16>(h)); }
uint16_t enc16(double v) { return std::bit_cast<uint16_t>(static_cast<_Float16>(v)); }

// A random operand of `kind` (0 f16, 1 bf16, 2 tf32): the bits and the value. Magnitudes 2^-12 .. 2^12, or a zero, an infinity or a NaN now and then
// (`specials`); `positive`: one sign, and then the magnitudes 2^-6 .. 2^0 (sums that stay inside an f16).
struct Elem { uint32_t bits; double v; };
Elem draw(Rng& r, unsigned kind, bool specials, bool positive) {
  const uint64_t x = r.next();
  const uint32_t sign = positive ? 0 : static_cast<uint32_t>(x & 1);
  if (specials && (x >> 8) % 24 == 0) {
    const float sp[] = {0.f, -0.f, INFINITY, -INFINITY, NAN};
    const float f = sp[(x >> 16) % 5];
    const uint32_t b = std::bit_cast<uint32_t>(f);
    if (kind == 2) return {b, f};
    if (kind == 1) return {b >> 16, f};
    return {enc16(f), f};
  }
  const int e = positive ? static_cast<int>((x >> 20) % 7) - 6 : static_cast<int>((x >> 20) % 25) - 12;   // unbiased exponent
  const uint32_t m = static_cast<uint32_t>(x >> 32);
  if (kind == 0) {
    const uint16_t h = static_cast<uint16_t>((sign << 15) | ((e + 15) << 10) | (m & 0x3ff));
    return {h, dec16(h)};
  }
  if (kind == 1) {
    const uint32_t b = (sign << 15) | ((e + 127) << 7) | (m & 0x7f);
    return {b, std::bit_cast<float>(b << 16)};
  }
  const uint32_t b = (sign << 31) | ((e + 127) << 23) | (m & 0x7fffff);
  return {b, std::bit_cast<float>(b & 0xffffe000u)};
}

struct Problem {
  unsigned kind, K;
  bool acc16;
  Elem A[16][16], B[16][8];
  Elem C[16][8];
  alignas(64) uint32_t a[4 * 32], b[2 * 32], c[4 * 32];
};

// The PTX ISA's layouts (9.7.16): register r of A holds, in lane 4g + t, row g + 8 (r % 2) and the p elements from column p t + 4 p (r / 2); B's, rows
// p t + 4 p r of column g; C and D, slot 2h + e of lane 4g + t, row g + 8h and column 2t + e (an f16 accumulator: registers h, the halves e).
void pack(Problem& p) {
  const unsigned per = p.kind == 2 ? 1 : 2;
  std::memset(p.a, 0, sizeof p.a);
  std::memset(p.b, 0, sizeof p.b);
  std::memset(p.c, 0, sizeof p.c);
  const auto put = [&](uint32_t* regs, unsigned reg, unsigned lane, unsigned slot, uint32_t bits) {
    uint32_t& w = regs[reg * 32 + lane];
    w = per == 1 ? bits : slot == 0 ? (w & 0xffff0000u) | (bits & 0xffffu) : (w & 0xffffu) | (bits << 16);
  };
  for (unsigned r = 0; r < p.K / (2 * per); ++r)
    for (unsigned g = 0; g < 8; ++g)
      for (unsigned t = 0; t < 4; ++t)
        for (unsigned u = 0; u < per; ++u) put(p.a, r, 4 * g + t, u, p.A[g + 8 * (r & 1)][4 * per * (r >> 1) + per * t + u].bits);
  for (unsigned r = 0; r < p.K / (4 * per); ++r)
    for (unsigned g = 0; g < 8; ++g)
      for (unsigned t = 0; t < 4; ++t)
        for (unsigned u = 0; u < per; ++u) put(p.b, r, 4 * g + t, u, p.B[4 * per * r + per * t + u][g].bits);
  for (unsigned g = 0; g < 8; ++g)
    for (unsigned t = 0; t < 4; ++t)
      for (unsigned h = 0; h < 2; ++h)
        for (unsigned e = 0; e < 2; ++e) {
          const Elem& c = p.C[g + 8 * h][2 * t + e];
          if (p.acc16) { uint32_t& w = p.c[h * 32 + 4 * g + t]; w = e == 0 ? (w & 0xffff0000u) | (c.bits & 0xffffu) : (w & 0xffffu) | (c.bits << 16); }
          else p.c[(2 * h + e) * 32 + 4 * g + t] = c.bits;
        }
}

Problem make(Rng& r, unsigned kind, unsigned K, bool acc16, bool specials, bool positive) {
  Problem p{};
  p.kind = kind;
  p.K = K;
  p.acc16 = acc16;
  for (unsigned i = 0; i < 16; ++i)
    for (unsigned k = 0; k < K; ++k) p.A[i][k] = draw(r, kind, specials, positive);
  for (unsigned k = 0; k < K; ++k)
    for (unsigned j = 0; j < 8; ++j) p.B[k][j] = draw(r, kind, specials, positive);
  for (unsigned i = 0; i < 16; ++i)
    for (unsigned j = 0; j < 8; ++j) {
      const Elem e = draw(r, 0, specials, positive);   // a binary16 value, exact as an f16 or an f32 accumulator element
      p.C[i][j] = acc16 ? e : Elem{std::bit_cast<uint32_t>(static_cast<float>(e.v)), e.v};
    }
  pack(p);
  return p;
}

// The f64 sum and the size of its terms.
void ref_sum(const Problem& p, unsigned i, unsigned j, double& ref, double& size) {
  ref = p.C[i][j].v;
  size = std::fabs(ref);
  for (unsigned k = 0; k < p.K; ++k) {
    const double t = p.A[i][k].v * p.B[k][j].v;   // (inf * 0 is NaN here, as in the kernels)
    ref += t;
    size += std::fabs(t);
  }
}

// One result into the accumulator, in units of 2^-23 of the size of the terms (class samples as they are).
void add_sum(Acc& a, double ref, double size, double got) {
  if (std::isfinite(ref) && std::isfinite(got) && size > 0 && std::isfinite(size)) a.add(ref, 1.0, 1.0 + (got - ref) / size);
  else a.add(ref, ref, got);
}

double out_f32(const uint32_t* o, unsigned i, unsigned j) { return std::bit_cast<float>(o[(2 * (i / 8) + j % 2) * 32 + 4 * (i % 8) + j / 2]); }
uint16_t out_f16(const uint32_t* o, unsigned i, unsigned j) { return static_cast<uint16_t>(o[(i / 8) * 32 + 4 * (i % 8) + j / 2] >> (16 * (j % 2))); }

// hmma, f32 accumulator, K 8 and 16 (tf32 4 and 8): signed operands with zeros, infinities and NaN.
template <unsigned KIND>
void hmma_f32(Acc& a, const Target& t) {
  Rng r{0x7e57 + KIND};
  for (unsigned K : {KIND == 2 ? 4u : 8u, KIND == 2 ? 8u : 16u})
    for (int rep = 0; rep < 600; ++rep) {
      const Problem p = make(r, KIND, K, false, rep % 2 == 1, false);
      alignas(64) uint32_t out[4 * 32];
      t.turbo.hmma(KIND | kTurbo, K, false, p.a, p.b, p.c, out);
      for (unsigned i = 0; i < 16; ++i)
        for (unsigned j = 0; j < 8; ++j) {
          double ref, size;
          ref_sum(p, i, j, ref, size);
          // (A NaN is the canonical one on both sides; add_sum hands the class over.)
          add_sum(a, ref, size, out_f32(out, i, j));
        }
    }
}

// hmma, f16 accumulator: all operands positive, the f16 result against the f16 of the f64 sum.
template <unsigned KIND>
void hmma_f16acc(Acc& a, const Target& t) {
  Rng r{0xacc16 + KIND};
  for (unsigned K : {KIND == 2 ? 4u : 8u, KIND == 2 ? 8u : 16u})
    for (int rep = 0; rep < 300; ++rep) {
      const Problem p = make(r, KIND, K, true, false, true);
      alignas(64) uint32_t out[2 * 32];
      t.turbo.hmma(KIND | kTurbo, K, true, p.a, p.b, p.c, out);
      for (unsigned i = 0; i < 16; ++i)
        for (unsigned j = 0; j < 8; ++j) {
          double ref, size;
          ref_sum(p, i, j, ref, size);
          a.add_f16(static_cast<float>(ref), enc16(ref), out_f16(out, i, j));
        }
    }
}

// tile_f32 and tile_f32c on general f32 data (not only f16-valued: the product is then inexact and an fma differs from mul then add).
template <bool CANON>
void tile(Acc& a, const Target& t) {
  Rng r{0x711e + CANON};
  for (unsigned M : {1u, 5u, 8u, 16u})   // (1 and 5: the rows left over after the blocks of four)
    for (unsigned N : {8u, 24u, 32u})
      for (unsigned K : {8u, 16u, 64u})
        for (int rep = 0; rep < 12; ++rep) {
          const bool specials = rep % 3 == 2;
          std::vector<float> A(size_t{M} * K), B(size_t{K} * N), C(size_t{M} * N), D(size_t{M} * N);
          const auto f = [&](std::vector<float>& m) {
            for (float& x : m) {
              const uint64_t u = r.next();
              const float sp[] = {0.f, -0.f, INFINITY, -INFINITY, NAN};
              x = specials && (u >> 8) % 40 == 0 ? sp[(u >> 16) % 5]
                                                  : std::bit_cast<float>(static_cast<uint32_t>(((u & 1) << 31) | (static_cast<uint32_t>(115 + (u >> 20) % 25) << 23) | ((u >> 32) & 0x7fffff)));
            }
          };
          f(A);
          f(B);
          f(C);
          (CANON ? t.turbo.tile_f32c : t.turbo.tile_f32)(M, N, K, A.data(), B.data(), C.data(), N, D.data(), N);
          for (unsigned i = 0; i < M; ++i)
            for (unsigned j = 0; j < N; ++j) {
              double ref = C[size_t{i} * N + j], size = std::fabs(ref);
              for (unsigned k = 0; k < K; ++k) {
                const double term = double{A[size_t{i} * K + k]} * B[size_t{k} * N + j];
                ref += term;
                size += std::fabs(term);
              }
              const float got = D[size_t{i} * N + j];
              if (CANON && std::isnan(got) && std::bit_cast<uint32_t>(got) != 0x7fffffffu) a.add(ref, 1.0, 2.0);   // not canonical: a failure
              else add_sum(a, ref, size, got);
            }
        }
}

// Per-product sums: (K + 2) of the unit is the bound for a sequential sum of K = 64 terms plus the accumulator and the final f32 rounding.
turbo_error::Register r_f16("tensor.hmma_f16", turbo_error::Fmt::F32, {.max_ulp = 18}, hmma_f32<0>);
turbo_error::Register r_bf16("tensor.hmma_bf16", turbo_error::Fmt::F32, {.max_ulp = 18}, hmma_f32<1>);
turbo_error::Register r_tf32("tensor.hmma_tf32", turbo_error::Fmt::F32, {.max_ulp = 10}, hmma_f32<2>);
// An f16 accumulator: the sum of positive terms is within (K + 2) 2^-23 of the f64 one, which can move the f16 rounding by one ulp.
turbo_error::Register r_f16a("tensor.hmma_f16_acc16", turbo_error::Fmt::F16, {.max_ulp = 1}, hmma_f16acc<0>);
turbo_error::Register r_bf16a("tensor.hmma_bf16_acc16", turbo_error::Fmt::F16, {.max_ulp = 1}, hmma_f16acc<1>);
turbo_error::Register r_tile("tensor.tile_f32", turbo_error::Fmt::F32, {.max_ulp = 66}, tile<false>);
turbo_error::Register r_tilec("tensor.tile_f32c", turbo_error::Fmt::F32, {.max_ulp = 66}, tile<true>);

}  // namespace
