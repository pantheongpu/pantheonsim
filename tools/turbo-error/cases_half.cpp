// tools/turbo-error cases for the turbo packed binary16 multiply-add (src/simd/lanes_turbo_half.cpp): Kernels::hfma2_m of the turbo table against the
// exact table's, which rounds the exact a * b + c once to binary16. Bound: one binary16 ulp (the turbo kernel rounds twice, to f32 and then to binary16,
// and a tie on the half grid after the first rounding goes to even), classes the same. Where the exact kernel's result is the smallest subnormal, turbo's
// may be a zero (a value just above half of it that the f32 rounding put on the half), which is why the flush is allowed; a value within 2^-9 of 65520 can
// likewise come out as infinity instead of 65504, which the harness would report as a class change (no sample of these cases is that close). HADD2
// (a * 1 + b) and HMUL2 (a * b + -0) are the same kernel and have a case each.
#include <cstdint>
#include <vector>

#include "turbo_error.hpp"
#include "vgpu/simd/fp16.hpp"

namespace {

using turbo_error::Acc;
using turbo_error::Target;

uint64_t splitmix(uint64_t& s) {
  uint64_t z = (s += 0x9e3779b97f4a7c15ull);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}

// The special-value classes and a random spread, as binary16 patterns.
std::vector<uint16_t> pool(uint64_t seed) {
  std::vector<uint16_t> p;
  for (const auto& s : turbo_error::gen::all_f32(20000, seed)) p.push_back(vgpu::simd::f32_to_f16_bits(s.v));
  uint64_t st = seed;
  for (int i = 0; i < 20000; ++i) p.push_back(static_cast<uint16_t>(splitmix(st)));   // every pattern is as likely: half the exponents overflow or underflow
  return p;
}

enum class Form { Fma, Add, Mul };

// `n` lanes of three operands per call (32 words, 64 halves), the exact table's answer as the reference.
template <Form F>
void run(Acc& acc, const Target& t, uint64_t seed) {
  const std::vector<uint16_t> p = pool(seed);
  uint64_t st = seed ^ 0xfeed;
  for (int call = 0; call < 3000; ++call) {
    alignas(64) uint32_t a[32], b[32], c[32], want[32], got[32];
    uint16_t* const ha = reinterpret_cast<uint16_t*>(a);
    uint16_t* const hb = reinterpret_cast<uint16_t*>(b);
    uint16_t* const hc = reinterpret_cast<uint16_t*>(c);
    for (unsigned i = 0; i < 64; ++i) {
      ha[i] = p[splitmix(st) % p.size()];
      hb[i] = F == Form::Add ? uint16_t{0x3c00} : p[splitmix(st) % p.size()];   // HADD2: a * 1 + b
      hc[i] = F == Form::Mul ? uint16_t{0x8000} : p[splitmix(st) % p.size()];   // HMUL2: a * b + (-0)
    }
    t.exact->hfma2_m(want, a, b, c, 0xffffffffu, 32, 2);
    t.turbo.hfma2_m(got, a, b, c, 0xffffffffu, 32, 2);
    for (unsigned i = 0; i < 64; ++i)
      acc.add_f16(vgpu::simd::f16_to_f32(ha[i]), reinterpret_cast<const uint16_t*>(want)[i], reinterpret_cast<const uint16_t*>(got)[i]);
  }
}

void fma(Acc& a, const Target& t) { run<Form::Fma>(a, t, 1); }
void add(Acc& a, const Target& t) { run<Form::Add>(a, t, 2); }
void mul(Acc& a, const Target& t) { run<Form::Mul>(a, t, 3); }

turbo_error::Register r_fma("half.hfma2", turbo_error::Fmt::F16, {.max_ulp = 1, .allow_flush = true}, fma);
turbo_error::Register r_add("half.hadd2", turbo_error::Fmt::F16, {.max_ulp = 1, .allow_flush = true}, add);
turbo_error::Register r_mul("half.hmul2", turbo_error::Fmt::F16, {.max_ulp = 1, .allow_flush = true}, mul);

}  // namespace
