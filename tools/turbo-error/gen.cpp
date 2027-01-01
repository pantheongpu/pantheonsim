// Input generators of tools/turbo-error: one function per special-value class of docs/turbo-cpu.md, and a log-uniform random spread.
#include <bit>
#include <cfloat>

#include "turbo_error.hpp"

namespace turbo_error::gen {
namespace {

using Out = std::vector<Sample>;

float from_bits(uint32_t b) { return std::bit_cast<float>(b); }
uint32_t bits_of(float f) { return std::bit_cast<uint32_t>(f); }

void both_signs(Out& o, float v, const char* cls) {
  o.push_back({v, cls});
  o.push_back({-v, cls});
}

uint64_t splitmix(uint64_t& s) {
  uint64_t z = (s += 0x9E3779B97F4A7C15ull);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

void append(Out& to, const Out& from) { to.insert(to.end(), from.begin(), from.end()); }

}  // namespace

Out zeros() { return {{0.0f, "+0"}, {-0.0f, "-0"}}; }

Out denormals() {
  Out o;
  for (uint32_t m : {1u, 2u, 3u, 0x1000u, 0x3FFFFFu, 0x400000u, 0x400001u, 0x7FFFFFu, 0x7FFFFEu, 0x155555u, 0x2AAAAAu}) both_signs(o, from_bits(m), "denormal");
  uint64_t s = 7;
  for (int i = 0; i < 64; ++i) both_signs(o, from_bits(1u + static_cast<uint32_t>(splitmix(s) % 0x7FFFFFu)), "denormal");
  return o;
}

Out infinities_and_nans() {
  Out o;
  both_signs(o, INFINITY, "inf");
  // Quiet and signalling NaNs of both signs and different payloads: the class must survive, the payload need not.
  for (uint32_t payload : {0x400000u, 0x400001u, 0x7FFFFFu, 0x000001u, 0x200000u, 0x5A5A5Au}) {
    o.push_back({from_bits(0x7F800000u | payload), "nan"});
    o.push_back({from_bits(0xFF800000u | payload), "nan"});
  }
  return o;
}

Out near_powers_of_two() {
  Out o;
  for (int k = -126; k <= 127; ++k) {
    const float p = std::ldexp(1.0f, k);
    const uint32_t b = bits_of(p);
    for (int d : {-2, -1, 0, 1, 2}) both_signs(o, from_bits(b + d), "pow2");
  }
  return o;
}

Out extreme_exponents() {
  Out o;
  for (uint32_t b : {0x00800000u, 0x00800001u, 0x00FFFFFFu, 0x7F7FFFFFu, 0x7F7FFFFEu, 0x7F000000u, 0x3F7FFFFFu, 0x3F800001u, 0x2F800000u, 0x4F000000u})
    both_signs(o, from_bits(b), "extreme");
  return o;
}

Out large_trig_args() {
  Out o;
  constexpr double kPiOver2 = 1.57079632679489661923;
  for (double x = 1e2; x < 3.4e38; x *= 3.7) both_signs(o, static_cast<float>(x), "trig");
  both_signs(o, FLT_MAX, "trig");
  // Multiples of pi/2 rounded to float, and their neighbours: where sin and cos cross zero or reach one.
  for (int k : {1, 2, 3, 4, 7, 8, 100, 1000, 65535, 1000000, 16777216}) {
    const float m = static_cast<float>(k * kPiOver2);
    const uint32_t b = bits_of(m);
    for (int d : {-1, 0, 1}) both_signs(o, from_bits(b + d), "trig");
  }
  return o;
}

Out f16_ties() {
  Out o;
  // Normal range: binary32 with the low 13 bits 0x1000 is halfway between two binary16 numbers (m10 even and odd, so both directions of
  // round-to-even are hit); the exponents run from just under the subnormal range to the overflow threshold (65520).
  for (int e = -14; e <= 15; ++e)
    for (uint32_t m10 : {0u, 1u, 2u, 3u, 0x155u, 0x2AAu, 0x3FEu, 0x3FFu})
      both_signs(o, from_bits(static_cast<uint32_t>(e + 127) << 23 | m10 << 13 | 0x1000u), "tie_f16");
  // Subnormal range: (2k+1) * 2^-25 lies between k and k+1 times 2^-24.
  for (int k : {0, 1, 2, 3, 511, 512, 1022, 1023}) both_signs(o, std::ldexp(static_cast<float>(2 * k + 1), -25), "tie_f16");
  return o;
}

Out bf16_ties() {
  Out o;
  // Low 16 bits 0x8000: halfway between two bfloat16 numbers. Includes the subnormal range and the tie below overflow (0x7F7F8000 -> inf).
  uint64_t s = 11;
  for (uint32_t e : {0u, 1u, 2u, 100u, 126u, 127u, 128u, 200u, 253u, 254u})
    for (uint32_t m7 : {0u, 1u, 2u, 0x3Fu, 0x40u, 0x7Eu, 0x7Fu})
      both_signs(o, from_bits(e << 23 | m7 << 16 | 0x8000u), "tie_bf16");
  for (int i = 0; i < 64; ++i) both_signs(o, from_bits(static_cast<uint32_t>(splitmix(s) % 0xFF) << 23 | static_cast<uint32_t>(splitmix(s) % 128) << 16 | 0x8000u), "tie_bf16");
  return o;
}

Out overflow_edges() {
  Out o;
  // binary16: largest finite 65504, the tie 65520 (rounds to infinity), just below and above it.
  for (float v : {65504.0f, 65519.99f, 65520.0f, 65520.01f, 65536.0f, 1e6f, 1e30f, FLT_MAX}) both_signs(o, v, "overflow");
  // bfloat16: largest finite 0x7F7F0000, the tie 0x7F7F8000, and the next values up.
  for (uint32_t b : {0x7F7F0000u, 0x7F7F7FFFu, 0x7F7F8000u, 0x7F7F8001u, 0x7F7FFFFFu}) both_signs(o, from_bits(b), "overflow");
  return o;
}

Out special_f32() {
  Out o;
  for (Out (*g)() : {zeros, denormals, infinities_and_nans, near_powers_of_two, extreme_exponents, large_trig_args, f16_ties, bf16_ties, overflow_edges})
    append(o, g());
  return o;
}

Out random_f32(size_t n, uint64_t seed, int exp_lo, int exp_hi) {
  Out o;
  o.reserve(n);
  uint64_t s = seed;
  for (size_t i = 0; i < n; ++i) {
    // Exponent uniform over the range, mantissa uniform: log-uniform magnitude.
    const uint32_t e = static_cast<uint32_t>(exp_lo + 127 + splitmix(s) % static_cast<uint64_t>(exp_hi - exp_lo + 1));
    const uint32_t m = static_cast<uint32_t>(splitmix(s)) & 0x7FFFFFu;
    const uint32_t sign = static_cast<uint32_t>(splitmix(s) & 1) << 31;
    o.push_back({from_bits(sign | (e < 1 ? 1 : e > 254 ? 254 : e) << 23 | m), "random"});
  }
  return o;
}

Out all_f32(size_t n_random, uint64_t seed) {
  Out o = special_f32();
  append(o, random_f32(n_random, seed));
  return o;
}

}  // namespace turbo_error::gen
