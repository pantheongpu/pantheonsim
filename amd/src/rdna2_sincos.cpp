// v_sin_f32 and v_cos_f32 (the angle in turns) as an RX 6800 and an RX 6700 XT (gfx1030, gfx1031) compute them, bit for bit over all 2^32 operands (issue #729; the MI350X, gfx950, gives the same
// hashes). Measured on an RX 6800 (the binades of exponent fields 110 to 127 of both functions, six binades of negative operands), then held against the card's hash of every binade of both signs
// (test_amd_rdna2_trans_binades) and against the MI350X's 64 chunks (test_amd_gfx950_trans). The rule, in integers (docs/numerics/math-functions.md has the measurements behind each line):
//
//   q       the operand's magnitude in units of 2^-31 turn, cut (not rounded), modulo one turn; the cosine adds a quarter turn (2^29) and is then the sine.
//   octant  q >> 28. An odd octant takes the one's complement of the low 28 bits (u); octants 0 and 3 use the sine kernel, 1 and 2 the cosine kernel; octants 4 to 7 negate.
//   kernel  a cubic in fixed point over 16 segments of 2^24 (1/128 turn): with d the offset in the segment, U = d >> 6, V = d >> 7, s = V^2 >> 10, and the segment's A, B, C, D,
//             sine    A + L - T,  T = ((C + rne(U D / 2^10)) s + R) >> 25
//             cosine  A - L - T,  T = ((C - rne((U + 1) D / 2^10)) s + R) >> 25
//           in units of 2^-32, R = 7 * 2^22 - 1 while the product is below 2^47 and 3 * 2^23 - 1 from there; rne rounds to nearest, ties to even. L is B times the offset rounded half up to
//           a 20-bit field (which does not carry out: an all-ones field stays), the product rounded again; the widths are in the code. The result is cut to a float's 24 bits.
//   small   below 2^20 (1/2048 turn from a zero of the sine) the sine kernel keeps 4, 8, 12 or 16 more bits, by the size of the offset; and for |x| < 3 * 2^-13 the sine of the operand
//           itself is the float product x * 0x40c90fd5 (the operand has bits below 2^-31 there that the fixed-point path would drop).
// The tables are the card's: 16 rows of four integers for each kernel (A in 2^-32, B in 2^-49 a unit of q, C and D the cubic's), fitted so that every measured operand of the segment is exact.
#include <bit>
#include <cstdint>

#include "rdna2_trans.hpp"
#include "transcendental.hpp"

namespace vgpu::amd::rdna2 {
namespace {

struct Row {
  int64_t a, b, c, d;
};

constexpr Row kSin[16] = {
    {0, 1647100, 0, 661},
    {210743936, 1645116, 507904, 660},
    {420980352, 1639170, 1014784, 656},
    {630202496, 1629274, 1518592, 652},
    {837906432, 1615454, 2019584, 645},
    {1043591808, 1597740, 2515200, 637},
    {1246763136, 1576178, 3004928, 628},
    {1446930816, 1550818, 3487488, 617},
    {1643612800, 1521722, 3961344, 605},
    {1836335104, 1488962, 4425728, 591},
    {2024633472, 1452612, 4879616, 576},
    {2208054400, 1412766, 5321728, 559},
    {2386155904, 1369516, 5750784, 541},
    {2558508928, 1322964, 6166528, 521},
    {2724698368, 1273226, 6566912, 501},
    {2884323712, 1220422, 6951680, 479},
};
constexpr Row kCos[16] = {
    {4294967296, 0, 10351616, 16},
    {4289793792, 80818, 10339072, 49},
    {4274285824, 161442, 10301696, 81},
    {4248480640, 241676, 10239488, 113},
    {4212440576, 321332, 10152704, 145},
    {4166252416, 400208, 10041344, 176},
    {4110027392, 478124, 9905920, 207},
    {4043900928, 554888, 9746432, 238},
    {3968032256, 630314, 9563648, 268},
    {3882604416, 704224, 9357312, 297},
    {3787822976, 776436, 9128960, 326},
    {3683916288, 846776, 8878592, 354},
    {3571134720, 915076, 8606976, 381},
    {3449750016, 981174, 8314368, 407},
    {3320054528, 1044906, 8001792, 432},
    {3182360832, 1106122, 7670016, 456},
};

// x / 2^k to the nearest integer, ties to even (x is not negative).
constexpr int64_t rne(int64_t x, int k) {
  const int64_t f = x >> k, rem = x & ((int64_t{1} << k) - 1), half = int64_t{1} << (k - 1);
  return f + ((rem > half || (rem == half && (f & 1))) ? 1 : 0);
}

// The float bits of v * 2^-unit cut to 24 bits (v is not negative; zero is +0).
constexpr uint32_t cut(int64_t v, int unit) {
  if (v <= 0) return 0;
  const int top = 63 - std::countl_zero(static_cast<uint64_t>(v));
  const uint64_t mant = top >= 23 ? static_cast<uint64_t>(v) >> (top - 23) : static_cast<uint64_t>(v) << (23 - top);
  return static_cast<uint32_t>(top - unit + 127) << 23 | (static_cast<uint32_t>(mant) & 0x7fffffu);
}

// The cubic's term of a segment: w is C plus or minus the rounded U D.
constexpr int64_t cubic(int64_t w, int64_t s) {
  const int64_t x = w * s;
  return (x + (x < (int64_t{1} << 47) ? (int64_t{7} << 22) - 1 : (int64_t{3} << 23) - 1)) >> 25;
}

// Half up to the 20-bit field above bit p of t (t carries one more bit below the offset: the complement's one), without a carry out of the field.
constexpr int64_t field(int64_t t, int p) {
  t >>= p;
  const int64_t r = t >> 1;
  return r + ((t & 1) && (r & 0xfffff) != 0xfffff ? 1 : 0);
}

// The sine of the 28-bit u (an eighth of a turn); `complemented` when u is the one's complement of the angle's low bits.
constexpr uint32_t sine_kernel(uint32_t u, bool complemented) {
  const Row& row = kSin[u >> 24];
  const int64_t d = u & 0xffffff, bigu = d >> 6, v = d >> 7;
  const int64_t wd = rne(bigu * row.d, 10);
  if (u < (1u << 20)) {   // next to a zero: more bits, by the size of the offset
    const int f = u < (1u << 8) ? 16 : u < (1u << 12) ? 12 : u < (1u << 16) ? 8 : 4;
    const int64_t whole = int64_t{u} + (complemented ? 1 : 0);
    const int64_t operand = (whole << f) - ((complemented && (whole & ((int64_t{1} << (20 - f)) - 1)) == 0) ? 1 : 0);
    const int64_t t = (wd * (((v * v) << f) >> 10) + (int64_t{7} << 22) - 1) >> 25;
    return cut(kSin[0].b * operand - (t << 17), 49 + f);
  }
  const int64_t t = cubic(row.c + wd, (v * v) >> 10);
  const unsigned seg = u >> 24;
  const int p = seg == 0 ? 0 : seg == 1 ? 2 : 4;
  const int64_t product = row.b * field(d << 1 | (complemented ? 1 : 0), p);
  const int64_t linear = p == 4 ? (product < (int64_t{1} << 40) ? rne(product, 16) >> 1 : rne(product, 17)) << 4 : (product >> 17) << p;
  return cut(row.a - t + linear, 32);
}

// The cosine of the 28-bit u.
constexpr uint32_t cosine_kernel(uint32_t u) {
  const Row& row = kCos[u >> 24];
  const int64_t d = u & 0xffffff, bigu = (d >> 6) + 1, v = d >> 7;
  if (u < 364u * 128u) return 0x3f800000u;   // 1.0: the first step down is at V = 364
  const int64_t t = cubic(row.c - rne(bigu * row.d, 10), (v * v) >> 10);
  const int64_t product = row.b * field(d >> 3, 0);
  const int64_t linear = (product < (int64_t{1} << 40) ? (rne(product, 16) + 1) >> 1 : rne(product, 17)) << 4;
  return cut(row.a - t - linear, 32);
}

constexpr uint32_t turns_bits(uint32_t b, bool cosine) {
  const uint32_t mag = b & 0x7fffffffu;
  const int e = static_cast<int>(mag >> 23), sh = e - 119;
  const uint64_t m = (mag & 0x7fffffu) | (e ? 0x800000u : 0u);
  uint32_t q = sh >= 31 ? 0u : sh >= 0 ? static_cast<uint32_t>((m << sh) & 0x7fffffffu) : sh > -32 ? static_cast<uint32_t>(m >> -sh) : 0u;
  if (cosine) q = (q + (1u << 29)) & 0x7fffffffu;
  const uint32_t octant = q >> 28, low = q & 0xfffffffu;
  const bool complemented = octant & 1;
  const uint32_t u = complemented ? 0xfffffffu - low : low;
  const uint32_t r = (((octant >> 1) & 1) != (octant & 1)) ? cosine_kernel(u) : sine_kernel(u, complemented);
  const bool negative = ((octant >> 2) & 1) != (cosine ? 0u : b >> 31);
  return r && negative ? r | 0x80000000u : r;
}

// The card's own results at three operands (RX 6800): a compile-time guard of the tables; the tests hold all 2^32.
static_assert(turns_bits(0x3e000000u, false) == 0x3f3504f4u);   // sin(1/8)
static_assert(turns_bits(0x3f000000u, false) == 0u && turns_bits(0xbf000000u, false) == 0u);   // sin(+-1/2) is +0

}  // namespace

float sin_turns(float x) {
  const uint32_t b = std::bit_cast<uint32_t>(x);
  if ((b & 0x7fffffffu) >= 0x7f800000u) return trans::turns_trig(static_cast<double>(x), true);
  if ((b & 0x7fffffffu) < 0x39c00000u) {   // |x| < 3 * 2^-13 (exponent field below 115, or 115 and the first half of the mantissas), zeros and denormals included
    constexpr float c = std::bit_cast<float>(0x40c90fd5u);   // (not 2 pi: 6.2831855 is 0x40c90fdb)
    return x * c;
  }
  return std::bit_cast<float>(turns_bits(b, false));
}

float cos_turns(float x) {
  const uint32_t b = std::bit_cast<uint32_t>(x);
  if ((b & 0x7fffffffu) >= 0x7f800000u) return trans::turns_trig(static_cast<double>(x), false);
  return std::bit_cast<float>(turns_bits(b, true));
}

}  // namespace vgpu::amd::rdna2
