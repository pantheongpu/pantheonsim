// v_exp_f32 as an RX 6800 and an RX 6700 XT (gfx1030, gfx1031) compute it; see rdna2_trans.hpp. The mantissa of the result is a function G of
// one 29-bit fixed-point fraction F, for both signs (tools/numerics/amd_exp_table_fit.py explains the measurements and the 14 tables that hold
// G on the fractions the operands reach). One table: a cubic per 2^18 samples, acc = c0 + c1 f + c2 f^2 + c3 f^3 as a 128-bit integer scaled
// by 2^96 with f the offset in the segment; y = y0 + floor(acc / 2^96); a sample on the exception list moves y by one, up when the fraction
// of acc is half or more, down otherwise.
#include <bit>
#include <cmath>
#include <vector>

#include "rdna2_trans.hpp"
#include "transcendental.hpp"

namespace vgpu::amd::rdna2 {
namespace {

struct Word {
  uint64_t hi, lo;
};
struct Seg {
  int32_t y0;
  Word c[4];
};
#include "rdna2_exp_data.inc"

enum { kD0, kD1, kPA, kNA, kP5, kP4, kP3, kP2, kP1, kN5, kN4, kN3, kN2, kN1, kTables };

struct Table {
  const Seg* seg;
  uint32_t samples;
  const char* exc;
  std::vector<uint64_t> exceptions;   // one bit a sample
};

int b64(char c) {
  if (c >= 'A' && c <= 'Z') return c - 'A';
  if (c >= 'a' && c <= 'z') return c - 'a' + 26;
  if (c >= '0' && c <= '9') return c - '0' + 52;
  return c == '+' ? 62 : 63;
}

// The exception list: the gaps between the samples, as 7-bit groups (low group first, the high bit says more follows), base64.
void decode(const char* text, uint32_t samples, std::vector<uint64_t>& bits) {
  bits.assign(samples / 64, 0);
  int64_t prev = -1;
  uint64_t gap = 0;
  uint32_t shift = 0, acc = 0;
  int have = 0;
  for (const char* p = text; *p && *p != '='; ++p) {
    acc = acc << 6 | static_cast<uint32_t>(b64(*p));
    have += 6;
    while (have >= 8) {
      have -= 8;
      const uint32_t byte = acc >> have & 0xff;
      gap |= static_cast<uint64_t>(byte & 127) << shift;
      if (byte & 128) {
        shift += 7;
        continue;
      }
      prev += static_cast<int64_t>(gap) + 1;
      bits[static_cast<size_t>(prev) / 64] |= uint64_t{1} << (prev % 64);
      gap = 0;
      shift = 0;
    }
  }
}

Table* tables() {
  static Table all[kTables] = {
      {kExpD0Seg, 1u << 24, kExpD0Exc, {}}, {kExpD1Seg, 1u << 24, kExpD1Exc, {}}, {kExpPASeg, 1u << 23, kExpPAExc, {}},
      {kExpNASeg, 1u << 23, kExpNAExc, {}}, {kExpP5Seg, 1u << 23, kExpP5Exc, {}}, {kExpP4Seg, 1u << 23, kExpP4Exc, {}},
      {kExpP3Seg, 1u << 23, kExpP3Exc, {}}, {kExpP2Seg, 1u << 23, kExpP2Exc, {}}, {kExpP1Seg, 1u << 23, kExpP1Exc, {}},
      {kExpN5Seg, 1u << 23, kExpN5Exc, {}}, {kExpN4Seg, 1u << 23, kExpN4Exc, {}}, {kExpN3Seg, 1u << 23, kExpN3Exc, {}},
      {kExpN2Seg, 1u << 23, kExpN2Exc, {}}, {kExpN1Seg, 1u << 23, kExpN1Exc, {}},
  };
  return all;
}

// Decodes the 14 exception lists, once, on the first call (a function-local static: thread-safe).
const Table& table(int id) {
  static const bool decoded = [] {
    Table* t = tables();
    for (int i = 0; i < kTables; ++i) decode(t[i].exc, t[i].samples, t[i].exceptions);
    return true;
  }();
  (void)decoded;
  return tables()[id];
}

// G for sample m of a table: the mantissa of the result.
inline uint32_t value(const Table& t, uint32_t m) {
  const Seg& s = t.seg[m >> 18];
  const uint64_t f = m & 0x3ffff;
  using I = __int128;
  const auto w = [](const Word& x) { return static_cast<I>(static_cast<unsigned __int128>(x.hi) << 64 | x.lo); };
  const I acc = w(s.c[0]) + w(s.c[1]) * static_cast<I>(f) + w(s.c[2]) * static_cast<I>(f * f) + w(s.c[3]) * static_cast<I>(f * f * f);
  int32_t y = s.y0 + static_cast<int32_t>(acc >> 96);
  if (t.exceptions[m / 64] >> (m % 64) & 1) y += (acc >> 95 & 1) ? 1 : -1;
  return static_cast<uint32_t>(y);
}

}  // namespace

float exp2(float x) {
  const uint32_t b = std::bit_cast<uint32_t>(x);
  const uint32_t E = b >> 23 & 0xff, m = b & 0x7fffff;
  if (E == 0 || E == 255) return trans::exp2(x);   // zero, denormal (read as zero), infinity, NaN: the host rule
  const bool neg = b >> 31;
  const int e = static_cast<int>(E) - 127;
  if (e >= 7) return neg ? 0.0f : std::bit_cast<float>(0x7f800000u);   // |x| >= 128: infinity, or a result too small to be normal
  int64_t field;   // the result's exponent field
  uint32_t y;      // its mantissa
  if (e >= 0) {
    const uint32_t ip = (1u << e) | (m >> (23 - e)), fr = (m << e) & 0x7fffff;   // integer part, the fraction's 23 bits
    if (!neg) {
      field = 127 + static_cast<int64_t>(ip);
      y = value(table(kPA), fr);
    } else if (fr == 0) {
      field = 127 - static_cast<int64_t>(ip);
      y = 0;
    } else {
      field = 126 - static_cast<int64_t>(ip);
      y = value(table(kNA), 0x7fffff - fr);
    }
  } else if (e <= -6) {
    const uint32_t sh = static_cast<uint32_t>(-e - 6);
    const uint32_t fa = sh >= 32 ? 0 : (0x800000u | m) >> sh;   // the operand's magnitude as a 29-bit fraction, truncated
    if (!neg) {
      field = 127;
      y = value(table(kD0), fa);
    } else if (fa < 32) {
      field = 127;   // above -2^-24: the exact power of two, 1.0
      y = 0;
    } else {
      field = 126;
      y = value(table(kD1), 0xffffff - fa);
    }
  } else {
    field = neg ? 126 : 127;
    y = neg ? value(table(kN5 + (e + 5)), 0x7fffff - m) : value(table(kP5 + (e + 5)), m);
  }
  if (field <= 0) return 0.0f;   // a denormal result is a zero of the sign (always +)
  return std::bit_cast<float>(static_cast<uint32_t>(field) << 23 | y);
}

}  // namespace vgpu::amd::rdna2
