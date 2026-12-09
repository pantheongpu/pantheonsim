// v_log_f32 as an RX 6800 and an RX 6700 XT (gfx1030, gfx1031) compute it; see rdna2_trans.hpp. An operand 2^k (1 + j / 2^23) gives "k + P(j)" rounded down
// (toward minus infinity) to the float lattice, for one function P of the 23 mantissa bits, in units of 2^-36: a cubic per 2^16 mantissas, in 128-bit integers
// scaled by 2^88, and a correction for the mantissas outside the interval the card's results allow (tools/numerics/amd_log_table_fit.py explains the measurements).
// The results near zero (k = 0 and j < 2^18, k = -1 and j >= 31 2^18) are two tables of the card's own results, the lattice there being finer than P is known.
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
  int64_t base;
  Word c[4];
};
#include "rdna2_log_data.inc"

constexpr uint32_t kSegBits = 16, kSegs = 128, kTableLo = 1u << 18, kTableHi = 31u << 18;
constexpr int kUnit = 36, kScale = 88;

int b64(char c) {
  if (c >= 'A' && c <= 'Z') return c - 'A';
  if (c >= 'a' && c <= 'z') return c - 'a' + 26;
  if (c >= '0' && c <= '9') return c - '0' + 52;
  return c == '+' ? 62 : 63;
}

std::vector<uint8_t> unbase64(const char* text) {
  std::vector<uint8_t> out;
  uint32_t acc = 0;
  int have = 0;
  for (const char* p = text; *p && *p != '='; ++p) {
    acc = acc << 6 | static_cast<uint32_t>(b64(*p));
    have += 6;
    if (have >= 8) {
      have -= 8;
      out.push_back(static_cast<uint8_t>(acc >> have & 0xff));
    }
  }
  return out;
}

uint64_t varint(const std::vector<uint8_t>& v, size_t& at) {
  uint64_t x = 0;
  for (unsigned shift = 0;; shift += 7) {
    const uint8_t b = v[at++];
    x |= static_cast<uint64_t>(b & 127) << shift;
    if (!(b & 128)) return x;
  }
}
int64_t unzig(uint64_t z) { return z & 1 ? -static_cast<int64_t>((z + 1) >> 1) : static_cast<int64_t>(z >> 1); }

struct Model {
  std::vector<uint64_t> flagged;       // one bit a mantissa: has a correction
  std::vector<uint32_t> before;        // corrections before each word
  std::vector<int32_t> fix;            // the corrections, in the order of the mantissas
  std::vector<uint32_t> a, b;          // the card's result bits of k = 0 for j < 2^18, the magnitude bits of k = -1 for j >= 31 2^18

  static std::vector<uint32_t> table(uint32_t first, uint32_t second, uint32_t count, const char* digits, const char* other) {
    const std::vector<uint8_t> d = unbase64(digits), o = unbase64(other);
    std::vector<int64_t> d2(count);
    for (uint32_t i = 0; i < count; ++i) {
      uint32_t byte = d[i / 5];
      for (uint32_t p = 0; p < i % 5; ++p) byte /= 3;
      d2[i] = static_cast<int64_t>(byte % 3) - 1;
    }
    size_t at = 0;
    int64_t prev = -1;
    while (at < o.size()) {
      prev += static_cast<int64_t>(varint(o, at)) + 1;
      d2[static_cast<size_t>(prev)] = unzig(varint(o, at));
    }
    std::vector<uint32_t> out(count + 2);
    out[0] = first;
    out[1] = second;
    for (uint32_t i = 0; i < count; ++i) out[i + 2] = static_cast<uint32_t>(d2[i] + 2 * static_cast<int64_t>(out[i + 1]) - static_cast<int64_t>(out[i]));
    return out;
  }

  Model() {
    flagged.assign((1u << 23) / 64, 0);
    before.assign(flagged.size() + 1, 0);
    const std::vector<uint8_t> e = unbase64(kLogExc);
    size_t at = 0;
    int64_t prev = -1;
    for (uint32_t n = 0; n < kLogExcCount; ++n) {
      prev += static_cast<int64_t>(varint(e, at)) + 1;
      flagged[static_cast<size_t>(prev) / 64] |= uint64_t{1} << (prev % 64);
      fix.push_back(static_cast<int32_t>(unzig(varint(e, at))));
    }
    for (size_t w = 0; w < flagged.size(); ++w) before[w + 1] = before[w] + static_cast<uint32_t>(std::popcount(flagged[w]));
    a = table(kLogAFirst, kLogASecond, kLogACount, kLogADigits, kLogAOther);
    b = table(kLogBFirst, kLogBSecond, kLogBCount, kLogBDigits, kLogBOther);
  }
};

const Model& model() {
  static const Model m;
  return m;
}

// P(j) in units of 2^-36.
int64_t pee(const Model& m, uint32_t j) {
  const Seg& s = kLogSeg[j >> kSegBits];
  const uint64_t f = j & 0xffff;
  using I = __int128;
  const auto w = [](const Word& x) { return static_cast<I>(static_cast<unsigned __int128>(x.hi) << 64 | x.lo); };
  const I acc = w(s.c[0]) + w(s.c[1]) * static_cast<I>(f) + w(s.c[2]) * static_cast<I>(f * f) + w(s.c[3]) * static_cast<I>(f * f * f);
  int64_t p = s.base + static_cast<int64_t>(acc >> kScale);
  if (m.flagged[j / 64] >> (j % 64) & 1) p += m.fix[m.before[j / 64] + static_cast<uint32_t>(std::popcount(m.flagged[j / 64] & ((uint64_t{1} << (j % 64)) - 1)))];
  return p;
}

// The float of a magnitude a (units of 2^-u) rounded down or up to 24 significant bits.
float lattice(uint64_t a, int u, bool up) {
  if (a == 0) return 0.0f;
  const int top = 63 - std::countl_zero(a), sh = top > 23 ? top - 23 : 0;
  uint64_t r = a >> sh;
  if (up && (r << sh) != a) ++r;
  return std::ldexp(static_cast<float>(r), sh - u);
}

}  // namespace

float log2(float x) {
  const uint32_t bits = std::bit_cast<uint32_t>(x);
  const uint32_t E = bits >> 23 & 0xff, j = bits & 0x7fffff;
  if (E == 0 || E == 255 || (bits >> 31)) return trans::log2(x);   // zero, denormal (read as zero), infinity, NaN, a negative operand: the host rule
  const int k = static_cast<int>(E) - 127;
  if (j == 0) return static_cast<float>(k);
  const Model& m = model();
  if (k == 0 && j < kTableLo) return std::bit_cast<float>(m.a[j]);
  if (k == -1 && j >= kTableHi) return std::bit_cast<float>(m.b[j - kTableHi] | 0x80000000u);
  const int64_t p = pee(m, j);
  if (k == 0) return lattice(static_cast<uint64_t>(p), kUnit, false);
  if (k == -1) return -lattice((uint64_t{1} << kUnit) - static_cast<uint64_t>(p), kUnit, true);
  const int64_t t1 = p >> (kUnit - 23);
  if (k > 0) return lattice((static_cast<uint64_t>(k) << 23) + static_cast<uint64_t>(t1), 23, false);
  return -lattice((static_cast<uint64_t>(-k) << 23) - static_cast<uint64_t>(t1), 23, true);
}

}  // namespace vgpu::amd::rdna2
