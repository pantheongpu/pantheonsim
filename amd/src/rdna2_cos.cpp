// v_cos_f32 as an RX 6800 and an RX 6700 XT (gfx1030, gfx1031) compute it for the operands of exponent fields 111 to 121 (|x| in [2^-16, 2^-5)): a step function of the
// operand's magnitude (the cosine is even), stored as the card's own results, run-length coded, one table a binade (tools/numerics/amd_cos_table_fit.py explains the measurements
// and the format). Every other operand is the host rule of transcendental.hpp, which the card's results confirm there (1.0 below exponent field 111, a whole number of turns above).
#include <algorithm>
#include <bit>
#include <vector>

#include "rdna2_trans.hpp"
#include "transcendental.hpp"

namespace vgpu::amd::rdna2 {
namespace {

#include "rdna2_cos_data.inc"

constexpr uint32_t kMantissas = 1u << 23;

struct Binade {
  std::vector<uint32_t> start;   // the first mantissa of each run
  std::vector<uint32_t> bits;    // the card's result of the run
};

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

Binade decode(const char* text, uint32_t runs) {
  const std::vector<uint8_t> d = unbase64(text);
  Binade out;
  out.start.reserve(runs);
  out.bits.reserve(runs);
  size_t at = 0;
  int64_t value = static_cast<int64_t>(varint(d, at));
  uint32_t first = 0;
  out.start.push_back(0);
  out.bits.push_back(static_cast<uint32_t>(value));
  while (at < d.size()) {
    first += static_cast<uint32_t>(varint(d, at));   // the length of the run before
    const uint64_t z = varint(d, at);
    value += z & 1 ? -static_cast<int64_t>((z + 1) >> 1) : static_cast<int64_t>(z >> 1);
    out.start.push_back(first);
    out.bits.push_back(static_cast<uint32_t>(value));
  }
  return out;
}

const Binade& binade(int field) {
  static const std::vector<Binade> all = [] {
    std::vector<Binade> v;
    for (int e = kCosFirst; e <= kCosLast; ++e) v.push_back(decode(kCosRuns[e - kCosFirst], kCosRunCounts[e - kCosFirst]));
    return v;
  }();
  return all[static_cast<size_t>(field - kCosFirst)];
}

}  // namespace

float cos_turns(float x) {
  const uint32_t b = std::bit_cast<uint32_t>(x) & 0x7fffffffu;
  const int field = static_cast<int>(b >> 23);
  if (field < kCosFirst || field > kCosLast) return trans::turns_trig(static_cast<double>(x), false);
  const Binade& t = binade(field);
  const uint32_t m = b & (kMantissas - 1);
  const size_t run = static_cast<size_t>(std::upper_bound(t.start.begin(), t.start.end(), m) - t.start.begin()) - 1;
  return std::bit_cast<float>(t.bits[run]);
}

}  // namespace vgpu::amd::rdna2
