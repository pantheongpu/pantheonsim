// v_cos_f32 as an RX 6800 and an RX 6700 XT (gfx1030, gfx1031) compute it for the operands of exponent fields 111 to 123 (|x| in [2^-16, 2^-3)): a step function of the
// operand's magnitude (the cosine is even), stored as the card's own results, run-length coded and range coded, one table a binade (tools/numerics/amd_cos_table_fit.py explains the
// measurements and the format). Every other operand is the host rule of transcendental.hpp, which the card's results confirm below exponent field 111 (1.0) and above 149 (a whole
// number of turns); exponent fields 124 to 149 are not modelled.
#include <algorithm>
#include <bit>
#include <memory>
#include <mutex>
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

// The LZMA binary range decoder (11-bit probabilities, shift 5), as in the encoder of tools/numerics/amd_cos_table_fit.py.
class RangeDecoder {
 public:
  RangeDecoder(const std::vector<uint8_t>& d, size_t at) : d_(d), at_(at) {
    for (int i = 0; i < 5; ++i) code_ = code_ << 8 | next();
  }
  unsigned bit(uint16_t& p) {
    const uint32_t bound = (range_ >> 11) * p;
    unsigned b;
    if (code_ < bound) {
      range_ = bound;
      p = static_cast<uint16_t>(p + ((2048 - p) >> 5));
      b = 0;
    } else {
      code_ -= bound;
      range_ -= bound;
      p = static_cast<uint16_t>(p - (p >> 5));
      b = 1;
    }
    normalize();
    return b;
  }
  uint32_t direct(unsigned nbits) {
    uint32_t v = 0;
    for (unsigned i = 0; i < nbits; ++i) {
      range_ >>= 1;
      unsigned b = 0;
      if (code_ >= range_) {
        code_ -= range_;
        b = 1;
      }
      v = v << 1 | b;
      normalize();
    }
    return v;
  }
  unsigned tree(uint16_t* probs, unsigned nbits) {
    unsigned m = 1;
    for (unsigned i = 0; i < nbits; ++i) m = m << 1 | bit(probs[m]);
    return m - (1u << nbits);
  }

 private:
  uint32_t next() { return at_ < d_.size() ? d_[at_++] : (++at_, 0u); }
  void normalize() {
    while (range_ < (1u << 24)) {
      range_ <<= 8;
      code_ = code_ << 8 | next();
    }
  }
  const std::vector<uint8_t>& d_;
  size_t at_;
  uint32_t range_ = 0xffffffffu, code_ = 0;
};

constexpr unsigned kLenCap = 31, kLenEsc = 96, kZEsc = 15;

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
  RangeDecoder rc(d, at);
  std::vector<uint16_t> len_probs(1024 * 128, 1024), z_probs(8 * 16, 1024);
  unsigned p1 = 0, p2 = 0, zprev = 0;
  for (uint32_t i = 1; i < runs; ++i) {
    const unsigned s = rc.tree(&len_probs[((std::min(p1, kLenCap) << 5) | std::min(p2, kLenCap)) * 128], 7);
    uint32_t len = s;
    if (s >= kLenEsc) {
      const unsigned nb = s - kLenEsc + 7;
      len = 1u << (nb - 1) | rc.direct(nb - 1);
    }
    unsigned z = rc.tree(&z_probs[std::min(zprev, 7u) * 16], 4);
    if (z == kZEsc) {
      const unsigned nb = rc.direct(6);
      z = ((1u << (nb - 1)) | rc.direct(nb - 1)) + kZEsc - 1;   // (a difference of 2^32 and more does not occur: the stream's own check)
    }
    first += len;   // the length of the run before
    value += z & 1 ? -static_cast<int64_t>((z + 1) >> 1) : static_cast<int64_t>(z >> 1);
    out.start.push_back(first);
    out.bits.push_back(static_cast<uint32_t>(value));
    zprev = z;
    p2 = p1;
    p1 = len;
  }
  return out;
}

// Decoded on first use, one binade at a time (the table of exponent field 123 is 3.6 million runs, 29 MB).
const Binade& binade(int field) {
  static std::once_flag once[kCosLast - kCosFirst + 1];
  static std::unique_ptr<Binade> all[kCosLast - kCosFirst + 1];
  const size_t k = static_cast<size_t>(field - kCosFirst);
  std::call_once(once[k], [k] { all[k] = std::make_unique<Binade>(decode(kCosRuns[k], kCosRunCounts[k])); });
  return *all[k];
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
