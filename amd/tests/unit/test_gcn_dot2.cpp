// v_dot2_f32_f16 and v_dot2c_f32_f16 of gfx1030 (and gfx1031, which gave the same bits): the card's result is the exact sum of the two products and
// the float, rounded once to nearest even, a denormal addend read as zero (issue #730; tools/numerics/amd/gfx1030.dot2.txt, 4,931 operand rows run on
// an RX 6800 and an RX 6700 XT; 400,000 random rows were checked against the exact sum when the file was made). The simulator summed in double, which
// rounds at every step and is not that when the three terms span more than 53 bits (1,131 of those 400,000 rows).
//
// Two checks. (1) asm_dot2.gfx1030.o (the VOP3P form, the VOP2 form, and the VOP3P form with a negated addend; it was run on both cards) on the
// file's rows, bit for bit, with the tier off and on. (2) The routine that does the sum (packed::dot2_exact_sum_odd) against an exact integer sum
// on random operands, where it fits in 128 bits: no card in this check, so it holds the rule to its definition (the rows hold the definition to the card).
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "../../src/packed_math.hpp"
#include "vgpu/amd_codeobject.hpp"
#include "vgpu/amd_exec.hpp"
#include "vgpu/amd_gcn.hpp"
#include "vtest.hpp"

using namespace vgpu;

namespace {

struct Row { uint32_t a, b, c, dot2, dot2c; };

std::vector<Row> rows() {
  std::ifstream f(std::string(VGPU_SOURCE_DIR) + "/tools/numerics/amd/gfx1030.dot2.txt");
  if (!f) throw vtest::Failure("no tools/numerics/amd/gfx1030.dot2.txt");
  std::vector<Row> v;
  std::string line;
  while (std::getline(f, line)) {
    unsigned x[5];
    if (!line.empty() && line[0] != '#' && std::sscanf(line.c_str(), "%x %x %x %x %x", x, x + 1, x + 2, x + 3, x + 4) == 5) v.push_back({x[0], x[1], x[2], x[3], x[4]});
  }
  return v;
}

// The kernel on the rows: three words a row (v_dot2_f32_f16, v_dot2c_f32_f16, the negated-addend form) and a pad.
int run(bool tier) {
  const std::string path = std::string(VGPU_SOURCE_DIR) + "/amd/tests/data/asm_dot2.gfx1030.o";
  std::ifstream f(path, std::ios::binary);
  if (!f) throw vtest::Failure("no code object at " + path);
  const amd::CodeObject o = amd::load_code_object(std::string((std::istreambuf_iterator<char>(f)), {}), path);
  const std::vector<Row> r = rows();
  VCHECK(r.size() > 4000);
  const size_t padded = (r.size() + 63) / 64 * 64;
  MemoryManager mem(4ull << 20);
  std::vector<uint32_t> in(padded * 4, 0), out(padded * 4, 0);
  for (size_t i = 0; i < r.size(); ++i) { in[4 * i] = r[i].a; in[4 * i + 1] = r[i].b; in[4 * i + 2] = r[i].c; }
  const uint64_t pin = mem.alloc(in.size() * 4), pout = mem.alloc(out.size() * 4);
  mem.write(pin, in.data(), in.size() * 4);
  const amd::Kernel* k = amd::find_kernel(o, "dot2");
  if (!k) throw vtest::Failure("no kernel named dot2");
  std::vector<uint8_t> buf(k->kernarg_size, 0);
  const uint64_t args[2] = {pin, pout};
  std::memcpy(buf.data(), args, sizeof args);
  amd::Dispatch d;
  d.object = &o;
  d.kernel = k;
  d.kernarg = mem.alloc(buf.size());
  mem.write(d.kernarg, buf.data(), buf.size());
  d.group_size[0] = 64;
  d.groups[0] = static_cast<uint32_t>(padded / 64);
  d.wave_size = 32;
  amd::gcn::tier::set_enabled(tier);
  amd::execute(d, mem);
  amd::gcn::tier::set_enabled(true);
  mem.read(pout, out.data(), out.size() * 4);
  int wrong = 0;
  for (size_t i = 0; i < r.size(); ++i) {
    const uint32_t want[3] = {r[i].dot2, r[i].dot2c, r[i].dot2};
    for (int s = 0; s < 3; ++s)
      if (out[4 * i + s] != want[s] && wrong++ < 8)
        std::fprintf(stderr, "  tier %d row %zu (a %08x b %08x c %08x) form %d: %08x, card %08x\n", tier, i, r[i].a, r[i].b, r[i].c, s, out[4 * i + s], want[s]);
  }
  return wrong;
}

}  // namespace

VTEST(gfx1030_dot2_forms_match_the_cards_on_every_recorded_row) {
  VCHECK_EQ(run(false), 0);
  VCHECK_EQ(run(true), 0);
}

namespace {

uint64_t g_state = 0x9e3779b97f4a7c15ull;
uint64_t next() {
  g_state ^= g_state << 13;
  g_state ^= g_state >> 7;
  g_state ^= g_state << 17;
  return g_state;
}

// A half's value as k * 2^-24 (k an integer, the half finite).
__int128 half_units(uint16_t h) {
  const int e = h >> 10 & 31;
  const int64_t m = h & 1023;
  const int64_t k = e ? (1024 + m) << (e - 1) : m;
  return h >> 15 ? -static_cast<__int128>(k) : static_cast<__int128>(k);
}

// The exact value of a.lo*b.lo + a.hi*b.hi + c (c an ordinary float of exponent -25..60) in units of 2^-48, rounded once to a float, nearest even.
float exact_float(uint32_t a, uint32_t b, uint32_t c) {
  __int128 t = half_units(a & 0xffff) * half_units(b & 0xffff) + half_units(a >> 16) * half_units(b >> 16);
  const int e = static_cast<int>(c >> 23 & 255) - 127;
  __int128 m = (1 << 23) | (c & 0x7fffff);
  m <<= (e - 23 + 48);
  t += c >> 31 ? -m : m;
  if (t == 0) return 0.0f;
  const bool neg = t < 0;
  unsigned __int128 mag = neg ? -static_cast<unsigned __int128>(t) : static_cast<unsigned __int128>(t);
  int top = 0;
  for (unsigned __int128 x = mag; x >>= 1;) ++top;
  float r;
  if (top < 24) {
    r = static_cast<float>(static_cast<uint32_t>(mag));
  } else {
    const int shift = top - 23;
    unsigned __int128 q = mag >> shift;
    const unsigned __int128 rem = mag & ((static_cast<unsigned __int128>(1) << shift) - 1), half = static_cast<unsigned __int128>(1) << (shift - 1);
    if (rem > half || (rem == half && (q & 1))) ++q;
    r = std::ldexp(static_cast<float>(static_cast<uint32_t>(q)), shift);
  }
  return std::ldexp(neg ? -r : r, -48);
}

float f(uint32_t b) { float x; std::memcpy(&x, &b, 4); return x; }

}  // namespace

VTEST(the_exact_sum_of_two_products_and_a_float_rounds_once) {
  int wrong = 0, cancelling = 0;
  for (int i = 0; i < 400000; ++i) {
    uint32_t a = static_cast<uint32_t>(next()), b = static_cast<uint32_t>(next());
    for (uint32_t* x : {&a, &b})   // finite halves only; a third of the halves have a small exponent so that the products span a wide range
      for (int h = 0; h < 2; ++h) {
        uint32_t half = *x >> (16 * h) & 0xffff;
        if ((half >> 10 & 31) == 31) half &= ~(1u << 10);
        if (next() % 3 == 0) half = (half & 0x83ff) | (static_cast<uint32_t>(next() % 12) << 10);
        *x = (*x & ~(0xffffu << (16 * h))) | half << (16 * h);
      }
    uint32_t c = static_cast<uint32_t>(next());
    c = (c & 0x807fffffu) | (static_cast<uint32_t>(102 + next() % 86) << 23);   // exponents -25..60
    if (i % 3 == 0) {   // an addend that nearly cancels the products
      const float s = exact_float(a, b, 0x3f800000u) - 1.0f;   // (a rough sum; the 1.0 keeps the addend in range, the cancelling is by luck and by the next lines)
      uint32_t sb;
      std::memcpy(&sb, &s, 4);
      if (s != 0 && (sb >> 23 & 255) >= 102 && (sb >> 23 & 255) < 188) { c = sb ^ 0x80000000u ^ static_cast<uint32_t>(next() % 3); ++cancelling; }
    }
    const double p0 = double(vgpu::amd::packed::half_to_float(a & 0xffff)) * double(vgpu::amd::packed::half_to_float(b & 0xffff));
    const double p1 = double(vgpu::amd::packed::half_to_float(a >> 16)) * double(vgpu::amd::packed::half_to_float(b >> 16));
    const float got = static_cast<float>(vgpu::amd::packed::dot2_exact_sum_odd(p0, p1, double(f(c))));
    const float want = exact_float(a, b, c);
    if (std::memcmp(&got, &want, 4) != 0 && !(got == 0 && want == 0) && wrong++ < 8)
      std::fprintf(stderr, "  a %08x b %08x c %08x: %.9g, exact %.9g\n", a, b, c, got, want);
  }
  VCHECK(cancelling > 1000);
  VCHECK_EQ(wrong, 0);
}

VTEST_MAIN
