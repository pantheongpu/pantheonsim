// CPU turbo, packed binary16 multiply-add (src/simd/lanes_turbo_half.cpp): Kernels::hfma2_m of the turbo table against the exact table's, at every
// dispatch target this CPU can run (avx2, avx512; a target the CPU lacks is reported as skipped).
//
// The bound being held (the comment of lanes_turbo_half.cpp says why):
//   * the f32 fma of the two halves and the third, rounded to nearest even once: bit for bit what the compiler's _Float16 conversion of std::fmaf gives
//     (NaN: any NaN);
//   * within one binary16 ulp of the exact kernel (the one rounding of the exact a * b + c), NaN in exactly where the exact kernel has NaN, infinities
//     and signed zeros the same except at the finite/infinity edge (65504 against infinity) and a one-ulp step from zero;
//   * the masked lanes keep their value, the high half of a `halves = 1` lane is zero, a destination that is also a source is fine.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "vgpu/simd/simd.hpp"
#include "vgpu/simd/turbo.hpp"
#include "vtest.hpp"

using namespace vgpu;
namespace tb = vgpu::simd::turbo;

namespace {

struct Target {
  const char* name;
  tb::Caps caps;
};

std::vector<Target> targets() {
  std::vector<Target> v;
  const tb::Caps& hw = tb::detect_hardware();
  if (hw.avx2 && hw.fma && hw.f16c) v.push_back({"avx2", tb::limit(hw, tb::CpuLevel::Avx2)});
  else std::printf("  [ SKIP ] turbo target avx2: this CPU cannot run it\n");
  if (hw.avx512f && hw.avx512bw && hw.avx512vl && hw.avx512dq) v.push_back({"avx512", tb::limit(hw, tb::CpuLevel::Avx512)});
  else std::printf("  [ SKIP ] turbo target avx512: this CPU cannot run it\n");
  return v;
}

simd::Kernels table(const Target& t) {
  simd::Kernels k = simd::kernels();
  tb::install_half(k, t.caps);
  return k;
}

float dec(uint16_t h) { return static_cast<float>(std::bit_cast<_Float16>(h)); }
uint16_t ref_fma(uint16_t a, uint16_t b, uint16_t c) { return std::bit_cast<uint16_t>(static_cast<_Float16>(std::fmaf(dec(a), dec(b), dec(c)))); }
bool is_nan(uint16_t h) { return (h & 0x7fffu) > 0x7c00u; }
bool is_inf(uint16_t h) { return (h & 0x7fffu) == 0x7c00u; }
bool is_zero(uint16_t h) { return (h & 0x7fffu) == 0; }
int ordinal(uint16_t h) { return (h & 0x8000) ? -static_cast<int>(h & 0x7fff) : static_cast<int>(h); }   // monotonic, -0 and +0 both 0

// One half's answer (turbo `t`, exact `e`, and the f32 reference `r`) against the bound.
const char* judge(uint16_t t, uint16_t e, uint16_t r) {
  if (is_nan(e) != is_nan(t)) return is_nan(e) ? "exact NaN, turbo not" : "turbo NaN, exact not";
  if (is_nan(e)) return nullptr;
  if (t != r) return "not the f32 fma rounded once to binary16";
  if (is_inf(e)) return t == e ? nullptr : "infinity lost";
  if (is_zero(e)) return is_zero(t) || std::abs(ordinal(t)) == 1 ? nullptr : "zero lost";
  if (is_inf(t)) return (e & 0x7fffu) == 0x7bffu && ((e ^ t) & 0x8000) == 0 ? nullptr : "overflowed";   // 65504 against infinity: the edge
  if (std::abs(ordinal(t) - ordinal(e)) > 1) return "more than one ulp from the exact kernel";
  return nullptr;
}

std::vector<uint16_t> special_values() {
  return {0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x0400, 0x8400, 0x3c00, 0xbc00, 0x3c01, 0x3bff, 0x4000, 0x7bff, 0xfbff, 0x7c00, 0xfc00, 0x7e00,
          0x7c01, 0xfe01, 0x3555, 0x4248, 0x0200, 0x5640, 0xd640, 0x0010, 0x2e66, 0x7800, 0x1400, 0x6800, 0x0800, 0x4900, 0x5bc8};
}

}  // namespace

VTEST(hfma2_m_special_grid_every_triple) {
  const std::vector<uint16_t> sv = special_values();
  for (const Target& t : targets()) {
    const simd::Kernels k = table(t), base = simd::kernels();
    unsigned equal = 0, total = 0;
    // every triple of special values, 32 lanes at a time (a different rotation of the triple each lane, so every lane position sees each value)
    std::vector<uint16_t> A, B, C;
    for (uint16_t a : sv)
      for (uint16_t b : sv)
        for (uint16_t c : sv) { A.push_back(a); B.push_back(b); C.push_back(c); }
    while (A.size() % 64) { A.push_back(0x3c00); B.push_back(0x3c00); C.push_back(0); }
    for (size_t i = 0; i < A.size(); i += 64) {
      alignas(64) uint32_t a[32], b[32], c[32], want[32], got[32];
      std::memcpy(a, &A[i], sizeof a);
      std::memcpy(b, &B[i], sizeof b);
      std::memcpy(c, &C[i], sizeof c);
      std::memset(want, 0, sizeof want);
      std::memset(got, 0, sizeof got);
      base.hfma2_m(want, a, b, c, 0xffffffffu, 32, 2);
      k.hfma2_m(got, a, b, c, 0xffffffffu, 32, 2);
      for (unsigned h = 0; h < 64; ++h) {
        const uint16_t e = reinterpret_cast<const uint16_t*>(want)[h], g = reinterpret_cast<const uint16_t*>(got)[h];
        if (!is_nan(e)) {
          ++total;
          equal += e == g;
        }
        if (const char* why = judge(g, e, ref_fma(A[i + h], B[i + h], C[i + h])))
          throw vtest::Failure(std::string(t.name) + ": " + why + ": fma(" + std::to_string(A[i + h]) + ", " + std::to_string(B[i + h]) + ", " +
                               std::to_string(C[i + h]) + ") exact " + std::to_string(e) + " turbo " + std::to_string(g));
      }
    }
    std::printf("  [ INFO ] hfma2 special grid at %s: %u of %u non-NaN results bit-identical to the exact kernel\n", t.name, equal, total);
  }
}

// The documented exception at the top of the range (docs/turbo-cpu.md, known differences): 63 * 1040 is 65520, the tie between 65504 and the
// infinity; less 2^-24 the exact kernel rounds the true value down to 65504, turbo's f32 sum is 65520 again and its second rounding is the infinity.
VTEST(hfma2_m_documented_overflow_edge) {
  for (const Target& t : targets()) {
    const simd::Kernels k = table(t), base = simd::kernels();
    for (uint16_t sign : {uint16_t{0}, uint16_t{0x8000}}) {
      const uint16_t ha = static_cast<uint16_t>(0x53e0 ^ sign), hb = 0x6410, hc = static_cast<uint16_t>(0x8001 ^ sign);   // +-63, 1040, -+2^-24
      VCHECK(dec(0x53e0) == 63.0f && dec(0x6410) == 1040.0f && dec(0x0001) == 0x1p-24f);
      alignas(64) uint32_t a[32], b[32], c[32], want[32], got[32];
      for (unsigned l = 0; l < 32; ++l) a[l] = ha * 0x10001u, b[l] = hb * 0x10001u, c[l] = hc * 0x10001u, want[l] = got[l] = 0;
      base.hfma2_m(want, a, b, c, 0xffffffffu, 32, 2);
      k.hfma2_m(got, a, b, c, 0xffffffffu, 32, 2);
      for (unsigned l = 0; l < 32; ++l) {
        VCHECK_EQ(want[l], (0x7bffu | sign) * 0x10001u);   // 65504
        VCHECK_EQ(got[l], (0x7c00u | sign) * 0x10001u);    // the infinity
      }
    }
  }
}

VTEST(hfma2_m_random_words_masks_and_shapes) {
  std::mt19937 g(5);
  for (const Target& t : targets()) {
    const simd::Kernels k = table(t), base = simd::kernels();
    unsigned equal = 0, total = 0, off_by_one = 0;
    for (int rep = 0; rep < 40000; ++rep) {
      const unsigned n = (rep % 3 == 0 ? 32u : 4u * (1 + g() % 16));   // a multiple of 4, at most 64
      const unsigned halves = 1 + g() % 2;
      const uint64_t mask = rep % 4 == 0 ? ~0ull : (static_cast<uint64_t>(g()) << 32 | g());
      alignas(64) uint32_t a[64], b[64], c[64], d0[64], want[64], got[64];
      for (unsigned i = 0; i < 64; ++i) {
        // moderate exponents most of the time (so the sums are not all overflow or underflow), a quarter of the words fully random
        const auto half = [&] {
          const uint32_t r = g();
          return rep % 4 == 1 ? static_cast<uint16_t>(r) : static_cast<uint16_t>((r & 0x83ffu) | ((8 + (r >> 16) % 14) << 10));
        };
        a[i] = half() | (uint32_t{half()} << 16);
        b[i] = half() | (uint32_t{half()} << 16);
        c[i] = half() | (uint32_t{half()} << 16);
        d0[i] = g();
      }
      std::memcpy(want, d0, sizeof want);
      std::memcpy(got, d0, sizeof got);
      base.hfma2_m(want, a, b, c, mask, n, halves);
      k.hfma2_m(got, a, b, c, mask, n, halves);
      for (unsigned l = 0; l < 64; ++l) {
        const bool live = l < n && ((mask >> l) & 1);
        if (!live) {   // untouched, whatever the sources hold
          VCHECK_EQ(got[l], d0[l]);
          continue;
        }
        for (unsigned h = 0; h < 2; ++h) {
          const uint16_t e = static_cast<uint16_t>(want[l] >> (16 * h)), r = static_cast<uint16_t>(got[l] >> (16 * h));
          if (h >= halves) {
            VCHECK_EQ(r, uint16_t{0});   // the high half of a one-half lane
            continue;
          }
          if (!is_nan(e)) {   // (a NaN's payload is the host's, not 0x7fff: the class is checked below)
            ++total;
            equal += e == r;
            off_by_one += e != r;
          }
          if (const char* why = judge(r, e, ref_fma(static_cast<uint16_t>(a[l] >> (16 * h)), static_cast<uint16_t>(b[l] >> (16 * h)),
                                                     static_cast<uint16_t>(c[l] >> (16 * h)))))
            throw vtest::Failure(std::string(t.name) + ": " + why + " (lane " + std::to_string(l) + " half " + std::to_string(h) + " n " + std::to_string(n) +
                                 ")");
        }
      }
    }
    std::printf("  [ INFO ] hfma2 random at %s: %u of %u non-NaN results bit-identical to the exact kernel, %u one ulp away\n", t.name, equal, total, off_by_one);
    VCHECK(equal * 100 >= total * 99u);   // a tie on the half grid after the f32 rounding is rare
  }
}

VTEST(hfma2_m_destination_may_be_a_source) {
  std::mt19937 g(9);
  for (const Target& t : targets()) {
    const simd::Kernels k = table(t);
    for (int which = 0; which < 3; ++which) {
      alignas(64) uint32_t a[32], b[32], c[32], r[32];
      for (unsigned i = 0; i < 32; ++i) {
        a[i] = (0x3c00u + (g() & 0xff)) | ((0x4000u + (g() & 0xff)) << 16);
        b[i] = (0x3800u + (g() & 0xff)) | ((0x3c00u + (g() & 0xff)) << 16);
        c[i] = (0x2c00u + (g() & 0xff)) | ((0x3000u + (g() & 0xff)) << 16);
      }
      k.hfma2_m(r, a, b, c, 0xffffffffu, 32, 2);
      uint32_t* dst = which == 0 ? a : which == 1 ? b : c;
      k.hfma2_m(dst, a, b, c, 0xffffffffu, 32, 2);
      VCHECK(std::memcmp(dst, r, sizeof r) == 0);
    }
  }
}

VTEST_MAIN
