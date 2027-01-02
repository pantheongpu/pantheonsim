// CPU turbo, bf16 (src/simd/lanes_turbo_bf16.cpp): the packed bf16 HFMA2 and the f32 to f16/bf16 conversions against the exact engine,
// at every dispatch target the host can run (avx2, avx512, bf16: a target the host lacks is reported as skipped, not passed).
//
// Bounds under test (the same as the file's header states):
//   hfma2_bf_m: every half is within 1 bf16 ulp of the exact kernel's (the Base table's: binary64 with round-to-odd, one rounding); NaN
//     stays NaN (payload free), an infinity stays an infinity, a zero keeps its sign; a finite exact result may become an infinity only
//     at the overflow threshold; lanes outside the mask and tail lanes are untouched; d may be a source.
//   f2fp_pack: bit for bit the scalar reference (the interpreter's own rule), except that a bf16 NaN of the AVX512-BF16 target may
//     carry a payload (class only).
//   f2f_narrow32 (the four rounding modes) and f2f_widen16 (every half there is): bit for bit the scalar reference, no exception.
//   The executor's F2F under --mode turbo (patches/0007: which half, |x| and -x, the rounding mode, a partial warp): SASS kernels run with
//     the turbo kernels and with VGPU_FASTPATH=0 (the general path, which has no turbo in it) must store the same words.
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "vgpu/exec/launch.hpp"
#include "vgpu/memory.hpp"
#include "vgpu/registry.hpp"
#include "vgpu/sass/exec.hpp"
#include "vgpu/sass/sass.hpp"
#include "vgpu/simd/fp16.hpp"
#include "vgpu/simd/simd.hpp"
#include "vgpu/simd/turbo.hpp"
#include "vgpu/simd/turbo_bf16.hpp"
#include "turbo_exec_test.hpp"
#include "vtest.hpp"

using namespace vgpu::simd;

namespace {

// The gate (VGPU_ENTERPRISE_MODE=turbo) is read once, the first time it is asked: before anything runs. Only the executor test needs it (the
// others install the kernels themselves).
const int g_env = (setenv("VGPU_ENTERPRISE_MODE", "turbo", 1), 0);

struct Target {
  const char* name;
  turbo::Caps caps;
  bool runnable;
};

std::vector<Target> targets() {
  const turbo::Caps& hw = turbo::detect_hardware();
  const bool base = hw.avx2 && hw.fma && hw.f16c;
  const turbo::CpuLevel level = turbo::cpu_level_of(hw);
  return {{"avx2", turbo::limit(hw, turbo::CpuLevel::Avx2), base},
          {"avx512", turbo::limit(hw, turbo::CpuLevel::Avx512), base && level >= turbo::CpuLevel::Avx512},
          {"bf16", turbo::limit(hw, turbo::CpuLevel::Bf16), base && level >= turbo::CpuLevel::Bf16 && hw.avx512bf16}};
}

std::string hex(uint32_t v) {
  char b[16];
  std::snprintf(b, sizeof b, "%08x", v);
  return b;
}

double bf(uint32_t h) { return static_cast<double>(std::bit_cast<float>((h & 0xffffu) << 16)); }
bool is_nan16(uint32_t h) { return (h & 0x7fffu) > 0x7f80u; }
bool is_inf16(uint32_t h) { return (h & 0x7fffu) == 0x7f80u; }
// bf16 bits on the line of the representable values: -0 and +0 are both 0, neighbours differ by 1.
int64_t order(uint32_t h) { return (h & 0x8000u) ? -static_cast<int64_t>(h & 0x7fffu) : static_cast<int64_t>(h & 0x7fffu); }

const uint16_t kSpecial[] = {0x0000, 0x8000, 0x0001, 0x8001, 0x007f, 0x0080, 0x0081, 0x3f80, 0xbf80, 0x7f7f, 0xff7f, 0x7f80, 0xff80,
                             0x7fc0, 0x7f81, 0xffc1, 0x4049, 0x0040, 0x4f80, 0x5f00, 0x1f80, 0x3fc0, 0x7f00, 0x0100, 0x3f81,
                             0x3f7f, 0x7e80, 0x2000, 0xa000, 0x3f00, 0x4000, 0x7b00, 0x3b80, 0x0010, 0x7fff};
constexpr size_t kNSpecial = sizeof kSpecial / sizeof kSpecial[0];

// One half of a result against the exact one; `r` is the exact value a * b + c in binary64 (for the overflow rule).
void check_half(uint32_t want, uint32_t got, double r, const std::string& what) {
  const auto fail = [&](const char* why) {
    throw vtest::Failure(what + ": " + why + ": got 0x" + hex(got & 0xffffu) + " want 0x" + hex(want & 0xffffu));
  };
  if (is_nan16(want)) {
    if (!is_nan16(got)) fail("NaN lost");
    return;
  }
  if (is_nan16(got)) fail("NaN made");
  if (is_inf16(want)) {
    if (!is_inf16(got) || (got >> 15) != (want >> 15)) fail("infinity lost");
    return;
  }
  if (is_inf16(got)) {   // finite became infinite: only at the overflow threshold, bf16 max + half an ulp
    const double thr = std::ldexp(2.0 - std::ldexp(1.0, -8), 127);
    if (!((want & 0x7fffu) == 0x7f7fu && std::fabs(r) >= thr * (1 - std::ldexp(1.0, -22)) && (got >> 15) == (want >> 15))) fail("infinity made");
    return;
  }
  if (std::llabs(order(got) - order(want)) > 1) fail("more than 1 ulp");
  if ((want & 0x7fffu) == 0 && (got & 0x7fffu) == 0 && got != want) fail("sign of zero");
}

struct Stats {
  uint64_t halves = 0, differ = 0;
};

void run_hfma(const Target& t, Stats& st) {
  const Kernels exact = kernels_for(Level::Base);
  Kernels k = kernels_for(Level::Base);
  turbo::install_bf16(k, t.caps);
  VCHECK(k.hfma2_bf_m != exact.hfma2_bf_m);   // the hook took
  std::mt19937 rng(7);
  const unsigned sizes[] = {4, 8, 12, 20, 32, 64};
  for (int round = 0; round < 60000; ++round) {
    const unsigned n = sizes[round % 6];
    uint32_t a[64], b[64], c[64], d[64], d0[64], e[64];
    for (unsigned i = 0; i < n; ++i) {
      uint16_t av[2], bv[2], cv[2];
      for (int h = 0; h < 2; ++h) {
        const unsigned kind = round % 7;
        if (kind == 0) {   // random bits
          av[h] = rng(), bv[h] = rng(), cv[h] = rng();
        } else if (kind == 1 || kind == 2) {   // the special values
          av[h] = kSpecial[rng() % kNSpecial], bv[h] = kSpecial[rng() % kNSpecial], cv[h] = kSpecial[rng() % kNSpecial];
        } else if (kind == 3) {   // c cancels the product, or is one ulp off it
          av[h] = (rng() & 0xbfff) | 0x2000, bv[h] = (rng() & 0xbfff) | 0x2000;
          const float p = static_cast<float>(-bf(av[h]) * bf(bv[h]));
          cv[h] = static_cast<uint16_t>((std::bit_cast<uint32_t>(p) >> 16) + (rng() % 3) - 1);
        } else if (kind == 4) {   // ties: a = 1, c eight binades below b, so that the f32 sum lands on a bf16 tie
          av[h] = 0x3f80, bv[h] = (rng() & 0x7fff) | 0x1000, cv[h] = static_cast<uint16_t>(((bv[h] & 0x7f80u) - 0x0400u) | (rng() & 0x807fu));
          if (rng() & 1) bv[h] |= 0x8000;
        } else if (kind == 5) {   // near powers of two and near the top of the range
          static const uint16_t near[] = {0x3f7f, 0x3f80, 0x3f81, 0x7f7f, 0x7f7e, 0x4000, 0x3fff, 0x0080, 0x007f, 0x0081, 0x7b00, 0x7b01, 0x7aff};
          av[h] = near[rng() % 13] | (rng() & 0x8000), bv[h] = near[rng() % 13] | (rng() & 0x8000), cv[h] = near[rng() % 13] | (rng() & 0x8000);
        } else {   // small magnitudes: products into the f32 and bf16 subnormals
          av[h] = (rng() & 0x8000) | (rng() % 0x0200), bv[h] = (rng() & 0x8000) | (0x3000 + rng() % 0x0500), cv[h] = (rng() & 0x8000) | (rng() % 0x0100);
        }
      }
      a[i] = av[0] | uint32_t{av[1]} << 16, b[i] = bv[0] | uint32_t{bv[1]} << 16, c[i] = cv[0] | uint32_t{cv[1]} << 16;
      d0[i] = rng();
    }
    uint64_t mask = round % 4 == 0 ? ~uint64_t{0} : (static_cast<uint64_t>(rng()) << 32) | rng();
    const bool alias = round % 5 == 0;   // d is a
    std::memcpy(d, alias ? a : d0, sizeof d);
    if (alias) std::memcpy(d0, a, sizeof d0);
    const uint32_t* src_a = alias ? d : a;
    std::memcpy(e, d0, sizeof e);
    exact.hfma2_bf_m(e, a, b, c, mask, n);   // (reads a, not d: d0 holds the destination's old words)
    k.hfma2_bf_m(d, src_a, b, c, mask, n);
    for (unsigned i = 0; i < n; ++i) {
      if (!((mask >> i) & 1)) {
        if (d[i] != d0[i]) throw vtest::Failure(std::string(t.name) + ": masked-off lane " + std::to_string(i) + " written");
        continue;
      }
      for (int h = 0; h < 2; ++h) {
        const double r = bf(a[i] >> (16 * h)) * bf(b[i] >> (16 * h)) + bf(c[i] >> (16 * h));
        const std::string what = std::string(t.name) + " hfma2_bf_m round " + std::to_string(round) + " lane " + std::to_string(i) + " half " +
                                 std::to_string(h) + " (a=0x" + hex(a[i]) + " b=0x" + hex(b[i]) + " c=0x" + hex(c[i]) + ")";
        const uint32_t w = (e[i] >> (16 * h)) & 0xffffu, g = (d[i] >> (16 * h)) & 0xffffu;
        check_half(w, g, r, what);
        ++st.halves;
        st.differ += w != g && !(is_nan16(w) && is_nan16(g));
      }
    }
    // The lanes past n are not this kernel's.
    for (unsigned i = n; i < 64; ++i)
      if (d[i] != (alias ? a[i] : d0[i]) && d[i] != d0[i]) throw vtest::Failure(std::string(t.name) + ": a word past n written");
  }
}

// Scalar references of the conversions: the interpreter's own rules.
uint32_t ref_half(float x, bool bf16) { return x != x ? 0x7fffu : bf16 ? f32_to_bf16_bits(x) : f32_to_f16_bits(x); }
// In a rounding mode (0 nearest even, 1 .RM, 2 .RP, 3 .RZ): the executor's cv_f2f rounds the value once, from a double.
uint32_t ref_half(float x, bool bf16, unsigned rnd) {
  return x != x || rnd == 0 ? ref_half(x, bf16) : narrow_from_double(static_cast<double>(x), bf16 ? 4 : 1, rnd);
}
// F2F f16 to f32: the half as an f32, |x| and -x on everything but a NaN, which is 0x7fffffff.
uint32_t ref_widen(uint32_t half, unsigned mods) {
  float x = f16_to_f32(static_cast<uint16_t>(half));
  if (x != x) return 0x7fffffffu;
  if (mods & 1) x = std::fabs(x);
  if (mods & 2) x = -x;
  return std::bit_cast<uint32_t>(x);
}

std::vector<uint32_t> float_inputs(std::mt19937& rng) {
  std::vector<uint32_t> v = {0u, 0x80000000u, 1u, 0x80000001u, 0x007fffffu, 0x807fffffu, 0x00800000u, 0x3f800000u, 0xbf800000u, 0x7f7fffffu,
                             0xff7fffffu, 0x7f800000u, 0xff800000u, 0x7fc00000u, 0xffc00000u, 0x7f800001u, 0x7fffffffu, 0xffffffffu,
                             0x477fe000u, 0x477fefffu, 0x477ff000u, 0x38800000u, 0x387fc000u, 0x33000000u, 0x33000001u, 0x32ffffffu,
                             0x3f808000u, 0x3f818000u, 0x3f7f8000u, 0x7f7f8000u, 0x7f7f7fffu, 0x7f7f8001u, 0x47800000u};
  for (int i = 0; i < 200000; ++i) {
    uint32_t u = rng();
    if (i % 4 == 1) u &= 0x807fffffu;                 // subnormals
    else if (i % 4 == 2) u = (u & 0xffff0000u) | 0x8000u;   // bf16 ties
    else if (i % 4 == 3) u = (u & 0xffffe000u) | 0x1000u;   // f16 ties
    v.push_back(u);
  }
  return v;
}

void run_convert(const Target& t) {
  Kernels k = kernels_for(Level::Base);
  turbo::install_bf16(k, t.caps);
  VCHECK(turbo::f2fp_pack != nullptr && turbo::f2f_narrow32 != nullptr && turbo::f2f_widen16 != nullptr);
  std::mt19937 rng(11);
  std::vector<uint32_t> in = float_inputs(rng);
  while (in.size() % 32) in.push_back(0);
  const bool payload_nan = std::string(t.name) == "bf16";   // the AVX512-BF16 target keeps a bf16 NaN's payload
  for (size_t i = 0; i + 32 <= in.size(); i += 32) {
    uint32_t a[32], b[32], r[32];
    for (int l = 0; l < 32; ++l) a[l] = in[i + l], b[l] = in[(i * 7 + 13 * l + 5) % in.size()];
    for (int bfmt = 0; bfmt < 2; ++bfmt)
      for (int relu = 0; relu < 2; ++relu) {
        turbo::f2fp_pack(r, a, b, bfmt, relu);
        for (int l = 0; l < 32; ++l) {
          const auto prep = [&](uint32_t u) {
            float x = std::bit_cast<float>(u);
            if (relu && x == x && (u >> 31)) x = 0;
            return x;
          };
          const uint32_t want = ref_half(prep(a[l]), bfmt) << 16 | ref_half(prep(b[l]), bfmt);
          bool ok = r[l] == want;
          if (!ok && bfmt && payload_nan)   // class only, per half
            ok = (is_nan16(want >> 16) ? is_nan16(r[l] >> 16) : (r[l] >> 16) == (want >> 16)) &&
                 (is_nan16(want) ? is_nan16(r[l]) : (r[l] & 0xffffu) == (want & 0xffffu));
          if (!ok)
            throw vtest::Failure(std::string(t.name) + " f2fp_pack " + (bfmt ? "bf16" : "f16") + (relu ? " relu" : "") + " a=0x" + hex(a[l]) +
                                 " b=0x" + hex(b[l]) + ": got 0x" + hex(r[l]) + " want 0x" + hex(want));
        }
      }
    for (unsigned mods = 0; mods < 4; ++mods)
      for (int bfmt = 0; bfmt < 2; ++bfmt)
        for (unsigned rnd = 0; rnd < 4; ++rnd) {
          turbo::f2f_narrow32(r, a, mods, bfmt, rnd);
          for (int l = 0; l < 32; ++l) {
            float x = std::bit_cast<float>(a[l]);
            if (x == x) {
              if (mods & 1) x = std::fabs(x);
              if (mods & 2) x = -x;
            }
            const uint32_t want = ref_half(x, bfmt, rnd);
            if (r[l] != want)
              throw vtest::Failure(std::string(t.name) + " f2f_narrow32 " + (bfmt ? "bf16" : "f16") + " mods " + std::to_string(mods) + " rnd " +
                                   std::to_string(rnd) + " x=0x" + hex(a[l]) + ": got 0x" + hex(r[l]) + " want 0x" + hex(want));
          }
        }
  }
  // f16 to f32: all 65536 halves, in the low and in the high half of the word (the other half is noise), with |x| and -x.
  for (uint32_t h0 = 0; h0 < 0x10000u; h0 += 32)
    for (unsigned part = 0; part < 2; ++part)
      for (unsigned mods = 0; mods < 4; ++mods) {
        uint32_t x[32], r[32];
        for (uint32_t l = 0; l < 32; ++l) x[l] = part ? (h0 + l) << 16 | (rng() & 0xffffu) : (rng() & 0xffff0000u) | (h0 + l);
        turbo::f2f_widen16(r, x, part, mods);
        for (uint32_t l = 0; l < 32; ++l)
          if (r[l] != ref_widen(h0 + l, mods))
            throw vtest::Failure(std::string(t.name) + " f2f_widen16 half 0x" + hex(h0 + l) + " part " + std::to_string(part) + " mods " +
                                 std::to_string(mods) + ": got 0x" + hex(r[l]) + " want 0x" + hex(ref_widen(h0 + l, mods)));
      }
}

}  // namespace

VTEST(turbo_bf16_hfma2_at_every_target) {
  for (const Target& t : targets()) {
    if (!t.runnable) {
      std::printf("  skipped: target %s (not on this host)\n", t.name);
      continue;
    }
    Stats st;
    run_hfma(t, st);
    std::printf("  %s: %llu halves, %llu differ from the exact kernel (all within 1 ulp)\n", t.name, static_cast<unsigned long long>(st.halves),
                static_cast<unsigned long long>(st.differ));
  }
}

// The documented exception at the top of the range (docs/turbo-cpu.md, known differences): 7 * 2^60 times 73 * 2^59 is 2^128 - 2^119, the tie
// between the largest bf16 and the infinity; less 1 the exact kernel rounds the true value down to the largest number, turbo's f32 sum is the
// tie again and its second rounding is the infinity.
VTEST(turbo_bf16_hfma2_documented_overflow_edge) {
  const auto bits16 = [](float f) { return std::bit_cast<uint32_t>(f) >> 16; };
  for (const Target& t : targets()) {
    if (!t.runnable) continue;
    const Kernels exact = kernels_for(Level::Base);
    Kernels k = kernels_for(Level::Base);
    turbo::install_bf16(k, t.caps);
    for (uint32_t sign : {0u, 0x8000u}) {
      const uint32_t ha = bits16(7.0f * 0x1p60f) ^ sign, hb = bits16(73.0f * 0x1p59f), hc = bits16(-1.0f) ^ sign;
      uint32_t a[32], b[32], c[32], want[32], got[32];
      for (unsigned l = 0; l < 32; ++l) a[l] = ha * 0x10001u, b[l] = hb * 0x10001u, c[l] = hc * 0x10001u, want[l] = got[l] = 0;
      exact.hfma2_bf_m(want, a, b, c, ~uint64_t{0}, 32);
      k.hfma2_bf_m(got, a, b, c, ~uint64_t{0}, 32);
      for (unsigned l = 0; l < 32; ++l) {
        VCHECK_EQ(want[l], (0x7f7fu | sign) * 0x10001u);   // the largest bf16
        VCHECK_EQ(got[l], (0x7f80u | sign) * 0x10001u);    // the infinity
      }
    }
  }
}

VTEST(turbo_bf16_conversions_at_every_target) {
  for (const Target& t : targets()) {
    if (!t.runnable) continue;
    run_convert(t);
  }
}

// ---- F2F in the executor ----------------------------------------------------------------------------------------------------------
// SASS for sm_86, word by word (the encodings of tests/unit/test_sass_alu_runs.cpp; the F2F words are checked field by field against
// the decoder). A thread shapes R1 from its number, converts it into R2..R9 and stores R1..R9.
namespace exec_test {
// F2F.<dsize>.<ssize>[.rnd] Rd, [-][|]Rb[.H1][|]. Sizes as the decoder's: 1 f16, 2 f32, 4 bf16.
Word f2f(unsigned d, unsigned b, unsigned dsize, unsigned ssize, unsigned rnd, unsigned mods, unsigned part = 0) {
  Word w = word(0x000e240000000000ull | uint64_t{ssize} << 20 | (dsize == 4 ? 0x2000u : dsize << 11) | rnd << 14, 0x7304, d, 0, b);
  w.lo |= uint64_t{part} << 60 | uint64_t{mods & 1} << 62 | uint64_t{mods >> 1} << 63;
  const vgpu::sass::Instr ins = vgpu::sass::decode(w, 0, 86);
  VCHECK(ins.op == vgpu::sass::Op::F2F && ins.f[0] == dsize && ins.f[1] == ssize && ins.f[3] == rnd && ins.f[5] == part);
  VCHECK(ins.dst[0].reg == d && ins.src[0].reg == b && ins.src[0].abs == ((mods & 1) != 0) && ins.src[0].neg == ((mods & 2) != 0));
  return w;
}

// What R1 holds, by class: (noise & and_m) | or_m, plus the thread number at bit 23 (an exponent that grows with the lane) if `ramp`.
struct Shape {
  const char* name;
  uint32_t and_m, or_m;
  bool ramp;
};
const Shape kShapes[] = {{"any bits", 0xffffffffu, 0, false},
                         {"zeros and subnormals", 0x807fffffu, 0, false},
                         {"infinities and NaNs", 0x807fffffu, 0x7f800000u, false},
                         {"f16 range, low", 0x807fffffu, 0x60u << 23, true},      // 2^-31 .. 2^1: under the f16 subnormals and through them
                         {"f16 range, high", 0x807fffffu, 0x70u << 23, true},     // 2^-15 .. 2^17: the normals and past the largest
                         {"f16 ties", 0x807fe000u, 0x1000u | 0x68u << 23, true},
                         {"bf16 ties", 0x807f0000u, 0x8000u | 0x70u << 23, true},
                         {"f16 overflow edge", 0x80000fffu, 0x477fe000u, false},   // 65504 .. 65520: the tie to infinity is in it
                         {"bf16 overflow edge", 0x8000ffffu, 0x7f7f0000u, false}};

// family 0 .. 3: f32 to f16 (R2..R5) and to bf16 (R6..R9) in the four rounding modes, the source's |x| and -x differing with the family;
// family 4: f16 to f32 of each half with every modifier, of a narrowed result, and with the destination as the source.
std::vector<Word> kernel(const Shape& s, unsigned family) {
  std::vector<Word> c;
  c.push_back(word(0x000e220000002100ull, 0x7919, 0, 0, 0));                                     // S2R R0, SR_TID.X
  c.push_back(word(0x000fc60000000f00ull, 0x7a02, 12, 0, 0x5800));                               // MOV R12, c[0x0][0x160]
  c.push_back(word(0x000fc60000000f00ull, 0x7a02, 13, 0, 0x5900));                               // MOV R13, c[0x0][0x164]
  c.push_back(word(0x000fe200078e0000ull | 12, 0x7825, 14, 0, kStride));                         // IMAD.WIDE.U32 R14, R0, kStride, R12
  c.push_back(imadi(1, 0, 0x9e3779b1u & 0x7fffffffu, kRZ));                                      // noise that differs from lane to lane
  c.push_back(imad(1, 1, 1, 0));
  c.push_back(shf_li(6, 1, 13));
  c.push_back(lop3(1, 1, 6, 0x3c));
  c.push_back(imadi(1, 1, 0x2545f491u, 0));
  c.push_back(movi(5, s.and_m));
  c.push_back(lop3(1, 1, 5, 0xc0));
  c.push_back(movi(5, s.or_m));
  c.push_back(lop3(1, 1, 5, 0xfc));
  if (s.ramp) {
    c.push_back(shf_li(6, 0, 23));
    c.push_back(iadd3(1, 1, 6));
  }
  if (family < 4) {
    for (unsigned rnd = 0; rnd < 4; ++rnd) {
      c.push_back(f2f(2 + rnd, 1, 1, 2, rnd, (rnd + family) & 3));
      c.push_back(f2f(6 + rnd, 1, 4, 2, rnd, (rnd + family) & 3));
    }
  } else {
    c.push_back(f2f(2, 1, 2, 1, 0, 0));
    c.push_back(f2f(3, 1, 2, 1, 0, 0, 1));
    c.push_back(f2f(4, 1, 2, 1, 0, 1));
    c.push_back(f2f(5, 1, 2, 1, 0, 2, 1));
    c.push_back(f2f(6, 1, 2, 1, 0, 3));
    c.push_back(f2f(7, 1, 1, 2, 0, 0));      // a narrowed value widened again, in place
    c.push_back(f2f(7, 7, 2, 1, 0, 0));
    c.push_back(f2f(8, 1, 2, 1, 3, 1, 1));   // (a rounding mode on an exact conversion changes nothing)
    c.push_back(f2f(9, 1, 2, 1, 0, 3, 1));
  }
  for (unsigned r = 1; r <= 9; ++r) c.push_back(stg(14, r, 4 * r));
  c.push_back(word(0x000fea0003800000ull, 0x794d, 0, 0, 0));                                     // EXIT
  return c;
}

}  // namespace exec_test

VTEST(turbo_bf16_f2f_in_the_executor_matches_the_general_path) {
  (void)g_env;
  const turbo::Caps& hw = turbo::detect_hardware();
  if (!(hw.avx2 && hw.fma && hw.f16c)) {
    std::printf("  skipped: no AVX2 + FMA + F16C on this host, so no turbo kernels\n");
    return;
  }
  setenv("VGPU_THREADS", "1", 1);
  vgpu::MemoryManager mem{1 << 24};
  const vgpu::DeviceProfile prof = vgpu::load_gpu("nvidia/a10");   // sm_86
  size_t launches = 0;
  for (const exec_test::Shape& s : exec_test::kShapes)
    for (unsigned family = 0; family < 5; ++family) {
      const std::string cubin = exec_test::make_cubin(exec_test::kernel(s, family));
      const auto m = vgpu::sass::load(reinterpret_cast<const uint8_t*>(cubin.data()), cubin.size(), mem, prof);
      for (uint32_t threads : {64u, 37u}) {   // whole warps, and a warp of five lanes (the masked store)
        const std::vector<uint32_t> fast = exec_test::run(*m, mem, prof, threads);
        // The launch chose the kernel table: under the gate that is the turbo one, and it set the entry points.
        VCHECK(turbo::f2f_narrow32 != nullptr && turbo::f2f_widen16 != nullptr);
        setenv("VGPU_FASTPATH", "0", 1);
        const std::vector<uint32_t> general = exec_test::run(*m, mem, prof, threads);
        unsetenv("VGPU_FASTPATH");
        ++launches;
        for (size_t i = 0; i < fast.size(); ++i)
          if (fast[i] != general[i])
            throw vtest::Failure(std::string(s.name) + ", family " + std::to_string(family) + ", " + std::to_string(threads) + " threads: thread " +
                                 std::to_string(i / 16) + " R" + std::to_string(i % 16) + " (R1 = 0x" + hex(fast[i - i % 16 + 1]) + ") is 0x" + hex(fast[i]) +
                                 " with the turbo kernels and 0x" + hex(general[i]) + " on the general path");
      }
      vgpu::sass::unload(*m, mem);
    }
  unsetenv("VGPU_THREADS");
  std::printf("  %zu kernels run both ways, every stored word equal\n", launches);
}

// Without the features install_bf16 leaves the exact kernel and the entry points alone.
VTEST(turbo_bf16_hook_needs_the_features) {
  turbo::f2fp_pack = nullptr;
  turbo::f2f_narrow32 = nullptr;
  turbo::f2f_widen16 = nullptr;
  Kernels k = kernels_for(Level::Base);
  turbo::Caps none{};
  turbo::install_bf16(k, none);
  VCHECK(k.hfma2_bf_m == kernels_for(Level::Base).hfma2_bf_m);
  VCHECK(turbo::f2fp_pack == nullptr && turbo::f2f_narrow32 == nullptr && turbo::f2f_widen16 == nullptr);
}

VTEST_MAIN
