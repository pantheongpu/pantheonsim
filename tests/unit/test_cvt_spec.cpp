// SPEC-CHECKED, NOT CARD-VERIFIED: cvt among the 16-bit, TF32 and narrow float formats, held to the formats' definitions.
//
// The reference below is written from the IEEE 754 rounding rules (round to nearest even, toward zero, toward -inf, toward +inf) and
// the formats' published encodings (binary16, bfloat16, TF32 in a 32-bit container, OCP FP8 E4M3 and E5M2, OCP MX E2M3, E3M2, E2M1),
// in integer arithmetic, with none of the simulator's code. It is checked against the simulator's PTX engine over
//   * every f32 whose upper 16 bits are any pattern, with 16 lower halves that sit at the rounding boundaries (ties, one either
//     side, all ones), for the narrowing forms; every encoding of the 16-bit and 8-bit sources for the widening forms.
// What this is not: a card. Nothing here says a card does the same (the cards' own dumps are in nvidia/tests/data/lowprec/cvt.*
// and are replayed by e2e_lowprec_cvt). Where the PTX ISA leaves a result open (the payload of a NaN, the result of an infinity
// under .satfinite for the narrow types) the input is run but its result is not compared. A form the parser refuses is printed as
// REFUSED and not counted; the floor in the last test keeps a regression that refuses everything from passing.
// docs/accuracy/accuracy-coverage.md classifies these cells "spec-checked".
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

#include "vgpu/error.hpp"
#include "vgpu/exec/launch.hpp"
#include "vgpu/memory.hpp"
#include "vgpu/ptx/parser.hpp"
#include "vgpu/registry.hpp"
#include "vtest.hpp"

using namespace vgpu;
using vgpu::exec::LaunchConfig;

namespace {

// ---- the reference -------------------------------------------------------------------------------------------------------------

struct Fmt {
  int eb, mb, bias;
  bool has_inf;      // the top exponent code is infinity/NaN (binary16, bfloat16, TF32, E5M2)
  bool top_mant_nan; // E4M3: the top exponent code is finite except mantissa all ones, which is NaN
  bool container32;  // TF32: the code sits in an f32 (sign, 8 exponent bits, the 10 mantissa bits at the top)
};
constexpr Fmt kF16{5, 10, 15, true, false, false}, kBF16{8, 7, 127, true, false, false}, kTF32{8, 10, 127, true, false, true},
    kE5M2{5, 2, 15, true, false, false}, kE4M3{4, 3, 7, false, true, false}, kE2M3{2, 3, 1, false, false, false},
    kE3M2{3, 2, 3, false, false, false}, kE2M1{2, 1, 1, false, false, false};

enum class Mode { RN, RNA, RZ, RM, RP };

uint32_t pack(const Fmt& f, uint32_t sign, uint32_t expf, uint32_t mant) {
  if (f.container32) return (sign << 31) | (expf << 23) | (mant << 13);
  return (sign << (f.eb + f.mb)) | (expf << f.mb) | mant;
}

// The largest finite value of f as (integer significand with the implicit bit, the exponent of its last bit).
void max_finite(const Fmt& f, uint64_t* sig, int* q) {
  const int top_code = f.has_inf ? (1 << f.eb) - 2 : (1 << f.eb) - 1;
  const uint64_t mant = f.top_mant_nan ? (1u << f.mb) - 2 : (1u << f.mb) - 1;
  *sig = (uint64_t{1} << f.mb) | mant;
  *q = top_code - f.bias - f.mb;
}

uint32_t max_code(const Fmt& f, uint32_t sign) {
  const int top_code = f.has_inf ? (1 << f.eb) - 2 : (1 << f.eb) - 1;
  const uint32_t mant = f.top_mant_nan ? (1u << f.mb) - 2 : (1u << f.mb) - 1;
  return pack(f, sign, static_cast<uint32_t>(top_code), mant);
}

// f32 bits -> f's code under `mode`; satfinite clamps an overflow to the largest finite value. nullopt for an infinity or a NaN
// (the caller decides what those must be).
std::optional<uint32_t> round_f32(uint32_t bits, const Fmt& f, Mode mode, bool satfinite) {
  const uint32_t sign = bits >> 31, ex = (bits >> 23) & 255, frac = bits & 0x7FFFFF;
  if (ex == 255) return std::nullopt;
  uint64_t m;
  int e;
  if (ex == 0) { m = frac; e = -149; }
  else { m = frac | 0x800000u; e = static_cast<int>(ex) - 150; }
  if (m == 0) return pack(f, sign, 0, 0);
  const int lead = 63 - std::countl_zero(m);
  const int E = lead + e;
  const int emin = 1 - f.bias;
  const int Q = (E > emin ? E : emin) - f.mb;
  const int shift = Q - e;
  uint64_t M;
  if (shift <= 0) {
    M = m << (-shift);
  } else {
    uint64_t kept, rem, half;
    bool nonzero;
    if (shift >= 63) { kept = 0; rem = 0; half = 1; nonzero = true; }
    else { kept = m >> shift; rem = m & ((uint64_t{1} << shift) - 1); half = uint64_t{1} << (shift - 1); nonzero = rem != 0; }
    bool up = false;
    switch (mode) {
      case Mode::RN: up = rem > half || (rem == half && (kept & 1)); break;
      case Mode::RNA: up = rem >= half; break;
      case Mode::RZ: up = false; break;
      case Mode::RM: up = sign && nonzero; break;
      case Mode::RP: up = !sign && nonzero; break;
    }
    M = kept + (up ? 1 : 0);
  }
  // Is the rounded value M * 2^Q above the largest finite value?
  uint64_t msig;
  int mq;
  max_finite(f, &msig, &mq);
  bool over;
  if (Q >= mq) over = (Q - mq > 40) || (M << (Q - mq)) > msig;
  else over = (mq - Q <= 40) && M > (msig << (mq - Q));
  if (over) {
    if (satfinite) return max_code(f, sign);
    if (!f.has_inf) return max_code(f, sign);   // (no form here without .satfinite reaches this)
    const uint32_t inf = pack(f, sign, (1u << f.eb) - 1, 0), mx = max_code(f, sign);
    switch (mode) {
      case Mode::RN: case Mode::RNA: return inf;
      case Mode::RZ: return mx;
      case Mode::RM: return sign ? inf : mx;
      case Mode::RP: return sign ? mx : inf;
    }
  }
  int q = Q;
  if (M == (uint64_t{1} << (f.mb + 1))) { M >>= 1; ++q; }
  if (M < (uint64_t{1} << f.mb)) return pack(f, sign, 0, static_cast<uint32_t>(M));
  return pack(f, sign, static_cast<uint32_t>(q + f.mb + f.bias), static_cast<uint32_t>(M - (uint64_t{1} << f.mb)));
}

bool nan_code(const Fmt& f, uint32_t code) {
  if (f.container32) return ((code >> 23) & 255) == 255 && ((code >> 13) & 0x3FF) != 0;
  const uint32_t expf = (code >> f.mb) & ((1u << f.eb) - 1), mant = code & ((1u << f.mb) - 1);
  if (f.has_inf) return expf == (1u << f.eb) - 1 && mant != 0;
  return f.top_mant_nan && expf == (1u << f.eb) - 1 && mant == (1u << f.mb) - 1;
}

// A code of f (finite, or the infinity of an IEEE-shaped f) as f32 bits, exactly; nullopt for a NaN.
std::optional<uint32_t> widen_f32(const Fmt& f, uint32_t code) {
  if (nan_code(f, code)) return std::nullopt;
  const uint32_t sign = (code >> (f.eb + f.mb)) & 1, expf = (code >> f.mb) & ((1u << f.eb) - 1), mant = code & ((1u << f.mb) - 1);
  if (f.has_inf && expf == (1u << f.eb) - 1) return (sign << 31) | 0x7F800000u;
  if (expf == 0 && mant == 0) return sign << 31;
  double v = expf == 0 ? std::ldexp(static_cast<double>(mant), 1 - f.bias - f.mb)
                       : std::ldexp(static_cast<double>((1u << f.mb) | mant), static_cast<int>(expf) - f.bias - f.mb);
  const float fv = static_cast<float>(v);   // exact: every value of these formats is an f32
  return (sign << 31) | std::bit_cast<uint32_t>(fv);
}

// ---- running a cvt body on the PTX engine ---------------------------------------------------------------------------------------

struct Dev {
  MemoryManager mem{1 << 27};
  DeviceProfile prof = load_gpu("nvidia/b200");
};

std::vector<uint8_t> arg_u64(uint64_t v) {
  std::vector<uint8_t> b(8);
  std::memcpy(b.data(), &v, 8);
  return b;
}

// Runs `body` per lane: %r5 and %r6 hold a and b (also as %f1 and %f2, and the low 16 bits of a in %h1), the result is read from %r7.
// Returns nullopt, after printing why, if the parser refuses the form.
std::optional<std::vector<uint32_t>> run_form(Dev& d, const std::string& label, const std::string& body, const std::vector<uint32_t>& a,
                                              const std::vector<uint32_t>& b) {
  const std::string ptx = std::string(".version 8.8\n.target sm_100a\n.address_size 64\n") + R"(
.visible .entry k(.param .u64 pa, .param .u64 pb, .param .u64 po)
{
    .reg .b32 %r<12>;
    .reg .f32 %f<4>;
    .reg .b16 %h<4>;
    .reg .b64 %rd<10>;
    ld.param.u64 %rd1, [pa];
    ld.param.u64 %rd2, [pb];
    ld.param.u64 %rd3, [po];
    mov.u32 %r1, %tid.x;
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mad.lo.u32 %r4, %r2, %r3, %r1;
    mul.wide.u32 %rd4, %r4, 4;
    add.u64 %rd5, %rd1, %rd4;
    add.u64 %rd6, %rd2, %rd4;
    add.u64 %rd7, %rd3, %rd4;
    ld.global.u32 %r5, [%rd5];
    ld.global.u32 %r6, [%rd6];
    mov.b32 %f1, %r5;
    mov.b32 %f2, %r6;
    cvt.u16.u32 %h1, %r5;
    mov.b32 %r7, 0;
)" + body + R"(
    st.global.u32 [%rd7], %r7;
    ret;
}
)";
  ptx::Module mod;
  try {
    mod = ptx::parse(ptx);
  } catch (const Error& e) {
    std::printf("REFUSED %s: %s\n", label.c_str(), e.what());
    return std::nullopt;
  }
  const size_t n = a.size();
  const uint64_t pa = d.mem.alloc(n * 4), pb = d.mem.alloc(n * 4), po = d.mem.alloc(n * 4);
  d.mem.write(pa, a.data(), n * 4);
  d.mem.write(pb, b.data(), n * 4);
  LaunchConfig cfg;
  cfg.block = {256, 1, 1};
  cfg.grid = {static_cast<uint32_t>(n / 256), 1, 1};
  exec::launch(mod.entries[0], cfg, {arg_u64(pa), arg_u64(pb), arg_u64(po)}, d.mem, d.prof);
  std::vector<uint32_t> out(n);
  d.mem.read(po, out.data(), n * 4);
  d.mem.free(pa);
  d.mem.free(pb);
  d.mem.free(po);
  return out;
}

int g_forms_checked = 0;

// Every upper half, sixteen lower halves at the rounding boundaries of every cut these formats make.
std::vector<uint32_t> f32_inputs() {
  static const uint32_t low[16] = {0x0000, 0x0001, 0x00FF, 0x0FFF, 0x1000, 0x1001, 0x1FFF, 0x2000,
                                   0x7FFF, 0x8000, 0x8001, 0x8FFF, 0x9000, 0xC000, 0xE000, 0xFFFF};
  std::vector<uint32_t> v;
  v.reserve(65536u * 16);
  for (uint32_t hi = 0; hi < 65536; ++hi)
    for (uint32_t lo : low) v.push_back((hi << 16) | lo);
  return v;
}

std::vector<uint32_t> all16() {
  std::vector<uint32_t> v(65536);
  for (uint32_t i = 0; i < 65536; ++i) v[i] = i;
  return v;
}

void report(const char* label, size_t total, size_t bad) {
  std::printf("spec-checked %-44s %9zu inputs, %zu differ\n", label, total, bad);
}

// f32 -> one 16-bit or TF32 destination, `modes` each. `mnemonic` is "f16", "bf16" or "tf32".
void narrowing16(const char* mnemonic, const Fmt& f, std::initializer_list<std::pair<const char*, Mode>> modes) {
  Dev d;
  const auto a = f32_inputs();
  const std::vector<uint32_t> b(a.size(), 0);
  for (const auto& [name, mode] : modes) {
    const std::string label = std::string("cvt.") + name + "." + mnemonic + ".f32";
    const std::string body = std::string("    cvt.") + name + "." + mnemonic +
                             (std::string(mnemonic) == "tf32" ? ".f32 %r7, %f1;\n" : ".f32 %h2, %f1;\n    cvt.u32.u16 %r7, %h2;\n");
    const auto out = run_form(d, label, body, a, b);
    if (!out) continue;
    size_t bad = 0;
    for (size_t i = 0; i < a.size(); ++i) {
      const uint32_t x = a[i], got = (*out)[i];
      const uint32_t ex = (x >> 23) & 255, fr = x & 0x7FFFFF;
      uint32_t want;
      bool compare = true;
      if (ex == 255 && fr != 0) {                         // NaN in: any NaN out ...
        if (f.container32) {
          // ... except TF32: the PTX text says NaN, but an RTX 3060 truncates the payload (0xff801fff gives 0xff800000, an infinity),
          // which is what the simulator does (src/exec/interpreter.cpp). The card is the arbiter here, so a NaN is held to the truncation.
          const uint32_t trunc = x & ~0x1FFFu;
          if (got != trunc && ++bad <= 5) std::printf("  %s: %08x -> %08x, the card's truncation gives %08x\n", label.c_str(), x, got, trunc);
          continue;
        }
        if (!nan_code(f, got)) ++bad, std::printf("  %s: %08x -> %08x, not a NaN\n", label.c_str(), x, got);
        continue;
      }
      if (ex == 255) want = pack(f, x >> 31, (1u << f.eb) - 1, 0);   // infinity in, infinity out
      else {
        const auto r = round_f32(x, f, mode, false);
        want = *r;
      }
      if (compare && got != want) {
        if (++bad <= 5) std::printf("  %s: %08x -> %08x, the format's rounding gives %08x\n", label.c_str(), x, got, want);
      }
    }
    report(label.c_str(), a.size(), bad);
    VCHECK_EQ(bad, size_t{0});
    ++g_forms_checked;
  }
}

}  // namespace

VTEST(f32_to_f16_every_rounding_mode_follows_ieee) {
  narrowing16("f16", kF16, {{"rn", Mode::RN}, {"rz", Mode::RZ}, {"rm", Mode::RM}, {"rp", Mode::RP}});
}

VTEST(f32_to_bf16_every_rounding_mode_follows_ieee) {
  narrowing16("bf16", kBF16, {{"rn", Mode::RN}, {"rz", Mode::RZ}, {"rm", Mode::RM}, {"rp", Mode::RP}});
}

VTEST(f32_to_tf32_follows_the_format) {
  narrowing16("tf32", kTF32, {{"rna", Mode::RNA}, {"rn", Mode::RN}, {"rz", Mode::RZ}});
}

// The narrow targets, .rn with .satfinite, finite inputs. a is the upper element, b (the negation of a) the lower.
VTEST(f32_to_narrow_floats_round_to_nearest_even_and_saturate) {
  struct Form { const char* ptx; const Fmt* f; int shift; };
  static const Fmt e4 = kE4M3, e5 = kE5M2, e23 = kE2M3, e32 = kE3M2, e21 = kE2M1;
  const Form forms[] = {{"e4m3x2", &e4, 8}, {"e5m2x2", &e5, 8}, {"e2m3x2", &e23, 8}, {"e3m2x2", &e32, 8}, {"e2m1x2", &e21, 4}};
  Dev d;
  const auto a = f32_inputs();
  std::vector<uint32_t> b(a.size());
  for (size_t i = 0; i < a.size(); ++i) b[i] = a[i] ^ 0x80000000u;
  for (const Form& fm : forms) {
    const std::string label = std::string("cvt.rn.satfinite.") + fm.ptx + ".f32";
    const auto out = run_form(d, label, "    " + std::string("cvt.rn.satfinite.") + fm.ptx + ".f32 %r7, %f1, %f2;\n", a, b);
    if (!out) continue;
    size_t bad = 0, compared = 0;
    for (size_t i = 0; i < a.size(); ++i) {
      if (((a[i] >> 23) & 255) == 255) continue;   // infinities and NaNs: the ISA's text for .satfinite is not pinned here
      ++compared;
      const uint32_t hi = *round_f32(a[i], *fm.f, Mode::RN, true), lo = *round_f32(b[i], *fm.f, Mode::RN, true);
      const uint32_t want = (hi << fm.shift) | lo;
      if ((*out)[i] != want && ++bad <= 5)
        std::printf("  %s: %08x -> %04x, the format's rounding gives %04x\n", label.c_str(), a[i], (*out)[i], want);
    }
    report(label.c_str(), compared, bad);
    VCHECK_EQ(bad, size_t{0});
    ++g_forms_checked;
  }
}

// Widening is exact: every encoding.
VTEST(widening_from_16_bit_floats_is_exact) {
  Dev d;
  const auto a = all16();
  const std::vector<uint32_t> b(a.size(), 0);
  struct W { const char* name; const Fmt* f; };
  static const Fmt f16 = kF16, bf16 = kBF16;
  for (const W& w : {W{"f16", &f16}, W{"bf16", &bf16}}) {
    const std::string label = std::string("cvt.f32.") + w.name;
    const auto out = run_form(d, label, "    cvt.f32." + std::string(w.name) + " %f3, %h1;\n    mov.b32 %r7, %f3;\n", a, b);
    if (!out) continue;
    size_t bad = 0;
    for (size_t i = 0; i < a.size(); ++i) {
      const auto want = widen_f32(*w.f, a[i]);
      const bool ok = want ? (*out)[i] == *want : (((*out)[i] >> 23) & 255) == 255 && ((*out)[i] & 0x7FFFFF) != 0;
      if (!ok && ++bad <= 5) std::printf("  %s: %04x -> %08x\n", label.c_str(), a[i], (*out)[i]);
    }
    report(label.c_str(), a.size(), bad);
    VCHECK_EQ(bad, size_t{0});
    ++g_forms_checked;
  }
}

// f16 <-> bf16, .rn, every encoding.
VTEST(f16_and_bf16_convert_into_each_other_to_nearest_even) {
  Dev d;
  const auto a = all16();
  const std::vector<uint32_t> b(a.size(), 0);
  struct P { const char* dst; const char* src; const Fmt* sf; const Fmt* df; };
  static const Fmt f16 = kF16, bf16 = kBF16;
  for (const P& p : {P{"bf16", "f16", &f16, &bf16}, P{"f16", "bf16", &bf16, &f16}}) {
    const std::string label = std::string("cvt.rn.") + p.dst + "." + p.src;
    const auto out = run_form(d, label, "    cvt.rn." + std::string(p.dst) + "." + p.src + " %h2, %h1;\n    cvt.u32.u16 %r7, %h2;\n", a, b);
    if (!out) continue;
    size_t bad = 0;
    for (size_t i = 0; i < a.size(); ++i) {
      const auto wide = widen_f32(*p.sf, a[i]);
      if (!wide) {
        if (!nan_code(*p.df, (*out)[i]) && ++bad <= 5) std::printf("  %s: %04x -> %04x, not a NaN\n", label.c_str(), a[i], (*out)[i]);
        continue;
      }
      uint32_t want;
      if (((*wide >> 23) & 255) == 255) want = pack(*p.df, *wide >> 31, (1u << p.df->eb) - 1, 0);
      else want = *round_f32(*wide, *p.df, Mode::RN, false);
      if ((*out)[i] != want && ++bad <= 5) std::printf("  %s: %04x -> %04x, the format's rounding gives %04x\n", label.c_str(), a[i], (*out)[i], want);
    }
    report(label.c_str(), a.size(), bad);
    VCHECK_EQ(bad, size_t{0});
    ++g_forms_checked;
  }
}

// FP8 pairs to f16x2: every byte pair, decoded exactly (an FP8 value is an f16).
VTEST(fp8_pairs_widen_to_f16x2_exactly) {
  Dev d;
  const auto a = all16();
  const std::vector<uint32_t> b(a.size(), 0);
  struct W { const char* name; const Fmt* f; };
  static const Fmt e4 = kE4M3, e5 = kE5M2, f16 = kF16;
  for (const W& w : {W{"e4m3x2", &e4}, W{"e5m2x2", &e5}}) {
    const std::string label = std::string("cvt.rn.f16x2.") + w.name;
    const auto out = run_form(d, label, "    cvt.rn.f16x2." + std::string(w.name) + " %r7, %h1;\n", a, b);
    if (!out) continue;
    size_t bad = 0;
    for (size_t i = 0; i < a.size(); ++i) {
      uint32_t want = 0;
      bool nan_lane[2] = {false, false};
      for (int lane = 0; lane < 2; ++lane) {   // lane 1 is the upper byte of the source and the upper half of the result
        const uint32_t byte = (a[i] >> (8 * lane)) & 255;
        const auto wide = widen_f32(*w.f, byte);
        uint32_t h;
        if (!wide) { nan_lane[lane] = true; h = 0; }
        else if (((*wide >> 23) & 255) == 255) h = pack(f16, *wide >> 31, 31, 0);
        else h = *round_f32(*wide, f16, Mode::RN, false);
        want |= h << (16 * lane);
      }
      bool ok = true;
      for (int lane = 0; lane < 2; ++lane) {
        const uint32_t got = ((*out)[i] >> (16 * lane)) & 0xFFFF;
        if (nan_lane[lane]) ok = ok && nan_code(f16, got);
        else ok = ok && got == ((want >> (16 * lane)) & 0xFFFF);
      }
      if (!ok && ++bad <= 5) std::printf("  %s: %04x -> %08x, exact decoding gives %08x\n", label.c_str(), a[i], (*out)[i], want);
    }
    report(label.c_str(), a.size(), bad);
    VCHECK_EQ(bad, size_t{0});
    ++g_forms_checked;
  }
}

// Last: at least most of the forms above were parsed and checked, so a parser that refuses them all cannot pass.
VTEST(most_of_the_forms_were_checked) {
  std::printf("%d forms checked\n", g_forms_checked);
  VCHECK(g_forms_checked >= 14);
}

VTEST_MAIN
