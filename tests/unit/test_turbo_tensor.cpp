// CPU turbo, tensor sums (src/simd/lanes_turbo_tensor.cpp): Kernels::hmma with the turbo kind bit, tile_f32 and tile_f32c, against the exact table's
// own sequential kernels, at every dispatch target this CPU can run (avx2, avx512, bf16: a target the CPU lacks is reported as skipped).
//
// The bound being held (the comment of lanes_turbo_tensor.cpp says why):
//   * f16, tf32, and bf16 without vdpbf16ps: the same bits as the exact sequential kernel (an fma of an exact product is its mul then add), except
//     where a denormal operand makes a bf16 or tf32 product inexact in f32 (K * 2^-148 and one f32 ulp of the result apart);
//   * bf16 with vdpbf16ps: within (K + 2) 2^-23 (sum |a b| + |c|) of the exact kernel, plus K 2^-60 for the denormal operands the instruction flushes;
//   * always: NaN stays NaN (canonical bits), infinities keep their bits, an f16 accumulator is the f32 sum rounded once.
// The operands come from the layouts of the PTX ISA (9.7.16, written out below independently of the kernels), so a wrong permutation fails here
// against the f64 sum of the matrices too, not only against the engine's kernel.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "vgpu/exec/tc_ampere.hpp"
#include "vgpu/simd/simd.hpp"
#include "vgpu/simd/turbo.hpp"
#include "vtest.hpp"

using namespace vgpu;
namespace tb = vgpu::simd::turbo;

static_assert(vgpu::exec::tc86::kKindTurbo == 64, "lanes_turbo_tensor.cpp's kKindTurbo");

namespace {

struct Target {
  const char* name;
  tb::Caps caps;
  bool dp;   // vdpbf16ps takes bf16
};

std::vector<Target> targets() {
  std::vector<Target> v;
  const tb::Caps& hw = tb::detect_hardware();
  const auto add = [&](const char* name, tb::CpuLevel l, bool ok, bool dp) {
    if (ok) v.push_back({name, tb::limit(hw, l), dp});
    else std::printf("  [ SKIP ] turbo target %s: this CPU cannot run it\n", name);
  };
  add("avx2", tb::CpuLevel::Avx2, hw.avx2 && hw.fma && hw.f16c, false);
  add("avx512", tb::CpuLevel::Avx512, hw.avx512f && hw.avx512bw && hw.avx512vl && hw.avx512dq, false);
  add("bf16", tb::CpuLevel::Bf16, hw.avx512f && hw.avx512bw && hw.avx512vl && hw.avx512dq && hw.avx512bf16, true);
  return v;
}

simd::Kernels table(const Target& t) {
  simd::Kernels k = simd::kernels();
  tb::install_tensor(k, t.caps);
  return k;
}

uint32_t fb(float f) { return std::bit_cast<uint32_t>(f); }
float bf(uint32_t u) { return std::bit_cast<float>(u); }
float dec16(uint16_t h) { return static_cast<float>(std::bit_cast<_Float16>(h)); }
float decbf(uint16_t h) { return bf(uint32_t{h} << 16); }
float dectf(uint32_t w) { return bf(w & 0xffffe000u); }
uint16_t enc16(float f) { return f != f ? uint16_t{0x7fff} : std::bit_cast<uint16_t>(static_cast<_Float16>(f)); }

// ---- operands ------------------------------------------------------------------------------------------------------------------------------

enum Style { kNormal, kSpecial, kDenormal };

// One element's bits (16 bits for kind 0 and 1, 32 for tf32) and its decoded value.
struct Elem { uint32_t bits; float v; };

Elem draw(std::mt19937& g, unsigned kind, Style s) {
  const unsigned sign = g() & 1;
  if (s == kSpecial && g() % 3 == 0) {   // zeros, infinities and NaN, a few exact values
    static const uint32_t pick[] = {0x00, 0x80, 0x7f, 0xff, 0x7e, 0x3f, 0xbf};
    const uint32_t p = pick[g() % 7];   // sign|exponent class: 0 +0, 1 -0, 2 +inf, 3 -inf, 4 NaN, 5 +1, 6 -1
    float v = p == 0x00 ? 0.f : p == 0x80 ? -0.f : p == 0x7f ? INFINITY : p == 0xff ? -INFINITY : p == 0x7e ? NAN : p == 0x3f ? 1.f : -1.f;
    const uint32_t b32 = fb(v);
    if (kind == 2) return {b32, v};
    const uint16_t h = kind == 0 ? enc16(v) : static_cast<uint16_t>(b32 >> 16);
    return {h, kind == 0 ? dec16(h) : decbf(h)};
  }
  if (s == kDenormal && kind != 0 && g() % 3 == 0) {   // bf16 / tf32 denormals (f16's are ordinary numbers to the f32 arithmetic)
    const uint32_t m = 1 + g() % 0x7f;
    const uint16_t h = static_cast<uint16_t>((sign << 15) | m);
    if (kind == 1) return {h, decbf(h)};
    const uint32_t w = (sign << 31) | (m << 16) | (g() & 0x1fff);
    return {w, dectf(w)};
  }
  const unsigned e = (kind == 0 ? 8 : 120) + g() % 14;   // exponent field: 2^-7 .. 2^6 (f16) or 2^-7 .. 2^6 (bf16, tf32)
  if (kind == 0) {
    const uint16_t h = static_cast<uint16_t>((sign << 15) | (e << 10) | (g() & 0x3ff));
    return {h, dec16(h)};
  }
  if (kind == 1) {
    const uint16_t h = static_cast<uint16_t>((sign << 15) | (e << 7) | (g() & 0x7f));
    return {h, decbf(h)};
  }
  const uint32_t w = (sign << 31) | (e << 23) | (g() & 0x7fffff);   // (the low 13 bits are ignored by the tensor core)
  return {w, dectf(w)};
}

struct Problem {
  unsigned kind, K;
  bool acc16, with_c;
  Elem A[16][16], B[16][8];
  double C[16][8];                 // decoded
  uint32_t cbits[16][8];           // the accumulator elements' bits (f32 or f16 in the low half)
  alignas(64) uint32_t a[4 * 32], b[2 * 32], c[4 * 32];
};

// Registers from the matrices, by the PTX layout (written here from the ISA, not taken from the kernels).
void pack(Problem& p) {
  const unsigned per = p.kind == 2 ? 1 : 2;
  std::memset(p.a, 0, sizeof p.a);
  std::memset(p.b, 0, sizeof p.b);
  std::memset(p.c, 0, sizeof p.c);
  const auto put = [&](uint32_t* regs, unsigned reg, unsigned lane, unsigned slot, uint32_t bits) {
    uint32_t& w = regs[reg * 32 + lane];
    if (per == 1) w = bits;
    else w = slot == 0 ? (w & 0xffff0000u) | (bits & 0xffffu) : (w & 0xffffu) | (bits << 16);
  };
  for (unsigned r = 0; r < p.K / (2 * per); ++r)
    for (unsigned g = 0; g < 8; ++g)
      for (unsigned t = 0; t < 4; ++t)
        for (unsigned u = 0; u < per; ++u) put(p.a, r, 4 * g + t, u, p.A[g + 8 * (r & 1)][4 * per * (r >> 1) + per * t + u].bits);
  for (unsigned r = 0; r < p.K / (4 * per); ++r)
    for (unsigned g = 0; g < 8; ++g)
      for (unsigned t = 0; t < 4; ++t)
        for (unsigned u = 0; u < per; ++u) put(p.b, r, 4 * g + t, u, p.B[4 * per * r + per * t + u][g].bits);
  for (unsigned g = 0; g < 8; ++g)
    for (unsigned t = 0; t < 4; ++t)
      for (unsigned h = 0; h < 2; ++h)
        for (unsigned e = 0; e < 2; ++e) {
          const uint32_t bits = p.cbits[g + 8 * h][2 * t + e];
          if (p.acc16) { uint32_t& w = p.c[h * 32 + 4 * g + t]; w = e == 0 ? (w & 0xffff0000u) | (bits & 0xffffu) : (w & 0xffffu) | (bits << 16); }
          else p.c[(2 * h + e) * 32 + 4 * g + t] = bits;
        }
}

Problem make(std::mt19937& g, unsigned kind, unsigned K, bool acc16, bool with_c, Style s) {
  Problem p{};
  p.kind = kind;
  p.K = K;
  p.acc16 = acc16;
  p.with_c = with_c;
  for (unsigned i = 0; i < 16; ++i)
    for (unsigned k = 0; k < K; ++k) p.A[i][k] = draw(g, kind, s);
  for (unsigned k = 0; k < K; ++k)
    for (unsigned j = 0; j < 8; ++j) p.B[k][j] = draw(g, kind, s);
  for (unsigned i = 0; i < 16; ++i)
    for (unsigned j = 0; j < 8; ++j) {
      if (!with_c) { p.C[i][j] = 0; p.cbits[i][j] = 0; continue; }
      const Elem e = draw(g, 0, s == kDenormal ? kNormal : s);   // a binary16 value is an exact f32 too
      if (acc16) { p.cbits[i][j] = e.bits; p.C[i][j] = e.v; }
      else { const float f = e.v * (1 << (g() % 8)); p.cbits[i][j] = fb(f); p.C[i][j] = f; }
    }
  pack(p);
  return p;
}

// D as the kernel wrote it (4 registers, or 2 for an f16 accumulator), element (i, j) and its bits.
uint32_t out_bits(const uint32_t* o, bool acc16, unsigned i, unsigned j) {
  const unsigned g = i % 8, h = i / 8, t = j / 2, e = j % 2;
  if (!acc16) return o[(2 * h + e) * 32 + 4 * g + t];
  return (o[h * 32 + 4 * g + t] >> (16 * e)) & 0xffffu;
}
double out_value(uint32_t bits, bool acc16) { return acc16 ? dec16(static_cast<uint16_t>(bits)) : bf(bits); }
bool is_nan_bits(uint32_t bits, bool acc16) { return acc16 ? (bits & 0x7fffu) > 0x7c00u : (bits & 0x7fffffffu) > 0x7f800000u; }

// ---- the check --------------------------------------------------------------------------------------------------------------------------

struct Stats { unsigned equal = 0, total = 0; double worst = 0; };

// turbo (`k`, kind | 64) against the exact sequential kernel and the f64 sum; `dp`: the bf16 form that may round in another order.
void check(const simd::Kernels& base, const simd::Kernels& k, const Problem& p, bool dp, Style s, const std::string& what, Stats& st) {
  alignas(64) uint32_t want[4 * 32], got[4 * 32];
  std::memset(want, 0xAA, sizeof want);
  std::memset(got, 0x55, sizeof got);
  const uint32_t* c = p.with_c ? p.c : nullptr;
  base.hmma(p.kind, p.K, p.acc16, p.a, p.b, c, want);
  k.hmma(p.kind | vgpu::exec::tc86::kKindTurbo, p.K, p.acc16, p.a, p.b, c, got);
  const bool bf_dp = dp && p.kind == 1;
  for (unsigned i = 0; i < 16; ++i)
    for (unsigned j = 0; j < 8; ++j) {
      const uint32_t wb = out_bits(want, p.acc16, i, j), gb = out_bits(got, p.acc16, i, j);
      ++st.total;
      if (wb == gb) { ++st.equal; continue; }
      char where[160];
      std::snprintf(where, sizeof where, "%s kind %u K %u acc16 %d c %d element (%u,%u): exact %08x turbo %08x", what.c_str(), p.kind, p.K, p.acc16,
                    p.with_c, i, j, wb, gb);
      if (is_nan_bits(wb, p.acc16)) throw vtest::Failure(std::string(where) + " (NaN class)");
      if (is_nan_bits(gb, p.acc16)) throw vtest::Failure(std::string(where) + " (turbo NaN, exact not)");
      const double we = out_value(wb, p.acc16), ge = out_value(gb, p.acc16);
      if (std::isinf(we) || std::isinf(ge)) throw vtest::Failure(std::string(where) + " (infinity class)");
      double sum_abs = std::fabs(p.C[i][j]);
      for (unsigned kk = 0; kk < p.K; ++kk) sum_abs += std::fabs(double{p.A[i][kk].v} * p.B[kk][j].v);
      // The tolerance: f32 sums (the f16 accumulator rounds the f32 sum once more, and may land one f16 ulp away).
      double tol = bf_dp ? (p.K + 2) * 0x1p-23 * sum_abs + p.K * 0x1p-60 : p.K * 0x1p-148;
      if (!bf_dp) tol += std::fabs(we) * 0x1p-23;   // (a product made inexact by a denormal operand can flip the final rounding: one f32 ulp)
      if (p.acc16) tol += std::fabs(we) * 0x1p-10 + 0x1p-24;
      const double err = std::fabs(we - ge);
      st.worst = std::max(st.worst, tol > 0 ? err / tol : err);
      if (!(err <= tol)) throw vtest::Failure(std::string(where) + " (error " + std::to_string(err) + " over " + std::to_string(tol) + ")");
      // the exact kernel against the f64 matrices too (a layout that both got wrong would pass the line above)
      if (!bf_dp && s == kNormal && !p.acc16) {
        double ref = p.C[i][j];
        for (unsigned kk = 0; kk < p.K; ++kk) ref += double{p.A[i][kk].v} * p.B[kk][j].v;
        if (std::fabs(ref - ge) > (p.K + 2) * 0x1p-23 * sum_abs) throw vtest::Failure(std::string(where) + " (far from the f64 sum)");
      }
    }
  // The f64 sum of the matrices against the turbo answer, for every normal problem (the layout check).
  if (s == kNormal)
    for (unsigned i = 0; i < 16; ++i)
      for (unsigned j = 0; j < 8; ++j) {
        double ref = p.C[i][j], sum_abs = std::fabs(p.C[i][j]);
        for (unsigned kk = 0; kk < p.K; ++kk) { ref += double{p.A[i][kk].v} * p.B[kk][j].v; sum_abs += std::fabs(double{p.A[i][kk].v} * p.B[kk][j].v); }
        const double ge = out_value(out_bits(got, p.acc16, i, j), p.acc16);
        const double tol = (p.K + 2) * 0x1p-23 * sum_abs + (p.acc16 ? std::fabs(ref) * 0x1p-10 + 0x1p-24 : 0.0);
        if (!(std::fabs(ref - ge) <= tol))
          throw vtest::Failure(what + ": element (" + std::to_string(i) + "," + std::to_string(j) + ") is not the f64 sum of the matrices");
      }
}

}  // namespace

VTEST(hmma_every_form_at_every_target) {
  std::mt19937 g(2026);
  struct Form { unsigned kind, K; };
  const Form forms[] = {{0, 8}, {0, 16}, {1, 8}, {1, 16}, {2, 4}, {2, 8}};
  const Style styles[] = {kNormal, kSpecial, kDenormal};
  const char* style_name[] = {"normal", "special", "denormal"};
  for (const Target& t : targets()) {
    const simd::Kernels k = table(t);
    Stats st;
    for (const Form& f : forms)
      for (int acc16 = 0; acc16 < 2; ++acc16)
        for (int with_c = 0; with_c < 2; ++with_c)
          for (int si = 0; si < 3; ++si) {
            for (int rep = 0; rep < 150; ++rep) {
              const Problem p = make(g, f.kind, f.K, acc16, with_c, styles[si]);
              // (A denormal next to an infinity on the vdpbf16ps path is NaN: lanes_turbo_tensor.cpp says so; the special set has no denormal.)
              check(simd::kernels(), k, p, t.dp, styles[si], std::string(t.name) + " " + style_name[si], st);
            }
          }
    std::printf("  [ INFO ] hmma at %s: %u of %u elements bit-identical to the exact sequential kernel, worst error %.3g of its bound\n", t.name, st.equal,
                st.total, st.worst);
    if (!t.dp) {   // only the denormal-product corner may differ from the exact kernel, never the normal and special sets
      VCHECK(st.equal * 100 >= st.total * 97u);
    }
  }
}

// The documented exceptions to "never in class" (docs/turbo-cpu.md, known differences; docs/modes.md), each pinned on the smallest input that shows it,
// against the H100's model (kind bit 32: what simple mode computes on the default profile) and the exact sequential kernel.
namespace {
Elem el(unsigned kind, float v) { return {kind == 2 ? fb(v) : fb(v) >> 16, v}; }
// Row 0 of A and the rows of B given as (k, value) lists, everything else zero; C[0][j] = c for every column.
Problem sparse(unsigned kind, unsigned K, std::initializer_list<std::pair<unsigned, float>> a0, std::initializer_list<std::pair<unsigned, float>> bk, float c) {
  Problem p{};
  p.kind = kind;
  p.K = K;
  p.acc16 = false;
  p.with_c = true;
  for (const auto& [k, v] : a0) p.A[0][k] = el(kind, v);
  for (const auto& [k, v] : bk)
    for (unsigned j = 0; j < 8; ++j) p.B[k][j] = el(kind, v);
  for (unsigned j = 0; j < 8; ++j) p.C[0][j] = c, p.cbits[0][j] = fb(c);
  pack(p);
  return p;
}
uint32_t run_kind(const simd::Kernels& k, const Problem& p, unsigned bits, unsigned j = 0) {
  alignas(64) uint32_t out[4 * 32];
  k.hmma(p.kind | bits, p.K, false, p.a, p.b, p.c, out);
  return out_bits(out, false, 0, j);
}
}  // namespace

VTEST(hmma_documented_class_exceptions) {
  const simd::Kernels base = simd::kernels();
  constexpr uint32_t kInf = 0x7f800000u, k2p127 = 0x7f000000u, kNaN = 0x7fffffffu;
  const auto finite = [](uint32_t u) { return (u & 0x7f800000u) != 0x7f800000u; };
  for (const Target& t : targets()) {
    const simd::Kernels k = table(t);
    for (unsigned kind : {1u, 2u}) {   // bf16 and tf32: an f16 product is at most 2^32, and no sum of 16 of them leaves an f32
      const unsigned K = kind == 2 ? 8 : 16;   // one chunk of the H100's rule
      // 1. A sum that overflows on the way: 2^127 + 2^127 - 2^127. The card's chunk sum is exact, so finite; a sum in k order passes through an infinity.
      const Problem mid = sparse(kind, K, {{0, 0x1p64f}, {1, 0x1p64f}, {2, -0x1p64f}}, {{0, 0x1p63f}, {1, 0x1p63f}, {2, 0x1p63f}}, 0.0f);
      VCHECK(finite(run_kind(base, mid, 32)));
      VCHECK_EQ(run_kind(base, mid, 0), kInf);
      VCHECK_EQ(run_kind(k, mid, 64), kInf);
      // 2. A product past the largest f32 that the accumulator brings back: 2^64 * 2^64 - 2^127. The card stays finite and a fused sum gives 2^127 (no change of class
      // against simple mode); only the unfused sequential kernel rounds the product to an infinity first. (vdpbf16ps: either, by its own order.)
      const Problem prod = sparse(kind, K, {{0, 0x1p64f}}, {{0, 0x1p64f}}, -0x1p127f);
      VCHECK(finite(run_kind(base, prod, 32)));
      VCHECK_EQ(run_kind(base, prod, 0), kInf);
      const uint32_t fused = run_kind(k, prod, 64);
      if (t.dp && kind == 1) VCHECK(fused == k2p127 || fused == kInf);
      else VCHECK_EQ(fused, k2p127);
    }
    // 3. vdpbf16ps reads a subnormal bf16 operand as zero: 2^-133 * 2^20 is 0 where every other kernel has 2^-113, and 2^-133 * infinity is a NaN
    // where they have the infinity. The other targets keep subnormals.
    Problem den = sparse(1, 16, {{0, 0x1p-133f}, {1, 0x1p-133f}}, {}, 0.0f);
    den.B[0][0] = el(1, 0x1p20f);
    den.B[1][1] = el(1, INFINITY);
    pack(den);
    VCHECK_EQ(run_kind(base, den, 0, 0), fb(0x1p-113f));
    VCHECK_EQ(run_kind(base, den, 0, 1), kInf);
    VCHECK_EQ(run_kind(k, den, 64, 0), t.dp ? 0u : fb(0x1p-113f));
    VCHECK_EQ(run_kind(k, den, 64, 1), t.dp ? kNaN : kInf);
  }
}

VTEST(hmma_kind_bits_route_to_the_exact_kernel_unless_turbo) {
  std::mt19937 g(7);
  for (const Target& t : targets()) {
    const simd::Kernels k = table(t), base = simd::kernels();
    for (unsigned bits : {0u, 16u, 32u}) {   // no turbo bit: the exact kernel's own result (sequential, Ampere, Hopper), bit for bit
      for (unsigned kind = 0; kind < 3; ++kind) {
        const unsigned K = kind == 2 ? 8 : 16;
        const Problem p = make(g, kind, K, false, true, kNormal);
        alignas(64) uint32_t want[4 * 32], got[4 * 32];
        base.hmma(kind | bits, K, false, p.a, p.b, p.c, want);
        k.hmma(kind | bits, K, false, p.a, p.b, p.c, got);
        VCHECK(std::memcmp(want, got, sizeof want) == 0);
      }
    }
    // with the turbo bit, Ampere and Hopper bits are overridden: the sum is the sequential one (the Hopper rule is not applied)
    const Problem p = make(g, 0, 16, false, true, kNormal);
    alignas(64) uint32_t seq[4 * 32], hop[4 * 32];
    k.hmma(0u | 64u, 16, false, p.a, p.b, p.c, seq);
    k.hmma(0u | 32u | 64u, 16, false, p.a, p.b, p.c, hop);
    VCHECK(std::memcmp(seq, hop, sizeof seq) == 0);
  }
}

VTEST(install_twice_keeps_the_exact_kernel) {
  for (const Target& t : targets()) {
    simd::Kernels k = simd::kernels();
    tb::install_tensor(k, t.caps);
    tb::install_tensor(k, t.caps);   // a second install on a turbo table must not make the exact kernel the turbo one (a call loop)
    std::mt19937 g(3);
    const Problem p = make(g, 0, 16, false, true, kNormal);
    alignas(64) uint32_t out[4 * 32];
    k.hmma(0u, 16, false, p.a, p.b, p.c, out);   // no turbo bit: must reach the exact kernel and return
    VCHECK(out[0] == out[0]);
  }
}

namespace {
float rnd(std::mt19937& g, bool f16_valued) {
  if (f16_valued) return dec16(static_cast<uint16_t>(((g() & 1) << 15) | ((10 + g() % 10) << 10) | (g() & 0x3ff)));
  return std::bit_cast<float>(static_cast<uint32_t>(((g() & 1) << 31) | ((120 + g() % 12) << 23) | (g() & 0x7fffff)));
}
}  // namespace

VTEST(tile_f32_and_tile_f32c_at_every_target) {
  std::mt19937 g(11);
  for (const Target& t : targets()) {
    const simd::Kernels k = table(t), base = simd::kernels();
    unsigned equal = 0, total = 0;
    for (unsigned M : {1u, 4u, 8u, 9u, 16u})
      for (unsigned N : {8u, 16u, 24u, 32u, 40u, 64u})
        for (unsigned K : {1u, 4u, 8u, 16u, 17u, 64u})
          for (int f16v = 0; f16v < 2; ++f16v)
            for (int with_c = 0; with_c < 2; ++with_c)
              for (int special = 0; special < 2; ++special) {
                std::vector<float> A(size_t{M} * K), B(size_t{K} * N), C(size_t{M} * N), Dw(size_t{M} * N), Dg(size_t{M} * N);
                for (float& x : A) x = rnd(g, f16v);
                for (float& x : B) x = rnd(g, f16v);
                for (float& x : C) x = rnd(g, f16v) * 8;
                if (special) {   // an infinity, a NaN, zeros of both signs in random places
                  const float sp[] = {INFINITY, -INFINITY, NAN, 0.f, -0.f};
                  for (int n = 0; n < 4; ++n) {
                    std::vector<float>& m = n % 3 == 0 ? A : n % 3 == 1 ? B : C;
                    m[g() % m.size()] = sp[g() % 5];
                  }
                }
                for (int canon = 0; canon < 2; ++canon) {
                  (canon ? base.tile_f32c : base.tile_f32)(M, N, K, A.data(), B.data(), with_c ? C.data() : nullptr, N, Dw.data(), N);
                  (canon ? k.tile_f32c : k.tile_f32)(M, N, K, A.data(), B.data(), with_c ? C.data() : nullptr, N, Dg.data(), N);
                  for (size_t i = 0; i < Dw.size(); ++i) {
                    ++total;
                    const uint32_t wb = fb(Dw[i]), gb = fb(Dg[i]);
                    if (wb == gb) { ++equal; continue; }
                    const size_t r = i / N, cidx = i % N;
                    char msg[160];
                    std::snprintf(msg, sizeof msg, "%s tile M%u N%u K%u f16v %d c %d special %d canon %d (%zu,%zu): exact %08x turbo %08x", t.name, M, N, K, f16v,
                                  with_c, special, canon, r, cidx, wb, gb);
                    VCHECK_EQ(std::isnan(Dw[i]), std::isnan(Dg[i]));   // class
                    if (std::isnan(Dw[i])) {
                      if (canon) throw vtest::Failure(std::string(msg) + " (canonical NaN)");
                      continue;   // tile_f32: whichever NaN the host kept
                    }
                    if (std::isinf(Dw[i]) || std::isinf(Dg[i])) throw vtest::Failure(std::string(msg) + " (infinity)");
                    double sum_abs = with_c ? std::fabs(C[i]) : 0;
                    for (unsigned kk = 0; kk < K; ++kk) sum_abs += std::fabs(double{A[r * K + kk]} * B[size_t{kk} * N + cidx]);
                    // f16-valued operands: the product is exact in f32, the same bits. General f32: fma against mul then add, K * 2^-23 of the sum.
                    const double tol = f16v ? 0.0 : (K + 1) * 0x1p-23 * sum_abs;
                    if (!(std::fabs(double{Dw[i]} - Dg[i]) <= tol)) throw vtest::Failure(std::string(msg) + " (error over " + std::to_string(tol) + ")");
                  }
                  if (canon)   // every NaN of D is 0x7fffffff
                    for (float x : Dg)
                      if (std::isnan(x)) VCHECK_EQ(fb(x), 0x7fffffffu);
                }
              }
    std::printf("  [ INFO ] tile_f32 at %s: %u of %u elements bit-identical\n", t.name, equal, total);
    // (D = C, as the engine's wgmma path calls it)
    {
      std::vector<float> A(8 * 16), B(16 * 16), C(8 * 16), D2(8 * 16);
      for (float& x : A) x = rnd(g, true);
      for (float& x : B) x = rnd(g, true);
      for (float& x : C) x = rnd(g, true);
      D2 = C;
      std::vector<float> want(8 * 16);
      base.tile_f32c(8, 16, 16, A.data(), B.data(), C.data(), 16, want.data(), 16);
      k.tile_f32c(8, 16, 16, A.data(), B.data(), D2.data(), 16, D2.data(), 16);
      VCHECK(std::memcmp(want.data(), D2.data(), want.size() * sizeof(float)) == 0);
    }
  }
}

VTEST_MAIN
