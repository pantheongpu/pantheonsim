// Mixed-precision f32 arithmetic (PTX ISA 9.7.5, 8.6; sm_100 and later): add/sub{.rnd}{.sat}.f32.{f16,bf16} d, a, c and
// fma{.rnd}{.sat}.f32.{f16,bf16} d, a, b, c. LLVM's NVPTX back end turns fpext + fmul + fadd into fma.rn.f32.bf16 for sm_100 and later,
// so Triton's kernels carry it (fla's l2norm_fwd_kernel, which Qwen4's linear-attention layers launch). The PTX front end used to refuse
// every form ("half-precision modifier '.f32'").
//
// The reference here is independent of the interpreter's arithmetic: the 16-bit operands are decoded from their fields, the exact
// product (at most 22 bits) and the sum are formed in double with rounding to odd (round toward zero, then the last bit set if the sum
// was inexact), and that is rounded to f32 in the instruction's mode. Rounding to odd at 53 bits and then to 24 is the correctly
// rounded result (53 >= 24 + 2), for normal and subnormal results alike. An exact zero takes its sign from the mode (-0 only under .rm
// for a sum of opposite signs). A NaN result is the canonical 0x7fffffff; .sat clamps to [0, 1] and makes a NaN or a -0 +0.
// Every 16-bit pattern is an `a`, for both input types, against `b` and `c` chosen to reach cancellation, ties, overflow, subnormals,
// zeros, infinities and NaNs. It also checks what the front end refuses, as ptxas 13.5 does: .ftz, .relu, fma without a rounding
// modifier, a type order other than .f32 then the 16-bit type, and a target before sm_100.
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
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

// The forms in the kernel, in the order their results are stored.
struct Form {
  const char* op;     // add, sub, fma
  const char* mods;   // what goes between the opcode and the types
  bool bf16;
  int round;          // FE_* of the reference
  bool sat;
};

std::vector<Form> forms() {
  std::vector<Form> f;
  for (bool bf : {false, true}) {
    for (const char* op : {"add", "sub", "fma"}) {
      if (std::string(op) != "fma") f.push_back({op, "", bf, FE_TONEAREST, false});   // no .rnd: to nearest
      f.push_back({op, ".rn", bf, FE_TONEAREST, false});
      f.push_back({op, ".rz", bf, FE_TOWARDZERO, false});
      f.push_back({op, ".rm", bf, FE_DOWNWARD, false});
      f.push_back({op, ".rp", bf, FE_UPWARD, false});
      f.push_back({op, ".rn.sat", bf, FE_TONEAREST, true});
      f.push_back({op, ".rz.sat", bf, FE_TOWARDZERO, true});
    }
  }
  return f;
}

constexpr uint32_t kThreads = 128;
constexpr uint32_t kElems = 2 * 65536;   // every a, twice (two choices of b and c)

std::string kernel_text(const std::vector<Form>& fs, const char* target = "sm_120a") {
  std::string k = std::string(".version 8.8\n.target ") + target + "\n.address_size 64\n" + R"(
.visible .entry k(.param .u64 pa, .param .u64 pb, .param .u64 pc, .param .u64 pout, .param .u32 pn)
{
    .reg .pred %p<4>;
    .reg .b16 %rs<4>;
    .reg .b32 %r<64>;
    .reg .b64 %rd<16>;
    ld.param.u64 %rd1, [pa];
    ld.param.u64 %rd2, [pb];
    ld.param.u64 %rd3, [pc];
    ld.param.u64 %rd4, [pout];
    ld.param.u32 %r1, [pn];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra $done;
    mul.wide.u32 %rd5, %r5, 2;
    add.u64 %rd6, %rd1, %rd5;
    add.u64 %rd7, %rd2, %rd5;
    ld.global.u16 %rs1, [%rd6];
    ld.global.u16 %rs2, [%rd7];
    mul.wide.u32 %rd8, %r5, 4;
    add.u64 %rd9, %rd3, %rd8;
    ld.global.b32 %r6, [%rd9];
    mul.wide.u32 %rd10, %r5, )" + std::to_string(4 * fs.size()) + R"(;
    add.u64 %rd11, %rd4, %rd10;
)";
  for (size_t i = 0; i < fs.size(); ++i) {
    const Form& f = fs[i];
    const std::string d = "%r" + std::to_string(10 + (i % 40));
    const std::string ty = std::string(".f32.") + (f.bf16 ? "bf16" : "f16");
    if (std::string(f.op) == "fma")
      k += "    fma" + std::string(f.mods) + ty + " " + d + ", %rs1, %rs2, %r6;\n";
    else
      k += "    " + std::string(f.op) + f.mods + ty + " " + d + ", %rs1, %r6;\n";
    k += "    st.global.b32 [%rd11+" + std::to_string(4 * i) + "], " + d + ";\n";
  }
  k += "$done:\n    ret;\n}\n";
  return k;
}

std::vector<uint8_t> arg_u64(uint64_t v) {
  std::vector<uint8_t> b(8);
  std::memcpy(b.data(), &v, 8);
  return b;
}
std::vector<uint8_t> arg_u32(uint32_t v) {
  std::vector<uint8_t> b(4);
  std::memcpy(b.data(), &v, 4);
  return b;
}

// binary16 and bfloat16 from their fields; a NaN stays a NaN (its payload does not matter: every NaN result is canonical).
double half_value(uint32_t h, bool bf) {
  const int ebits = bf ? 8 : 5, mbits = bf ? 7 : 10, bias = bf ? 127 : 15;
  const uint32_t s = h >> 15, e = (h >> mbits) & ((1u << ebits) - 1), m = h & ((1u << mbits) - 1);
  double v;
  if (e == (1u << ebits) - 1) v = m ? std::nan("") : INFINITY;
  else if (e == 0) v = std::ldexp(static_cast<double>(m), 1 - bias - mbits);
  else v = std::ldexp(static_cast<double>(m | (1u << mbits)), static_cast<int>(e) - bias - mbits);
  return s ? -v : v;
}

float bits_f32(uint32_t u) {
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
uint32_t f32_bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}

// x + y correctly rounded to f32 in `mode`, through a double rounded to odd.
[[gnu::noinline]] uint32_t add_to_f32(double x_in, double y_in, int mode) {
  volatile double x = x_in, y = y_in;   // kept out of the compiler's constant folding: the sum is made under the rounding mode set below
  if (std::isnan(x) || std::isnan(y)) return 0x7FFFFFFFu;
  if (std::isinf(x) && std::isinf(y) && std::signbit(x) != std::signbit(y)) return 0x7FFFFFFFu;
  std::fesetround(FE_TOWARDZERO);
  std::feclearexcept(FE_INEXACT);
  volatile double s = x + y;
  const bool inexact = std::fetestexcept(FE_INEXACT);
  if (s == 0 && !inexact) {   // exact zero: the sign is the mode's
    std::fesetround(mode);
    s = x + y;
  } else if (inexact && !std::isinf(s)) {
    uint64_t u;
    double sv = s;
    std::memcpy(&u, &sv, 8);
    u |= 1;
    std::memcpy(&sv, &u, 8);
    s = sv;
  }
  std::fesetround(mode);
  volatile float r = static_cast<float>(static_cast<double>(s));
  std::fesetround(FE_TONEAREST);
  return f32_bits(r);
}

uint32_t sat(uint32_t r) {
  const float x = bits_f32(r);
  if (std::isnan(x) || x <= 0.0f) return 0;
  return x >= 1.0f ? 0x3F800000u : r;
}

uint32_t reference(const Form& f, uint16_t a, uint16_t b, uint32_t c) {
  const double x = half_value(a, f.bf16), y = half_value(b, f.bf16), z = static_cast<double>(bits_f32(c));
  uint32_t r;
  const std::string op = f.op;
  if (op == "fma") {
    const double p = x * y;   // exact: at most 11 + 11 bits, no overflow or underflow in double
    if (std::isnan(p) && !std::isnan(x) && !std::isnan(y)) r = 0x7FFFFFFFu;   // 0 * inf
    else r = add_to_f32(p, z, f.round);
  } else {
    r = add_to_f32(x, op == "sub" ? -z : z, f.round);
  }
  return f.sat ? sat(r) : r;
}

struct Inputs {
  std::vector<uint16_t> a, b;
  std::vector<uint32_t> c;
};

const Inputs& inputs() {
  static const Inputs in = [] {
    Inputs d;
    d.a.resize(kElems), d.b.resize(kElems), d.c.resize(kElems);
    uint64_t x = 0x2545F4914F6CDD1Dull;
    auto next = [&] {
      x ^= x << 13, x ^= x >> 7, x ^= x << 17;
      return static_cast<uint32_t>(x >> 16);
    };
    static const uint32_t specials[] = {0x00000000u, 0x80000000u, 0x7F800000u, 0xFF800000u, 0x7FC00000u, 0xFFFFFFFFu, 0x00000001u,
                                        0x80000001u, 0x007FFFFFu, 0x00800000u, 0x7F7FFFFFu, 0xFF7FFFFFu, 0x3F800000u, 0xBF800000u,
                                        0x33800000u, 0xB3800000u, 0x3F000000u, 0x4B000000u};
    for (uint32_t e = 0; e < kElems; ++e) {
      d.a[e] = static_cast<uint16_t>(e & 0xFFFF);
      const bool bf = (e >> 16) & 1;   // which input type the choices of b and c aim at
      const uint32_t kind = next() % 8;
      d.b[e] = static_cast<uint16_t>(kind == 0 ? (bf ? 0x3F80 : 0x3C00) : kind == 1 ? (d.a[e] ^ 0x8000) : next());
      const double av = half_value(d.a[e], bf), bv = half_value(d.b[e], bf);
      const uint32_t ck = next() % 10;
      if (ck < 3) d.c[e] = next() | (next() << 16);                                    // anything
      else if (ck == 3) d.c[e] = specials[next() % (sizeof specials / sizeof *specials)];
      else if (ck == 4) d.c[e] = f32_bits(static_cast<float>(-(av * bv)));             // cancellation of the fma
      else if (ck == 5) d.c[e] = f32_bits(static_cast<float>(-(av * bv))) ^ (next() & 3);   // near cancellation
      else if (ck == 6) d.c[e] = f32_bits(static_cast<float>(-av)) ^ (next() & 1);      // cancellation of the add
      else if (ck == 7) d.c[e] = f32_bits(static_cast<float>(av * bv * 0x1p-24)) ^ (next() & 1);   // a tie or near one
      else if (ck == 8) d.c[e] = (next() & 0x807FFFFFu);                                 // a subnormal
      else d.c[e] = f32_bits(static_cast<float>(av)) + (next() % 5) - 2;                 // the add's ties
    }
    return d;
  }();
  return in;
}

std::vector<uint32_t> run(const std::vector<Form>& fs) {
  MemoryManager mem{1ull << 28};
  DeviceProfile prof = load_gpu("nvidia/rtx-pro-6000");
  const Inputs& in = inputs();
  const uint64_t pa = mem.alloc(kElems * 2), pb = mem.alloc(kElems * 2), pc = mem.alloc(kElems * 4);
  const uint64_t pout = mem.alloc(uint64_t{kElems} * 4 * fs.size());
  mem.write(pa, in.a.data(), kElems * 2);
  mem.write(pb, in.b.data(), kElems * 2);
  mem.write(pc, in.c.data(), kElems * 4);
  const ptx::Module m = ptx::parse(kernel_text(fs));
  LaunchConfig cfg;
  cfg.block = {kThreads, 1, 1};
  cfg.grid = {kElems / kThreads, 1, 1};
  exec::launch(m.entries[0], cfg, {arg_u64(pa), arg_u64(pb), arg_u64(pc), arg_u64(pout), arg_u32(kElems)}, mem, prof);
  std::vector<uint32_t> out(size_t{kElems} * fs.size());
  mem.read(pout, out.data(), out.size() * 4);
  return out;
}

std::string hex(uint32_t v) {
  char b[16];
  std::snprintf(b, sizeof b, "0x%08x", v);
  return b;
}

bool refused(const std::string& text, const std::string& what) {
  try {
    (void)ptx::parse(text);
  } catch (const std::exception& e) {
    if (std::string(e.what()).find(what) != std::string::npos) return true;
    throw vtest::Failure("refused, but not for '" + what + "': " + e.what());
  }
  return false;
}

std::string one(const std::string& line, const char* target = "sm_120a") {
  return std::string(".version 8.8\n.target ") + target + "\n.address_size 64\n" +
         ".visible .entry k(.param .u64 p)\n{\n    .reg .b16 %rs<4>;\n    .reg .b32 %r<8>;\n    .reg .b64 %rd<4>;\n"
         "    ld.param.u64 %rd1, [p];\n    ld.global.u16 %rs1, [%rd1];\n    ld.global.b32 %r1, [%rd1+4];\n    " + line +
         "\n    st.global.b32 [%rd1+8], %r2;\n    ret;\n}\n";
}

}  // namespace

VTEST(every_form_is_the_correctly_rounded_f32_result) {
  const std::vector<Form> fs = forms();
  const std::vector<uint32_t> out = run(fs);
  const Inputs& in = inputs();
  size_t bad = 0;
  std::string first;
  for (uint32_t e = 0; e < kElems; ++e)
    for (size_t i = 0; i < fs.size(); ++i) {
      const uint32_t want = reference(fs[i], in.a[e], in.b[e], in.c[e]), got = out[size_t{e} * fs.size() + i];
      if (want != got && bad++ == 0)
        first = std::string(fs[i].op) + fs[i].mods + (fs[i].bf16 ? ".f32.bf16" : ".f32.f16") + " a=" + hex(in.a[e]) + " b=" + hex(in.b[e]) +
                " c=" + hex(in.c[e]) + ": " + hex(got) + ", want " + hex(want);
    }
  if (bad) throw vtest::Failure(std::to_string(bad) + " results differ from the reference; first: " + first);
}

VTEST(hand_worked_values) {
  // 1 + 2^-7 is the bf16 0x3F81; squared it is 1 + 2^-6 + 2^-14, exact in f32 (0x3F820200). With c = 2^-24 (half an f32 unit at 1)
  // the sum is a tie at 24 bits, which .rn rounds to even (0x3F820200) and .rp up (0x3F820201). With c = -(1 + 2^-6) exactly 2^-14
  // is left. The product of two 16-bit values always fits f32's 24 bits, so only an underflow tells a fused operation from mul then
  // add: 2^-75 (bf16 0x1A00) squared is 2^-150, half the smallest subnormal. A separate multiply to nearest makes it 0 (the tie goes
  // to even), and 0 + 2^-149 is 0x00000001; fused with c = 2^-149 the sum is 1.5 units, a tie that goes to even: 0x00000002.
  const std::vector<Form> fs = {{"fma", ".rn", true, FE_TONEAREST, false}, {"fma", ".rp", true, FE_UPWARD, false}};
  MemoryManager mem{1ull << 20};
  DeviceProfile prof = load_gpu("nvidia/rtx-pro-6000");
  const ptx::Module m = ptx::parse(kernel_text(fs));
  const uint64_t pa = mem.alloc(6), pb = mem.alloc(6), pc = mem.alloc(12), pout = mem.alloc(24);
  const uint16_t ab[3] = {0x3F81, 0x3F81, 0x1A00};
  const uint32_t cs[3] = {0x33800000u, 0xBF820000u, 0x00000001u};
  mem.write(pa, ab, 6);
  mem.write(pb, ab, 6);
  mem.write(pc, cs, 12);
  LaunchConfig cfg;
  cfg.block = {3, 1, 1};
  exec::launch(m.entries[0], cfg, {arg_u64(pa), arg_u64(pb), arg_u64(pc), arg_u64(pout), arg_u32(3)}, mem, prof);
  uint32_t o[6];
  mem.read(pout, o, 24);
  VCHECK_EQ(o[0], 0x3F820200u);   // .rn: the tie to even
  VCHECK_EQ(o[1], 0x3F820201u);   // .rp: one unit up
  VCHECK_EQ(o[2], 0x38800000u);   // 2^-14, exactly
  VCHECK_EQ(o[3], 0x38800000u);
  VCHECK_EQ(o[4], 0x00000002u);   // fused: 1.5 units to even (mul then add would give 0x00000001)
  VCHECK_EQ(o[5], 0x00000002u);   // and up
}

VTEST(tritons_line_parses) {
  // The instruction as Triton 3.8 emits it for sm_120 in fla's l2norm_fwd_kernel (b32 registers for the f32 operands).
  (void)ptx::parse(one("fma.rn.f32.bf16 %r2, %rs1, %rs1, %r1;"));
  (void)ptx::parse(one("add.rn.f32.bf16 %r2, %rs1, %r1;"));
  (void)ptx::parse(one("sub.f32.f16 %r2, %rs1, %r1;"));
  (void)ptx::parse(one("add.rz.f32.bf16.sat %r2, %rs1, %r1;"));   // the ISA's own example puts .sat after the types
  (void)ptx::parse(one("fma.rz.sat.f32.f16 %r2, %rs1, %rs1, %r1;"));
  (void)ptx::parse(one("fma.rn.f32.bf16 %r2, %rs1, %rs1, %r1;", "sm_100"));
  (void)ptx::parse(one("fma.rn.f32.bf16.sat %r2, %rs1, %rs1, %r1;"));   // ptxas 13.5 takes the modifiers in either place
  (void)ptx::parse(one("add.sat.rn.f32.f16 %r2, %rs1, %r1;"));
}

VTEST(what_the_front_end_refuses) {
  VCHECK(refused(one("fma.rn.ftz.f32.bf16 %r2, %rs1, %rs1, %r1;"), "'.ftz'"));
  VCHECK(refused(one("fma.f32.bf16 %r2, %rs1, %rs1, %r1;"), "without a rounding modifier"));   // ptxas 13.5 refuses it too
  VCHECK(refused(one("add.relu.f32.f16 %r2, %rs1, %r1;"), "'.relu'"));
  VCHECK(refused(one("fma.rn.bf16.f32 %r2, %rs1, %rs1, %r1;"), "mixed-precision"));
  VCHECK(refused(one("add.f32.bf16.f16 %r2, %rs1, %r1;"), "mixed-precision"));
  VCHECK(refused(one("fma.rn.f32.bf16 %r2, %rs1, %rs1, %r1;", "sm_90a"), "requires sm_100"));
  VCHECK(refused(one("add.f32.f16 %r2, %rs1, %r1;", "sm_89"), "requires sm_100"));
}

VTEST_MAIN
