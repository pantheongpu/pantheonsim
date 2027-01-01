// Round 15 (ptx), patch 0028: the PTX instructions turbo pre-decodes (MicroOp::Dp4a, Pack32, Unpack32, CvtF16) against the general path.
//
// A PTX-only binary's quantised dot product (ggml-cuda's mul_mat_vec_q, 96% of the instructions of an Ollama decode) is loads, integer
// arithmetic the interpreter already pre-decodes, and four instructions it did not: dp4a, the 32-bit mov that packs two 16-bit registers, the
// one that unpacks them, and cvt.f32.f16. Under `vgpu-enterprise --mode turbo` build_micro decodes those too and the interpreter runs them from
// their MicroOp. This test runs one kernel made of them -- every signedness of dp4a, guarded and unguarded, a destination that is its own
// source, an immediate operand, a register nothing has written, `_` halves, and cvt.f32.f16 of all 65,536 halves -- twice: with the fast paths
// and with VGPU_FASTPATH=0, which sends every instruction down the general path. The bytes the kernel stores and every counter of the launch
// (the per-opcode counts included) must be the same. It also checks dp4a and the packing against a computation of its own, and that the
// decoding follows the mode: the four kinds exist exactly when VGPU_ENTERPRISE_MODE=turbo (the test is registered both ways), so in simple
// mode the two runs are the same path and the kernel's results are still checked against the host's.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

constexpr uint32_t kThreads = 64;      // two warps
constexpr uint32_t kIters = 1024;      // 65,536 elements: one for every half
constexpr uint32_t kElems = kThreads * kIters;
constexpr uint32_t kIn = 16, kOut = 80;   // bytes an element reads and writes

const char* kKernel = R"(.version 8.3
.target sm_86
.address_size 64
.visible .entry k(.param .u64 pin, .param .u64 pout, .param .u32 pn)
{
    .reg .pred %p<8>;
    .reg .b16 %h<12>;
    .reg .f32 %f<8>;
    .reg .b32 %r<48>;
    .reg .b64 %rd<16>;
    ld.param.u64 %rd1, [pin];
    ld.param.u64 %rd2, [pout];
    ld.param.u32 %r20, [pn];
    mov.u32 %r1, %tid.x;
    mov.u32 %r2, 0;
$L:
    shl.b32 %r3, %r2, 6;
    add.u32 %r3, %r3, %r1;
    mul.wide.u32 %rd3, %r3, 16;
    add.u64 %rd4, %rd1, %rd3;
    mul.wide.u32 %rd5, %r3, 80;
    add.u64 %rd6, %rd2, %rd5;
    ld.global.u32 %r4, [%rd4];
    ld.global.u32 %r5, [%rd4+4];
    ld.global.u32 %r6, [%rd4+8];
    ld.global.u16 %h1, [%rd4+12];
    ld.global.u16 %h2, [%rd4+14];
    and.b32 %r7, %r4, 1;
    setp.eq.u32 %p1, %r7, 0;
    dp4a.s32.s32 %r8, %r4, %r5, %r6;
    dp4a.u32.u32 %r9, %r4, %r5, %r6;
    dp4a.s32.u32 %r10, %r4, %r5, %r6;
    dp4a.u32.s32 %r11, %r4, %r5, %r6;
    mov.u32 %r12, 0x12345678;
    @%p1 dp4a.s32.s32 %r12, %r4, %r5, %r6;
    mov.u32 %r13, %r4;
    dp4a.s32.s32 %r13, %r13, %r13, %r13;
    mov.u32 %r21, 0;
    dp4a.s32.s32 %r14, %r4, %r5, %r21;
    dp4a.u32.s32 %r14, %r5, %r4, %r14;
    dp4a.s32.s32 %r15, %r40, %r5, %r6;
    mov.b32 %r16, {%h1, %h2};
    mov.b32 %r17, {%h2, %h1};
    @!%p1 mov.b32 %r17, {%h1, %h1};
    mov.b32 {%h3, %h4}, %r5;
    mov.b16 %h5, 0x7777;
    mov.b16 %h6, 0x6666;
    @%p1 mov.b32 {%h5, %h6}, %r4;
    mov.b32 %r18, %r6;
    mov.b32 {%h7, %h8}, %r18;
    cvt.f32.f16 %f1, %h1;
    cvt.f32.f16 %f2, %h4;
    mov.f32 %f3, 0f3F800000;
    @!%p1 cvt.f32.f16 %f3, %h2;
    st.global.u32 [%rd6], %r8;
    st.global.u32 [%rd6+4], %r9;
    st.global.u32 [%rd6+8], %r10;
    st.global.u32 [%rd6+12], %r11;
    st.global.u32 [%rd6+16], %r12;
    st.global.u32 [%rd6+20], %r13;
    st.global.u32 [%rd6+24], %r14;
    st.global.u32 [%rd6+28], %r15;
    st.global.u32 [%rd6+32], %r16;
    st.global.u32 [%rd6+36], %r17;
    st.global.u16 [%rd6+40], %h3;
    st.global.u16 [%rd6+42], %h4;
    st.global.u16 [%rd6+44], %h5;
    st.global.u16 [%rd6+46], %h6;
    st.global.u16 [%rd6+48], %h7;
    st.global.u16 [%rd6+50], %h8;
    st.global.f32 [%rd6+52], %f1;
    st.global.f32 [%rd6+56], %f2;
    st.global.f32 [%rd6+60], %f3;
    add.u32 %r2, %r2, 1;
    setp.lt.u32 %p2, %r2, %r20;
    @%p2 bra $L;
    ret;
}
)";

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

const ptx::Module& module() {
  static const ptx::Module m = ptx::parse(kKernel);
  return m;
}

// The input: random a, b, c; the first half of an element is its own number (so every half is converted), the second random.
const std::vector<uint8_t>& input() {
  static const std::vector<uint8_t> data = [] {
    std::vector<uint8_t> d(kElems * kIn);
    uint64_t x = 0x9E3779B97F4A7C15ull;
    auto next = [&] {
      x ^= x << 13, x ^= x >> 7, x ^= x << 17;
      return static_cast<uint32_t>(x >> 16);
    };
    for (uint32_t e = 0; e < kElems; ++e) {
      uint32_t w[4] = {next(), next(), next(), 0};
      // some elements of extreme bytes: the products that reach the ends of the range
      if (e % 97 == 0) w[0] = 0x80808080u, w[1] = 0x80808080u;
      if (e % 101 == 0) w[0] = 0xFFFFFFFFu, w[1] = 0xFFFFFFFFu, w[2] = 0xFFFFFFFFu;
      if (e % 103 == 0) w[0] = 0x7F7F7F7Fu, w[1] = 0x807F80FFu, w[2] = 0x7FFFFFFFu;
      w[3] = (e & 0xFFFFu) | (next() << 16);
      std::memcpy(d.data() + e * kIn, w, 16);
    }
    return d;
  }();
  return data;
}

struct Outcome {
  std::vector<uint8_t> out;
  std::vector<uint64_t> counters;
};

Outcome run(bool fast) {
  setenv("VGPU_FASTPATH", fast ? "1" : "0", 1);
  Outcome o;
  MemoryManager mem{1ull << 26};
  DeviceProfile prof = load_gpu("nvidia/a10");
  const uint64_t pin = mem.alloc(kElems * kIn), pout = mem.alloc(kElems * kOut);
  mem.write(pin, input().data(), input().size());
  LaunchConfig cfg;
  cfg.block = {kThreads, 1, 1};
  exec::LaunchStats st = exec::launch(module().entries[0], cfg, {arg_u64(pin), arg_u64(pout), arg_u32(kIters)}, mem, prof);
  const auto* w = reinterpret_cast<const uint64_t*>(&st);
  o.counters.assign(w, w + exec::kCounterWords);
  o.counters.insert(o.counters.end(), st.inst_by_opcode.begin(), st.inst_by_opcode.end());
  unsetenv("VGPU_FASTPATH");
  o.out.resize(kElems * kOut);
  mem.read(pout, o.out.data(), o.out.size());
  return o;
}

bool turbo_mode() {
  const char* mode = std::getenv("VGPU_ENTERPRISE_MODE");
  const char* opt = std::getenv("VGPU_TURBO_CPU");
  return mode && std::strcmp(mode, "turbo") == 0 && !(opt && std::strcmp(opt, "0") == 0);
}

uint32_t dp4a_ref(uint32_t a, uint32_t b, uint32_t c, bool as, bool bs) {
  int64_t acc = as || bs ? static_cast<int64_t>(static_cast<int32_t>(c)) : static_cast<int64_t>(c);
  for (int i = 0; i < 4; ++i) {
    const uint8_t ab = static_cast<uint8_t>(a >> (8 * i)), bb = static_cast<uint8_t>(b >> (8 * i));
    acc += (as ? int64_t{static_cast<int8_t>(ab)} : int64_t{ab}) * (bs ? int64_t{static_cast<int8_t>(bb)} : int64_t{bb});
  }
  return static_cast<uint32_t>(acc);
}

// binary16 to binary32 from the fields, with the card's rule for a NaN (0x7FFFFFFF whatever it was).
uint32_t half_ref(uint32_t h) {
  const uint32_t s = (h >> 15) << 31, e = (h >> 10) & 0x1F, m = h & 0x3FF;
  if (e == 31) return m ? 0x7FFFFFFFu : (s | 0x7F800000u);
  if (e == 0) {
    if (m == 0) return s;
    int top = 9;
    while (!(m >> top)) --top;
    return s | (static_cast<uint32_t>(top - 24 + 127) << 23) | ((m << (23 - top)) & 0x7FFFFFu);
  }
  return s | ((e - 15 + 127) << 23) | (m << 13);
}

}  // namespace

VTEST(the_decoding_follows_the_mode) {
  size_t n[4] = {0, 0, 0, 0};
  for (const ptx::MicroOp& u : module().entries[0].micro) {
    n[0] += u.kind == ptx::MicroOp::Dp4a;
    n[1] += u.kind == ptx::MicroOp::Pack32;
    n[2] += u.kind == ptx::MicroOp::Unpack32;
    n[3] += u.kind == ptx::MicroOp::CvtF16;
  }
  if (turbo_mode()) {
    VCHECK_EQ(n[0], size_t{9});
    VCHECK_EQ(n[1], size_t{3});
    VCHECK_EQ(n[2], size_t{3});
    VCHECK_EQ(n[3], size_t{3});
  } else {
    VCHECK_EQ(n[0] + n[1] + n[2] + n[3], size_t{0});   // simple mode: these instructions are the general path's, as before
  }
}

VTEST(pre_decoded_instructions_give_the_general_paths_bytes_and_counters) {
  const Outcome a = run(true), b = run(false);
  if (a.out != b.out) {
    size_t i = 0;
    while (a.out[i] == b.out[i]) ++i;
    throw vtest::Failure("the stored bytes differ, first at element " + std::to_string(i / kOut) + " byte " + std::to_string(i % kOut));
  }
  if (a.counters != b.counters) {
    std::string d;
    for (size_t i = 0; i < a.counters.size() && i < b.counters.size(); ++i)
      if (a.counters[i] != b.counters[i]) d += " [" + std::to_string(i) + "]: " + std::to_string(a.counters[i]) + " vs " + std::to_string(b.counters[i]);
    throw vtest::Failure("the counters differ:" + d);
  }
}

VTEST(results_are_the_instructions_definitions) {
  const Outcome o = run(true);
  const std::vector<uint8_t>& in = input();
  auto word = [&](uint32_t e, uint32_t off) {
    uint32_t v;
    std::memcpy(&v, o.out.data() + size_t{e} * kOut + off, 4);
    return v;
  };
  auto half = [&](uint32_t e, uint32_t off) {
    uint16_t v;
    std::memcpy(&v, o.out.data() + size_t{e} * kOut + off, 2);
    return uint32_t{v};
  };
  for (uint32_t e = 0; e < kElems; ++e) {
    uint32_t w[4];
    std::memcpy(w, in.data() + size_t{e} * kIn, 16);
    const uint32_t a = w[0], b = w[1], c = w[2], h1 = w[3] & 0xFFFF, h2 = w[3] >> 16;
    const bool even = (a & 1) == 0;
    VCHECK_EQ(word(e, 0), dp4a_ref(a, b, c, true, true));
    VCHECK_EQ(word(e, 4), dp4a_ref(a, b, c, false, false));
    VCHECK_EQ(word(e, 8), dp4a_ref(a, b, c, true, false));
    VCHECK_EQ(word(e, 12), dp4a_ref(a, b, c, false, true));
    VCHECK_EQ(word(e, 16), even ? dp4a_ref(a, b, c, true, true) : 0x12345678u);
    VCHECK_EQ(word(e, 20), dp4a_ref(a, a, a, true, true));
    VCHECK_EQ(word(e, 24), dp4a_ref(b, a, dp4a_ref(a, b, 0, true, true), false, true));
    VCHECK_EQ(word(e, 28), c);   // a register nothing has written reads zero: the products are zero
    VCHECK_EQ(word(e, 32), h1 | (h2 << 16));
    VCHECK_EQ(word(e, 36), even ? (h2 | (h1 << 16)) : (h1 | (h1 << 16)));
    VCHECK_EQ(half(e, 40), b & 0xFFFF);
    VCHECK_EQ(half(e, 42), b >> 16);
    VCHECK_EQ(half(e, 44), even ? (a & 0xFFFF) : 0x7777u);
    VCHECK_EQ(half(e, 46), even ? (a >> 16) : 0x6666u);
    VCHECK_EQ(half(e, 48), c & 0xFFFF);
    VCHECK_EQ(half(e, 50), c >> 16);
    VCHECK_EQ(word(e, 52), half_ref(h1));
    VCHECK_EQ(word(e, 56), half_ref(b >> 16));
    VCHECK_EQ(word(e, 60), even ? 0x3F800000u : half_ref(h2));
  }
}

VTEST_MAIN
