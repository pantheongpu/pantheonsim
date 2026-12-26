// Tests for the arithmetic/conversion ops added to run real pantheon kernels:
// neg, prmt.b32 (byte permute), and the full cvt family (int<->float, rounding).
#include <cstring>
#include <functional>

#include "vgpu/error.hpp"
#include "vgpu/exec/launch.hpp"
#include "vgpu/exec/tc_ampere.hpp"
#include "vgpu/exec/texture.hpp"
#include "vgpu/exec/scheduler.hpp"
#include "vgpu/memory.hpp"
#include "vgpu/ptx/parser.hpp"
#include "vgpu/registry.hpp"
#include "vgpu/runtime/runtime.hpp"
#include <array>
#include <utility>
#include <cmath>
#include "vtest.hpp"

using namespace vgpu;
using vgpu::exec::LaunchConfig;
using vgpu::exec::TextureTable;
using vgpu::exec::TextureDesc;
using vgpu::exec::ChannelKind;
using vgpu::exec::TexAddress;
using vgpu::exec::TexKind;
using vgpu::exec::TexFilter;

namespace {
const char* kHeader = ".version 8.3\n.target sm_86\n.address_size 64\n";
// Hopper and later, for the features that only exist there.
const char* kHeader90 = ".version 8.3\n.target sm_90a\n.address_size 64\n";
std::vector<uint8_t> arg_u64(uint64_t v) {
  std::vector<uint8_t> b(8);
  std::memcpy(b.data(), &v, 8);
  return b;
}
struct Env {
  MemoryManager mem{1 << 20};
  DeviceProfile prof = load_gpu("nvidia/a10");
};
float as_f32(uint64_t v) {
  float f;
  uint32_t u = static_cast<uint32_t>(v);
  std::memcpy(&f, &u, 4);
  return f;
}
uint64_t f32_bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}
}  // namespace

VTEST(neg_float_and_int) {
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .f32 %f<3>;
    .reg .f64 %fd<3>;
    .reg .b32 %r<3>;
    .reg .b64 %rd<3>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.f32 %f1, 0f40490FDB;      // 3.14159
    neg.f32 %f2, %f1;
    st.global.f32 [%rd2], %f2;
    mov.u32 %r1, 7;
    neg.s32 %r2, %r1;
    st.global.u32 [%rd2+4], %r2;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(8);
  exec::launch(m.entries[0], LaunchConfig{}, {arg_u64(out)}, e.mem, e.prof);
  VCHECK(as_f32(e.mem.load_scalar(out, 4)) < -3.14f);
  VCHECK_EQ(static_cast<int32_t>(e.mem.load_scalar(out + 4, 4)), -7);
}

VTEST(prmt_default_byte_select) {
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<5>;
    .reg .b64 %rd<3>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, 0x03020100;   // bytes: a = [00,01,02,03]
    mov.u32 %r2, 0x07060504;   // bytes: b = [04,05,06,07]
    mov.u32 %r3, 0x00007654;   // select bytes 4,5,6,7 into result -> 0x07060504
    prmt.b32 %r4, %r1, %r2, %r3;
    st.global.u32 [%rd2], %r4;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(4);
  exec::launch(m.entries[0], LaunchConfig{}, {arg_u64(out)}, e.mem, e.prof);
  VCHECK_EQ(e.mem.load_scalar(out, 4), 0x07060504ull);
}

VTEST(cvt_int_to_float_and_back) {
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .f32 %f<3>;
    .reg .f64 %fd<3>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<3>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, 10;
    cvt.rn.f32.s32 %f1, %r1;       // 10 -> 10.0f
    st.global.f32 [%rd2], %f1;
    cvt.f64.f32 %fd1, %f1;         // widen to 10.0
    st.global.f64 [%rd2+8], %fd1;
    mov.f32 %f2, 0f42F6E979;       // 123.456
    cvt.rzi.s32.f32 %r2, %f2;      // truncate -> 123
    st.global.u32 [%rd2+16], %r2;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(24);
  exec::launch(m.entries[0], LaunchConfig{}, {arg_u64(out)}, e.mem, e.prof);
  VCHECK_EQ(as_f32(e.mem.load_scalar(out, 4)), 10.0f);
  double d;
  uint64_t db = e.mem.load_scalar(out + 8, 8);
  std::memcpy(&d, &db, 8);
  VCHECK_EQ(d, 10.0);
  VCHECK_EQ(static_cast<int32_t>(e.mem.load_scalar(out + 16, 4)), 123);
}

VTEST(cvt_float_to_int_clamps) {
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .f32 %f<2>;
    .reg .b32 %r<2>;
    .reg .b64 %rd<3>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.f32 %f1, 0f5F000000;       // 9.22e18, well over INT32_MAX
    cvt.rzi.s32.f32 %r1, %f1;      // clamps to INT32_MAX
    st.global.u32 [%rd2], %r1;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(4);
  exec::launch(m.entries[0], LaunchConfig{}, {arg_u64(out)}, e.mem, e.prof);
  VCHECK_EQ(static_cast<int32_t>(e.mem.load_scalar(out, 4)), 2147483647);
}

VTEST(shared_memory_reduction_across_warps) {
  // Classic block reduction: every thread writes its tid to shared memory,
  // barrier, then thread 0 sums the whole block. Exercises .shared + bar.sync
  // across multiple warps.
  std::string ptx = std::string(kHeader) + R"(
.visible .entry reduce(.param .u64 out)
{
    .shared .align 4 .b8 buf[512];
    .reg .pred %p<3>;
    .reg .b32 %r<12>;
    .reg .b64 %rd<8>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, %tid.x;
    mov.u64 %rd3, buf;
    mul.wide.u32 %rd4, %r1, 4;
    add.s64 %rd5, %rd3, %rd4;
    st.shared.u32 [%rd5], %r1;
    bar.sync 0;
    setp.ne.s32 %p1, %r1, 0;
    @%p1 bra DONE;
    mov.u32 %r2, 0;          // accumulator
    mov.u32 %r3, 0;          // index
    mov.u32 %r4, %ntid.x;
LOOP:
    setp.ge.u32 %p2, %r3, %r4;
    @%p2 bra STORE;
    mul.wide.u32 %rd6, %r3, 4;
    add.s64 %rd7, %rd3, %rd6;
    ld.shared.u32 %r5, [%rd7];
    add.s32 %r2, %r2, %r5;
    add.s32 %r3, %r3, 1;
    bra LOOP;
STORE:
    st.global.u32 [%rd2], %r2;
DONE:
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(4);
  LaunchConfig cfg;
  cfg.block = {96, 1, 1};  // three warps
  exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  VCHECK_EQ(e.mem.load_scalar(out, 4), uint64_t{95 * 96 / 2});  // sum 0..95
}

VTEST(shared_memory_is_zeroed_and_per_block) {
  // Each block writes only its own slot; untouched shared reads as zero and
  // nothing leaks between blocks.
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .shared .align 4 .b8 buf[64];
    .reg .b32 %r<6>;
    .reg .b64 %rd<8>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u64 %rd3, buf;
    ld.shared.u32 %r1, [%rd3+4];      // never written: must read 0
    mov.u32 %r2, %ctaid.x;
    add.s32 %r3, %r2, 100;
    st.shared.u32 [%rd3], %r3;
    ld.shared.u32 %r4, [%rd3];
    add.s32 %r5, %r4, %r1;
    mul.wide.u32 %rd4, %r2, 4;
    add.s64 %rd5, %rd2, %rd4;
    st.global.u32 [%rd5], %r5;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(16);
  LaunchConfig cfg;
  cfg.grid = {4, 1, 1};
  exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  for (uint32_t b = 0; b < 4; ++b) VCHECK_EQ(e.mem.load_scalar(out + b * 4, 4), uint64_t{100 + b});
}

VTEST(shared_overflow_is_diagnosed) {
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k()
{
    .shared .align 4 .b8 buf[16];
    .reg .b32 %r<3>;
    .reg .b64 %rd<4>;
    mov.u64 %rd1, buf;
    mov.u32 %r1, 5;
    st.shared.u32 [%rd1+64], %r1;    // past the 16-byte allocation
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  auto err = VCAPTURE(Error, exec::launch(m.entries[0], LaunchConfig{}, {}, e.mem, e.prof));
  VCHECK(err.code() == Err::OutOfBounds);
  VCHECK_CONTAINS(err.what(), "shared memory");
}

VTEST(warp_shuffle_butterfly_reduction) {
  // The standard warp-level sum: shfl.sync.bfly halving reduction.
  std::string ptx = std::string(kHeader) + R"(
.visible .entry wsum(.param .u64 out)
{
    .reg .pred %p<2>;
    .reg .b32 %r<20>;
    .reg .b64 %rd<5>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, %tid.x;              // value = tid
    mov.u32 %r10, 31;
    mov.u32 %r11, -1;
    mov.u32 %r2, 16;
    shfl.sync.bfly.b32 %r3, %r1, %r2, %r10, %r11;
    add.s32 %r1, %r1, %r3;
    mov.u32 %r2, 8;
    shfl.sync.bfly.b32 %r3, %r1, %r2, %r10, %r11;
    add.s32 %r1, %r1, %r3;
    mov.u32 %r2, 4;
    shfl.sync.bfly.b32 %r3, %r1, %r2, %r10, %r11;
    add.s32 %r1, %r1, %r3;
    mov.u32 %r2, 2;
    shfl.sync.bfly.b32 %r3, %r1, %r2, %r10, %r11;
    add.s32 %r1, %r1, %r3;
    mov.u32 %r2, 1;
    shfl.sync.bfly.b32 %r3, %r1, %r2, %r10, %r11;
    add.s32 %r1, %r1, %r3;
    mov.u32 %r4, %laneid;
    mul.wide.u32 %rd3, %r4, 4;
    add.s64 %rd4, %rd2, %rd3;
    st.global.u32 [%rd4], %r1;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(32 * 4);
  LaunchConfig cfg;
  cfg.block = {32, 1, 1};
  exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  // A butterfly reduction leaves the full warp sum (0..31 = 496) in EVERY lane.
  for (uint32_t l = 0; l < 32; ++l) VCHECK_EQ(e.mem.load_scalar(out + l * 4, 4), uint64_t{496});
}

VTEST(shuffle_idx_broadcast_and_predicate) {
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .pred %p<2>;
    .reg .b32 %r<10>;
    .reg .b64 %rd<5>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, %tid.x;
    add.s32 %r2, %r1, 1000;
    mov.u32 %r3, 7;               // broadcast lane 7
    mov.u32 %r4, 31;
    mov.u32 %r5, -1;
    shfl.sync.idx.b32 %r6|%p1, %r2, %r3, %r4, %r5;
    selp.b32 %r7, 1, 0, %p1;
    add.s32 %r8, %r6, %r7;
    mul.wide.u32 %rd3, %r1, 4;
    add.s64 %rd4, %rd2, %rd3;
    st.global.u32 [%rd4], %r8;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(32 * 4);
  LaunchConfig cfg;
  cfg.block = {32, 1, 1};
  exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  // Every lane gets lane 7's value (1007), +1 because the predicate is true.
  for (uint32_t l = 0; l < 32; ++l) VCHECK_EQ(e.mem.load_scalar(out + l * 4, 4), uint64_t{1008});
}

VTEST(bitfield_and_transcendental_ops) {
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .f32 %f<6>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<6>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, 0xFFFFFFFF;
    mov.u32 %r2, 0x0000FF00;
    bfi.b32 %r3, %r1, %r2, 16, 8;     // insert 8 bits of 0xFF at pos 16
    st.global.u32 [%rd2], %r3;
    mov.u32 %r4, 0x12345678;
    bfe.u32 %r5, %r4, 8, 8;           // extract byte 1 -> 0x56
    st.global.u32 [%rd2+4], %r5;
    mov.f32 %f1, 0f41000000;          // 8.0
    lg2.approx.f32 %f2, %f1;          // 3.0
    st.global.f32 [%rd2+8], %f2;
    mov.f32 %f3, 0f40800000;          // 4.0
    rsqrt.approx.f32 %f4, %f3;        // 0.5
    st.global.f32 [%rd2+12], %f4;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(16);
  exec::launch(m.entries[0], LaunchConfig{}, {arg_u64(out)}, e.mem, e.prof);
  VCHECK_EQ(e.mem.load_scalar(out, 4), 0x00FFFF00ull);
  VCHECK_EQ(e.mem.load_scalar(out + 4, 4), 0x56ull);
  VCHECK_EQ(as_f32(e.mem.load_scalar(out + 8, 4)), 3.0f);
  VCHECK_EQ(as_f32(e.mem.load_scalar(out + 12, 4)), 0.5f);
}

VTEST(nan_aware_setp_variants) {
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .pred %p<4>;
    .reg .f32 %f<4>;
    .reg .b32 %r<5>;
    .reg .b64 %rd<3>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.f32 %f1, 0f7FC00000;          // NaN
    mov.f32 %f2, 0f3F800000;          // 1.0
    setp.neu.f32 %p1, %f1, %f2;       // unordered -> true
    selp.b32 %r1, 1, 0, %p1;
    st.global.u32 [%rd2], %r1;
    setp.ne.f32 %p2, %f1, %f2;        // ordered ne with NaN -> false
    selp.b32 %r2, 1, 0, %p2;
    st.global.u32 [%rd2+4], %r2;
    setp.nan.f32 %p3, %f1, %f2;       // is-NaN test -> true
    selp.b32 %r3, 1, 0, %p3;
    st.global.u32 [%rd2+8], %r3;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(12);
  exec::launch(m.entries[0], LaunchConfig{}, {arg_u64(out)}, e.mem, e.prof);
  VCHECK_EQ(e.mem.load_scalar(out, 4), 1ull);
  VCHECK_EQ(e.mem.load_scalar(out + 4, 4), 0ull);
  VCHECK_EQ(e.mem.load_scalar(out + 8, 4), 1ull);
}

VTEST(f16_conversion_roundtrip) {
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .f32 %f<4>;
    .reg .b16 %rs<3>;
    .reg .b64 %rd<3>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.f32 %f1, 0f40490FDB;          // 3.14159
    cvt.rn.f16.f32 %rs1, %f1;
    cvt.f32.f16 %f2, %rs1;            // back to f32, now half-rounded
    st.global.f32 [%rd2], %f2;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(4);
  exec::launch(m.entries[0], LaunchConfig{}, {arg_u64(out)}, e.mem, e.prof);
  float got = as_f32(e.mem.load_scalar(out, 4));
  // f16 has ~3 decimal digits: 3.14159 -> 3.140625 exactly.
  VCHECK_EQ(got, 3.140625f);
}

VTEST(f16x2_packed_arithmetic) {
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b16 %rs<5>;
    .reg .f32 %f<4>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<3>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.f32 %f1, 0f40000000;          // 2.0
    cvt.rn.f16.f32 %rs1, %f1;
    mov.f32 %f2, 0f40400000;          // 3.0
    cvt.rn.f16.f32 %rs2, %f2;
    mov.b32 %r1, {%rs1, %rs2};        // packed (2.0, 3.0)
    mov.b32 %r2, {%rs2, %rs1};        // packed (3.0, 2.0)
    mul.rn.f16x2 %r3, %r1, %r2;       // -> (6.0, 6.0)
    st.global.u32 [%rd2], %r3;
    add.rn.f16x2 %r4, %r1, %r2;       // -> (5.0, 5.0)
    st.global.u32 [%rd2+4], %r4;
    neg.f16x2 %r5, %r1;               // -> (-2.0, -3.0)
    st.global.u32 [%rd2+8], %r5;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(12);
  exec::launch(m.entries[0], LaunchConfig{}, {arg_u64(out)}, e.mem, e.prof);
  auto half = [&](uint64_t packed, int h) { return (packed >> (16 * h)) & 0xFFFF; };
  uint64_t mul = e.mem.load_scalar(out, 4);
  VCHECK_EQ(half(mul, 0), 0x4600ull);  // 6.0 in binary16
  VCHECK_EQ(half(mul, 1), 0x4600ull);
  uint64_t add = e.mem.load_scalar(out + 4, 4);
  VCHECK_EQ(half(add, 0), 0x4500ull);  // 5.0
  VCHECK_EQ(half(add, 1), 0x4500ull);
  uint64_t neg = e.mem.load_scalar(out + 8, 4);
  VCHECK_EQ(half(neg, 0), 0xC000ull);  // -2.0
  VCHECK_EQ(half(neg, 1), 0xC200ull);  // -3.0
}

// mma.sp (2:4 structured sparsity) in its f16 m16n8k32 and m16n8k16 forms
// with both sparsity selectors, and bf16 m16n8k32, against a table recorded on
// a real RTX 3060 (sm_86) running these instructions on the same inputs. The
// inputs are small integers, so every product and sum is exact and the table
// pins the operand layout and the metadata: which lane's bits and which
// nibble place each pair of stored A values, which the ISA's figures give and
// the hardware settles.
VTEST(mma_sp_matches_hardware) {
  const char* kPtx = R"(
.version 8.3
.target sm_86
.address_size 64
.visible .entry k(.param .u64 pa, .param .u64 pab, .param .u64 pb, .param .u64 pbb,
                  .param .u64 pe, .param .u64 pd)
{
  .reg .b32 %r<32>;
  .reg .f32 %f<24>;
  .reg .b64 %rd<16>;
  ld.param.u64 %rd1, [pa];
  ld.param.u64 %rd2, [pab];
  ld.param.u64 %rd3, [pb];
  ld.param.u64 %rd4, [pbb];
  ld.param.u64 %rd5, [pe];
  ld.param.u64 %rd6, [pd];
  mov.u32 %r1, %tid.x;
  mul.wide.u32 %rd7, %r1, 16;
  add.u64 %rd8, %rd1, %rd7;
  ld.global.v4.u32 {%r2, %r3, %r4, %r5}, [%rd8];
  add.u64 %rd8, %rd2, %rd7;
  ld.global.v4.u32 {%r6, %r7, %r8, %r9}, [%rd8];
  add.u64 %rd8, %rd3, %rd7;
  ld.global.v4.u32 {%r10, %r11, %r12, %r13}, [%rd8];
  add.u64 %rd8, %rd4, %rd7;
  ld.global.v4.u32 {%r14, %r15, %r16, %r17}, [%rd8];
  mul.wide.u32 %rd9, %r1, 4;
  add.u64 %rd10, %rd5, %rd9;
  ld.global.u32 %r18, [%rd10];
  mov.f32 %f0, 0f00000000;
  mma.sp::ordered_metadata.sync.aligned.m16n8k32.row.col.f32.f16.f16.f32 {%f1, %f2, %f3, %f4}, {%r2, %r3, %r4, %r5}, {%r10, %r11, %r12, %r13}, {%f0, %f0, %f0, %f0}, %r18, 0x0;
  mma.sp::ordered_metadata.sync.aligned.m16n8k32.row.col.f32.f16.f16.f32 {%f5, %f6, %f7, %f8}, {%r2, %r3, %r4, %r5}, {%r10, %r11, %r12, %r13}, {%f0, %f0, %f0, %f0}, %r18, 0x1;
  mma.sp::ordered_metadata.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f9, %f10, %f11, %f12}, {%r2, %r3}, {%r10, %r11}, {%f0, %f0, %f0, %f0}, %r18, 0x0;
  mma.sp::ordered_metadata.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f13, %f14, %f15, %f16}, {%r2, %r3}, {%r10, %r11}, {%f0, %f0, %f0, %f0}, %r18, 0x1;
  mma.sp::ordered_metadata.sync.aligned.m16n8k32.row.col.f32.bf16.bf16.f32 {%f17, %f18, %f19, %f20}, {%r6, %r7, %r8, %r9}, {%r14, %r15, %r16, %r17}, {%f0, %f0, %f0, %f0}, %r18, 0x0;
  mul.wide.u32 %rd11, %r1, 80;
  add.u64 %rd12, %rd6, %rd11;
  st.global.v4.f32 [%rd12], {%f1, %f2, %f3, %f4};
  st.global.v4.f32 [%rd12+16], {%f5, %f6, %f7, %f8};
  st.global.v4.f32 [%rd12+32], {%f9, %f10, %f11, %f12};
  st.global.v4.f32 [%rd12+48], {%f13, %f14, %f15, %f16};
  st.global.v4.f32 [%rd12+64], {%f17, %f18, %f19, %f20};
  ret;
}
)";
  // Small integers as f16 and bf16 bits, through their exact f32 form.
  auto f16_of = [](int v) -> uint32_t {
    if (v == 0) return 0;
    const float f = static_cast<float>(v);
    uint32_t b;
    std::memcpy(&b, &f, 4);
    return ((b >> 16) & 0x8000u) | ((((b >> 23) & 0xFF) - 127 + 15) << 10) | ((b >> 13) & 0x3FF);
  };
  auto bf16_of = [](int v) -> uint32_t {
    const float f = static_cast<float>(v);
    uint32_t b;
    std::memcpy(&b, &f, 4);
    return b >> 16;
  };
  std::vector<uint32_t> a(128), ab(128), b(128), bb(128), e(32);
  for (int i = 0; i < 128; ++i) {
    const int x0 = (i * 7 + 3) % 9 - 4, x1 = (i * 5 + 1) % 7 - 3;
    const int y0 = (i * 3 + 2) % 5 - 2, y1 = (i * 11 + 4) % 7 - 3;
    a[i] = f16_of(x0) | f16_of(x1) << 16;
    ab[i] = bf16_of(x0) | bf16_of(x1) << 16;
    b[i] = f16_of(y0) | f16_of(y1) << 16;
    bb[i] = bf16_of(y0) | bf16_of(y1) << 16;
  }
  // Each nibble names the two positions of a 4-wide chunk its pair came from.
  const uint8_t pairs[6] = {0x4, 0x8, 0xC, 0x9, 0xD, 0xE};
  for (int l = 0; l < 32; ++l)
    for (int n = 0; n < 8; ++n) e[l] |= uint32_t{pairs[(l * 5 + n * 3) % 6]} << (4 * n);
  const int want[32][20] = {
    {-18, 20, 9, -13, -4, 39, 30, -30, -11, 9, 9, 10, -10, 0, 5, -8, -18, 20, 9, -13},
    {-36, 13, 10, 2, -19, 3, -17, -4, -20, 4, 11, -9, 1, 2, 5, 8, -36, 13, 10, 2},
    {11, -6, -5, 18, -18, 3, 11, 9, 14, 4, -18, -2, 3, 4, -10, -7, 11, -6, -5, 18},
    {25, -24, -18, 12, 11, -19, -2, 25, 3, -12, 6, 7, 0, -13, 1, 14, 25, -24, -18, 12},
    {37, -23, -21, 5, 10, -9, 0, 21, 24, -20, -20, -1, 2, -17, -13, 9, 37, -23, -21, 5},
    {23, -27, -16, -19, 38, -13, -21, -15, 13, -9, -9, -17, 15, 1, -22, -5, 23, -27, -16, -19},
    {-9, 22, 15, 3, -2, 9, 1, -8, -4, 14, 20, 7, 12, 18, 6, 8, -9, 22, 15, 3},
    {-24, 36, 29, -13, -38, 9, 27, -1, -23, 24, 19, -10, -29, -4, 16, -8, -24, 36, 29, -13},
    {0, 13, 16, -29, -17, 20, 19, -16, -6, 4, 9, -21, -9, -10, 1, -16, 0, 13, 16, -29},
    {3, -7, -13, 13, 20, 37, -14, 4, 8, 16, -12, 15, -3, 5, -11, 20, 3, -7, -13, 13},
    {-15, 16, -4, 4, -13, -31, 4, 12, -9, 0, -1, 3, 14, 8, 3, 6, -15, 16, -4, 4},
    {-13, -2, 1, 24, -15, -22, 5, 14, -11, -7, 1, 10, -14, 0, -4, -6, -13, -2, 1, 24},
    {-20, -17, -5, 11, -28, -2, -23, 17, -16, -18, -13, 10, 2, 1, -7, 0, -20, -17, -5, 11},
    {14, 11, -29, -2, 13, 5, 7, 19, 8, 21, -23, 4, 5, -21, -2, 1, 14, 11, -29, -2},
    {4, 2, 14, 10, 20, -8, -5, 1, 9, -3, 17, 5, 19, -7, 4, 7, 4, 2, 14, 10},
    {-2, -20, 12, -14, -10, -9, -1, -39, -12, -14, 0, -12, -8, 17, 0, -16, -2, -20, 12, -14},
    {-17, 14, 28, -16, 9, -13, 23, 0, 9, 1, 13, -11, 12, 7, 18, -7, -17, 14, 28, -16},
    {-2, 16, 8, -29, 10, 2, 36, -19, -6, 7, -3, -10, -3, 7, 12, -8, -2, 16, 8, -29},
    {14, -8, 12, 9, -5, 18, -17, -20, -11, -3, 15, 3, -17, -2, -3, -8, 14, -8, 12, 9},
    {-5, -21, -14, 24, -18, 12, -15, 28, 10, 3, -14, 8, 7, -3, -5, 14, -5, -21, -14, 24},
    {-20, 11, -1, 36, -21, 5, -8, 18, -7, 11, -6, 7, 9, 20, -9, -7, -20, 11, -1, 36},
    {-6, -1, -7, 0, -16, -19, 14, 17, -13, -14, 9, 13, -15, -6, -2, 2, -6, -1, -7, 0},
    {17, 9, -29, 14, 15, 3, -37, -8, 18, 14, -9, 3, -10, 6, 14, 11, 17, 9, -29, 14},
    {5, -33, 2, -13, 29, -13, 4, -7, 4, -20, -12, -10, 10, -4, -15, -3, 5, -33, 2, -13},
    {7, 7, -7, -26, 16, -29, -11, 12, 12, 7, 0, -26, 2, -5, 5, 19, 7, 7, -7, -26},
    {14, 5, 21, -4, -13, 13, 12, -6, 9, -5, 14, 3, 7, 4, -7, -13, 14, 5, 21, -4},
    {-20, -10, 7, 18, -4, 4, 6, -37, -20, -5, 12, 16, -6, -9, 2, -4, -20, -10, 7, 18},
    {-3, 11, -15, -10, 1, 24, 14, 7, 11, 6, -24, -5, -2, 17, 10, 5, -3, 11, -15, -10},
    {-19, 16, -8, -6, -5, 11, -5, -4, -18, 9, 7, 1, -10, -3, 10, 8, -19, 16, -8, -6},
    {-10, -1, 1, 32, -29, -2, -10, 5, 2, 0, -4, 6, -12, -15, -6, 7, -10, -1, 1, 32},
    {-2, -7, 8, -3, 14, 10, 16, 7, 3, -4, -10, -5, 18, 5, -14, -1, -2, -7, 8, -3},
    {21, -19, -22, -15, 12, -14, -13, -5, 9, -12, 10, 5, 5, 3, 4, -3, 21, -19, -22, -15},
  };
  auto m = ptx::parse(kPtx);
  MemoryManager mem{1 << 20};
  auto upload = [&](const std::vector<uint32_t>& v) {
    const uint64_t at = mem.alloc(v.size() * 4);
    mem.write(at, v.data(), v.size() * 4);
    return at;
  };
  const uint64_t pa = upload(a), pab = upload(ab), pb = upload(b), pbb = upload(bb), pe = upload(e);
  const uint64_t pd = mem.alloc(32 * 20 * 4);
  DeviceProfile prof = load_gpu("nvidia/a10");
  LaunchConfig cfg;
  cfg.block = {32, 1, 1};
  auto arg = [](uint64_t v) {
    std::vector<uint8_t> x(8);
    std::memcpy(x.data(), &v, 8);
    return x;
  };
  exec::launch(m.entries[0], cfg, {arg(pa), arg(pab), arg(pb), arg(pbb), arg(pe), arg(pd)}, mem, prof);
  std::vector<float> d(32 * 20);
  mem.read(pd, d.data(), d.size() * 4);
  for (int l = 0; l < 32; ++l)
    for (int j = 0; j < 20; ++j) VCHECK_EQ(d[l * 20 + j], static_cast<float>(want[l][j]));
}

// The mma.sp and cvt.pack forms that are not implemented are refused by name
// at parse time, never run as something else.
VTEST(sparse_mma_and_cvt_pack_refuse_what_they_do_not_implement) {
  auto parse_one = [](const std::string& body) {
    const std::string ptx = std::string(R"(
.version 8.3
.target sm_86
.address_size 64
.visible .entry k()
{
  .reg .b32 %r<20>;
  .reg .f32 %f<8>;
)") + body + "\n  ret;\n}\n";
    return VCAPTURE(Error, ptx::parse(ptx));
  };
  VCHECK_CONTAINS(parse_one("mma.sync.aligned.m16n8k32.row.col.kind::f8f6f4.f32.e2m1.e2m1.f32 "
                            "{%f0,%f1,%f2,%f3}, {%r4,%r5,%r6,%r7}, {%r8,%r9}, "
                            "{%f4,%f5,%f6,%f7};").message(),
                  "requires an sm_120a");
  VCHECK_CONTAINS(parse_one("mma.sp::ordered_metadata.sync.aligned.m16n8k64.row.col.s32.s8.s8.s32 "
                            "{%r0,%r1,%r2,%r3}, {%r4,%r5,%r6,%r7}, {%r8,%r9,%r10,%r11}, "
                            "{%r12,%r13,%r14,%r15}, %r16, 0x1;").message(),
                  "selector");
  VCHECK_CONTAINS(parse_one("mma.sync.aligned.m16n8k16.row.col.f32.tf32.tf32.f32 "
                            "{%f0,%f1,%f2,%f3}, {%r4,%r5,%r6,%r7}, {%r8,%r9}, "
                            "{%f4,%f5,%f6,%f7};").message(),
                  "not a form the ISA defines");
  VCHECK_CONTAINS(parse_one("mma.sp::ordered_metadata.sync.aligned.m16n8k32.row.col.f32.f16.f16.f32 "
                            "{%f0,%f1,%f2,%f3}, {%r4,%r5,%r6,%r7}, {%r8,%r9,%r10,%r11}, "
                            "{%f4,%f5,%f6,%f7}, %r16, 0x2;").message(),
                  "selector");
  VCHECK_CONTAINS(parse_one("cvt.pack.sat.s8.s32 %r0, %r1, %r2;").message(), "cvt.pack");
  VCHECK_CONTAINS(parse_one("cvt.pack.sat.s16.s32.b32 %r0, %r1, %r2, %r3;").message(), "cvt.pack");
  VCHECK_CONTAINS(parse_one("cvt.pack.sat.u32.s32.b32 %r0, %r1, %r2, %r3;").message(), "cvt.pack");
}

VTEST(wmma_m16n16k16_matmul) {
  // Fill A with 2.0 and B with 3.0 (every element), C with 0. Then every
  // element of D must be sum over k=0..15 of 2*3 = 96. This is the shape
  // real tensor-core kernels use when hand-filling fragments.
  std::string ptx = std::string(kHeader) + R"(
.visible .entry mma(.param .u64 out)
{
    .reg .b16 %rs<4>;
    .reg .f32 %f<40>;
    .reg .b32 %r<12>;
    .reg .b64 %rd<6>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.f32 %f1, 0f40000000;          // 2.0
    cvt.rn.f16.f32 %rs1, %f1;
    mov.b32 %r1, {%rs1, %rs1};        // A fragment word
    mov.f32 %f2, 0f40400000;          // 3.0
    cvt.rn.f16.f32 %rs2, %f2;
    mov.b32 %r2, {%rs2, %rs2};        // B fragment word
    mov.f32 %f3, 0f00000000;          // C = 0
    wmma.mma.sync.aligned.row.col.m16n16k16.f32.f32
        {%f10, %f11, %f12, %f13, %f14, %f15, %f16, %f17},
        {%r1, %r1, %r1, %r1, %r1, %r1, %r1, %r1},
        {%r2, %r2, %r2, %r2, %r2, %r2, %r2, %r2},
        {%f3, %f3, %f3, %f3, %f3, %f3, %f3, %f3};
    mov.u32 %r5, %laneid;
    mul.wide.u32 %rd3, %r5, 4;
    add.s64 %rd4, %rd2, %rd3;
    st.global.f32 [%rd4], %f10;       // each lane stores its first D element
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(32 * 4);
  LaunchConfig cfg;
  cfg.block = {32, 1, 1};
  exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  for (uint32_t l = 0; l < 32; ++l)
    VCHECK_EQ(as_f32(e.mem.load_scalar(out + l * 4, 4)), 96.0f);  // 16 * 2 * 3
}

// tiny-cuda-nn's fused backward pass loads the "forward activations" fragment of its last layer from a null pointer and reads nothing of
// it (that layer has no activation function): ptxas removes the load as dead code, so on a card the address is never touched. Run as
// written, the PTX engine read address 0 and stopped the program (an invalid-pointer error). A wmma.load whose registers nothing reads
// is a nop; one whose registers are read still faults on a bad address.
static std::string wmma_load_null_ptx(bool use_result) {
  return std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<24>;
    .reg .f32 %f<10>;
    .reg .b64 %rd<8>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u64 %rd5, 0;                  // a null base
    mov.u32 %r20, 16;
    wmma.load.a.sync.aligned.row.m16n16k16.f16 {%r1, %r2, %r3, %r4, %r5, %r6, %r7, %r8}, [%rd5], %r20;
    mov.u32 %r10, 7;
)" + (use_result ? "    add.u32 %r10, %r10, %r1;\n" : "") + R"(
    mov.u32 %r11, %laneid;
    mul.wide.u32 %rd3, %r11, 4;
    add.s64 %rd4, %rd2, %rd3;
    st.global.u32 [%rd4], %r10;
    ret;
}
)";
}
VTEST(a_wmma_load_nothing_reads_is_dead_code_and_never_touches_its_address) {
  Env e;
  auto m = ptx::parse(wmma_load_null_ptx(false));
  uint64_t out = e.mem.alloc(32 * 4);
  LaunchConfig cfg;
  cfg.block = {32, 1, 1};
  exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  for (uint32_t l = 0; l < 32; ++l) VCHECK_EQ(e.mem.load_scalar(out + l * 4, 4), uint64_t{7});
}
VTEST(a_wmma_load_whose_registers_are_read_still_faults_on_a_bad_address) {
  Env e;
  auto m = ptx::parse(wmma_load_null_ptx(true));
  uint64_t out = e.mem.alloc(32 * 4);
  LaunchConfig cfg;
  cfg.block = {32, 1, 1};
  auto err = VCAPTURE(Error, exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof));
  VCHECK_CONTAINS(err.what(), "read at 0x0");
}

VTEST(wmma_accumulator_is_added) {
  // Same as above but with a non-zero C: D = A*B + C = 96 + 10 = 106.
  std::string ptx = std::string(kHeader) + R"(
.visible .entry mma(.param .u64 out)
{
    .reg .b16 %rs<4>;
    .reg .f32 %f<40>;
    .reg .b32 %r<12>;
    .reg .b64 %rd<6>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.f32 %f1, 0f40000000;
    cvt.rn.f16.f32 %rs1, %f1;
    mov.b32 %r1, {%rs1, %rs1};
    mov.f32 %f2, 0f40400000;
    cvt.rn.f16.f32 %rs2, %f2;
    mov.b32 %r2, {%rs2, %rs2};
    mov.f32 %f3, 0f41200000;          // 10.0
    wmma.mma.sync.aligned.row.col.m16n16k16.f32.f32
        {%f10, %f11, %f12, %f13, %f14, %f15, %f16, %f17},
        {%r1, %r1, %r1, %r1, %r1, %r1, %r1, %r1},
        {%r2, %r2, %r2, %r2, %r2, %r2, %r2, %r2},
        {%f3, %f3, %f3, %f3, %f3, %f3, %f3, %f3};
    mov.u32 %r5, %laneid;
    mul.wide.u32 %rd3, %r5, 4;
    add.s64 %rd4, %rd2, %rd3;
    st.global.f32 [%rd4], %f17;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(32 * 4);
  LaunchConfig cfg;
  cfg.block = {32, 1, 1};
  exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  for (uint32_t l = 0; l < 32; ++l)
    VCHECK_EQ(as_f32(e.mem.load_scalar(out + l * 4, 4)), 106.0f);
}

// ---- The tensor-core sum of every NVIDIA profile, pinned -------------------------------------------------------------------------
//
// The model comes from the profile (numerics.tensor_sum, numerics.tensor_sum_published). Until the profiles carried it, it came from
// a table keyed on the compute capability; legacy_device_sum_model and legacy_published_sum_model below are that table, kept here word
// for word, and kTensorSumPins is what it gave each of the 38 profiles that existed then (nvidia/v100, 2026-12-08, is a 39th with a pin of its own). Moving the property into the profiles changed no result:
// tc_model_devices holds every profile to its pin and to the old table, in each VGPU_TC_EXACT mode. (A pin changes only with a card
// run that says so: docs/matrix-numerics.md.)
namespace {
using vgpu::exec::tc86::SumModel;
SumModel legacy_device_sum_model(int cc_major, int cc_minor) {
  if ((cc_major == 7 && cc_minor == 5) || (cc_major == 8 && (cc_minor == 0 || cc_minor == 6 || cc_minor == 9))) return SumModel::Ampere;
  if (cc_major == 9 && cc_minor == 0) return SumModel::Hopper;
  return SumModel::Sequential;
}
SumModel legacy_published_sum_model(int cc_major, int cc_minor) {
  return (cc_major == 10 || cc_major == 12) && cc_minor == 0 ? SumModel::Hopper : SumModel::Sequential;
}
// (The old sum_model: the switch, then the device.)
SumModel legacy_sum_model(int mode, int cc_major, int cc_minor) {
  using namespace vgpu::exec::tc86;
  if (mode == kModeOff) return SumModel::Sequential;
  const SumModel m = legacy_device_sum_model(cc_major, cc_minor);
  if (m != SumModel::Sequential) return m;
  return mode == kModeForce ? SumModel::Ampere : mode == kModePublished ? legacy_published_sum_model(cc_major, cc_minor) : m;
}
// RE-RECORDED PINS (2026-11-16): nvidia/b200 and nvidia/gb200 (compute capability 10.0) went from {Sequential, published Hopper} to
// {Hopper, nothing published}. Reason: the 20,000 test vectors Khattak and Mikaitis recorded on a B200 are reproduced bit for bit by the
// Hopper rule (0 mismatches) and not by the sequential sum (8,020 mismatches); docs/numerics/tcpapers.md. The class is `inferred`: data
// recorded by others, not a card run by us. No other pin moved. The two names below are the only places the pin may differ from the old
// compute-capability table (legacy_device_sum_model), and legacy_sum_model is held to that in every mode.
// RE-RECORDED PINS (2026-11-17): the five compute capability 12.0 profiles (rtx5090, rtx-pro-4500, rtx-pro-6000, rtx-pro-6000-server,
// rtx-pro-6000-max-q) went from {Sequential, published Hopper} to {Hopper, nothing published}. Reason: a card of ours, an RTX PRO 6000
// Blackwell Server Edition, was run (driver 595.112.07, nvcc 13.0 and 13.2): both probes print the H100's lines, FTTN and all six corners
// are the Hopper rule's, and a dump of 8,388,608 wmma results is reproduced by it bit for bit (tools/fttn/tc_dump_check.cpp). The class is
// `measured` on rtx-pro-6000-server (this model's card) and `inferred` on the other four. No other pin moved.
bool is_b200_class(const std::string& id) { return id == "nvidia/b200" || id == "nvidia/gb200"; }
bool is_sm120_class(const std::string& id) {
  return id == "nvidia/rtx5090" || id == "nvidia/rtx-pro-4500" || id == "nvidia/rtx-pro-6000" || id == "nvidia/rtx-pro-6000-server" ||
         id == "nvidia/rtx-pro-6000-max-q";
}
bool is_hopper_blackwell(const std::string& id) { return is_b200_class(id) || is_sm120_class(id); }
// RE-RECORDED PINS (2026-12-08): nvidia/v100 (compute capability 7.0) went from no profile (the old table gave 7.0 the sequential sum) to {Volta, nothing
// published}. Reason: a Tesla V100-SXM2-32GB was run on 2026-12-07 and 4,194,304 of 4,194,304 wmma f16 results are chunks of 4 cut at 2^(top - 24)
// (nvidia/tests/data/card/v100/dump/fit-volta.txt). The class is `measured` (this model's card). No other pin moved.
bool is_volta(const std::string& id) { return id == "nvidia/v100"; }
SumModel expected_by_old_table(const std::string& id, int mode, int cc_major, int cc_minor) {
  if (is_volta(id)) return mode == vgpu::exec::tc86::kModeOff ? SumModel::Sequential : SumModel::Volta;   // the deliberate departure of 7.0
  if (is_hopper_blackwell(id)) return mode == vgpu::exec::tc86::kModeOff ? SumModel::Sequential : SumModel::Hopper;   // the deliberate departures
  return legacy_sum_model(mode, cc_major, cc_minor);
}
struct TensorSumPin {
  const char* gpu;
  SumModel model;       // in force by default
  SumModel published;   // with VGPU_TC_EXACT=published, where the device has none of its own (Sequential: nothing published)
};
constexpr SumModel kSeq = SumModel::Sequential, kAmp = SumModel::Ampere, kHop = SumModel::Hopper, kVol = SumModel::Volta;
constexpr TensorSumPin kTensorSumPins[] = {
    {"nvidia/v100", kVol, kSeq},                                                                                              // 7.0: Volta since 2026-12-08, see below
    {"nvidia/t4", kAmp, kSeq},           {"nvidia/rtx2080ti", kAmp, kSeq},                                                    // 7.5
    {"nvidia/a100", kAmp, kSeq},         {"nvidia/a100-80gb-pcie", kAmp, kSeq}, {"nvidia/a100-sxm4-40gb", kAmp, kSeq},        // 8.0
    {"nvidia/a30", kAmp, kSeq},
    {"nvidia/rtx3060", kAmp, kSeq},      {"nvidia/rtx3070", kAmp, kSeq},        {"nvidia/rtx3080ti", kAmp, kSeq},             // 8.6
    {"nvidia/rtx3090", kAmp, kSeq},      {"nvidia/a10", kAmp, kSeq},            {"nvidia/a10g", kAmp, kSeq},
    {"nvidia/a40", kAmp, kSeq},          {"nvidia/rtx-a5000", kAmp, kSeq},      {"nvidia/rtx-a6000", kAmp, kSeq},
    {"nvidia/l4", kAmp, kSeq},           {"nvidia/l40", kAmp, kSeq},            {"nvidia/l40s", kAmp, kSeq},                  // 8.9
    {"nvidia/rtx4080", kAmp, kSeq},      {"nvidia/rtx4090", kAmp, kSeq},        {"nvidia/rtx6000-ada", kAmp, kSeq},
    {"nvidia/h100", kHop, kSeq},         {"nvidia/h100-pcie", kHop, kSeq},      {"nvidia/h100-nvl", kHop, kSeq},              // 9.0
    {"nvidia/h200", kHop, kSeq},         {"nvidia/h200-nvl", kHop, kSeq},       {"nvidia/gh200-480gb", kHop, kSeq},
    {"nvidia/b200", kHop, kSeq},         {"nvidia/gb200", kHop, kSeq},                                                        // 10.0: Hopper by default since 2026-11-16, see below
    {"nvidia/b300", kSeq, kSeq},         {"nvidia/vr200", kSeq, kSeq},          {"nvidia/thor", kSeq, kSeq},                  // 10.3, 10.7, 11.0
    {"nvidia/rtx5090", kHop, kSeq},      {"nvidia/rtx-pro-4500", kHop, kSeq},   {"nvidia/rtx-pro-6000", kHop, kSeq},          // 12.0: Hopper by default since 2026-11-17, see below
    {"nvidia/rtx-pro-6000-server", kHop, kSeq}, {"nvidia/rtx-pro-6000-max-q", kHop, kSeq},
    {"nvidia/gb10", kSeq, kSeq}};                                                                                             // 12.1
}  // namespace

// VGPU_TC_EXACT=0 returns the tensor cores' sums to the earlier sequential f32 one, and changes nothing else: the f16 wmma of random
// operands with spread exponents (so that the chunked, truncating sum of a Turing, Ampere or Ada tensor core and the sequential one
// differ) prints different words in the two modes on the profiles whose cards sum that way (compute capability 7.5, 8.0, 8.6, 8.9;
// 9.0 by an H100's numbers: the profile's numerics.tensor_sum, tc86::device_sum_model), and the same words on every other profile; and an f32 loop is the same in both.
// VGPU_TC_EXACT=force puts the RTX 3060's sum on the profiles without a model of their own (a b300 profile since 2026-11-16: b200 and gb200 have the Hopper rule).
VTEST(tc_exact_switch_changes_only_sm86_tensor_sums) {
  const std::string ptx = std::string(kHeader) + R"(
.visible .entry mma(.param .u64 out)
{
    .reg .f32 %f<40>;
    .reg .b32 %r<24>;
    .reg .b64 %rd<6>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r5, %laneid;
    mad.lo.u32 %r6, %r5, 0x9E3779B1, 12345;
    mad.lo.u32 %r7, %r6, 0x85EBCA6B, 777;
    xor.b32 %r8, %r7, %r6;
    shr.u32 %r9, %r8, 3;
    and.b32 %r10, %r8, 0x83FF83FF;
    and.b32 %r11, %r9, 0x1C001C00;
    or.b32 %r10, %r10, %r11;
    or.b32 %r1, %r10, 0x20002000;          // A: random signs and mantissas, exponents 8 to 15
    mad.lo.u32 %r12, %r7, 0xC2B2AE35, 99;
    shr.u32 %r13, %r12, 5;
    and.b32 %r14, %r12, 0x83FF83FF;
    and.b32 %r15, %r13, 0x1C001C00;
    or.b32 %r14, %r14, %r15;
    or.b32 %r2, %r14, 0x20002000;          // B
    mov.f32 %f3, 0f3F800000;               // C = 1.0
    wmma.mma.sync.aligned.row.col.m16n16k16.f32.f32
        {%f10, %f11, %f12, %f13, %f14, %f15, %f16, %f17},
        {%r1, %r2, %r1, %r2, %r1, %r2, %r1, %r2},
        {%r2, %r1, %r2, %r1, %r2, %r1, %r2, %r1},
        {%f3, %f3, %f3, %f3, %f3, %f3, %f3, %f3};
    // A plain f32 sum in the same kernel, which the switch must not touch.
    cvt.rn.f32.u32 %f20, %r8;
    cvt.rn.f32.u32 %f21, %r12;
    fma.rn.f32 %f22, %f20, %f21, %f10;
    add.f32 %f23, %f22, %f20;
    mul.wide.u32 %rd3, %r5, 36;
    add.s64 %rd4, %rd2, %rd3;
    st.global.f32 [%rd4], %f10;
    st.global.f32 [%rd4+4], %f11;
    st.global.f32 [%rd4+8], %f12;
    st.global.f32 [%rd4+12], %f13;
    st.global.f32 [%rd4+16], %f14;
    st.global.f32 [%rd4+20], %f15;
    st.global.f32 [%rd4+24], %f16;
    st.global.f32 [%rd4+28], %f17;
    st.global.f32 [%rd4+32], %f23;
    ret;
}
)";
  const auto m = ptx::parse(ptx);
  const auto run_mode = [&](const char* gpu, const char* mode, bool plain_only) {
    if (mode) setenv("VGPU_TC_EXACT", mode, 1); else unsetenv("VGPU_TC_EXACT");
    MemoryManager mem{1 << 20};
    DeviceProfile prof = load_gpu(gpu);
    const uint64_t out = mem.alloc(32 * 36);
    LaunchConfig cfg;
    cfg.block = {32, 1, 1};
    exec::launch(m.entries[0], cfg, {arg_u64(out)}, mem, prof);
    std::vector<uint32_t> words;
    for (uint32_t l = 0; l < 32; ++l)
      for (uint32_t k = plain_only ? 8 : 0; k < (plain_only ? 9u : 8u); ++k) words.push_back(static_cast<uint32_t>(mem.load_scalar(out + l * 36 + k * 4, 4)));
    unsetenv("VGPU_TC_EXACT");
    return words;
  };
  const auto run = [&](const char* gpu, bool exact, bool plain_only) { return run_mode(gpu, exact ? nullptr : "0", plain_only); };
  const auto card = run("nvidia/rtx3060", true, false), sequential = run("nvidia/rtx3060", false, false), hopper = run("nvidia/h100", true, false),
             volta = run("nvidia/v100", true, false);
  VCHECK(card != sequential);
  VCHECK(hopper != sequential);
  VCHECK(hopper != card);
  VCHECK(volta != sequential);   // (this program's operands spread exponents widely, so chunks of 4 cut at 2^(top-24) differ from the three others)
  VCHECK(volta != card);
  // Every NVIDIA profile, by its pin (kTensorSumPins: 7.5, 8.0, 8.6 and 8.9 Ampere; 9.0 Hopper; the rest sequential, 10.0 and 12.0 with a published model).
  for (const TensorSumPin& c : kTensorSumPins) {
    const auto on = run(c.gpu, true, false), off = run(c.gpu, false, false), forced = run_mode(c.gpu, "force", false);
    VCHECK(off == sequential);   // off, every profile prints the sequential sum
    // By default each profile sums as its cards do; forced, a profile without a measured model takes the RTX 3060's.
    VCHECK(on == (c.model == SumModel::Ampere ? card : c.model == SumModel::Hopper ? hopper : c.model == SumModel::Volta ? volta : sequential));
    VCHECK(forced == (c.model == SumModel::Hopper ? hopper : c.model == SumModel::Volta ? volta : card));
    // `published`: no profile has a published model left to opt in to (b200 and gb200 since 2026-11-16, the compute capability 12.0 profiles
    // since 2026-11-17: their Hopper rule is in force by default), so the mode moves nothing.
    VCHECK(c.published == SumModel::Sequential);
    VCHECK(run_mode(c.gpu, "published", false) == on);
    VCHECK(run(c.gpu, true, true) == run(c.gpu, false, true));   // and no other arithmetic moves
    VCHECK(run_mode(c.gpu, "force", true) == run(c.gpu, false, true));
  }
  // A profile is asked, not its compute capability: the same h100 profile with another model in its numerics sums by that model.
  {
    const auto run_profile = [&](DeviceProfile prof) {
      MemoryManager mem{1 << 20};
      const uint64_t out = mem.alloc(32 * 36);
      LaunchConfig cfg;
      cfg.block = {32, 1, 1};
      exec::launch(m.entries[0], cfg, {arg_u64(out)}, mem, prof);
      std::vector<uint32_t> words;
      for (uint32_t l = 0; l < 32; ++l)
        for (uint32_t k = 0; k < 8u; ++k) words.push_back(static_cast<uint32_t>(mem.load_scalar(out + l * 36 + k * 4, 4)));
      return words;
    };
    DeviceProfile prof = load_gpu("nvidia/h100");
    VCHECK(run_profile(prof) == hopper);
    prof.numerics.tensor_sum = SumModel::Ampere;
    VCHECK(run_profile(prof) == card);
    prof.numerics.tensor_sum = SumModel::Sequential;
    VCHECK(run_profile(prof) == sequential);
    prof = load_gpu("nvidia/rtx3060");
    prof.numerics.tensor_sum = SumModel::Hopper;
    VCHECK(run_profile(prof) == hopper);
  }
}

// The Blackwell profiles by default (2026-11-16, 2026-11-17). b200 and gb200 (sm_100) sum by the Hopper rule, `measured` on a B200 (b200) and `inferred` (gb200) from the 20,000 vectors
// recorded on a B200 (docs/numerics/tcpapers.md); the compute capability 12.0 profiles sum by it too, `measured` on rtx-pro-6000-server (an
// RTX PRO 6000 Blackwell Server Edition was run, test below) and `inferred` on the other four; b300, vr200, thor and gb10 keep the
// sequential sum, `unknown`, because nothing covers them. VGPU_TC_EXACT=0 is the opt-out that gives the earlier sequential sum back everywhere.
// MUTATION: set b200.yaml back to `tensor_sum: sequential` (and drop the chunk keys) and this test fails at the first VCHECK.
VTEST(blackwell_b200_gb200_default_to_the_hopper_rule_and_the_rest_do_not) {
  using namespace vgpu::exec::tc86;
  refresh_exact(nullptr);
  for (const char* gpu : {"nvidia/b200", "nvidia/gb200"}) {
    const DeviceProfile p = load_gpu(gpu);
    if (p.numerics.tensor_sum != vgpu::TensorSum::Hopper) throw vtest::Failure(std::string(gpu) + ": numerics.tensor_sum is not hopper");
    VCHECK(p.numerics.tensor_sum_chunk == 16 && p.numerics.tensor_sum_chunk_tf32 == 8 && p.numerics.tensor_sum_grid == 26);
    // b200: measured by us on a RunPod B200 (2026-12-17, profile b200.yaml); gb200: the same rule inferred from the B200's data
    VCHECK(p.provenance_of("numerics.tensor_sum") == (std::string(gpu) == "nvidia/b200" ? vgpu::Provenance::Measured : vgpu::Provenance::Inferred));
    VCHECK(p.numerics.tensor_sum_published == vgpu::TensorSum::Sequential);        // nothing is left to opt in to
    VCHECK(sum_model(p) == SumModel::Hopper && sum_rule(p) == &kHopperRule);
    for (const char* mode : {"published", "force", "1"}) { refresh_exact(mode); VCHECK(sum_model(p) == SumModel::Hopper); }
    refresh_exact("0");   // the way back to the earlier results
    VCHECK(sum_model(p) == SumModel::Sequential && sum_rule(p) == nullptr);
    refresh_exact(nullptr);
  }
  for (const char* gpu : {"nvidia/b300", "nvidia/vr200", "nvidia/thor", "nvidia/gb10"}) {
    const DeviceProfile p = load_gpu(gpu);
    if (p.numerics.tensor_sum != vgpu::TensorSum::Sequential) throw vtest::Failure(std::string(gpu) + ": numerics.tensor_sum is not sequential: nothing covers it");
    VCHECK(p.provenance_of("numerics.tensor_sum") == vgpu::Provenance::Unknown);
    VCHECK(sum_model(p) == SumModel::Sequential);
  }
}

// The compute capability 12.0 profiles (2026-11-17): the Hopper rule by default. An RTX PRO 6000 Blackwell Server Edition (AWS g7e.2xlarge,
// driver 595.112.07, nvcc 13.0.88 and 13.2.51) was run: simd_lane_forms and float_half_forms print the H100's lines (60 of 60, 169 of 169),
// FTTN prints width 16 and the motivating example 191.875, the six corners of the subnormal range are the Hopper rule's, and 8,388,608 wmma
// results are reproduced by it bit for bit (the Ampere rule: 8,366,093). So rtx-pro-6000-server is `measured`; the other four profiles of
// the compute capability are `inferred` from it. VGPU_TC_EXACT=0 is the way back to the earlier sequential sum.
// MUTATION: set rtx-pro-6000-server.yaml back to `tensor_sum: sequential` (and drop the chunk keys) and this test fails at the first check.
VTEST(compute_capability_12_0_blackwell_sums_by_the_hopper_rule_measured_on_the_rtx_pro_6000_server) {
  using namespace vgpu::exec::tc86;
  refresh_exact(nullptr);
  for (const char* gpu : {"nvidia/rtx-pro-6000-server", "nvidia/rtx-pro-6000", "nvidia/rtx-pro-6000-max-q", "nvidia/rtx-pro-4500", "nvidia/rtx5090"}) {
    const DeviceProfile p = load_gpu(gpu);
    VCHECK_EQ(p.cc_major, 12);
    VCHECK_EQ(p.cc_minor, 0);
    if (p.numerics.tensor_sum != vgpu::TensorSum::Hopper) throw vtest::Failure(std::string(gpu) + ": numerics.tensor_sum is not hopper");
    VCHECK(p.numerics.tensor_sum_chunk == 16 && p.numerics.tensor_sum_chunk_tf32 == 8 && p.numerics.tensor_sum_grid == 26);
    VCHECK(p.numerics.tensor_sum_published == vgpu::TensorSum::Sequential);   // nothing is left to opt in to
    const bool card = std::string(gpu) == "nvidia/rtx-pro-6000-server" || std::string(gpu) == "nvidia/rtx5090";   // this model's card was run (the RTX PRO 6000 Server; the RTX 5090 on 2026-12-17, nvidia/tests/data/card/rtx5090/fttn/fit.txt); the others are its compute capability
    VCHECK(p.provenance_of("numerics.tensor_sum") == (card ? vgpu::Provenance::Measured : vgpu::Provenance::Inferred));
    VCHECK(sum_model(p) == SumModel::Hopper && sum_rule(p) == &kHopperRule);
    for (const char* mode : {"published", "force", "1"}) { refresh_exact(mode); VCHECK(sum_model(p) == SumModel::Hopper); }
    refresh_exact("0");
    VCHECK(sum_model(p) == SumModel::Sequential && sum_rule(p) == nullptr);
    refresh_exact(nullptr);
  }
  // What the card was held to: the evidence names the card, the driver, the toolkit and the date, and the files of the probes it printed.
  const std::string ev = load_gpu("nvidia/rtx-pro-6000-server").evidence_of("numerics.tensor_sum");
  VCHECK_CONTAINS(ev, "card: NVIDIA RTX PRO 6000 Blackwell Server Edition (this model)");
  VCHECK_CONTAINS(ev, "driver: 595.112.07");
  VCHECK_CONTAINS(ev, "date: 2026-11-17");
  VCHECK_CONTAINS(ev, "8,388,608");
  // The card's six corners are the Hopper rule's, and R3 tells the two rules apart (the Ampere rule gives 0x00411fcd, the card 0x00411fcc).
  VCHECK_CONTAINS(ev, "0x00411fcc");
}

// The table itself: which profile takes which model. It is read from the profiles (numerics.tensor_sum), and every profile is held to
// what the compute-capability table gave it before the property moved there. (A pin changed here needs a card that says so: docs/matrix-numerics.md.)
VTEST(tc_model_devices) {
  using namespace vgpu::exec::tc86;
  // The old table, as it was.
  for (const auto& cc : {std::pair{7, 5}, std::pair{8, 0}, std::pair{8, 6}, std::pair{8, 9}}) VCHECK(legacy_device_sum_model(cc.first, cc.second) == SumModel::Ampere);
  VCHECK(legacy_device_sum_model(9, 0) == SumModel::Hopper);
  for (const auto& cc : {std::pair{7, 0}, std::pair{7, 2}, std::pair{8, 7}, std::pair{10, 0}, std::pair{10, 3}, std::pair{11, 0}, std::pair{12, 0}, std::pair{12, 1}, std::pair{6, 1}})
    VCHECK(legacy_device_sum_model(cc.first, cc.second) == SumModel::Sequential);
  // Every NVIDIA profile in the binary has a pin, and its profile says the pin, which is what the old table said of its compute capability:
  // by default and in each mode of the switch (the four functions the engines call).
  int nvidia = 0;
  for (const std::string& id : available_gpus()) {
    const DeviceProfile p = load_gpu(id);
    if (p.vendor != "nvidia") {
      VCHECK(device_sum_model(p) == SumModel::Sequential && published_sum_model(p) == SumModel::Sequential);   // (the AMD engine does not ask)
      continue;
    }
    ++nvidia;
    const TensorSumPin* pin = nullptr;
    for (const TensorSumPin& c : kTensorSumPins)
      if (id == c.gpu) pin = &c;
    if (!pin) throw vtest::Failure(id + " has no pin in kTensorSumPins");
    if (device_sum_model(p) != pin->model) throw vtest::Failure(id + ": numerics.tensor_sum is not the pinned model");
    if (published_sum_model(p) != pin->published) throw vtest::Failure(id + ": numerics.tensor_sum_published is not the pinned model");
    if (pin->model != (is_volta(id) ? SumModel::Volta : is_hopper_blackwell(id) ? SumModel::Hopper : legacy_device_sum_model(p.cc_major, p.cc_minor))) throw vtest::Failure(id + ": the pin is not what the compute-capability table gave");
    if (pin->published != (pin->model == SumModel::Sequential ? legacy_published_sum_model(p.cc_major, p.cc_minor) : SumModel::Sequential))
      throw vtest::Failure(id + ": the published pin is not what the compute-capability table gave");
    // The numbers written in the profile are the model's.
    if (const SumRule* r = rule_of(pin->model)) {
      VCHECK(p.numerics.tensor_sum_chunk == r->chunk && p.numerics.tensor_sum_chunk_tf32 == r->chunk_tf32 && p.numerics.tensor_sum_grid == r->grid);
    } else {
      VCHECK(p.numerics.tensor_sum_chunk == 0 && p.numerics.tensor_sum_chunk_tf32 == 0 && p.numerics.tensor_sum_grid == 0);
    }
    for (const char* mode : {static_cast<const char*>(nullptr), "0", "force", "published", "1"}) {
      refresh_exact(mode);
      const SumModel want = expected_by_old_table(id, parse_mode(mode), p.cc_major, p.cc_minor);
      if (sum_model(p) != want) throw vtest::Failure(id + ": sum_model differs from the compute-capability table with VGPU_TC_EXACT=" + (mode ? mode : "(unset)"));
      VCHECK(sum_rule(p) == rule_of(want));
      VCHECK(applies(p) == (want != SumModel::Sequential));
      VCHECK_EQ(kernel_kind_bits(p), want == SumModel::Ampere ? 16u : want == SumModel::Hopper ? 32u : want == SumModel::Volta ? 64u : 0u);
    }
    refresh_exact(nullptr);
  }
  VCHECK_EQ(nvidia, 39);
  VCHECK_EQ(static_cast<int>(std::size(kTensorSumPins)), 39);
  // A profile with no numerics section (an Intel part on the PTX engine, a profile built in a test) has the sequential sum, as a
  // compute capability outside the table had; forced, the RTX 3060's, as before.
  {
    const DeviceProfile bare{};
    refresh_exact(nullptr);
    VCHECK(sum_model(bare) == SumModel::Sequential && sum_rule(bare) == nullptr && kernel_kind_bits(bare) == 0u);
    refresh_exact("published");
    VCHECK(sum_model(bare) == SumModel::Sequential);
    refresh_exact("force");
    VCHECK(sum_model(bare) == SumModel::Ampere);
    refresh_exact(nullptr);
  }
  VCHECK(rule_of(SumModel::Sequential) == nullptr);
  VCHECK(rule_of(SumModel::Ampere)->chunk == 8 && rule_of(SumModel::Ampere)->chunk_tf32 == 4 && rule_of(SumModel::Ampere)->grid == 25);
  VCHECK(rule_of(SumModel::Hopper)->chunk == 16 && rule_of(SumModel::Hopper)->chunk_tf32 == 8 && rule_of(SumModel::Hopper)->grid == 26);
  VCHECK(rule_of(SumModel::Volta)->chunk == 4 && rule_of(SumModel::Volta)->chunk_tf32 == 4 && rule_of(SumModel::Volta)->grid == 24);
  VCHECK_EQ(parse_mode(nullptr), static_cast<int>(kModeDevice));
  VCHECK_EQ(parse_mode("1"), static_cast<int>(kModeDevice));
  VCHECK_EQ(parse_mode(""), static_cast<int>(kModeDevice));
  VCHECK_EQ(parse_mode("0"), static_cast<int>(kModeOff));
  VCHECK_EQ(parse_mode("force"), static_cast<int>(kModeForce));
  VCHECK_EQ(parse_mode("published"), static_cast<int>(kModePublished));
  // What the literature gives the devices we have not measured: Blackwell the Hopper numbers, nothing for the rest.
  VCHECK(legacy_published_sum_model(10, 0) == SumModel::Hopper && legacy_published_sum_model(12, 0) == SumModel::Hopper);
  for (const auto& cc : {std::pair{7, 0}, std::pair{8, 7}, std::pair{10, 3}, std::pair{10, 7}, std::pair{11, 0}, std::pair{12, 1}})
    VCHECK(legacy_published_sum_model(cc.first, cc.second) == SumModel::Sequential);
  // (The old table's published Hopper numbers for 10.0 and 12.0 are in force by default now: no profile has one left to opt in to.)
  for (const char* gpu : {"nvidia/b200", "nvidia/gb200", "nvidia/rtx-pro-6000", "nvidia/rtx-pro-6000-server", "nvidia/rtx5090", "nvidia/b300", "nvidia/vr200",
                          "nvidia/thor", "nvidia/gb10", "nvidia/h100", "nvidia/rtx3060"})
    VCHECK(published_sum_model(load_gpu(gpu)) == SumModel::Sequential);
}

// Blocks run on several host threads by default, so an atomic that is only
// atomic within a block silently loses updates. This is the test that says so:
// 256 blocks of 64 threads each add one to the same counter.
VTEST(atomics_are_atomic_across_blocks) {
  const char* kPtx = R"(
.version 8.3
.target sm_86
.address_size 64
.visible .entry bump(.param .u64 p)
{
  .reg .b32 %r<4>;
  .reg .b64 %rd<4>;
  ld.param.u64 %rd1, [p];
  cvta.to.global.u64 %rd2, %rd1;
  atom.global.add.u32 %r1, [%rd2], 1;
  ret;
}
)";
  auto m = ptx::parse(kPtx);
  MemoryManager mem{1 << 20};
  const uint64_t counter = mem.alloc(4);
  uint32_t zero = 0;
  mem.write(counter, &zero, 4);
  DeviceProfile prof = load_gpu("nvidia/a10");
  LaunchConfig cfg;
  cfg.grid = {256, 1, 1};
  cfg.block = {64, 1, 1};
  std::vector<uint8_t> arg(8);
  std::memcpy(arg.data(), &counter, 8);
  exec::launch(m.entries[0], cfg, {arg}, mem, prof);
  uint32_t total = 0;
  mem.read(counter, &total, 4);
  VCHECK_EQ(total, 256u * 64u);
}


// Float atomics are what reductions, gradient accumulation, and embedding
// backward passes are built out of, so a simulator without them cannot run ML
// code. atom.add.f32 must add the values, not their bit patterns.
VTEST(float_atomic_add_accumulates_across_blocks) {
  const char* kPtx = R"(
.version 8.3
.target sm_86
.address_size 64
.visible .entry acc(.param .u64 p)
{
  .reg .f32 %f<4>;
  .reg .b64 %rd<4>;
  ld.param.u64 %rd1, [p];
  cvta.to.global.u64 %rd2, %rd1;
  mov.f32 %f1, 0f3F000000;          // 0.5
  atom.global.add.f32 %f2, [%rd2], %f1;
  ret;
}
)";
  auto m = ptx::parse(kPtx);
  MemoryManager mem{1 << 20};
  const uint64_t acc = mem.alloc(4);
  float zero = 0.0f;
  mem.write(acc, &zero, 4);
  DeviceProfile prof = load_gpu("nvidia/a10");
  LaunchConfig cfg;
  cfg.grid = {128, 1, 1};
  cfg.block = {32, 1, 1};
  std::vector<uint8_t> arg(8);
  std::memcpy(arg.data(), &acc, 8);
  exec::launch(m.entries[0], cfg, {arg}, mem, prof);
  float total = 0.0f;
  mem.read(acc, &total, 4);
  VCHECK_EQ(total, 128.0f * 32.0f * 0.5f);
}

VTEST(float_atomic_min_max_follow_fmin_ordering) {
  // CUDA's float min/max take the non-NaN operand, which is fmin/fmax
  // ordering rather than a plain comparison.
  const char* kPtx = R"(
.version 8.3
.target sm_86
.address_size 64
.visible .entry mm(.param .u64 p, .param .f32 v)
{
  .reg .f32 %f<4>;
  .reg .b64 %rd<4>;
  ld.param.u64 %rd1, [p];
  ld.param.f32 %f1, [v];
  cvta.to.global.u64 %rd2, %rd1;
  atom.global.min.f32 %f2, [%rd2], %f1;
  ret;
}
)";
  auto m = ptx::parse(kPtx);
  MemoryManager mem{1 << 20};
  const uint64_t cell = mem.alloc(4);
  float start = 5.0f;
  mem.write(cell, &start, 4);
  DeviceProfile prof = load_gpu("nvidia/a10");
  LaunchConfig cfg;
  cfg.grid = {1, 1, 1};
  cfg.block = {1, 1, 1};
  std::vector<uint8_t> pa(8), va(4);
  std::memcpy(pa.data(), &cell, 8);
  float smaller = 2.0f;
  std::memcpy(va.data(), &smaller, 4);
  exec::launch(m.entries[0], cfg, {pa, va}, mem, prof);
  float got = 0.0f;
  mem.read(cell, &got, 4);
  VCHECK_EQ(got, 2.0f);
  // A NaN operand leaves the stored value, per fmin.
  float nan_v = std::nanf("");
  std::memcpy(va.data(), &nan_v, 4);
  exec::launch(m.entries[0], cfg, {pa, va}, mem, prof);
  mem.read(cell, &got, 4);
  VCHECK_EQ(got, 2.0f);
}

// mov.pred sets a predicate from a constant or copies another. Predicates are a
// separate register file, so this cannot go through the value mov path.
VTEST(mov_pred_from_immediate_and_register) {
  const char* kPtx = R"(
.version 8.3
.target sm_86
.address_size 64
.visible .entry mp(.param .u64 p)
{
  .reg .b32 %r<4>;
  .reg .b64 %rd<4>;
  .reg .pred %p<4>;
  ld.param.u64 %rd1, [p];
  cvta.to.global.u64 %rd2, %rd1;
  mov.pred %p1, 1;
  mov.pred %p2, %p1;          // copy
  mov.pred %p3, 0;
  mov.u32 %r1, 0;
  @%p2 mov.u32 %r1, 7;        // taken:      r1 = 7
  @%p3 mov.u32 %r1, 99;       // not taken:  stays 7
  st.global.u32 [%rd2], %r1;
  ret;
}
)";
  auto m = ptx::parse(kPtx);
  MemoryManager mem{1 << 20};
  const uint64_t out = mem.alloc(4);
  uint32_t zero = 0;
  mem.write(out, &zero, 4);
  DeviceProfile prof = load_gpu("nvidia/a10");
  LaunchConfig cfg;
  cfg.grid = {1, 1, 1};
  cfg.block = {1, 1, 1};
  std::vector<uint8_t> arg(8);
  std::memcpy(arg.data(), &out, 8);
  exec::launch(m.entries[0], cfg, {arg}, mem, prof);
  uint32_t got = 0;
  mem.read(out, &got, 4);
  VCHECK_EQ(got, 7u);
}

// dp2a: a's two 16-bit halves against the low (.lo) or high (.hi) two bytes
// of b, each sign- or zero-extended by its own type, added to c. nvcc emits
// it for mixed-width integer arithmetic too, not only for quantized code.
VTEST(dp2a_halves_against_bytes) {
  const char* kPtx = R"(
.version 8.3
.target sm_86
.address_size 64
.visible .entry dp(.param .u64 p, .param .u32 av, .param .u32 bv, .param .u32 cv)
{
  .reg .b32 %r<8>;
  .reg .b64 %rd<4>;
  ld.param.u64 %rd1, [p];
  ld.param.u32 %r1, [av];
  ld.param.u32 %r2, [bv];
  ld.param.u32 %r3, [cv];
  cvta.to.global.u64 %rd2, %rd1;
  dp2a.lo.u32.u32 %r4, %r1, %r2, %r3;
  st.global.u32 [%rd2], %r4;
  dp2a.hi.s32.s32 %r5, %r1, %r2, %r3;
  st.global.u32 [%rd2+4], %r5;
  dp2a.lo.s32.u32 %r6, %r1, %r2, %r3;
  st.global.u32 [%rd2+8], %r6;
  ret;
}
)";
  auto m = ptx::parse(kPtx);
  MemoryManager mem{1 << 20};
  const uint64_t out = mem.alloc(12);
  DeviceProfile prof = load_gpu("nvidia/a10");
  LaunchConfig cfg;
  auto run = [&](uint32_t a, uint32_t b, uint32_t c) {
    std::vector<uint8_t> pa(8), aa(4), ba(4), ca(4);
    std::memcpy(pa.data(), &out, 8);
    std::memcpy(aa.data(), &a, 4);
    std::memcpy(ba.data(), &b, 4);
    std::memcpy(ca.data(), &c, 4);
    exec::launch(m.entries[0], cfg, {pa, aa, ba, ca}, mem, prof);
    int32_t got[3] = {0, 0, 0};
    mem.read(out, got, 12);
    return std::array<int32_t, 3>{got[0], got[1], got[2]};
  };
  // a = halves 0xFFFE (low), 0x0003 (high); b = bytes 0x02, 0x05, 0xFF, 0x80.
  // lo, unsigned: 65534*2 + 3*5 = 131083, plus c = 7.
  // hi, signed:   -2*(-1) + 3*(-128) = -382, plus 7.
  // lo, a signed, b unsigned: -2*2 + 3*5 = 11, plus 7.
  const auto r = run(0x0003FFFEu, 0x80FF0502u, 7);
  VCHECK_EQ(r[0], 131090);
  VCHECK_EQ(r[1], -375);
  VCHECK_EQ(r[2], 18);
}

// cvt's modifiers and edge cases, against a table recorded on a real RTX 3060
// (sm_86) running this same instruction sequence: fp16/bf16 results that are
// subnormal, tied, overflowing or NaN; .rz; .sat on float destinations (clamp
// to [0, 1], NaN and -0 to +0) and on int -> int (clamp to the destination
// range, by the source's signedness); .ftz; the canonical NaNs (0x7FFF for
// 16-bit results, 0x7FFFFFFF out of f32 -> f32); and a signed 8-bit result
// sign-extended into its 32-bit register. CUTLASS's silu epilogue lost
// silu(-20) to the old flush of tiny f16 results, and its expf leans on
// cvt.sat.f32.f32, which was passed through unclamped.
VTEST(cvt_modifiers_match_hardware) {
  const char* kPtx = R"(
.version 8.3
.target sm_86
.address_size 64
.visible .entry cv(.param .u64 p, .param .u32 av)
{
  .reg .b16 %rs<5>;
  .reg .b32 %r<24>;
  .reg .b64 %rd<4>;
  ld.param.u64 %rd1, [p];
  ld.param.u32 %r1, [av];
  cvta.to.global.u64 %rd2, %rd1;
  cvt.rn.f16.f32 %rs1, %r1;
  cvt.u32.u16 %r2, %rs1;
  st.global.u32 [%rd2], %r2;
  cvt.rn.bf16.f32 %rs2, %r1;
  cvt.u32.u16 %r3, %rs2;
  st.global.u32 [%rd2+4], %r3;
  cvt.rz.f16.f32 %rs3, %r1;
  cvt.u32.u16 %r4, %rs3;
  st.global.u32 [%rd2+8], %r4;
  cvt.rn.sat.f16.f32 %rs4, %r1;
  cvt.u32.u16 %r5, %rs4;
  st.global.u32 [%rd2+12], %r5;
  cvt.ftz.f32.f32 %r6, %r1;
  st.global.u32 [%rd2+16], %r6;
  cvt.sat.f32.f32 %r7, %r1;
  st.global.u32 [%rd2+20], %r7;
  cvt.rzi.ftz.sat.f32.f32 %r8, %r1;
  st.global.u32 [%rd2+24], %r8;
  cvt.sat.s8.s32 %r9, %r1;
  st.global.u32 [%rd2+28], %r9;
  cvt.sat.u8.s32 %r10, %r1;
  st.global.u32 [%rd2+32], %r10;
  cvt.sat.s16.u32 %r11, %r1;
  st.global.u32 [%rd2+36], %r11;
  cvt.sat.u32.s32 %r12, %r1;
  st.global.u32 [%rd2+40], %r12;
  cvt.sat.s32.u32 %r13, %r1;
  st.global.u32 [%rd2+44], %r13;
  cvt.s8.s32 %r14, %r1;
  st.global.u32 [%rd2+48], %r14;
  ret;
}
)";
  struct Row {
    uint32_t in;
    std::array<uint32_t, 13> want;
  };
  const Row rows[] = {
    {0x80000000u, {0x00008000u, 0x00008000u, 0x00008000u, 0x00000000u, 0x80000000u, 0x00000000u, 0x00000000u, 0xffffff80u, 0x00000000u, 0x00007fffu, 0x00000000u, 0x7fffffffu, 0x00000000u}},
    {0x3f800001u, {0x00003c00u, 0x00003f80u, 0x00003c00u, 0x00003c00u, 0x3f800001u, 0x3f800000u, 0x3f800000u, 0x0000007fu, 0x000000ffu, 0x00007fffu, 0x3f800001u, 0x3f800001u, 0x00000001u}},
    {0xbf800000u, {0x0000bc00u, 0x0000bf80u, 0x0000bc00u, 0x00000000u, 0xbf800000u, 0x00000000u, 0x00000000u, 0xffffff80u, 0x00000000u, 0x00007fffu, 0x00000000u, 0x7fffffffu, 0x00000000u}},
    {0x7f800000u, {0x00007c00u, 0x00007f80u, 0x00007c00u, 0x00003c00u, 0x7f800000u, 0x3f800000u, 0x3f800000u, 0x0000007fu, 0x000000ffu, 0x00007fffu, 0x7f800000u, 0x7f800000u, 0x00000000u}},
    {0xffc00001u, {0x00007fffu, 0x00007fffu, 0x00007fffu, 0x00000000u, 0x7fffffffu, 0x00000000u, 0x00000000u, 0xffffff80u, 0x00000000u, 0x00007fffu, 0x00000000u, 0x7fffffffu, 0x00000001u}},
    {0x33000001u, {0x00000001u, 0x00003300u, 0x00000000u, 0x00000001u, 0x33000001u, 0x33000001u, 0x00000000u, 0x0000007fu, 0x000000ffu, 0x00007fffu, 0x33000001u, 0x33000001u, 0x00000001u}},
    {0xb3206867u, {0x00008001u, 0x0000b320u, 0x00008000u, 0x00000000u, 0xb3206867u, 0x00000000u, 0x00000000u, 0xffffff80u, 0x00000000u, 0x00007fffu, 0x00000000u, 0x7fffffffu, 0x00000067u}},
    {0x33000000u, {0x00000000u, 0x00003300u, 0x00000000u, 0x00000000u, 0x33000000u, 0x33000000u, 0x00000000u, 0x0000007fu, 0x000000ffu, 0x00007fffu, 0x33000000u, 0x33000000u, 0x00000000u}},
    {0x337fffffu, {0x00000001u, 0x00003380u, 0x00000000u, 0x00000001u, 0x337fffffu, 0x337fffffu, 0x00000000u, 0x0000007fu, 0x000000ffu, 0x00007fffu, 0x337fffffu, 0x337fffffu, 0xffffffffu}},
    {0x3effffffu, {0x00003800u, 0x00003f00u, 0x000037ffu, 0x00003800u, 0x3effffffu, 0x3effffffu, 0x00000000u, 0x0000007fu, 0x000000ffu, 0x00007fffu, 0x3effffffu, 0x3effffffu, 0xffffffffu}},
    {0x477fe000u, {0x00007bffu, 0x00004780u, 0x00007bffu, 0x00003c00u, 0x477fe000u, 0x3f800000u, 0x3f800000u, 0x0000007fu, 0x000000ffu, 0x00007fffu, 0x477fe000u, 0x477fe000u, 0x00000000u}},
    {0x477ff000u, {0x00007c00u, 0x00004780u, 0x00007bffu, 0x00003c00u, 0x477ff000u, 0x3f800000u, 0x3f800000u, 0x0000007fu, 0x000000ffu, 0x00007fffu, 0x477ff000u, 0x477ff000u, 0x00000000u}},
    {0xc7800000u, {0x0000fc00u, 0x0000c780u, 0x0000fbffu, 0x00000000u, 0xc7800000u, 0x00000000u, 0x00000000u, 0xffffff80u, 0x00000000u, 0x00007fffu, 0x00000000u, 0x7fffffffu, 0x00000000u}},
    {0xc2200000u, {0x0000d100u, 0x0000c220u, 0x0000d100u, 0x00000000u, 0xc2200000u, 0x00000000u, 0x00000000u, 0xffffff80u, 0x00000000u, 0x00007fffu, 0x00000000u, 0x7fffffffu, 0x00000000u}},
    {0x00000001u, {0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000001u, 0x00000000u, 0x00000001u, 0x00000001u, 0x00000001u, 0x00000001u, 0x00000001u, 0x00000001u}},
    {0x807fffffu, {0x00008000u, 0x00008080u, 0x00008000u, 0x00000000u, 0x80000000u, 0x00000000u, 0x00000000u, 0xffffff80u, 0x00000000u, 0x00007fffu, 0x00000000u, 0x7fffffffu, 0xffffffffu}},
    {0x3f000000u, {0x00003800u, 0x00003f00u, 0x00003800u, 0x00003800u, 0x3f000000u, 0x3f000000u, 0x00000000u, 0x0000007fu, 0x000000ffu, 0x00007fffu, 0x3f000000u, 0x3f000000u, 0x00000000u}},
    {0x00000080u, {0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000080u, 0x00000000u, 0x0000007fu, 0x00000080u, 0x00000080u, 0x00000080u, 0x00000080u, 0xffffff80u}},
    {0x0000007fu, {0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x0000007fu, 0x00000000u, 0x0000007fu, 0x0000007fu, 0x0000007fu, 0x0000007fu, 0x0000007fu, 0x0000007fu}},
    {0xffffff80u, {0x00007fffu, 0x00007fffu, 0x00007fffu, 0x00000000u, 0x7fffffffu, 0x00000000u, 0x00000000u, 0xffffff80u, 0x00000000u, 0x00007fffu, 0x00000000u, 0x7fffffffu, 0xffffff80u}},
    {0xffffff7fu, {0x00007fffu, 0x00007fffu, 0x00007fffu, 0x00000000u, 0x7fffffffu, 0x00000000u, 0x00000000u, 0xffffff80u, 0x00000000u, 0x00007fffu, 0x00000000u, 0x7fffffffu, 0x0000007fu}},
    {0x00008000u, {0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00008000u, 0x00000000u, 0x0000007fu, 0x000000ffu, 0x00007fffu, 0x00008000u, 0x00008000u, 0x00000000u}},
    {0x7fffffffu, {0x00007fffu, 0x00007fffu, 0x00007fffu, 0x00000000u, 0x7fffffffu, 0x00000000u, 0x00000000u, 0x0000007fu, 0x000000ffu, 0x00007fffu, 0x7fffffffu, 0x7fffffffu, 0xffffffffu}},
    {0x38800000u, {0x00000400u, 0x00003880u, 0x00000400u, 0x00000400u, 0x38800000u, 0x38800000u, 0x00000000u, 0x0000007fu, 0x000000ffu, 0x00007fffu, 0x38800000u, 0x38800000u, 0x00000000u}},
  };
  auto m = ptx::parse(kPtx);
  MemoryManager mem{1 << 20};
  const uint64_t out = mem.alloc(13 * 4);
  DeviceProfile prof = load_gpu("nvidia/a10");
  LaunchConfig cfg;
  for (const Row& row : rows) {
    std::vector<uint8_t> pa(8), aa(4);
    std::memcpy(pa.data(), &out, 8);
    std::memcpy(aa.data(), &row.in, 4);
    exec::launch(m.entries[0], cfg, {pa, aa}, mem, prof);
    std::array<uint32_t, 13> got{};
    mem.read(out, got.data(), 13 * 4);
    for (int j = 0; j < 13; ++j) VCHECK_EQ(got[j], row.want[j]);
  }
}

// cvt.pack.sat in all eight forms, against a table recorded on a real RTX 3060
// (sm_86) running these instructions: a and b saturated to the narrow type
// and packed with b in the low field, and for 8, 4 and 2 bits the rest of d
// taken from the low bits of c. CUTLASS's SM90 s8 GEMM epilogue packs its
// output this way.
VTEST(cvt_pack_matches_hardware) {
  const char* kPtx = R"(
.version 8.3
.target sm_86
.address_size 64
.visible .entry k(.param .u64 p, .param .u32 av, .param .u32 bv, .param .u32 cv)
{
  .reg .b32 %r<16>;
  .reg .b64 %rd<4>;
  ld.param.u64 %rd1, [p];
  ld.param.u32 %r1, [av];
  ld.param.u32 %r2, [bv];
  ld.param.u32 %r3, [cv];
  cvta.to.global.u64 %rd2, %rd1;
  cvt.pack.sat.s16.s32 %r4, %r1, %r2;
  cvt.pack.sat.u16.s32 %r5, %r1, %r2;
  cvt.pack.sat.s8.s32.b32 %r6, %r1, %r2, %r3;
  cvt.pack.sat.u8.s32.b32 %r7, %r1, %r2, %r3;
  cvt.pack.sat.s4.s32.b32 %r8, %r1, %r2, %r3;
  cvt.pack.sat.u4.s32.b32 %r9, %r1, %r2, %r3;
  cvt.pack.sat.s2.s32.b32 %r10, %r1, %r2, %r3;
  cvt.pack.sat.u2.s32.b32 %r11, %r1, %r2, %r3;
  st.global.v4.u32 [%rd2], {%r4, %r5, %r6, %r7};
  st.global.v4.u32 [%rd2+16], {%r8, %r9, %r10, %r11};
  ret;
}
)";
  struct Row {
    uint32_t a, b, c;
    std::array<uint32_t, 8> want;
  };
  const Row rows[] = {
    {0x00000000, 0x00000000, 0x3e3a2bd2, {0x00000000, 0x00000000, 0x2bd20000, 0x2bd20000, 0x3a2bd200, 0x3a2bd200, 0xe3a2bd20, 0xe3a2bd20}},
    {0x00000100, 0x00000001, 0x158ad19b, {0x01000001, 0x01000001, 0xd19b7f01, 0xd19bff01, 0x8ad19b71, 0x8ad19bf1, 0x58ad19b5, 0x58ad19bd}},
    {0x00000007, 0x00000002, 0x1376b7f8, {0x00070002, 0x00070002, 0xb7f80702, 0xb7f80702, 0x76b7f872, 0x76b7f872, 0x376b7f85, 0x376b7f8e}},
    {0x7fffffff, 0xfffffffe, 0xa1168ff9, {0x7ffffffe, 0xffff0000, 0x8ff97ffe, 0x8ff9ff00, 0x168ff97e, 0x168ff9f0, 0x1168ff96, 0x1168ff9c}},
    {0xffffff7f, 0xfffffffd, 0x31ae1dee, {0xff7ffffd, 0x00000000, 0x1dee80fd, 0x1dee0000, 0xae1dee8d, 0xae1dee00, 0x1ae1deea, 0x1ae1dee0}},
    {0x00000003, 0xfffffff8, 0xc2fed267, {0x0003fff8, 0x00030000, 0xd26703f8, 0xd2670300, 0xfed26738, 0xfed26730, 0x2fed2676, 0x2fed267c}},
    {0x0000ffff, 0x00000008, 0x42a13734, {0x7fff0008, 0xffff0008, 0x37347f08, 0x3734ff08, 0xa1373477, 0xa13734f8, 0x2a137345, 0x2a13734f}},
    {0x00000080, 0x0000007f, 0x754b4065, {0x0080007f, 0x0080007f, 0x40657f7f, 0x4065807f, 0x4b406577, 0x4b4065ff, 0x54b40655, 0x54b4065f}},
    {0x00000002, 0xffffff80, 0x4380d14a, {0x0002ff80, 0x00020000, 0xd14a0280, 0xd14a0200, 0x80d14a28, 0x80d14a20, 0x380d14a6, 0x380d14a8}},
    {0xffff8000, 0xffffff7f, 0xf62c0573, {0x8000ff7f, 0x00000000, 0x05738080, 0x05730000, 0x2c057388, 0x2c057300, 0x62c0573a, 0x62c05730}},
    {0xfffffff7, 0x00000100, 0x36180db0, {0xfff70100, 0x00000100, 0x0db0f77f, 0x0db000ff, 0x180db087, 0x180db00f, 0x6180db09, 0x6180db03}},
    {0x00000001, 0x00008000, 0x7767b111, {0x00017fff, 0x00018000, 0xb111017f, 0xb11101ff, 0x67b11117, 0x67b1111f, 0x767b1115, 0x767b1117}},
    {0x00007fff, 0xffff8000, 0xd053c1e6, {0x7fff8000, 0x7fff0000, 0xc1e67f80, 0xc1e6ff00, 0x53c1e678, 0x53c1e6f0, 0x053c1e66, 0x053c1e6c}},
    {0xfffffff8, 0x0000ffff, 0x9dca16bf, {0xfff87fff, 0x0000ffff, 0x16bff87f, 0x16bf00ff, 0xca16bf87, 0xca16bf0f, 0xdca16bf9, 0xdca16bf3}},
    {0x80000000, 0x00010000, 0x11bed76c, {0x80007fff, 0x0000ffff, 0xd76c807f, 0xd76c00ff, 0xbed76c87, 0xbed76c0f, 0x1bed76c9, 0x1bed76c3}},
    {0x000000ff, 0x80000000, 0xed0c2dfd, {0x00ff8000, 0x00ff0000, 0x2dfd7f80, 0x2dfdff00, 0x0c2dfd78, 0x0c2dfdf0, 0xd0c2dfd6, 0xd0c2dfdc}},
    {0x0000006a, 0xd9fca11d, 0xb249afd8, {0x006a8000, 0x006a0000, 0xafd86a80, 0xafd86a00, 0x49afd878, 0x49afd8f0, 0x249afd86, 0x249afd8c}},
    {0xd254f157, 0xffffffce, 0x4426bfa1, {0x8000ffce, 0x00000000, 0xbfa180ce, 0xbfa10000, 0x26bfa188, 0x26bfa100, 0x426bfa1a, 0x426bfa10}},
    {0x000000b0, 0x2e879b53, 0xcc4fe896, {0x00b07fff, 0x00b0ffff, 0xe8967f7f, 0xe896b0ff, 0x4fe89677, 0x4fe896ff, 0xc4fe8965, 0xc4fe896f}},
    {0x29cf86fd, 0x3a769c38, 0xb82b3237, {0x7fff7fff, 0xffffffff, 0x32377f7f, 0x3237ffff, 0x2b323777, 0x2b3237ff, 0x82b32375, 0x82b3237f}},
    {0x00000090, 0xffffffb7, 0x17a18476, {0x0090ffb7, 0x00900000, 0x84767fb7, 0x84769000, 0xa1847678, 0xa18476f0, 0x7a184766, 0x7a18476c}},
    {0xb9efb15d, 0x805b0318, 0x51a1ab97, {0x80008000, 0x00000000, 0xab978080, 0xab970000, 0xa1ab9788, 0xa1ab9700, 0x1a1ab97a, 0x1a1ab970}},
  };
  auto m = ptx::parse(kPtx);
  MemoryManager mem{1 << 20};
  const uint64_t out = mem.alloc(32);
  DeviceProfile prof = load_gpu("nvidia/a10");
  LaunchConfig cfg;
  auto arg = [](uint32_t v) {
    std::vector<uint8_t> x(4);
    std::memcpy(x.data(), &v, 4);
    return x;
  };
  std::vector<uint8_t> pa(8);
  std::memcpy(pa.data(), &out, 8);
  for (const Row& row : rows) {
    exec::launch(m.entries[0], cfg, {pa, arg(row.a), arg(row.b), arg(row.c)}, mem, prof);
    std::array<uint32_t, 8> got{};
    mem.read(out, got.data(), 32);
    for (int j = 0; j < 8; ++j) VCHECK_EQ(got[j], row.want[j]);
  }
}

// Conversions under all four rounding modes -- f32 and f64 to f16, f64 to f32,
// and 32- and 64-bit integers to f32 and f16 -- against a table recorded on a
// real RTX 3060 (sm_86) running these instructions on 4096 inputs (a sample
// is kept here): inputs near the f16 and f32 edges, integers of every width
// and both signs, and NaNs, whose f64 -> f16 result keeps the sign and the top
// of the payload while an f32 NaN becomes 0x7FFF.
VTEST(cvt_rounding_modes_match_hardware) {
  const char* kPtx = R"(
.version 8.3
.target sm_86
.address_size 64
.visible .entry k(.param .u64 p, .param .u64 v)
{
  .reg .b16 %rs<2>;
  .reg .b32 %r<4>;
  .reg .f32 %f<2>;
  .reg .f64 %fd<2>;
  .reg .b64 %rd<4>;
  ld.param.u64 %rd1, [p];
  ld.param.u64 %rd3, [v];
  cvta.to.global.u64 %rd2, %rd1;
  cvt.u32.u64 %r1, %rd3;
  mov.b64 %fd1, %rd3;
  cvt.rn.f16.f32 %rs1, %r1;
  cvt.u32.u16 %r3, %rs1;
  st.global.u32 [%rd2+0], %r3;
  cvt.rz.f16.f32 %rs1, %r1;
  cvt.u32.u16 %r3, %rs1;
  st.global.u32 [%rd2+4], %r3;
  cvt.rm.f16.f32 %rs1, %r1;
  cvt.u32.u16 %r3, %rs1;
  st.global.u32 [%rd2+8], %r3;
  cvt.rp.f16.f32 %rs1, %r1;
  cvt.u32.u16 %r3, %rs1;
  st.global.u32 [%rd2+12], %r3;
  cvt.rn.f16.f64 %rs1, %fd1;
  cvt.u32.u16 %r3, %rs1;
  st.global.u32 [%rd2+16], %r3;
  cvt.rz.f16.f64 %rs1, %fd1;
  cvt.u32.u16 %r3, %rs1;
  st.global.u32 [%rd2+20], %r3;
  cvt.rm.f16.f64 %rs1, %fd1;
  cvt.u32.u16 %r3, %rs1;
  st.global.u32 [%rd2+24], %r3;
  cvt.rp.f16.f64 %rs1, %fd1;
  cvt.u32.u16 %r3, %rs1;
  st.global.u32 [%rd2+28], %r3;
  cvt.rn.f32.f64 %f1, %fd1;
  st.global.f32 [%rd2+32], %f1;
  cvt.rz.f32.f64 %f1, %fd1;
  st.global.f32 [%rd2+36], %f1;
  cvt.rm.f32.f64 %f1, %fd1;
  st.global.f32 [%rd2+40], %f1;
  cvt.rp.f32.f64 %f1, %fd1;
  st.global.f32 [%rd2+44], %f1;
  cvt.rn.f32.s32 %f1, %r1;
  st.global.f32 [%rd2+48], %f1;
  cvt.rz.f32.s32 %f1, %r1;
  st.global.f32 [%rd2+52], %f1;
  cvt.rm.f32.s32 %f1, %r1;
  st.global.f32 [%rd2+56], %f1;
  cvt.rp.f32.s32 %f1, %r1;
  st.global.f32 [%rd2+60], %f1;
  cvt.rn.f32.u64 %f1, %rd3;
  st.global.f32 [%rd2+64], %f1;
  cvt.rz.f32.u64 %f1, %rd3;
  st.global.f32 [%rd2+68], %f1;
  cvt.rm.f32.u64 %f1, %rd3;
  st.global.f32 [%rd2+72], %f1;
  cvt.rp.f32.u64 %f1, %rd3;
  st.global.f32 [%rd2+76], %f1;
  cvt.rn.f32.s64 %f1, %rd3;
  st.global.f32 [%rd2+80], %f1;
  cvt.rz.f32.s64 %f1, %rd3;
  st.global.f32 [%rd2+84], %f1;
  cvt.rm.f32.s64 %f1, %rd3;
  st.global.f32 [%rd2+88], %f1;
  cvt.rp.f32.s64 %f1, %rd3;
  st.global.f32 [%rd2+92], %f1;
  cvt.rn.f16.s64 %rs1, %rd3;
  cvt.u32.u16 %r3, %rs1;
  st.global.u32 [%rd2+96], %r3;
  cvt.rz.f16.s64 %rs1, %rd3;
  cvt.u32.u16 %r3, %rs1;
  st.global.u32 [%rd2+100], %r3;
  cvt.rm.f16.s64 %rs1, %rd3;
  cvt.u32.u16 %r3, %rs1;
  st.global.u32 [%rd2+104], %r3;
  cvt.rp.f16.s64 %rs1, %rd3;
  cvt.u32.u16 %r3, %rs1;
  st.global.u32 [%rd2+108], %r3;
  ret;
}
)";
  struct Row {
    uint64_t in;
    std::array<uint32_t, 28> want;
  };
  const Row rows[] = {
    {0x79690975fbde15b0ull, {0x0000fc00, 0x0000fbff, 0x0000fc00, 0x0000fbff, 0x00007c00, 0x00007bff, 0x00007bff, 0x00007c00, 0x7f800000, 0x7f7fffff, 0x7f7fffff, 0x7f800000, 0xcc843d4a, 0xcc843d4a, 0xcc843d4a, 0xcc843d4a, 0x5ef2d213, 0x5ef2d212, 0x5ef2d212, 0x5ef2d213, 0x5ef2d213, 0x5ef2d212, 0x5ef2d212, 0x5ef2d213, 0x00007c00, 0x00007bff, 0x00007bff, 0x00007c00}},
    {0x61b97bcd4b21c371ull, {0x00007c00, 0x00007bff, 0x00007bff, 0x00007c00, 0x00007c00, 0x00007bff, 0x00007bff, 0x00007c00, 0x7f800000, 0x7f7fffff, 0x7f7fffff, 0x7f800000, 0x4e964387, 0x4e964386, 0x4e964386, 0x4e964387, 0x5ec372f8, 0x5ec372f7, 0x5ec372f7, 0x5ec372f8, 0x5ec372f8, 0x5ec372f7, 0x5ec372f7, 0x5ec372f8, 0x00007c00, 0x00007bff, 0x00007bff, 0x00007c00}},
    {0xa3a03fe4de4f1c43ull, {0x0000fc00, 0x0000fbff, 0x0000fc00, 0x0000fbff, 0x00008000, 0x00008000, 0x00008001, 0x00008000, 0x80000000, 0x80000000, 0x80000001, 0x80000000, 0xce06c38f, 0xce06c38e, 0xce06c38f, 0xce06c38e, 0x5f23a040, 0x5f23a03f, 0x5f23a03f, 0x5f23a040, 0xdeb8bf80, 0xdeb8bf80, 0xdeb8bf81, 0xdeb8bf80, 0x0000fc00, 0x0000fbff, 0x0000fc00, 0x0000fbff}},
    {0x2e6f66b049cdc80bull, {0x00007c00, 0x00007bff, 0x00007bff, 0x00007c00, 0x00000000, 0x00000000, 0x00000000, 0x00000001, 0x00000000, 0x00000000, 0x00000000, 0x00000001, 0x4e939b90, 0x4e939b90, 0x4e939b90, 0x4e939b91, 0x5e39bd9b, 0x5e39bd9a, 0x5e39bd9a, 0x5e39bd9b, 0x5e39bd9b, 0x5e39bd9a, 0x5e39bd9a, 0x5e39bd9b, 0x00007c00, 0x00007bff, 0x00007bff, 0x00007c00}},
    {0x3f337357ae2cc59bull, {0x00008000, 0x00008000, 0x00008001, 0x00008000, 0x00000cdd, 0x00000cdc, 0x00000cdc, 0x00000cdd, 0x399b9abd, 0x399b9abd, 0x399b9abd, 0x399b9abe, 0xcea3a675, 0xcea3a674, 0xcea3a675, 0xcea3a674, 0x5e7ccdcd, 0x5e7ccdcd, 0x5e7ccdcd, 0x5e7ccdce, 0x5e7ccdcd, 0x5e7ccdcd, 0x5e7ccdcd, 0x5e7ccdce, 0x00007c00, 0x00007bff, 0x00007bff, 0x00007c00}},
    {0xbf45105ed8c77cb7ull, {0x0000fc00, 0x0000fbff, 0x0000fc00, 0x0000fbff, 0x00009144, 0x00009144, 0x00009145, 0x00009144, 0xba2882f7, 0xba2882f6, 0xba2882f7, 0xba2882f6, 0xce1ce20d, 0xce1ce20d, 0xce1ce20e, 0xce1ce20d, 0x5f3f4510, 0x5f3f4510, 0x5f3f4510, 0x5f3f4511, 0xde8175df, 0xde8175df, 0xde8175e0, 0xde8175df, 0x0000fc00, 0x0000fbff, 0x0000fc00, 0x0000fbff}},
    {0xc0ded21c82caf2bbull, {0x00008000, 0x00008000, 0x00008001, 0x00008000, 0x0000f7b5, 0x0000f7b4, 0x0000f7b5, 0x0000f7b4, 0xc6f690e4, 0xc6f690e4, 0xc6f690e5, 0xc6f690e4, 0xcefa6a1b, 0xcefa6a1a, 0xcefa6a1b, 0xcefa6a1a, 0x5f40ded2, 0x5f40ded2, 0x5f40ded2, 0x5f40ded3, 0xde7c84b8, 0xde7c84b7, 0xde7c84b8, 0xde7c84b7, 0x0000fc00, 0x0000fbff, 0x0000fc00, 0x0000fbff}},
    {0xc091db0c819b315bull, {0x00008000, 0x00008000, 0x00008001, 0x00008000, 0x0000e477, 0x0000e476, 0x0000e477, 0x0000e476, 0xc48ed864, 0xc48ed864, 0xc48ed865, 0xc48ed864, 0xcefcc99d, 0xcefcc99d, 0xcefcc99e, 0xcefcc99d, 0x5f4091db, 0x5f4091db, 0x5f4091db, 0x5f4091dc, 0xde7db894, 0xde7db893, 0xde7db894, 0xde7db893, 0x0000fc00, 0x0000fbff, 0x0000fc00, 0x0000fbff}},
    {0x000000002fef107aull, {0x00000000, 0x00000000, 0x00000000, 0x00000001, 0x00000000, 0x00000000, 0x00000000, 0x00000001, 0x00000000, 0x00000000, 0x00000000, 0x00000001, 0x4e3fbc42, 0x4e3fbc41, 0x4e3fbc41, 0x4e3fbc42, 0x4e3fbc42, 0x4e3fbc41, 0x4e3fbc41, 0x4e3fbc42, 0x4e3fbc42, 0x4e3fbc41, 0x4e3fbc41, 0x4e3fbc42, 0x00007c00, 0x00007bff, 0x00007bff, 0x00007c00}},
    {0x039dec82bb108cfeull, {0x00009884, 0x00009884, 0x00009885, 0x00009884, 0x00000000, 0x00000000, 0x00000000, 0x00000001, 0x00000000, 0x00000000, 0x00000000, 0x00000001, 0xce89dee6, 0xce89dee6, 0xce89dee7, 0xce89dee6, 0x5c677b21, 0x5c677b20, 0x5c677b20, 0x5c677b21, 0x5c677b21, 0x5c677b20, 0x5c677b20, 0x5c677b21, 0x00007c00, 0x00007bff, 0x00007bff, 0x00007c00}},
    {0x0000000002d2535aull, {0x00000000, 0x00000000, 0x00000000, 0x00000001, 0x00000000, 0x00000000, 0x00000000, 0x00000001, 0x00000000, 0x00000000, 0x00000000, 0x00000001, 0x4c3494d6, 0x4c3494d6, 0x4c3494d6, 0x4c3494d7, 0x4c3494d6, 0x4c3494d6, 0x4c3494d6, 0x4c3494d7, 0x4c3494d6, 0x4c3494d6, 0x4c3494d6, 0x4c3494d7, 0x00007c00, 0x00007bff, 0x00007bff, 0x00007c00}},
    {0x000000004a134dabull, {0x00007c00, 0x00007bff, 0x00007bff, 0x00007c00, 0x00000000, 0x00000000, 0x00000000, 0x00000001, 0x00000000, 0x00000000, 0x00000000, 0x00000001, 0x4e94269b, 0x4e94269b, 0x4e94269b, 0x4e94269c, 0x4e94269b, 0x4e94269b, 0x4e94269b, 0x4e94269c, 0x4e94269b, 0x4e94269b, 0x4e94269b, 0x4e94269c, 0x00007c00, 0x00007bff, 0x00007bff, 0x00007c00}},
    {0xe4093df836aa8be5ull, {0x00000055, 0x00000055, 0x00000055, 0x00000056, 0x0000fc00, 0x0000fbff, 0x0000fc00, 0x0000fbff, 0xff800000, 0xff7fffff, 0xff800000, 0xff7fffff, 0x4e5aaa30, 0x4e5aaa2f, 0x4e5aaa2f, 0x4e5aaa30, 0x5f64093e, 0x5f64093d, 0x5f64093d, 0x5f64093e, 0xdddfb610, 0xdddfb610, 0xdddfb611, 0xdddfb610, 0x0000fc00, 0x0000fbff, 0x0000fc00, 0x0000fbff}},
    {0xc9ddc8f04a775a71ull, {0x00007c00, 0x00007bff, 0x00007bff, 0x00007c00, 0x0000fc00, 0x0000fbff, 0x0000fc00, 0x0000fbff, 0xff800000, 0xff7fffff, 0xff800000, 0xff7fffff, 0x4e94eeb5, 0x4e94eeb4, 0x4e94eeb4, 0x4e94eeb5, 0x5f49ddc9, 0x5f49ddc8, 0x5f49ddc8, 0x5f49ddc9, 0xde5888dc, 0xde5888dc, 0xde5888dd, 0xde5888dc, 0x0000fc00, 0x0000fbff, 0x0000fc00, 0x0000fbff}},
    {0x955753b539933f4dull, {0x00000c9a, 0x00000c99, 0x00000c99, 0x00000c9a, 0x00008000, 0x00008000, 0x00008001, 0x00008000, 0x80000000, 0x80000000, 0x80000001, 0x80000000, 0x4e664cfd, 0x4e664cfd, 0x4e664cfd, 0x4e664cfe, 0x5f155754, 0x5f155753, 0x5f155753, 0x5f155754, 0xded55159, 0xded55158, 0xded55159, 0xded55158, 0x0000fc00, 0x0000fbff, 0x0000fc00, 0x0000fbff}},
    {0xbe1edefcbb3d75daull, {0x000099ec, 0x000099eb, 0x000099ec, 0x000099eb, 0x00008000, 0x00008000, 0x00008001, 0x00008000, 0xb0f6f7e6, 0xb0f6f7e5, 0xb0f6f7e6, 0xb0f6f7e5, 0xce898514, 0xce898514, 0xce898515, 0xce898514, 0x5f3e1edf, 0x5f3e1ede, 0x5f3e1ede, 0x5f3e1edf, 0xde83c242, 0xde83c242, 0xde83c243, 0xde83c242, 0x0000fc00, 0x0000fbff, 0x0000fc00, 0x0000fbff}},
    {0x3fdd0913271687b2ull, {0x00000000, 0x00000000, 0x00000000, 0x00000001, 0x00003742, 0x00003742, 0x00003742, 0x00003743, 0x3ee84899, 0x3ee84899, 0x3ee84899, 0x3ee8489a, 0x4e1c5a1f, 0x4e1c5a1e, 0x4e1c5a1e, 0x4e1c5a1f, 0x5e7f7424, 0x5e7f7424, 0x5e7f7424, 0x5e7f7425, 0x5e7f7424, 0x5e7f7424, 0x5e7f7424, 0x5e7f7425, 0x00007c00, 0x00007bff, 0x00007bff, 0x00007c00}},
    {0xc05defe9c5610885ull, {0x0000eb08, 0x0000eb08, 0x0000eb09, 0x0000eb08, 0x0000d77c, 0x0000d77b, 0x0000d77c, 0x0000d77b, 0xc2ef7f4e, 0xc2ef7f4e, 0xc2ef7f4f, 0xc2ef7f4e, 0xce6a7bde, 0xce6a7bdd, 0xce6a7bde, 0xce6a7bdd, 0x5f405df0, 0x5f405def, 0x5f405def, 0x5f405df0, 0xde7e8840, 0xde7e8840, 0xde7e8841, 0xde7e8840, 0x0000fc00, 0x0000fbff, 0x0000fc00, 0x0000fbff}},
    {0x3f239ff2c4a06a73ull, {0x0000e503, 0x0000e503, 0x0000e504, 0x0000e503, 0x000008e8, 0x000008e7, 0x000008e7, 0x000008e8, 0x391cff96, 0x391cff96, 0x391cff96, 0x391cff97, 0xce6d7e56, 0xce6d7e56, 0xce6d7e57, 0xce6d7e56, 0x5e7c8e80, 0x5e7c8e7f, 0x5e7c8e7f, 0x5e7c8e80, 0x5e7c8e80, 0x5e7c8e7f, 0x5e7c8e7f, 0x5e7c8e80, 0x00007c00, 0x00007bff, 0x00007bff, 0x00007c00}},
    {0xc15ac67471cc39b1ull, {0x00007c00, 0x00007bff, 0x00007bff, 0x00007c00, 0x0000fc00, 0x0000fbff, 0x0000fc00, 0x0000fbff, 0xcad633a4, 0xcad633a3, 0xcad633a4, 0xcad633a3, 0x4ee39873, 0x4ee39873, 0x4ee39873, 0x4ee39874, 0x5f415ac6, 0x5f415ac6, 0x5f415ac6, 0x5f415ac7, 0xde7a94e6, 0xde7a94e6, 0xde7a94e7, 0xde7a94e6, 0x0000fc00, 0x0000fbff, 0x0000fc00, 0x0000fbff}},
    {0xffffffffffff847bull, {0x00007fff, 0x00007fff, 0x00007fff, 0x00007fff, 0x0000ffff, 0x0000ffff, 0x0000ffff, 0x0000ffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xc6f70a00, 0xc6f70a00, 0xc6f70a00, 0xc6f70a00, 0x5f800000, 0x5f7fffff, 0x5f7fffff, 0x5f800000, 0xc6f70a00, 0xc6f70a00, 0xc6f70a00, 0xc6f70a00, 0x0000f7b8, 0x0000f7b8, 0x0000f7b9, 0x0000f7b8}},
    {0xffffffffe443ad9aull, {0x0000fc00, 0x0000fbff, 0x0000fc00, 0x0000fbff, 0x0000ffff, 0x0000ffff, 0x0000ffff, 0x0000ffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xcddde293, 0xcddde293, 0xcddde294, 0xcddde293, 0x5f800000, 0x5f7fffff, 0x5f7fffff, 0x5f800000, 0xcddde293, 0xcddde293, 0xcddde294, 0xcddde293, 0x0000fc00, 0x0000fbff, 0x0000fc00, 0x0000fbff}},
    {0xfba0bc5f62ba614dull, {0x00007c00, 0x00007bff, 0x00007bff, 0x00007c00, 0x0000fc00, 0x0000fbff, 0x0000fc00, 0x0000fbff, 0xff800000, 0xff7fffff, 0xff800000, 0xff7fffff, 0x4ec574c3, 0x4ec574c2, 0x4ec574c2, 0x4ec574c3, 0x5f7ba0bc, 0x5f7ba0bc, 0x5f7ba0bc, 0x5f7ba0bd, 0xdc8be874, 0xdc8be874, 0xdc8be875, 0xdc8be874, 0x0000fc00, 0x0000fbff, 0x0000fc00, 0x0000fbff}},
    {0xfffffff84a6450d5ull, {0x00007c00, 0x00007bff, 0x00007bff, 0x00007c00, 0x0000ffff, 0x0000ffff, 0x0000ffff, 0x0000ffff, 0xffffffc2, 0xffffffc2, 0xffffffc2, 0xffffffc2, 0x4e94c8a2, 0x4e94c8a1, 0x4e94c8a1, 0x4e94c8a2, 0x5f800000, 0x5f7fffff, 0x5f7fffff, 0x5f800000, 0xd0f6b376, 0xd0f6b375, 0xd0f6b376, 0xd0f6b375, 0x0000fc00, 0x0000fbff, 0x0000fc00, 0x0000fbff}},
  };
  auto m = ptx::parse(kPtx);
  MemoryManager mem{1 << 20};
  const uint64_t out = mem.alloc(28 * 4);
  DeviceProfile prof = load_gpu("nvidia/a10");
  LaunchConfig cfg;
  std::vector<uint8_t> pa(8), va(8);
  std::memcpy(pa.data(), &out, 8);
  for (const Row& row : rows) {
    std::memcpy(va.data(), &row.in, 8);
    exec::launch(m.entries[0], cfg, {pa, va}, mem, prof);
    std::array<uint32_t, 28> got{};
    mem.read(out, got.data(), 28 * 4);
    for (int j = 0; j < 28; ++j) VCHECK_EQ(got[j], row.want[j]);
  }
}

// dp4a is the four-way byte dot product quantized inference is built on, so a
// wrong answer here corrupts every quantized matmul while still producing
// plausible-looking output. Concrete values, checked by hand.
VTEST(dp4a_signed_and_unsigned) {
  const char* kPtx = R"(
.version 8.3
.target sm_86
.address_size 64
.visible .entry dp(.param .u64 p, .param .u32 av, .param .u32 bv, .param .u32 cv)
{
  .reg .b32 %r<8>;
  .reg .b64 %rd<4>;
  ld.param.u64 %rd1, [p];
  ld.param.u32 %r1, [av];
  ld.param.u32 %r2, [bv];
  ld.param.u32 %r3, [cv];
  cvta.to.global.u64 %rd2, %rd1;
  dp4a.u32.u32 %r4, %r1, %r2, %r3;
  st.global.u32 [%rd2], %r4;
  dp4a.s32.s32 %r5, %r1, %r2, %r3;
  st.global.u32 [%rd2+4], %r5;
  ret;
}
)";
  auto m = ptx::parse(kPtx);
  MemoryManager mem{1 << 20};
  const uint64_t out = mem.alloc(8);
  DeviceProfile prof = load_gpu("nvidia/a10");
  LaunchConfig cfg;
  cfg.grid = {1, 1, 1};
  cfg.block = {1, 1, 1};
  auto run = [&](uint32_t a, uint32_t b, uint32_t c) {
    std::vector<uint8_t> pa(8), aa(4), ba(4), ca(4);
    std::memcpy(pa.data(), &out, 8);
    std::memcpy(aa.data(), &a, 4);
    std::memcpy(ba.data(), &b, 4);
    std::memcpy(ca.data(), &c, 4);
    exec::launch(m.entries[0], cfg, {pa, aa, ba, ca}, mem, prof);
    uint32_t got[2] = {0, 0};
    mem.read(out, got, 8);
    return std::pair<uint32_t, int32_t>{got[0], static_cast<int32_t>(got[1])};
  };

  // bytes of a = 4,3,2,1 ; bytes of b = 1,1,1,1 -> 4+3+2+1 = 10
  auto r1 = run(0x01020304u, 0x01010101u, 0);
  VCHECK_EQ(r1.first, 10u);
  VCHECK_EQ(r1.second, 10);

  // a = all 0xFF. Unsigned that is 255 each: 255*4 = 1020.
  // Signed it is -1 each: -1*4 = -4.
  auto r2 = run(0xFFFFFFFFu, 0x01010101u, 0);
  VCHECK_EQ(r2.first, 1020u);
  VCHECK_EQ(r2.second, -4);

  // The accumulator is added in.
  auto r3 = run(0x01020304u, 0x01010101u, 7);
  VCHECK_EQ(r3.first, 17u);
  VCHECK_EQ(r3.second, 17);

  // Larger products: bytes 2,2,2,2 against 3,3,3,3 -> 4 * 6 = 24
  auto r4 = run(0x02020202u, 0x03030303u, 0);
  VCHECK_EQ(r4.first, 24u);
  mem.free(out);
}

// A signed narrow load sign-extends into the destination register. Masking to
// the type width instead turns -1 into 255, and the cvt that follows reads the
// positive number: that is how a quantized weight of -1 became +255 and
// corrupted every dequantized tensor while still looking like a plain copy.
VTEST(signed_narrow_loads_sign_extend) {
  const char* kPtx = R"(
.version 8.3
.target sm_86
.address_size 64
.visible .entry ldsext(.param .u64 src, .param .u64 dst)
{
  .reg .b16 %rs<4>;
  .reg .b32 %r<6>;
  .reg .f32 %f<4>;
  .reg .b64 %rd<6>;
  ld.param.u64 %rd1, [src];
  ld.param.u64 %rd2, [dst];
  cvta.to.global.u64 %rd3, %rd1;
  cvta.to.global.u64 %rd4, %rd2;
  ld.global.s8 %rs1, [%rd3];        // signed byte
  cvt.rn.f32.s16 %f1, %rs1;         // must see the negative value
  st.global.f32 [%rd4], %f1;
  ld.global.s16 %rs2, [%rd3+2];     // signed halfword
  cvt.s32.s16 %r1, %rs2;
  st.global.u32 [%rd4+4], %r1;
  ld.global.u8 %rs3, [%rd3];        // unsigned stays zero-extended
  cvt.u32.u16 %r2, %rs3;
  st.global.u32 [%rd4+8], %r2;
  ret;
}
)";
  auto m = ptx::parse(kPtx);
  MemoryManager mem{1 << 20};
  const uint64_t src = mem.alloc(16), dst = mem.alloc(16);
  // byte 0 = -1 (0xFF); halfword at +2 = -1000
  uint8_t in[8] = {0xFF, 0x00, 0x00, 0x00, 0, 0, 0, 0};
  int16_t neg = -1000;
  std::memcpy(in + 2, &neg, 2);
  mem.write(src, in, 8);
  DeviceProfile prof = load_gpu("nvidia/a10");
  LaunchConfig cfg;
  cfg.grid = {1, 1, 1};
  cfg.block = {1, 1, 1};
  std::vector<uint8_t> a0(8), a1(8);
  std::memcpy(a0.data(), &src, 8);
  std::memcpy(a1.data(), &dst, 8);
  exec::launch(m.entries[0], cfg, {a0, a1}, mem, prof);

  float as_float = 0.0f;
  int32_t as_int = 0;
  uint32_t unsigned_byte = 0;
  mem.read(dst, &as_float, 4);
  mem.read(dst + 4, &as_int, 4);
  mem.read(dst + 8, &unsigned_byte, 4);
  VCHECK_EQ(as_float, -1.0f);       // not 255.0
  VCHECK_EQ(as_int, -1000);
  VCHECK_EQ(unsigned_byte, 255u);   // ld.u8 must NOT sign-extend
  mem.free(src);
  mem.free(dst);
}

// Registers are 32 or 64 bits wide, but an operand type can be narrower. Bits
// above the operand's width belong to whatever the register held before and
// must take no part: shr.u16 of 0xFFFFFFFF shifts 0xFFFF, and shr.s16 takes its
// sign from bit 15. Treating every non-64-bit type as 32-bit got both wrong.
VTEST(narrow_integer_ops_use_their_own_width) {
  const char* kPtx = R"(
.version 8.3
.target sm_86
.address_size 64
.visible .entry nw(.param .u64 p)
{
  .reg .b16 %rs<8>;
  .reg .b32 %r<8>;
  .reg .b64 %rd<4>;
  .reg .pred %p<4>;
  ld.param.u64 %rd1, [p];
  cvta.to.global.u64 %rd2, %rd1;
  mov.u32 %r1, -1;              // register holds 0xFFFFFFFF
  cvt.u16.u32 %rs1, %r1;        // as a 16-bit value that is 0xFFFF
  shr.u16 %rs2, %rs1, 4;        // must be 0x0FFF, not 0xFFFF
  cvt.u32.u16 %r2, %rs2;
  st.global.u32 [%rd2], %r2;
  shr.s16 %rs3, %rs1, 4;        // sign from bit 15: -1 >> 4 = -1
  cvt.s32.s16 %r3, %rs3;
  st.global.u32 [%rd2+4], %r3;
  mov.u32 %r4, 32768;           // 0x8000: negative as s16, positive as s32
  cvt.u16.u32 %rs4, %r4;
  setp.lt.s16 %p1, %rs4, 0;
  selp.b32 %r5, 1, 0, %p1;
  st.global.u32 [%rd2+8], %r5;  // must be 1
  ret;
}
)";
  auto m = ptx::parse(kPtx);
  MemoryManager mem{1 << 20};
  const uint64_t out = mem.alloc(16);
  DeviceProfile prof = load_gpu("nvidia/a10");
  LaunchConfig cfg;
  cfg.grid = {1, 1, 1};
  cfg.block = {1, 1, 1};
  std::vector<uint8_t> arg(8);
  std::memcpy(arg.data(), &out, 8);
  exec::launch(m.entries[0], cfg, {arg}, mem, prof);
  uint32_t shr_u = 0, shr_s = 0, is_neg = 0;
  mem.read(out, &shr_u, 4);
  mem.read(out + 4, &shr_s, 4);
  mem.read(out + 8, &is_neg, 4);
  VCHECK_EQ(shr_u, 0x0FFFu);
  VCHECK_EQ(static_cast<int32_t>(shr_s), -1);
  VCHECK_EQ(is_neg, 1u);
  mem.free(out);
}

// The "i" rounding modes round to an integral value while keeping the float
// type: cvt.rpi.f32.f32 is ceilf. Treating them as the bare .rm/.rp float
// rounding modes made ceilf, floorf and truncf return their argument, and
// roundf return x + 0.5 -- the rounding step was simply absent.
VTEST(integral_cvt_rounding_modes_round) {
  const char* kPtx = R"(
.version 8.3
.target sm_86
.address_size 64
.visible .entry rnd(.param .u64 p, .param .f32 v)
{
  .reg .f32 %f<8>;
  .reg .b64 %rd<4>;
  ld.param.u64 %rd1, [p];
  ld.param.f32 %f1, [v];
  cvta.to.global.u64 %rd2, %rd1;
  cvt.rpi.f32.f32 %f2, %f1;      // ceil
  st.global.f32 [%rd2], %f2;
  cvt.rmi.f32.f32 %f3, %f1;      // floor
  st.global.f32 [%rd2+4], %f3;
  cvt.rzi.f32.f32 %f4, %f1;      // trunc
  st.global.f32 [%rd2+8], %f4;
  cvt.rni.f32.f32 %f5, %f1;      // nearest, ties to even
  st.global.f32 [%rd2+12], %f5;
  ret;
}
)";
  auto m = ptx::parse(kPtx);
  MemoryManager mem{1 << 20};
  const uint64_t out = mem.alloc(16);
  DeviceProfile prof = load_gpu("nvidia/a10");
  LaunchConfig cfg;
  cfg.grid = {1, 1, 1};
  cfg.block = {1, 1, 1};
  auto run = [&](float v) {
    std::vector<uint8_t> pa(8), va(4);
    std::memcpy(pa.data(), &out, 8);
    std::memcpy(va.data(), &v, 4);
    exec::launch(m.entries[0], cfg, {pa, va}, mem, prof);
    float got[4] = {0, 0, 0, 0};
    mem.read(out, got, 16);
    return std::array<float, 4>{got[0], got[1], got[2], got[3]};
  };

  auto a = run(100.75f);
  VCHECK_EQ(a[0], 101.0f);   // ceil
  VCHECK_EQ(a[1], 100.0f);   // floor
  VCHECK_EQ(a[2], 100.0f);   // trunc
  VCHECK_EQ(a[3], 101.0f);   // nearest

  auto b = run(-100.75f);
  VCHECK_EQ(b[0], -100.0f);
  VCHECK_EQ(b[1], -101.0f);
  VCHECK_EQ(b[2], -100.0f);
  VCHECK_EQ(b[3], -101.0f);

  // Ties go to even, not away from zero.
  auto c = run(2.5f);
  VCHECK_EQ(c[3], 2.0f);
  auto d = run(3.5f);
  VCHECK_EQ(d[3], 4.0f);
  mem.free(out);
}

// redux.sync reduces a value across the participating lanes of a warp and
// gives every one of them the result.
VTEST(redux_sync_reduces_across_the_warp) {
  const char* kPtx = R"(
.version 8.3
.target sm_86
.address_size 64
.visible .entry rdx(.param .u64 p)
{
  .reg .b32 %r<8>;
  .reg .b64 %rd<6>;
  ld.param.u64 %rd1, [p];
  cvta.to.global.u64 %rd2, %rd1;
  mov.u32 %r1, %tid.x;
  redux.sync.add.u32 %r2, %r1, -1;
  redux.sync.max.u32 %r3, %r1, -1;
  redux.sync.min.u32 %r4, %r1, -1;
  mul.wide.u32 %rd3, %r1, 4;
  add.s64 %rd4, %rd2, %rd3;
  st.global.u32 [%rd4], %r2;
  setp.eq.u32 %p1, %r1, 0;
  @%p1 st.global.u32 [%rd2+128], %r3;
  @%p1 st.global.u32 [%rd2+132], %r4;
  ret;
}
)";
  auto m = ptx::parse(kPtx);
  MemoryManager mem{1 << 20};
  const uint64_t out = mem.alloc(256);
  DeviceProfile prof = load_gpu("nvidia/a10");
  LaunchConfig cfg;
  cfg.grid = {1, 1, 1};
  cfg.block = {32, 1, 1};
  std::vector<uint8_t> arg(8);
  std::memcpy(arg.data(), &out, 8);
  exec::launch(m.entries[0], cfg, {arg}, mem, prof);
  // 0 + 1 + ... + 31 = 496, and every lane must see it.
  std::vector<uint32_t> sums(32, 0);
  mem.read(out, sums.data(), 32 * 4);
  for (uint32_t v : sums) VCHECK_EQ(v, 496u);
  uint32_t mx = 0, mn = 0;
  mem.read(out + 128, &mx, 4);
  mem.read(out + 132, &mn, 4);
  VCHECK_EQ(mx, 31u);
  VCHECK_EQ(mn, 0u);
  mem.free(out);
}

// bar.red is a barrier that also produces a value: a predicate reduced across
// every thread in the block. It cannot complete until every warp has arrived,
// so it contributes, waits, and collects on release.
VTEST(bar_red_reduces_across_the_block) {
  const char* kPtx = R"(
.version 8.3
.target sm_86
.address_size 64
.visible .entry br(.param .u64 p, .param .u32 thresh)
{
  .reg .b32 %r<8>;
  .reg .b64 %rd<6>;
  .reg .pred %p<6>;
  ld.param.u64 %rd1, [p];
  ld.param.u32 %r7, [thresh];
  cvta.to.global.u64 %rd2, %rd1;
  mov.u32 %r1, %tid.x;
  setp.lt.u32 %p1, %r1, %r7;      // true for the first `thresh` threads
  bar.red.or.pred %p2, 0, %p1;    // any thread in the block?
  bar.red.and.pred %p3, 0, %p1;   // all threads in the block?
  selp.b32 %r2, 1, 0, %p2;
  selp.b32 %r3, 1, 0, %p3;
  setp.eq.u32 %p4, %r1, 0;
  @%p4 st.global.u32 [%rd2], %r2;
  @%p4 st.global.u32 [%rd2+4], %r3;
  ret;
}
)";
  auto m = ptx::parse(kPtx);
  MemoryManager mem{1 << 20};
  const uint64_t out = mem.alloc(16);
  DeviceProfile prof = load_gpu("nvidia/a10");
  LaunchConfig cfg;
  cfg.grid = {1, 1, 1};
  cfg.block = {128, 1, 1};  // four warps, so the reduction spans warps
  auto run = [&](uint32_t thresh) {
    std::vector<uint8_t> pa(8), ta(4);
    std::memcpy(pa.data(), &out, 8);
    std::memcpy(ta.data(), &thresh, 4);
    exec::launch(m.entries[0], cfg, {pa, ta}, mem, prof);
    uint32_t any = 0, all = 0;
    mem.read(out, &any, 4);
    mem.read(out + 4, &all, 4);
    return std::pair<uint32_t, uint32_t>{any, all};
  };

  // Nobody: neither any nor all.
  auto none = run(0);
  VCHECK_EQ(none.first, 0u);
  VCHECK_EQ(none.second, 0u);
  // One thread, and it is in the first warp: any but not all. This is the case
  // that only works if warps beyond the first also contribute.
  auto one = run(1);
  VCHECK_EQ(one.first, 1u);
  VCHECK_EQ(one.second, 0u);
  // A whole warp's worth, still not the whole block.
  auto warp = run(32);
  VCHECK_EQ(warp.first, 1u);
  VCHECK_EQ(warp.second, 0u);
  // Everyone: both.
  auto every = run(128);
  VCHECK_EQ(every.first, 1u);
  VCHECK_EQ(every.second, 1u);
  mem.free(out);
}

// bar.red in a loop, the shape of CUTLASS's semaphore wait
// (`while (__syncthreads_and(...))`). The first warp released can come round
// and vote again before the others have collected; its vote belongs to the
// next round. Every round here counts all 128 threads, so each thread's sum
// over four rounds is 512. With one shared accumulator the early vote leaked
// into the round the other warps were collecting.
VTEST(bar_red_rounds_do_not_mix_in_a_loop) {
  const char* kPtx = R"(
.version 8.3
.target sm_86
.address_size 64
.visible .entry br(.param .u64 p)
{
  .reg .b32 %r<8>;
  .reg .b64 %rd<6>;
  .reg .pred %p<4>;
  ld.param.u64 %rd1, [p];
  cvta.to.global.u64 %rd2, %rd1;
  mov.u32 %r1, %tid.x;
  mov.u32 %r2, 0;     // round
  mov.u32 %r3, 0;     // sum
  setp.eq.u32 %p1, %r1, %r1;
LOOP:
  bar.red.popc.u32 %r4, 0, %p1;
  add.u32 %r3, %r3, %r4;
  add.u32 %r2, %r2, 1;
  setp.lt.u32 %p2, %r2, 4;
  @%p2 bra LOOP;
  mul.wide.u32 %rd3, %r1, 4;
  add.u64 %rd4, %rd2, %rd3;
  st.global.u32 [%rd4], %r3;
  ret;
}
)";
  auto m = ptx::parse(kPtx);
  MemoryManager mem{1 << 20};
  const uint64_t out = mem.alloc(128 * 4);
  DeviceProfile prof = load_gpu("nvidia/a10");
  LaunchConfig cfg;
  cfg.block = {128, 1, 1};
  std::vector<uint8_t> pa(8);
  std::memcpy(pa.data(), &out, 8);
  exec::launch(m.entries[0], cfg, {pa}, mem, prof);
  for (int t = 0; t < 128; ++t) VCHECK_EQ(mem.load_scalar(out + 4 * t, 4), uint64_t{512});
  mem.free(out);
}

// The same loop with CUTLASS's semaphore-wait shape: only thread 0 fetches,
// from a block nvcc places after the ret, while its warp-mates branch straight
// back to the bar.red. The barrier waits for every live thread, so the warp
// votes only once thread 0 is back. Voting for the partial warp left thread 0
// on its higher-pc path for good, and the loop never ended.
VTEST(bar_red_waits_for_lanes_on_a_higher_pc_path) {
  const char* kPtx = R"(
.version 8.3
.target sm_86
.address_size 64
.visible .entry br(.param .u64 p)
{
  .reg .b32 %r<8>;
  .reg .b64 %rd<6>;
  .reg .pred %p<5>;
  ld.param.u64 %rd1, [p];
  cvta.to.global.u64 %rd2, %rd1;
  mov.u32 %r1, %tid.x;
  mov.u32 %r2, 0;     // rounds
  mov.u32 %r5, 0;     // thread 0's fetches
LOOP:
  setp.lt.u32 %p1, %r5, 3;
  bar.red.and.pred %p2, 0, %p1;
  @!%p2 bra DONE;
  add.u32 %r2, %r2, 1;
  setp.gt.u32 %p3, %r1, 0;
  @%p3 bra LOOP;
  bra.uni FETCH;
DONE:
  mad.lo.u32 %r6, %r5, 100, %r2;
  mul.wide.u32 %rd3, %r1, 4;
  add.u64 %rd4, %rd2, %rd3;
  st.global.u32 [%rd4], %r6;
  ret;
FETCH:
  add.u32 %r5, %r5, 1;
  bra.uni LOOP;
}
)";
  auto m = ptx::parse(kPtx);
  MemoryManager mem{1 << 20};
  const uint64_t out = mem.alloc(64 * 4);
  DeviceProfile prof = load_gpu("nvidia/a10");
  LaunchConfig cfg;
  cfg.block = {64, 1, 1};
  cfg.max_steps = 100000;
  std::vector<uint8_t> pa(8);
  std::memcpy(pa.data(), &out, 8);
  exec::launch(m.entries[0], cfg, {pa}, mem, prof);
  VCHECK_EQ(mem.load_scalar(out, 4), uint64_t{303});
  for (int t = 1; t < 64; ++t) VCHECK_EQ(mem.load_scalar(out + 4 * t, 4), uint64_t{3});
  mem.free(out);
}

// bar.red on the other fifteen barriers, with a thread count: two pairs of
// warps reduce on barriers of their own at the same time, the barrier comes
// from a register, and each pair sees only its own threads' votes. Then a
// guarded one that the last warp skips, completed by the other three.
VTEST(bar_red_on_named_barriers_with_a_thread_count) {
  const char* kPtx = R"(
.version 8.3
.target sm_86
.address_size 64
.visible .entry br(.param .u64 p)
{
  .reg .b32 %r<12>;
  .reg .b64 %rd<6>;
  .reg .pred %p<8>;
  ld.param.u64 %rd1, [p];
  cvta.to.global.u64 %rd2, %rd1;
  mov.u32 %r1, %tid.x;
  shr.u32 %r2, %r1, 6;          // 0 for warps 0-1, 1 for warps 2-3
  add.u32 %r3, %r2, 3;          // barrier 3 or 4
  setp.lt.u32 %p1, %r1, 40;     // 40 of warps 0-1's threads
  setp.ge.u32 %p2, %r1, 100;    // 28 of warps 2-3's
  or.pred %p3, %p1, %p2;
  bar.red.popc.u32 %r4, %r3, 64, %p3;
  shr.u32 %r5, %r1, 5;
  setp.lt.u32 %p4, %r5, 3;      // warps 0-2 take the guarded one
  setp.lt.u32 %p5, %r1, 96;
  mov.u32 %r6, 7;
  @%p4 bar.red.and.pred %p6, 5, 96, %p5;
  @%p4 selp.u32 %r6, 1, 0, %p6;
  @%p4 bar.red.or.pred %p7, 6, 96, !%p5;
  @%p4 selp.u32 %r7, 1, 0, %p7;
  @!%p4 mov.u32 %r7, 7;
  mul.wide.u32 %rd3, %r1, 12;
  add.u64 %rd4, %rd2, %rd3;
  st.global.u32 [%rd4], %r4;
  st.global.u32 [%rd4+4], %r6;
  st.global.u32 [%rd4+8], %r7;
  ret;
}
)";
  auto m = ptx::parse(kPtx);
  MemoryManager mem{1 << 20};
  const uint64_t out = mem.alloc(128 * 12);
  DeviceProfile prof = load_gpu("nvidia/a10");
  LaunchConfig cfg;
  cfg.block = {128, 1, 1};
  std::vector<uint8_t> pa(8);
  std::memcpy(pa.data(), &out, 8);
  exec::launch(m.entries[0], cfg, {pa}, mem, prof);
  for (uint64_t t = 0; t < 128; ++t) {
    VCHECK_EQ(mem.load_scalar(out + 12 * t, 4), uint64_t{t < 64 ? 40u : 28u});
    VCHECK_EQ(mem.load_scalar(out + 12 * t + 4, 4), uint64_t{t < 96 ? 1u : 7u});
    VCHECK_EQ(mem.load_scalar(out + 12 * t + 8, 4), uint64_t{t < 96 ? 0u : 7u});
  }
  mem.free(out);
}

// What the ISA leaves undefined is refused rather than guessed: a guard that
// splits a warp, a count that is not whole warps, a barrier past 15.
VTEST(bar_red_refuses_what_the_isa_leaves_undefined) {
  auto kernel = [](const std::string& body) {
    return std::string(kHeader) + R"(
.visible .entry k()
{
  .reg .b32 %r<4>;
  .reg .pred %p<4>;
  mov.u32 %r1, %tid.x;
  setp.lt.u32 %p1, %r1, 16;
)" + body + R"(
  ret;
}
)";
  };
  {
    auto m = ptx::parse(kernel("  @%p1 bar.red.popc.u32 %r2, 1, 32, %p1;"));
    MemoryManager mem{1 << 20};
    DeviceProfile prof = load_gpu("nvidia/a10");
    LaunchConfig cfg;
    cfg.block = {32, 1, 1};
    auto err = VCAPTURE(Error, exec::launch(m.entries[0], cfg, {}, mem, prof));
    VCHECK_CONTAINS(err.what(), "the warp must agree");
  }
  {
    auto m = ptx::parse(kernel("  bar.red.popc.u32 %r2, 1, 48, %p1;"));
    MemoryManager mem{1 << 20};
    DeviceProfile prof = load_gpu("nvidia/a10");
    LaunchConfig cfg;
    cfg.block = {64, 1, 1};
    auto err = VCAPTURE(Error, exec::launch(m.entries[0], cfg, {}, mem, prof));
    VCHECK_CONTAINS(err.what(), "multiple of the warp size");
  }
  {
    auto err = VCAPTURE(Error, ptx::parse(kernel("  bar.red.popc.u32 %r2, 16, %p1;")));
    VCHECK_CONTAINS(err.what(), "barriers 0 to 15");
  }
}

// A bar.sync inside a device function that was not inlined: the warp stops
// in the middle of the callee and the other warps run until they arrive.
// Each thread writes shared memory, the callee's barrier orders the writes
// before the reads, and a thread in another warp reads it back. The callee
// returns a value, and the caller carries on with its own registers intact.
VTEST(bar_sync_inside_a_device_function_yields_to_other_warps) {
  const char* kPtx = R"(
.version 8.3
.target sm_86
.address_size 64
.shared .align 4 .b8 buf[512];
.func (.param .b32 ret) exchange(.param .b32 v)
{
  .reg .b32 %r<8>;
  .reg .b64 %rd<4>;
  ld.param.b32 %r1, [v];
  mov.u32 %r2, %tid.x;
  mov.u32 %r7, buf;
  mad.lo.u32 %r3, %r2, 4, %r7;
  st.shared.u32 [%r3], %r1;
  bar.sync 0;
  xor.b32 %r4, %r2, 64;         // a thread two warps away
  mad.lo.u32 %r5, %r4, 4, %r7;
  ld.shared.u32 %r6, [%r5];
  bar.sync 0;
  st.param.b32 [ret], %r6;
  ret;
}
.visible .entry k(.param .u64 p)
{
  .reg .b32 %r<8>;
  .reg .b64 %rd<6>;
  ld.param.u64 %rd1, [p];
  cvta.to.global.u64 %rd2, %rd1;
  mov.u32 %r1, %tid.x;
  mul.lo.u32 %r2, %r1, 3;
  add.u32 %r7, %r1, 1000;       // live across the call
  {
  .param .b32 a0;
  st.param.b32 [a0], %r2;
  .param .b32 r0;
  call.uni (r0), exchange, (a0);
  ld.param.b32 %r3, [r0];
  }
  {
  .param .b32 a1;
  st.param.b32 [a1], %r3;
  .param .b32 r1;
  call.uni (r1), exchange, (a1);
  ld.param.b32 %r4, [r1];
  }
  mul.wide.u32 %rd3, %r1, 8;
  add.u64 %rd4, %rd2, %rd3;
  st.global.u32 [%rd4], %r3;
  st.global.u32 [%rd4+4], %r7;
  ret;
}
)";
  auto m = ptx::parse(kPtx);
  const ptx::EntryFn* k = nullptr;
  for (const auto& e : m.entries)
    if (e.name == "k") k = &e;
  VCHECK(k != nullptr);
  MemoryManager mem{1 << 20};
  const uint64_t out = mem.alloc(128 * 8);
  DeviceProfile prof = load_gpu("nvidia/a10");
  LaunchConfig cfg;
  cfg.block = {128, 1, 1};
  std::vector<uint8_t> pa(8);
  std::memcpy(pa.data(), &out, 8);
  exec::launch(*k, cfg, {pa}, mem, prof);
  for (uint64_t t = 0; t < 128; ++t) {
    VCHECK_EQ(mem.load_scalar(out + 8 * t, 4), (t ^ 64) * 3);
    VCHECK_EQ(mem.load_scalar(out + 8 * t + 4, 4), t + 1000);
  }
  mem.free(out);
}

// A barrier inside a call that only some of the warp's lanes made can never
// complete for that warp: the others wait in the caller until it returns. The
// ISA leaves it undefined, and it is refused by name rather than hung on.
VTEST(bar_sync_in_a_call_some_lanes_skipped_is_refused) {
  const char* kPtx = R"(
.version 8.3
.target sm_86
.address_size 64
.func sync_here()
{
  bar.sync 0;
  ret;
}
.visible .entry k()
{
  .reg .b32 %r<4>;
  .reg .pred %p<2>;
  mov.u32 %r1, %tid.x;
  setp.lt.u32 %p1, %r1, 16;
  @!%p1 bra SKIP;
  call.uni sync_here, ();
SKIP:
  ret;
}
)";
  auto m = ptx::parse(kPtx);
  const ptx::EntryFn* k = nullptr;
  for (const auto& e : m.entries)
    if (e.name == "k") k = &e;
  VCHECK(k != nullptr);
  MemoryManager mem{1 << 20};
  DeviceProfile prof = load_gpu("nvidia/a10");
  LaunchConfig cfg;
  cfg.block = {32, 1, 1};
  auto err = VCAPTURE(Error, exec::launch(*k, cfg, {}, mem, prof));
  VCHECK_CONTAINS(err.what(), "needs lanes that did not make the call");
}

// An indirect call whose lanes hold different targets: each target runs for
// its own lanes, each lane gets its own return value back in the one slot,
// and the warp carries on together.
VTEST(an_indirect_call_with_a_target_per_lane_runs_each_target) {
  const char* kPtx = R"(
.version 8.3
.target sm_86
.address_size 64
.func (.param .b32 r) twice(.param .b32 a)
{
  .reg .b32 %r<3>;
  ld.param.b32 %r1, [a];
  shl.b32 %r2, %r1, 1;
  st.param.b32 [r], %r2;
  ret;
}
.func (.param .b32 r) plus100(.param .b32 a)
{
  .reg .b32 %r<3>;
  ld.param.b32 %r1, [a];
  add.u32 %r2, %r1, 100;
  st.param.b32 [r], %r2;
  ret;
}
.func (.param .b32 r) negate(.param .b32 a)
{
  .reg .b32 %r<3>;
  ld.param.b32 %r1, [a];
  neg.s32 %r2, %r1;
  st.param.b32 [r], %r2;
  ret;
}
.global .align 8 .u64 table[3] = {twice, plus100, negate};
.visible .entry k(.param .u64 p)
{
  .reg .b32 %r<8>;
  .reg .b64 %rd<10>;
  ld.param.u64 %rd1, [p];
  cvta.to.global.u64 %rd2, %rd1;
  mov.u32 %r1, %tid.x;
  rem.u32 %r2, %r1, 3;
  mov.u64 %rd3, table;
  mul.wide.u32 %rd4, %r2, 8;
  add.u64 %rd5, %rd3, %rd4;
  ld.global.u64 %rd6, [%rd5];
  {
  .param .b32 a0;
  st.param.b32 [a0], %r1;
  .param .b32 r0;
  proto: .callprototype (.param .b32 _) _ (.param .b32 _);
  call (r0), %rd6, (a0), proto;
  ld.param.b32 %r3, [r0];
  }
  activemask.b32 %r4;
  mul.wide.u32 %rd7, %r1, 8;
  add.u64 %rd8, %rd2, %rd7;
  st.global.u32 [%rd8], %r3;
  st.global.u32 [%rd8+4], %r4;
  ret;
}
)";
  // Through the runtime, which places the module's globals: the table's
  // initialiser is a list of function addresses.
  runtime::Runtime rt(load_gpu("nvidia/a10"));
  auto& dev = rt.device(0);
  uint64_t mod = dev.load_module(kPtx);
  const ptx::EntryFn* fn = dev.get_function(mod, "k");
  uint64_t out = dev.memory().alloc(32 * 8);
  LaunchConfig cfg;
  cfg.block = {32, 1, 1};
  dev.launch(*fn, cfg, {arg_u64(out)}, dev.symbols(mod));
  for (uint32_t t = 0; t < 32; ++t) {
    const uint32_t want = t % 3 == 0 ? 2 * t : t % 3 == 1 ? t + 100 : static_cast<uint32_t>(-static_cast<int32_t>(t));
    VCHECK_EQ(dev.memory().load_scalar(out + 8 * t, 4), uint64_t{want});
    VCHECK_EQ(dev.memory().load_scalar(out + 8 * t + 4, 4), uint64_t{0xffffffffu});
  }
}

// ---- cp.async ----
//
// The instruction's whole meaning is that the copy is *not* finished when it
// issues. A test that only checked the data arrives would pass just as well
// against a plain synchronous copy and prove nothing, so these pin the timing.

VTEST(cp_async_lands_only_after_the_wait) {
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 src, .param .u64 out)
{
    .reg .b32 %r<8>;
    .reg .b64 %rd<8>;
    .shared .align 16 .b8 tile[16];
    ld.param.u64 %rd1, [src];
    cvta.to.global.u64 %rd2, %rd1;
    ld.param.u64 %rd3, [out];
    cvta.to.global.u64 %rd4, %rd3;
    mov.u32 %r1, tile;
    mov.u32 %r6, 0xAAAAAAAA;
    st.shared.u32 [%r1], %r6;                 // poison the destination
    cp.async.cg.shared.global [%r1], [%rd2], 16;
    cp.async.commit_group;
    ld.shared.u32 %r2, [%r1];                 // before the wait: still poison
    st.global.u32 [%rd4], %r2;
    cp.async.wait_group 0;
    ld.shared.u32 %r3, [%r1];                 // after the wait: the copy
    st.global.u32 [%rd4+4], %r3;
    ld.shared.u32 %r4, [%r1+12];
    st.global.u32 [%rd4+8], %r4;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t src = e.mem.alloc(16), out = e.mem.alloc(16);
  for (int i = 0; i < 4; ++i) e.mem.store_scalar(src + 4 * i, 4, 0x11111111ull * (i + 1));
  exec::launch(m.entries[0], LaunchConfig{}, {arg_u64(src), arg_u64(out)}, e.mem, e.prof);
  VCHECK_EQ(e.mem.load_scalar(out, 4), uint64_t{0xAAAAAAAA});      // not yet copied
  VCHECK_EQ(e.mem.load_scalar(out + 4, 4), uint64_t{0x11111111});  // after the wait
  VCHECK_EQ(e.mem.load_scalar(out + 8, 4), uint64_t{0x44444444});  // all 16 bytes
}

VTEST(cp_async_wait_group_keeps_later_groups_pending) {
  // Two groups, waiting with one still allowed outstanding: the first must have
  // landed and the second must not. This is the double-buffering pattern every
  // tiled kernel is built on.
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 src, .param .u64 out)
{
    .reg .b32 %r<8>;
    .reg .b64 %rd<8>;
    .shared .align 16 .b8 tile[32];
    ld.param.u64 %rd1, [src];
    cvta.to.global.u64 %rd2, %rd1;
    ld.param.u64 %rd3, [out];
    cvta.to.global.u64 %rd4, %rd3;
    mov.u32 %r1, tile;
    mov.u32 %r6, 0xAAAAAAAA;
    mov.u32 %r7, 0xBBBBBBBB;
    st.shared.u32 [%r1], %r6;
    st.shared.u32 [%r1+16], %r7;
    cp.async.ca.shared.global [%r1], [%rd2], 4;
    cp.async.commit_group;
    cp.async.ca.shared.global [%r1+16], [%rd2+4], 4;
    cp.async.commit_group;
    cp.async.wait_group 1;
    ld.shared.u32 %r2, [%r1];
    st.global.u32 [%rd4], %r2;
    ld.shared.u32 %r3, [%r1+16];
    st.global.u32 [%rd4+4], %r3;
    cp.async.wait_all;
    ld.shared.u32 %r4, [%r1+16];
    st.global.u32 [%rd4+8], %r4;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t src = e.mem.alloc(16), out = e.mem.alloc(16);
  e.mem.store_scalar(src, 4, 0x11111111u);
  e.mem.store_scalar(src + 4, 4, 0x22222222u);
  exec::launch(m.entries[0], LaunchConfig{}, {arg_u64(src), arg_u64(out)}, e.mem, e.prof);
  VCHECK_EQ(e.mem.load_scalar(out, 4), uint64_t{0x11111111});      // group 0 landed
  VCHECK_EQ(e.mem.load_scalar(out + 4, 4), uint64_t{0xBBBBBBBB});  // group 1 pending
  VCHECK_EQ(e.mem.load_scalar(out + 8, 4), uint64_t{0x22222222});  // wait_all drains it
}

VTEST(cp_async_empty_groups_count_toward_wait_group) {
  // A commit with nothing issued still makes a group -- empty, and trivially
  // complete, but one of the "N most recent" that wait_group N may leave
  // pending. Here the real group is older than one empty group, so
  // wait_group 1 must land it. Dropping empty groups kept it pending, and a
  // CUTLASS multistage mainloop whose masked-off threads commit empty groups
  // read stale stages.
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 src, .param .u64 out)
{
    .reg .b32 %r<8>;
    .reg .b64 %rd<8>;
    .shared .align 16 .b8 tile[16];
    ld.param.u64 %rd1, [src];
    cvta.to.global.u64 %rd2, %rd1;
    ld.param.u64 %rd3, [out];
    cvta.to.global.u64 %rd4, %rd3;
    mov.u32 %r1, tile;
    mov.u32 %r6, 0xAAAAAAAA;
    st.shared.u32 [%r1], %r6;
    cp.async.ca.shared.global [%r1], [%rd2], 4;
    cp.async.commit_group;
    cp.async.commit_group;                    // empty
    cp.async.wait_group 1;
    ld.shared.u32 %r2, [%r1];
    st.global.u32 [%rd4], %r2;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t src = e.mem.alloc(16), out = e.mem.alloc(16);
  e.mem.store_scalar(src, 4, 0x11111111u);
  exec::launch(m.entries[0], LaunchConfig{}, {arg_u64(src), arg_u64(out)}, e.mem, e.prof);
  VCHECK_EQ(e.mem.load_scalar(out, 4), uint64_t{0x11111111});
}

VTEST(cp_async_zero_fills_past_the_source_size) {
  // The src-size operand is how a kernel reads a tile that runs off the end of
  // a tensor without branching: the bytes past it read as zero, not as
  // whatever happened to follow it in memory.
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 src, .param .u64 out)
{
    .reg .b32 %r<8>;
    .reg .b64 %rd<8>;
    .shared .align 16 .b8 tile[16];
    ld.param.u64 %rd1, [src];
    cvta.to.global.u64 %rd2, %rd1;
    ld.param.u64 %rd3, [out];
    cvta.to.global.u64 %rd4, %rd3;
    mov.u32 %r1, tile;
    mov.u32 %r5, 4;
    cp.async.cg.shared.global [%r1], [%rd2], 16, %r5;
    cp.async.wait_all;
    ld.shared.u32 %r2, [%r1];
    st.global.u32 [%rd4], %r2;
    ld.shared.u32 %r3, [%r1+4];
    st.global.u32 [%rd4+4], %r3;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t src = e.mem.alloc(16), out = e.mem.alloc(16);
  for (int i = 0; i < 4; ++i) e.mem.store_scalar(src + 4 * i, 4, 0x11111111ull * (i + 1));
  exec::launch(m.entries[0], LaunchConfig{}, {arg_u64(src), arg_u64(out)}, e.mem, e.prof);
  VCHECK_EQ(e.mem.load_scalar(out, 4), uint64_t{0x11111111});  // within src-size
  VCHECK_EQ(e.mem.load_scalar(out + 4, 4), uint64_t{0});       // past it: zero-filled
}

// Eight threads each copy 16 bytes of their own; `extra` is what follows the
// size. Every shared byte starts as 0xAA. Returns what each thread read back.
// %p1 is "the thread's id is odd", %r5 the id, %rd8 a 64-bit cache policy.
static std::vector<uint8_t> cp_async_16(const std::string& hint, const std::string& extra, Env& e) {
  const std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 src, .param .u64 out)
{
    .reg .pred %p<4>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<12>;
    .shared .align 16 .b8 tile[128];
    ld.param.u64 %rd1, [src];
    cvta.to.global.u64 %rd2, %rd1;
    ld.param.u64 %rd3, [out];
    cvta.to.global.u64 %rd4, %rd3;
    mov.u32 %r5, %tid.x;
    shl.b32 %r2, %r5, 4;
    mul.wide.u32 %rd5, %r5, 16;
    add.s64 %rd6, %rd2, %rd5;
    add.s64 %rd7, %rd4, %rd5;
    mov.u64 %rd8, 5;
    mov.u32 %r1, tile;
    add.u32 %r1, %r1, %r2;
    mov.u32 %r6, 0xAAAAAAAA;
    st.shared.u32 [%r1], %r6;
    st.shared.u32 [%r1+4], %r6;
    st.shared.u32 [%r1+8], %r6;
    st.shared.u32 [%r1+12], %r6;
    and.b32 %r7, %r5, 1;
    setp.eq.u32 %p1, %r7, 1;
    cp.async.cg.shared.global)" + hint + " [%r1], [%rd6], 16" + extra + R"(;
    cp.async.wait_all;
    ld.shared.u32 %r10, [%r1];
    ld.shared.u32 %r11, [%r1+4];
    ld.shared.u32 %r12, [%r1+8];
    ld.shared.u32 %r13, [%r1+12];
    st.global.u32 [%rd7], %r10;
    st.global.u32 [%rd7+4], %r11;
    st.global.u32 [%rd7+8], %r12;
    st.global.u32 [%rd7+12], %r13;
    ret;
}
)";
  auto m = ptx::parse(ptx);
  const uint64_t src = e.mem.alloc(128), out = e.mem.alloc(128);
  for (int i = 0; i < 128; ++i) e.mem.store_scalar(src + i, 1, static_cast<uint64_t>(i + 1));
  LaunchConfig cfg;
  cfg.block = {8, 1, 1};
  exec::launch(m.entries[0], cfg, {arg_u64(src), arg_u64(out)}, e.mem, e.prof);
  std::vector<uint8_t> got(128);
  for (int i = 0; i < 128; ++i) got[i] = static_cast<uint8_t>(e.mem.load_scalar(out + i, 1));
  return got;
}

VTEST(cp_async_ignore_src_is_a_predicate_and_copies_zeros_where_it_is_true) {
  // PTX ISA 9.7.10.28.3.1: the optional predicate in src-size's place says
  // whether the source is ignored; ignored, zeros are copied. It was read as
  // the 32-bit register with the predicate's number, a size made of nothing.
  Env e;
  const auto got = cp_async_16("", ", %p1", e);
  for (int t = 0; t < 8; ++t)
    for (int i = 0; i < 16; ++i) VCHECK_EQ(int(got[16 * t + i]), t % 2 ? 0 : 16 * t + i + 1);
}

VTEST(cp_async_copies_any_src_size_up_to_the_copy_size) {
  // src-size is any integer up to cp-size, not a power of two: thread t copies
  // t bytes (0 to 7), then an immediate of 13.
  Env e;
  const auto by_thread = cp_async_16("", ", %r5", e);
  for (int t = 0; t < 8; ++t)
    for (int i = 0; i < 16; ++i) VCHECK_EQ(int(by_thread[16 * t + i]), i < t ? 16 * t + i + 1 : 0);
  const auto imm = cp_async_16("", ", 13", e);
  for (int t = 0; t < 8; ++t)
    for (int i = 0; i < 16; ++i) VCHECK_EQ(int(imm[16 * t + i]), i < 13 ? 16 * t + i + 1 : 0);
}

VTEST(cp_async_cache_policy_is_a_hint_and_not_a_size) {
  // The 64-bit operand of .L2::cache_hint, alone or after src-size or
  // ignore-src, changes no byte. Without the qualifier it is no operand of
  // cp.async, and two of src-size and ignore-src are one too many.
  Env e;
  const auto alone = cp_async_16(".L2::cache_hint", ", %rd8", e);
  for (int i = 0; i < 128; ++i) VCHECK_EQ(int(alone[i]), i + 1);
  const auto with_pred = cp_async_16(".L2::cache_hint", ", %p1, %rd8", e);
  for (int i = 0; i < 128; ++i) VCHECK_EQ(int(with_pred[i]), (i / 16) % 2 ? 0 : i + 1);
  const auto with_size = cp_async_16(".L2::cache_hint", ", 4, %rd8", e);
  for (int i = 0; i < 128; ++i) VCHECK_EQ(int(with_size[i]), i % 16 < 4 ? i + 1 : 0);
  VCHECK_CONTAINS(std::string(VCAPTURE(Error, cp_async_16("", ", %rd8", e)).what()), "src-size is a 32-bit integer");
  VCHECK_CONTAINS(std::string(VCAPTURE(Error, cp_async_16("", ", 4, %p1", e)).what()), "one of src-size and ignore-src");
}

VTEST(movmatrix_transposes_the_warps_8x8_tile) {
  // Element (r,c) = r*8+c, so the transpose is unmistakable: after it, the
  // lane holding row r must hold what column r held.
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<8>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, %tid.x;
    shr.u32 %r2, %r1, 2;          // row = lane / 4
    and.b32 %r3, %r1, 3;          // colpair = lane % 4
    shl.b32 %r4, %r2, 3;          // row * 8
    shl.b32 %r5, %r3, 1;          // colpair * 2
    add.s32 %r6, %r4, %r5;        // low half  = row*8 + colpair*2
    add.s32 %r7, %r6, 1;          // high half = that + 1
    shl.b32 %r7, %r7, 16;
    or.b32 %r6, %r6, %r7;
    movmatrix.sync.aligned.m8n8.trans.b16 %r5, %r6;
    mul.wide.u32 %rd3, %r1, 4;
    add.s64 %rd3, %rd2, %rd3;
    st.global.u32 [%rd3], %r5;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(32 * 4);
  LaunchConfig cfg;
  cfg.block = {32, 1, 1};
  exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  for (uint32_t lane = 0; lane < 32; ++lane) {
    const uint32_t row = lane / 4, colpair = lane % 4;
    const uint64_t got = e.mem.load_scalar(out + lane * 4, 4);
    // d[row][c] = a[c][row] = c*8 + row, for c = colpair*2 and colpair*2+1.
    const uint32_t lo = (colpair * 2) * 8 + row;
    const uint32_t hi = (colpair * 2 + 1) * 8 + row;
    VCHECK_EQ(got & 0xFFFFu, uint64_t{lo});
    VCHECK_EQ((got >> 16) & 0xFFFFu, uint64_t{hi});
  }
}

VTEST(integer_division_by_zero_follows_the_hardware) {
  // PTX leaves this undefined and real GPUs do not trap. VirtualGPU used to,
  // on the reasoning that a div-by-zero is almost always a bug -- but ggml's
  // flash-attention passes zero for a stride its configuration does not use,
  // takes a remainder from it, and throws the answer away. Trapping made those
  // kernels unrunnable over arithmetic that never mattered.
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<8>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, 7;
    mov.u32 %r2, 0;
    div.s32 %r3, %r1, %r2;
    st.global.u32 [%rd2], %r3;
    rem.s32 %r4, %r1, %r2;
    st.global.u32 [%rd2+4], %r4;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(8);
  exec::launch(m.entries[0], LaunchConfig{}, {arg_u64(out)}, e.mem, e.prof);
  // What an RTX 3060 gives: all ones for the quotient and the remainder
  // alike (the remainder was once taken to be the dividend, a guess).
  VCHECK_EQ(e.mem.load_scalar(out, 4), uint64_t{0xFFFFFFFF});
  VCHECK_EQ(e.mem.load_scalar(out + 4, 4), uint64_t{0xFFFFFFFF});
}

VTEST(lane_masks_have_the_values_warp_algorithms_depend_on) {
  // popc(%lanemask_le & mask) is how CUB ranks a lane among its peers. Getting
  // these wrong is not an off-by-one in a number, it is an address.
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<10>;
    .reg .b64 %rd<6>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, %tid.x;
    mul.wide.u32 %rd3, %r1, 20;
    add.s64 %rd4, %rd2, %rd3;
    mov.u32 %r2, %lanemask_eq;
    st.global.u32 [%rd4], %r2;
    mov.u32 %r3, %lanemask_lt;
    st.global.u32 [%rd4+4], %r3;
    mov.u32 %r4, %lanemask_le;
    st.global.u32 [%rd4+8], %r4;
    mov.u32 %r5, %lanemask_gt;
    st.global.u32 [%rd4+12], %r5;
    mov.u32 %r6, %lanemask_ge;
    st.global.u32 [%rd4+16], %r6;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(32 * 20);
  LaunchConfig cfg;
  cfg.block = {32, 1, 1};
  exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  for (uint32_t l = 0; l < 32; ++l) {
    const uint64_t base = out + l * 20;
    const uint32_t eq = 1u << l;
    const uint32_t lt = l == 0 ? 0u : (~0u >> (32 - l));
    const uint32_t le = lt | eq;
    const uint32_t ge = ~0u << l;
    const uint32_t gt = ge & ~eq;
    VCHECK_EQ(e.mem.load_scalar(base, 4), uint64_t{eq});
    VCHECK_EQ(e.mem.load_scalar(base + 4, 4), uint64_t{lt});
    VCHECK_EQ(e.mem.load_scalar(base + 8, 4), uint64_t{le});
    VCHECK_EQ(e.mem.load_scalar(base + 12, 4), uint64_t{gt});
    VCHECK_EQ(e.mem.load_scalar(base + 16, 4), uint64_t{ge});
  }
}

VTEST(ballot_returns_the_lanes_that_voted_not_their_complement) {
  // vote.ballot's negate_src flag had no default initializer, so a ballot with
  // no '!' read whatever was on the stack: usually true, which returned the
  // complement of the mask. Almost nothing noticed, because most uses feed
  // popc or compare against zero and both survive a complement. CUB's radix
  // sort does not -- it ranks a lane with popc(%lanemask_le & ballot), and a
  // complemented ballot ranked every lane zero and stored below its array.
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<8>;
    .reg .b64 %rd<6>;
    .reg .pred %p<4>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, %laneid;
    mul.wide.u32 %rd3, %r1, 12;
    add.s64 %rd4, %rd2, %rd3;
    setp.lt.u32 %p1, %r1, 16;
    vote.sync.ballot.b32 %r2, %p1, -1;
    st.global.u32 [%rd4], %r2;
    setp.eq.s32 %p2, %r1, 0;
    vote.sync.ballot.b32 %r3, %p2, -1;
    st.global.u32 [%rd4+4], %r3;
    vote.sync.ballot.b32 %r4, !%p2, -1;
    st.global.u32 [%rd4+8], %r4;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(32 * 12);
  LaunchConfig cfg;
  cfg.block = {32, 1, 1};
  exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  for (uint32_t l = 0; l < 32; ++l) {
    VCHECK_EQ(e.mem.load_scalar(out + l * 12, 4), uint64_t{0x0000FFFF});
    VCHECK_EQ(e.mem.load_scalar(out + l * 12 + 4, 4), uint64_t{0x00000001});
    VCHECK_EQ(e.mem.load_scalar(out + l * 12 + 8, 4), uint64_t{0xFFFFFFFE});
  }
}

VTEST(activemask_is_the_lanes_still_running) {
  // Half the warp returns early; the rest must see only themselves.
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<6>;
    .reg .b64 %rd<6>;
    .reg .pred %p<3>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, %laneid;
    mul.wide.u32 %rd3, %r1, 4;
    add.s64 %rd4, %rd2, %rd3;
    setp.lt.u32 %p1, %r1, 16;
    @%p1 bra DONE;
    activemask.b32 %r2;
    st.global.u32 [%rd4], %r2;
DONE:
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(32 * 4);
  LaunchConfig cfg;
  cfg.block = {32, 1, 1};
  exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  for (uint32_t l = 16; l < 32; ++l)
    VCHECK_EQ(e.mem.load_scalar(out + l * 4, 4), uint64_t{0xFFFF0000});
}

VTEST(group_ballots_at_two_sites_rendezvous_and_reach_the_barrier) {
  // Groups of 4 lanes vote with their own mask, but the lanes of one group sit at two copies of the
  // ballot (the compiler tail-duplicates it into both arms of an if). On an RTX 3060 (sm_86, CUDA 13.0)
  // every lane gets its whole group's ballot, and the bar.sync after them is reached. The simulator ran
  // the first copy for its lanes alone, then the barrier found the other lanes parked at a ballot that
  // nothing could complete: "bar.sync cannot be reached by every lane of the warp" (issue #574).
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<12>;
    .reg .b64 %rd<6>;
    .reg .pred %p<6>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, %laneid;
    mul.wide.u32 %rd3, %r1, 4;
    add.s64 %rd4, %rd2, %rd3;
    and.b32 %r2, %r1, 28;
    mov.u32 %r3, 15;
    shl.b32 %r4, %r3, %r2;
    mul.lo.u32 %r5, %r1, 7;
    add.u32 %r5, %r5, 3;
    rem.u32 %r5, %r5, 5;
    setp.gt.u32 %p1, %r5, 1;
    setp.gt.u32 %p2, %r5, 1;
    and.b32 %r6, %r1, 1;
    setp.ne.u32 %p3, %r6, 0;
    @%p3 bra ODD;
    vote.sync.ballot.b32 %r7, %p1, %r4;
    bra.uni JOIN;
ODD:
    vote.sync.ballot.b32 %r7, %p2, %r4;
JOIN:
    st.global.u32 [%rd4], %r7;
    bar.sync 0;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(32 * 4);
  LaunchConfig cfg;
  cfg.block = {32, 1, 1};
  exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  // Card output, lane group by group (probe in the issue's shape, run on the 3060).
  const uint32_t want[8] = {0x0000000d, 0x000000a0, 0x00000500, 0x0000b000,
                            0x00060000, 0x00d00000, 0x0a000000, 0x50000000};
  for (uint32_t l = 0; l < 32; ++l)
    VCHECK_EQ(e.mem.load_scalar(out + l * 4, 4), uint64_t{want[l / 4]});
}

// ---- counters derived from the addresses themselves ----
//
// Every expected number below is worked out by hand from the access pattern,
// not read back from the engine. A counter checked against itself measures
// nothing.

VTEST(coalesced_and_strided_loads_touch_the_sectors_they_should) {
  // 32 lanes x 4 bytes, consecutive: 128 bytes, which is exactly 4 sectors.
  // The same 32 lanes at a 32-byte stride touch a sector each: 32.
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 p, .param .u32 stride)
{
    .reg .b32 %r<6>;
    .reg .b64 %rd<8>;
    ld.param.u64 %rd1, [p];
    cvta.to.global.u64 %rd2, %rd1;
    ld.param.u32 %r2, [stride];
    mov.u32 %r1, %tid.x;
    mul.lo.s32 %r3, %r1, %r2;
    mul.wide.u32 %rd3, %r3, 1;
    add.s64 %rd4, %rd2, %rd3;
    ld.global.u32 %r4, [%rd4];
    st.global.u32 [%rd4], %r4;
    ret;
}
)";
  auto m = ptx::parse(ptx);
  LaunchConfig cfg;
  cfg.block = {32, 1, 1};

  for (uint32_t stride : {4u, 32u}) {
    Env e;
    uint64_t buf = e.mem.alloc(32 * 64);
    std::vector<uint8_t> sarg(4);
    std::memcpy(sarg.data(), &stride, 4);
    auto st = exec::launch(m.entries[0], cfg, {arg_u64(buf), sarg}, e.mem, e.prof);
    // One load and one store, so two requests from one warp.
    VCHECK_EQ(st.global_requests, 2ull);
    const uint64_t want = stride == 4 ? 4ull : 32ull;   // per request
    VCHECK_EQ(st.global_sectors, want * 2);
  }
}

VTEST(shared_bank_conflicts_are_counted_the_way_hardware_serializes) {
  // Shared memory is 32 banks of 4 bytes, so bank = (address/4) % 32.
  //   stride 1 word : lane i -> bank i          -> no conflict
  //   stride 32 words: every lane -> bank 0, all different words -> 32-way,
  //                    which costs 31 extra passes
  //   every lane the same address -> broadcast, no conflict
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u32 stride)
{
    .reg .b32 %r<8>;
    .shared .align 4 .b8 tile[16384];
    ld.param.u32 %r2, [stride];
    mov.u32 %r1, %tid.x;
    mul.lo.s32 %r3, %r1, %r2;
    shl.b32 %r4, %r3, 2;
    mov.u32 %r5, tile;
    add.s32 %r6, %r5, %r4;
    ld.shared.u32 %r7, [%r6];
    ret;
}
)";
  auto m = ptx::parse(ptx);
  LaunchConfig cfg;
  cfg.block = {32, 1, 1};
  struct Case { uint32_t stride; uint64_t conflicts; };
  for (const Case& c : {Case{1, 0}, Case{32, 31}, Case{0, 0}}) {
    Env e;
    std::vector<uint8_t> sarg(4);
    std::memcpy(sarg.data(), &c.stride, 4);
    auto st = exec::launch(m.entries[0], cfg, {sarg}, e.mem, e.prof);
    VCHECK_EQ(st.shared_requests, 1ull);
    VCHECK_EQ(st.shared_bank_conflicts, c.conflicts);
  }
}

VTEST(a_vector_load_is_one_request_over_the_sectors_it_spans) {
  // 32 lanes x 16 bytes consecutive = 512 bytes = 16 sectors, in one
  // instruction. Counting per lane instead would say 32 requests and miss that
  // this is the efficient shape.
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 p)
{
    .reg .b32 %r<8>;
    .reg .b64 %rd<6>;
    ld.param.u64 %rd1, [p];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, %tid.x;
    mul.wide.u32 %rd3, %r1, 16;
    add.s64 %rd4, %rd2, %rd3;
    ld.global.v4.u32 {%r2,%r3,%r4,%r5}, [%rd4];
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t buf = e.mem.alloc(32 * 16);
  LaunchConfig cfg;
  cfg.block = {32, 1, 1};
  auto st = exec::launch(m.entries[0], cfg, {arg_u64(buf)}, e.mem, e.prof);
  VCHECK_EQ(st.global_requests, 1ull);
  VCHECK_EQ(st.global_sectors, 16ull);
}

VTEST(counters_survive_the_merge_across_host_threads) {
  // A launch of one block returns its statistics directly; more than one block
  // splits across host threads and folds the totals together at the end. The
  // fold used to name each field by hand, so a counter added without touching
  // it read zero -- every single-block test passed while a real kernel
  // reported nothing. This runs enough blocks to take the threaded path.
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 p)
{
    .reg .b32 %r<12>;
    .reg .b64 %rd<8>;
    .shared .align 4 .b8 tile[256];
    ld.param.u64 %rd1, [p];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, %tid.x;
    mov.u32 %r2, %ctaid.x;
    shl.b32 %r3, %r2, 5;
    add.s32 %r4, %r3, %r1;
    mul.wide.u32 %rd3, %r4, 4;
    add.s64 %rd4, %rd2, %rd3;
    ld.global.u32 %r5, [%rd4];
    mov.u32 %r6, tile;
    shl.b32 %r7, %r1, 2;
    add.s32 %r8, %r6, %r7;
    st.shared.u32 [%r8], %r5;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  const uint32_t nblocks = 64;
  uint64_t buf = e.mem.alloc(nblocks * 32 * 4);
  LaunchConfig cfg;
  cfg.block = {32, 1, 1};
  cfg.grid = {nblocks, 1, 1};
  auto st = exec::launch(m.entries[0], cfg, {arg_u64(buf)}, e.mem, e.prof);
  VCHECK_EQ(st.blocks, uint64_t{nblocks});
  // One coalesced global load per block: 32 lanes x 4 bytes = 4 sectors each.
  VCHECK_EQ(st.global_requests, uint64_t{nblocks});
  VCHECK_EQ(st.global_sectors, uint64_t{nblocks} * 4);
  // One conflict-free shared store per block.
  VCHECK_EQ(st.shared_requests, uint64_t{nblocks});
  VCHECK_EQ(st.shared_bank_conflicts, 0ull);
}

VTEST(the_instruction_classes_partition_the_instructions) {
  // The interesting property is not what any one class counts but that they
  // partition: a classifier that silently drops a case looks exactly like one
  // that works, until the totals are compared. This kernel deliberately
  // touches every class.
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 p)
{
    .reg .b32 %r<12>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<8>;
    .reg .f64 %fd<4>;
    .reg .pred %pr<4>;
    .shared .align 4 .b8 tile[256];
    ld.param.u64 %rd1, [p];              // memory
    cvta.to.global.u64 %rd2, %rd1;       // bit convert
    mov.u32 %r1, %tid.x;                 // misc
    mul.wide.u32 %rd3, %r1, 4;           // integer
    add.s64 %rd4, %rd2, %rd3;            // integer
    ld.global.f32 %f1, [%rd4];           // memory
    add.f32 %f2, %f1, 0f3F800000;        // fp32
    fma.rn.f32 %f3, %f2, %f2, %f1;       // fp32
    cvt.f64.f32 %fd1, %f3;               // bit convert
    add.f64 %fd2, %fd1, %fd1;            // fp64
    cvt.rn.f32.f64 %f4, %fd2;            // bit convert
    setp.gt.f32 %pr1, %f4, 0f00000000;   // misc
    selp.f32 %f5, %f4, %f3, %pr1;        // misc
    st.global.f32 [%rd4], %f5;           // memory
    ret;                                 // control
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t buf = e.mem.alloc(32 * 4);
  LaunchConfig cfg;
  cfg.block = {32, 1, 1};
  auto st = exec::launch(m.entries[0], cfg, {arg_u64(buf)}, e.mem, e.prof);

  uint64_t sum = 0;
  for (size_t i = 0; i < static_cast<size_t>(exec::InstClass::Count); ++i)
    sum += st.inst_by_class[i];
  VCHECK_EQ(sum, st.thread_instructions);

  // And the classes that must be non-zero for this kernel actually are, so a
  // classifier that put everything in Misc would not pass by summing right.
  const auto at = [&](exec::InstClass c) { return st.inst_by_class[static_cast<size_t>(c)]; };
  VCHECK(at(exec::InstClass::Fp32) > 0);
  VCHECK(at(exec::InstClass::Fp64) > 0);
  VCHECK(at(exec::InstClass::Integer) > 0);
  VCHECK(at(exec::InstClass::BitConvert) > 0);
  VCHECK(at(exec::InstClass::Memory) > 0);
  VCHECK(at(exec::InstClass::Control) > 0);
  VCHECK(at(exec::InstClass::Misc) > 0);
  VCHECK_EQ(at(exec::InstClass::Tensor), 0ull);   // this kernel has none
}

VTEST(tensor_instructions_are_counted_once_per_warp) {
  // An mma is one instruction the warp issues together. Counting per lane
  // would report 32 for something that happened once, which is the number
  // people would then divide by to get tensor-core throughput.
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<12>;
    .reg .f32 %f<8>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, 0;
    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    mov.f32 %f3, 0f00000000;
    mov.f32 %f4, 0f00000000;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f1,%f2,%f3,%f4}, {%r1,%r1,%r1,%r1}, {%r1,%r1}, {%f1,%f2,%f3,%f4};
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f1,%f2,%f3,%f4}, {%r1,%r1,%r1,%r1}, {%r1,%r1}, {%f1,%f2,%f3,%f4};
    st.global.f32 [%rd2], %f1;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(64);
  LaunchConfig cfg;
  cfg.block = {32, 1, 1};   // exactly one warp
  auto st = exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  VCHECK_EQ(st.tensor_instructions, 2ull);                                   // per warp
  VCHECK_EQ(st.inst_by_class[static_cast<size_t>(exec::InstClass::Tensor)],
            2ull * 32);                                                      // per lane
}

// ---- shared-memory race detection ----

static const char* kRaceKernel = R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<12>;
    .reg .b64 %rd<6>;
    .reg .pred %p<3>;
    .shared .align 4 .b8 tile[256];
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, %tid.x;
    mov.u32 %r2, tile;
    // Warp 0 writes word 0; warp 1 reads it. NO bar.sync between them, so
    // which one goes first is not something this program decided.
    setp.gt.u32 %p1, %r1, 31;
    @%p1 bra READER;
    mov.u32 %r3, 7;
    st.shared.u32 [%r2], %r3;
    bra DONE;
READER:
    ld.shared.u32 %r4, [%r2];
    st.global.u32 [%rd2], %r4;
DONE:
    ret;
}
)";

VTEST(the_per_opcode_histogram_counts_every_mnemonic) {
  // Nine classes say a kernel is memory-heavy; this says which instruction
  // made it so. The first attempt at this interned the opcode at two of the
  // parser's dozens of construction sites and counted almost nothing, so the
  // test checks specific mnemonics rather than a non-empty total.
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<8>;
    .reg .b64 %rd<8>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, 1;
    add.s32 %r2, %r1, 1;
    add.s32 %r3, %r2, 1;
    add.s32 %r4, %r3, 1;
    st.global.u32 [%rd2], %r4;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(16);
  LaunchConfig cfg;
  cfg.block = {1, 1, 1};
  auto st = exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  VCHECK_EQ(e.mem.load_scalar(out, 4), uint64_t{4});

  const auto& names = vgpu::ptx::opcode_names();
  auto count_of = [&](const char* mnemonic) -> uint64_t {
    for (size_t i = 1; i < names.size() && i < st.inst_by_opcode.size(); ++i)
      if (names[i] == mnemonic) return st.inst_by_opcode[i];
    return 0;
  };
  VCHECK_EQ(count_of("add"), uint64_t{3});
  VCHECK_EQ(count_of("st"), uint64_t{1});
  VCHECK_EQ(count_of("ret"), uint64_t{1});
  VCHECK_EQ(count_of("cvta"), uint64_t{1});
  // And the histogram sums to the warp-level issue count, which is what makes
  // it comparable with `instructions` rather than a separate accounting.
  uint64_t total = 0;
  for (uint64_t n : st.inst_by_opcode) total += n;
  VCHECK_EQ(total, st.instructions);
}

VTEST(merging_per_thread_counters_folds_the_opcode_histogram_too) {
  // inst_by_opcode is a vector, not a uint64_t, so it sits outside the block
  // that add() walks by reinterpretation. Folding it by hand is the part that
  // is easy to forget -- and forgetting it leaves the histogram reading zero
  // on any multi-threaded launch however carefully it was collected.
  vgpu::exec::LaunchStats a, b;
  a.instructions = 10;
  a.inst_by_opcode = {0, 5, 3};
  b.instructions = 4;
  b.inst_by_opcode = {0, 1, 0, 7};  // longer than a's, so it must grow
  a.add(b);
  VCHECK_EQ(a.instructions, uint64_t{14});
  VCHECK_EQ(a.inst_by_opcode.size(), size_t{4});
  VCHECK_EQ(a.inst_by_opcode[1], uint64_t{6});
  VCHECK_EQ(a.inst_by_opcode[2], uint64_t{3});
  VCHECK_EQ(a.inst_by_opcode[3], uint64_t{7});
}

// ---- scheduler modes ----
//
// A kernel with a read-modify-write race between two warps through *global*
// memory. The shared-memory detector cannot see this one -- it is not shared
// memory -- so the only thing that exposes it is an execution order in which
// the two warps interleave.
//
// Under the deterministic scheduler they never do: a warp runs from one
// barrier to the next without interruption, so warp 0 completes its whole
// read-modify-write before warp 1 starts, and the answer comes out "right"
// every time. That is the failure mode these modes exist for.
static const char* kGlobalRaceKernel = R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<12>;
    .reg .b64 %rd<8>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    // Every thread does a non-atomic increment of the same word, 8 times.
    // With any interleaving at all, updates are lost.
    mov.u32 %r5, 0;
    // A warp's first global store ends its turn (see run_warp_until_yield),
    // which would interleave the warps by itself. A store to another word
    // spends it, so the loop below runs as the deterministic order always ran it.
    st.global.u32 [%rd2+8], %r5;
LOOP:
    ld.global.u32 %r1, [%rd2];
    add.s32 %r2, %r1, 1;
    st.global.u32 [%rd2], %r2;
    add.s32 %r5, %r5, 1;
    setp.lt.u32 %p1, %r5, 8;
    @%p1 bra LOOP;
    ret;
}
)";

static uint64_t run_global_race(Env& e, const ptx::Module& m, vgpu::exec::SchedulerKind kind,
                                uint64_t seed) {
  uint64_t out = e.mem.alloc(16);
  e.mem.store_scalar(out, 4, 0);
  LaunchConfig cfg;
  cfg.block = {64, 1, 1};  // two warps
  cfg.scheduler = kind;
  cfg.scheduler_seed = seed;
  exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  return e.mem.load_scalar(out, 4);
}

// Every thread of a block adds one to the same word in place, as Triton's
// `step += 1` on a one-element tensor does. The warps race by the letter of
// the memory model, but on a card they all issue their loads before the first
// store lands, so the word goes up by one. Run to the end one warp at a time,
// warp k would load what warps 0..k-1 stored and the word would go up by the
// number of warps; a compiled Adam step then used step 8 for its bias
// corrections (the PyTorch sweep's torch.compile optimizer-step check).
VTEST(every_thread_adding_one_to_the_same_word_adds_one_not_one_per_warp) {
  Env e;
  auto m = ptx::parse(std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<4>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    ld.global.u32 %r1, [%rd2];
    add.s32 %r2, %r1, 1;
    st.global.u32 [%rd2], %r2;
    ret;
}
)");
  for (uint32_t threads : {32u, 64u, 256u, 1024u}) {
    uint64_t out = e.mem.alloc(16);
    e.mem.store_scalar(out, 4, 5);
    LaunchConfig cfg;
    cfg.block = {threads, 1, 1};
    exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
    VCHECK_EQ(e.mem.load_scalar(out, 4), uint64_t{6});
  }
}

VTEST(the_same_seed_replays_the_same_execution) {
  // The property the whole mode rests on: a race you cannot re-run is a race
  // you cannot fix.
  Env e;
  auto m = ptx::parse(std::string(kHeader) + kGlobalRaceKernel);
  const uint64_t a = run_global_race(e, m, vgpu::exec::SchedulerKind::Random, 12345);
  const uint64_t b = run_global_race(e, m, vgpu::exec::SchedulerKind::Random, 12345);
  VCHECK_EQ(a, b);
  const uint64_t c = run_global_race(e, m, vgpu::exec::SchedulerKind::Adversarial, 999);
  const uint64_t d = run_global_race(e, m, vgpu::exec::SchedulerKind::Adversarial, 999);
  VCHECK_EQ(c, d);
}

VTEST(an_adversarial_order_loses_updates_the_deterministic_one_does_not) {
  // 64 threads x 8 increments = 512 if every update landed. The deterministic
  // order runs each warp to completion, so within a warp the lanes are
  // lockstep and the two warps do not interleave: it reports one fixed answer.
  // The adversarial order preempts every instruction, so updates are lost --
  // which is what the hardware would also do, and what the fixed order hides.
  Env e;
  auto m = ptx::parse(std::string(kHeader) + kGlobalRaceKernel);
  const uint64_t det = run_global_race(e, m, vgpu::exec::SchedulerKind::Deterministic, 0);
  const uint64_t adv = run_global_race(e, m, vgpu::exec::SchedulerKind::Adversarial, 7);
  VCHECK(adv < det);
}

VTEST(different_seeds_explore_different_orders) {
  // If every seed produced the same answer the mode would be a search in name
  // only. At least one pair out of several must differ.
  Env e;
  auto m = ptx::parse(std::string(kHeader) + kGlobalRaceKernel);
  std::vector<uint64_t> seen;
  for (uint64_t seed = 1; seed <= 12; ++seed)
    seen.push_back(run_global_race(e, m, vgpu::exec::SchedulerKind::Random, seed));
  bool any_differ = false;
  for (size_t i = 1; i < seen.size(); ++i)
    if (seen[i] != seen[0]) any_differ = true;
  VCHECK(any_differ);
}

VTEST(a_race_free_kernel_gives_the_same_answer_under_every_order) {
  // The other half, and the one that keeps the modes honest: reordering must
  // not change a correct program. A scheduler that broke race-free kernels
  // would make every report suspect.
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<8>;
    .reg .b64 %rd<8>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, %tid.x;
    mul.wide.u32 %rd3, %r1, 4;
    add.s64 %rd4, %rd2, %rd3;
    mul.lo.s32 %r2, %r1, 3;
    st.global.u32 [%rd4], %r2;
    ret;
}
)";
  auto check = [&](vgpu::exec::SchedulerKind kind, uint64_t seed) {
    Env e;
    auto m = ptx::parse(ptx);
    uint64_t out = e.mem.alloc(512);
    LaunchConfig cfg;
    cfg.block = {64, 1, 1};
    cfg.scheduler = kind;
    cfg.scheduler_seed = seed;
    exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
    for (uint32_t i = 0; i < 64; ++i)
      VCHECK_EQ(e.mem.load_scalar(out + i * 4, 4), uint64_t{i * 3});
  };
  check(vgpu::exec::SchedulerKind::Deterministic, 0);
  check(vgpu::exec::SchedulerKind::Random, 4242);
  check(vgpu::exec::SchedulerKind::Adversarial, 4242);
}

VTEST(an_unknown_scheduler_name_is_refused_rather_than_defaulted) {
  // Running the default under a name nobody recognises would mean a result
  // that cannot be attributed to an execution order, which is the one thing
  // these modes exist to provide.
  setenv("VGPU_SCHEDULER", "aggressive", 1);
  vgpu::exec::SchedulerKind k = vgpu::exec::SchedulerKind::Deterministic;
  uint64_t seed = 0;
  auto err = VCAPTURE(Error, vgpu::exec::scheduler_from_env(&k, &seed));
  unsetenv("VGPU_SCHEDULER");
  VCHECK(err.code() == Err::InvalidValue);
}

// ---- special registers added for kernels that read them ----

VTEST(clock64_advances_and_never_goes_backwards) {
  // The property kernels actually depend on. A spin-with-a-deadline loop needs
  // the value to move; it does not need it to be a duration, and here it is
  // not one -- see the note at sreg_value().
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<8>;
    .reg .b64 %rd<12>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u64 %rd3, %clock64;
    // Some work between the two reads.
    mov.u32 %r1, 0;
    add.s32 %r1, %r1, 1;
    add.s32 %r1, %r1, 1;
    add.s32 %r1, %r1, 1;
    mov.u64 %rd4, %clock64;
    sub.s64 %rd5, %rd4, %rd3;
    st.global.u64 [%rd2], %rd5;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(16);
  LaunchConfig cfg;
  cfg.block = {1, 1, 1};
  exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  const uint64_t elapsed = e.mem.load_scalar(out, 8);
  VCHECK(elapsed > 0);                 // it advanced
  VCHECK(elapsed < (1ull << 32));      // and did not wrap or go negative
}

VTEST(smid_is_within_the_devices_multiprocessor_count) {
  // A persistent kernel partitions work by %smid, so the values have to be
  // distinct and in range. Round robin over the profile's SM count gives both.
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<8>;
    .reg .b64 %rd<8>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %smid;
    mov.u32 %r3, %nsmid;
    mul.wide.u32 %rd3, %r1, 8;
    add.s64 %rd4, %rd2, %rd3;
    st.global.u32 [%rd4], %r2;
    st.global.u32 [%rd4+4], %r3;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(128);
  LaunchConfig cfg;
  cfg.grid = {8, 1, 1};
  cfg.block = {1, 1, 1};
  exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  const uint64_t sms = e.prof.limits.multiprocessors;
  VCHECK(sms > 0);
  for (uint32_t b = 0; b < 8; ++b) {
    VCHECK_EQ(e.mem.load_scalar(out + b * 8, 4), uint64_t{b % sms});
    VCHECK_EQ(e.mem.load_scalar(out + b * 8 + 4, 4), sms);
  }
}

// A grid larger than the device reuses SMs as blocks finish; the blocks
// resident at once -- a cluster's, at least -- still have distinct %smid
// values, since kernels index per-SM workspace by it.
VTEST(smid_is_distinct_within_a_cluster_of_a_grid_larger_than_the_device) {
  std::string ptx = std::string(kHeader90) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<8>;
    .reg .b64 %rd<8>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %smid;
    mul.wide.u32 %rd3, %r1, 4;
    add.s64 %rd4, %rd2, %rd3;
    st.global.u32 [%rd4], %r2;
    ret;
}
)";
  Env e;
  e.prof = load_gpu("nvidia/h100");
  auto m = ptx::parse(ptx);
  const uint32_t sms = e.prof.limits.multiprocessors, n = 4 * sms;
  const uint64_t out = e.mem.alloc(n * 4);
  LaunchConfig cfg;
  cfg.grid = {n, 1, 1};
  cfg.block = {32, 1, 1};
  cfg.cluster = {4, 1, 1};
  exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  std::vector<uint32_t> smid(n);
  e.mem.read(out, smid.data(), n * 4);
  for (uint32_t c = 0; c < n / 4; ++c)
    for (uint32_t i = 0; i < 4; ++i) {
      VCHECK(smid[4 * c + i] < sms);
      for (uint32_t j = 0; j < i; ++j) VCHECK(smid[4 * c + i] != smid[4 * c + j]);
    }
}

VTEST(the_shared_memory_size_registers_report_what_the_launch_gave) {
  // %dynamic_smem_size is the launch's dynamic bytes; %total_smem_size adds the
  // module's static declarations. Both are known exactly, so there is no reason
  // for a kernel to be refused over them.
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<8>;
    .reg .b64 %rd<8>;
    .shared .align 4 .b8 tile[256];
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, %dynamic_smem_size;
    mov.u32 %r2, %total_smem_size;
    st.global.u32 [%rd2], %r1;
    st.global.u32 [%rd2+4], %r2;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(16);
  LaunchConfig cfg;
  cfg.block = {1, 1, 1};
  cfg.shared_bytes = 512;
  exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  VCHECK_EQ(e.mem.load_scalar(out, 4), uint64_t{512});
  VCHECK_EQ(e.mem.load_scalar(out + 4, 4), uint64_t{512 + 256});
}

// %aggr_smem_size is all the shared memory the block was allocated: its own
// (%total_smem_size: 400 static bytes and 1024 dynamic ones, in 128-byte
// allocation units, 1536) and the driver's reserved KiB. Hopper is the first
// generation that has the register.
VTEST(aggr_smem_size_adds_the_reserved_shared_memory) {
  std::string ptx = std::string(kHeader90) + R"(
.extern .shared .align 16 .b8 dyn[];
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<4>;
    .reg .b64 %rd<4>;
    .shared .align 4 .b8 tile[400];
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, %aggr_smem_size;
    mov.u32 %r2, %total_smem_size;
    mov.u32 %r3, %dynamic_smem_size;
    st.global.u32 [%rd2], %r1;
    st.global.u32 [%rd2+4], %r2;
    st.global.u32 [%rd2+8], %r3;
    ret;
}
)";
  MemoryManager mem{1 << 20};
  DeviceProfile prof = load_gpu("nvidia/h100");
  auto m = ptx::parse(ptx);
  uint64_t out = mem.alloc(16);
  LaunchConfig cfg;
  cfg.block = {1, 1, 1};
  cfg.shared_bytes = 1024;
  exec::launch(m.entries[0], cfg, {arg_u64(out)}, mem, prof);
  VCHECK_EQ(mem.load_scalar(out, 4), uint64_t{1536 + 1024});
  VCHECK_EQ(mem.load_scalar(out + 4, 4), uint64_t{1536});
  VCHECK_EQ(mem.load_scalar(out + 8, 4), uint64_t{1024});
}

// The driver's reserved shared memory, where cooperative_groups keeps the
// scratch for tiles of more than one warp. An RTX 3060 puts it straight after
// the kernel's own shared memory, counted in 128-byte allocation units:
// 400 static bytes and 1024 dynamic ones are 1536, so the region starts
// there, runs 288 bytes to its end and 1 KiB to its cap. It is real memory:
// a store through %reserved_smem_offset_1 reads back.
VTEST(reserved_shared_memory_follows_the_kernels_own) {
  std::string ptx = std::string(kHeader) + R"(
.extern .shared .align 16 .b8 dyn[];
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<12>;
    .reg .b64 %rd<8>;
    .shared .align 4 .b8 tile[400];
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, %reserved_smem_offset_begin;
    mov.u32 %r2, %reserved_smem_offset_end;
    mov.u32 %r3, %reserved_smem_offset_cap;
    mov.u32 %r4, %reserved_smem_offset_0;
    mov.u32 %r5, %reserved_smem_offset_1;
    mov.u32 %r6, %total_smem_size;
    add.u32 %r7, %r5, 1020;          // the last word of the reserved KiB
    st.shared.u32 [%r7], 77;
    ld.shared.u32 %r8, [%r7];
    st.global.u32 [%rd2], %r1;
    st.global.u32 [%rd2+4], %r2;
    st.global.u32 [%rd2+8], %r3;
    st.global.u32 [%rd2+12], %r4;
    st.global.u32 [%rd2+16], %r5;
    st.global.u32 [%rd2+20], %r6;
    st.global.u32 [%rd2+24], %r8;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(32);
  LaunchConfig cfg;
  cfg.block = {1, 1, 1};
  cfg.shared_bytes = 1024;
  exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  const uint64_t want[7] = {1536, 1536 + 0x120, 1536 + 0x400, 1536, 1536, 1536, 77};
  for (int i = 0; i < 7; ++i) VCHECK_EQ(e.mem.load_scalar(out + 4 * i, 4), want[i]);
}

// A kernel that never asks where the reserved region is keeps its shared
// window at exactly what it declared, so an overrun is still an overrun.
VTEST(without_the_registers_a_shared_overrun_is_still_caught) {
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k()
{
    .reg .b32 %r<4>;
    .shared .align 4 .b8 tile[400];
    mov.u32 %r1, tile;
    st.shared.u32 [%r1+400], 1;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  auto err = VCAPTURE(Error, exec::launch(m.entries[0], LaunchConfig{}, {}, e.mem, e.prof));
  VCHECK(err.code() == Err::OutOfBounds);
}

// Before Ampere there is no reserved shared memory, and the registers are
// refused rather than given made-up values.
VTEST(reserved_shared_memory_is_refused_before_ampere) {
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k()
{
    .reg .b32 %r<4>;
    mov.u32 %r1, %reserved_smem_offset_1;
    ret;
}
)";
  auto m = ptx::parse(ptx);
  MemoryManager mem{1 << 20};
  DeviceProfile prof = load_gpu("nvidia/t4");
  auto err = VCAPTURE(Error, exec::launch(m.entries[0], LaunchConfig{}, {}, mem, prof));
  VCHECK_CONTAINS(err.what(), "compute capability 8.0");
}

// Warp 0 spins on a shared flag only warp 1 sets. The warps of a block make
// progress independently, so this finishes on hardware; under the
// deterministic scheduler a turn used to end only at a barrier, and warp 0
// spun until the step budget ran out. A long turn now ends at a loop edge.
VTEST(a_warp_spinning_on_another_warps_flag_lets_it_run) {
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<8>;
    .reg .b64 %rd<4>;
    .reg .pred %p<4>;
    .shared .align 4 .b32 flag;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, %tid.x;
    setp.lt.u32 %p1, %r1, 32;
    @!%p1 bra SET;
    mov.u32 %r3, 0;
SPIN:
    add.u32 %r3, %r3, 1;
    ld.volatile.shared.u32 %r2, [flag];
    setp.eq.u32 %p2, %r2, 0;
    @%p2 bra SPIN;
    setp.eq.u32 %p3, %r1, 0;
    @%p3 st.global.u32 [%rd2], %r2;
    ret;
SET:
    setp.eq.u32 %p3, %r1, 32;
    @%p3 st.volatile.shared.u32 [flag], 42;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(4);
  LaunchConfig cfg;
  cfg.block = {64, 1, 1};
  exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  VCHECK_EQ(e.mem.load_scalar(out, 4), uint64_t{42});
}

VTEST(fp8_e4m3_and_e5m2_are_different_formats) {
  // The two FP8 formats are not one shape with a different bias. e4m3 spends
  // its top exponent on ordinary numbers -- it has NO infinity -- so its
  // largest finite value is 448 and 1000 saturates to it. e5m2 is IEEE-shaped
  // with a wider range, and represents 1000 as 1024 (two mantissa bits).
  //
  // Treating e4m3's top exponent as reserved would cost half its range, and
  // the values that vanish are exactly the large activations FP8 inference is
  // scaled to keep.
  std::string ptx = std::string(kHeader90) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<20>;
    .reg .f32 %f<20>;
    .reg .b64 %rd<6>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.f32 %f1, 0f3F800000;   // 1.0
    mov.f32 %f2, 0f40000000;   // 2.0
    cvt.rn.satfinite.e4m3x2.f32 %r1, %f2, %f1;   // a is the high byte
    st.global.u32 [%rd2], %r1;
    cvt.rn.f16x2.e4m3x2 %r2, %r1;                // and back again
    st.global.u32 [%rd2+4], %r2;
    mov.f32 %f3, 0f447A0000;   // 1000.0
    mov.f32 %f4, 0f00000000;
    cvt.rn.satfinite.e4m3x2.f32 %r3, %f3, %f4;
    cvt.rn.f16x2.e4m3x2 %r4, %r3;
    st.global.u32 [%rd2+8], %r4;
    cvt.rn.satfinite.e5m2x2.f32 %r5, %f3, %f4;
    cvt.rn.f16x2.e5m2x2 %r6, %r5;
    st.global.u32 [%rd2+12], %r6;
    ret;
}
)";
  Env e;
  e.prof = load_gpu("nvidia/h100");
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(32);
  LaunchConfig cfg;
  cfg.block = {1, 1, 1};
  exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  auto half = [](uint16_t h) {
    const uint32_t s = (h >> 15) & 1, ex = (h >> 10) & 0x1F, mn = h & 0x3FF;
    if (ex == 0) return static_cast<float>((s ? -1 : 1) * std::ldexp(static_cast<double>(mn), -24));
    const double v = std::ldexp(static_cast<double>(mn | 0x400), static_cast<int>(ex) - 25);
    return static_cast<float>(s ? -v : v);
  };
  // The packed bytes themselves: e4m3 1.0 is 0x38, 2.0 is 0x40.
  VCHECK_EQ(e.mem.load_scalar(out, 4), uint64_t{0x4038});
  const uint32_t rt = static_cast<uint32_t>(e.mem.load_scalar(out + 4, 4));
  VCHECK_EQ(half(static_cast<uint16_t>(rt & 0xFFFF)), 1.0f);
  VCHECK_EQ(half(static_cast<uint16_t>(rt >> 16)), 2.0f);
  // 1000 saturates in e4m3 and does not in e5m2 -- the whole difference.
  const uint32_t big4 = static_cast<uint32_t>(e.mem.load_scalar(out + 8, 4));
  const uint32_t big5 = static_cast<uint32_t>(e.mem.load_scalar(out + 12, 4));
  VCHECK_EQ(half(static_cast<uint16_t>(big4 >> 16)), 448.0f);
  VCHECK_EQ(half(static_cast<uint16_t>(big5 >> 16)), 1024.0f);
}

VTEST(nan_propagating_min_and_half_atomics) {
  // min.NaN/max.NaN return NaN when either operand is NaN; plain min/max
  // return the other operand, which is fmin/fmax's rule. A clamp written as
  // max.NaN to keep NaNs visible would quietly launder them away if the
  // modifier were dropped, so the two forms are checked against each other.
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<12>;
    .reg .f32 %f<8>;
    .reg .b64 %rd<6>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.f32 %f1, 0f7FC00000;      // NaN
    mov.f32 %f2, 0f40400000;      // 3.0
    min.f32 %f3, %f1, %f2;        // plain: returns 3.0
    min.NaN.f32 %f4, %f1, %f2;    // .NaN: returns NaN
    st.global.f32 [%rd2], %f3;
    st.global.f32 [%rd2+4], %f4;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(16);
  LaunchConfig cfg;
  cfg.block = {1, 1, 1};
  exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  VCHECK_EQ(as_f32(e.mem.load_scalar(out, 4)), 3.0f);
  VCHECK(std::isnan(as_f32(e.mem.load_scalar(out + 4, 4))));
}

VTEST(packed_half_atomics_update_both_channels) {
  // atom.add.f16x2 is one atomic over two independent halves, which is the
  // point of it: a gradient accumulation touches both channels of a half2
  // without racing on two separate atomics. 64 threads each add {1.0, 2.0}.
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<12>;
    .reg .f32 %f<8>;
    .reg .b64 %rd<6>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.f32 %f1, 0f3F800000;      // 1.0
    mov.f32 %f2, 0f40000000;      // 2.0
    cvt.rn.f16x2.f32 %r1, %f2, %f1;   // hi = 2.0, lo = 1.0
    red.global.add.noftz.f16x2 [%rd2], %r1;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(8);
  e.mem.store_scalar(out, 4, 0);
  LaunchConfig cfg;
  cfg.grid = {1, 1, 1};
  cfg.block = {64, 1, 1};
  exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  const uint32_t packed = static_cast<uint32_t>(e.mem.load_scalar(out, 4));
  // f16 has an 11-bit mantissa, so 64 and 128 are both exact.
  auto half_to_float = [](uint16_t h) {
    const uint32_t sign = (h >> 15) & 1, exp = (h >> 10) & 0x1F, man = h & 0x3FF;
    if (exp == 0) return std::ldexp(static_cast<float>(man), -24) * (sign ? -1 : 1);
    const float v = std::ldexp(static_cast<float>(man | 0x400), static_cast<int>(exp) - 25);
    return sign ? -v : v;
  };
  VCHECK_EQ(half_to_float(static_cast<uint16_t>(packed & 0xFFFF)), 64.0f);
  VCHECK_EQ(half_to_float(static_cast<uint16_t>(packed >> 16)), 128.0f);
}

VTEST(bf16_arithmetic_is_bf16_not_f16) {
  // bf16 is not an f16 with a different bias: it has f32's exponent range and
  // a 7-bit mantissa. The distinction is visible at 300.0, which bf16 rounds
  // to 300 exactly but which is well inside f16's range too -- so the value
  // that separates them is one f16 cannot hold at all. 70000 overflows f16 to
  // infinity and is an ordinary bf16.
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<16>;
    .reg .f32 %f<8>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.f32 %f1, 0f477A3000;      // 64099 -- finite in bf16, infinite in f16
    cvt.rn.bf16.f32 %r1, %f1;
    mov.f32 %f2, 0f40000000;      // 2.0
    cvt.rn.bf16.f32 %r2, %f2;
    mul.rn.bf16 %r3, %r1, %r2;    // ~128k, still finite in bf16
    cvt.f32.bf16 %f3, %r3;
    st.global.f32 [%rd2], %f3;
    // packed bf16x2: two independent halves
    mov.f32 %f4, 0f3F800000;      // 1.0
    cvt.rn.bf16.f32 %r4, %f4;
    shl.b32 %r5, %r2, 16;
    or.b32 %r6, %r4, %r5;         // {lo=1.0, hi=2.0}
    add.rn.bf16x2 %r7, %r6, %r6;  // {2.0, 4.0}
    and.b32 %r8, %r7, 65535;
    cvt.f32.bf16 %f5, %r8;
    shr.u32 %r9, %r7, 16;
    cvt.f32.bf16 %f6, %r9;
    st.global.f32 [%rd2+4], %f5;
    st.global.f32 [%rd2+8], %f6;
    // max propagates the non-NaN operand, which fmin/fmax do and < does not
    max.bf16 %r10, %r4, %r2;
    cvt.f32.bf16 %f7, %r10;
    st.global.f32 [%rd2+12], %f7;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(32);
  LaunchConfig cfg;
  cfg.block = {1, 1, 1};
  exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  // 64099 rounds to bf16 as 64256; doubled that is 128512, and it must be
  // finite -- an f16 decode would have made it infinity long before here.
  const float doubled = as_f32(e.mem.load_scalar(out, 4));
  VCHECK(std::isfinite(doubled));
  VCHECK(doubled > 100000.0f && doubled < 160000.0f);
  VCHECK_EQ(as_f32(e.mem.load_scalar(out + 4, 4)), 2.0f);
  VCHECK_EQ(as_f32(e.mem.load_scalar(out + 8, 4)), 4.0f);
  VCHECK_EQ(as_f32(e.mem.load_scalar(out + 12, 4)), 2.0f);
}

VTEST(bfind_elect_and_isspacep) {
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<16>;
    .reg .b64 %rd<8>;
    .reg .pred %p<4>;
    .shared .align 4 .b8 tile[64];
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, 1024;            // bit 10
    bfind.u32 %r2, %r1;
    bfind.shiftamt.u32 %r3, %r1;  // 31 - 10
    mov.u32 %r4, 0;
    bfind.u32 %r5, %r4;           // no set bit -> 0xFFFFFFFF
    mov.u32 %r6, 4294967291;      // -5 as s32; ~(-5) = 4, top differing bit is 2
    bfind.s32 %r7, %r6;
    st.global.u32 [%rd2], %r2;
    st.global.u32 [%rd2+4], %r3;
    st.global.u32 [%rd2+8], %r5;
    st.global.u32 [%rd2+12], %r7;
    // one leader for the whole warp
    elect.sync %r8|%p0, -1;
    selp.b32 %r9, 1, 0, %p0;
    st.global.u32 [%rd2+16], %r8;
    // generic pointers: a shared address is shared, a global one is global
    mov.u64 %rd3, tile;
    cvta.shared.u64 %rd4, %rd3;
    isspacep.shared %p1, %rd4;
    selp.b32 %r10, 1, 0, %p1;
    isspacep.global %p2, %rd4;
    selp.b32 %r11, 1, 0, %p2;
    isspacep.global %p3, %rd1;
    selp.b32 %r12, 1, 0, %p3;
    st.global.u32 [%rd2+20], %r10;
    st.global.u32 [%rd2+24], %r11;
    st.global.u32 [%rd2+28], %r12;
    griddepcontrol.wait;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(64);
  LaunchConfig cfg;
  cfg.grid = {1, 1, 1};
  cfg.block = {32, 1, 1};
  exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  VCHECK_EQ(e.mem.load_scalar(out, 4), uint64_t{10});
  VCHECK_EQ(e.mem.load_scalar(out + 4, 4), uint64_t{21});          // 31 - 10
  VCHECK_EQ(e.mem.load_scalar(out + 8, 4), uint64_t{0xFFFFFFFFu}); // no bit set
  VCHECK_EQ(e.mem.load_scalar(out + 12, 4), uint64_t{2});          // bfind.s32 of -5
  VCHECK_EQ(e.mem.load_scalar(out + 16, 4), uint64_t{0});          // lane 0 elected
  VCHECK_EQ(e.mem.load_scalar(out + 20, 4), uint64_t{1});          // shared is shared
  VCHECK_EQ(e.mem.load_scalar(out + 24, 4), uint64_t{0});          // and is not global
  VCHECK_EQ(e.mem.load_scalar(out + 28, 4), uint64_t{1});          // the buffer is global
}

// Without .noinc, cp.async.mbarrier.arrive adds one to the pending count
// before its arrive-on -- a net zero for the phase -- so a barrier of one
// completes only on a real arrival; with .noinc the arrive-on counts
// (9.7.15.16.18).
VTEST(cp_async_mbarrier_arrive_counts_only_with_noinc) {
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<8>;
    .reg .b64 %rd<8>;
    .reg .pred %p<4>;
    .shared .align 8 .b8 bar[16];
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u64 %rd5, bar;
    add.u64 %rd6, %rd5, 8;
    mov.u32 %r1, 1;
    mbarrier.init.shared.b64 [%rd5], %r1;
    mbarrier.init.shared.b64 [%rd6], %r1;
    cp.async.mbarrier.arrive.shared.b64 [%rd5];
    mbarrier.test_wait.parity.shared.b64 %p1, [%rd5], 0;
    selp.u32 %r2, 1, 0, %p1;
    mbarrier.arrive.shared.b64 %rd7, [%rd5];
    mbarrier.test_wait.parity.shared.b64 %p2, [%rd5], 0;
    selp.u32 %r3, 1, 0, %p2;
    cp.async.mbarrier.arrive.noinc.shared.b64 [%rd6];
    mbarrier.test_wait.parity.shared.b64 %p3, [%rd6], 0;
    selp.u32 %r4, 1, 0, %p3;
    st.global.u32 [%rd2], %r2;
    st.global.u32 [%rd2+4], %r3;
    st.global.u32 [%rd2+8], %r4;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  const uint64_t out = e.mem.alloc(16);
  LaunchConfig cfg;
  exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  VCHECK_EQ(e.mem.load_scalar(out, 4), uint64_t{0});       // no .noinc: not complete
  VCHECK_EQ(e.mem.load_scalar(out + 4, 4), uint64_t{1});   // after a real arrival
  VCHECK_EQ(e.mem.load_scalar(out + 8, 4), uint64_t{1});   // .noinc: complete
}

VTEST(cp_async_mbarrier_arrive_lands_the_copy_before_the_arrival) {
  // The ordering an Ampere pipeline depends on. Warp 0 issues a cp.async into
  // shared memory and signals the barrier with cp.async.mbarrier.arrive; every
  // thread waits and then reads. If the arrival were signalled before the copy
  // landed, the consumers would read the zero that cp.async deliberately
  // leaves visible until its wait -- so this reads 7 or it reads 0.
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 src, .param .u64 out)
{
    .reg .b32 %r<12>;
    .reg .b64 %rd<12>;
    .reg .pred %p<4>;
    .shared .align 8 .b8 bar[8];
    .shared .align 16 .b8 stage[16];
    ld.param.u64 %rd1, [src];
    cvta.to.global.u64 %rd2, %rd1;
    ld.param.u64 %rd3, [out];
    cvta.to.global.u64 %rd4, %rd3;
    mov.u32 %r1, %tid.x;
    mov.u64 %rd5, bar;
    mov.u64 %rd6, stage;
    setp.ne.u32 %p0, %r1, 0;
    @%p0 bra INITDONE;
    mov.u32 %r2, 64;
    mbarrier.init.shared.b64 [%rd5], %r2;
    mov.u32 %r3, 0;
    st.shared.u32 [%rd6], %r3;
INITDONE:
    bar.sync 0;
    @%p0 bra ARRIVE;
    cp.async.ca.shared.global [%rd6], [%rd2], 4;
    cp.async.mbarrier.arrive.noinc.shared.b64 [%rd5];
    bra WAIT;
ARRIVE:
    mbarrier.arrive.shared.b64 %rd7, [%rd5];
WAIT:
    mbarrier.arrive.shared.b64 %rd8, [%rd5];
SPIN:
    mbarrier.test_wait.shared.b64 %p1, [%rd5], %rd8;
    @!%p1 bra SPIN;
    ld.shared.u32 %r5, [%rd6];
    mul.wide.u32 %rd9, %r1, 4;
    add.s64 %rd10, %rd4, %rd9;
    st.global.u32 [%rd10], %r5;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  const uint32_t kThreads = 64;
  uint64_t src = e.mem.alloc(16);
  e.mem.store_scalar(src, 4, 7);
  uint64_t out = e.mem.alloc(kThreads * 4);
  LaunchConfig cfg;
  cfg.grid = {1, 1, 1};
  cfg.block = {kThreads, 1, 1};
  exec::launch(m.entries[0], cfg, {arg_u64(src), arg_u64(out)}, e.mem, e.prof);
  for (uint32_t t = 0; t < kThreads; ++t)
    VCHECK_EQ(e.mem.load_scalar(out + t * 4, 4), uint64_t{7});
}

VTEST(mbarrier_orders_a_producer_against_a_consumer) {
  // The test that matters for a split barrier: warp 0 writes a value, all
  // threads arrive, and every thread spins on the barrier before reading. If
  // the wait returned true early -- the easy way to get the phase comparison
  // backwards -- the consumers would read the zero that was there before, and
  // this would fail with 0 rather than 41.
  //
  // Nothing blocks in the engine here. The wait is a predicate and the kernel
  // spins; the scheduler preempts the spinning warp, the others arrive, and
  // the spinner then sees the phase flip.
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<12>;
    .reg .b64 %rd<8>;
    .reg .pred %p<4>;
    .shared .align 8 .b8 bar[8];
    .shared .align 4 .b8 buf[4];
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, %tid.x;
    mov.u64 %rd3, bar;
    mov.u64 %rd4, buf;
    // thread 0 initializes the barrier for all 64 threads
    setp.ne.u32 %p0, %r1, 0;
    @%p0 bra INITDONE;
    mov.u32 %r2, 64;
    mbarrier.init.shared.b64 [%rd3], %r2;
    mov.u32 %r3, 0;
    st.shared.u32 [%rd4], %r3;
INITDONE:
    bar.sync 0;
    // the producer publishes before arriving
    @%p0 bra ARRIVE;
    mov.u32 %r4, 41;
    st.shared.u32 [%rd4], %r4;
ARRIVE:
    mbarrier.arrive.shared.b64 %rd5, [%rd3];
SPIN:
    mbarrier.test_wait.shared.b64 %p1, [%rd3], %rd5;
    @!%p1 bra SPIN;
    // every thread reads only after the barrier released
    ld.shared.u32 %r5, [%rd4];
    mul.wide.u32 %rd6, %r1, 4;
    add.s64 %rd7, %rd2, %rd6;
    st.global.u32 [%rd7], %r5;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  const uint32_t kThreads = 64;
  uint64_t out = e.mem.alloc(kThreads * 4);
  LaunchConfig cfg;
  cfg.grid = {1, 1, 1};
  cfg.block = {kThreads, 1, 1};
  exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  for (uint32_t t = 0; t < kThreads; ++t)
    VCHECK_EQ(e.mem.load_scalar(out + t * 4, 4), uint64_t{41});
}

VTEST(mbarrier_counts_threads_not_warps) {
  // A barrier initialized to blockDim.x completes only if every *thread*
  // counts as an arrival. Counting one per warp is the mistake that makes it
  // never complete -- and it would show up as a hang, not a wrong number, so
  // pending_count is checked directly instead: thread 0 arrives once more,
  // and its state holds the count from before that arrival.
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<12>;
    .reg .b64 %rd<8>;
    .reg .pred %p<4>;
    .shared .align 8 .b8 bar[8];
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, %tid.x;
    mov.u64 %rd3, bar;
    setp.ne.u32 %p0, %r1, 0;
    @%p0 bra INITDONE;
    mov.u32 %r2, 96;              // more than the 64 threads that will arrive
    mbarrier.init.shared.b64 [%rd3], %r2;
INITDONE:
    bar.sync 0;
    mbarrier.arrive.shared.b64 %rd5, [%rd3];
    bar.sync 0;
    @%p0 bra DONE;
    mbarrier.arrive.shared.b64 %rd6, [%rd3];
    mbarrier.pending_count.b64 %r6, %rd6;
    st.global.u32 [%rd2], %r6;
DONE:
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(8);
  LaunchConfig cfg;
  cfg.grid = {1, 1, 1};
  cfg.block = {64, 1, 1};
  exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  // 96 expected, 64 threads arrived: 32 outstanding. Per warp it would be 94.
  VCHECK_EQ(e.mem.load_scalar(out, 4), uint64_t{32});
}

VTEST(an_uninitialized_mbarrier_is_refused) {
  // Waiting on a barrier nobody initialized is a real bug with a silent
  // failure mode: treated as "expected 0", it would complete immediately and
  // the pipeline would read a buffer nobody filled.
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k()
{
    .reg .b64 %rd<4>;
    .shared .align 8 .b8 bar[8];
    mov.u64 %rd1, bar;
    mbarrier.arrive.shared.b64 %rd2, [%rd1];
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  LaunchConfig cfg;
  cfg.block = {1, 1, 1};
  auto err = VCAPTURE(Error, exec::launch(m.entries[0], cfg, {}, e.mem, e.prof));
  VCHECK(err.code() == Err::UnsupportedPtx);
  VCHECK_CONTAINS(err.what(), "has not been initialized");
}

VTEST(red_is_an_atomic_that_keeps_no_answer) {
  // nvcc emits `red` whenever an atomicAdd()'s result is unused, which in a
  // reduction or a histogram is every call -- so a kernel full of atomics can
  // contain no `atom` at all. The memory side must be identical to atom's;
  // only the write-back is skipped.
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<8>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, %tid.x;
    add.s32 %r2, %r1, 1;
    red.global.add.u32 [%rd2], %r2;
    red.global.max.u32 [%rd2+4], %r2;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(16);
  e.mem.store_scalar(out, 4, 0);
  e.mem.store_scalar(out + 4, 4, 0);
  LaunchConfig cfg;
  cfg.grid = {1, 1, 1};
  cfg.block = {64, 1, 1};
  exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  VCHECK_EQ(e.mem.load_scalar(out, 4), uint64_t{64 * 65 / 2});  // 1..64 summed
  VCHECK_EQ(e.mem.load_scalar(out + 4, 4), uint64_t{64});
}

VTEST(match_any_groups_lanes_by_value) {
  // CUB's and cooperative_groups' value-keyed partitions are this instruction.
  // Lanes are given tid/8, so each group of 8 consecutive lanes shares a value
  // and must see exactly its own 8 bits set.
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<8>;
    .reg .b64 %rd<6>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, %tid.x;
    shr.u32 %r2, %r1, 3;
    match.any.sync.b32 %r3, %r2, -1;
    mul.wide.u32 %rd3, %r1, 4;
    add.s64 %rd4, %rd2, %rd3;
    st.global.u32 [%rd4], %r3;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(32 * 4);
  LaunchConfig cfg;
  cfg.grid = {1, 1, 1};
  cfg.block = {32, 1, 1};
  exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  for (uint32_t lane = 0; lane < 32; ++lane) {
    const uint32_t group = lane / 8;
    const uint64_t want = uint64_t{0xFFu} << (group * 8);
    VCHECK_EQ(e.mem.load_scalar(out + lane * 4, 4), want);
  }
}

VTEST(mul24_szext_and_fns) {
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<16>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, 16777215;        // 0xFFFFFF, the widest 24-bit value
    mul24.lo.u32 %r2, %r1, %r1;
    mul24.hi.u32 %r3, %r1, %r1;
    st.global.u32 [%rd2], %r2;
    st.global.u32 [%rd2+4], %r3;
    mov.u32 %r4, 255;             // 0xFF
    mov.u32 %r5, 8;
    szext.clamp.s32 %r6, %r4, %r5;   // sign-extend 0xFF from 8 bits -> -1
    szext.clamp.u32 %r7, %r4, %r5;   // zero-extend -> 255
    st.global.u32 [%rd2+8], %r6;
    st.global.u32 [%rd2+12], %r7;
    mov.u32 %r8, 164;             // 0b10100100: bits 2, 5, 7
    mov.u32 %r9, 0;
    mov.u32 %r10, 2;
    fns.b32 %r11, %r8, %r9, %r10;    // 2nd set bit at or above 0 -> 5
    st.global.u32 [%rd2+16], %r11;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(32);
  LaunchConfig cfg;
  cfg.block = {1, 1, 1};
  exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  const uint64_t prod = uint64_t{0xFFFFFFu} * 0xFFFFFFu;   // 48 bits wide
  VCHECK_EQ(e.mem.load_scalar(out, 4), prod & 0xFFFFFFFFull);
  // .hi is bits 47:16 (the ISA's; an RTX 3060 gives 0xfffffe00 here).
  VCHECK_EQ(e.mem.load_scalar(out + 4, 4), (prod >> 16) & 0xFFFFFFFFull);
  VCHECK_EQ(e.mem.load_scalar(out + 8, 4), uint64_t{0xFFFFFFFFu});  // -1
  VCHECK_EQ(e.mem.load_scalar(out + 12, 4), uint64_t{255});
  VCHECK_EQ(e.mem.load_scalar(out + 16, 4), uint64_t{5});
}

// atom.cas d, [a], b, c compares with b and stores c (atomicCAS(p, compare,
// value)); measured on an RTX 3060: CAS(5 -> 7) on 5 stores 7 and returns 5,
// on 9 stores nothing and returns 9. Global and shared, 32- and 64-bit.
VTEST(atom_cas_compares_with_b_and_stores_c) {
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 buf)
{
    .reg .b32 %r<8>;
    .reg .b64 %rd<8>;
    .shared .align 8 .b8 sh[16];
    ld.param.u64 %rd1, [buf];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, 5;
    mov.u32 %r2, 7;
    atom.global.cas.b32 %r3, [%rd2], %r1, %r2;
    st.global.u32 [%rd2+8], %r3;
    atom.global.cas.b32 %r4, [%rd2+4], %r1, %r2;
    st.global.u32 [%rd2+12], %r4;
    mov.u64 %rd3, 5;
    mov.u64 %rd4, 0x100000007;
    atom.global.cas.b64 %rd5, [%rd2+16], %rd3, %rd4;
    st.global.u64 [%rd2+24], %rd5;
    st.shared.u32 [sh], %r1;
    atom.shared.cas.b32 %r5, [sh], %r1, %r2;
    ld.shared.u32 %r6, [sh];
    st.global.u32 [%rd2+32], %r5;
    st.global.u32 [%rd2+36], %r6;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  const uint64_t buf = e.mem.alloc(40);
  e.mem.store_scalar(buf, 4, 5);
  e.mem.store_scalar(buf + 4, 4, 9);
  e.mem.store_scalar(buf + 16, 8, 5);
  exec::launch(m.entries[0], LaunchConfig{}, {arg_u64(buf)}, e.mem, e.prof);
  VCHECK_EQ(e.mem.load_scalar(buf, 4), uint64_t{7});        // a match stores c
  VCHECK_EQ(e.mem.load_scalar(buf + 8, 4), uint64_t{5});    // and returns the old value
  VCHECK_EQ(e.mem.load_scalar(buf + 4, 4), uint64_t{9});    // a miss stores nothing
  VCHECK_EQ(e.mem.load_scalar(buf + 12, 4), uint64_t{9});
  VCHECK_EQ(e.mem.load_scalar(buf + 16, 8), uint64_t{0x100000007});
  VCHECK_EQ(e.mem.load_scalar(buf + 24, 8), uint64_t{5});
  VCHECK_EQ(e.mem.load_scalar(buf + 32, 4), uint64_t{5});   // shared: old
  VCHECK_EQ(e.mem.load_scalar(buf + 36, 4), uint64_t{7});   // and the store
}

// PTX forms a differential probe against an RTX 3060 found missing or wrong:
// each case is an instruction (inputs in %r1, %r2, %r3, result in %r4) and
// what the card gave for it.
// Half-precision rules the fifth card-vs-simulator sweep found
// (ptx_half_forms.cu), with an RTX 3060's values: .ftz on setp/set and on
// half neg/abs (it was dropped, for f32 comparisons too), -0 below +0 in half
// min/max, cvt.f32.bf16 as a plain shift even for NaNs, and cvt.f64.f16
// keeping a NaN's sign and payload.
// and/or/xor.pred with an immediate source, which nvcc emits for a negation
// (CUDA Samples' cdpAdvancedQuicksort: `xor.pred %p212, %p260, -1`).
// A 32-bit shared address is register plus offset in 32 bits. nvcc leaves a
// "negative" base in the register and brings it back with the offset --
// Rodinia's needle computes %r4 = temp - 64 for a thread of the second row
// and loads [%r4+68]. Adding in 64 bits carried the address out of the
// shared window altogether.
// A mul and the add or sub consuming its product, neither with a rounding
// modifier, run as one fma, as ptxas contracts them on an RTX 3060 (see
// src/ptx/contract.cpp). With a = 1+2^-23, b = 1-2^-23 and c = -1 the
// rounded product is 1 and the sum 0; fused, the result is -2^-46. What the
// card measurably leaves alone stays unfused: an explicit .rn, and a product
// also used some other way.
// atom.add.f64 with a NaN keeps the NaN as it is, signalling or not: the
// value added if it is a NaN, otherwise the one in memory (an RTX 3060).
VTEST(atom_add_f64_passes_a_nan_through_unchanged) {
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 g, .param .u64 x)
{
    .reg .b32 %r<4>;
    .reg .b64 %rd<8>;
    .reg .f64 %fd<4>;
    ld.param.u64 %rd1, [g];
    ld.param.u64 %rd2, [x];
    cvta.to.global.u64 %rd1, %rd1;
    cvta.to.global.u64 %rd2, %rd2;
    mov.u32 %r1, %tid.x;
    mul.wide.u32 %rd3, %r1, 8;
    add.u64 %rd4, %rd1, %rd3;
    add.u64 %rd5, %rd2, %rd3;
    ld.global.f64 %fd1, [%rd5];
    atom.global.add.f64 %fd2, [%rd4], %fd1;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  const uint64_t qa = 0x7ff8000000000123ull, qb = 0xfff8000000000456ull, sa = 0x7ff0000000000789ull,
                 one = 0x3ff0000000000000ull;
  const uint64_t old[8] = {qa, one, qa, qb, sa, one, qb, sa}, add[8] = {one, qa, qb, qa, one, sa, sa, qb};
  const uint64_t want[8] = {qa, qa, qb, qa, sa, sa, sa, qb};
  const uint64_t g = e.mem.alloc(64), x = e.mem.alloc(64);
  e.mem.write(g, old, 64);
  e.mem.write(x, add, 64);
  LaunchConfig cfg;
  cfg.block = {8, 1, 1};
  exec::launch(m.entries[0], cfg, {arg_u64(g), arg_u64(x)}, e.mem, e.prof);
  for (int i = 0; i < 8; ++i) VCHECK_EQ(e.mem.load_scalar(g + 8 * i, 8), want[i]);
}

VTEST(mul_add_contract_as_the_code_generator_fuses_them) {
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .f32 %f<24>;
    .reg .f64 %fd<8>;
    .reg .b64 %rd<3>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.b32 %f1, 0f3F800001;          // 1 + 2^-23
    mov.b32 %f2, 0f3F7FFFFE;          // 1 - 2^-23
    mov.b32 %f3, 0fBF800000;          // -1
    mov.b32 %f4, 0f3F800000;          // 1
    mul.f32 %f5, %f1, %f2;            // fused into the add
    add.f32 %f6, %f5, %f3;
    st.global.f32 [%rd2], %f6;
    mul.f32 %f7, %f1, %f2;            // c - a*b
    sub.f32 %f8, %f4, %f7;
    st.global.f32 [%rd2+4], %f8;
    mul.f32 %f9, %f1, %f2;            // a*b - c
    sub.f32 %f10, %f9, %f4;
    st.global.f32 [%rd2+8], %f10;
    mul.rn.f32 %f11, %f1, %f2;        // explicit .rn: not fused
    add.f32 %f12, %f11, %f3;
    st.global.f32 [%rd2+12], %f12;
    mul.f32 %f13, %f1, %f2;           // product also stored: not fused
    add.f32 %f14, %f13, %f3;
    st.global.f32 [%rd2+16], %f14;
    st.global.f32 [%rd2+20], %f13;
    mul.f32 %f15, %f1, %f2;           // two adds: both fused
    add.f32 %f16, %f15, %f3;
    add.f32 %f17, %f3, %f15;
    st.global.f32 [%rd2+24], %f16;
    st.global.f32 [%rd2+28], %f17;
    mov.b64 %fd1, 0d3FF0000000000001; // f64: 1 + 2^-52
    mov.b64 %fd2, 0d3FEFFFFFFFFFFFFE; // 1 - 2^-52
    mov.b64 %fd3, 0dBFF0000000000000;
    mul.f64 %fd4, %fd1, %fd2;
    add.f64 %fd5, %fd4, %fd3;
    st.global.f64 [%rd2+32], %fd5;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  const uint64_t out = e.mem.alloc(40);
  exec::launch(m.entries[0], LaunchConfig{}, {arg_u64(out)}, e.mem, e.prof);
  const float fused = -std::ldexp(1.0f, -46);
  VCHECK_EQ(as_f32(e.mem.load_scalar(out, 4)), fused);
  VCHECK_EQ(as_f32(e.mem.load_scalar(out + 4, 4)), -fused);    // 1 - (1 - 2^-46)
  VCHECK_EQ(as_f32(e.mem.load_scalar(out + 8, 4)), fused);     // (1 - 2^-46) - 1
  VCHECK_EQ(as_f32(e.mem.load_scalar(out + 12, 4)), 0.0f);
  VCHECK_EQ(as_f32(e.mem.load_scalar(out + 16, 4)), 0.0f);
  VCHECK_EQ(as_f32(e.mem.load_scalar(out + 20, 4)), 1.0f);
  VCHECK_EQ(as_f32(e.mem.load_scalar(out + 24, 4)), fused);
  VCHECK_EQ(as_f32(e.mem.load_scalar(out + 28, 4)), fused);
  double d;
  const uint64_t bits = e.mem.load_scalar(out + 32, 8);
  std::memcpy(&d, &bits, 8);
  VCHECK_EQ(d, -std::ldexp(1.0, -104));
}

VTEST(a_32_bit_address_wraps_register_plus_offset) {
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<8>;
    .reg .b64 %rd<4>;
    .shared .align 4 .b8 buf[64];
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, buf;
    st.shared.u32 [%r1+4], 1234;
    st.shared.u32 [%r1+60], 5678;
    sub.u32 %r2, %r1, 64;          // below the window's start in 32 bits
    ld.shared.u32 %r3, [%r2+68];   // buf + 4
    sub.u32 %r4, %r1, 1000;
    ld.shared.u32 %r5, [%r4+1060]; // buf + 60
    st.global.u32 [%rd2], %r3;
    st.global.u32 [%rd2+4], %r5;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  const uint64_t out = e.mem.alloc(8);
  exec::launch(m.entries[0], LaunchConfig{}, {arg_u64(out)}, e.mem, e.prof);
  VCHECK_EQ(e.mem.load_scalar(out, 4), uint64_t{1234});
  VCHECK_EQ(e.mem.load_scalar(out + 4, 4), uint64_t{5678});
}

VTEST(predicate_logic_takes_an_immediate) {
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .pred %p<8>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<3>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, %tid.x;
    setp.lt.u32 %p1, %r1, 5;
    xor.pred %p2, %p1, -1;
    and.pred %p3, %p1, 0;
    or.pred %p4, 1, %p1;
    selp.u32 %r2, 1, 0, %p2;
    selp.u32 %r3, 2, 0, %p3;
    selp.u32 %r4, 4, 0, %p4;
    add.u32 %r5, %r2, %r3;
    add.u32 %r5, %r5, %r4;
    mul.wide.u32 %rd1, %r1, 4;
    add.u64 %rd1, %rd2, %rd1;
    st.global.u32 [%rd1], %r5;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  const uint64_t out = e.mem.alloc(4 * 32);
  LaunchConfig cfg;
  cfg.block = {32, 1, 1};
  exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  for (uint64_t t = 0; t < 32; ++t) VCHECK_EQ(e.mem.load_scalar(out + 4 * t, 4), uint64_t{t < 5 ? 4u : 5u});
}

VTEST(half_precision_rules_from_the_fifth_sweep) {
  struct Case { const char* ins; uint32_t a, b, c, want; };
  const Case cases[] = {
      // Two f32 subnormals: 1 < 2 unless .ftz makes both zero.
      {"{ .reg .pred p; setp.lt.f32 p, %r1, %r2; selp.u32 %r4, 1, 0, p; }", 1, 2, 0, 1},
      {"{ .reg .pred p; setp.lt.ftz.f32 p, %r1, %r2; selp.u32 %r4, 1, 0, p; }", 1, 2, 0, 0},
      {"{ .reg .b16 x, y; .reg .pred p; mov.b32 {x, _}, %r1; mov.b32 {y, _}, %r2; setp.lt.ftz.f16 p, x, y; "
       "selp.u32 %r4, 1, 0, p; }", 1, 2, 0, 0},
      {"set.eq.u32.f16x2 %r4, %r1, %r2", 0x00010002, 0x80028001, 0, 0},
      {"set.eq.ftz.u32.f16x2 %r4, %r1, %r2", 0x00010002, 0x80028001, 0, 0xffffffff},
      // .ftz before the sign change: a positive subnormal negates to -0, a
      // negative one to +0.
      {"{ .reg .b16 x, r; mov.b32 {x, _}, %r1; neg.ftz.f16 r, x; mov.b32 %r4, {r, r}; }", 3, 0, 0, 0x80008000},
      {"{ .reg .b16 x, r; mov.b32 {x, _}, %r1; neg.ftz.f16 r, x; mov.b32 %r4, {r, r}; }", 0x8137, 0, 0, 0},
      {"{ .reg .b16 x, r; mov.b32 {x, _}, %r1; neg.f16 r, x; mov.b32 %r4, {r, r}; }", 3, 0, 0, 0x80038003},
      // -0 orders below +0.
      {"min.f16x2 %r4, %r1, %r2", 0x00000000, 0x80008000, 0, 0x80008000},
      {"max.f16x2 %r4, %r1, %r2", 0x00000000, 0x80008000, 0, 0},
      {"{ .reg .b16 x, y, r; mov.b32 {x, _}, %r1; mov.b32 {y, _}, %r2; min.ftz.f16 r, x, y; mov.b32 %r4, {r, r}; }",
       0x3f800000, 0xe6ec81aa, 0, 0x80008000},
      {"max.ftz.f16x2 %r4, %r1, %r2", 1, 0x8553843f, 0, 0},
      // cvt.f32.bf16 shifts; cvt.f64.f16 widens a NaN's payload, made quiet.
      {"{ .reg .b16 h; .reg .f32 d; mov.b32 {h, _}, %r1; cvt.f32.bf16 d, h; mov.b32 %r4, d; }", 0xffff, 0, 0, 0xffff0000},
      {"{ .reg .b16 h; .reg .f32 d; mov.b32 {h, _}, %r1; cvt.f32.bf16 d, h; mov.b32 %r4, d; }", 0xff81, 0, 0, 0xff810000},
      {"{ .reg .b16 h; .reg .f64 d; mov.b32 {h, _}, %r1; cvt.f64.f16 d, h; mov.b64 {_, %r4}, d; }", 0x7d55, 0, 0, 0x7ffd5400},
      {"{ .reg .b16 h; .reg .f64 d; mov.b32 {h, _}, %r1; cvt.f64.f16 d, h; mov.b64 {_, %r4}, d; }", 0xffff, 0, 0, 0xfffffc00},
      {"{ .reg .b16 h; .reg .f64 d; mov.b32 {h, _}, %r1; cvt.f64.f16 d, h; mov.b64 {_, %r4}, d; }", 0x7c01, 0, 0, 0x7ff80400},
  };
  constexpr size_t n = sizeof cases / sizeof cases[0];
  std::string body;
  for (size_t i = 0; i < n; ++i) {
    char line[512];
    std::snprintf(line, sizeof line,
                  "    mov.u32 %%r1, %u;\n    mov.u32 %%r2, %u;\n    mov.u32 %%r3, %u;\n    %s%s\n"
                  "    st.global.u32 [%%rd2+%zu], %%r4;\n",
                  cases[i].a, cases[i].b, cases[i].c, cases[i].ins, cases[i].ins[0] == '{' ? "" : ";", 4 * i);
    body += line;
  }
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<5>;
    .reg .b64 %rd<3>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
)" + body + "    ret;\n}\n";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(4 * n);
  exec::launch(m.entries[0], LaunchConfig{}, {arg_u64(out)}, e.mem, e.prof);
  for (size_t i = 0; i < n; ++i) {
    const auto got = static_cast<uint32_t>(e.mem.load_scalar(out + 4 * i, 4));
    if (got != cases[i].want)
      std::fprintf(stderr, "  %s (a=%08x b=%08x): %08x, the card gave %08x\n", cases[i].ins, cases[i].a, cases[i].b,
                   got, cases[i].want);
    VCHECK_EQ(got, cases[i].want);
  }
}

// div.approx.f32 is the documented a * (1/b) with rcp.approx's reciprocal,
// and 0 (NaN for an infinite a) when 2^126 < |b| < 2^128; .ftz on the
// approximate math flushes subnormal inputs and results. Every expected value
// is an RTX 3060's.
VTEST(approximate_division_and_ftz_as_documented) {
  struct Case { const char* ins; uint32_t a, b, want; };
  const Case cases[] = {
      // a * rcp(b), rounded twice: one ulp from the quotient, where the
      // card's reciprocal is the correctly rounded one.
      {"div.approx.f32 %r4, %r1, %r2", 0x4003729a, 0xc23da946, 0xbd316cbe},
      {"div.approx.f32 %r4, %r1, %r2", 0x3cae08fc, 0x41e66e7d, 0x3a415888},
      {"div.approx.ftz.f32 %r4, %r1, %r2", 0xbdbe23cc, 0xc0585d1d, 0x3ce0f8db},
      {"div.approx.f32 %r4, %r1, %r2", 0xbc8141ad, 0x439d254c, 0xb852911f},
      // div.full.f32 is a * MUFU.RCP(b) too in what ptxas 13.0 makes of it (FMUL after MUFU.RCP, the operands scaled only where
      // |b| is above 2^126 or subnormal): an RTX 3060 gives 0x3a415888 here (tools/numerics/mufu_forms.cu's kernel, run
      // 2026-11-15), as for div.approx. The value pinned before, 0x3a415887, was the exact quotient, which the interpreter
      // computed while it took div.full's documented error bound as licence to divide exactly (and computes with VGPU_MUFU_EXACT=0).
      {"div.full.f32 %r4, %r1, %r2", 0x3cae08fc, 0x41e66e7d, 0x3a415888},
      // 2^126 < |b| < 2^128: a zero signed as the quotient, NaN for an infinite a.
      {"div.approx.f32 %r4, %r1, %r2", 0x3f800000, 0x7ec00000, 0},
      {"div.approx.f32 %r4, %r1, %r2", 0x3f800000, 0xff000000, 0x80000000},
      {"div.approx.f32 %r4, %r1, %r2", 0xc0400000, 0xff000000, 0},
      {"div.approx.f32 %r4, %r1, %r2", 0x7149f2ca, 0x7f7fffff, 0},
      {"div.approx.f32 %r4, %r1, %r2", 0x7f800000, 0x7e800001, 0x7fffffff},
      {"div.approx.ftz.f32 %r4, %r1, %r2", 0xc0400000, 0x7ec00000, 0x80000000},
      // 2^126 itself is in range; a subnormal b gives the quotient (0, not 0 * inf).
      {"div.approx.f32 %r4, %r1, %r2", 0x3f800000, 0x7e800000, 0x00800000},
      {"div.approx.f32 %r4, %r1, %r2", 0, 0x00200000, 0},
      {"div.approx.f32 %r4, %r1, %r2", 0x3f800000, 0x00200000, 0x7f800000},
      // .ftz: subnormal inputs are signed zeros, subnormal results flush.
      {"rcp.approx.ftz.f32 %r4, %r2", 0, 0x7ec00000, 0},
      {"rcp.approx.ftz.f32 %r4, %r2", 0, 0xff000000, 0x80000000},
      {"sqrt.approx.ftz.f32 %r4, %r2", 0, 0x00200000, 0},
      {"sqrt.approx.ftz.f32 %r4, %r2", 0, 0x80080000, 0x80000000},
      {"sqrt.approx.f32 %r4, %r2", 0, 0x00200000, 0x1f800000},
      {"rsqrt.approx.ftz.f32 %r4, %r2", 0, 0x00200000, 0x7f800000},
      {"rsqrt.approx.ftz.f32 %r4, %r2", 0, 0x80080000, 0xff800000},
      {"ex2.approx.ftz.f32 %r4, %r2", 0, 0xc3040000, 0},
      {"ex2.approx.f32 %r4, %r2", 0, 0xc3040000, 0x00020000},
      {"lg2.approx.ftz.f32 %r4, %r2", 0, 0x00000001, 0xff800000},
      {"lg2.approx.ftz.f32 %r4, %r2", 0, 0x80080000, 0xff800000},
      {"sin.approx.ftz.f32 %r4, %r2", 0, 0x00200000, 0},
      {"sin.approx.ftz.f32 %r4, %r2", 0, 0x80080000, 0x80000000},
  };
  constexpr size_t n = sizeof cases / sizeof cases[0];
  std::string body;
  for (size_t i = 0; i < n; ++i) {
    char line[512];
    std::snprintf(line, sizeof line,
                  "    mov.u32 %%r1, %u;\n    mov.u32 %%r2, %u;\n    %s;\n"
                  "    st.global.u32 [%%rd2+%zu], %%r4;\n",
                  cases[i].a, cases[i].b, cases[i].ins, 4 * i);
    body += line;
  }
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<5>;
    .reg .b64 %rd<3>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
)" + body + "    ret;\n}\n";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(4 * n);
  exec::launch(m.entries[0], LaunchConfig{}, {arg_u64(out)}, e.mem, e.prof);
  for (size_t i = 0; i < n; ++i) {
    const auto got = static_cast<uint32_t>(e.mem.load_scalar(out + 4 * i, 4));
    if (got != cases[i].want)
      std::fprintf(stderr, "  %s (a=%08x b=%08x): %08x, the card gave %08x\n", cases[i].ins, cases[i].a, cases[i].b,
                   got, cases[i].want);
    VCHECK_EQ(got, cases[i].want);
  }
}

VTEST(ptx_forms_as_the_card_computes_them) {
  struct Case { const char* ins; uint32_t a, b, c, want; };
  const Case cases[] = {
      // prmt's modes: f4e/b4e walk {b, a}; rc8/ecl/ecr/rc16 use c's low bits.
      {"prmt.b32.f4e %r4, %r1, %r2, %r3", 0x12345678, 0x9abcdef0, 1, 0xf0123456},
      {"prmt.b32.b4e %r4, %r1, %r2, %r3", 0x12345678, 0x9abcdef0, 0, 0xdebc9a78},
      {"prmt.b32.rc8 %r4, %r1, %r2, %r3", 0x12345678, 0x9abcdef0, 2, 0x34343434},
      {"prmt.b32.ecl %r4, %r1, %r2, %r3", 0x12345678, 0x9abcdef0, 1, 0x12345656},
      {"prmt.b32.ecr %r4, %r1, %r2, %r3", 0x12345678, 0x9abcdef0, 1, 0x56565678},
      {"prmt.b32.rc16 %r4, %r1, %r2, %r3", 0x12345678, 0x9abcdef0, 1, 0x12341234},
      // setp/set with a boolean operation, and setp's second destination.
      {"{ .reg .pred p, q; setp.ne.u32 q, %r3, 0; setp.lt.and.u32 p, %r1, %r2, q; selp.u32 %r4, 1, 0, p; }",
       0x12345678, 0x9abcdef0, 0x0f1e2d3c, 1},
      {"{ .reg .pred p, q; setp.lt.u32 p|q, %r1, %r2; selp.u32 %r4, 1, 2, q; }", 0x12345678, 0x9abcdef0, 0, 2},
      {"{ .reg .pred p, q, r; setp.ne.u32 r, %r3, 0; setp.gt.xor.s32 p|q, %r1, %r2, !r; selp.u32 %r4, 1, 2, q; }",
       0x12345678, 0x9abcdef0, 0x0f1e2d3c, 2},
      {"{ .reg .pred r; setp.ne.u32 r, %r3, 0; set.lt.or.u32.u32 %r4, %r1, %r2, r; }", 0x12345678, 0x9abcdef0, 0x0f1e2d3c,
       0xffffffff},
      // mul24/mad24: .hi is bits 47:16; mad24.hi.sat clamps the true sum.
      {"mul24.hi.u32 %r4, %r1, %r2", 0xffffff, 0xffffff, 0, 0xfffffe00},
      {"mad24.lo.u32 %r4, %r1, %r2, %r3", 0x12345678, 0x9abcdef0, 0x1234abcd, 0x2661cc4d},
      {"mad24.hi.sat.s32 %r4, %r1, %r2, %r3", 0x7fffff, 0x7fffff, 0x7fffffff, 0x7fffffff},
      {"mad24.hi.sat.s32 %r4, %r1, %r2, %r3", 0x800000, 0x7fffff, 0x80000000, 0x80000000},
      {"mad24.hi.sat.s32 %r4, %r1, %r2, %r3", 0x12345678, 0x9abcdef0, 0x1234abcd, 0x047b47fa},
      // add/sub.sat.s32.
      {"add.sat.s32 %r4, %r1, %r2", 0x7fffffff, 1, 0, 0x7fffffff},
      {"add.sat.s32 %r4, %r1, %r2", 0x80000000, 0xffffffff, 0, 0x80000000},
      {"sub.sat.s32 %r4, %r1, %r2", 0x80000000, 1, 0, 0x80000000},
      {"sub.sat.s32 %r4, %r1, %r2", 0x7fffffff, 0xffffffff, 0, 0x7fffffff},
      // f32: fma's rounding mode and .sat, add.sat, mul.rm, max.xorsign.abs.
      {"{ .reg .f32 a,b,c; mov.b32 a, %r1; mov.b32 b, %r2; mov.b32 c, %r3; fma.rz.f32 a, a, b, c; mov.b32 %r4, a; }",
       0x3f800001, 0x3f800001, 0x33800000, 0x3f800002},
      {"{ .reg .f32 a,b,c; mov.b32 a, %r1; mov.b32 b, %r2; mov.b32 c, %r3; fma.rz.f32 a, a, b, c; mov.b32 %r4, a; }",
       0x3f800001, 0xbf800001, 0xb3800000, 0xbf800002},
      {"{ .reg .f32 a,b,c; mov.b32 a, %r1; mov.b32 b, %r2; mov.b32 c, %r3; fma.rn.sat.f32 a, a, b, c; mov.b32 %r4, a; }",
       0x40000000, 0x40000000, 0, 0x3f800000},
      {"{ .reg .f32 a,b,c; mov.b32 a, %r1; mov.b32 b, %r2; mov.b32 c, %r3; fma.rn.sat.f32 a, a, b, c; mov.b32 %r4, a; }",
       0x7fc00000, 0x3f800000, 0, 0},
      {"{ .reg .f32 a,b; mov.b32 a, %r1; mov.b32 b, %r2; add.sat.f32 a, a, b; mov.b32 %r4, a; }", 0x3f400000, 0x3f400000,
       0, 0x3f800000},
      {"{ .reg .f32 a,b; mov.b32 a, %r1; mov.b32 b, %r2; add.sat.f32 a, a, b; mov.b32 %r4, a; }", 0xbf800000, 0x3f000000,
       0, 0},
      {"{ .reg .f32 a,b; mov.b32 a, %r1; mov.b32 b, %r2; mul.rm.f32 a, a, b; mov.b32 %r4, a; }", 0x3dcccccd, 0x40400000,
       0, 0x3e999999},
      {"{ .reg .f32 a,b; mov.b32 a, %r1; mov.b32 b, %r2; max.xorsign.abs.f32 a, a, b; mov.b32 %r4, a; }", 0x3f800000,
       0xc0000000, 0, 0xc0000000},
      // Half precision: the modifiers once accepted and dropped.
      {"max.xorsign.abs.f16x2 %r4, %r1, %r2", 0x3c00bc00, 0xc0004000, 0, 0xc000c000},
      {"add.sat.f16x2 %r4, %r1, %r2", 0x3c00bc00, 0x38003400, 0, 0x3c000000},
      {"add.ftz.f16x2 %r4, %r1, %r2", 0x00010001, 0x00020000, 0, 0},
      {"max.NaN.f16x2 %r4, %r1, %r2", 0x7e003c00, 0x3c007e00, 0, 0x7fff7fff},
      {"fma.rn.relu.f16x2 %r4, %r1, %r2, %r3", 0x3c00bc00, 0x3c003c00, 0, 0x3c000000},
      // cvt: the packed form's .rz and .relu, and tf32.
      {"{ .reg .f32 a,b; mov.b32 a, %r1; mov.b32 b, %r2; cvt.rz.f16x2.f32 %r4, a, b; }", 0x3f800fff, 0xbf800fff, 0,
       0x3c00bc00},
      {"{ .reg .f32 a,b; mov.b32 a, %r1; mov.b32 b, %r2; cvt.rn.relu.f16x2.f32 %r4, a, b; }", 0x7fc00000, 0x80000000, 0,
       0x7fff0000},
      {"{ .reg .f32 a,b; mov.b32 a, %r1; mov.b32 b, %r2; cvt.rn.relu.f16x2.f32 %r4, a, b; }", 0xbf800000, 0x3f800000, 0,
       0x00003c00},
      {"{ .reg .f32 a; mov.b32 a, %r1; cvt.rna.tf32.f32 %r4, a; }", 0x3f801000, 0, 0, 0x3f802000},
      {"{ .reg .f32 a; mov.b32 a, %r1; cvt.rna.tf32.f32 %r4, a; }", 0xff801fff, 0, 0, 0xff800000},
      // isspacep.global: every generic address outside shared and local, null too.
      {"{ .reg .pred p; .reg .u64 a; mov.b64 a, {%r1, %r2}; isspacep.global p, a; selp.u32 %r4, 1, 0, p; }", 0, 0, 0, 1},
      // An immediate moved into an .f16x2 register.
      {"{ .reg .f16x2 h; mov.b32 h, 0x3c00bc00; mov.b32 %r4, h; }", 0, 0, 0, 0x3c00bc00},
      // pmevent does nothing a kernel can see.
      {"{ pmevent 1; mov.u32 %r4, %r1; }", 7, 0, 0, 7},
  };
  constexpr size_t n = sizeof cases / sizeof cases[0];
  std::string body;
  for (size_t i = 0; i < n; ++i) {
    char line[512];
    std::snprintf(line, sizeof line,
                  "    mov.u32 %%r1, %u;\n    mov.u32 %%r2, %u;\n    mov.u32 %%r3, %u;\n    %s%s\n"
                  "    st.global.u32 [%%rd2+%zu], %%r4;\n",
                  cases[i].a, cases[i].b, cases[i].c, cases[i].ins, cases[i].ins[0] == '{' ? "" : ";", 4 * i);
    body += line;
  }
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<5>;
    .reg .b64 %rd<3>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
)" + body + "    ret;\n}\n";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(4 * n);
  exec::launch(m.entries[0], LaunchConfig{}, {arg_u64(out)}, e.mem, e.prof);
  for (size_t i = 0; i < n; ++i) {
    const auto got = static_cast<uint32_t>(e.mem.load_scalar(out + 4 * i, 4));
    if (got != cases[i].want)
      std::fprintf(stderr, "  %s (a=%08x b=%08x c=%08x): %08x, the card gave %08x\n", cases[i].ins, cases[i].a,
                   cases[i].b, cases[i].c, got, cases[i].want);
    VCHECK_EQ(got, cases[i].want);
  }
}

// Integer forms the third card-vs-simulator sweep found wrong, with an RTX
// 3060's values: a 16-bit shift's amount is a whole .u32 (0xbf800000 shifts
// everything out); rem.u16 by zero is all ones; bfe/bfi.64 take the whole
// position and length, not their low 8 bits; bfe.s64 of the whole value keeps
// it (1 << 64 was undefined); cnot.
VTEST(integer_forms_from_the_third_sweep) {
  struct Case { const char* ins; uint32_t a, b, c, want; };
  const Case cases[] = {
      {"{ .reg .b16 x; cvt.u16.u32 x, %r1; shl.b16 x, x, %r2; cvt.u32.u16 %r4, x; }", 0x09ce, 0xbf800000, 0, 0},
      {"{ .reg .s16 x; cvt.s16.u32 x, %r1; shr.s16 x, x, %r2; cvt.u32.u16 %r4, x; }", 0x8000, 0x10000, 0, 0xffff},
      {"{ .reg .s16 x; cvt.s16.u32 x, %r1; shr.s16 x, x, %r2; cvt.u32.u16 %r4, x; }", 0x8000, 3, 0, 0xf000},
      {"{ .reg .u16 x, y; cvt.u16.u32 x, %r1; cvt.u16.u32 y, %r2; rem.u16 x, x, y; cvt.u32.u16 %r4, x; }", 1234, 0, 0,
       0xffff},
      {"{ .reg .s64 x; mov.b64 x, {%r1, %r2}; bfe.s64 x, x, 0, %r3; mov.b64 {%r4, _}, x; }", 0xd8c3f538, 0xe88c3cd2,
       0xd8c3f538, 0xd8c3f538},
      {"{ .reg .u64 x; mov.b64 x, {%r1, %r2}; bfe.u64 x, x, 3, %r3; mov.b64 {%r4, _}, x; }", 0x49428d8e, 0xb8e8ab15,
       0x100, 0xa92851b1},
      {"{ .reg .u64 x; mov.b64 x, {%r1, %r2}; bfe.u64 x, x, %r3, 8; mov.b64 {%r4, _}, x; }", 0x49428d8e, 0xb8e8ab15,
       0x103, 0},
      {"cnot.b32 %r4, %r1", 0, 0, 0, 1},
      {"cnot.b32 %r4, %r1", 5, 0, 0, 0},
      {"{ .reg .b16 x; cvt.u16.u32 x, %r1; cnot.b16 x, x; cvt.u32.u16 %r4, x; }", 0x10000, 0, 0, 1},
  };
  constexpr size_t n = sizeof cases / sizeof cases[0];
  std::string body;
  for (size_t i = 0; i < n; ++i) {
    char line[512];
    std::snprintf(line, sizeof line,
                  "    mov.u32 %%r1, %u;\n    mov.u32 %%r2, %u;\n    mov.u32 %%r3, %u;\n    %s%s\n"
                  "    st.global.u32 [%%rd2+%zu], %%r4;\n",
                  cases[i].a, cases[i].b, cases[i].c, cases[i].ins, cases[i].ins[0] == '{' ? "" : ";", 4 * i);
    body += line;
  }
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<5>;
    .reg .b64 %rd<3>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
)" + body + "    ret;\n}\n";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(4 * n);
  exec::launch(m.entries[0], LaunchConfig{}, {arg_u64(out)}, e.mem, e.prof);
  for (size_t i = 0; i < n; ++i) {
    const auto got = static_cast<uint32_t>(e.mem.load_scalar(out + 4 * i, 4));
    if (got != cases[i].want)
      std::fprintf(stderr, "  %s: %08x, the card gave %08x\n", cases[i].ins, got, cases[i].want);
    VCHECK_EQ(got, cases[i].want);
  }
}

// mbarrier.pending_count.b64 count, state reads the count an arrival's state
// token carries: the arrivals still pending before that arrive instruction.
// Measured on an RTX 3060: 64 on a fresh barrier of 64, and 54 for every lane
// of the next arrive after ten threads arrived.
VTEST(mbarrier_pending_count_reads_the_state_token) {
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<8>;
    .reg .b64 %rd<8>;
    .reg .pred %p<3>;
    .shared .align 8 .b8 bar[8];
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, %tid.x;
    mov.u32 %r5, bar;
    setp.eq.u32 %p1, %r1, 0;
    @%p1 mbarrier.init.shared.b64 [%r5], 64;
    bar.sync 0;
    mov.u32 %r2, 0;
    setp.lt.u32 %p2, %r1, 10;
    @%p2 mbarrier.arrive.shared.b64 %rd3, [%r5];
    @%p2 mbarrier.pending_count.b64 %r2, %rd3;
    bar.warp.sync -1;
    mbarrier.arrive.shared.b64 %rd4, [%r5];
    mbarrier.pending_count.b64 %r3, %rd4;
    mul.wide.u32 %rd5, %r1, 8;
    add.u64 %rd6, %rd2, %rd5;
    st.global.u32 [%rd6], %r2;
    st.global.u32 [%rd6+4], %r3;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  const uint64_t out = e.mem.alloc(32 * 8);
  LaunchConfig cfg;
  cfg.block = {32, 1, 1};
  exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  for (uint32_t t = 0; t < 32; ++t) {
    VCHECK_EQ(e.mem.load_scalar(out + 8 * t, 4), uint64_t{t < 10 ? 64u : 0u});
    VCHECK_EQ(e.mem.load_scalar(out + 8 * t + 4, 4), uint64_t{54});
  }
}

VTEST(lop3_computes_the_truth_table_it_is_given) {
  // ptxas fuses bitwise chains into lop3, so optimized PTX is full of these
  // and a wrong truth table is a wrong mask rather than a crash. The immLut
  // values here are the canonical ones: evaluate the expression on
  // a=0xF0, b=0xCC, c=0xAA and the result is the table.
  //   0xF8 = a | (b & c)      0x96 = a ^ b ^ c
  //   0xFE = a | b | c        0x80 = a & b & c
  //   0x01 = ~(a | b | c)
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<12>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, 4042322160;      // 0xF0F0F0F0
    mov.u32 %r2, 3435973836;      // 0xCCCCCCCC
    mov.u32 %r3, 2863311530;      // 0xAAAAAAAA
    lop3.b32 %r4, %r1, %r2, %r3, 0xf8;
    lop3.b32 %r5, %r1, %r2, %r3, 0x96;
    lop3.b32 %r6, %r1, %r2, %r3, 0xfe;
    lop3.b32 %r7, %r1, %r2, %r3, 0x80;
    lop3.b32 %r8, %r1, %r2, %r3, 0x01;
    st.global.u32 [%rd2], %r4;
    st.global.u32 [%rd2+4], %r5;
    st.global.u32 [%rd2+8], %r6;
    st.global.u32 [%rd2+12], %r7;
    st.global.u32 [%rd2+16], %r8;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(32);
  LaunchConfig cfg;
  cfg.block = {1, 1, 1};
  exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  const uint32_t a = 0xF0F0F0F0u, b = 0xCCCCCCCCu, c = 0xAAAAAAAAu;
  // This one is also the defining property of the encoding: feeding the
  // canonical constants back in returns the table itself, 0xF8 repeated. The
  // first draft of this test asserted a & (b | c) here, which is 0xE0's table,
  // not 0xF8's -- the check caught the comment, not the code.
  VCHECK_EQ(e.mem.load_scalar(out, 4), uint64_t{a | (b & c)});
  VCHECK_EQ(e.mem.load_scalar(out, 4), uint64_t{0xF8F8F8F8u});
  VCHECK_EQ(e.mem.load_scalar(out + 4, 4), uint64_t{a ^ b ^ c});
  VCHECK_EQ(e.mem.load_scalar(out + 8, 4), uint64_t{a | b | c});
  VCHECK_EQ(e.mem.load_scalar(out + 12, 4), uint64_t{a & b & c});
  VCHECK_EQ(e.mem.load_scalar(out + 16, 4), uint64_t{~(a | b | c) & 0xFFFFFFFFu});
}

VTEST(slct_testp_and_sad) {
  // slct's selector is compared as a float when the source type says so, which
  // is the case a bit comparison gets wrong: -0.0 has its sign bit set but is
  // >= 0, so it must select a. NaN is not >= 0 and must select b.
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<16>;
    .reg .f32 %f<8>;
    .reg .pred %p<4>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.f32 %f1, 0f42C80000;      // 100.0 -> "a"
    mov.f32 %f2, 0fC2C80000;      // -100.0 -> "b"
    mov.f32 %f3, 0f80000000;      // -0.0 : >= 0, so picks a
    mov.f32 %f4, 0f7FC00000;      // NaN  : not >= 0, so picks b
    slct.f32.f32 %f5, %f1, %f2, %f3;
    slct.f32.f32 %f6, %f1, %f2, %f4;
    st.global.f32 [%rd2], %f5;
    st.global.f32 [%rd2+4], %f6;
    testp.finite.f32 %p0, %f4;
    selp.b32 %r1, 1, 0, %p0;
    testp.notanumber.f32 %p1, %f4;
    selp.b32 %r2, 1, 0, %p1;
    st.global.u32 [%rd2+8], %r1;
    st.global.u32 [%rd2+12], %r2;
    mov.u32 %r3, 7;
    mov.u32 %r4, 20;
    mov.u32 %r5, 5;
    sad.u32 %r6, %r3, %r4, %r5;   // |7-20| + 5 = 18
    st.global.u32 [%rd2+16], %r6;
    mov.u32 %r7, 4294967286;      // -10 as s32
    mov.u32 %r8, 5;
    sad.s32 %r9, %r7, %r8, %r5;   // |-10-5| + 5 = 20
    st.global.u32 [%rd2+20], %r9;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(32);
  LaunchConfig cfg;
  cfg.block = {1, 1, 1};
  exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  VCHECK_EQ(as_f32(e.mem.load_scalar(out, 4)), 100.0f);      // -0.0 selects a
  VCHECK_EQ(as_f32(e.mem.load_scalar(out + 4, 4)), -100.0f); // NaN selects b
  VCHECK_EQ(e.mem.load_scalar(out + 8, 4), uint64_t{0});     // NaN is not finite
  VCHECK_EQ(e.mem.load_scalar(out + 12, 4), uint64_t{1});    // NaN is notanumber
  VCHECK_EQ(e.mem.load_scalar(out + 16, 4), uint64_t{18});
  VCHECK_EQ(e.mem.load_scalar(out + 20, 4), uint64_t{20});
}

VTEST(cache_hints_are_accepted_and_do_nothing) {
  // prefetch and createpolicy say where data should be kept, never what a load
  // returns, so with no cache model here honouring them and ignoring them are
  // the same result -- and refusing the kernel would fail it over a
  // performance note. createpolicy still has to write its destination, or the
  // handle would be read later and diagnosed as read-before-write.
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<4>;
    .reg .b64 %rd<8>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    prefetch.global.L2 [%rd2];
    createpolicy.fractional.L2::evict_last.b64 %rd3, 1.0;
    mov.u32 %r1, 42;
    st.global.u32 [%rd2], %r1;
    cvt.u32.u64 %r2, %rd3;
    st.global.u32 [%rd2+4], %r2;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(16);
  LaunchConfig cfg;
  cfg.block = {1, 1, 1};
  exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  VCHECK_EQ(e.mem.load_scalar(out, 4), uint64_t{42});
  VCHECK_EQ(e.mem.load_scalar(out + 4, 4), uint64_t{0});  // a policy nothing consults
}

VTEST(loads_and_stores_take_a_cache_policy_operand) {
  // .L2::cache_hint adds a 64-bit cache-policy operand after the address of a
  // load and after the value of a store. Triton emits it for every load it
  // marks evict_last/evict_first (torch.compile's kernels are full of them).
  // It is a hint: the load returns and the store writes what they would
  // without it.
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .pred %p<2>;
    .reg .b32 %r<12>;
    .reg .b64 %rd<8>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    createpolicy.fractional.L2::evict_last.b64 %rd6, 1.0;
    mov.u32 %r1, 7;
    mov.u32 %r2, 8;
    st.global.L2::cache_hint.v2.u32 [%rd2], {%r1, %r2}, %rd6;
    setp.eq.u32 %p1, %r1, 7;
    mov.u32 %r3, 0x0;
    @%p1 ld.global.L1::evict_last.L2::cache_hint.b32 { %r3 }, [ %rd2 + 0 ], %rd6;
    mov.u32 %r4, 0;
    mov.u32 %r5, 0;
    ld.global.L2::cache_hint.v2.b32 { %r4, %r5 }, [ %rd2 + 0 ], %rd6;
    add.u32 %r6, %r3, %r5;
    st.global.L1::no_allocate.L2::cache_hint.b32 [ %rd2 + 8 ], %r6, %rd6;
    st.global.u32 [%rd2+12], %r4;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(16);
  LaunchConfig cfg;
  cfg.block = {1, 1, 1};
  exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  VCHECK_EQ(e.mem.load_scalar(out, 4), uint64_t{7});
  VCHECK_EQ(e.mem.load_scalar(out + 4, 4), uint64_t{8});
  VCHECK_EQ(e.mem.load_scalar(out + 8, 4), uint64_t{15});   // 7 + 8
  VCHECK_EQ(e.mem.load_scalar(out + 12, 4), uint64_t{7});
}

VTEST(packed_f32x2_arithmetic) {
  // add/sub/mul/fma.f32x2 (sm_100+) work on two f32 lanes packed in a 64-bit
  // register, the first in the low half. Triton emits them on Blackwell. The
  // expected values are worked out by hand, including a directed rounding and
  // a flushed subnormal. Every form here is one ptxas accepts for sm_100a.
  std::string ptx = std::string(".version 8.7\n.target sm_100a\n.address_size 64\n") + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<24>;
    .reg .b64 %rd<16>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.b32 %r1, 0f3FC00000;          // 1.5
    mov.b32 %r2, 0fC0200000;          // -2.5
    mov.b64 %rd3, {%r1, %r2};         // a = (1.5, -2.5)
    mov.b32 %r3, 0f40000000;          // 2.0
    mov.b32 %r4, 0f3E800000;          // 0.25
    mov.b64 %rd4, {%r3, %r4};         // b = (2.0, 0.25)
    add.rn.f32x2 %rd5, %rd3, %rd4;    // (3.5, -2.25)
    sub.f32x2 %rd6, %rd3, %rd4;       // (-0.5, -2.75)
    mul.rn.f32x2 %rd7, %rd3, %rd4;    // (3.0, -0.625)
    fma.rn.f32x2 %rd8, %rd3, %rd4, %rd4;   // (5.0, -0.375)
    mov.b32 %r5, 0f3F800000;          // 1.0
    mov.b32 %r6, 0f33800000;          // 2^-24
    mov.b64 %rd9, {%r5, %r5};
    mov.b64 %rd10, {%r6, %r6};
    add.rz.f32x2 %rd11, %rd9, %rd10;  // 1 + 2^-24 truncates to 1.0 in both
    mov.b32 %r7, 0f00400000;          // a subnormal
    mov.b64 %rd12, {%r7, %r3};
    mul.ftz.f32x2 %rd13, %rd12, %rd4;  // (flushed to 0, 0.5)
    st.global.v2.u64 [%rd2], {%rd5, %rd6};
    st.global.v2.u64 [%rd2+16], {%rd7, %rd8};
    st.global.v2.u64 [%rd2+32], {%rd11, %rd13};
    mov.b32 %r8, 0;
    mov.b64 {_, %r8}, %rd7;               // the high lane only, as LLVM unpacks one
    st.global.u32 [%rd2+48], %r8;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(52);
  LaunchConfig cfg;
  cfg.block = {1, 1, 1};
  exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  auto at = [&](int i) { return as_f32(e.mem.load_scalar(out + 4 * i, 4)); };
  VCHECK_EQ(at(0), 3.5f);
  VCHECK_EQ(at(1), -2.25f);
  VCHECK_EQ(at(2), -0.5f);
  VCHECK_EQ(at(3), -2.75f);
  VCHECK_EQ(at(4), 3.0f);
  VCHECK_EQ(at(5), -0.625f);
  VCHECK_EQ(at(6), 5.0f);
  VCHECK_EQ(at(7), -0.375f);
  VCHECK_EQ(at(8), 1.0f);
  VCHECK_EQ(at(9), 1.0f);
  VCHECK_EQ(at(10), 0.0f);
  VCHECK_EQ(at(11), 0.5f);
  VCHECK_EQ(at(12), -0.625f);   // mov.b64 {_, %r8}: the high lane of the mul
}

VTEST(cluster_registers_tile_the_grid) {
  // A 2x2 cluster over a 4x2 grid is two clusters side by side. Every block
  // writes where it thinks it is, and the check is against the tiling worked
  // out by hand rather than against the same arithmetic the engine used.
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<12>;
    .reg .b64 %rd<8>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ctaid.y;
    mov.u32 %r3, %nctaid.x;
    mad.lo.s32 %r4, %r2, %r3, %r1;        // linear block id
    mul.lo.s32 %r5, %r4, 16;              // 4 words per block
    cvt.u64.u32 %rd3, %r5;
    add.s64 %rd4, %rd2, %rd3;
    mov.u32 %r6, %clusterid.x;
    mov.u32 %r7, %cluster_ctaid.x;
    mov.u32 %r8, %cluster_ctarank;
    mov.u32 %r9, %cluster_nctarank;
    st.global.u32 [%rd4], %r6;
    st.global.u32 [%rd4+4], %r7;
    st.global.u32 [%rd4+8], %r8;
    st.global.u32 [%rd4+12], %r9;
    ret;
}
)";
  Env e;
  e.prof = load_gpu("nvidia/h100");   // clusters are sm_90 and later
  auto m = ptx::parse(ptx);
  const uint32_t kBlocks = 8;
  uint64_t out = e.mem.alloc(kBlocks * 16);
  LaunchConfig cfg;
  cfg.grid = {4, 2, 1};
  cfg.block = {1, 1, 1};
  cfg.cluster = {2, 2, 1};
  exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  for (uint32_t by = 0; by < 2; ++by) {
    for (uint32_t bx = 0; bx < 4; ++bx) {
      const uint32_t b = by * 4 + bx;
      const uint64_t base = out + b * 16;
      VCHECK_EQ(e.mem.load_scalar(base, 4), uint64_t{bx / 2});          // %clusterid.x
      VCHECK_EQ(e.mem.load_scalar(base + 4, 4), uint64_t{bx % 2});      // %cluster_ctaid.x
      // rank is x-fastest within the 2x2 cluster
      VCHECK_EQ(e.mem.load_scalar(base + 8, 4), uint64_t{(bx % 2) + (by % 2) * 2});
      VCHECK_EQ(e.mem.load_scalar(base + 12, 4), uint64_t{4});          // %cluster_nctarank
    }
  }
}

VTEST(without_a_cluster_every_block_is_its_own) {
  // PTX defines a launch with no cluster dimension as behaving like a 1x1x1
  // cluster, so these registers answer on any launch rather than being a
  // cluster-only feature. %clusterid then equals %ctaid, the rank is 0, and
  // %is_explicit_cluster is false -- which is what an H100 reports, and the
  // reason a kernel reading them need not be refused.
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<8>;
    .reg .b64 %rd<8>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, %ctaid.x;
    mul.lo.s32 %r2, %r1, 16;
    cvt.u64.u32 %rd3, %r2;
    add.s64 %rd4, %rd2, %rd3;
    mov.u32 %r3, %clusterid.x;
    mov.u32 %r4, %cluster_ctarank;
    mov.u32 %r5, %cluster_nctarank;
    mov.u32 %r6, %is_explicit_cluster;
    st.global.u32 [%rd4], %r3;
    st.global.u32 [%rd4+4], %r4;
    st.global.u32 [%rd4+8], %r5;
    st.global.u32 [%rd4+12], %r6;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(3 * 16);
  LaunchConfig cfg;
  cfg.grid = {3, 1, 1};
  cfg.block = {1, 1, 1};
  exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  for (uint32_t b = 0; b < 3; ++b) {
    const uint64_t base = out + b * 16;
    VCHECK_EQ(e.mem.load_scalar(base, 4), uint64_t{b});    // %clusterid.x == %ctaid.x
    VCHECK_EQ(e.mem.load_scalar(base + 4, 4), uint64_t{0});
    VCHECK_EQ(e.mem.load_scalar(base + 8, 4), uint64_t{1});
    VCHECK_EQ(e.mem.load_scalar(base + 12, 4), uint64_t{0});
  }
}

VTEST(a_cluster_that_does_not_tile_the_grid_is_refused) {
  // Hardware rejects a grid that is not a whole number of clusters, because
  // the leftover blocks belong to no cluster. Inventing a partial one would
  // give %cluster_nctarank a value no block in it agrees with.
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k() { ret; }
)";
  Env e;
  e.prof = load_gpu("nvidia/h100");
  auto m = ptx::parse(ptx);
  LaunchConfig cfg;
  cfg.grid = {5, 1, 1};      // 5 is not a multiple of 2
  cfg.block = {1, 1, 1};
  cfg.cluster = {2, 1, 1};
  auto err = VCAPTURE(Error, exec::launch(m.entries[0], cfg, {}, e.mem, e.prof));
  VCHECK(err.code() == Err::LaunchCluster);
  VCHECK_CONTAINS(err.what(), "not a multiple of the cluster");
}

VTEST(clusters_need_hopper) {
  // Reporting a scheduling level a part does not have is the failure mode this
  // engine exists to avoid, so an A10 refuses rather than pretending.
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k() { ret; }
)";
  Env e;   // nvidia/a10, sm_86
  auto m = ptx::parse(ptx);
  LaunchConfig cfg;
  cfg.grid = {4, 1, 1};
  cfg.block = {1, 1, 1};
  cfg.cluster = {2, 1, 1};
  auto err = VCAPTURE(Error, exec::launch(m.entries[0], cfg, {}, e.mem, e.prof));
  VCHECK(err.code() == Err::LaunchCluster);
  VCHECK_CONTAINS(err.what(), "compute capability 9.0");
}

VTEST(cluster_dims_compiled_into_the_kernel_apply_without_a_launch_attribute) {
  // __cluster_dims__(2,1,1) becomes .reqnctapercluster in the PTX. It is a
  // property of the kernel, so a plain launch still runs 2-block clusters --
  // and %is_explicit_cluster is true, because one was.
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out) .reqnctapercluster 2, 1, 1
{
    .reg .b32 %r<6>;
    .reg .b64 %rd<6>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, %ctaid.x;
    mul.lo.s32 %r2, %r1, 8;
    cvt.u64.u32 %rd3, %r2;
    add.s64 %rd4, %rd2, %rd3;
    mov.u32 %r3, %cluster_ctarank;
    mov.u32 %r4, %is_explicit_cluster;
    st.global.u32 [%rd4], %r3;
    st.global.u32 [%rd4+4], %r4;
    ret;
}
)";
  Env e;
  e.prof = load_gpu("nvidia/h100");
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(4 * 8);
  LaunchConfig cfg;
  cfg.grid = {4, 1, 1};
  cfg.block = {1, 1, 1};
  exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  for (uint32_t b = 0; b < 4; ++b) {
    VCHECK_EQ(e.mem.load_scalar(out + b * 8, 4), uint64_t{b % 2});
    VCHECK_EQ(e.mem.load_scalar(out + b * 8 + 4, 4), uint64_t{1});
  }
}

VTEST(gridid_differs_between_launches) {
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b64 %rd<8>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u64 %rd3, %gridid;
    st.global.u64 [%rd2], %rd3;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t a = e.mem.alloc(8), b = e.mem.alloc(8);
  LaunchConfig cfg;
  cfg.block = {1, 1, 1};
  exec::launch(m.entries[0], cfg, {arg_u64(a)}, e.mem, e.prof);
  exec::launch(m.entries[0], cfg, {arg_u64(b)}, e.mem, e.prof);
  const uint64_t first = e.mem.load_scalar(a, 8), second = e.mem.load_scalar(b, 8);
  VCHECK(first != 0);
  VCHECK(second == first + 1);
}

VTEST(local_traffic_is_counted_in_bytes_as_well_as_operations) {
  // Global and shared had byte totals and local did not, so a spill-heavy
  // kernel could not be compared against a global-memory-heavy one in the same
  // units.
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<8>;
    .reg .b64 %rd<8>;
    .local .align 4 .b8 depot[64];
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u64 %rd3, depot;
    mov.u32 %r1, 42;
    st.local.u32 [%rd3], %r1;
    ld.local.u32 %r2, [%rd3];
    st.global.u32 [%rd2], %r2;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(16);
  LaunchConfig cfg;
  cfg.block = {4, 1, 1};
  auto st = exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  VCHECK_EQ(e.mem.load_scalar(out, 4), uint64_t{42});
  VCHECK_EQ(st.local_stores, uint64_t{4});
  VCHECK_EQ(st.local_loads, uint64_t{4});
  VCHECK_EQ(st.local_bytes_written, uint64_t{16});  // 4 lanes x 4 bytes
  VCHECK_EQ(st.local_bytes_read, uint64_t{16});
}

VTEST(atomics_report_the_bytes_they_moved) {
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<8>;
    .reg .b64 %rd<8>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, 1;
    atom.global.add.u32 %r2, [%rd2], %r1;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(16);
  e.mem.store_scalar(out, 4, 0);
  LaunchConfig cfg;
  cfg.block = {8, 1, 1};
  auto st = exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  VCHECK_EQ(e.mem.load_scalar(out, 4), uint64_t{8});
  VCHECK_EQ(st.atomics, uint64_t{8});
  VCHECK_EQ(st.atomic_bytes, uint64_t{32});  // 8 lanes x 4 bytes
}

// ---- texture and surface objects ----
//
// The handle a kernel receives is only a number; what it means comes from the
// launch's texture table. These pin the addressing and the format conversion,
// which are the parts of a fetch that change results.

VTEST(tex_1d_reads_a_texel_by_integer_index) {
  // tex1Dfetch over linear memory: no filtering, no normalisation, just an
  // indexed read. This is the form ML code uses, because it is a cached load.
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 t, .param .u64 out)
{
    .reg .b32 %r<8>;
    .reg .f32 %f<8>;
    .reg .b64 %rd<8>;
    ld.param.u64 %rd1, [t];
    ld.param.u64 %rd2, [out];
    cvta.to.global.u64 %rd3, %rd2;
    mov.u32 %r1, %tid.x;
    tex.1d.v4.f32.s32 {%f1, %f2, %f3, %f4}, [%rd1, {%r1}];
    mul.wide.u32 %rd4, %r1, 4;
    add.s64 %rd5, %rd3, %rd4;
    st.global.f32 [%rd5], %f1;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t data = e.mem.alloc(64);
  uint64_t out = e.mem.alloc(64);
  for (uint32_t i = 0; i < 8; ++i) e.mem.store_scalar(data + i * 4, 4, f32_bits(i * 1.5f));

  TextureTable tex;
  TextureDesc d;
  d.base = data;
  d.width = 8;
  d.channels = 1;
  d.channel_bits[0] = 32;
  d.texel_bytes = 4;
  d.kind = ChannelKind::Float;
  tex[0x1234] = d;

  LaunchConfig cfg;
  cfg.block = {8, 1, 1};
  cfg.textures = &tex;
  exec::launch(m.entries[0], cfg, {arg_u64(0x1234), arg_u64(out)}, e.mem, e.prof);
  for (uint32_t i = 0; i < 8; ++i)
    VCHECK_EQ(as_f32(e.mem.load_scalar(out + i * 4, 4)), i * 1.5f);
}

VTEST(an_unknown_texture_handle_is_named_rather_than_read) {
  // The failure mode this prevents: a handle that was never created is a
  // number like any other, and reading through it would produce plausible
  // garbage from wherever it pointed.
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 t, .param .u64 out)
{
    .reg .b32 %r<8>;
    .reg .f32 %f<8>;
    .reg .b64 %rd<8>;
    ld.param.u64 %rd1, [t];
    mov.u32 %r1, %tid.x;
    tex.1d.v4.f32.s32 {%f1, %f2, %f3, %f4}, [%rd1, {%r1}];
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(16);
  TextureTable tex;
  TextureDesc d;
  d.base = out;
  d.width = 4;
  tex[0x1] = d;
  LaunchConfig cfg;
  cfg.block = {1, 1, 1};
  cfg.textures = &tex;
  auto err = VCAPTURE(Error, exec::launch(m.entries[0], cfg, {arg_u64(0xBEEF), arg_u64(out)},
                                          e.mem, e.prof));
  VCHECK(err.code() == Err::InvalidValue);
}

VTEST(tex_clamps_out_of_range_coordinates_to_the_edge) {
  // cudaAddressModeClamp: the default, and the one that hides bugs if it is
  // wrong, because an off-by-one only shows at the boundary. It applies to
  // float coordinates; an integer coordinate outside the extent reads zero
  // instead, whatever the address mode (an RTX 3060;
  // e2e_texture_int_coords).
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 t, .param .u64 out)
{
    .reg .b32 %r<8>;
    .reg .f32 %f<8>;
    .reg .b64 %rd<8>;
    ld.param.u64 %rd1, [t];
    ld.param.u64 %rd2, [out];
    cvta.to.global.u64 %rd3, %rd2;
    mov.u32 %r1, %tid.x;
    // index = tid - 2, so lanes 0 and 1 fall off the low edge and 6, 7 off
    // the high one.
    sub.s32 %r2, %r1, 2;
    tex.1d.v4.f32.s32 {%f1, %f2, %f3, %f4}, [%rd1, {%r2}];
    cvt.rn.f32.s32 %f5, %r2;
    add.f32 %f5, %f5, 0f3F000000;   // the texel's centre
    tex.1d.v4.f32.f32 {%f6, %f2, %f3, %f4}, [%rd1, {%f5}];
    mul.wide.u32 %rd4, %r1, 4;
    add.s64 %rd5, %rd3, %rd4;
    st.global.f32 [%rd5], %f6;
    st.global.f32 [%rd5+32], %f1;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t data = e.mem.alloc(64);
  uint64_t out = e.mem.alloc(64);
  for (uint32_t i = 0; i < 4; ++i) e.mem.store_scalar(data + i * 4, 4, f32_bits(10.0f + i));
  TextureTable tex;
  TextureDesc d;
  d.base = data;
  d.width = 4;
  d.channel_bits[0] = 32;
  d.texel_bytes = 4;
  d.kind = ChannelKind::Float;
  d.address[0] = TexAddress::Clamp;
  tex[7] = d;
  LaunchConfig cfg;
  cfg.block = {8, 1, 1};
  cfg.textures = &tex;
  exec::launch(m.entries[0], cfg, {arg_u64(7), arg_u64(out)}, e.mem, e.prof);
  const float want[8] = {10, 10, 10, 11, 12, 13, 13, 13};
  const float want_int[8] = {0, 0, 10, 11, 12, 13, 0, 0};
  for (uint32_t i = 0; i < 8; ++i) {
    VCHECK_EQ(as_f32(e.mem.load_scalar(out + i * 4, 4)), want[i]);
    VCHECK_EQ(as_f32(e.mem.load_scalar(out + 32 + i * 4, 4)), want_int[i]);
  }
}

VTEST(a_missing_channel_reads_as_zero_w_included) {
  // An RTX 3060 returns 0 for every channel the format lacks, w included --
  // measured with tex1Dfetch<float4> on a one-channel float texture over
  // linear memory, as here, and for arrays, pitched memory, both read modes
  // and both filters. (The graphics APIs' w = 1 is not what CUDA returns.)
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 t, .param .u64 out)
{
    .reg .b32 %r<8>;
    .reg .f32 %f<8>;
    .reg .b64 %rd<8>;
    ld.param.u64 %rd1, [t];
    ld.param.u64 %rd2, [out];
    cvta.to.global.u64 %rd3, %rd2;
    mov.u32 %r1, 0;
    tex.1d.v4.f32.s32 {%f1, %f2, %f3, %f4}, [%rd1, {%r1}];
    st.global.f32 [%rd3], %f1;
    st.global.f32 [%rd3+4], %f2;
    st.global.f32 [%rd3+8], %f3;
    st.global.f32 [%rd3+12], %f4;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t data = e.mem.alloc(16);
  uint64_t out = e.mem.alloc(32);
  e.mem.store_scalar(data, 4, f32_bits(2.5f));
  TextureTable tex;
  TextureDesc d;
  d.base = data;
  d.width = 1;
  d.channels = 1;
  d.channel_bits[0] = 32;
  d.texel_bytes = 4;
  d.kind = ChannelKind::Float;
  tex[3] = d;
  LaunchConfig cfg;
  cfg.block = {1, 1, 1};
  cfg.textures = &tex;
  exec::launch(m.entries[0], cfg, {arg_u64(3), arg_u64(out)}, e.mem, e.prof);
  VCHECK_EQ(as_f32(e.mem.load_scalar(out, 4)), 2.5f);
  VCHECK_EQ(as_f32(e.mem.load_scalar(out + 4, 4)), 0.0f);
  VCHECK_EQ(as_f32(e.mem.load_scalar(out + 8, 4)), 0.0f);
  VCHECK_EQ(e.mem.load_scalar(out + 12, 4), uint64_t{0});
}

VTEST(a_surface_write_then_read_round_trips) {
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 s)
{
    .reg .b32 %r<8>;
    .reg .b64 %rd<8>;
    ld.param.u64 %rd1, [s];
    mov.u32 %r1, %tid.x;
    shl.b32 %r2, %r1, 2;
    mov.u32 %r3, 0;
    suld.b.2d.b32.trap {%r4}, [%rd1, {%r2, %r3}];
    add.s32 %r5, %r4, 100;
    sust.b.2d.b32.trap [%rd1, {%r2, %r3}], {%r5};
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t data = e.mem.alloc(64);
  for (uint32_t i = 0; i < 4; ++i) e.mem.store_scalar(data + i * 4, 4, i);
  TextureTable tex;
  TextureDesc d;
  d.base = data;
  d.width = 4;
  d.height = 1;
  d.channel_bits[0] = 32;
  d.texel_bytes = 4;
  d.object = TexKind::Surface;
  tex[9] = d;
  LaunchConfig cfg;
  cfg.block = {4, 1, 1};
  cfg.textures = &tex;
  exec::launch(m.entries[0], cfg, {arg_u64(9)}, e.mem, e.prof);
  for (uint32_t i = 0; i < 4; ++i) VCHECK_EQ(e.mem.load_scalar(data + i * 4, 4), uint64_t{i + 100});
}

VTEST(a_surface_access_past_the_edge_faults_rather_than_wrapping) {
  // suld/sust carry a ".trap" out-of-range policy, and it means what it says.
  // Clamping instead would turn an indexing bug into a plausible picture.
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 s)
{
    .reg .b32 %r<8>;
    .reg .b64 %rd<8>;
    ld.param.u64 %rd1, [s];
    mov.u32 %r2, 64;
    mov.u32 %r3, 0;
    suld.b.2d.b32.trap {%r4}, [%rd1, {%r2, %r3}];
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t data = e.mem.alloc(64);
  TextureTable tex;
  TextureDesc d;
  d.base = data;
  d.width = 4;
  d.height = 1;
  d.channel_bits[0] = 32;
  d.texel_bytes = 4;
  d.object = TexKind::Surface;
  tex[9] = d;
  LaunchConfig cfg;
  cfg.block = {1, 1, 1};
  cfg.textures = &tex;
  auto err = VCAPTURE(Error, exec::launch(m.entries[0], cfg, {arg_u64(9)}, e.mem, e.prof));
  VCHECK(err.code() == Err::OutOfBounds);
}

// ---- the alloca stack (PTX ISA 9.7.19) ----
namespace {
// Runs `body` in a one-thread kernel whose results go to out[0..3]
// (%rd10-%rd13); returns them.
std::vector<uint64_t> stack_run(const std::string& body, uint64_t stack_bytes = 1024, const std::string& funcs = "") {
  const std::string ptx = std::string(kHeader) + funcs + R"(
.visible .entry k(.param .u64 out)
{
    .reg .pred %p<4>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<24>;
    ld.param.u64 %rd1, [out];
    mov.u64 %rd10, 0;
    mov.u64 %rd11, 0;
    mov.u64 %rd12, 0;
    mov.u64 %rd13, 0;
)" + body + R"(
    st.global.u64 [%rd1], %rd10;
    st.global.u64 [%rd1+8], %rd11;
    st.global.u64 [%rd1+16], %rd12;
    st.global.u64 [%rd1+24], %rd13;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  const uint64_t out = e.mem.alloc(32);
  LaunchConfig cfg;
  cfg.block = {1, 1, 1};
  cfg.stack_bytes = stack_bytes;
  exec::launch(m.entries.back(), cfg, {arg_u64(out)}, e.mem, e.prof);
  std::vector<uint64_t> got(4);
  e.mem.read(out, got.data(), 32);
  return got;
}
}  // namespace

// alloca moves the pointer down by the size, then down to the alignment,
// and returns it; stacksave reads it and stackrestore puts it back, so the
// next alloca gets the same memory again. The memory holds what is stored.
VTEST(alloca_stacksave_stackrestore) {
  const auto got = stack_run(R"(
    stacksave.u64 %rd2;
    alloca.u64 %rd3, 24, 64;          // 24 bytes, 64-aligned
    alloca.u64 %rd4, 8;               // the default alignment, 8
    mov.u64 %rd5, 0x1122334455667788;
    st.local.u64 [%rd3+16], %rd5;
    st.local.u64 [%rd4], %rd2;
    ld.local.u64 %rd10, [%rd3+16];
    sub.u64 %rd11, %rd2, %rd3;        // how far the first alloca moved it
    sub.u64 %rd12, %rd3, %rd4;
    stackrestore.u64 %rd2;
    alloca.u64 %rd6, 24, 64;
    sub.u64 %rd13, %rd6, %rd3;        // the same block again
)");
  VCHECK_EQ(got[0], uint64_t{0x1122334455667788ull});
  VCHECK_EQ(got[1] % 64, uint64_t{0});
  VCHECK(got[1] >= 24 && got[1] < 24 + 64);
  VCHECK_EQ(got[2], uint64_t{8});
  VCHECK_EQ(got[3], uint64_t{0});
}

// The .u32 forms, and a pointer converted to a generic one and back (what
// nvcc emits around alloca()).
VTEST(alloca_u32_and_generic_pointers) {
  const auto got = stack_run(R"(
    alloca.u32 %r1, 16;
    mov.u32 %r2, 77;
    st.local.u32 [%r1+12], %r2;
    cvt.u64.u32 %rd2, %r1;
    cvta.local.u64 %rd3, %rd2;
    ld.u32 %r3, [%rd3+12];
    cvt.u64.u32 %rd10, %r3;
    stacksave.u32 %r4;
    sub.u32 %r5, %r4, %r1;
    cvt.u64.u32 %rd11, %r5;
)");
  VCHECK_EQ(got[0], uint64_t{77});
  VCHECK_EQ(got[1], uint64_t{0});   // the pointer is the block's lowest address
}

// What a device function allocas is freed when it returns (9.7.19.3): 100
// calls of 100 bytes each fit in a 1 KiB stack only if so.
VTEST(alloca_in_a_device_function_is_freed_when_it_returns) {
  const std::string f = R"(
.func (.param .u64 r) take100()
{
    .reg .b64 %q<4>;
    alloca.u64 %q1, 100;
    stacksave.u64 %q2;
    st.param.u64 [r], %q2;
    ret;
}
)";
  const auto got = stack_run(R"(
    stacksave.u64 %rd2;
    mov.u32 %r1, 0;
LOOP:
    {
      .param .u64 r;
      call (r), take100, ();
      ld.param.u64 %rd3, [r];
    }
    add.u32 %r1, %r1, 1;
    setp.lt.u32 %p1, %r1, 100;
    @%p1 bra LOOP;
    stacksave.u64 %rd4;
    sub.u64 %rd10, %rd2, %rd4;        // the caller's pointer is back where it was
    sub.u64 %rd11, %rd2, %rd3;        // and the callee's was 104 below it
)", 1024, f);
  VCHECK_EQ(got[0], uint64_t{0});
  VCHECK_EQ(got[1], uint64_t{104});
}

VTEST(alloca_overflow_freed_memory_and_bad_restores_are_reported) {
  auto err = VCAPTURE(Error, stack_run("    alloca.u64 %rd3, 2000;\n"));
  VCHECK(err.code() == Err::OutOfBounds);
  VCHECK_CONTAINS(err.message(), "cudaLimitStackSize");
  VCHECK_EQ(stack_run("    alloca.u64 %rd3, 2000;\n    mov.u64 %rd10, 1;\n", 4096)[0], uint64_t{1});
  err = VCAPTURE(Error, stack_run(R"(
    stacksave.u64 %rd2;
    alloca.u64 %rd3, 16;
    stackrestore.u64 %rd2;
    ld.local.u64 %rd10, [%rd3];     // freed
)"));
  VCHECK(err.code() == Err::OutOfBounds);
  VCHECK_CONTAINS(err.message(), "stackrestore has freed");
  err = VCAPTURE(Error, stack_run("    mov.u64 %rd2, 12;\n    stackrestore.u64 %rd2;\n"));
  VCHECK(err.code() == Err::InvalidValue);
  err = VCAPTURE(Error, ptx::parse(std::string(kHeader) +
                                   ".visible .entry k() { .reg .b64 %rd<2>; alloca.u64 %rd1, 8, 3; ret; }\n"));
  VCHECK_CONTAINS(err.message(), "power of two");
}

// ---- atom.b128, st.bulk, istypep ----

// The forms CUDA 13.2's ptxas assembles for sm_100a.
VTEST(b128_atomics_st_bulk_and_istypep_parse_as_ptxas_takes_them) {
  auto m = ptx::parse(R"(.version 8.7
.target sm_100a
.address_size 64
.visible .entry k(.param .u64 p, .param .u64 h)
{
    .reg .pred %p<2>;
    .reg .b128 %q<4>;
    .reg .b64 %rd<4>;
    .reg .b32 %r<4>;
    .shared .align 16 .b8 sm[256];
    ld.param.u64 %rd1, [p];
    ld.param.u64 %rd2, [h];
    atom.global.cas.b128 %q0, [%rd1], %q1, %q2;
    atom.exch.b128 %q3, [%rd1], %q1;
    atom.relaxed.gpu.global.exch.b128 %q3, [%rd1+16], %q2;
    atom.shared.cas.b128 %q0, [sm], %q1, %q2;
    istypep.texref %p0, %rd2;
    istypep.surfref %p1, %rd2;
    istypep.samplerref %p1, %rd2;
    mov.u32 %r1, sm;
    st.bulk.weak.shared::cta [%r1], 64, 0;
    st.bulk [%rd1], 256, 0;
    st.bulk.shared::cta [%r1+64], %rd2, 0;
    ret;
}
)");
  VCHECK_EQ(m.entries.size(), size_t{1});
}

namespace {
const char* kHeader100 = ".version 8.7\n.target sm_100\n.address_size 64\n";
}  // namespace

// atom.cas.b128 swaps all 16 bytes when both halves match, and returns the old
// value either way; atom.exch.b128 always swaps.
VTEST(atom_b128_cas_and_exch) {
  const std::string ptx = std::string(kHeader90) + R"(
.visible .entry k(.param .u64 p)
{
    .reg .b128 %q<4>;
    .reg .b64 %rd<12>;
    ld.param.u64 %rd1, [p];
    ld.global.b128 %q1, [%rd1+16];        // b: the new value
    ld.global.b128 %q2, [%rd1+32];        // c: what is expected
    atom.global.cas.b128 %q0, [%rd1], %q2, %q1;
    st.global.b128 [%rd1+48], %q0;        // old
    atom.global.cas.b128 %q3, [%rd1], %q2, %q1;
    st.global.b128 [%rd1+64], %q3;        // no longer matches: unchanged
    atom.global.exch.b128 %q3, [%rd1+80], %q2;
    st.global.b128 [%rd1+96], %q3;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  const uint64_t p = e.mem.alloc(128);
  const uint64_t init[] = {0x1111, 0x2222,  0xAAAA, 0xBBBB,  0x1111, 0x2222,  0, 0,  0, 0,  0x5555, 0x6666};
  e.mem.write(p, init, sizeof init);
  LaunchConfig cfg;
  cfg.block = {1, 1, 1};
  exec::launch(m.entries[0], cfg, {arg_u64(p)}, e.mem, e.prof);
  uint64_t got[14];
  e.mem.read(p, got, sizeof got);
  // cas compares with b (%q2) and stores c (%q1); exch stores b.
  VCHECK_EQ(got[6], uint64_t{0x1111});   // first cas returned the old value
  VCHECK_EQ(got[7], uint64_t{0x2222});
  VCHECK_EQ(got[0], uint64_t{0xAAAA});   // and stored b = %q1
  VCHECK_EQ(got[1], uint64_t{0xBBBB});
  VCHECK_EQ(got[8], uint64_t{0xAAAA});   // the second saw b, not c: no swap
  VCHECK_EQ(got[9], uint64_t{0xBBBB});
  VCHECK_EQ(got[10], uint64_t{0x1111});  // exch stored %q2
  VCHECK_EQ(got[11], uint64_t{0x2222});
  VCHECK_EQ(got[12], uint64_t{0x5555});  // and returned the old value
  VCHECK_EQ(got[13], uint64_t{0x6666});
}

VTEST(atom_b128_refuses_what_the_isa_rules_out) {
  auto parse = [](const char* header, const std::string& ins) {
    return VCAPTURE(Error, ptx::parse(std::string(header) + ".visible .entry k() { .reg .b128 %q<3>; .reg .b64 %rd<2>; " +
                                      ins + " ret; }\n"));
  };
  VCHECK_CONTAINS(parse(kHeader90, "atom.global.add.b128 %q0, [%rd1], %q1;").message(), ".exch and .cas only");
  VCHECK_CONTAINS(parse(".version 8.3\n.target sm_86\n.address_size 64\n", "atom.global.exch.b128 %q0, [%rd1], %q1;")
                      .message(),
                  "sm_90");
  const std::string ptx = std::string(kHeader90) +
                          ".visible .entry k(.param .u64 p) { .reg .b128 %q<2>; .reg .b64 %rd<2>; ld.param.u64 %rd1, [p]; "
                          "atom.global.exch.b128 %q0, [%rd1+8], %q1; ret; }\n";
  Env e;
  const uint64_t p = e.mem.alloc(64);
  LaunchConfig cfg;
  auto err = VCAPTURE(Error, exec::launch(ptx::parse(ptx).entries[0], cfg, {arg_u64(p)}, e.mem, e.prof));
  VCHECK(err.code() == Err::MisalignedAccess);
}

// st.bulk zeroes exactly its bytes of shared memory; istypep is false for
// every handle (as on an RTX 3060, for texture and surface objects alike).
VTEST(st_bulk_zeroes_shared_memory_and_istypep_is_false) {
  const std::string ptx = std::string(kHeader100) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .pred %p<2>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<8>;
    .shared .align 16 .b8 sm[128];
    ld.param.u64 %rd1, [out];
    mov.u32 %r1, sm;
    mov.u32 %r2, 0;
FILL:
    add.u32 %r3, %r1, %r2;
    st.shared.u32 [%r3], 0xEEEEEEEE;
    add.u32 %r2, %r2, 4;
    setp.lt.u32 %p1, %r2, 128;
    @%p1 bra FILL;
    add.u32 %r4, %r1, 16;
    st.bulk.weak.shared::cta [%r4], 64, 0;
    mov.u32 %r2, 0;
COPY:
    add.u32 %r3, %r1, %r2;
    ld.shared.u32 %r5, [%r3];
    cvt.u64.u32 %rd2, %r2;
    add.u64 %rd3, %rd1, %rd2;
    st.global.u32 [%rd3], %r5;
    add.u32 %r2, %r2, 4;
    setp.lt.u32 %p1, %r2, 128;
    @%p1 bra COPY;
    istypep.texref %p0, %rd1;
    selp.u32 %r6, 1, 0, %p0;
    st.global.u32 [%rd1+128], %r6;
    ret;
}
)";
  Env e;
  const uint64_t out = e.mem.alloc(132);
  LaunchConfig cfg;
  exec::launch(ptx::parse(ptx).entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  for (uint32_t i = 0; i < 32; ++i)
    VCHECK_EQ(e.mem.load_scalar(out + 4 * i, 4), uint64_t{i >= 4 && i < 20 ? 0u : 0xEEEEEEEEu});
  VCHECK_EQ(e.mem.load_scalar(out + 128, 4), uint64_t{0});
  auto run_bad = [&](const std::string& ins) {
    const std::string bad = std::string(kHeader100) + ".visible .entry k(.param .u64 g) { .reg .b64 %rd<2>; "
                            ".shared .align 16 .b8 sm[64]; .reg .b32 %r<2>; mov.u32 %r1, sm; ld.param.u64 %rd1, [g]; " +
                            ins + " ret; }\n";
    return VCAPTURE(Error, exec::launch(ptx::parse(bad).entries[0], cfg, {arg_u64(out)}, e.mem, e.prof));
  };
  VCHECK_CONTAINS(run_bad("st.bulk.shared::cta [%r1], 12, 0;").message(), "multiple of 8");
  VCHECK_CONTAINS(run_bad("st.bulk [%rd1], 16, 0;").message(), "outside shared memory");
}

// suld/sust's .clamp and .zero out-of-range policies (9.7.13.1-2), against
// what an RTX 3060 (sm_86, driver 596.36) returned for the same accesses on
// the same surfaces. The expected values are the card's output, copied.
namespace {
struct SurfCase {
  int x, y, z, layer;
};
// One suld (or sust) per thread at its coordinates, on surface 9. `access`
// is the instruction up to its operands, e.g. "suld.b.2d.b32.clamp"; loads
// write their first component to out[thread].
std::vector<uint32_t> surf_run(const std::string& access, const TextureDesc& d, const std::vector<SurfCase>& cs,
                               Env& e, uint64_t data, bool bare = false) {
  const bool load = access.rfind("suld", 0) == 0;
  const bool layered = access.find(".a1d") != std::string::npos || access.find(".a2d") != std::string::npos;
  const bool v4 = access.find(".v4") != std::string::npos;
  const int dims = access.find(".3d") != std::string::npos ? 3 : access.find("2d") != std::string::npos ? 2 : 1;
  std::string coords = layered ? "%r13, %r10" : "%r10";
  if (dims >= 2) coords += ", %r11";
  if (dims == 3 || (layered && dims == 2)) coords += ", %r12, %r12";
  // `bare`: the scalar access with no vector suffix writes its register with no braces, as NVRTC does.
  const std::string regs = v4 ? "{%r20, %r21, %r22, %r23}" : bare ? "%r20" : "{%r20}";
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 s, .param .u64 c, .param .u64 out)
{
    .reg .b32 %r<30>;
    .reg .b64 %rd<8>;
    ld.param.u64 %rd1, [s];
    ld.param.u64 %rd2, [c];
    ld.param.u64 %rd3, [out];
    mov.u32 %r1, %tid.x;
    mul.wide.u32 %rd4, %r1, 16;
    add.u64 %rd5, %rd2, %rd4;
    ld.global.v4.u32 {%r10, %r11, %r12, %r13}, [%rd5];
    mov.u32 %r20, 0xABCD0000;
    add.u32 %r20, %r20, %r1;
    mov.u32 %r21, 0xA1;
    mov.u32 %r22, 0xA2;
    mov.u32 %r23, 0xA3;
)" + (load ? "    " + access + " " + regs + ", [%rd1, {" + coords + "}];\n"
           : "    " + access + " [%rd1, {" + coords + "}], " + regs + ";\n") + R"(
    mul.wide.u32 %rd4, %r1, 4;
    add.u64 %rd6, %rd3, %rd4;
    st.global.u32 [%rd6], %r20;
    ret;
}
)";
  auto m = ptx::parse(ptx);
  std::vector<int32_t> c;
  for (const SurfCase& k : cs) c.insert(c.end(), {k.x, k.y, k.z, k.layer});
  const uint64_t pc = e.mem.alloc(c.size() * 4), out = e.mem.alloc(cs.size() * 4);
  e.mem.write(pc, c.data(), c.size() * 4);
  TextureTable tex;
  tex[9] = d;
  tex[9].base = data;
  tex[9].object = TexKind::Surface;
  LaunchConfig cfg;
  cfg.block = {static_cast<uint32_t>(cs.size()), 1, 1};
  cfg.textures = &tex;
  exec::launch(m.entries[0], cfg, {arg_u64(9), arg_u64(pc), arg_u64(out)}, e.mem, e.prof);
  std::vector<uint32_t> got(cs.size());
  e.mem.read(out, got.data(), got.size() * 4);
  return got;
}
TextureDesc surf_desc(uint32_t w, uint32_t h, uint32_t depth = 0, uint32_t layers = 0) {
  TextureDesc d;
  d.width = w;
  d.height = h;
  d.depth = depth;
  d.layers = layers;
  d.channel_bits[0] = 32;
  d.texel_bytes = 4;
  return d;
}
std::string hex_list(const std::vector<uint32_t>& v) {
  std::string s;
  char b[12];
  for (uint32_t x : v) {
    std::snprintf(b, sizeof b, "%x ", x);
    s += b;
  }
  return s;
}
}  // namespace

// 2D, 8 x 4 u32 texels holding 0x1000 * y + x (32 bytes a row).
VTEST(surface_clamp_and_zero_2d_as_an_rtx_3060_reads_them) {
  Env e;
  const uint64_t data = e.mem.alloc(128);
  for (uint32_t i = 0; i < 32; ++i) e.mem.store_scalar(data + 4 * i, 4, 0x1000u * (i / 8) + i % 8);
  const TextureDesc d = surf_desc(8, 4);
  const int xs[] = {-8, -4, 0, 4, 28, 32, 36, 64, 1000}, ys[] = {-2, -1, 0, 3, 4, 9};
  std::vector<SurfCase> cs;
  for (int y : ys)
    for (int x : xs) cs.push_back({x, y, 0, 0});
  // The card's output, row by row (y = -2, -1, 0, 3, 4, 9).
  const std::vector<uint32_t> clamp = {
      0, 0, 0, 1, 7, 7, 7, 7, 7,  0, 0, 0, 1, 7, 7, 7, 7, 7,  0, 0, 0, 1, 7, 7, 7, 7, 7,
      0x3000, 0x3000, 0x3000, 0x3001, 0x3007, 0x3007, 0x3007, 0x3007, 0x3007,
      0x3000, 0x3000, 0x3000, 0x3001, 0x3007, 0x3007, 0x3007, 0x3007, 0x3007,
      0x3000, 0x3000, 0x3000, 0x3001, 0x3007, 0x3007, 0x3007, 0x3007, 0x3007};
  const std::vector<uint32_t> zero = {
      0, 0, 0, 0, 0, 0, 0, 0, 0,  0, 0, 0, 0, 0, 0, 0, 0, 0,  0, 0, 0, 1, 7, 0, 0, 0, 0,
      0, 0, 0x3000, 0x3001, 0x3007, 0, 0, 0, 0,  0, 0, 0, 0, 0, 0, 0, 0, 0,  0, 0, 0, 0, 0, 0, 0, 0, 0};
  VCHECK_EQ(hex_list(surf_run("suld.b.2d.b32.clamp", d, cs, e, data)), hex_list(clamp));
  VCHECK_EQ(hex_list(surf_run("suld.b.2d.b32.zero", d, cs, e, data)), hex_list(zero));
  // 8-bit loads clamp by the byte, not the texel: x = 32 reads byte 31.
  std::vector<SurfCase> c8;
  for (int x : {-3, -1, 0, 1, 29, 30, 31, 32, 33, 35, 100}) c8.push_back({x, 1, 0, 0});
  std::vector<uint32_t> b8 = surf_run("suld.b.2d.b8.clamp", d, c8, e, data);
  for (uint32_t& v : b8) v &= 0xFF;
  VCHECK_EQ(hex_list(b8), hex_list({0, 0, 0, 0x10, 0x10, 0, 0, 0, 0, 0, 0}));
}

// A scalar access (no .v2/.v4 suffix) names its one register without braces -- NVRTC writes
// `suld.b.2d.b32.zero %f1, [...]` and `sust.b.2d.b32.zero [...], %f1`, as LuisaCompute's CUDA backend
// emits them for a read or write of one 32-bit channel -- and means what the braced one-element list means.
VTEST(scalar_surface_accesses_without_braces_match_the_braced_form) {
  Env e;
  const uint64_t data = e.mem.alloc(128);
  for (uint32_t i = 0; i < 32; ++i) e.mem.store_scalar(data + 4 * i, 4, 0x1000u * (i / 8) + i % 8);
  const TextureDesc d = surf_desc(8, 4);
  const SurfCase cs[] = {{-4, 1, 0, 0}, {0, 0, 0, 0}, {4, 3, 0, 0}, {28, 2, 0, 0}, {32, 1, 0, 0}, {20, 9, 0, 0}};
  const std::vector<SurfCase> all(std::begin(cs), std::end(cs));
  for (const char* policy : {".clamp", ".zero"}) {
    const std::string load = std::string("suld.b.2d.b32") + policy;
    VCHECK_EQ(hex_list(surf_run(load, d, all, e, data, /*bare=*/true)), hex_list(surf_run(load, d, all, e, data)));
  }
  // The store writes the same texel either way.
  for (int bare = 0; bare < 2; ++bare) {
    Env e2;
    const uint64_t at = e2.mem.alloc(128);
    for (uint32_t i = 0; i < 32; ++i) e2.mem.store_scalar(at + 4 * i, 4, 0x1000u * (i / 8) + i % 8);
    surf_run("sust.b.2d.b32.zero", surf_desc(8, 4), {{28, 1, 0, 0}}, e2, at, bare != 0);
    for (uint32_t i = 0; i < 32; ++i) {
      const bool here = i == 8 + 7;
      VCHECK_EQ(e2.mem.load_scalar(at + 4 * i, 4), here ? uint64_t{0xABCD0000u} : uint64_t{0x1000u * (i / 8) + i % 8});
    }
  }
}

// A vector suffix and the registers named must agree.
VTEST(a_surface_access_whose_registers_disagree_with_its_vector_suffix_is_refused) {
  for (const char* body : {"suld.b.2d.v4.b32.zero %r1, [%rd1, {%r2, %r3}];",
                           "suld.b.2d.b32.zero {%r1, %r2}, [%rd1, {%r2, %r3}];",
                           "sust.b.2d.v2.b32.zero [%rd1, {%r2, %r3}], %r1;",
                           "sust.b.2d.b32.zero [%rd1, {%r2, %r3}], {%r1, %r2};"}) {
    std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 s)
{
    .reg .b32 %r<8>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [s];
    mov.u32 %r2, 0;
    mov.u32 %r3, 0;
    )" + body + R"(
    ret;
}
)";
    bool refused = false;
    try {
      auto m = ptx::parse(ptx);
      Env e;
      LaunchConfig cfg;
      cfg.block = {1, 1, 1};
      exec::launch(m.entries[0], cfg, {arg_u64(9)}, e.mem, e.prof);
    } catch (const Error&) {
      refused = true;
    }
    VCHECK(refused);
  }
}

// Stores land where a load would read (.clamp) or not at all (.zero).
VTEST(surface_clamp_and_zero_stores_as_an_rtx_3060_makes_them) {
  const SurfCase cs[] = {{-4, 1, 0, 0}, {-8, 1, 0, 0}, {32, 1, 0, 0}, {28, 1, 0, 0},
                         {36, 1, 0, 0}, {100, 1, 0, 0}, {8, -1, 0, 0}, {8, 7, 0, 0}};
  // The texel each store changed on the card, as (x, y); (-1, -1) for none.
  const int clamp_at[][2] = {{0, 1}, {0, 1}, {7, 1}, {7, 1}, {7, 1}, {7, 1}, {2, 0}, {2, 3}};
  const int zero_at[][2] = {{-1, -1}, {-1, -1}, {-1, -1}, {7, 1}, {-1, -1}, {-1, -1}, {-1, -1}, {-1, -1}};
  for (int policy = 0; policy < 2; ++policy)
    for (int k = 0; k < 8; ++k) {
      Env e;
      const uint64_t data = e.mem.alloc(128);
      for (uint32_t i = 0; i < 32; ++i) e.mem.store_scalar(data + 4 * i, 4, 0x1000u * (i / 8) + i % 8);
      surf_run(policy ? "sust.b.2d.b32.zero" : "sust.b.2d.b32.clamp", surf_desc(8, 4), {cs[k]}, e, data);
      const int* at = policy ? zero_at[k] : clamp_at[k];
      for (uint32_t i = 0; i < 32; ++i) {
        const bool here = int(i % 8) == at[0] && int(i / 8) == at[1];
        VCHECK_EQ(e.mem.load_scalar(data + 4 * i, 4), here ? uint64_t{0xABCD0000u} : uint64_t{0x1000u * (i / 8) + i % 8});
      }
    }
}

// A 16-byte .v4 on a 24-byte 1D row: .clamp reads and writes at byte 0 (the
// last aligned place it fits), and .zero treats the whole access as out of
// range when part of it is. Then 3D and layered 2D, per coordinate.
VTEST(surface_clamp_and_zero_vectors_3d_and_layers_as_an_rtx_3060_does) {
  {
    Env e;
    const uint64_t data = e.mem.alloc(64);
    for (uint32_t i = 0; i < 6; ++i) e.mem.store_scalar(data + 4 * i, 4, i);
    const TextureDesc d = surf_desc(6, 0);
    std::vector<SurfCase> cs;
    for (int x : {-16, 0, 16, 32, 48}) cs.push_back({x, 0, 0, 0});
    VCHECK_EQ(hex_list(surf_run("suld.b.1d.v4.b32.clamp", d, cs, e, data)), hex_list({0, 0, 0, 0, 0}));
    VCHECK_EQ(hex_list(surf_run("suld.b.1d.v4.b32.zero", d, cs, e, data)), hex_list({0, 0, 0, 0, 0}));
    // The first component alone does not show .zero's whole-access rule
    // (texel 0 is 0), so the store side does: at x = 16 nothing is written.
    surf_run("sust.b.1d.v4.b32.zero", d, {{16, 0, 0, 0}}, e, data);
    for (uint32_t i = 0; i < 6; ++i) VCHECK_EQ(e.mem.load_scalar(data + 4 * i, 4), uint64_t{i});
    surf_run("sust.b.1d.v4.b32.clamp", d, {{16, 0, 0, 0}}, e, data);
    const uint32_t after[] = {0xABCD0000u, 0xA1, 0xA2, 0xA3, 4, 5};
    for (uint32_t i = 0; i < 6; ++i) VCHECK_EQ(e.mem.load_scalar(data + 4 * i, 4), uint64_t{after[i]});
  }
  {
    Env e;   // 3D, 4 x 2 x 3, 0x100 z + 0x10 y + x
    const uint64_t data = e.mem.alloc(128);
    for (uint32_t z = 0; z < 3; ++z)
      for (uint32_t y = 0; y < 2; ++y)
        for (uint32_t x = 0; x < 4; ++x) e.mem.store_scalar(data + 4 * ((z * 2 + y) * 4 + x), 4, 0x100 * z + 0x10 * y + x);
    const std::vector<SurfCase> cs = {{4, 1, 1, 0}, {16, 1, 1, 0}, {4, 5, 1, 0}, {4, 1, 3, 0}, {4, 1, -1, 0}, {-4, -1, 7, 0}};
    VCHECK_EQ(hex_list(surf_run("suld.b.3d.b32.clamp", surf_desc(4, 2, 3), cs, e, data)),
              hex_list({0x111, 0x113, 0x111, 0x211, 0x11, 0x200}));
    VCHECK_EQ(hex_list(surf_run("suld.b.3d.b32.zero", surf_desc(4, 2, 3), cs, e, data)),
              hex_list({0x111, 0, 0, 0, 0, 0}));
  }
  {
    Env e;   // layered 2D, 4 x 2, 3 layers, 0x100 layer + 0x10 y + x; -1 is layer 0xFFFFFFFF
    const uint64_t data = e.mem.alloc(128);
    for (uint32_t l = 0; l < 3; ++l)
      for (uint32_t y = 0; y < 2; ++y)
        for (uint32_t x = 0; x < 4; ++x) e.mem.store_scalar(data + 4 * ((l * 2 + y) * 4 + x), 4, 0x100 * l + 0x10 * y + x);
    const std::vector<SurfCase> cs = {{4, 1, 0, 1}, {4, 1, 0, 3}, {4, 1, 0, 5}, {4, 1, 0, -1}, {16, 3, 0, 2}};
    VCHECK_EQ(hex_list(surf_run("suld.b.a2d.b32.clamp", surf_desc(4, 2, 0, 3), cs, e, data)),
              hex_list({0x111, 0x211, 0x211, 0x211, 0x213}));
    VCHECK_EQ(hex_list(surf_run("suld.b.a2d.b32.zero", surf_desc(4, 2, 0, 3), cs, e, data)),
              hex_list({0x111, 0, 0, 0, 0}));
  }
}

// Misaligned x faults under every policy, as on the card.
VTEST(surface_clamp_and_zero_fault_on_a_misaligned_x) {
  Env e;
  const uint64_t data = e.mem.alloc(128);
  for (const char* a : {"suld.b.2d.b32.clamp", "suld.b.2d.b32.zero"}) {
    auto err = VCAPTURE(Error, surf_run(a, surf_desc(8, 4), {{29, 1, 0, 0}}, e, data));
    VCHECK(err.code() == Err::MisalignedAccess);
  }
}

// Linear filtering against a table recorded on an RTX 3060 (sm_86) running the
// same fetches on the same textures (the whole rule set is checked bit for bit
// by e2e_texture_filtering; these are its corners, runnable without nvcc):
// the 8-bit weight rounding halves up (x = 1 + 127.5/256 and 1 + 128.5/256), a
// 1D texture is 2D at y = 0 so border mode blends in half a border row, the
// f32 sum rounds ties away from zero, unorm8 filters as 16-bit (u*257) and
// half rounds to half, snorm16 clamps -32768 only after the blend, and the
// trilinear weights -- read directly off a texture whose texels are 1 and 512
// -- split z, then x, then y, including at the corners where the split is a
// tie and beyond the far edges, where clamp mode clamps the coordinate first.
VTEST(tex_linear_filtering_matches_hardware) {
  std::string ptx = std::string(kHeader) + R"(
.visible .entry t1(.param .u64 t, .param .f32 x, .param .u64 out)
{
    .reg .f32 %f<8>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [t];
    ld.param.f32 %f5, [x];
    ld.param.u64 %rd2, [out];
    cvta.to.global.u64 %rd3, %rd2;
    tex.1d.v4.f32.f32 {%f1, %f2, %f3, %f4}, [%rd1, {%f5}];
    st.global.v4.f32 [%rd3], {%f1, %f2, %f3, %f4};
    ret;
}
.visible .entry t2(.param .u64 t, .param .f32 x, .param .f32 y, .param .u64 out)
{
    .reg .f32 %f<8>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [t];
    ld.param.f32 %f5, [x];
    ld.param.f32 %f6, [y];
    ld.param.u64 %rd2, [out];
    cvta.to.global.u64 %rd3, %rd2;
    tex.2d.v4.f32.f32 {%f1, %f2, %f3, %f4}, [%rd1, {%f5, %f6}];
    st.global.v4.f32 [%rd3], {%f1, %f2, %f3, %f4};
    ret;
}
.visible .entry t3(.param .u64 t, .param .f32 x, .param .f32 y, .param .f32 z, .param .u64 out)
{
    .reg .f32 %f<8>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [t];
    ld.param.f32 %f5, [x];
    ld.param.f32 %f6, [y];
    ld.param.f32 %f7, [z];
    ld.param.u64 %rd2, [out];
    cvta.to.global.u64 %rd3, %rd2;
    tex.3d.v4.f32.f32 {%f1, %f2, %f3, %f4}, [%rd1, {%f5, %f6, %f7, %f7}];
    st.global.v4.f32 [%rd3], {%f1, %f2, %f3, %f4};
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  const uint64_t out = e.mem.alloc(16);
  auto argf = [](float f) {
    std::vector<uint8_t> b(4);
    std::memcpy(b.data(), &f, 4);
    return b;
  };
  auto texture = [&](uint32_t w, uint32_t h, uint32_t dpt, ChannelKind kind, uint32_t bits,
                     uint32_t channels, bool normalized_read, TexAddress mode, const void* data) {
    TextureDesc d;
    d.width = w;
    d.height = h;
    d.depth = dpt;
    d.kind = kind;
    d.channels = channels;
    for (uint32_t c = 0; c < channels; ++c) d.channel_bits[c] = bits;
    d.texel_bytes = bits / 8 * channels;
    d.pitch_bytes = w * d.texel_bytes;
    d.read_as_normalized_float = normalized_read;
    d.filter = TexFilter::Linear;
    for (auto& a : d.address) a = mode;
    const uint64_t bytes = uint64_t{d.pitch_bytes} * (h ? h : 1) * (dpt ? dpt : 1);
    d.base = e.mem.alloc(bytes);
    e.mem.write(d.base, data, bytes);
    return d;
  };
  TextureTable tex;
  LaunchConfig cfg;
  cfg.textures = &tex;
  auto fetch = [&](int entry, const TextureDesc& d, std::vector<float> c) {
    tex[0x7777] = d;
    std::vector<std::vector<uint8_t>> args{arg_u64(0x7777)};
    for (float v : c) args.push_back(argf(v));
    args.push_back(arg_u64(out));
    exec::launch(m.entries[entry], cfg, args, e.mem, e.prof);
    std::array<uint32_t, 4> r{};
    e.mem.read(out, r.data(), 16);
    return r;
  };

  // 1D float [3, -5, 7, 11], clamp and border.
  const float t1[4] = {3.f, -5.f, 7.f, 11.f};
  const float xs[] = {0x1p-1f, 0x1.7f8p+0f, 0x1.808p+0f, 0x1.266666p+1f, -0x1.666666p-1f, 0x1.39999ap+2f};
  const uint32_t want_clamp[] = {0x40400000u, 0xc0a00000u, 0xc09e8000u, 0x40938000u, 0x40400000u, 0x41300000u};
  const uint32_t want_border[] = {0x3fc00000u, 0xc0200000u, 0xc01d0000u, 0x40150000u, 0x00000000u, 0x00000000u};
  for (int mode = 0; mode < 2; ++mode) {
    const TextureDesc d = texture(4, 0, 0, ChannelKind::Float, 32, 1, false,
                                  mode ? TexAddress::Border : TexAddress::Clamp, t1);
    for (int i = 0; i < 6; ++i) VCHECK_EQ(fetch(0, d, {xs[i]})[0], (mode ? want_border : want_clamp)[i]);
  }

  struct Case2 { float x, y; std::array<uint32_t, 4> want; };
  const uint8_t u8[16] = {0, 255, 17, 200, 91, 3, 128, 64, 250, 5, 77, 1, 33, 190, 222, 100};
  const Case2 cu8[] = {
      {0x1.ccccccp-1f, 0x1.4cccccp+0f, {0x3f0a568au, 0x3ebd7cbdu, 0x3ef144f1u, 0x3e77e4f8u}},
      {0x1.451eb8p+0f, 0x1.3851ecp-1f, {0x3e8e5c8eu, 0x3e8f228fu, 0x3ee0aee1u, 0x3ebc48bcu}},
      {0x1.8p+0f, 0x1.8p+0f, {0x3e048485u, 0x3f3ebebfu, 0x3f5ededfu, 0x3ec8c8c9u}}};
  const TextureDesc du8 = texture(2, 2, 0, ChannelKind::Unsigned, 8, 4, true, TexAddress::Clamp, u8);
  for (const auto& c : cu8) VCHECK(fetch(1, du8, {c.x, c.y}) == c.want);

  const uint16_t h16[16] = {0x3c00, 0xc000, 0x3555, 0x7bff, 0x0001, 0x4248, 0xbc00, 0x3800,
                            0x5a00, 0x2e66, 0x0400, 0xc248, 0x3bff, 0x1400, 0x77ff, 0x6bff};
  const Case2 ch[] = {
      {0x1.ccccccp-1f, 0x1.4cccccp+0f, {0x42b96000u, 0x3d530000u, 0x4623e000u, 0x46106000u}},
      {0x1.451eb8p+0f, 0x1.3851ecp-1f, {0x40996000u, 0x3fde2000u, 0x452fe000u, 0x46596000u}},
      {0x1.8a3d7p-1f, 0x1.35c29p+0f, {0x42c84000u, 0xbdfec000u, 0x45c3e000u, 0x46642000u}}};
  const TextureDesc dh = texture(2, 2, 0, ChannelKind::Float, 16, 4, false, TexAddress::Clamp, h16);
  for (const auto& c : ch) VCHECK(fetch(1, dh, {c.x, c.y}) == c.want);

  const int16_t s16[16] = {-32768, 32767, -1, 1000, 12345, -32768, -30000, 5,
                           7, -7, 32000, -32000, -32768, -32768, 100, -100};
  const Case2 cs[] = {
      {0x1.ccccccp-1f, 0x1.4cccccp+0f, {0xbed2e1a6u, 0xbe8e0d1cu, 0x3ecc1d98u, 0xbeeed9deu}},
      {0x1.451eb8p+0f, 0x1.3851ecp-1f, {0xbd112122u, 0xbf100120u, 0xbf1a4b35u, 0xbc890112u}},
      {0x1.333334p-1f, 0x1.333334p-1f, {0xbf495593u, 0x3f34ff6au, 0x3bb40168u, 0xbd813102u}}};
  const TextureDesc ds = texture(2, 2, 0, ChannelKind::Signed, 16, 4, true, TexAddress::Clamp, s16);
  for (const auto& c : cs) VCHECK(fetch(1, ds, {c.x, c.y}) == c.want);

  // Trilinear weights: texel k is 1 or 512 in channel k/2, so each result
  // channel is (w_even + 512 w_odd) / 256.
  float w3[32] = {};
  for (int i = 0; i < 8; ++i) w3[i * 4 + i / 2] = (i % 2) ? 512.f : 1.f;
  const TextureDesc d3 = texture(2, 2, 2, ChannelKind::Float, 32, 4, false, TexAddress::Clamp, w3);
  struct Case3 { float x, y, z; std::array<uint32_t, 4> want; };
  auto at = [](int a, int b, int c) { return std::array<float, 3>{0.5f + a / 256.f, 0.5f + b / 256.f, 0.5f + c / 256.f}; };
  const std::pair<std::array<int, 3>, std::array<uint32_t, 4>> c3[] = {
      {{0, 120, 240}, {0x3d100000u, 0x3ce00000u, 0x3f000000u, 0x3ee00000u}},
      {{120, 0, 240}, {0x41804000u, 0x00000000u, 0x43627f00u, 0x00000000u}},
      {{15, 240, 120}, {0x3d000000u, 0x4183c000u, 0x3ce00000u, 0x4166a000u}},
      {{30, 120, 120}, {0x41820000u, 0x4181c000u, 0x41638000u, 0x41632000u}},
      {{45, 60, 75}, {0x4241c800u, 0x41811800u, 0x41a17800u, 0x40c1e000u}},
      {{120, 120, 240}, {0x41004000u, 0x41004000u, 0x42f08600u, 0x42d47800u}},
      {{255, 1, 128}, {0x437e0000u, 0x40000000u, 0x437e0000u, 0x40000000u}}};
  for (const auto& [abc, want] : c3) {
    const auto p = at(abc[0], abc[1], abc[2]);
    VCHECK(fetch(2, d3, {p[0], p[1], p[2]}) == want);
  }
  const Case3 far[] = {
      {0x1.266666p+1f, 0x1.b33334p+0f, 0x1.733334p+1f, {0x00000000u, 0x00000000u, 0x00000000u, 0x44000000u}},
      {-0x1.99999ap-2f, 0x1.99999ap-1f, 0x1.19999ap+1f, {0x00000000u, 0x00000000u, 0x3f330000u, 0x3e9a0000u}}};
  for (const auto& c : far) VCHECK(fetch(2, d3, {c.x, c.y, c.z}) == c.want);
}

// Signed 8-bit normalized texels are refused under a linear filter, by name.
// Linear filtering of signed 8-bit normalized texels is implemented (it was
// refused until the exact blend was fitted to an RTX 3060, see the blend in
// interpreter.cpp). At a texel's centre all the weight is on that texel, and
// the result is the texel's 16-bit form over 32767 -- the same figures the
// card gathers with tld4 (64 is 16513/32767, -64 is -16512/32767).
VTEST(tex_linear_filtering_of_signed_8bit_normalized_hits_the_card_figures) {
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 t, .param .f32 x, .param .u64 out)
{
    .reg .f32 %f<8>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [t];
    ld.param.u64 %rd2, [out];
    cvta.to.global.u64 %rd3, %rd2;
    ld.param.f32 %f5, [x];
    tex.1d.v4.f32.f32 {%f1, %f2, %f3, %f4}, [%rd1, {%f5}];
    st.global.f32 [%rd3], %f1;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  const uint64_t out = e.mem.alloc(16), data = e.mem.alloc(16);
  const int8_t s8[4] = {64, -64, 64, -64};
  e.mem.write(data, s8, 4);
  TextureTable tex;
  TextureDesc d;
  d.base = data;
  d.width = 4;
  d.kind = ChannelKind::Signed;
  d.channel_bits[0] = 8;
  d.texel_bytes = 1;
  d.read_as_normalized_float = true;
  d.filter = TexFilter::Linear;
  tex[0x42] = d;
  LaunchConfig cfg;
  cfg.textures = &tex;
  auto run = [&](float x) {
    std::vector<uint8_t> xa(4);
    std::memcpy(xa.data(), &x, 4);
    exec::launch(m.entries[0], cfg, {arg_u64(0x42), xa, arg_u64(out)}, e.mem, e.prof);
    return static_cast<uint32_t>(e.mem.load_scalar(out, 4));
  };
  VCHECK_EQ(run(0.5f), 0x3f010302u);   // texel 0: 64
  VCHECK_EQ(run(1.5f), 0xbf010102u);   // texel 1: -64
}

// Wrap and mirror are defined for normalized coordinates only; with
// unnormalized ones a real GPU clamps (measured on an RTX 3060: texels
// [3, -5, 7, 11] give 3, 11, 11, 11, 3 at x = -1.3, 4.6, 5.2, 9.7, -4.1 in
// both modes, point and linear alike).
VTEST(tex_wrap_and_mirror_clamp_unnormalized_coordinates) {
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 t, .param .f32 x, .param .u64 out)
{
    .reg .f32 %f<8>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [t];
    ld.param.f32 %f5, [x];
    ld.param.u64 %rd2, [out];
    cvta.to.global.u64 %rd3, %rd2;
    tex.1d.v4.f32.f32 {%f1, %f2, %f3, %f4}, [%rd1, {%f5}];
    st.global.f32 [%rd3], %f1;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  const uint64_t out = e.mem.alloc(16), data = e.mem.alloc(16);
  const float t[4] = {3.f, -5.f, 7.f, 11.f};
  e.mem.write(data, t, 16);
  const float xs[] = {-1.3f, 4.6f, 5.2f, 9.7f, -4.1f};
  const float want[] = {3.f, 11.f, 11.f, 11.f, 3.f};
  for (TexAddress mode : {TexAddress::Wrap, TexAddress::Mirror})
    for (TexFilter filter : {TexFilter::Point, TexFilter::Linear}) {
      TextureTable tex;
      TextureDesc d;
      d.base = data;
      d.width = 4;
      d.pitch_bytes = 16;
      d.kind = ChannelKind::Float;
      d.channel_bits[0] = 32;
      d.texel_bytes = 4;
      d.filter = filter;
      for (auto& a : d.address) a = mode;
      tex[0x43] = d;
      LaunchConfig cfg;
      cfg.textures = &tex;
      for (int i = 0; i < 5; ++i) {
        std::vector<uint8_t> xa(4);
        std::memcpy(xa.data(), &xs[i], 4);
        exec::launch(m.entries[0], cfg, {arg_u64(0x43), xa, arg_u64(out)}, e.mem, e.prof);
        VCHECK_EQ(as_f32(e.mem.load_scalar(out, 4)), want[i]);
      }
    }
}

// Layered and cubemap fetches against a table recorded on an RTX 3060: a 1D
// layered texture read with layer indices past both ends (a negative index
// is a huge unsigned one, and both read the last layer) under linear
// filtering and border addressing, where a layer filters as true 1D -- unlike
// a plain 1D texture, no half border row -- and a 2x2 cubemap whose texel
// (face f, i) is 10f + i, at the axis directions, at directions that tie
// between axes (the face goes to z, then y, then x), and inside faces, point
// and linear (which stays inside the face).
VTEST(tex_layered_and_cubemap_fetches_match_hardware) {
  std::string ptx = std::string(kHeader) + R"(
.visible .entry a1(.param .u64 t, .param .f32 x, .param .u32 l, .param .u64 out)
{
    .reg .b32 %r<4>;
    .reg .f32 %f<8>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [t];
    ld.param.f32 %f5, [x];
    ld.param.u32 %r1, [l];
    ld.param.u64 %rd2, [out];
    cvta.to.global.u64 %rd3, %rd2;
    tex.a1d.v4.f32.f32 {%f1, %f2, %f3, %f4}, [%rd1, {%r1, %f5}];
    st.global.f32 [%rd3], %f1;
    ret;
}
.visible .entry cube(.param .u64 t, .param .f32 x, .param .f32 y, .param .f32 z, .param .u64 out)
{
    .reg .f32 %f<8>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [t];
    ld.param.f32 %f5, [x];
    ld.param.f32 %f6, [y];
    ld.param.f32 %f7, [z];
    ld.param.u64 %rd2, [out];
    cvta.to.global.u64 %rd3, %rd2;
    tex.cube.v4.f32.f32 {%f1, %f2, %f3, %f4}, [%rd1, {%f5, %f6, %f7, %f7}];
    st.global.f32 [%rd3], %f1;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  const uint64_t out = e.mem.alloc(16);
  auto argf = [](float f) { std::vector<uint8_t> b(4); std::memcpy(b.data(), &f, 4); return b; };
  auto argu = [](uint32_t v) { std::vector<uint8_t> b(4); std::memcpy(b.data(), &v, 4); return b; };
  TextureTable tex;
  LaunchConfig cfg;
  cfg.textures = &tex;
  auto base = [&](const float* data, size_t n, uint32_t w, uint32_t h) {
    TextureDesc d;
    d.width = w;
    d.height = h;
    d.kind = ChannelKind::Float;
    d.channel_bits[0] = 32;
    d.texel_bytes = 4;
    d.pitch_bytes = w * 4;
    d.base = e.mem.alloc(n * 4);
    e.mem.write(d.base, data, n * 4);
    return d;
  };

  const float t1[12] = {3, -5, 7, 11, 100, 200, 300, 400, -1, -2, -4, -8};
  TextureDesc d1 = base(t1, 12, 4, 0);
  d1.layers = 3;
  d1.filter = TexFilter::Linear;
  for (auto& a : d1.address) a = TexAddress::Border;
  tex[0x51] = d1;
  const struct { float x; int32_t l; uint32_t want; } c1[] = {
      {0x1.333334p-2f, 0, 0x4019c000u}, {0x1.b33334p+0f, 1, 0x435bec00u}, {0x1.f33334p+1f, 2, 0xc09a0000u},
      {0x1.4p+1f, 5, 0xc0800000u}, {0x1.4p+0f, -1, 0xbfe00000u}, {0x1.19999ap+2f, 0, 0x3f8f0000u}};
  for (const auto& c : c1) {
    exec::launch(m.entries[0], cfg, {arg_u64(0x51), argf(c.x), argu(static_cast<uint32_t>(c.l)), arg_u64(out)},
                 e.mem, e.prof);
    VCHECK_EQ(e.mem.load_scalar(out, 4), uint64_t{c.want});
  }

  float tc[24];
  for (int f = 0; f < 6; ++f)
    for (int i = 0; i < 4; ++i) tc[f * 4 + i] = 10.f * f + i;
  const float dirs[12][3] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1},
                             {1, 1, 0}, {-1, 1, 1}, {1, -1, -1}, {0x1.ccccccp-1f, 0x1.333334p-2f, -0x1.333334p-1f},
                             {-0x1.99999ap-3f, -0x1.99999ap-1f, 0x1p-1f}, {0x1p-2f, 0x1.99999ap-4f, 0x1.fae148p-1f}};
  const uint32_t want[2][12] = {
      {0x40400000u, 0x41500000u, 0x41b80000u, 0x42040000u, 0x422c0000u, 0x42540000u,
       0x41b80000u, 0x42200000u, 0x42500000u, 0x3f800000u, 0x41f00000u, 0x42240000u},
      {0x3fc00000u, 0x41380000u, 0x41ac0000u, 0x41fc0000u, 0x42260000u, 0x424e0000u,
       0x41b00000u, 0x42200000u, 0x42500000u, 0x3fab0000u, 0x41f20000u, 0x42263400u}};
  for (int lin = 0; lin < 2; ++lin) {
    TextureDesc dc = base(tc, 24, 2, 2);
    dc.cubemap = true;
    dc.normalized_coords = true;
    dc.filter = lin ? TexFilter::Linear : TexFilter::Point;
    tex[0x52] = dc;
    for (int i = 0; i < 12; ++i) {
      exec::launch(m.entries[1], cfg,
                   {arg_u64(0x52), argf(dirs[i][0]), argf(dirs[i][1]), argf(dirs[i][2]), arg_u64(out)},
                   e.mem, e.prof);
      VCHECK_EQ(e.mem.load_scalar(out, 4), uint64_t{want[lin][i]});
    }
  }
  // A layered fetch of a texture that is not layered is named, not guessed at.
  tex[0x53] = base(t1, 4, 4, 0);
  auto err = VCAPTURE(Error, exec::launch(m.entries[0], cfg, {arg_u64(0x53), argf(1.f), argu(0), arg_u64(out)},
                                          e.mem, e.prof));
  VCHECK_CONTAINS(err.message(), "geometry does not match");
}

// Layered surfaces: sust/suld .a2d address a layer first, then bytes along x
// and rows along y; a layer past the end faults under .trap, and a 1D
// layered access to a 2D layered surface is refused.
VTEST(layered_surfaces_write_and_read_layers) {
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 s, .param .u32 layers, .param .u64 out)
{
    .reg .pred %p<4>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<8>;
    ld.param.u64 %rd1, [s];
    ld.param.u32 %r10, [layers];
    ld.param.u64 %rd2, [out];
    cvta.to.global.u64 %rd3, %rd2;
    mov.u32 %r1, %tid.x;          // layer
    mov.u32 %r2, %tid.y;          // row
    mov.u32 %r3, %tid.z;          // column
    mul.lo.u32 %r4, %r1, 1000;
    mad.lo.u32 %r4, %r2, 10, %r4;
    add.u32 %r4, %r4, %r3;
    shl.b32 %r5, %r3, 2;
    sust.b.a2d.b32.trap [%rd1, {%r1, %r5, %r2, %r2}], {%r4};
    bar.sync 0;
    // read back the neighbouring layer's value at the same place
    add.u32 %r6, %r1, 1;
    rem.u32 %r6, %r6, %r10;
    suld.b.a2d.b32.trap {%r7}, [%rd1, {%r6, %r5, %r2, %r2}];
    mad.lo.u32 %r8, %r1, 6, 0;
    mad.lo.u32 %r8, %r2, 3, %r8;
    add.u32 %r8, %r8, %r3;
    mul.wide.u32 %rd4, %r8, 4;
    add.u64 %rd5, %rd3, %rd4;
    st.global.u32 [%rd5], %r7;
    ret;
}
.visible .entry bad(.param .u64 s)
{
    .reg .b32 %r<4>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [s];
    mov.u32 %r1, 0;
    suld.b.a1d.b32.trap {%r2}, [%rd1, {%r1, %r1}];
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  const uint64_t out = e.mem.alloc(64);
  TextureTable tex;
  TextureDesc d;
  d.object = TexKind::Surface;
  d.width = 3;
  d.height = 2;
  d.layers = 2;
  d.kind = ChannelKind::Float;
  d.channel_bits[0] = 32;
  d.texel_bytes = 4;
  d.pitch_bytes = 12;
  d.base = e.mem.alloc(48);
  tex[0x61] = d;
  LaunchConfig cfg;
  cfg.textures = &tex;
  cfg.block = {2, 2, 3};
  std::vector<uint8_t> two(4);
  const uint32_t layers = 2;
  std::memcpy(two.data(), &layers, 4);
  exec::launch(m.entries[0], cfg, {arg_u64(0x61), two, arg_u64(out)}, e.mem, e.prof);
  for (uint32_t l = 0; l < 2; ++l)
    for (uint32_t y = 0; y < 2; ++y)
      for (uint32_t x = 0; x < 3; ++x)
        VCHECK_EQ(e.mem.load_scalar(out + 4 * (l * 6 + y * 3 + x), 4), uint64_t{1000 * ((l + 1) % 2) + 10 * y + x});
  LaunchConfig one;
  one.textures = &tex;
  auto err = VCAPTURE(Error, exec::launch(m.entries[1], one, {arg_u64(0x61)}, e.mem, e.prof));
  VCHECK_CONTAINS(err.message(), "1D layered access (.a1d) on a 2D layered surface");
}

// Mipmapped fetches against a table recorded on an RTX 3060: an 8x8 texture,
// four levels, every texel of level l equal to 1000 l, so a result reads off
// the level of detail the hardware used. An explicit lod is held in 1/256ths
// of a level, truncated toward zero (so -0.3 with a +0.61 bias is 80/256 of a
// level, not 79); the bias is truncated the same way and not applied to a
// plain fetch; the level clamps come after the bias; point filtering between
// levels rounds to the nearer level, halves up.
VTEST(tex_mipmapped_level_of_detail_matches_hardware) {
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 t, .param .f32 lod, .param .u64 out)
{
    .reg .f32 %f<8>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [t];
    ld.param.f32 %f5, [lod];
    ld.param.u64 %rd2, [out];
    cvta.to.global.u64 %rd3, %rd2;
    mov.f32 %f6, 0f3E99999A;
    mov.f32 %f7, 0f3F19999A;
    tex.level.2d.v4.f32.f32 {%f1, %f2, %f3, %f4}, [%rd1, {%f6, %f7}], %f5;
    st.global.f32 [%rd3], %f1;
    tex.2d.v4.f32.f32 {%f1, %f2, %f3, %f4}, [%rd1, {%f6, %f7}];
    st.global.f32 [%rd3+4], %f1;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  const uint64_t out = e.mem.alloc(16);
  TextureDesc d;
  d.width = 8;
  d.height = 8;
  d.kind = ChannelKind::Float;
  d.channel_bits[0] = 32;
  d.texel_bytes = 4;
  d.pitch_bytes = 32;
  d.normalized_coords = true;
  d.mip_levels = 4;
  for (uint32_t l = 0; l < 4; ++l) {
    const uint32_t w = 8 >> l;
    d.level_base[l] = e.mem.alloc(w * w * 4);
    std::vector<float> t(w * w, 1000.f * l);
    e.mem.write(d.level_base[l], t.data(), w * w * 4);
  }
  d.base = d.level_base[0];
  auto q = [](float v) { return static_cast<int32_t>(std::trunc(v * 256)); };
  const struct { int mipf; float bias, mn, mx, lod; uint32_t want, want_base; } cases[] = {
      {1, 0x0p+0f, 0x0p+0f, 0x1.9p+6f, 0x1.00fp+0f, 0x447a0000u, 0},
      {1, 0x0p+0f, 0x0p+0f, 0x1.9p+6f, 0x1.01p+0f, 0x447afa00u, 0},
      {1, 0x0p+0f, 0x0p+0f, 0x1.9p+6f, 0x1.4p+1f, 0x451c4000u, 0},
      {1, 0x0p+0f, 0x0p+0f, 0x1.9p+6f, 0x1.2p+3f, 0x453b8000u, 0},
      {1, 0x1.3851ecp-1f, 0x0p+0f, 0x1.9p+6f, -0x1.333334p-2f, 0x439c4000u, 0},
      {1, -0x1.333334p-2f, 0x0p+0f, 0x1.9p+6f, 0x1.4p-2f, 0x417a0000u, 0},
      {1, 0x1.5c28f6p-3f, 0x1.666666p-1f, 0x1.266666p+1f, 0x1.99999ap-4f, 0x442ece00u, 0x442ece00u},
      {1, 0x1.5c28f6p-3f, 0x1.666666p-1f, 0x1.266666p+1f, 0x1.733334p+1f, 0x450f8e00u, 0x442ece00u},
      {0, 0x0p+0f, 0x0p+0f, 0x1.9p+6f, 0x1.f5c29p-2f, 0x00000000u, 0},
      {0, 0x0p+0f, 0x0p+0f, 0x1.9p+6f, 0x1p-1f, 0x447a0000u, 0},
      {0, 0x1.8p-1f, 0x0p+0f, 0x1.9p+6f, -0x1.0a3d7p-2f, 0x00000000u, 0},
      {0, 0x0p+0f, 0x0p+0f, 0x1.9p+6f, -0x1.8p+1f, 0x00000000u, 0}};
  TextureTable tex;
  LaunchConfig cfg;
  cfg.textures = &tex;
  for (const auto& c : cases) {
    TextureDesc v = d;
    v.mip_filter = c.mipf ? TexFilter::Linear : TexFilter::Point;
    v.mip_bias = q(c.bias);
    v.mip_min = q(c.mn);
    v.mip_max = q(c.mx);
    tex[0x71] = v;
    std::vector<uint8_t> la(4);
    std::memcpy(la.data(), &c.lod, 4);
    exec::launch(m.entries[0], cfg, {arg_u64(0x71), la, arg_u64(out)}, e.mem, e.prof);
    VCHECK_EQ(e.mem.load_scalar(out, 4), uint64_t{c.want});
    VCHECK_EQ(e.mem.load_scalar(out + 4, 4), uint64_t{c.want_base});
  }
}

// tex.grad is implemented for 1D, 2D and 3D textures of any size (the level of detail the card derives from
// gradients: nvidia/docs/textures.md, texture_grad.hpp). What is still refused, each by name: gradient vectors
// shorter than the texture's dimensions (when the PTX is read), a texture with maxAnisotropy above 1 and a
// mipmapped cube texture (when the fetch is made).
VTEST(tex_grad_refuses_gradients_shorter_than_the_texture_when_read) {
  const std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 t)
{
    .reg .f32 %f<12>;
    .reg .b64 %rd<2>;
    ld.param.u64 %rd1, [t];
    tex.grad.2d.v4.f32.f32 {%f1, %f2, %f3, %f4}, [%rd1, {%f5, %f6}], {%f7}, {%f9, %f10};
    ret;
}
)";
  auto err = VCAPTURE(Error, ptx::parse(ptx));
  VCHECK_CONTAINS(err.message(), "tex.grad");
}

namespace {
// A kernel that does one tex.grad fetch of a 2D texture, and one of a cube texture.
const char* const kTexGradKernels = R"(
.visible .entry k2d(.param .u64 t)
{
    .reg .f32 %f<12>;
    .reg .b64 %rd<2>;
    ld.param.u64 %rd1, [t];
    mov.f32 %f5, 0f3F000000;
    mov.f32 %f7, 0f3C000000;
    tex.grad.2d.v4.f32.f32 {%f1, %f2, %f3, %f4}, [%rd1, {%f5, %f5}], {%f7, %f7}, {%f7, %f7};
    ret;
}
.visible .entry kcube(.param .u64 t)
{
    .reg .f32 %f<12>;
    .reg .b64 %rd<2>;
    ld.param.u64 %rd1, [t];
    mov.f32 %f5, 0f3F800000;
    mov.f32 %f6, 0f00000000;
    mov.f32 %f7, 0f3C000000;
    tex.grad.cube.v4.f32.f32 {%f1, %f2, %f3, %f4}, [%rd1, {%f5, %f6, %f6, %f6}], {%f7, %f7, %f7, %f7}, {%f7, %f7, %f7, %f7};
    ret;
}
)";

TextureDesc grad_test_texture(Env& e, bool cube) {
  TextureDesc d;
  d.width = 8;
  d.height = 8;
  d.cubemap = cube;
  d.kind = ChannelKind::Float;
  d.channel_bits[0] = 32;
  d.texel_bytes = 4;
  d.pitch_bytes = 32;
  d.normalized_coords = true;
  d.mip_levels = 1;
  d.level_base[0] = e.mem.alloc(8 * 8 * (cube ? 6 : 1) * 4);
  d.base = d.level_base[0];
  return d;
}
}  // namespace

VTEST(tex_grad_refuses_a_texture_with_anisotropy_above_one_by_name) {
  Env e;
  auto m = ptx::parse(std::string(kHeader) + kTexGradKernels);
  TextureDesc d = grad_test_texture(e, false);
  d.max_anisotropy = 2;
  TextureTable tex;
  tex[0x97] = d;
  LaunchConfig cfg;
  cfg.textures = &tex;
  auto err = VCAPTURE(Error, exec::launch(m.entries[0], cfg, {arg_u64(0x97)}, e.mem, e.prof));
  VCHECK_CONTAINS(err.message(), "maxAnisotropy above 1");
}

VTEST(tex_grad_refuses_a_mipmapped_cube_texture_by_name) {
  Env e;
  auto m = ptx::parse(std::string(kHeader) + kTexGradKernels);
  TextureTable tex;
  tex[0x98] = grad_test_texture(e, true);
  LaunchConfig cfg;
  cfg.textures = &tex;
  auto err = VCAPTURE(Error, exec::launch(m.entries[1], cfg, {arg_u64(0x98)}, e.mem, e.prof));
  VCHECK_CONTAINS(err.message(), "tex.grad on a cube texture");
}

// tld4 (texture gather) against a table recorded on an RTX 3060: a 3x3
// texture of 1..9, the four footprint texels counter-clockwise from the lower
// left -- (i, j+1), (i+1, j+1), (i+1, j), (i, j) -- where x = 2.4985 carries
// into the next texel pair (its 8-bit weight rounds to 256), clamp clamps
// each index rather than the coordinate, and border reads zero outside.
VTEST(tld4_gathers_the_footprint_like_hardware) {
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 t, .param .f32 x, .param .f32 y, .param .u64 out)
{
    .reg .f32 %f<8>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [t];
    ld.param.f32 %f5, [x];
    ld.param.f32 %f6, [y];
    ld.param.u64 %rd2, [out];
    cvta.to.global.u64 %rd3, %rd2;
    tld4.r.2d.v4.f32.f32 {%f1, %f2, %f3, %f4}, [%rd1, {%f5, %f6}];
    st.global.v4.f32 [%rd3], {%f1, %f2, %f3, %f4};
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  const uint64_t out = e.mem.alloc(16), data = e.mem.alloc(36);
  const float t[9] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
  e.mem.write(data, t, 36);
  auto argf = [](float f) { std::vector<uint8_t> b(4); std::memcpy(b.data(), &f, 4); return b; };
  const struct { int border; float x, y; std::array<float, 4> want; } cases[] = {
      {0, 0x1.333334p+0f, 0x1.b33334p+0f, {7, 8, 5, 4}}, {0, 0x1.3fcedap+1f, 0x1p+0f, {6, 6, 3, 3}},
      {0, -0x1.333334p-2f, 0x1.733334p+1f, {7, 7, 7, 7}}, {0, 0x1.ccccccp+1f, -0x1.333334p+0f, {3, 3, 3, 3}},
      {1, 0x1.333334p+0f, 0x1.b33334p+0f, {7, 8, 5, 4}}, {1, 0x1.3fcedap+1f, 0x1p+0f, {6, 0, 0, 3}},
      {1, -0x1.333334p-2f, 0x1.733334p+1f, {0, 0, 7, 0}}, {1, 0x1.ccccccp+1f, -0x1.333334p+0f, {0, 0, 0, 0}}};
  for (const auto& c : cases) {
    TextureTable tex;
    TextureDesc d;
    d.base = data;
    d.width = 3;
    d.height = 3;
    d.pitch_bytes = 12;
    d.kind = ChannelKind::Float;
    d.channel_bits[0] = 32;
    d.texel_bytes = 4;
    for (auto& a : d.address) a = c.border ? TexAddress::Border : TexAddress::Clamp;
    tex[0x81] = d;
    LaunchConfig cfg;
    cfg.textures = &tex;
    exec::launch(m.entries[0], cfg, {arg_u64(0x81), argf(c.x), argf(c.y), arg_u64(out)}, e.mem, e.prof);
    std::array<float, 4> got{};
    e.mem.read(out, got.data(), 16);
    VCHECK(got == c.want);
  }
}

// Border colours, measured on an RTX 3060: a point fetch outside a 4x4
// texture with border addressing returns cudaTextureDesc::borderColor
// converted to the texture's format -- floats as they are, halves rounded
// toward zero, normalized channels through a fixed-point form whose ties go
// toward zero (0.5 on an 8-bit channel is 127/255), integer channels as the
// float's low bits -- and 0 in every channel the format lacks.
VTEST(tex_border_colour_as_the_card_converts_it) {
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 t, .param .u64 out)
{
    .reg .f32 %f<8>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [t];
    ld.param.u64 %rd2, [out];
    cvta.to.global.u64 %rd3, %rd2;
    mov.f32 %f5, 0fBF800000;
    mov.f32 %f6, 0f3FC00000;
    tex.2d.v4.f32.f32 {%f1, %f2, %f3, %f4}, [%rd1, {%f5, %f6}];
    st.global.v4.f32 [%rd3], {%f1, %f2, %f3, %f4};
    tex.2d.v4.u32.f32 {%r1, %r2, %r3, %r4}, [%rd1, {%f5, %f6}];
    st.global.v4.u32 [%rd3+16], {%r1, %r2, %r3, %r4};
    tex.2d.v4.s32.f32 {%r1, %r2, %r3, %r4}, [%rd1, {%f5, %f6}];
    st.global.v4.u32 [%rd3+32], {%r1, %r2, %r3, %r4};
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  const uint64_t out = e.mem.alloc(48), data = e.mem.alloc(256);
  const uint32_t b0[4] = {0x3e800000, 0xc0600000, 0x7149f2ca, 0x3f333333};   // 0.25, -3.5, 1e30, 0.7
  const uint32_t b2[4] = {0x3f000000, 0x3b800000, 0x47c35000, 0xc0000000};   // 0.5, 2^-8, 100000, -2
  const uint32_t bh[4] = {0x7f800001, 0x477ff000, 0x3effffff, 0xffc00001};   // sNaN, 65520, ..., -NaN
  const struct {
    ChannelKind kind;
    uint32_t bits, channels;
    bool norm;
    const uint32_t* border;
    int out;   // 0 f32, 1 u32, 2 s32
    std::array<uint32_t, 4> want;
  } cases[] = {
      {ChannelKind::Float, 32, 4, false, b0, 0, {0x3e800000, 0xc0600000, 0x7149f2ca, 0x3f333333}},
      {ChannelKind::Float, 32, 1, false, b0, 0, {0x3e800000, 0, 0, 0}},
      {ChannelKind::Float, 16, 4, false, bh, 0, {0x7f802000, 0x477fe000, 0x3effe000, 0xffc00000}},
      {ChannelKind::Unsigned, 8, 4, true, b0, 0, {0x3e808081, 0, 0x3f800000, 0x3f32b2b3}},
      {ChannelKind::Unsigned, 8, 4, true, b2, 0, {0x3efefeff, 0x3b808081, 0x3f800000, 0}},
      {ChannelKind::Signed, 8, 4, true, b2, 0, {0x3efdfbf8, 0, 0x3f800000, 0xbf800000}},
      {ChannelKind::Unsigned, 16, 2, true, b2, 0, {0x3effff00, 0x3b800080, 0, 0}},
      {ChannelKind::Signed, 16, 2, true, b0, 0, {0x3e800100, 0xbf800000, 0, 0}},
      {ChannelKind::Unsigned, 8, 4, false, b0, 1, {0, 0, 0xca, 0x33}},
      {ChannelKind::Signed, 8, 4, false, b0, 2, {0, 0, 0xffffffca, 0x33}},
      {ChannelKind::Signed, 32, 4, false, b0, 2, {0x3e800000, 0xc0600000, 0x7149f2ca, 0x3f333333}},
  };
  for (const auto& c : cases) {
    TextureTable tex;
    TextureDesc d;
    d.base = data;
    d.width = 4;
    d.height = 4;
    d.kind = c.kind;
    d.channels = c.channels;
    for (uint32_t i = 0; i < 4; ++i) d.channel_bits[i] = i < c.channels ? c.bits : 0;
    d.texel_bytes = c.bits / 8 * c.channels;
    d.pitch_bytes = 4 * d.texel_bytes;
    d.read_as_normalized_float = c.norm;
    for (auto& a : d.address) a = TexAddress::Border;
    std::memcpy(d.border_bits, c.border, 16);
    tex[0x91] = d;
    LaunchConfig cfg;
    cfg.textures = &tex;
    exec::launch(m.entries[0], cfg, {arg_u64(0x91), arg_u64(out)}, e.mem, e.prof);
    std::array<uint32_t, 4> got{};
    e.mem.read(out + 16 * c.out, got.data(), 16);
    if (got != c.want)
      std::fprintf(stderr, "  %u-bit x%u: %08x %08x %08x %08x, the card gave %08x %08x %08x %08x\n", c.bits,
                   c.channels, got[0], got[1], got[2], got[3], c.want[0], c.want[1], c.want[2], c.want[3]);
    VCHECK(got == c.want);
  }
}

// The float blend of a linear fetch, measured on an RTX 3060: not an exact
// sum -- each value is truncated toward zero to 2^(E - 27), E the largest
// value's exponent -- and a result below the smallest normal float is
// flushed, keeping its sign. Texels T at weight a, the border colour B at
// 256 - a.
VTEST(tex_linear_blend_as_the_card_rounds_it) {
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 t, .param .f32 x, .param .u64 out)
{
    .reg .f32 %f<8>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [t];
    ld.param.f32 %f5, [x];
    ld.param.u64 %rd2, [out];
    cvta.to.global.u64 %rd3, %rd2;
    mov.f32 %f6, 0f3FC00000;
    tex.2d.v4.f32.f32 {%f1, %f2, %f3, %f4}, [%rd1, {%f5, %f6}];
    st.global.f32 [%rd3], %f1;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  const uint64_t out = e.mem.alloc(4), data = e.mem.alloc(64);
  auto argf = [](float f) { std::vector<uint8_t> b(4); std::memcpy(b.data(), &f, 4); return b; };
  const struct { uint32_t t, b; int a; uint32_t want; } cases[] = {
      {0x40304000, 0x3dcccccd, 1, 0x3de207ff},   // 2.75, 0.1: the exact sum rounds to ...800
      {0x40304000, 0x3dcccccd, 2, 0x3df74332},
      {0xc1a00000, 0x3f7fffff, 1, 0x3f6afffe},   // -20, 1 - 2^-24
      {0x00ffffff, 0x80000000, 0, 0x80000000},   // all border, -0
      {0x80800000, 0x00000000, 1, 0x80000000},   // -2^-126 / 256, flushed
      {0x3dcccccd, 0x40304000, 255, 0x3de207ff},  // the same with the roles swapped
  };
  for (const auto& c : cases) {
    std::vector<uint32_t> t(16, c.t);
    e.mem.write(data, t.data(), 64);
    TextureTable tex;
    TextureDesc d;
    d.base = data;
    d.width = 4;
    d.height = 4;
    d.pitch_bytes = 16;
    d.kind = ChannelKind::Float;
    d.channel_bits[0] = 32;
    d.texel_bytes = 4;
    d.filter = TexFilter::Linear;
    for (auto& a : d.address) a = TexAddress::Border;
    d.border_bits[0] = c.b;
    tex[0x92] = d;
    LaunchConfig cfg;
    cfg.textures = &tex;
    exec::launch(m.entries[0], cfg, {arg_u64(0x92), argf(c.a / 256.0f - 0.5f), arg_u64(out)}, e.mem, e.prof);
    VCHECK_EQ(e.mem.load_scalar(out, 4), uint64_t{c.want});
  }
}

// tld4 on an RTX 3060: a NaN comes out as 0x7fffffff, a subnormal float as
// 0, and a signed 8-bit normalized texel as its 16-bit form over 32767 (64 is
// 16513/32767, -64 is -16512/32767).
VTEST(tld4_border_nan_subnormal_and_snorm8_as_the_card_gathers) {
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 t, .param .f32 x, .param .u64 out)
{
    .reg .f32 %f<8>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [t];
    ld.param.u64 %rd2, [out];
    cvta.to.global.u64 %rd3, %rd2;
    ld.param.f32 %f5, [x];
    mov.f32 %f6, %f5;
    tld4.r.2d.v4.f32.f32 {%f1, %f2, %f3, %f4}, [%rd1, {%f5, %f6}];
    st.global.v4.f32 [%rd3], {%f1, %f2, %f3, %f4};
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  const uint64_t out = e.mem.alloc(16), data = e.mem.alloc(64);
  const int8_t s8[4] = {64, -64, 64, -64};   // (0,0) (1,0) / (0,1) (1,1)
  e.mem.write(data, s8, 4);
  auto run = [&](const TextureDesc& d, float x) {
    TextureTable tex;
    tex[0x93] = d;
    LaunchConfig cfg;
    cfg.textures = &tex;
    std::vector<uint8_t> xa(4);
    std::memcpy(xa.data(), &x, 4);
    exec::launch(m.entries[0], cfg, {arg_u64(0x93), xa, arg_u64(out)}, e.mem, e.prof);
    std::array<uint32_t, 4> got{};
    e.mem.read(out, got.data(), 16);
    return got;
  };
  // Far outside a border-addressed float texture: all four taps are border.
  TextureDesc f;
  f.base = data;
  f.width = 1;
  f.height = 1;
  f.kind = ChannelKind::Float;
  f.channel_bits[0] = 32;
  f.texel_bytes = 4;
  for (auto& a : f.address) a = TexAddress::Border;
  f.border_bits[0] = 0x7fc00000;
  const std::array<uint32_t, 4> nan{0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff};
  VCHECK(run(f, -5.0f) == nan);
  f.border_bits[0] = 0x00000001;
  VCHECK(run(f, -5.0f) == (std::array<uint32_t, 4>{0, 0, 0, 0}));
  TextureDesc n;
  n.base = data;
  n.width = 2;
  n.height = 2;
  n.pitch_bytes = 2;
  n.kind = ChannelKind::Signed;
  n.channel_bits[0] = 8;
  n.texel_bytes = 1;
  n.read_as_normalized_float = true;
  // (i, j+1), (i+1, j+1), (i+1, j), (i, j) at x = y = 1: 64, -64, -64, 64.
  VCHECK(run(n, 1.0f) == (std::array<uint32_t, 4>{0x3f010302, 0xbf010102, 0xbf010102, 0x3f010302}));
}

// A mipmapped texture's coordinates are normalized even when the descriptor
// says otherwise, and wrap still acts as clamp (measured: x = 0.25 on an
// 8-wide level 0 reads texel 2; x = 1.25 reads the last).
VTEST(tex_mipmapped_coordinates_are_normalized_regardless) {
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 t, .param .f32 x, .param .u64 out)
{
    .reg .f32 %f<8>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [t];
    ld.param.f32 %f6, [x];
    ld.param.u64 %rd2, [out];
    cvta.to.global.u64 %rd3, %rd2;
    mov.f32 %f5, 0f00000000;
    mov.f32 %f7, 0f3DCCCCCD;
    tex.level.2d.v4.f32.f32 {%f1, %f2, %f3, %f4}, [%rd1, {%f6, %f7}], %f5;
    st.global.f32 [%rd3], %f1;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  const uint64_t out = e.mem.alloc(4);
  TextureDesc d;
  d.width = 8;
  d.height = 8;
  d.kind = ChannelKind::Float;
  d.channel_bits[0] = 32;
  d.texel_bytes = 4;
  d.pitch_bytes = 32;
  d.mip_levels = 2;
  d.address[0] = d.address[1] = TexAddress::Wrap;
  for (uint32_t l = 0; l < 2; ++l) {
    const uint32_t w = 8 >> l;
    d.level_base[l] = e.mem.alloc(w * w * 4);
    std::vector<float> t(w * w);
    for (uint32_t i = 0; i < w * w; ++i) t[i] = static_cast<float>(i % w);
    e.mem.write(d.level_base[l], t.data(), w * w * 4);
  }
  d.base = d.level_base[0];
  TextureTable tex;
  tex[0x94] = d;
  LaunchConfig cfg;
  cfg.textures = &tex;
  auto argf = [](float f) { std::vector<uint8_t> b(4); std::memcpy(b.data(), &f, 4); return b; };
  for (auto [x, want] : {std::pair{0.25f, 2.0f}, {0.75f, 6.0f}, {1.25f, 7.0f}}) {
    exec::launch(m.entries[0], cfg, {arg_u64(0x94), argf(x), arg_u64(out)}, e.mem, e.prof);
    VCHECK_EQ(as_f32(e.mem.load_scalar(out, 4)), want);
  }
}

// A mipmapped layered texture: every level has all the layers, each of that
// level's size, so a layer is found afresh in whichever level the fetch
// lands on.
VTEST(tex_mipmapped_layered_reads_each_levels_own_layer) {
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 t, .param .u64 out)
{
    .reg .f32 %f<8>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [t];
    ld.param.u64 %rd2, [out];
    cvta.to.global.u64 %rd3, %rd2;
    mov.u32 %r1, 2;
    mov.f32 %f5, 0f3F400000;
    mov.f32 %f6, 0f3E800000;
    mov.f32 %f7, 0f3F800000;
    tex.level.a2d.v4.f32.f32 {%f1, %f2, %f3, %f4}, [%rd1, {%r1, %f5, %f6, %f6}], %f7;
    st.global.f32 [%rd3], %f1;
    mov.f32 %f7, 0f00000000;
    tex.level.a2d.v4.f32.f32 {%f1, %f2, %f3, %f4}, [%rd1, {%r1, %f5, %f6, %f6}], %f7;
    st.global.f32 [%rd3+4], %f1;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  const uint64_t out = e.mem.alloc(8);
  TextureDesc d;
  d.width = 4;
  d.height = 4;
  d.layers = 3;
  d.kind = ChannelKind::Float;
  d.channel_bits[0] = 32;
  d.texel_bytes = 4;
  d.pitch_bytes = 16;
  d.normalized_coords = true;
  d.mip_levels = 2;
  d.mip_max = 256;
  for (uint32_t l = 0; l < 2; ++l) {
    const uint32_t w = 4 >> l;
    d.level_base[l] = e.mem.alloc(w * w * 3 * 4);
    std::vector<float> t(w * w * 3);
    for (uint32_t i = 0; i < t.size(); ++i) t[i] = static_cast<float>(100 * l + 10 * (i / (w * w)) + i % (w * w));
    e.mem.write(d.level_base[l], t.data(), t.size() * 4);
  }
  d.base = d.level_base[0];
  TextureTable tex;
  tex[0x95] = d;
  LaunchConfig cfg;
  cfg.textures = &tex;
  exec::launch(m.entries[0], cfg, {arg_u64(0x95), arg_u64(out)}, e.mem, e.prof);
  // (0.75, 0.25): level 1 (2x2) texel (1, 0); level 0 (4x4) texel (3, 1).
  VCHECK_EQ(as_f32(e.mem.load_scalar(out, 4)), 121.0f);
  VCHECK_EQ(as_f32(e.mem.load_scalar(out + 4, 4)), 27.0f);
}

// Point sampling a cubemap clamps to the face whatever the address mode --
// but a mipmapped cubemap applies the mode (measured on an RTX 3060: the
// direction (1, -1.92, -1.92) lands on the -z face at t = 1.0, and wrap
// reads row 0 where clamp reads the last row).
VTEST(tex_mipmapped_cubemap_point_sampling_applies_the_address_mode) {
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 t, .param .u64 out)
{
    .reg .f32 %f<10>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [t];
    ld.param.u64 %rd2, [out];
    cvta.to.global.u64 %rd3, %rd2;
    mov.f32 %f5, 0f3F800000;
    mov.f32 %f6, 0fBFF5C290;
    mov.f32 %f7, 0f00000000;
    tex.level.cube.v4.f32.f32 {%f1, %f2, %f3, %f4}, [%rd1, {%f5, %f6, %f6, %f6}], %f7;
    st.global.f32 [%rd3], %f1;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  const uint64_t out = e.mem.alloc(4);
  TextureDesc d;
  d.width = 8;
  d.height = 8;
  d.cubemap = true;
  d.kind = ChannelKind::Float;
  d.channel_bits[0] = 32;
  d.texel_bytes = 4;
  d.pitch_bytes = 32;
  d.normalized_coords = true;
  d.mip_levels = 1;
  d.level_base[0] = e.mem.alloc(8 * 8 * 6 * 4);
  std::vector<float> t(8 * 8 * 6);
  for (uint32_t i = 0; i < t.size(); ++i) t[i] = static_cast<float>(i);
  e.mem.write(d.level_base[0], t.data(), t.size() * 4);
  d.base = d.level_base[0];
  // Face 5 (-z), s = (1/1.92 ... ) -> column 1; t = 1.0 -> row 0 wrapped, 7 clamped.
  for (auto [mode, want] : {std::pair{TexAddress::Wrap, 5 * 64 + 0 * 8 + 1}, {TexAddress::Clamp, 5 * 64 + 7 * 8 + 1}}) {
    TextureDesc v = d;
    for (auto& a : v.address) a = mode;
    TextureTable tex;
    tex[0x96] = v;
    LaunchConfig cfg;
    cfg.textures = &tex;
    exec::launch(m.entries[0], cfg, {arg_u64(0x96), arg_u64(out)}, e.mem, e.prof);
    VCHECK_EQ(as_f32(e.mem.load_scalar(out, 4)), static_cast<float>(want));
  }
}

// sRGB textures, measured on an RTX 3060: an 8-bit unsigned normalized
// texel's colour channels (x, y and z of four, x of one or two) decode
// through the texture unit's table, not the sRGB formula (code 1 is
// 20/65536, 128 is 14144/65536); alpha and other formats are left alone. A
// linear blend truncates each table value below the block exponent of the
// largest (code 11 vanishes next to 184) and rounds to a half's precision;
// a border colour is encoded to the nearest code and decoded like a texel.
VTEST(tex_srgb_as_the_card_decodes_it) {
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 t, .param .f32 x, .param .u64 out)
{
    .reg .f32 %f<8>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [t];
    ld.param.f32 %f5, [x];
    ld.param.u64 %rd2, [out];
    cvta.to.global.u64 %rd3, %rd2;
    mov.f32 %f6, 0f3F800000;
    tex.2d.v4.f32.f32 {%f1, %f2, %f3, %f4}, [%rd1, {%f5, %f6}];
    st.global.v4.f32 [%rd3], {%f1, %f2, %f3, %f4};
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  const uint64_t out = e.mem.alloc(16), data = e.mem.alloc(64);
  auto argf = [](float f) { std::vector<uint8_t> b(4); std::memcpy(b.data(), &f, 4); return b; };
  auto run = [&](TextureDesc d, float x) {
    d.base = data;
    d.width = 2;
    d.height = 2;
    d.srgb = true;
    TextureTable tex;
    tex[0x97] = d;
    LaunchConfig cfg;
    cfg.textures = &tex;
    exec::launch(m.entries[0], cfg, {arg_u64(0x97), argf(x), arg_u64(out)}, e.mem, e.prof);
    std::array<uint32_t, 4> got{};
    e.mem.read(out, got.data(), 16);
    return got;
  };
  auto texels = [&](std::initializer_list<uint8_t> row) {   // two rows alike
    std::vector<uint8_t> b(row);
    b.insert(b.end(), row);
    e.mem.write(data, b.data(), b.size());
  };
  TextureDesc u4;
  u4.kind = ChannelKind::Unsigned;
  u4.channels = 4;
  for (auto& b : u4.channel_bits) b = 8;
  u4.texel_bytes = 4;
  u4.pitch_bytes = 8;
  u4.read_as_normalized_float = true;
  texels({128, 1, 255, 128, 128, 1, 255, 128});
  VCHECK(run(u4, 0.5f) == (std::array<uint32_t, 4>{0x3e5d0000, 0x39a00000, 0x3f800000, 0x3f008081}));
  TextureDesc u2 = u4;
  u2.channels = 2;
  u2.channel_bits[2] = u2.channel_bits[3] = 0;
  u2.texel_bytes = 2;
  u2.pitch_bytes = 4;
  texels({128, 128, 128, 128});
  VCHECK(run(u2, 0.5f) == (std::array<uint32_t, 4>{0x3e5d0000, 0x3f008081, 0, 0}));
  TextureDesc s4 = u4;
  s4.kind = ChannelKind::Signed;
  texels({128, 128, 128, 128, 128, 128, 128, 128});
  VCHECK(run(s4, 0.5f) == (std::array<uint32_t, 4>{0xbf800000, 0xbf800000, 0xbf800000, 0xbf800000}));
  // Linear blends at x = 0.5 + a/256: weight a on the second texel.
  TextureDesc lin = u4;
  lin.filter = TexFilter::Linear;
  texels({200, 11, 0, 0, 50, 184, 0, 0});
  auto got = run(lin, 0.5f + 255 / 256.0f);
  VCHECK_EQ(got[0], 0x3d08c000u);   // 0.03339, not the table values' exact blend, 0.03412: code 50 counts as 1/32 next to 200
  got = run(lin, 0.5f + 1 / 256.0f);
  VCHECK_EQ(got[1], 0x3af60000u);   // code 11 counts as 0 next to 184
  // The border colour (0.6, 0.3333, 0.99, 0.01) outside the texture.
  TextureDesc b = u4;
  for (auto& a : b.address) a = TexAddress::Border;
  const uint32_t bc[4] = {0x3f19999a, 0x3eaaa64c, 0x3f7d70a4, 0x3c23d70a};
  std::memcpy(b.border_bits, bc, 16);
  VCHECK(run(b, -1.0f) == (std::array<uint32_t, 4>{0x3f190000, 0x3eaa0000, 0x3f7e0000, 0x3c008081}));
}

VTEST(a_texture_handle_used_as_a_surface_is_refused) {
  // The two have the same shape of handle and are not interchangeable.
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 s)
{
    .reg .b32 %r<8>;
    .reg .b64 %rd<8>;
    ld.param.u64 %rd1, [s];
    mov.u32 %r2, 0;
    mov.u32 %r3, 0;
    suld.b.2d.b32.trap {%r4}, [%rd1, {%r2, %r3}];
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t data = e.mem.alloc(64);
  TextureTable tex;
  TextureDesc d;
  d.base = data;
  d.width = 4;
  d.height = 1;
  d.texel_bytes = 4;
  d.object = TexKind::Texture;  // a texture, used by a surface instruction
  tex[9] = d;
  LaunchConfig cfg;
  cfg.block = {1, 1, 1};
  cfg.textures = &tex;
  auto err = VCAPTURE(Error, exec::launch(m.entries[0], cfg, {arg_u64(9)}, e.mem, e.prof));
  VCHECK(err.code() == Err::InvalidValue);
}

// ---- cooperative launch: a grid-wide barrier ----
//
// cg::this_grid().sync() is not an instruction. It compiles to an atomic
// increment of a counter in global memory followed by a spin on that counter,
// so it only terminates if the blocks that have not arrived yet can still run.
// This is that pattern written directly: each block adds one to a counter, then
// spins until the counter reaches the block count, then reads a word another
// block wrote.
static const char* kGridBarrierKernel = R"(
.visible .entry k(.param .u64 counter, .param .u64 out)
{
    .reg .pred %p<4>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<12>;
    ld.param.u64 %rd1, [counter];
    ld.param.u64 %rd2, [out];
    cvta.to.global.u64 %rd3, %rd1;
    cvta.to.global.u64 %rd4, %rd2;
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %nctaid.x;
    // Each block writes its own id + 1 into out[blockIdx].
    mul.wide.u32 %rd5, %r1, 4;
    add.s64 %rd6, %rd4, %rd5;
    add.s32 %r3, %r1, 1;
    st.global.u32 [%rd6], %r3;
    // Arrive.
    // One thread per block, so the arrival is one increment per block with no
    // intra-block divergence to reason about -- this is a test of the grid
    // barrier, not of how a block gathers its own threads first.
    mov.u32 %r4, 1;
    atom.add.release.gpu.global.u32 %r5, [%rd3], %r4;
    // Spin until every block has arrived.
SPIN:
    ld.acquire.gpu.global.u32 %r6, [%rd3];
    setp.lt.u32 %p1, %r6, %r2;
    @%p1 bra SPIN;
    // Now read the word the *next* block wrote. Only correct if the barrier
    // held: without it this block may arrive before that one has written.
    add.s32 %r7, %r1, 1;
    rem.u32 %r8, %r7, %r2;
    mul.wide.u32 %rd7, %r8, 4;
    add.s64 %rd8, %rd4, %rd7;
    ld.global.u32 %r9, [%rd8];
    // Stash it at out[nctaid + blockIdx] so the check can see both halves.
    add.s32 %r10, %r1, %r2;
    mul.wide.u32 %rd9, %r10, 4;
    add.s64 %rd10, %rd4, %rd9;
    st.global.u32 [%rd10], %r9;
    ret;
}
)";

VTEST(a_cooperative_launch_lets_blocks_wait_for_each_other) {
  Env e;
  auto m = ptx::parse(std::string(kHeader) + kGridBarrierKernel);
  uint64_t counter = e.mem.alloc(4);
  uint64_t out = e.mem.alloc(64);
  e.mem.store_scalar(counter, 4, 0);
  LaunchConfig cfg;
  cfg.grid = {4, 1, 1};
  cfg.block = {1, 1, 1};
  cfg.cooperative = true;
  exec::launch(m.entries[0], cfg, {arg_u64(counter), arg_u64(out)}, e.mem, e.prof);
  // Every block arrived.
  VCHECK_EQ(e.mem.load_scalar(counter, 4), uint64_t{4});
  // ...and each read the next block's value, which only the barrier makes safe.
  for (uint32_t b = 0; b < 4; ++b) {
    VCHECK_EQ(e.mem.load_scalar(out + b * 4, 4), uint64_t{b + 1});
    VCHECK_EQ(e.mem.load_scalar(out + (4 + b) * 4, 4), uint64_t{(b + 1) % 4 + 1});
  }
}

// The same kernel without the cooperative flag must not quietly work: blocks
// run one at a time, so the first to spin waits for a block that has not
// started. That is a hang, and the step budget is what turns it into a
// diagnosable error rather than a wedged process.
//
// VGPU_THREADS=1 is the point of the test, not a workaround for it. An ordinary
// launch is free to run blocks on parallel workers, and when it does, a grid
// barrier can be satisfied by luck -- which is precisely why grid.sync()
// outside a cooperative launch is undefined rather than merely slow. Pinning to
// one worker asks the question the test means to ask: with blocks run in
// sequence, does the spin get diagnosed?
VTEST(the_same_kernel_without_a_cooperative_launch_does_not_hang_forever) {
  Env e;
  auto m = ptx::parse(std::string(kHeader) + kGridBarrierKernel);
  uint64_t counter = e.mem.alloc(4);
  uint64_t out = e.mem.alloc(64);
  e.mem.store_scalar(counter, 4, 0);
  LaunchConfig cfg;
  cfg.grid = {4, 1, 1};
  cfg.block = {1, 1, 1};
  cfg.cooperative = false;
  cfg.max_steps = 100000;  // small, so the spin is caught quickly
  setenv("VGPU_THREADS", "1", 1);
  auto err = VCAPTURE(Error, exec::launch(m.entries[0], cfg, {arg_u64(counter), arg_u64(out)},
                                          e.mem, e.prof));
  unsetenv("VGPU_THREADS");
  VCHECK(err.code() == Err::ExecLimit);
}

VTEST(a_shared_race_between_warps_is_reported) {
  Env e;
  auto m = ptx::parse(std::string(kHeader) + kRaceKernel);
  uint64_t out = e.mem.alloc(64);
  LaunchConfig cfg;
  cfg.block = {64, 1, 1};   // two warps, so they can race with each other
  setenv("VGPU_RACE", "1", 1);
  auto err = VCAPTURE(Error, exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof));
  unsetenv("VGPU_RACE");
  VCHECK(err.code() == Err::DataRace);
  VCHECK_CONTAINS(err.what(), "shared memory");
  VCHECK_CONTAINS(err.what(), "bar.sync");
}

VTEST(the_same_kernel_is_silent_when_a_barrier_orders_it) {
  // The identical accesses, with a bar.sync between the write and the read.
  // If the detector fired here it would be useless: every real kernel does
  // this, and a checker that cannot tell ordered from unordered is noise.
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<12>;
    .reg .b64 %rd<6>;
    .reg .pred %p<3>;
    .shared .align 4 .b8 tile[256];
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, %tid.x;
    mov.u32 %r2, tile;
    setp.gt.u32 %p1, %r1, 31;
    @%p1 bra AFTER;
    mov.u32 %r3, 7;
    st.shared.u32 [%r2], %r3;
AFTER:
    bar.sync 0;
    ld.shared.u32 %r4, [%r2];
    st.global.u32 [%rd2], %r4;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(64);
  LaunchConfig cfg;
  cfg.block = {64, 1, 1};
  setenv("VGPU_RACE", "1", 1);
  exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  unsetenv("VGPU_RACE");
  VCHECK_EQ(e.mem.load_scalar(out, 4), uint64_t{7});
}

VTEST(the_racy_kernel_runs_without_complaint_when_detection_is_off) {
  // Detection is opt-in, and its cost is a shadow word per shared word. A
  // kernel nobody is checking must not pay for it or be stopped by it.
  Env e;
  auto m = ptx::parse(std::string(kHeader) + kRaceKernel);
  uint64_t out = e.mem.alloc(64);
  LaunchConfig cfg;
  cfg.block = {64, 1, 1};
  exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
}

// Two warps storing the *same* value to the same shared word.
//
// This is llama.cpp's mul_mat_q, reduced: with `need_check` on, the tile loader
// clamps out-of-range rows with `i = min(i, i_max)`, so several warps recompute
// the same source pointer and write the same bytes to the same word. It is a
// race by the strict definition and cannot affect the result -- no reader and
// no other writer can tell which store won, because the bytes are identical
// either way.
//
// Reporting it would make the detector useless on the code it exists to check,
// so by default it is silent. VGPU_RACE=2 still reports it, because the strict
// definition has its uses.
static const char* kSameValueRaceKernel = R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<12>;
    .reg .b64 %rd<6>;
    .shared .align 4 .b8 tile[256];
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r2, tile;
    // Every thread in both warps stores 7 to word 0, with no bar.sync anywhere.
    mov.u32 %r3, 7;
    st.shared.u32 [%r2], %r3;
    ld.shared.u32 %r4, [%r2];
    st.global.u32 [%rd2], %r4;
    ret;
}
)";

VTEST(two_warps_writing_the_same_value_is_not_reported) {
  Env e;
  auto m = ptx::parse(std::string(kHeader) + kSameValueRaceKernel);
  uint64_t out = e.mem.alloc(64);
  LaunchConfig cfg;
  cfg.block = {64, 1, 1};  // two warps
  setenv("VGPU_RACE", "1", 1);
  exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  unsetenv("VGPU_RACE");
  VCHECK_EQ(e.mem.load_scalar(out, 4), uint64_t{7});
}

VTEST(the_same_value_write_is_still_a_race_under_strict_mode) {
  Env e;
  auto m = ptx::parse(std::string(kHeader) + kSameValueRaceKernel);
  uint64_t out = e.mem.alloc(64);
  LaunchConfig cfg;
  cfg.block = {64, 1, 1};
  setenv("VGPU_RACE", "2", 1);
  auto err = VCAPTURE(Error, exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof));
  unsetenv("VGPU_RACE");
  VCHECK(err.code() == Err::DataRace);
}

// The converse, and the reason the value check is not simply "ignore the second
// write": a store that leaves the bytes alone is still recorded as a write, so
// a later store of a *different* value is caught against it.
VTEST(a_differing_write_after_a_redundant_one_is_still_reported) {
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .pred %p<3>;
    .reg .b32 %r<12>;
    .reg .b64 %rd<6>;
    .shared .align 4 .b8 tile[256];
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, %tid.x;
    mov.u32 %r2, tile;
    // Word 0 already holds 7 when warp 0 stores 7 into it -- a store that
    // changes nothing. Warp 1 then stores 9, which does change it.
    mov.u32 %r3, 7;
    st.shared.u32 [%r2], %r3;
    bar.sync 0;
    setp.gt.u32 %p1, %r1, 31;
    @%p1 bra SECOND;
    st.shared.u32 [%r2], %r3;
    bra DONE;
SECOND:
    mov.u32 %r5, 9;
    st.shared.u32 [%r2], %r5;
DONE:
    st.global.u32 [%rd2], %r3;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(64);
  LaunchConfig cfg;
  cfg.block = {64, 1, 1};
  setenv("VGPU_RACE", "1", 1);
  auto err = VCAPTURE(Error, exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof));
  unsetenv("VGPU_RACE");
  VCHECK(err.code() == Err::DataRace);
}

// Atomics from different warps on one word between two barriers are ordered by the hardware: not a race. An atomic against a plain
// access of that word is one (issue #700). `body` runs between the barriers, in every thread; %r1 is the thread id, %r2 the word.
static std::string atomics_kernel(const std::string& body) {
  return std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<12>;
    .reg .b64 %rd<6>;
    .reg .pred %p<3>;
    .shared .align 4 .b8 tile[256];
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, %tid.x;
    mov.u32 %r2, tile;
    setp.ne.u32 %p1, %r1, 0;
    @%p1 bra SKIP0;
    mov.u32 %r3, 0;
    st.shared.u32 [%r2], %r3;
SKIP0:
    bar.sync 0;
)" + body + R"(
    bar.sync 0;
    @%p1 bra DONE;
    ld.shared.u32 %r4, [%r2];
    st.global.u32 [%rd2], %r4;
DONE:
    ret;
}
)";
}

static uint64_t run_atomics_kernel(const std::string& body, const char* mode = "1") {
  Env e;
  auto m = ptx::parse(atomics_kernel(body));
  uint64_t out = e.mem.alloc(64);
  LaunchConfig cfg;
  cfg.block = {64, 1, 1};   // two warps
  setenv("VGPU_RACE", mode, 1);
  try {
    exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  } catch (...) {
    unsetenv("VGPU_RACE");
    throw;
  }
  unsetenv("VGPU_RACE");
  return e.mem.load_scalar(out, 4);
}

VTEST(shared_atomics_from_two_warps_are_not_a_race) {
  VCHECK_EQ(run_atomics_kernel("    atom.shared.max.s32 %r5, [%r2], %r1;\n"), uint64_t{63});
  VCHECK_EQ(run_atomics_kernel("    red.shared.max.s32 [%r2], %r1;\n"), uint64_t{63});
  VCHECK_EQ(run_atomics_kernel("    atom.shared.add.u32 %r5, [%r2], 1;\n", "2"), uint64_t{64});
}

VTEST(a_plain_store_or_load_beside_another_warps_atomic_is_still_a_race) {
  // Warp 0 does the atomic, warp 1 the plain access, in the same phase.
  const std::string guard0 = "    setp.gt.u32 %p2, %r1, 31;\n";
  for (const char* plain : {"st.shared.u32 [%r2], %r1;", "ld.shared.u32 %r6, [%r2];"}) {
    for (bool atomic_first : {true, false}) {
      const std::string a = "    @!%p2 red.shared.add.u32 [%r2], 1;\n";
      const std::string b = std::string("    @%p2 ") + plain + "\n";
      auto err = VCAPTURE(Error, run_atomics_kernel(guard0 + (atomic_first ? a + b : b + a)));
      VCHECK(err.code() == Err::DataRace);
    }
  }
}

VTEST(plain_stores_to_one_word_stay_a_race_when_atomics_are_exempt) {
  auto err = VCAPTURE(Error, run_atomics_kernel("    st.shared.u32 [%r2], %r1;\n"));
  VCHECK(err.code() == Err::DataRace);
  VCHECK_CONTAINS(err.what(), "write-write race");
}

VTEST(atomics_after_the_barrier_that_ordered_a_plain_store_are_not_a_race) {
  // The plain store before the first barrier is ordered by it, as before.
  VCHECK_EQ(run_atomics_kernel("    red.shared.add.u32 [%r2], 1;\n"), uint64_t{64});
}

VTEST(race_continue_prints_the_race_and_lets_the_launch_finish) {
  const std::string racy = "    st.shared.u32 [%r2], %r1;\n";
  setenv("VGPU_RACE_CONTINUE", "1", 1);
  uint64_t got = 0;
  try {
    got = run_atomics_kernel(racy);
  } catch (...) {
    unsetenv("VGPU_RACE_CONTINUE");
    throw;
  }
  unsetenv("VGPU_RACE_CONTINUE");
  VCHECK(got <= 63);   // one of the stores won
  // And without it the same kernel stops, as before.
  auto err = VCAPTURE(Error, run_atomics_kernel(racy));
  VCHECK(err.code() == Err::DataRace);
}

VTEST(one_warp_reusing_its_own_shared_words_is_not_a_race) {
  // A warp racing with itself is impossible: its own accesses are ordered by
  // the program. A detector that keyed on the word alone would say otherwise.
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<12>;
    .reg .b64 %rd<6>;
    .shared .align 4 .b8 tile[256];
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r2, tile;
    mov.u32 %r3, 11;
    st.shared.u32 [%r2], %r3;
    ld.shared.u32 %r4, [%r2];
    add.s32 %r5, %r4, 1;
    st.shared.u32 [%r2], %r5;
    ld.shared.u32 %r6, [%r2];
    st.global.u32 [%rd2], %r6;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(64);
  LaunchConfig cfg;
  cfg.block = {32, 1, 1};   // one warp
  setenv("VGPU_RACE", "1", 1);
  exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  unsetenv("VGPU_RACE");
  VCHECK_EQ(e.mem.load_scalar(out, 4), uint64_t{12});
}

// ---- the video instructions, against an RTX 3060 ----

// Each case: the instruction (a in %r1, b in %r2, c in %r3, d in %r4), the
// operands, and what the card gave. The rules the ISA leaves open or states
// otherwise -- the 34-bit shift intermediate, vabsdiff's unsigned saturation
// wrapping, vmad taking whole 32-bit operands as signed -- each have a case;
// nvidia/tests/e2e/video_forms.cu covers 652 variants.
VTEST(video_instructions_as_the_card_computes_them) {
  struct Case { const char* ins; uint32_t a, b, c, want; };
  const Case cases[] = {
      {"vshl.u32.u32.u32.sat.clamp %r4, %r1, %r2", 0x7fffffff, 31, 0, 0x00000000},
      {"vshl.u32.u32.u32.sat.clamp %r4, %r1, %r2", 1, 32, 0, 0xffffffff},
      {"vshl.s32.s32.u32.sat.clamp %r4, %r1, %r2", 0x7fffffff, 31, 0, 0x80000000},
      {"vshl.s32.s32.u32.sat.clamp %r4, %r1, %r2", 1, 31, 0, 0x7fffffff},
      {"vabsdiff.u32.s32.u32.sat %r4, %r1, %r2", 0xaa02f263, 0xb3280f47, 0, 0x09251ce4},
      {"vabsdiff.u32.u32.u32 %r4, %r1, %r2, %r3", 5, 9, 100, 4},  // c is ignored
      {"vadd.u32.u32.u32.sat %r4, %r1, %r2", 0xffffffff, 1, 0, 0},
      {"vsub.s32.s32.s32.sat %r4, %r1, %r2", 0x80000000, 1, 0, 0x80000000},
      {"vmin.s32.s32.s32.max %r4, %r1.b2, %r2, %r3", 0x00ff0000, 5, 0xfffffff0, 0xffffffff},
      {"vadd.u32.u32.u32 %r4.h1, %r1, %r2, %r3", 0x00010002, 0x00030004, 0xaaaabbbb, 0x0004bbbb},
      {"vadd.u32.u32.u32 %r4.b3, %r1, %r2, %r3", 0x12, 0x34, 0x11223344, 0x46223344},
      {"vmad.u32.u32.u32.sat %r4, %r1, %r2, %r3", 1, 0xffffffff, 0x8000, 0x00007fff},
      {"vmad.u32.u32.u32.sat %r4, %r1, %r2, %r3", 0x80000000, 0x7f, 0x1f, 0},
      {"vmad.u32.u32.u32.sat %r4, %r1, %r2, %r3", 0xffffffff, 0x80000000, 0x80, 0x80000080},
      {"vmad.u32.u32.u32.shr7 %r4, %r1.h0, %r2.h1, %r3", 0x7fffffff, 0x01ff807f, 0x80000000, 0xff03fdfc},
      {"vmad.s32.u32.s32.sat %r4, %r1, %r2, %r3", 0x80000000, 0x7f, 0x1f, 0x80000000},
      {"vmad.s32.u32.s32.sat %r4, %r1, %r2, %r3", 0xffffffff, 0x80000000, 0x80, 0x7fffffff},
      {"vmad.u32.u32.u32.sat.shr15 %r4, %r1, %r2, %r3", 0, 0x7fff, 0xffffffff, 0xffffffff},
      {"vmad.s32.s32.u32.sat %r4, %r1.h0, -%r2, %r3", 1, 0xffffffff, 0x8000, 0x00008001},
      {"vmad.u32.u32.u32.po %r4, %r1.b1, %r2.b3, %r3", 0x0300, 0x05000000, 10, 0x1a},
      {"vadd4.u32.u32.u32.sat %r4, %r1, %r2, %r3", 0xff017f80, 0x01ff0180, 0, 0xffff80ff},
      {"vadd2.s32.s32.s32.add %r4, %r1, %r2, %r3", 0x00050003, 0xfffe0004, 100, 0x6e},
      {"vabsdiff4.u32.u32.u32 %r4.b20, %r1.b7250, %r2.b0123, %r3", 0x04030201, 0x40302010, 0xaaaaaaaa,
       0xaa01aa03},
      {"vset4.u32.u32.lt %r4, %r1, %r2, %r3", 0x01020304, 0x02020202, 0, 0x01000000},
      {"vset2.s32.s32.le.add %r4, %r1, %r2, %r3", 0xffff0005, 5, 7, 9},
      {"vavrg4.s32.s32.s32 %r4, %r1, %r2, %r3", 0x7f80ff01, 0x7f800002, 0, 0x7f80ff02},
  };
  constexpr size_t n = sizeof cases / sizeof cases[0];
  std::string body;
  for (size_t i = 0; i < n; ++i) {
    char line[256];
    std::snprintf(line, sizeof line,
                  "    mov.u32 %%r1, %u;\n    mov.u32 %%r2, %u;\n    mov.u32 %%r3, %u;\n    %s;\n"
                  "    st.global.u32 [%%rd2+%zu], %%r4;\n",
                  cases[i].a, cases[i].b, cases[i].c, cases[i].ins, 4 * i);
    body += line;
  }
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<5>;
    .reg .b64 %rd<3>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
)" + body + "    ret;\n}\n";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(4 * n);
  exec::launch(m.entries[0], LaunchConfig{}, {arg_u64(out)}, e.mem, e.prof);
  for (size_t i = 0; i < n; ++i) {
    const auto got = static_cast<uint32_t>(e.mem.load_scalar(out + 4 * i, 4));
    if (got != cases[i].want)
      std::fprintf(stderr, "  %s (a=%08x b=%08x c=%08x): %08x, the card gave %08x\n", cases[i].ins, cases[i].a,
                   cases[i].b, cases[i].c, got, cases[i].want);
    VCHECK_EQ(got, cases[i].want);
  }
}

VTEST(video_instructions_refuse_forms_the_isa_does_not_have) {
  // vmad takes a negation but the other scalar forms do not; .po excludes it.
  for (const char* ins : {"vadd.u32.u32.u32 %r4, -%r1, %r2", "vmad.u32.u32.u32.po %r4, -%r1, %r2, %r3"}) {
    std::string ptx = std::string(kHeader) + R"(
.visible .entry k()
{
    .reg .b32 %r<5>;
    )" + ins + ";\n    ret;\n}\n";
    auto err = VCAPTURE(Error, ptx::parse(ptx));
    VCHECK(err.code() == Err::UnsupportedPtx);
    VCHECK_CONTAINS(err.what(), "with a negated operand");
  }
}

// ---- extended-precision arithmetic (the condition-code carry bit) ----
//
// These are what a compiler emits when it synthesises arithmetic wider than the
// native register: Numba builds every 64-bit array index this way, so a wrong
// carry shows up as a wrong address rather than a wrong number.

VTEST(add_cc_then_addc_carries_between_halves) {
  // 0xFFFFFFFF + 1 overflows the low half and must set the carry, which addc
  // then folds into the high half: {lo=0xFFFFFFFF, hi=0} + 1 == {0, 1}.
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<12>;
    .reg .b64 %rd<6>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, 4294967295;
    mov.u32 %r2, 0;
    add.cc.u32 %r3, %r1, 1;
    addc.u32 %r4, %r2, 0;
    st.global.u32 [%rd2], %r3;
    st.global.u32 [%rd2+4], %r4;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(64);
  LaunchConfig cfg;
  cfg.block = {1, 1, 1};
  exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  VCHECK_EQ(e.mem.load_scalar(out, 4), uint64_t{0});
  VCHECK_EQ(e.mem.load_scalar(out + 4, 4), uint64_t{1});
}

VTEST(add_cc_leaves_the_carry_clear_when_nothing_overflows) {
  // The complement of the test above: addc must not invent a carry. Getting
  // this backwards is invisible in the overflow case and wrong everywhere else.
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<12>;
    .reg .b64 %rd<6>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, 5;
    add.cc.u32 %r3, %r1, 6;
    addc.u32 %r4, 100, 0;
    st.global.u32 [%rd2], %r3;
    st.global.u32 [%rd2+4], %r4;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(64);
  LaunchConfig cfg;
  cfg.block = {1, 1, 1};
  exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  VCHECK_EQ(e.mem.load_scalar(out, 4), uint64_t{11});
  VCHECK_EQ(e.mem.load_scalar(out + 4, 4), uint64_t{100});
}

VTEST(sub_cc_then_subc_borrows_between_halves) {
  // {lo=0, hi=1} - 1 == {0xFFFFFFFF, 0}. PTX defines the subtract's carry as
  // the carry-out of (a + ~b + 1), so a borrow *clears* the bit and subc
  // subtracts the extra one. Treating a borrow as a set bit gives hi=1 here.
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<12>;
    .reg .b64 %rd<6>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, 0;
    mov.u32 %r2, 1;
    sub.cc.u32 %r3, %r1, 1;
    subc.u32 %r4, %r2, 0;
    st.global.u32 [%rd2], %r3;
    st.global.u32 [%rd2+4], %r4;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(64);
  LaunchConfig cfg;
  cfg.block = {1, 1, 1};
  exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  VCHECK_EQ(e.mem.load_scalar(out, 4), uint64_t{0xFFFFFFFFull});
  VCHECK_EQ(e.mem.load_scalar(out + 4, 4), uint64_t{0});
}

VTEST(mad_lo_cc_and_madc_hi_build_a_64_bit_product) {
  // The full 64x64 pattern ptxas emits: 0xFFFFFFFF * 3 == 0x2FFFFFFFD, so the
  // low half wraps and the high half must receive the carry on top of the
  // product's own high half.
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<12>;
    .reg .b64 %rd<6>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, 4294967295;
    mov.u32 %r2, 3;
    mad.lo.cc.u32 %r3, %r1, %r2, 0;
    madc.hi.u32 %r4, %r1, %r2, 0;
    st.global.u32 [%rd2], %r3;
    st.global.u32 [%rd2+4], %r4;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(64);
  LaunchConfig cfg;
  cfg.block = {1, 1, 1};
  exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  // 0xFFFFFFFF * 3 = 0x2_FFFFFFFD
  VCHECK_EQ(e.mem.load_scalar(out, 4), uint64_t{0xFFFFFFFDull});
  VCHECK_EQ(e.mem.load_scalar(out + 4, 4), uint64_t{2});
}

VTEST(the_carry_bit_is_per_lane_not_per_warp) {
  // Lane 0 overflows and lane 1 does not. A carry bit shared across the warp
  // would give both lanes the same high half; each lane owns its own.
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .pred %p<2>;
    .reg .b32 %r<12>;
    .reg .b64 %rd<8>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, %tid.x;
    // lane 0 adds 0xFFFFFFFF + 1 (overflows), lane 1 adds 1 + 1 (does not)
    setp.eq.u32 %p1, %r1, 0;
    selp.b32 %r2, 4294967295, 1, %p1;
    add.cc.u32 %r3, %r2, 1;
    addc.u32 %r4, 0, 0;
    mul.wide.u32 %rd3, %r1, 4;
    add.s64 %rd4, %rd2, %rd3;
    st.global.u32 [%rd4], %r4;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(64);
  LaunchConfig cfg;
  cfg.block = {2, 1, 1};
  exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  VCHECK_EQ(e.mem.load_scalar(out, 4), uint64_t{1});      // lane 0 carried
  VCHECK_EQ(e.mem.load_scalar(out + 4, 4), uint64_t{0});  // lane 1 did not
}

VTEST(decimal_literals_above_int64_max_keep_their_bit_pattern) {
  // ptxas prints the float sign-bit mask as decimal 9223372036854775808, which
  // overflows a signed parse. Rejecting it made every kernel that negates a
  // double unloadable.
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<4>;
    .reg .b64 %rd<8>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u64 %rd3, 9223372036854775808;
    st.global.u64 [%rd2], %rd3;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(64);
  LaunchConfig cfg;
  cfg.block = {1, 1, 1};
  exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  VCHECK_EQ(e.mem.load_scalar(out, 8), uint64_t{0x8000000000000000ull});
}

// INT64_MIN / -1 is the one signed quotient that does not fit. It was a SIGFPE
// that took the process down; it wraps, and the remainder is zero.
VTEST(signed_64bit_division_of_min_by_minus_one_wraps) {
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b64 %rd<8>;
    ld.param.u64 %rd1, [out];
    mov.s64 %rd2, 9223372036854775808;
    div.s64 %rd3, %rd2, -1;
    rem.s64 %rd4, %rd2, -1;
    st.global.u64 [%rd1], %rd3;
    st.global.u64 [%rd1+8], %rd4;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(16);
  exec::launch(m.entries[0], LaunchConfig{}, {arg_u64(out)}, e.mem, e.prof);
  VCHECK_EQ(e.mem.load_scalar(out, 8), 0x8000000000000000ull);
  VCHECK_EQ(e.mem.load_scalar(out + 8, 8), 0ull);
}

// 64-bit float -> int saturates at the integer limits. Clamping to INT64_MAX as
// a double rounded up to 2^63, and +inf came out as INT64_MIN (0 for u64).
VTEST(cvt_float_to_64bit_int_saturates_at_the_limits) {
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b64 %rd<16>;
    ld.param.u64 %rd1, [out];
    mov.f64 %rd2, 0d7FF0000000000000;
    cvt.s64.f64 %rd3, %rd2;
    st.global.u64 [%rd1], %rd3;
    mov.f64 %rd4, 0d43E0000000000000;
    cvt.s64.f64 %rd5, %rd4;
    st.global.u64 [%rd1+8], %rd5;
    cvt.u64.f64 %rd6, %rd2;
    st.global.u64 [%rd1+16], %rd6;
    mov.f64 %rd7, 0d43F0000000000000;
    cvt.u64.f64 %rd8, %rd7;
    st.global.u64 [%rd1+24], %rd8;
    mov.f64 %rd9, 0dFFF0000000000000;
    cvt.s64.f64 %rd10, %rd9;
    st.global.u64 [%rd1+32], %rd10;
    mov.f64 %rd11, 0d7FF8000000000000;
    cvt.s64.f64 %rd12, %rd11;
    st.global.u64 [%rd1+40], %rd12;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(48);
  exec::launch(m.entries[0], LaunchConfig{}, {arg_u64(out)}, e.mem, e.prof);
  VCHECK_EQ(e.mem.load_scalar(out, 8), 0x7fffffffffffffffull);        // +inf -> s64 max
  VCHECK_EQ(e.mem.load_scalar(out + 8, 8), 0x7fffffffffffffffull);    // 2^63 -> s64 max
  VCHECK_EQ(e.mem.load_scalar(out + 16, 8), 0xffffffffffffffffull);   // +inf -> u64 max
  VCHECK_EQ(e.mem.load_scalar(out + 24, 8), 0xffffffffffffffffull);   // 2^64 -> u64 max
  VCHECK_EQ(e.mem.load_scalar(out + 32, 8), 0x8000000000000000ull);   // -inf -> s64 min
  VCHECK_EQ(e.mem.load_scalar(out + 40, 8), 0x8000000000000000ull);   // NaN -> the sign bit (an RTX 3060)
}

// PTX the parser must take: ld.weak/st.weak (the explicit spelling of the default semantics, GiMMiK's
// loads and stores), and a .reg range past 65,536 (nvcc's unrolled field arithmetic declares 125,511;
// ptxas allocates physical registers and counts only the ones a kernel uses).
VTEST(weak_ld_st_and_huge_register_ranges_parse) {
  const std::string body = std::string(kHeader) + ".visible .entry k(.param .u64 out)\n{\n"
      "    .reg .b64 %rd<2>;\n    .reg .f64 %fd<2>;\n    .reg .b64 %big<125511>;\n"
      "    ld.param.u64 %rd0, [out];\n"
      "    ld.weak.global.cg.f64 %fd0, [%rd0];\n    st.weak.global.f64 [%rd0], %fd0;\n"
      "    mov.u64 %big125510, 7;\n    ret;\n}\n";
  const ptx::Module m = ptx::parse(body);
  VCHECK_EQ(m.entries.size(), size_t(1));
  // A word that is no directive is a syntax error (INVALID_PTX), not valid PTX this engine lacks.
  auto err = VCAPTURE(Error, ptx::parse(std::string(kHeader) + "this is not valid ptx\n"));
  VCHECK(err.code() == Err::PtxParse);
}

// The explicit .param state spaces (PTX ISA 8.3): ld.param::entry reads a kernel's parameter (jax 0.12's XLA writes it,
// #589), ld.param::func and st.param::func a device function's, as ld.param and st.param do. A kernel's parameters are
// read-only, so st.param::entry is refused (ptxas: "Illegal modifier '::entry' for instruction 'st'").
VTEST(ld_param_entry_and_func_state_spaces) {
  const std::string ptx = std::string(kHeader) + R"(
.func (.param .b32 r) f(.param .b32 a)
{
    .reg .b32 %r<3>;
    ld.param::func.b32 %r1, [a];
    add.s32 %r2, %r1, 1;
    st.param::func.b32 [r], %r2;
    ret;
}
.visible .entry k(.param .u64 p, .param .u32 x)
{
    .reg .b64 %rd<3>;
    .reg .b32 %r<4>;
    ld.param::entry.u64 %rd1, [p];
    ld.param::entry.u32 %r1, [x];
    {
    .param .b32 pa;
    .param .b32 pr;
    st.param.b32 [pa], %r1;
    call (pr), f, (pa);
    ld.param.b32 %r2, [pr];
    }
    st.global.u32 [%rd1], %r2;
    ret;
}
)";
  const ptx::Module m = ptx::parse(ptx);
  Env e;
  const uint64_t out = e.mem.alloc(4);
  const uint32_t x = 41;
  std::vector<uint8_t> ax(4);
  std::memcpy(ax.data(), &x, 4);
  exec::launch(m.entries[0], LaunchConfig{}, {arg_u64(out), ax}, e.mem, e.prof);
  VCHECK_EQ(e.mem.load_scalar(out, 4), 42ull);
  auto err = VCAPTURE(Error, ptx::parse(std::string(kHeader) +
                                        ".visible .entry k(.param .u32 x)\n{\n    .reg .b32 %r<2>;\n"
                                        "    mov.u32 %r1, 1;\n    st.param::entry.u32 [x], %r1;\n    ret;\n}\n"));
  VCHECK_CONTAINS(err.what(), "param::entry");
}

// Malformed PTX gets a precise parse error, never a crash, a wrong register or
// a silently truncated number.
VTEST(malformed_ptx_is_refused_with_a_reason) {
  auto refuses = [](const std::string& body, const char* says) {
    const std::string ptx = std::string(kHeader) + ".visible .entry k(.param .u64 out)\n{\n" + body + "\n    ret;\n}\n";
    auto err = VCAPTURE(Error, ptx::parse(ptx));
    VCHECK_CONTAINS(err.what(), says);
  };
  // A register redeclared at another width kept its narrow id: a heap overflow.
  refuses("    .reg .b32 %r<4>;\n    .reg .b64 %r2;", "already used or declared as a 32-bit register");
  // Used first as 32-bit, then declared 64-bit: the value written was lost.
  refuses("    mov.u64 %x9, 7;\n    .reg .b64 %x9;", "already used or declared as a 32-bit register");
  refuses("    .reg .b32 %r<100000000>;", "register count must be 1 to");
  refuses("    .reg .b32 %r<abc>;", "bad integer literal");
  refuses("    .reg .b64 %rd<2>;\n    mov.u64 %rd1, 12abc;", "bad integer literal '12abc'");
  refuses("    .reg .b64 %rd<2>;\n    mov.u64 %rd1, 12uu;", "bad integer literal '12uu'");
  // C integer suffixes are part of a number: nvcc writes "0x3fb8aa3bU".
  ptx::parse(std::string(kHeader) + ".visible .entry k(.param .u64 out)\n{\n    .reg .b64 %rd<3>;\n"
             "    mov.u64 %rd1, 0x3fb8aa3bU;\n    mov.u64 %rd2, 12ULL;\n    ret;\n}\n");
  refuses("    .reg .b32 %r<2>;\n    mov.f32 %r1, 0fZZZZZZZZ;", "bad float literal");
  refuses("    .shared .align 4 .b32 a[1073741824];", "is too large");
  refuses("    .shared .align 3 .b32 a[4];", "alignment must be a power of two");
  refuses("    .local .b32 a[-1];", "array size cannot be negative");
  refuses("    .reg .b64 %rd<2>;\n    .reg .pred %p<2>;\n    ld.global.v2.pred {%p1, %p0}, [%rd1];", "no storage size");
  auto err = VCAPTURE(Error, ptx::parse(std::string(kHeader) + ".visible .entry k(.param .pred out)\n{\n    ret;\n}\n"));
  VCHECK_CONTAINS(err.what(), "no storage size");
  // The most negative literal is still accepted, and still exact.
  const auto m = ptx::parse(std::string(kHeader) +
      ".visible .entry k(.param .u64 out)\n{\n    .reg .b64 %rd<3>;\n    ld.param.u64 %rd1, [out];\n"
      "    mov.s64 %rd2, -9223372036854775808;\n    st.global.u64 [%rd1], %rd2;\n    ret;\n}\n");
  Env e;
  uint64_t out = e.mem.alloc(8);
  exec::launch(m.entries[0], LaunchConfig{}, {arg_u64(out)}, e.mem, e.prof);
  VCHECK_EQ(e.mem.load_scalar(out, 8), 0x8000000000000000ull);
}

// __assertfail's line is an `unsigned int`, a 4-byte argument. Reading it as 8
// bytes took the next lane's copy for the high half, and an assert on line 55
// in a full warp reported line 236223201335 (55 * 2^32 + 55).
VTEST(device_assert_reports_its_line_from_a_full_warp) {
  std::string ptx = std::string(kHeader) + R"(
.extern .func __assertfail
(
    .param .b64 __assertfail_param_0,
    .param .b64 __assertfail_param_1,
    .param .b32 __assertfail_param_2,
    .param .b64 __assertfail_param_3,
    .param .b64 __assertfail_param_4
)
;
.visible .entry k(.param .u64 text)
{
    .reg .b64 %rd<3>;
    ld.param.u64 %rd1, [text];
    {
    .param .b64 param0;
    st.param.b64 [param0], %rd1;
    .param .b64 param1;
    st.param.b64 [param1], %rd1;
    .param .b32 param2;
    st.param.b32 [param2], 55;
    .param .b64 param3;
    st.param.b64 [param3], %rd1;
    .param .b64 param4;
    st.param.b64 [param4], 1;
    call.uni __assertfail, (param0, param1, param2, param3, param4);
    }
    trap;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  const char text[] = "x.cu";
  uint64_t t = e.mem.alloc(sizeof text);
  e.mem.write(t, text, sizeof text);
  LaunchConfig cfg;
  cfg.block = {32, 1, 1};
  auto err = VCAPTURE(Error, exec::launch(m.entries[0], cfg, {arg_u64(t)}, e.mem, e.prof));
  VCHECK(err.code() == Err::DeviceAssert);
  VCHECK_CONTAINS(err.message(), "x.cu:55 in x.cu");
}

// The mma forms an RTX 3060 cannot run -- fp8 (sm_89) and f64 at m16n8k4/8/16
// (sm_90) -- against a host GEMM. Their fragments follow the formulas the
// e2e test mma_forms.cu checks on the hardware for the same element widths:
// 8-bit like s8, and f64 in 64-bit registers like tf32 in 32-bit ones.
namespace {
struct MmaCase {
  std::string op;       // the instruction, up to its operands
  int K, na, nb, nc;    // registers per lane
  bool f64 = false;
};
// Runs one mma with per-lane registers a/b/c (32 lanes each) and returns D.
std::vector<uint64_t> run_mma(const MmaCase& t, const std::vector<uint64_t>& a, const std::vector<uint64_t>& b,
                              const std::vector<uint64_t>& c, const std::string& header) {
  const std::string R = t.f64 ? "%fd" : "%r";
  const std::string ty = t.f64 ? "b64" : "b32";
  const int step = t.f64 ? 8 : 4;
  auto list = [&](int first, int n) {
    std::string s;
    for (int i = 0; i < n; ++i) s += (i ? ", " : "") + R + std::to_string(first + i);
    return s;
  };
  std::string loads, stores;
  const int nregs = t.na + t.nb + 2 * t.nc;
  for (int i = 0; i < t.na + t.nb + t.nc; ++i)
    loads += "    ld.global." + ty + " " + R + std::to_string(i) + ", [%rd3+" + std::to_string(i * step) + "];\n";
  for (int i = 0; i < t.nc; ++i)
    stores += "    st.global." + ty + " [%rd4+" + std::to_string(i * step) + "], " + R +
              std::to_string(t.na + t.nb + t.nc + i) + ";\n";
  const std::string ptx = header + R"(
.visible .entry k(.param .u64 in, .param .u64 out)
{
    .reg .b32 %r<80>;
    .reg .b64 %fd<80>;
    .reg .b64 %rd<8>;
    ld.param.u64 %rd1, [in];
    ld.param.u64 %rd2, [out];
    mov.u32 %r79, %tid.x;
    mul.wide.u32 %rd5, %r79, )" + std::to_string((t.na + t.nb + t.nc) * step) + R"(;
    add.u64 %rd3, %rd1, %rd5;
    mul.wide.u32 %rd6, %r79, )" + std::to_string(t.nc * step) + R"(;
    add.u64 %rd4, %rd2, %rd6;
)" + loads + "    " + t.op + " {" + list(t.na + t.nb + t.nc, t.nc) + "}, {" + list(0, t.na) + "}, {" +
                          list(t.na, t.nb) + "}, {" + list(t.na + t.nb, t.nc) + "};\n" + stores + R"(    ret;
}
)";
  (void)nregs;
  Env e;
  const int per = t.na + t.nb + t.nc;
  std::vector<uint8_t> in(size_t(32) * per * step);
  for (int l = 0; l < 32; ++l) {
    auto put = [&](int slot, uint64_t v) { std::memcpy(in.data() + (size_t(l) * per + slot) * step, &v, step); };
    for (int i = 0; i < t.na; ++i) put(i, a[size_t(l) * t.na + i]);
    for (int i = 0; i < t.nb; ++i) put(t.na + i, b[size_t(l) * t.nb + i]);
    for (int i = 0; i < t.nc; ++i) put(t.na + t.nb + i, c[size_t(l) * t.nc + i]);
  }
  const uint64_t pin = e.mem.alloc(in.size()), pout = e.mem.alloc(size_t(32) * t.nc * step);
  e.mem.write(pin, in.data(), in.size());
  LaunchConfig cfg;
  cfg.block = {32, 1, 1};
  exec::launch(ptx::parse(ptx).entries[0], cfg, {arg_u64(pin), arg_u64(pout)}, e.mem, e.prof);
  std::vector<uint64_t> d(size_t(32) * t.nc, 0);
  for (size_t i = 0; i < d.size(); ++i) d[i] = e.mem.load_scalar(pout + i * step, step);
  return d;
}
// E4M3/E5M2 bits for 0 and +-{0.25, 0.5, 0.75, 1, 1.5, 2}: exact in both.
uint8_t fp8_bits(float v, bool e5m2) {
  if (v == 0) return 0;
  int e = 0;
  const float m = std::frexp(std::fabs(v), &e);        // v = m * 2^e, m in [0.5, 1)
  const int mbits = e5m2 ? 2 : 3, bias = e5m2 ? 15 : 7;
  const uint8_t mant = static_cast<uint8_t>((m * 2 - 1) * (1 << mbits));
  return static_cast<uint8_t>((v < 0 ? 0x80 : 0) | ((e - 1 + bias) << mbits) | mant);
}
}  // namespace

VTEST(mma_fp8_m16n8k32_against_a_host_gemm) {
  const float vals[] = {0, 0.25f, -0.5f, 0.75f, 1, -1.5f, 2, -0.25f};
  for (int form = 0; form < 2; ++form) {
    const bool a5 = form == 1, b5 = form == 0;   // e5m2 x e4m3 and e4m3 x e5m2
    float A[16][32], B[32][8], C[16][8];
    for (int i = 0; i < 16; ++i) for (int k = 0; k < 32; ++k) A[i][k] = vals[(i * 5 + k * 3) % 8];
    for (int k = 0; k < 32; ++k) for (int j = 0; j < 8; ++j) B[k][j] = vals[(k * 7 + j) % 8];
    for (int i = 0; i < 16; ++i) for (int j = 0; j < 8; ++j) C[i][j] = float((i + j) % 5) - 2;
    std::vector<uint64_t> a(32 * 4), b(32 * 2), c(32 * 4);
    for (int l = 0; l < 32; ++l) {
      const int g = l / 4, t = l % 4;
      for (int r = 0; r < 4; ++r)
        for (int e = 0; e < 4; ++e)
          a[l * 4 + r] |= uint64_t{fp8_bits(A[g + 8 * (r % 2)][t * 4 + e + 16 * (r / 2)], a5)} << (8 * e);
      for (int r = 0; r < 2; ++r)
        for (int e = 0; e < 4; ++e) b[l * 2 + r] |= uint64_t{fp8_bits(B[t * 4 + e + 16 * r][g], b5)} << (8 * e);
      for (int i = 0; i < 4; ++i) c[l * 4 + i] = f32_bits(C[g + 8 * (i / 2)][t * 2 + i % 2]);
    }
    MmaCase mc{std::string("mma.sync.aligned.m16n8k32.row.col.f32.") + (a5 ? "e5m2" : "e4m3") + "." +
                   (b5 ? "e5m2" : "e4m3") + ".f32",
               32, 4, 2, 4};
    const auto d = run_mma(mc, a, b, c, ".version 8.4\n.target sm_89\n.address_size 64\n");
    for (int l = 0; l < 32; ++l)
      for (int i = 0; i < 4; ++i) {
        const int row = l / 4 + 8 * (i / 2), col = (l % 4) * 2 + i % 2;
        float want = C[row][col];
        for (int k = 0; k < 32; ++k) want += A[row][k] * B[k][col];
        VCHECK_EQ(as_f32(d[l * 4 + i]), want);
      }
  }
}

VTEST(mma_f64_m16n8k_shapes_against_a_host_gemm) {
  for (int K : {4, 8, 16}) {
    std::vector<double> A(16 * K), B(K * 8), C(16 * 8);
    for (int i = 0; i < 16 * K; ++i) A[i] = std::ldexp(double((i * 37) % 23) - 11, -3) + 1.0 / 3;
    for (int i = 0; i < K * 8; ++i) B[i] = std::ldexp(double((i * 29) % 19) - 9, -2) - 1.0 / 7;
    for (int i = 0; i < 16 * 8; ++i) C[i] = double(i % 13) / 5;
    const int na = K / 2, nb = K / 4;
    std::vector<uint64_t> a(32 * na), b(32 * nb), c(32 * 4);
    auto bits = [](double v) { uint64_t u; std::memcpy(&u, &v, 8); return u; };
    for (int l = 0; l < 32; ++l) {
      const int g = l / 4, t = l % 4;
      for (int r = 0; r < na; ++r) a[l * na + r] = bits(A[(g + 8 * (r % 2)) * K + t + 4 * (r / 2)]);
      for (int r = 0; r < nb; ++r) b[l * nb + r] = bits(B[(t + 4 * r) * 8 + g]);
      for (int i = 0; i < 4; ++i) c[l * 4 + i] = bits(C[(g + 8 * (i / 2)) * 8 + t * 2 + i % 2]);
    }
    MmaCase mc{"mma.sync.aligned.m16n8k" + std::to_string(K) + ".row.col.f64.f64.f64.f64", K, na, nb, 4, true};
    const auto d = run_mma(mc, a, b, c, kHeader90);
    for (int l = 0; l < 32; ++l)
      for (int i = 0; i < 4; ++i) {
        const int row = l / 4 + 8 * (i / 2), col = (l % 4) * 2 + i % 2;
        // A chain of fused multiply-adds in K order, as f64 mma.m8n8k4 is on
        // the hardware.
        double want = C[row * 8 + col];
        for (int k = 0; k < K; ++k) want = std::fma(A[row * K + k], B[k * 8 + col], want);
        VCHECK_EQ(bits(want), d[l * 4 + i]);
      }
  }
}

// ---- sm_120's mma kinds -------------------------------------------------------------

namespace {
// The OCP MX codes for the multiples of 1/2 in [-4, 4] used here.
uint32_t mx_code(float f, int eb, int mb, int bias) {
  if (f == 0.0f) return 0;
  const uint32_t sign = f < 0 ? 1u << (eb + mb) : 0;
  const float a = std::fabs(f);
  int e = 0;
  const float m = std::frexp(a, &e);
  const int biased = e - 1 + bias;
  if (biased <= 0) return sign | static_cast<uint32_t>(std::ldexp(a, mb - (1 - bias)));
  return sign | uint32_t(biased) << mb | static_cast<uint32_t>((m * 2.0f - 1.0f) * float(1 << mb));
}
float sm120_val(int i, int j, int salt) { return static_cast<float>(((i * 5 + j * 3 + salt) % 9) - 4) * 0.5f; }

struct Sm120Case {
  std::string op;              // up to the operands
  int K;                       // 32 or 64
  int elem_bits;               // bits a register slot takes: 8 (containers) or 4 (packed e2m1)
  std::function<uint32_t(float)> a_code, b_code;   // a value's bits in its slot
  bool scaled = false;
  uint32_t bida = 0, tida = 0, bidb = 0, tidb = 0, sv = 1;
  std::function<uint8_t(int, int)> sfa, sfb;       // (row or column, block) -> byte
  std::function<double(uint8_t)> factor;
  // Sparse A (K is the dense width): chunk c of row i keeps the positions
  // keep(i, c) returns -- pairs of 2:4 positions, or two pairs of a 4:8 --
  // stored in order.
  bool sparse = false;
};

// A 2:4 (w = 4) or 4:8-in-pairs (w = 8) pattern and its 4-bit field.
std::vector<int> sm120_keep(int i, int c, int w) {
  static const int pairs[6][2] = {{0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}};
  const int h = (i * 5 + c * 3) % 6;
  if (w == 4) return {pairs[h][0], pairs[h][1]};
  return {2 * pairs[h][0], 2 * pairs[h][0] + 1, 2 * pairs[h][1], 2 * pairs[h][1] + 1};
}
uint32_t sm120_field(int i, int c, int w) {
  const auto k = sm120_keep(i, c, w);
  return w == 4 ? uint32_t(k[0]) | uint32_t(k[1]) << 2 : uint32_t(k[0] / 2) | uint32_t(k[2] / 2) << 2;
}

// A and B from the fragment layouts (9.7.16.5.10-11): with p slots to a
// register, A's register r of lane (g, t) holds row g + 8(r % 2), columns
// tp + 4p(r / 2) on; B's register r holds rows tp + 4pr on of column g.
std::vector<float> run_sm120(const Sm120Case& t, std::function<float(int, int)> A, std::function<float(int, int)> B) {
  const int p = 32 / t.elem_bits, na = 16 * t.K / (t.sparse ? 2 : 1) / (32 * p), nb = t.K * 8 / (32 * p);
  // Registers: A at 0-3, B at 4-7, scale data at 8-9, metadata at 10.
  const int w = t.elem_bits == 4 ? 8 : 4, per = w / 2;   // chunk width, stored per chunk
  std::vector<uint32_t> in(32 * 12, 0);
  for (int lane = 0; lane < 32; ++lane) {
    const int g = lane / 4, tt = lane % 4;
    for (int r = 0; r < na; ++r)
      for (int e = 0; e < p; ++e) {
        const int row = g + 8 * (r % 2);
        float v;
        if (t.sparse) {
          // Register r of lane (g, t) holds the stored values of chunks
          // t * cpr + 4 * cpr * (r / 2) on (9.7.16.6.2).
          const int cpr = p / per, chunk = tt * cpr + 4 * cpr * (r / 2) + e / per;
          v = A(row, chunk * w + sm120_keep(row, chunk, w)[e % per]);
        } else {
          v = A(row, tt * p + 4 * p * (r / 2) + e);
        }
        in[lane * 12 + r] |= t.a_code(v) << (t.elem_bits * e);
      }
    for (int r = 0; r < nb; ++r)
      for (int e = 0; e < p; ++e) in[lane * 12 + 4 + r] |= t.b_code(B(tt * p + 4 * p * r + e, g)) << (t.elem_bits * e);
    if (t.scaled) {
      // Figures 46-48: the selected pair of each quad holds rows g (first
      // thread) and g + 8 (second); thread tidb of quad g holds column g.
      if (tt / 2 == int(t.tida))
        for (uint32_t b = 0; b < t.sv; ++b) in[lane * 12 + 8] |= uint32_t(t.sfa(g + 8 * (tt % 2), b)) << (8 * (t.bida + b));
      if (tt == int(t.tidb))
        for (uint32_t b = 0; b < t.sv; ++b) in[lane * 12 + 9] |= uint32_t(t.sfb(g, b)) << (8 * (t.bidb + b));
    }
    if (t.sparse) {
      // Metadata with all four threads of the group holding it (selector 0):
      // row g in lane 4g, row g + 8 in 4g + 1, their chunks 8-15 in 4g + 2
      // and 4g + 3, 4 bits a chunk.
      const int row = g + 8 * (tt % 2), c0 = 8 * (tt / 2);
      for (int c = 0; c < 8; ++c) in[lane * 12 + 10] |= sm120_field(row, c0 + c, w) << (4 * c);
    }
  }
  std::string ptx = R"(.version 8.7
.target sm_120a
.address_size 64
.visible .entry k(.param .u64 pin, .param .u64 pout)
{
    .reg .b32 %r<24>;
    .reg .f32 %f<8>;
    .reg .b16 %h<4>;
    .reg .b64 %rd<8>;
    ld.param.u64 %rd1, [pin];
    ld.param.u64 %rd2, [pout];
    mov.u32 %r20, %tid.x;
    mul.wide.u32 %rd3, %r20, 48;
    add.u64 %rd4, %rd1, %rd3;
    mul.wide.u32 %rd5, %r20, 16;
    add.u64 %rd6, %rd2, %rd5;
)";
  for (int i = 0; i < 11; ++i) ptx += "    ld.global.u32 %r" + std::to_string(i) + ", [%rd4+" + std::to_string(4 * i) + "];\n";
  ptx += "    mov.f32 %f4, 0f00000000;\n";
  ptx += "    mov.b16 %h0, " + std::to_string(t.bida) + ";\n    mov.b16 %h1, " + std::to_string(t.tida) + ";\n";
  ptx += "    mov.b16 %h2, " + std::to_string(t.bidb) + ";\n    mov.b16 %h3, " + std::to_string(t.tidb) + ";\n";
  std::string a = "{%r0, %r1, %r2, %r3}", b = nb == 4 ? "{%r4, %r5, %r6, %r7}" : "{%r4, %r5}";
  ptx += "    " + t.op + " {%f0, %f1, %f2, %f3}, " + a + ", " + b + ", {%f4, %f4, %f4, %f4}" +
         (t.sparse ? ", %r10, 0" : "") + (t.scaled ? ", {%r8}, {%h0, %h1}, {%r9}, {%h2, %h3}" : "") + ";\n";
  for (int i = 0; i < 4; ++i) ptx += "    st.global.f32 [%rd6+" + std::to_string(4 * i) + "], %f" + std::to_string(i) + ";\n";
  ptx += "    ret;\n}\n";
  Env e;
  e.prof = load_gpu("nvidia/rtx5090");
  const uint64_t pin = e.mem.alloc(in.size() * 4), pout = e.mem.alloc(32 * 16);
  e.mem.write(pin, in.data(), in.size() * 4);
  LaunchConfig cfg;
  cfg.block = {32, 1, 1};
  exec::launch(ptx::parse(ptx).entries[0], cfg, {arg_u64(pin), arg_u64(pout)}, e.mem, e.prof);
  std::vector<float> d(32 * 4);
  e.mem.read(pout, d.data(), d.size() * 4);
  // Back to a 16 x 8 tile: D element i of lane (g, t) is row g + 8(i / 2),
  // column 2t + i % 2.
  std::vector<float> D(16 * 8);
  for (int lane = 0; lane < 32; ++lane)
    for (int i = 0; i < 4; ++i) D[(lane / 4 + 8 * (i / 2)) * 8 + 2 * (lane % 4) + i % 2] = d[lane * 4 + i];
  return D;
}

void check_sm120(const Sm120Case& t, std::function<float(int, int)> A0, std::function<float(int, int)> B) {
  // Sparse: the dense A is zero where the pattern keeps nothing.
  const int w = t.elem_bits == 4 ? 8 : 4;
  std::function<float(int, int)> A = A0;
  if (t.sparse)
    A = [&](int i, int k) {
      for (int x : sm120_keep(i, k / w, w))
        if (k % w == x) return A0(i, k);
      return 0.0f;
    };
  const auto D = run_sm120(t, A, B);
  const int blk = t.K / int(t.sv);
  for (int i = 0; i < 16; ++i)
    for (int j = 0; j < 8; ++j) {
      double want = 0;
      for (int k = 0; k < t.K; ++k)
        want += double(A(i, k)) * B(k, j) *
                (t.scaled ? t.factor(t.sfa(i, k / blk)) * t.factor(t.sfb(j, k / blk)) : 1.0);
      if (D[i * 8 + j] != float(want))
        VCHECK_EQ(std::to_string(i) + "," + std::to_string(j) + ": " + std::to_string(D[i * 8 + j]),
                  std::to_string(i) + "," + std::to_string(j) + ": " + std::to_string(float(want)));
    }
}

// shfl without .sync, the pre-Volta form: no member mask, the active lanes
// shuffle among themselves. PTX written for sm_60 still has it and the driver
// JIT-compiles it for newer GPUs; an RTX 3060 runs this kernel and gives
// exactly these values, including half a warp shuffling within itself.
VTEST(shfl_without_sync_shuffles_among_the_active_lanes) {
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<12>;
    .reg .b64 %rd<4>;
    .reg .pred %p<6>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd1, %rd1;
    mov.u32 %r1, %tid.x;
    mul.lo.u32 %r2, %r1, 10;
    shfl.up.b32 %r3|%p1, %r2, 2, 0;
    shfl.down.b32 %r4|%p2, %r2, 3, 31;
    shfl.bfly.b32 %r5, %r2, 5, 31;
    shfl.idx.b32 %r6, %r2, 7, 31;
    selp.u32 %r7, 1, 0, %p1;
    selp.u32 %r8, 2, 0, %p2;
    or.b32 %r7, %r7, %r8;
    mov.u32 %r9, 0;
    setp.ge.u32 %p3, %r1, 16;
    @%p3 bra SKIP;
    shfl.bfly.b32 %r9, %r2, 1, 31;
SKIP:
    mul.wide.u32 %rd2, %r1, 24;
    add.s64 %rd3, %rd1, %rd2;
    st.global.u32 [%rd3], %r3;
    st.global.u32 [%rd3+4], %r4;
    st.global.u32 [%rd3+8], %r5;
    st.global.u32 [%rd3+12], %r6;
    st.global.u32 [%rd3+16], %r7;
    st.global.u32 [%rd3+20], %r9;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(32 * 24);
  LaunchConfig cfg;
  cfg.block = {32, 1, 1};
  exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  for (uint64_t l = 0; l < 32; ++l) {
    const uint64_t want[6] = {10 * (l >= 2 ? l - 2 : l), 10 * (l + 3 <= 31 ? l + 3 : l), 10 * (l ^ 5), 70,
                              (l >= 2 ? 1u : 0u) | (l + 3 <= 31 ? 2u : 0u), l < 16 ? 10 * (l ^ 1) : 0};
    for (uint64_t j = 0; j < 6; ++j) VCHECK_EQ(e.mem.load_scalar(out + l * 24 + j * 4, 4), want[j]);
  }
}

}  // namespace

// .kind::f8f6f4: e2m1 in bits 2-5 of its byte, e3m2 in bits 0-5.
VTEST(mma_sm120_f8f6f4_e2m1_times_e3m2) {
  Sm120Case t;
  t.op = "mma.sync.aligned.kind::f8f6f4.m16n8k32.row.col.f32.e2m1.e3m2.f32";
  t.K = 32;
  t.elem_bits = 8;
  t.a_code = [](float f) { return mx_code(f, 2, 1, 1) << 2; };
  t.b_code = [](float f) { return mx_code(f, 3, 2, 3); };
  check_sm120(t, [](int i, int k) { return sm120_val(i, k, 1); }, [](int k, int j) { return sm120_val(k, j, 4); });
}

// .kind::mxf8f6f4 1X: ue8m0 factors from byte 2 of the upper thread pair (A)
// and byte 1 of thread 3 (B).
VTEST(mma_sm120_mxf8f6f4_selectors) {
  Sm120Case t;
  t.op = "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m3.f32.ue8m0";
  t.K = 32;
  t.elem_bits = 8;
  t.a_code = [](float f) { return mx_code(f, 4, 3, 7); };
  t.b_code = [](float f) { return mx_code(f, 2, 3, 1); };
  t.scaled = true;
  t.bida = 2; t.tida = 1; t.bidb = 1; t.tidb = 3; t.sv = 1;
  t.sfa = [](int i, int) { return uint8_t(124 + i % 6); };
  t.sfb = [](int j, int) { return uint8_t(126 + j % 4); };
  t.factor = [](uint8_t v) { return std::ldexp(1.0, int(v) - 127); };
  check_sm120(t, [](int i, int k) { return sm120_val(i, k, 2); }, [](int k, int j) { return sm120_val(k, j, 7); });
}

// .kind::mxf4 (2X by default): e2m1 packed, two blocks of 32, from bytes 2-3.
VTEST(mma_sm120_mxf4_two_blocks) {
  Sm120Case t;
  t.op = "mma.sync.aligned.kind::mxf4.block_scale.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0";
  t.K = 64;
  t.elem_bits = 4;
  t.a_code = t.b_code = [](float f) { return mx_code(f, 2, 1, 1); };
  t.scaled = true;
  t.bida = 2; t.tida = 0; t.bidb = 2; t.tidb = 1; t.sv = 2;
  t.sfa = [](int i, int b) { return uint8_t(125 + (i + 3 * b) % 5); };
  t.sfb = [](int j, int b) { return uint8_t(127 - (j + b) % 3); };
  t.factor = [](uint8_t v) { return std::ldexp(1.0, int(v) - 127); };
  check_sm120(t, [](int i, int k) { return sm120_val(i, k, 3); }, [](int k, int j) { return sm120_val(k, j, 5); });
}

// .kind::mxf4nvf4 4X with ue4m3: four blocks of 16.
VTEST(mma_sm120_mxf4nvf4_ue4m3) {
  Sm120Case t;
  t.op = "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3";
  t.K = 64;
  t.elem_bits = 4;
  t.a_code = t.b_code = [](float f) { return mx_code(f, 2, 1, 1); };
  t.scaled = true;
  t.tida = 1; t.tidb = 2; t.sv = 4;
  const float steps[] = {0.5f, 1.0f, 1.5f, 2.0f, 0.75f};
  t.sfa = [steps](int i, int b) { return uint8_t(mx_code(steps[(i + b) % 5], 4, 3, 7)); };
  t.sfb = [steps](int j, int b) { return uint8_t(mx_code(steps[(2 * j + b) % 5], 4, 3, 7)); };
  t.factor = [](uint8_t v) {
    return v ? std::ldexp(1.0 + (v & 7) / 8.0, int(v >> 3) - 7) : 0.0;
  };
  check_sm120(t, [](int i, int k) { return sm120_val(i, k, 6); }, [](int k, int j) { return sm120_val(k, j, 2); });
}

// Sparse block-scaled: mxf8f6f4 at m16n8k64 (2:4, e2m3 A in containers, one
// factor per 64) and mxf4nvf4 at m16n8k128 (4:8 in pairs, four ue4m3
// factors per 128).
VTEST(mma_sm120_sparse_mxf8f6f4_k64) {
  Sm120Case t;
  t.op = "mma.sp::ordered_metadata.sync.aligned.kind::mxf8f6f4.block_scale.m16n8k64.row.col.f32.e2m3.e4m3.f32.ue8m0";
  t.K = 64;
  t.elem_bits = 8;
  t.sparse = true;
  t.a_code = [](float f) { return mx_code(f, 2, 3, 1); };
  t.b_code = [](float f) { return mx_code(f, 4, 3, 7); };
  t.scaled = true;
  t.bida = 3; t.tida = 0; t.bidb = 0; t.tidb = 1; t.sv = 1;
  t.sfa = [](int i, int) { return uint8_t(125 + i % 4); };
  t.sfb = [](int j, int) { return uint8_t(128 - j % 3); };
  t.factor = [](uint8_t v) { return std::ldexp(1.0, int(v) - 127); };
  check_sm120(t, [](int i, int k) { return sm120_val(i, k, 8); }, [](int k, int j) { return sm120_val(k, j, 3); });
}

VTEST(mma_sm120_sparse_mxf4nvf4_k128) {
  Sm120Case t;
  t.op = "mma.sp::ordered_metadata.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k128.row.col.f32.e2m1.e2m1.f32.ue4m3";
  t.K = 128;
  t.elem_bits = 4;
  t.sparse = true;
  t.a_code = t.b_code = [](float f) { return mx_code(f, 2, 1, 1); };
  t.scaled = true;
  t.tida = 1; t.tidb = 0; t.sv = 4;
  const float steps[] = {0.5f, 1.0f, 1.5f, 2.0f, 0.75f};
  t.sfa = [steps](int i, int b) { return uint8_t(mx_code(steps[(i + 2 * b) % 5], 4, 3, 7)); };
  t.sfb = [steps](int j, int b) { return uint8_t(mx_code(steps[(j + b) % 5], 4, 3, 7)); };
  t.factor = [](uint8_t v) { return v ? std::ldexp(1.0 + (v & 7) / 8.0, int(v >> 3) - 7) : 0.0; };
  check_sm120(t, [](int i, int k) { return sm120_val(i, k, 5); }, [](int k, int j) { return sm120_val(k, j, 1); });
}

VTEST(mma_sm120_refuses_what_table_45_rules_out) {
  auto parse = [](const std::string& ins) {
    return VCAPTURE(Error, ptx::parse(".version 8.7\n.target sm_120a\n.address_size 64\n.visible .entry k()\n{\n"
                                      " .reg .b32 a<8>;\n .reg .f32 f<8>;\n .reg .b16 h<4>;\n " + ins + "\n ret;\n}\n"))
        .message();
  };
  VCHECK_CONTAINS(parse("mma.sync.aligned.m16n8k32.row.col.f32.e2m1.e2m1.f32 {f0,f1,f2,f3}, {a0,a1,a2,a3}, {a4,a5}, {f0,f1,f2,f3};"),
                  "needs .kind::f8f6f4");
  VCHECK_CONTAINS(parse("mma.sync.aligned.kind::mxf4nvf4.block_scale.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
                        "{f0,f1,f2,f3}, {a0,a1,a2,a3}, {a4,a5}, {f0,f1,f2,f3}, {a6}, {h0,h1}, {a7}, {h2,h3};"),
                  "needs a .scale_vec");
  VCHECK_CONTAINS(parse("mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                        "{f0,f1,f2,f3}, {a0,a1,a2,a3}, {a4,a5}, {f0,f1,f2,f3}, {a6}, {h0,h1}, {a7}, {h2,h3};"),
                  "Table 45");
  VCHECK_CONTAINS(parse("mma.sync.aligned.kind::f8f6f4.m16n8k64.row.col.f32.e4m3.e4m3.f32 {f0,f1,f2,f3}, "
                        "{a0,a1,a2,a3}, {a4,a5}, {f0,f1,f2,f3};"),
                  "not a form");
  // Table 46: byte-id 1 is not a 2X selector.
  Sm120Case t;
  t.op = "mma.sync.aligned.kind::mxf4.block_scale.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0";
  t.K = 64;
  t.elem_bits = 4;
  t.a_code = t.b_code = [](float f) { return mx_code(f, 2, 1, 1); };
  t.scaled = true;
  t.bida = 1; t.sv = 2;
  t.sfa = t.sfb = [](int, int) { return uint8_t(127); };
  t.factor = [](uint8_t) { return 1.0; };
  VCHECK_CONTAINS(VCAPTURE(Error, run_sm120(t, [](int, int) { return 1.0f; }, [](int, int) { return 1.0f; })).message(),
                  "Table 46");
}

// ldmatrix's 8-bit shapes (9.7.16.5.15): lane l supplies the row at 32 * l of
// a patterned shared buffer; each form's registers are checked against
// figures 108-109 -- lane t holds columns 4(t % 4).. of row t / 4 (and t / 4
// + 8 in its second register for 16x16, transposed) -- with fp4 and fp6
// expanded into the low bits of each byte (as CUTLASS's fp4_shift_A says)
// and .s4 sign-extended.
VTEST(ldmatrix_8bit_shapes_expand_as_the_figures_show) {
  struct Form { std::string mods; int R, count, bits; bool trans, s4; };
  const Form forms[] = {
      {"m8n16.x2.shared.b8x16.b4x16_p64", 8, 2, 4, false, false},
      {"m8n16.x4.shared.b8x16.b6x16_p32", 8, 4, 6, false, false},
      {"m8n16.x1.shared.s8.s4", 8, 1, 4, false, true},
      {"m16n16.x1.trans.shared.b8", 16, 1, 8, true, false},
      {"m16n16.x2.trans.shared.b8x16.b4x16_p64", 16, 2, 4, true, false},
  };
  auto image = [](int i) { return static_cast<uint8_t>((i * 37 + 11) & 0xFF); };
  for (const Form& f : forms) {
    const int nregs = f.count * f.R / 8;
    std::string regs;
    for (int i = 0; i < nregs; ++i) regs += (i ? ", %r" : "%r") + std::to_string(10 + i);
    std::string ptx = R"(.version 8.7
.target sm_120a
.address_size 64
.visible .entry k(.param .u64 pout)
{
    .reg .b32 %r<20>;
    .reg .b64 %rd<4>;
    .shared .align 16 .b8 buf[1024];
    ld.param.u64 %rd1, [pout];
    mov.u32 %r1, %tid.x;
    mov.u32 %r2, buf;
    // Fill: byte i = (37 i + 11) mod 256, 32 bytes a lane.
    shl.b32 %r3, %r1, 5;
    mov.u32 %r4, 0;
FILL:
    add.u32 %r5, %r3, %r4;
    mad.lo.u32 %r6, %r5, 37, 11;
    add.u32 %r7, %r2, %r5;
    st.shared.u8 [%r7], %r6;
    add.u32 %r4, %r4, 1;
    setp.lt.u32 %p1, %r4, 32;
    @%p1 bra FILL;
    bar.sync 0;
    add.u32 %r8, %r2, %r3;
    ldmatrix.sync.aligned.)" + f.mods + " {" + regs + "}, [%r8];\n";
    // The instruction takes a shared offset with .shared: the buffer's.
    ptx.replace(ptx.find("add.u32 %r8, %r2, %r3;"), 22, "mov.u32 %r8, %r3;     ");
    ptx += "    mul.wide.u32 %rd2, %r1, 32;\n    add.u64 %rd3, %rd1, %rd2;\n";
    for (int i = 0; i < nregs; ++i)
      ptx += "    st.global.u32 [%rd3+" + std::to_string(4 * i) + "], %r" + std::to_string(10 + i) + ";\n";
    ptx += "    ret;\n}\n";
    ptx.insert(ptx.find(".reg .b64"), ".reg .pred %p<2>;\n    ");
    Env e;
    e.prof = load_gpu("nvidia/rtx5090");
    const uint64_t out = e.mem.alloc(32 * 32);
    LaunchConfig cfg;
    cfg.block = {32, 1, 1};
    exec::launch(ptx::parse(ptx).entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
    std::vector<uint32_t> got(32 * 8);
    e.mem.read(out, got.data(), got.size() * 4);
    // Row r of matrix m: the sixteen values at 32 * (m * R + r), expanded.
    auto elem = [&](int m, int r, int c) -> uint8_t {
      const int at = 32 * (m * f.R + r);
      uint32_t v = 0;
      for (int k = 0; k < f.bits; ++k) v |= ((image(at + (c * f.bits + k) / 8) >> ((c * f.bits + k) % 8)) & 1u) << k;
      if (f.s4 && (v & 8)) v |= 0xF0;
      return static_cast<uint8_t>(v);
    };
    for (int lane = 0; lane < 32; ++lane)
      for (int m = 0; m < f.count; ++m)
        for (int rr = 0; rr < f.R / 8; ++rr) {
          uint32_t want = 0;
          for (int j = 0; j < 4; ++j) {
            const int row = lane / 4 + 8 * rr, col = 4 * (lane % 4) + j;
            want |= uint32_t{f.trans ? elem(m, col, row) : elem(m, row, col)} << (8 * j);
          }
          const uint32_t have = got[lane * 8 + m * (f.R / 8) + rr];
          if (have != want)
            VCHECK_EQ(f.mods + " lane " + std::to_string(lane) + ": " + std::to_string(have),
                      f.mods + " lane " + std::to_string(lane) + ": " + std::to_string(want));
        }
  }
  auto refused = [](const std::string& mods) {
    return VCAPTURE(Error, ptx::parse(".version 8.7\n.target sm_120a\n.address_size 64\n.visible .entry k()\n{\n"
                                      " .reg .b32 r<4>;\n ldmatrix.sync.aligned." + mods + " {r0, r1}, [r2];\n ret;\n}\n"))
        .message();
  };
  VCHECK_CONTAINS(refused("m16n16.x1.shared.b8"), "not a form");         // 16x16 needs .trans
  VCHECK_CONTAINS(refused("m8n16.x1.trans.shared.b8x16.b4x16_p64"), "not a form");
}

// stmatrix.m16n8.trans.b8 (figure 111): lane t's byte e is element (row, col)
// = (t / 4 + 8(e / 2), 2(t % 4) + e % 2) of a 16x8 matrix, stored
// column-major: column c is 16 bytes at the address lane 8m + c gives.
VTEST(stmatrix_m16n8_trans_b8_stores_columns) {
  std::string ptx = R"(.version 8.7
.target sm_120a
.address_size 64
.visible .entry k(.param .u64 pout)
{
    .reg .b32 %r<20>;
    .reg .b64 %rd<4>;
    .shared .align 16 .b8 buf[512];
    ld.param.u64 %rd1, [pout];
    mov.u32 %r1, %tid.x;
    // Lane t, register m: bytes (64m + 4t + e) * 7.
    shl.b32 %r2, %r1, 2;
    mul.lo.u32 %r3, %r2, 7;
    mov.u32 %r10, 0x1C150E07;
    mul.lo.u32 %r4, %r3, 0x01010101;
    add.u32 %r10, %r4, %r10;
    add.u32 %r11, %r10, 0xC0C0C0C0;
    shl.b32 %r5, %r1, 4;
    stmatrix.sync.aligned.m16n8.x2.trans.shared.b8 [%r5], {%r10, %r11};
    bar.sync 0;
    shl.b32 %r6, %r1, 4;
    mov.u32 %r7, buf;
    add.u32 %r7, %r7, %r6;
    ld.shared.v4.u32 {%r12, %r13, %r14, %r15}, [%r7];
    mul.wide.u32 %rd2, %r1, 16;
    add.u64 %rd3, %rd1, %rd2;
    st.global.v4.u32 [%rd3], {%r12, %r13, %r14, %r15};
    ret;
}
)";
  Env e;
  e.prof = load_gpu("nvidia/rtx5090");
  const uint64_t out = e.mem.alloc(32 * 16);
  LaunchConfig cfg;
  cfg.block = {32, 1, 1};
  exec::launch(ptx::parse(ptx).entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  std::vector<uint8_t> got(32 * 16);
  e.mem.read(out, got.data(), got.size());
  // Register values as the kernel builds them: byte e of lane t, register m.
  auto reg_byte = [](int t, int m, int e) {
    const uint32_t base = 0x1C150E07u + uint32_t(t * 4 * 7) * 0x01010101u + (m ? 0xC0C0C0C0u : 0u);
    return static_cast<uint8_t>(base >> (8 * e));
  };
  for (int m = 0; m < 2; ++m)
    for (int c = 0; c < 8; ++c)
      for (int row = 0; row < 16; ++row) {
        const int t = 4 * (row % 8) + c / 2, byte = 2 * (row / 8) + c % 2;
        VCHECK_EQ(int(got[(8 * m + c) * 16 + row]), int(reg_byte(t, m, byte)));
      }
}

// Decimal floating-point literals (PTX ISA 4.5.2): doubles, converted to the
// size of the operand they are used as -- f32 in .f32 instructions, f64 in
// .f64 ones, and a cvt's source type. CUTLASS's inline asm writes
// "cvt.rp.satfinite.ue8m0x2.f32 %0, 0.0, %1".
VTEST(decimal_float_literals_take_the_operands_size) {
  std::string ptx = std::string(kHeader90) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .f32 %f<6>;
    .reg .f64 %fd<4>;
    .reg .b64 %rd<3>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.f32 %f1, 0.5;
    add.f32 %f2, %f1, 1.25e1;
    mov.f32 %f3, -2.0;
    mov.f64 %fd1, -2.5;
    add.f64 %fd2, %fd1, 0.125;
    cvt.rn.f32.f64 %f4, 0.25;
    st.global.f32 [%rd2], %f2;
    st.global.f32 [%rd2+4], %f3;
    st.global.f64 [%rd2+8], %fd2;
    st.global.f32 [%rd2+16], %f4;
    ret;
}
)";
  Env e;
  e.prof = load_gpu("nvidia/h100");
  auto m = ptx::parse(ptx);
  const uint64_t out = e.mem.alloc(32);
  LaunchConfig cfg;
  exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  float f[5];
  double d;
  e.mem.read(out, f, 8);
  e.mem.read(out + 8, &d, 8);
  e.mem.read(out + 16, &f[4], 4);
  VCHECK_EQ(f[0], 13.0f);
  VCHECK_EQ(f[1], -2.0f);
  VCHECK_EQ(d, -2.375);
  VCHECK_EQ(f[4], 0.25f);
}

// Register files are not zeroed when a block starts. A register's first
// write zero-fills it when that write leaves lanes out, so those lanes read
// zero -- even after an earlier block on the same host thread left other
// values in the memory the register files are recycled from. Each register
// is written by both blocks, 32- and 64-bit, through the fast and the
// general paths (mov and cvt).
VTEST(lanes_a_partial_first_write_skips_read_zero) {
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .pred %p<2>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<8>;
    ld.param.u64 %rd1, [out];
    mov.u32 %r1, %tid.x;
    mov.u32 %r2, %ctaid.x;
    setp.ne.u32 %p1, %r2, 0;
    @%p1 bra PARTIAL;
    mov.u32 %r5, 0xdeadbeef;
    mov.u64 %rd5, 0xdeadbeefdeadbeef;
    cvt.u16.u32 %r6, %r1;
    bra STORE;
PARTIAL:
    setp.lt.u32 %p1, %r1, 16;
    @%p1 mov.u32 %r5, %r1;
    @%p1 cvt.u64.u32 %rd5, %r1;
    @%p1 cvt.u16.u32 %r6, %r1;
STORE:
    mad.lo.u32 %r3, %r2, 32, %r1;
    mul.wide.u32 %rd2, %r3, 16;
    add.u64 %rd3, %rd1, %rd2;
    st.global.u32 [%rd3], %r5;
    st.global.u32 [%rd3+4], %r6;
    st.global.u64 [%rd3+8], %rd5;
    ret;
}
)";
  setenv("VGPU_THREADS", "1", 1);
  for (int fast = 0; fast < 2; ++fast) {
    setenv("VGPU_FASTPATH", fast ? "1" : "0", 1);
    Env e;
    auto m = ptx::parse(ptx);
    uint64_t out = e.mem.alloc(2 * 32 * 16);
    LaunchConfig cfg;
    cfg.grid = {2, 1, 1};
    cfg.block = {32, 1, 1};
    exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
    for (int t = 0; t < 32; ++t) {
      const uint64_t at = out + uint64_t(32 + t) * 16;
      const uint64_t want = t < 16 ? uint64_t(t) : 0;
      VCHECK_EQ(e.mem.load_scalar(at, 4), want);
      VCHECK_EQ(e.mem.load_scalar(at + 4, 4), want);
      VCHECK_EQ(e.mem.load_scalar(at + 8, 8), want);
    }
  }
  unsetenv("VGPU_FASTPATH");
  unsetenv("VGPU_THREADS");
}

// Diverged paths that each make a device call through the same slot names
// (param0, retval0). Lane 1 loops through a call; lane 0 waits at a higher pc
// until the starvation boost runs it for 256 instructions, after `pad` others.
// Across these pads the boost ends between lane 0's st.param and its call, and
// between its call and its ld.param. A declaration used to clear the slot for
// the whole warp, and a return to overwrite it for the whole warp, so lane 0's
// argument or lane 1's pending result was lost. An RTX 3060 runs every pad to
// 42 and 3998000 (the sum of 2*i for i below 2000).
VTEST(diverged_calls_keep_each_lanes_call_slots) {
  for (int pad = 248; pad <= 260; ++pad) {
    std::string padding;
    for (int i = 0; i < pad; ++i) padding += "    add.u32 %r9, %r9, 1;\n";
    std::string ptx = std::string(kHeader) + R"(
.func (.param .b32 r) twice(.param .b32 v)
{
    .reg .b32 %t<3>;
    ld.param.b32 %t1, [v];
    shl.b32 %t2, %t1, 1;
    st.param.b32 [r], %t2;
    ret;
}
.visible .entry k(.param .u64 out)
{
    .reg .pred %p<3>;
    .reg .b32 %r<10>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, %tid.x;
    mul.wide.u32 %rd3, %r1, 4;
    add.s64 %rd2, %rd2, %rd3;
    mov.u32 %r9, 0;
    mov.u32 %r7, 0;
    setp.eq.u32 %p1, %r1, 0;
    @%p1 bra XPATH;
    mov.u32 %r5, 0;
YLOOP:
    {
    .param .b32 param0;
    st.param.b32 [param0], %r5;
    .param .b32 retval0;
    call.uni (retval0), twice, (param0);
    ld.param.b32 %r6, [retval0];
    }
    add.u32 %r7, %r7, %r6;
    add.u32 %r5, %r5, 1;
    setp.lt.u32 %p2, %r5, 2000;
    @%p2 bra YLOOP;
    bra.uni DONE;
XPATH:
)" + padding + R"(
    {
    .param .b32 param0;
    st.param.b32 [param0], 21;
    .param .b32 retval0;
    call.uni (retval0), twice, (param0);
    ld.param.b32 %r7, [retval0];
    }
DONE:
    st.global.u32 [%rd2], %r7;
    ret;
}
)";
    Env e;
    auto m = ptx::parse(ptx);
    uint64_t out = e.mem.alloc(8);
    LaunchConfig cfg;
    cfg.block = {2, 1, 1};
    exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
    VCHECK_EQ(e.mem.load_scalar(out, 4), 42ull);
    VCHECK_EQ(e.mem.load_scalar(out + 4, 4), 3998000ull);
  }
}

// Lane 0 loops long enough to count as starved, then writes a word; lanes
// 1-31 wait at bar.warp.sync (__syncwarp) and read it. cooperative_groups'
// multi-warp tiles are this shape. A starved path gets to run ahead, and it
// used to run straight past bar.warp.sync without lane 0 and read the word
// before it was written.
VTEST(bar_warp_sync_waits_for_its_lanes_even_after_a_long_wait) {
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<8>;
    .reg .b64 %rd<6>;
    .reg .pred %p<4>;
    .shared .align 4 .b32 word;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, %tid.x;
    setp.ne.u32 %p1, %r1, 0;
    @%p1 bra WAIT;
    mov.u32 %r3, 0;
LOOP:
    add.u32 %r3, %r3, 1;
    setp.lt.u32 %p2, %r3, 3000;
    @%p2 bra LOOP;
    st.volatile.shared.u32 [word], %r3;
WAIT:
    bar.warp.sync -1;
    ld.volatile.shared.u32 %r2, [word];
    mul.wide.u32 %rd3, %r1, 4;
    add.s64 %rd4, %rd2, %rd3;
    st.global.u32 [%rd4], %r2;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(32 * 4);
  LaunchConfig cfg;
  cfg.block = {32, 1, 1};
  exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  for (uint64_t lane = 0; lane < 32; ++lane) VCHECK_EQ(e.mem.load_scalar(out + lane * 4, 4), uint64_t{3000});
}

// ---- brx.idx and the lists it indexes ----

namespace {
// What nvcc writes for a dense switch: the table is a label with a
// .branchtargets directive, and brx.idx takes the label. Each case computes a
// different value and they meet again at DONE.
const char* kSwitchPtx = R"(
.visible .entry k(.param .u64 out, .param .u32 sel_mask)
{
    .reg .b32 %r<8>;
    .reg .b64 %rd<6>;
    .reg .pred %p<2>;
    ld.param.u64 %rd1, [out];
    ld.param.u32 %r5, [sel_mask];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, %tid.x;
    and.b32 %r2, %r1, %r5;
    mov.u32 %r3, 1000;
$L__BRX_0:
    .branchtargets
    $L__CASE0, $L__CASE1, $L__CASE2, $L__CASE3;
    brx.idx %r2, $L__BRX_0;
$L__CASE0:
    add.u32 %r3, %r3, 10;
    bra.uni $L__DONE;
$L__CASE1:
    add.u32 %r3, %r3, 20;
    bra.uni $L__DONE;
$L__CASE2:
    add.u32 %r3, %r3, 30;
    bra.uni $L__DONE;
$L__CASE3:
    add.u32 %r3, %r3, 40;
$L__DONE:
    mul.wide.u32 %rd3, %r1, 4;
    add.s64 %rd4, %rd2, %rd3;
    st.global.u32 [%rd4], %r3;
    ret;
}
)";
}  // namespace

VTEST(brx_idx_sends_each_lane_to_the_entry_its_index_picks) {
  Env e;
  auto m = ptx::parse(std::string(kHeader) + kSwitchPtx);
  uint64_t out = e.mem.alloc(64 * 4);
  LaunchConfig cfg;
  cfg.block = {64, 1, 1};   // two warps, every lane choosing by tid & 3
  std::vector<uint8_t> mask(4, 0);
  mask[0] = 3;
  exec::launch(m.entries[0], cfg, {arg_u64(out), mask}, e.mem, e.prof);
  for (uint64_t t = 0; t < 64; ++t)
    VCHECK_EQ(e.mem.load_scalar(out + t * 4, 4), 1000 + 10 * ((t & 3) + 1));
}

VTEST(brx_idx_with_one_index_for_the_whole_warp_does_not_diverge) {
  Env e;
  auto m = ptx::parse(std::string(kHeader) + kSwitchPtx);
  uint64_t out = e.mem.alloc(32 * 4);
  LaunchConfig cfg;
  cfg.block = {32, 1, 1};
  std::vector<uint8_t> mask(4, 0);   // tid & 0 == 0: every lane takes entry 0
  exec::launch(m.entries[0], cfg, {arg_u64(out), mask}, e.mem, e.prof);
  for (uint64_t t = 0; t < 32; ++t) VCHECK_EQ(e.mem.load_scalar(out + t * 4, 4), uint64_t{1010});
}

VTEST(a_predicated_brx_idx_leaves_the_other_lanes_to_fall_through) {
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<8>;
    .reg .b64 %rd<6>;
    .reg .pred %p<2>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, %tid.x;
    mov.u32 %r3, 7;
    setp.lt.u32 %p1, %r1, 8;
    shr.u32 %r2, %r1, 2;
tbl:
    .branchtargets A, B;
    @%p1 brx.idx %r2, tbl;
    mov.u32 %r3, 99;     // lanes 8 and up come here, then skip the cases
    bra.uni DONE;
A:
    mov.u32 %r3, 100;
    bra.uni DONE;
B:
    mov.u32 %r3, 200;
DONE:
    mul.wide.u32 %rd3, %r1, 4;
    add.s64 %rd4, %rd2, %rd3;
    st.global.u32 [%rd4], %r3;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(32 * 4);
  LaunchConfig cfg;
  cfg.block = {32, 1, 1};
  exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  for (uint64_t t = 0; t < 32; ++t)
    VCHECK_EQ(e.mem.load_scalar(out + t * 4, 4), t < 4 ? 100u : t < 8 ? 200u : 99u);
}

VTEST(brx_idx_drives_a_loop_through_a_backward_entry) {
  // A state machine: each lane runs its own number of trips round the loop
  // by indexing back to the top until its counter is spent.
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<8>;
    .reg .b64 %rd<6>;
    .reg .pred %p<2>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, %tid.x;
    mov.u32 %r3, 0;
    mov.u32 %r4, 0;
tbl:
    .branchtargets EXIT, TOP;
TOP:
    add.u32 %r3, %r3, 5;
    add.u32 %r4, %r4, 1;
    setp.lt.u32 %p1, %r4, %r1;
    selp.u32 %r2, 1, 0, %p1;
    brx.idx %r2, tbl;
EXIT:
    mul.wide.u32 %rd3, %r1, 4;
    add.s64 %rd4, %rd2, %rd3;
    st.global.u32 [%rd4], %r3;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(32 * 4);
  LaunchConfig cfg;
  cfg.block = {32, 1, 1};
  exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  for (uint64_t t = 0; t < 32; ++t) VCHECK_EQ(e.mem.load_scalar(out + t * 4, 4), 5 * (t ? t : 1));
}

VTEST(brx_idx_past_the_end_of_its_list_is_refused_by_name) {
  Env e;
  auto m = ptx::parse(std::string(kHeader) + kSwitchPtx);
  uint64_t out = e.mem.alloc(32 * 4);
  LaunchConfig cfg;
  cfg.block = {32, 1, 1};
  std::vector<uint8_t> mask(4, 0);
  mask[0] = 7;   // tid & 7 reaches 4 on lane 4: the list has four entries
  auto err = VCAPTURE(Error, exec::launch(m.entries[0], cfg, {arg_u64(out), mask}, e.mem, e.prof));
  VCHECK(err.code() == Err::OutOfBounds);
  VCHECK_CONTAINS(err.what(), "brx.idx index 4");
  VCHECK_CONTAINS(err.what(), "$L__BRX_0");
}

VTEST(brx_idx_needs_a_declared_list_of_defined_labels) {
  const std::string head = std::string(kHeader) + ".visible .entry k()\n{\n .reg .b32 %r<2>;\n mov.u32 %r1, 0;\n";
  auto e1 = VCAPTURE(Error, ptx::parse(head + " brx.idx %r1, nowhere;\n ret;\n}\n"));
  VCHECK(e1.code() == Err::PtxParse);
  VCHECK_CONTAINS(e1.what(), "no .branchtargets declares");
  auto e2 = VCAPTURE(Error, ptx::parse(head + "tbl:\n .branchtargets A, MISSING;\nA:\n brx.idx %r1, tbl;\n ret;\n}\n"));
  VCHECK(e2.code() == Err::PtxParse);
  VCHECK_CONTAINS(e2.what(), "undefined label 'MISSING'");
  auto e3 = VCAPTURE(Error, ptx::parse(head + " .branchtargets A;\nA:\n ret;\n}\n"));
  VCHECK(e3.code() == Err::PtxParse);
  VCHECK_CONTAINS(e3.what(), "must follow the label");
  auto e4 = VCAPTURE(Error, ptx::parse(head + "tbl:\n .branchtargets A;\n A:\n brx.idx.foo %r1, tbl;\n ret;\n}\n"));
  VCHECK(e4.code() == Err::UnsupportedPtx);
}

VTEST(brx_idx_works_inside_a_device_function) {
  std::string ptx = std::string(kHeader) + R"(
.func (.param .b32 r) pick(.param .b32 a)
{
    .reg .b32 %r<4>;
    ld.param.b32 %r1, [a];
    and.b32 %r1, %r1, 1;
    mov.u32 %r2, 0;
tbl:
    .branchtargets ODD, EVEN;
    brx.idx %r1, tbl;
ODD:
    mov.u32 %r2, 11;
    bra.uni OUT;
EVEN:
    mov.u32 %r2, 22;
OUT:
    st.param.b32 [r], %r2;
    ret;
}
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<4>;
    .reg .b64 %rd<6>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, %tid.x;
    {
    .param .b32 a0;
    st.param.b32 [a0], %r1;
    .param .b32 r0;
    call (r0), pick, (a0);
    ld.param.b32 %r2, [r0];
    }
    mul.wide.u32 %rd3, %r1, 4;
    add.s64 %rd4, %rd2, %rd3;
    st.global.u32 [%rd4], %r2;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  const ptx::EntryFn* k = nullptr;
  for (const auto& f : m.entries) if (f.name == "k") k = &f;
  VCHECK(k != nullptr);
  uint64_t out = e.mem.alloc(32 * 4);
  LaunchConfig cfg;
  cfg.block = {32, 1, 1};
  exec::launch(*k, cfg, {arg_u64(out)}, e.mem, e.prof);
  for (uint64_t t = 0; t < 32; ++t) VCHECK_EQ(e.mem.load_scalar(out + t * 4, 4), t & 1 ? 22u : 11u);
}

VTEST(a_calltargets_list_names_the_functions_an_indirect_call_may_reach) {
  std::string ptx = std::string(kHeader) + R"(
.func (.param .b32 r) twice(.param .b32 a)
{
  .reg .b32 %r<3>;
  ld.param.b32 %r1, [a];
  shl.b32 %r2, %r1, 1;
  st.param.b32 [r], %r2;
  ret;
}
.func (.param .b32 r) plus100(.param .b32 a)
{
  .reg .b32 %r<3>;
  ld.param.b32 %r1, [a];
  add.u32 %r2, %r1, 100;
  st.param.b32 [r], %r2;
  ret;
}
.global .align 8 .u64 table[2] = {twice, plus100};
.visible .entry k(.param .u64 p)
{
  .reg .b32 %r<8>;
  .reg .b64 %rd<10>;
  ld.param.u64 %rd1, [p];
  cvta.to.global.u64 %rd2, %rd1;
  mov.u32 %r1, %tid.x;
  and.b32 %r2, %r1, 1;
  mov.u64 %rd3, table;
  mul.wide.u32 %rd4, %r2, 8;
  add.u64 %rd5, %rd3, %rd4;
  ld.global.u64 %rd6, [%rd5];
  {
  .param .b32 a0;
  st.param.b32 [a0], %r1;
  .param .b32 r0;
  FT: .calltargets twice, plus100;
  call (r0), %rd6, (a0), FT;
  ld.param.b32 %r3, [r0];
  }
  mul.wide.u32 %rd7, %r1, 4;
  add.u64 %rd8, %rd2, %rd7;
  st.global.u32 [%rd8], %r3;
  ret;
}
)";
  runtime::Runtime rt(load_gpu("nvidia/a10"));
  auto& dev = rt.device(0);
  uint64_t mod = dev.load_module(ptx);
  const ptx::EntryFn* fn = dev.get_function(mod, "k");
  uint64_t out = dev.memory().alloc(32 * 4);
  LaunchConfig cfg;
  cfg.block = {32, 1, 1};
  dev.launch(*fn, cfg, {arg_u64(out)}, dev.symbols(mod));
  for (uint32_t t = 0; t < 32; ++t)
    VCHECK_EQ(dev.memory().load_scalar(out + 4 * t, 4), uint64_t{t & 1 ? t + 100 : 2 * t});
}

VTEST(txq_answers_the_size_of_a_texture_and_of_each_mipmap_level_as_a_card_does) {
  // txq.{width,height,depth} and txq.level.* on texture objects, with the answers an RTX 3060 gave for each kind of
  // array and resource (a probe over cudaCreateTextureObject; levels 0 to 5, 255 and 2^32-1): the sizes halve per
  // level to 1, a level past the last (any level above 0 of an unmipmapped texture) is 0 0 0, 1D linear memory is
  // (w, 0, 0) and a 1D array (w, 1, 0), a layered 1D texture has its layers as the height, a layered 2D texture
  // or cubemap its layer count as the depth.
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 t, .param .u64 out)
{
    .reg .b32 %r<16>;
    .reg .b64 %rd<8>;
    ld.param.u64 %rd1, [t];
    ld.param.u64 %rd2, [out];
    cvta.to.global.u64 %rd3, %rd2;
    mov.u32 %r1, %tid.x;
    txq.width.b32 %r2, [%rd1];
    txq.height.b32 %r3, [%rd1];
    txq.depth.b32 %r4, [%rd1];
    txq.level.width.b32 %r5, [%rd1], %r1;
    txq.level.height.b32 %r6, [%rd1], %r1;
    txq.level.depth.b32 %r7, [%rd1], %r1;
    mul.wide.u32 %rd4, %r1, 24;
    add.s64 %rd5, %rd3, %rd4;
    st.global.u32 [%rd5], %r2;
    st.global.u32 [%rd5+4], %r3;
    st.global.u32 [%rd5+8], %r4;
    st.global.u32 [%rd5+12], %r5;
    st.global.u32 [%rd5+16], %r6;
    st.global.u32 [%rd5+20], %r7;
    ret;
}
)";
  Env e;
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(8 * 24);
  struct Case {
    const char* name;
    uint32_t w, h, d, layers, mips;
    bool cube, array;
    // The size at levels 0..3: width, height, depth.
    uint32_t want[4][3];
  };
  const Case cases[] = {
      {"2d array 8x4", 8, 4, 0, 0, 0, false, true, {{8, 4, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}},
      {"1d array 16", 16, 0, 0, 0, 0, false, true, {{16, 1, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}},
      {"1d linear 100", 100, 0, 0, 0, 0, false, false, {{100, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}},
      {"pitch 2d 32x8", 32, 8, 0, 0, 0, false, false, {{32, 8, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}},
      {"3d 8x4x2", 8, 4, 2, 0, 0, false, true, {{8, 4, 2}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}},
      {"1d layered 8 x3", 8, 0, 0, 3, 0, false, true, {{8, 3, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}},
      {"2d layered 8x4 x3", 8, 4, 0, 3, 0, false, true, {{8, 4, 3}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}},
      {"cube 8", 8, 8, 0, 0, 0, true, true, {{8, 8, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}},
      {"cube layered 8 x2", 8, 8, 0, 2, 0, true, true, {{8, 8, 2}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}},
      {"mip 16x8, 4 levels", 16, 8, 0, 0, 4, false, true, {{16, 8, 0}, {8, 4, 0}, {4, 2, 0}, {2, 1, 0}}},
      {"mip 3d 16x8x4, 3 levels", 16, 8, 4, 0, 3, false, true, {{16, 8, 4}, {8, 4, 2}, {4, 2, 1}, {0, 0, 0}}},
      {"mip 2d layered 16x8 x3", 16, 8, 0, 3, 3, false, true, {{16, 8, 3}, {8, 4, 3}, {4, 2, 3}, {0, 0, 0}}},
      {"mip 1d layered 16 x3", 16, 0, 0, 3, 3, false, true, {{16, 3, 0}, {8, 3, 0}, {4, 3, 0}, {0, 0, 0}}},
      {"mip cube 16", 16, 16, 0, 0, 3, true, true, {{16, 16, 0}, {8, 8, 0}, {4, 4, 0}, {0, 0, 0}}},
      {"mip cube layered 16 x2", 16, 16, 0, 2, 3, true, true, {{16, 16, 2}, {8, 8, 2}, {4, 4, 2}, {0, 0, 0}}},
  };
  for (const Case& c : cases) {
    TextureTable tex;
    TextureDesc d;
    d.base = e.mem.alloc(64);
    d.width = c.w;
    d.height = c.h;
    d.depth = c.d;
    d.layers = c.layers;
    d.mip_levels = c.mips;
    d.cubemap = c.cube;
    d.from_array = c.array;
    d.channel_bits[0] = 32;
    d.texel_bytes = 4;
    tex[0x77] = d;
    LaunchConfig cfg;
    cfg.block = {4, 1, 1};
    cfg.textures = &tex;
    exec::launch(m.entries[0], cfg, {arg_u64(0x77), arg_u64(out)}, e.mem, e.prof);
    for (uint32_t l = 0; l < 4; ++l) {
      const uint64_t row = out + l * 24;
      // The plain queries are level 0's (measured: they equal txq.level at 0 for every kind); the level ones are level l's.
      for (uint32_t q = 0; q < 3; ++q) {
        const uint64_t got_base = e.mem.load_scalar(row + 4 * q, 4), got_level = e.mem.load_scalar(row + 12 + 4 * q, 4);
        VCHECK_EQ(got_base, uint64_t{c.want[0][q]});
        VCHECK_EQ(got_level, uint64_t{c.want[l][q]});
      }
    }
  }
}

VTEST(txq_queries_a_card_cannot_run_are_refused_by_name) {
  // channel_data_type, array_size and the rest assemble, but a kernel using one for a texture object does not launch on an
  // RTX 3060 (CUDA_ERROR_NOT_FOUND), so the module is refused when it is parsed or run, naming the query.
  std::string ptx = std::string(kHeader) + R"(
.visible .entry k(.param .u64 t)
{
    .reg .b32 %r<4>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [t];
    txq.array_size.b32 %r1, [%rd1];
    ret;
}
)";
  Env e;
  bool refused = false;
  try {
    auto m = ptx::parse(ptx);
    LaunchConfig cfg;
    cfg.block = {1, 1, 1};
    exec::launch(m.entries[0], cfg, {arg_u64(1)}, e.mem, e.prof);
  } catch (const Error& err) {
    refused = std::string(err.what()).find("array_size") != std::string::npos;
  }
  VCHECK(refused);
}

// elect.sync waits for the lanes its member mask names (PTX ISA, elect.sync: ".sync" makes the executing thread wait until all threads in
// membermask execute the same instruction). Lanes 1-31 reach it long before lane 0, which spins first; each used to elect itself
// among the lanes present, so the warp had two leaders (reported in #777).
VTEST(elect_sync_waits_for_diverged_warp_members) {
  std::string ptx = std::string(kHeader90) + R"(
.visible .entry k(.param .u64 out)
{
    .reg .b32 %r<6>;
    .reg .b64 %rd<4>;
    .reg .pred %p<4>;
    ld.param.u64 %rd1, [out];
    mov.u32 %r1, %tid.x;
    setp.ne.u32 %p1, %r1, 0;
    @%p1 bra ELECT;
    mov.u32 %r2, 0;
WAIT:
    add.u32 %r2, %r2, 1;
    setp.lt.u32 %p2, %r2, 4096;
    @%p2 bra WAIT;
ELECT:
    elect.sync %r3|%p3, 0xffffffff;
    selp.u32 %r4, 1, 0, %p3;
    mul.wide.u32 %rd2, %r1, 8;
    add.u64 %rd3, %rd1, %rd2;
    st.global.u32 [%rd3], %r3;
    st.global.u32 [%rd3+4], %r4;
    ret;
}
)";
  Env e;
  e.prof = load_gpu("nvidia/h100");
  auto m = ptx::parse(ptx);
  uint64_t out = e.mem.alloc(32 * 8);
  LaunchConfig cfg;
  cfg.block = {32, 1, 1};
  exec::launch(m.entries[0], cfg, {arg_u64(out)}, e.mem, e.prof);
  // Every lane is told the same leader, and only that lane has the predicate.
  const uint64_t leader = e.mem.load_scalar(out, 4);
  VCHECK(leader < 32);
  for (uint32_t lane = 0; lane < 32; ++lane) {
    VCHECK_EQ(e.mem.load_scalar(out + lane * 8, 4), leader);
    VCHECK_EQ(e.mem.load_scalar(out + lane * 8 + 4, 4), uint64_t{lane == leader ? 1u : 0u});
  }
}

VTEST_MAIN
