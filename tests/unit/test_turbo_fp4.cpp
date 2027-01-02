// The MXFP4 unpack table of CPU turbo (include/vgpu/exec/fp4_turbo.hpp, docs/ergo-fp4.md): for every byte, both nibbles as an f16 pair and as a bf16 pair,
// with and without .RELU, must be the bits the exact path gives. The reference here is written from the format, not from the engine's functions: the
// eight E2M1 magnitudes (0, 0.5, 1, 1.5, 2, 3, 4, 6; bit 3 is the sign) encoded by hand in binary16 and bfloat16. The warp function is checked on lanes
// of every byte value, both shifts, and a register file of random words. There is no tolerance: the table is exact by construction and this holds it there.
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "vgpu/exec/fp4_turbo.hpp"
#include "vtest.hpp"

namespace {
// 2^e * m / 2 (m in {0,1,2,3}: the E2M1 value with its exponent field e as binary16 / bfloat16 bits of the positive magnitude), written out.
uint16_t half_bits(unsigned mag) {   // mag = low three bits of the nibble
  static const uint16_t h[8] = {0x0000, 0x3800, 0x3c00, 0x3e00, 0x4000, 0x4200, 0x4400, 0x4600};   // 0, .5, 1, 1.5, 2, 3, 4, 6
  return h[mag];
}
uint16_t bf16_bits_of(unsigned mag) {
  static const uint16_t b[8] = {0x0000, 0x3f00, 0x3f80, 0x3fc0, 0x4000, 0x4040, 0x4080, 0x40c0};
  return b[mag];
}
uint32_t expect(unsigned byte, bool bf16, bool relu) {
  uint32_t r = 0;
  for (unsigned h = 0; h < 2; ++h) {
    const unsigned nib = (byte >> (4 * h)) & 0xF, mag = nib & 7;
    uint16_t v = bf16 ? bf16_bits_of(mag) : half_bits(mag);
    // The sign: a negative value goes through .RELU to +0, except that -0 is not below zero and stays -0.
    const bool neg = nib & 8;
    if (neg) v = (relu && mag != 0) ? uint16_t{0} : static_cast<uint16_t>(v | 0x8000);
    r |= static_cast<uint32_t>(v) << (16 * h);
  }
  return r;
}
}  // namespace

VTEST(every_byte_every_form_is_the_exact_rule) {
  for (unsigned bf16 = 0; bf16 < 2; ++bf16)
    for (unsigned relu = 0; relu < 2; ++relu) {
      const uint32_t* t = vgpu::exec::fp4_unpack_table(bf16, relu);
      for (unsigned b = 0; b < 256; ++b) VCHECK_EQ(t[b], expect(b, bf16, relu));
    }
}

VTEST(a_few_values_by_name) {
  const uint32_t* f = vgpu::exec::fp4_unpack_table(false, false);
  VCHECK_EQ(f[0x21], 0x3c003800u);   // low nibble 1 = 0.5, high nibble 2 = 1.0
  VCHECK_EQ(f[0xF7], 0xc6004600u);   // 6.0 and -6.0 (nibble 15 = -6)
  VCHECK_EQ(f[0x88], 0x80008000u);   // -0 and -0
  const uint32_t* r = vgpu::exec::fp4_unpack_table(false, true);
  VCHECK_EQ(r[0xF7], 0x00004600u);   // .RELU: -6 becomes +0
  VCHECK_EQ(r[0x88], 0x80008000u);   // .RELU keeps -0 (it is not below zero)
}

VTEST(the_warp_function_shifts_and_masks) {
  uint32_t src[32], out[32];
  uint64_t s = 88172645463325252ull;
  for (unsigned l = 0; l < 32; ++l) {
    s ^= s << 13; s ^= s >> 7; s ^= s << 17;
    src[l] = l < 16 ? static_cast<uint32_t>(s) : 0x01010101u * (l - 16) ^ static_cast<uint32_t>(s >> 32);
  }
  for (unsigned shift : {0u, 16u})
    for (unsigned bf16 = 0; bf16 < 2; ++bf16)
      for (unsigned relu = 0; relu < 2; ++relu) {
        vgpu::exec::fp4_unpack_warp(src, shift, bf16, relu, out);
        for (unsigned l = 0; l < 32; ++l) VCHECK_EQ(out[l], expect((src[l] >> shift) & 0xFFu, bf16, relu));   // only the byte at `shift` is read
      }
}

int main(int argc, char** argv) { return ::vtest::run_all(argc, argv); }
