// MXFP4 (E2M1) unpack under CPU turbo (round 13, docs/ergo-fp4.md). SASS F2FP.<F16|BF16>.E2M1.UNPACK_B turns the two nibbles of a byte of b into two
// half-precision values (the cvt.rn.f16x2.e2m1x2 / cvt.rn.bf16x2.e2m1x2 forms of sm_100a and sm_120a), and a dequantising GEMV runs it for every
// pair of weights: 16 per 32 weights per lane. The exact engine does it lane by lane through the PTX engine's double decode and re-encode
// (exec_float, mx_float_value, double_to_f16: more than half of a decode GEMV's time). A byte has only 256 values, so here the whole warp is
// 32 table reads.
//
// Same bits as the exact path, not "a few ulp": the table is filled by calling the exact path's own functions (exec::mx_float_value, f16_bits,
// bf16_bits) once, with the same .RELU rule (a negative value becomes +0, which leaves -0 as it is; E2M1 has no NaN or infinity), so a
// difference is not possible by construction. tests/unit/test_turbo_fp4.cpp compares all 4 x 256 entries and a warp of random registers
// with a transcription of the exact rule.
#pragma once

#include <cstdint>

#include "vgpu/exec/numerics.hpp"

namespace vgpu::simd::turbo { bool cpu_turbo_enabled(); }   // turbo/files/include/vgpu/simd/turbo.hpp: the one gate (VGPU_ENTERPRISE_MODE=turbo)

namespace vgpu::exec {

// The table for (bf16, relu): entry b is the pair of halves of the byte b, the low nibble's in the low half.
inline const uint32_t* fp4_unpack_table(bool bf16, bool relu) {
  struct Tables {
    uint32_t t[4][256];
    Tables() {
      for (unsigned v = 0; v < 4; ++v)
        for (unsigned b = 0; b < 256; ++b) {
          uint32_t r = 0;
          for (unsigned h = 0; h < 2; ++h) {
            double x = mx_float_value((b >> (4 * h)) & 0xFu, 2, 1, 1);
            if ((v & 1) && x < 0) x = 0.0;
            r |= static_cast<uint32_t>((v & 2) ? bf16_bits(x) : f16_bits(x)) << (16 * h);
          }
          t[v][b] = r;
        }
    }
  };
  static const Tables tables;   // (built on first use, thread safe)
  return tables.t[(bf16 ? 2u : 0u) | (relu ? 1u : 0u)];
}

// out[l] = the pair of halves of byte 0 of (src[l] >> shift), for the 32 lanes.
inline void fp4_unpack_warp(const uint32_t* src, unsigned shift, bool bf16, bool relu, uint32_t* out) {
  const uint32_t* t = fp4_unpack_table(bf16, relu);
  for (unsigned l = 0; l < 32; ++l) out[l] = t[(src[l] >> shift) & 0xFFu];
}

}  // namespace vgpu::exec
