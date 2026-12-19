// v_rcp_f32, v_rsq_f32, v_sqrt_f32, (rdna2_exp.cpp) v_exp_f32, (rdna2_log.cpp) v_log_f32 and the sine of a tiny angle as an RX 6800 and an RX 6700 XT (gfx1030, gfx1031) compute them, bit for bit over all 2^32 operands
// (docs/numerics/math-functions.md, "AMD"; issues #729 and #741). The card's results are not the correctly rounded ones (10.7, 11.0 and
// 15.4 percent of the operands differ by one unit in the last place); no closed form is known, so each function is a cubic per 2^18
// mantissas, the card's squarer operand with its low bits cleared, plus the list of the mantissas where the card is one unit away from the
// cubic (about 0.8 percent). The data is amd/src/rdna2_trans_data.inc (tools/numerics/amd_trans_table_fit.py, from the card's dumps of one
// binade of operands); the model is the card's on every normal operand (the hashes of all 2^32 operands are tested), and the special
// operands (zero, denormal, infinity, NaN, a negative operand of rsq and sqrt) are the host rule of transcendental.hpp, which the card's
// vectors confirm.
#pragma once
#include <bit>
#include <cstdint>

namespace vgpu::amd::rdna2 {

float rcp(float x);
float rsq(float x);
float sqrt(float x);
// v_exp_f32 (2^x): rdna2_exp.cpp, 14 tables of the 29-bit fraction G that the card computes the mantissa from (tools/numerics/amd_exp_table_fit.py).
float exp2(float x);
// v_log_f32 (log2 x): rdna2_log.cpp, one function of the mantissa (a cubic per 2^16 and corrections) and two tables for the results near zero (tools/numerics/amd_log_table_fit.py).
float log2(float x);
// v_sin_f32 (the angle in turns): the card's bits for |x| < 3 * 2^-13 (the float product x * 6.2831826, 0x40c90fd5; 230 binades and two half binades, measured, tests/unit/test_rdna2_trans_binades.cpp), the host's
// turns_trig above (the card's sine of a larger angle is a function of the operand truncated to 2^-31, not modelled: docs/numerics/math-functions.md).
float sin_turns(float x);
// v_cos_f32 (the angle in turns): the card's bits for exponent fields 111 to 123 (|x| in [2^-16, 2^-3)), one range coded run-length table a binade (rdna2_cos.cpp); the host's turns_trig elsewhere, which the card's results
// confirm (1.0 below exponent field 111 and for a whole number of turns); exponent fields 124 to 149 are not modelled.
float cos_turns(float x);

// An MI350X (gfx950) returns the RX 6800's bits for v_rcp_f32, v_rsq_f32, v_sqrt_f32, v_exp_f32 and v_log_f32 over all 2^32 operands (measured on the card,
// tools/numerics/amd/gfx950.hashes.txt, test_amd_gfx950_trans; v_sin_f32 and v_cos_f32 have the same hashes there but the model above is partial, so they stay as they were).
// A NaN operand comes back with its quiet bit set (the card's rule, as in test_rdna2_trans); the function itself is not asked to make NaNs.
inline float on_gfx950(float x, float (*fn)(float)) {
  const uint32_t b = std::bit_cast<uint32_t>(x);
  return (b & 0x7f800000u) == 0x7f800000u && (b & 0x7fffffu) ? std::bit_cast<float>(b | 0x400000u) : fn(x);
}

}  // namespace vgpu::amd::rdna2
